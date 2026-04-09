"""
Bước 4: Phân mảnh (Chunking) theo bài thuốc
Cắt văn bản dài thành các chunk, mỗi chunk chứa trọn vẹn 1 bài thuốc.

Output: data/chunks/<tên_file>.json          (metadata + chunks)
        data/chunks/<tên_file>_preview.md     (preview để người dùng đọc)
"""
import json
import re
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Patterns nhận diện đầu bài thuốc
RECIPE_PATTERNS = [
    # Heading markdown
    r"^#{1,3}\s+.+",
    # Các pattern phổ biến trong sách YHCT
    r"^(?:Bài|BÀI)\s+\d+",
    r"^(?:Bài|BÀI)\s+[A-ZÀ-Ỹ]",
    r"^(?:Phương|PHƯƠNG)\s*[:：]",
    r"^(?:Công thức|CÔNG THỨC)\s*[:：]",
    r"^(?:Tên bài thuốc|TÊN BÀI THUỐC)\s*[:：]",
    r"^\d+[.)\s]+[A-ZÀ-Ỹ]",  # "1. Bài Lục vị..."
    r"^[IVXLC]+[.)\s]+",  # "I. ", "II. "
]

COMPILED_PATTERNS = [re.compile(p, re.MULTILINE) for p in RECIPE_PATTERNS]


def _detect_boundaries(text: str) -> list[int]:
    """Tìm vị trí bắt đầu của mỗi bài thuốc/section trong text."""
    lines = text.split("\n")
    boundaries = []
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        for pattern in COMPILED_PATTERNS:
            if pattern.match(stripped):
                boundaries.append(i)
                break
    
    return sorted(set(boundaries))


def _extract_title(text: str) -> str:
    """Trích xuất tiêu đề từ đoạn text (dòng đầu tiên có nội dung)."""
    for line in text.split("\n"):
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            # Giới hạn độ dài tiêu đề
            return stripped[:100]
    return "Không có tiêu đề"


def chunk_recipe_based(text: str, source_name: str, ebook_id: str | None = None) -> list[dict]:
    """
    Chunking theo ranh giới bài thuốc.
    Mỗi chunk = 1 section hoàn chỉnh (Tên + Thành phần + Liều lượng + Cách dùng).
    """
    lines = text.split("\n")
    boundaries = _detect_boundaries(text)
    
    if not boundaries:
        # Không tìm thấy pattern → trả về toàn bộ text như 1 chunk
        logger.warning(f"   ⚠️  Không detect được bài thuốc, dùng toàn bộ text")
        meta = {
            "source": source_name,
            "title": _extract_title(text),
            "chunk_index": 0,
            "method": "full_text",
        }
        if ebook_id:
            meta["ebookId"] = ebook_id
        return [{
            "id": f"{source_name}_chunk_0",
            "text": text.strip(),
            "metadata": meta,
        }]
    
    chunks = []
    
    for idx, start in enumerate(boundaries):
        end = boundaries[idx + 1] if idx + 1 < len(boundaries) else len(lines)
        chunk_text = "\n".join(lines[start:end]).strip()
        
        if not chunk_text:
            continue
        
        title = _extract_title(chunk_text)
        
        meta = {
            "source": source_name,
            "title": title,
            "chunk_index": idx,
            "start_line": start,
            "end_line": end,
            "method": "recipe_based",
        }
        if ebook_id:
            meta["ebookId"] = ebook_id
        chunks.append({
            "id": f"{source_name}_chunk_{idx}",
            "text": chunk_text,
            "metadata": meta,
        })
    
    return chunks


def chunk_sliding_window(text: str, source_name: str, chunk_size: int = 1000, overlap: int = 200, ebook_id: str | None = None) -> list[dict]:
    """
    Fallback: chunking theo sliding window (dùng khi recipe_based không hiệu quả).
    """
    chunks = []
    start = 0
    idx = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()
        
        if chunk_text:
            meta = {
                "source": source_name,
                "title": _extract_title(chunk_text),
                "chunk_index": idx,
                "char_start": start,
                "char_end": end,
                "method": "sliding_window",
            }
            if ebook_id:
                meta["ebookId"] = ebook_id
            chunks.append({
                "id": f"{source_name}_chunk_{idx}",
                "text": chunk_text,
                "metadata": meta,
            })
            idx += 1
        
        start += chunk_size - overlap
    
    return chunks


def chunk(clean_results: list[dict], config: dict, output_dir: str) -> list[dict]:
    """
    Phân mảnh tất cả file markdown đã cleaned.
    
    Args:
        clean_results: Kết quả từ step3
        config: Config cho chunking
        output_dir: Thư mục lưu output chunks
    
    Returns:
        List tất cả chunks từ mọi file
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    strategy = config.get("strategy", "recipe_based")
    chunk_size = config.get("chunk_size", 1000)
    overlap = config.get("overlap", 200)
    ebook_id = config.get("ebook_id", None)

    all_chunks = []

    for i, result in enumerate(clean_results, 1):
        cleaned_path = result.get("cleaned_path")
        if cleaned_path is None:
            continue
        
        logger.info(f"✂️  [{i}/{len(clean_results)}] Đang chunking: {cleaned_path.name}")
        
        text = Path(cleaned_path).read_text(encoding="utf-8")
        source_name = Path(cleaned_path).stem
        
        if strategy == "recipe_based":
            file_chunks = chunk_recipe_based(text, source_name, ebook_id=ebook_id)
            # Nếu recipe_based chỉ tạo 1 chunk (toàn bộ text), thử sliding_window
            if len(file_chunks) == 1 and len(text) > chunk_size * 1.5:
                logger.info(f"   🔄 Fallback sang sliding_window")
                file_chunks = chunk_sliding_window(text, source_name, chunk_size, overlap, ebook_id=ebook_id)
        else:
            file_chunks = chunk_sliding_window(text, source_name, chunk_size, overlap, ebook_id=ebook_id)
        
        # Lưu JSON
        json_path = out_path / f"{source_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(file_chunks, f, ensure_ascii=False, indent=2)
        
        # Lưu preview markdown (để người dùng đọc nhanh)
        preview_path = out_path / f"{source_name}_preview.md"
        _save_preview(file_chunks, preview_path, source_name)
        
        all_chunks.extend(file_chunks)
        logger.info(f"   ✅ {len(file_chunks)} chunks → {json_path.name}")

    # --- Summary ---
    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ BƯỚC 4 (Chunking)")
    logger.info(f"   Tổng chunks: {len(all_chunks)}")
    logger.info(f"   Output: {out_path}")
    logger.info(f"   👉 Mở file *_preview.md để kiểm tra từng chunk!")
    logger.info(f"   👉 Mở file .json để xem metadata chi tiết")
    logger.info(f"{'='*50}\n")

    return all_chunks


def _save_preview(chunks: list[dict], path: Path, source_name: str):
    """Tạo file preview markdown để người dùng dễ đọc."""
    lines = [
        f"# Preview Chunks: {source_name}",
        f"\nTổng: **{len(chunks)}** chunks\n",
    ]
    
    for c in chunks:
        meta = c["metadata"]
        lines.append(f"---\n")
        lines.append(f"### Chunk {meta['chunk_index']}: {meta['title']}")
        lines.append(f"*Method: {meta['method']} | ID: {c['id']}*\n")
        # Hiển thị tối đa 500 ký tự
        preview_text = c["text"][:500]
        if len(c["text"]) > 500:
            preview_text += "\n\n*... (còn tiếp)*"
        lines.append(preview_text)
        lines.append("")
    
    path.write_text("\n".join(lines), encoding="utf-8")
