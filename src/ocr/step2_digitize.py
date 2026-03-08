"""
Bước 2: Số hóa bằng Marker OCR → Markdown
Chuyển PDF/ảnh thành file .md với layout detection tự động.

Xử lý PDF lớn bằng cách chia theo batch trang (page_range) 
để tránh lỗi Out-of-Memory trên máy có ít RAM/VRAM.

Output: data/markdown/<tên_file>.md  (để người dùng kiểm tra trực quan)
"""
import gc
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Số trang mỗi batch — giảm xuống nếu vẫn bị OOM
PAGES_PER_BATCH = 15


def _get_page_count(filepath: str) -> int:
    """Đếm số trang PDF dùng pdfplumber hoặc pypdfium2."""
    # Thử pdfplumber (nhẹ hơn, ít RAM)
    try:
        import pdfplumber
        with pdfplumber.open(filepath) as pdf:
            return len(pdf.pages)
    except ImportError:
        pass
    
    # Thử pypdfium2 (đã cài qua marker)
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(filepath)
        count = len(doc)
        doc.close()
        return count
    except Exception:
        pass
    
    # Fallback: ước lượng từ file size (~100KB/trang cho scan)
    import os
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    estimated = max(1, int(size_mb / 0.1))
    logger.warning(f"   ⚠️  Không đếm được số trang, ước lượng: {estimated}")
    return estimated


def _run_marker_batch(filepath: str, page_range: list[int], config: dict) -> str:
    """
    Chạy Marker OCR trên một batch trang cụ thể.
    Tải model → chạy converter → giải phóng → trả text.
    """
    import torch
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.config.parser import ConfigParser
    from marker.output import text_from_rendered

    # Config cho batch này
    marker_config = {
        "output_format": "markdown",
        "force_ocr": config.get("force_ocr", True),
        "paginate_output": config.get("paginate_output", True),
        "page_range": ",".join(str(p) for p in page_range),
    }

    languages = config.get("languages")
    if languages:
        marker_config["languages"] = ",".join(languages)

    if config.get("use_llm", False):
        marker_config["use_llm"] = True

    config_parser = ConfigParser(marker_config)
    artifact_dict = create_model_dict()

    converter = PdfConverter(
        config=config_parser.generate_config_dict(),
        artifact_dict=artifact_dict,
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=config_parser.get_llm_service() if config.get("use_llm") else None,
    )

    rendered = converter(filepath)
    text, _, images = text_from_rendered(rendered)

    # Giải phóng memory
    del converter, artifact_dict, rendered
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    return text, images


def digitize(files: list[dict], config: dict, output_dir: str) -> list[dict]:
    """
    Chạy Marker OCR trên từng file, lưu kết quả .md vào output_dir.
    PDF lớn sẽ được chia thành batch trang để tránh OOM.
    
    Args:
        files: Danh sách file từ step1
        config: Config cho marker (từ config.yaml)
        output_dir: Thư mục lưu output markdown
    
    Returns:
        List of dicts: [{"source": Path, "markdown_path": Path}, ...]
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results = []

    for i, file_info in enumerate(files, 1):
        filepath = file_info["path"]
        
        # Skip file đã có markdown output
        md_filename = f"{file_info['name']}.md"
        md_path_check = out_path / md_filename
        if md_path_check.exists() and md_path_check.stat().st_size > 0:
            logger.info(f"⏭️ [{i}/{len(files)}] Đã có markdown, bỏ qua: {filepath.name}")
            results.append({
                "source": filepath,
                "markdown_path": md_path_check,
                "images_count": 0,
            })
            continue
        
        logger.info(f"📄 [{i}/{len(files)}] Đang OCR: {filepath.name}")

        try:
            ext = filepath.suffix.lower()

            if ext == ".pdf":
                text, images_count = _digitize_pdf(str(filepath), config, out_path=out_path, file_name=file_info["name"])
                # Lưu file .md
                md_filename = f"{file_info['name']}.md"
                md_path = out_path / md_filename
                md_path.write_text(text, encoding="utf-8")
                
                results.append({
                    "source": filepath,
                    "markdown_path": md_path,
                    "images_count": images_count,
                })
            else:
                # Ảnh đơn lẻ — chạy trực tiếp không cần batch
                text, images = _run_marker_batch(str(filepath), [0], config)

                # Lưu file .md
                md_filename = f"{file_info['name']}.md"
                md_path = out_path / md_filename
                md_path.write_text(text, encoding="utf-8")

                # Lưu ảnh trích xuất (nếu có)
                if images:
                    img_dir = out_path / file_info["name"]
                    img_dir.mkdir(exist_ok=True)
                    for img_name, img_data in images.items():
                        img_path = img_dir / img_name
                        img_data.save(str(img_path))

                results.append({
                    "source": filepath,
                    "markdown_path": md_path,
                    "images_count": len(images) if images else 0,
                })

            logger.info(f"   ✅ Lưu: {md_path}")
            logger.info(f"   📊 Kích thước: {md_path.stat().st_size / 1024:.1f} KB")

        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            logger.error(f"   ❌ Lỗi OCR {filepath.name}: {e}\n{error_details}")
            results.append({
                "source": filepath,
                "markdown_path": None,
                "error": str(e) or "Unknown error",
            })

    # --- Summary ---
    success = sum(1 for r in results if r.get("markdown_path"))
    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ BƯỚC 2 (Marker OCR)")
    logger.info(f"   Thành công: {success}/{len(files)}")
    logger.info(f"   Output: {out_path}")
    logger.info(f"   👉 Hãy mở các file .md trong {out_path} để kiểm tra chất lượng OCR!")
    logger.info(f"{'='*50}\n")

    return results


def _digitize_pdf(filepath: str, config: dict, out_path: Path = None, file_name: str = None) -> tuple[str, int]:
    """
    Xử lý PDF, chia batch nếu file lớn. Hỗ trợ Resume (chạy tiếp) nếu file bị đứt gánh.
    """
    total_pages = _get_page_count(filepath)
    logger.info(f"   📄 Tổng số trang: {total_pages}")

    # Đường dẫn file markdown kết quả
    md_path = None
    if out_path and file_name:
        md_path = out_path / f"{file_name}.md"

    # Nhỏ đủ, chạy 1 lần
    if total_pages <= PAGES_PER_BATCH:
        if md_path and md_path.exists() and md_path.stat().st_size > 0:
            logger.info("      ⏭️  File OCR 1 lần đã xong từ trước. Bỏ qua!")
            return md_path.read_text(encoding="utf-8"), 0
            
        page_range = list(range(total_pages))
        text, images = _run_marker_batch(filepath, page_range, config)
        if images and out_path and file_name:
            img_dir = out_path / file_name
            img_dir.mkdir(exist_ok=True)
            for img_name, img_data in images.items():
                img_path = img_dir / img_name
                img_data.save(str(img_path))
        return text, len(images) if images else 0

    # Xử lý chia batch (Có Resume)
    num_batches = (total_pages + PAGES_PER_BATCH - 1) // PAGES_PER_BATCH
    all_text = []
    start_batch_idx = 0
    all_images_count = 0

    # 🛡️ KIỂM TRA FILE ĐÃ TỒN TẠI HAY CHẠY DỞ 🛡️
    if md_path and md_path.exists() and md_path.stat().st_size > 0:
        existing_content = md_path.read_text(encoding="utf-8")
        # Split dựa trên separator hiện tại "\n\n---\n\n"
        all_text = existing_content.split("\n\n---\n\n")
        start_batch_idx = len(all_text)

        if start_batch_idx >= num_batches:
            logger.info(f"      ⏭️  Sách đã OCR xong toàn bộ ({num_batches}/{num_batches} Batch). Bỏ qua!")
            return existing_content, 0
        else:
            logger.info(f"      🔄  TÌM THẤY TIẾN TRÌNH DANG DỞ: Đã làm được {start_batch_idx}/{num_batches} Batch.")
            logger.info(f"      👉  Tiếp tục từ Batch {start_batch_idx} (Trang {start_batch_idx * PAGES_PER_BATCH}+)")

    for batch_idx in range(start_batch_idx, num_batches):
        start = batch_idx * PAGES_PER_BATCH
        end = min(start + PAGES_PER_BATCH, total_pages)
        page_range = list(range(start, end))

        logger.info(f"   📦 Batch {batch_idx + 1}/{num_batches}: trang {start}-{end - 1}")

        text, images = _run_marker_batch(filepath, page_range, config)
        all_text.append(text)
        
        if images and out_path and file_name:
            img_dir = out_path / file_name
            img_dir.mkdir(exist_ok=True)
            for img_name, img_data in images.items():
                img_path = img_dir / f"batch{batch_idx}_{img_name}"
                img_data.save(str(img_path))
            all_images_count += len(images)
            images.clear()

        # 🔥 LƯU REAL-TIME ĐỀ PHÒNG ĐỨT GÁNH TIẾP 🔥
        if md_path:
            md_path.write_text("\n\n---\n\n".join(all_text), encoding="utf-8")

        gc.collect()

    combined_text = "\n\n---\n\n".join(all_text)
    logger.info(f"   📊 Tổng text: {len(combined_text)} ký tự từ {num_batches} batch")

    return combined_text, all_images_count
