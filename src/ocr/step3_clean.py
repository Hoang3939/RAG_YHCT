"""
Bước 3: Làm sạch & Chuẩn hóa bằng Qwen2.5-VL-3B
So sánh ảnh gốc với markdown OCR → sửa lỗi chính tả y học cổ truyền.

Output: data/cleaned/<tên_file>.md  (để người dùng kiểm tra so với bản OCR)
"""
import gc
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Bạn là chuyên gia y học cổ truyền Việt Nam với nhiều năm kinh nghiệm đọc sách thuốc cổ.
Nhiệm vụ: So sánh hình ảnh trang sách gốc với văn bản OCR bên dưới, rồi sửa lại cho chính xác.

Quy tắc:
1. Sửa lỗi chính tả, đặc biệt tên dược liệu (VD: "thuc dia" → "thục địa", "duong quy" → "đương quy")
2. Sửa liều lượng bị sai (VD: "l2g" → "12g", "4Og" → "40g")
3. Chuẩn hóa bảng biểu markdown cho đúng định dạng
4. Giữ nguyên cấu trúc heading (#, ##) và nội dung gốc
5. KHÔNG thêm bớt thông tin, KHÔNG giải thích, chỉ trả về văn bản đã sửa
6. Nếu văn bản OCR đã chính xác, trả về nguyên văn"""


def _load_model(config: dict):
    """Tải model Qwen2.5-VL-3B một lần."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    model_name = config.get("model_name", "Qwen/Qwen2.5-VL-3B-Instruct")
    device = config.get("device", "cuda")

    logger.info(f"🔄 Đang tải model: {model_name}")
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=config.get("min_pixels", 256 * 28 * 28),
        max_pixels=config.get("max_pixels", 1024 * 28 * 28),
    )

    logger.info(f"✅ Model đã tải xong (device: {device})")
    return model, processor


def _clean_single_page(
    model, processor, image_path: str, ocr_text: str, max_new_tokens: int
) -> str:
    """Gửi 1 ảnh gốc + OCR text → nhận text đã sửa."""
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file:///{image_path}"},
                {
                    "type": "text",
                    "text": f"Đây là văn bản OCR từ trang sách trên. Hãy sửa lỗi:\n\n{ocr_text}",
                },
            ],
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    return output[0] if output else ocr_text


def clean(digitize_results: list[dict], config: dict, output_dir: str) -> list[dict]:
    """
    Dùng Qwen2.5-VL-3B rà soát và sửa lỗi OCR.
    
    Nếu file gốc là PDF (không phải ảnh đơn lẻ), sẽ dùng toàn bộ text OCR
    mà không gửi ảnh (vì khó tách từng trang thành ảnh).
    Nếu file gốc là ảnh, gửi cả ảnh + text để model so sánh trực quan.
    
    Args:
        digitize_results: Kết quả từ step2
        config: Config cho cleaning
        output_dir: Thư mục lưu output đã clean
    
    Returns:
        List of dicts với cleaned markdown paths
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    max_new_tokens = config.get("max_new_tokens", 4096)
    max_chars = config.get("max_chars_per_chunk", 6000)
    max_file_size_mb = config.get("max_file_size_mb", 0)  # Giới hạn kích thước file
    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    
    # Tải model
    model, processor = _load_model(config)
    
    results = []
    
    for i, result in enumerate(digitize_results, 1):
        md_path = result.get("markdown_path")
        if md_path is None:
            results.append({**result, "cleaned_path": None, "error": "Không có file markdown"})
            continue
        
        source = result["source"]
        
        # Kiểm tra giới hạn kích thước file
        if max_file_size_mb > 0:
            file_size_mb = Path(md_path).stat().st_size / (1024 * 1024)
            if file_size_mb > max_file_size_mb:
                logger.warning(f"⏭️ [{i}/{len(digitize_results)}] Bỏ qua file quá lớn ({file_size_mb:.1f}MB > {max_file_size_mb}MB): {Path(md_path).name}")
                # Vẫn truyền nguyên file markdown gốc sang cho bước chunking để không làm đứt chuỗi
                results.append({
                    "source": source,
                    "markdown_path": md_path,
                    "cleaned_path": md_path,
                    "skipped_by_size": True
                })
                continue

        # Thêm logic skip file đã được clean
        cleaned_filename = f"{Path(md_path).stem}.md"
        cleaned_path_check = out_path / cleaned_filename
        if cleaned_path_check.exists() and cleaned_path_check.stat().st_size > 0:
            logger.info(f"⏭️ [{i}/{len(digitize_results)}] Đã làm sạch, bỏ qua: {Path(md_path).name}")
            results.append({
                "source": source,
                "markdown_path": md_path,
                "cleaned_path": cleaned_path_check,
            })
            continue

        logger.info(f"🧹 [{i}/{len(digitize_results)}] Đang làm sạch: {md_path.name}")
        
        try:
            ocr_text = Path(md_path).read_text(encoding="utf-8")
            
            # Nếu file gốc là ảnh → gửi ảnh + text cho model so sánh
            if source.suffix.lower() in image_extensions:
                cleaned_text = _clean_single_page(
                    model, processor, str(source), ocr_text, max_new_tokens
                )
            else:
                # PDF: gửi text-only (chia nhỏ nếu quá dài)
                cleaned_text = _clean_text_only(model, processor, ocr_text, max_new_tokens, max_chars=max_chars)
            
            # Lưu file .md đã clean
            cleaned_filename = f"{Path(md_path).stem}.md"
            cleaned_path = out_path / cleaned_filename
            cleaned_path.write_text(cleaned_text, encoding="utf-8")
            
            results.append({
                "source": source,
                "markdown_path": md_path,
                "cleaned_path": cleaned_path,
            })
            
            logger.info(f"   ✅ Lưu: {cleaned_path}")

        except Exception as e:
            logger.error(f"   ❌ Lỗi làm sạch {md_path.name}: {e}")
            # Fallback: copy nguyên file OCR nếu lỗi
            cleaned_path = out_path / f"{Path(md_path).stem}.md"
            cleaned_path.write_text(
                Path(md_path).read_text(encoding="utf-8"), encoding="utf-8"
            )
            results.append({
                "source": source,
                "markdown_path": md_path,
                "cleaned_path": cleaned_path,
                "error": str(e),
                "fallback": True,
            })

    # Giải phóng VRAM
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("🗑️  Đã giải phóng VRAM (model cleaning)")

    # --- Summary ---
    success = sum(1 for r in results if r.get("cleaned_path") and not r.get("error"))
    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ BƯỚC 3 (Làm sạch)")
    logger.info(f"   Thành công: {success}/{len(digitize_results)}")
    logger.info(f"   Output: {out_path}")
    logger.info(f"   👉 Hãy so sánh file .md trong:")
    logger.info(f"      - OCR gốc:  data/markdown/")
    logger.info(f"      - Đã sửa:   data/cleaned/")
    logger.info(f"{'='*50}\n")

    return results


def _clean_text_only(model, processor, ocr_text: str, max_new_tokens: int, max_chars: int = 6000) -> str:
    """Làm sạch text thuần (cho PDF, không có ảnh gốc từng trang)."""
    from qwen_vl_utils import process_vision_info
    import time as _time

    # Chia text thành các đoạn nhỏ (~6000 ký tự) để không vượt context
    chunks = _split_text(ocr_text, max_chars=max_chars)
    cleaned_chunks = []
    total = len(chunks)
    logger.info(f"   📝 Tổng chunks: {total} (max_chars={max_chars})")
    
    for idx, chunk in enumerate(chunks, 1):
        t0 = _time.time()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Hãy sửa lỗi chính tả trong đoạn văn bản OCR sau:\n\n{chunk}",
                    }
                ],
            },
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        cleaned_chunks.append(output[0] if output else chunk)
        
        elapsed = _time.time() - t0
        logger.info(f"   🧹 Chunk {idx}/{total} xong ({elapsed:.1f}s, {len(chunk)} chars)")
        
        # Giải phóng VRAM giữa các chunk
        del inputs, generated_ids, generated_ids_trimmed
        torch.cuda.empty_cache()
    
    return "\n\n".join(cleaned_chunks)


def _split_text(text: str, max_chars: int = 6000) -> list[str]:
    """Chia text theo paragraph boundary, mỗi chunk ≤ max_chars."""
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""
    
    for para in paragraphs:
        if len(current) + len(para) + 2 > max_chars and current:
            chunks.append(current.strip())
            current = para
        else:
            current = current + "\n\n" + para if current else para
    
    if current.strip():
        chunks.append(current.strip())
    
    return chunks if chunks else [text]
