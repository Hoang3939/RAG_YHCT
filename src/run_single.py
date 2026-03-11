"""
Chạy pipeline cho 1 file cụ thể với giới hạn số trang.
Sử dụng: python run_single.py
"""
import logging
import sys
import time
import gc
from pathlib import Path

import yaml

def setup_logging():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"single_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_file), encoding="utf-8"),
        ],
    )
    return log_file

def main():
    # === CẤU HÌNH ===
    PDF_FILE = r"data/raw/[non-ocr] Nam Y Nghiem Phuong.pdf"
    MAX_PAGES = 300  # Chỉ xử lý 300 trang đầu
    # ================

    log_file = setup_logging()
    logger = logging.getLogger(__name__)

    config = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    filepath = Path(PDF_FILE)
    source_name = filepath.stem

    logger.info("=" * 60)
    logger.info(f"🏥 Chạy pipeline cho: {filepath.name}")
    logger.info(f"📄 Giới hạn: {MAX_PAGES} trang đầu")
    logger.info("=" * 60)

    start_time = time.time()

    # ===== BƯỚC 1: Validate =====
    logger.info("━" * 50)
    logger.info("📂 BƯỚC 1: Validate file")
    logger.info("━" * 50)
    if not filepath.exists():
        logger.error(f"❌ File không tồn tại: {PDF_FILE}")
        return
    size_mb = filepath.stat().st_size / (1024 * 1024)
    logger.info(f"✅ File OK: {filepath.name} ({size_mb:.1f} MB)")

    file_info = {
        "path": filepath,
        "name": source_name,
        "size_mb": round(size_mb, 2),
        "ext": filepath.suffix.lower(),
    }

    # ===== BƯỚC 2: OCR chỉ 300 trang đầu =====
    logger.info("━" * 50)
    logger.info(f"📄 BƯỚC 2: Marker OCR (chỉ {MAX_PAGES} trang đầu)")
    logger.info("━" * 50)

    from step2_digitize import _run_marker_batch, PAGES_PER_BATCH

    out_md = Path(config["paths"]["markdown_dir"])
    out_md.mkdir(parents=True, exist_ok=True)

    all_text = []
    all_images = {}
    num_batches = (MAX_PAGES + PAGES_PER_BATCH - 1) // PAGES_PER_BATCH

    t = time.time()
    for batch_idx in range(num_batches):
        start = batch_idx * PAGES_PER_BATCH
        end = min(start + PAGES_PER_BATCH, MAX_PAGES)
        page_range = list(range(start, end))

        logger.info(f"   📖 Batch {batch_idx + 1}/{num_batches}: trang {start}-{end - 1}")

        text, images = _run_marker_batch(str(filepath), page_range, config["marker"])
        all_text.append(text)

        if images:
            for img_name, img_data in images.items():
                all_images[f"batch{batch_idx}_{img_name}"] = img_data

        gc.collect()

    combined_text = "\n\n---\n\n".join(all_text)
    md_path = out_md / f"{source_name}.md"
    md_path.write_text(combined_text, encoding="utf-8")
    logger.info(f"✅ Bước 2 xong: {md_path} ({md_path.stat().st_size/1024:.1f} KB) trong {time.time()-t:.1f}s\n")

    # ===== BƯỚC 3: Làm sạch =====
    logger.info("━" * 50)
    logger.info("🧹 BƯỚC 3: Làm sạch (Qwen2.5-VL-3B)")
    logger.info("━" * 50)

    from step3_clean import clean
    digitize_results = [{"source": filepath, "markdown_path": md_path}]
    t = time.time()
    clean_results = clean(digitize_results, config["cleaning"], config["paths"]["cleaned_dir"])
    logger.info(f"⏱️  Bước 3 xong trong {time.time()-t:.1f}s\n")

    # ===== BƯỚC 4: Chunking =====
    logger.info("━" * 50)
    logger.info("✂️  BƯỚC 4: Chunking")
    logger.info("━" * 50)

    from step4_chunk import chunk
    t = time.time()
    chunks = chunk(clean_results, config["chunking"], config["paths"]["chunks_dir"])
    logger.info(f"⏱️  Bước 4 xong trong {time.time()-t:.1f}s\n")

    # ===== BƯỚC 5: Embedding =====
    logger.info("━" * 50)
    logger.info("🔢 BƯỚC 5: Embedding & ChromaDB")
    logger.info("━" * 50)

    from step5_embed import embed
    t = time.time()
    embed_stats = embed(chunks, config["embedding"], config["paths"]["chroma_dir"], config["paths"]["chunks_dir"])
    logger.info(f"⏱️  Bước 5 xong trong {time.time()-t:.1f}s\n")

    # ===== Tổng kết =====
    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("🎉 HOÀN THÀNH!")
    logger.info(f"⏱️  Tổng: {elapsed:.1f}s ({elapsed/60:.1f} phút)")
    logger.info(f"📄 File: {filepath.name} ({MAX_PAGES} trang)")
    logger.info(f"✂️  Chunks: {len(chunks)}")
    logger.info(f"🔢 Embedded: {embed_stats.get('embedded', 0)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
