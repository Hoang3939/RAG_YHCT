"""
YHCT Pipeline Runner - Quy trình số hóa sách Y Học Cổ Truyền
=============================================================

Chạy tuần tự các bước, mỗi bước tạo output kiểm tra được:
  Bước 1:  Thu thập & validate file đầu vào
  Bước 2:  Marker OCR → data/markdown/*.md
  Bước 2b: Làm nét ảnh (OpenCV)
  Bước 3:  Qwen2.5-VL-3B làm sạch → data/cleaned/*.md
  Bước 3b: Pandoc → data/epub/*.epub
  Bước 4:  Chunking → data/chunks/*.json + *_preview.md
  Bước 5:  Embedding → data/chroma_db/ + embedding_report.md
  Callback: Upload EPUB → Supabase + cập nhật DB

Sử dụng:
  python pipeline.py                          # Chạy full pipeline
  python pipeline.py --step 2                 # Chạy riêng bước 2
  python pipeline.py --step 2 --step 3        # Chạy bước 2 và 3
  python pipeline.py --ebook-id <uuid>        # Truyền ebookId cho metadata
  python pipeline.py --job-id <uuid>          # Truyền jobId cho callback
  python pipeline.py --config my.yaml         # Dùng config khác
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import yaml


def setup_logging():
    """Cấu hình logging ra console + file."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"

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


def load_config(config_path: str) -> dict:
    """Đọc file config YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_step1(config: dict) -> list[dict]:
    """Bước 1: Thu thập & validate."""
    from step1_ingest import ingest
    return ingest(config["paths"]["raw_dir"])


def run_step2(files: list[dict], config: dict) -> list[dict]:
    """Bước 2: Marker OCR."""
    from step2_digitize import digitize
    return digitize(files, config["marker"], config["paths"]["markdown_dir"])


def run_step3(digitize_results: list[dict], config: dict) -> list[dict]:
    """Bước 3: Làm sạch."""
    from step3_clean import clean
    return clean(digitize_results, config["cleaning"], config["paths"]["cleaned_dir"])


def run_step4(clean_results: list[dict], config: dict) -> list[dict]:
    """Bước 4: Chunking."""
    from step4_chunk import chunk
    return chunk(clean_results, config["chunking"], config["paths"]["chunks_dir"])


def run_step5(chunks: list[dict], config: dict) -> dict:
    """Bước 5: Embedding + ChromaDB."""
    from step5_embed import embed
    return embed(
        chunks, config["embedding"],
        config["paths"]["chroma_dir"],
        config["paths"]["chunks_dir"],
    )


def run_step2b(config: dict) -> dict:
    """Bước 2b: Làm nét ảnh (OpenCV Unsharp Mask)."""
    from image_enhance import sharpen_all_books
    return sharpen_all_books(
        config["paths"]["markdown_dir"],
        amount=config.get("image_enhance", {}).get("amount", 1.5),
        denoise=config.get("image_enhance", {}).get("denoise", True),
    )


def run_step3b(clean_results: list[dict], config: dict) -> list[dict]:
    """Bước 3b: Pandoc → EPUB."""
    from step3b_epub import build_epub
    return build_epub(
        clean_results,
        config.get("epub", {}),
        config["paths"]["epub_dir"],
        config["paths"]["markdown_dir"],
    )


def run_callback(epub_results: list[dict], ebook_id: str | None, job_id: str | None) -> dict:
    """Callback: Upload EPUB → Supabase & cập nhật DB."""
    from callback import run_callback as _run_callback
    return _run_callback(epub_results, ebook_id, job_id)


def main():
    parser = argparse.ArgumentParser(
        description="YHCT Pipeline - Số hóa sách Y Học Cổ Truyền",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Đường dẫn file config (mặc định: config.yaml)",
    )
    parser.add_argument(
        "--step", type=int, action="append",
        help="Chạy riêng bước cụ thể (1-5). Có thể dùng nhiều lần.",
    )
    parser.add_argument(
        "--ebook-id", type=str, default=None,
        help="UUID của ebook trong SQL Server (để gắn vào metadata chunk).",
    )
    parser.add_argument(
        "--job-id", type=str, default=None,
        help="UUID của pipeline job (để callback cập nhật status).",
    )
    args = parser.parse_args()

    log_file = setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("🏥 YHCT PIPELINE - Số hóa sách Y Học Cổ Truyền")
    logger.info("=" * 60)
    logger.info(f"📝 Log file: {log_file}")

    # Load config
    config = load_config(args.config)
    logger.info(f"⚙️  Config: {args.config}")

    # Xác định bước cần chạy
    steps = sorted(set(args.step)) if args.step else [1, 2, 3, 4, 5]
    logger.info(f"📋 Các bước sẽ chạy: {steps}")
    if args.ebook_id:
        logger.info(f"📚 Ebook ID: {args.ebook_id}")
        # Inject ebookId vào chunking config
        config.setdefault("chunking", {})["ebook_id"] = args.ebook_id
    if args.job_id:
        logger.info(f"🔧 Job ID: {args.job_id}")
    logger.info("")

    start_time = time.time()

    # State giữa các bước
    files = None
    digitize_results = None
    clean_results = None
    epub_results = None
    chunks = None
    embed_stats = None

    try:
        # ----- Bước 1 -----
        if 1 in steps:
            logger.info("━" * 50)
            logger.info("📂 BƯỚC 1: Thu thập & Validate đầu vào")
            logger.info("━" * 50)
            t = time.time()
            files = run_step1(config)
            logger.info(f"⏱️  Bước 1 hoàn thành trong {time.time()-t:.1f}s\n")

            if not files:
                logger.error("❌ Không có file nào để xử lý. Dừng pipeline.")
                return

        # ----- Bước 2 -----
        if 2 in steps:
            logger.info("━" * 50)
            logger.info("📄 BƯỚC 2: Marker OCR → Markdown")
            logger.info("━" * 50)
            
            if files is None:
                files = run_step1(config)
                if not files:
                    logger.error("❌ Không có file nào. Dừng.")
                    return
            
            t = time.time()
            digitize_results = run_step2(files, config)
            logger.info(f"⏱️  Bước 2 hoàn thành trong {time.time()-t:.1f}s\n")

        # ----- Bước 2b: Làm nét ảnh -----
        if 2 in steps or (not args.step):
            logger.info("━" * 50)
            logger.info("🖼️  BƯỚC 2b: Làm nét ảnh (OpenCV)")
            logger.info("━" * 50)
            t = time.time()
            enhance_stats = run_step2b(config)
            logger.info(f"⏱️  Bước 2b hoàn thành trong {time.time()-t:.1f}s\n")

        # ----- Bước 3 -----
        if 3 in steps:
            logger.info("━" * 50)
            logger.info("🧹 BƯỚC 3: Làm sạch (Qwen2.5-VL-3B)")
            logger.info("━" * 50)
            
            if digitize_results is None:
                # Tải lại từ data/markdown/
                digitize_results = _load_existing_markdown(config)
                if not digitize_results:
                    logger.error("❌ Không có file markdown. Chạy bước 2 trước.")
                    return
            
            t = time.time()
            clean_results = run_step3(digitize_results, config)
            logger.info(f"⏱️  Bước 3 hoàn thành trong {time.time()-t:.1f}s\n")

        # ----- Bước 3b: EPUB Generation -----
        if 3 in steps or (not args.step):
            logger.info("━" * 50)
            logger.info("📘 BƯỚC 3b: Đóng gói EPUB (Pandoc)")
            logger.info("━" * 50)

            if clean_results is None:
                clean_results = _load_existing_cleaned(config)

            t = time.time()
            epub_results = run_step3b(clean_results, config)
            logger.info(f"⏱️  Bước 3b hoàn thành trong {time.time()-t:.1f}s\n")

            # Callback: Upload EPUB lên Supabase
            if epub_results and (args.ebook_id or args.job_id):
                logger.info("━" * 50)
                logger.info("☁️  CALLBACK: Upload EPUB → Supabase")
                logger.info("━" * 50)
                t = time.time()
                run_callback(epub_results, args.ebook_id, args.job_id)
                logger.info(f"⏱️  Callback hoàn thành trong {time.time()-t:.1f}s\n")

        # ----- Bước 4 -----
        if 4 in steps:
            logger.info("━" * 50)
            logger.info("✂️  BƯỚC 4: Phân mảnh (Chunking)")
            logger.info("━" * 50)
            
            if clean_results is None:
                clean_results = _load_existing_cleaned(config)
                if not clean_results:
                    logger.error("❌ Không có file cleaned. Chạy bước 3 trước.")
                    return
            
            t = time.time()
            chunks = run_step4(clean_results, config)
            logger.info(f"⏱️  Bước 4 hoàn thành trong {time.time()-t:.1f}s\n")

        # ----- Bước 5 -----
        if 5 in steps:
            logger.info("━" * 50)
            logger.info("🔢 BƯỚC 5: Embedding & ChromaDB")
            logger.info("━" * 50)
            
            if chunks is None:
                chunks = _load_existing_chunks(config)
                if not chunks:
                    logger.error("❌ Không có chunks. Chạy bước 4 trước.")
                    return
            
            t = time.time()
            embed_stats = run_step5(chunks, config)
            logger.info(f"⏱️  Bước 5 hoàn thành trong {time.time()-t:.1f}s\n")

    except KeyboardInterrupt:
        logger.warning("\n⚠️  Pipeline bị dừng bởi người dùng (Ctrl+C)")
        return
    except Exception as e:
        logger.error(f"\n❌ Pipeline lỗi: {e}", exc_info=True)
        raise

    # ----- Tổng kết -----
    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("🎉 PIPELINE HOÀN THÀNH!")
    logger.info(f"⏱️  Tổng thời gian: {elapsed:.1f}s ({elapsed/60:.1f} phút)")
    logger.info("")
    logger.info("📁 Output có thể kiểm tra:")
    logger.info(f"   📄 OCR Markdown:      data/markdown/*.md")
    logger.info(f"   🖼️  Ảnh đã làm nét:    data/markdown/*/")
    logger.info(f"   🧹 Text đã sửa:       data/cleaned/*.md")
    logger.info(f"   📘 EPUB:              data/epub/*.epub")
    logger.info(f"   ✂️  Chunks preview:     data/chunks/*_preview.md")
    logger.info(f"   📊 Chunks JSON:        data/chunks/*.json")
    logger.info(f"   🔍 Embedding report:   data/chunks/embedding_report.md")
    logger.info(f"   💾 ChromaDB:           data/chroma_db/")
    logger.info("=" * 60)


def _load_existing_markdown(config: dict) -> list[dict]:
    """Tải lại kết quả bước 2 từ file .md đã có."""
    md_dir = Path(config["paths"]["markdown_dir"])
    skip_files = set(config.get("cleaning", {}).get("skip_files", []))
    results = []
    for md_file in sorted(md_dir.glob("*.md")):
        if md_file.stem in skip_files:
            continue
        raw_dir = Path(config["paths"]["raw_dir"])
        # Tìm file gốc tương ứng
        source = None
        for ext in [".pdf", ".png", ".jpg", ".jpeg", ".tiff"]:
            candidate = raw_dir / f"{md_file.stem}{ext}"
            if candidate.exists():
                source = candidate
                break
        results.append({
            "source": source or md_file,
            "markdown_path": md_file,
        })
    return results


def _load_existing_cleaned(config: dict) -> list[dict]:
    """Tải lại kết quả bước 3 từ file .md đã có."""
    cleaned_dir = Path(config["paths"]["cleaned_dir"])
    results = []
    for cleaned_file in sorted(cleaned_dir.glob("*.md")):
        results.append({
            "source": cleaned_file,
            "markdown_path": cleaned_file,
            "cleaned_path": cleaned_file,
        })
    return results


def _load_existing_chunks(config: dict) -> list[dict]:
    """Tải lại kết quả bước 4 từ file .json đã có."""
    import json
    chunks_dir = Path(config["paths"]["chunks_dir"])
    all_chunks = []
    for json_file in sorted(chunks_dir.glob("*.json")):
        if json_file.name == "embedding_report.md":
            continue
        with open(json_file, "r", encoding="utf-8") as f:
            file_chunks = json.load(f)
            all_chunks.extend(file_chunks)
    return all_chunks


if __name__ == "__main__":
    main()
