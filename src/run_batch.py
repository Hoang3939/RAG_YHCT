"""
Resume pipeline: Clean → Chunk → Embed cho các file chưa xử lý.
Xử lý TỪNG FILE MỘT để tránh OOM, giải phóng VRAM giữa mỗi file.
"""
import logging
import sys
import time
import gc
from pathlib import Path

import yaml
import torch

def setup_logging():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"resume_{timestamp}.log"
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


def clean_single_file(md_path: Path, source: Path, config: dict, output_dir: Path):
    """Clean 1 file markdown, load/unload model mỗi lần để tránh VRAM leak."""
    logger = logging.getLogger(__name__)
    
    from step3_clean import _load_model, _clean_text_only, _clean_single_page, _split_text
    from qwen_vl_utils import process_vision_info
    
    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    max_new_tokens = config.get("max_new_tokens", 4096)
    max_chars = config.get("max_chars_per_chunk", 6000)
    
    # Load model
    model, processor = _load_model(config)
    
    try:
        ocr_text = md_path.read_text(encoding="utf-8")
        
        if source.suffix.lower() in image_extensions:
            cleaned_text = _clean_single_page(model, processor, str(source), ocr_text, max_new_tokens)
        else:
            cleaned_text = _clean_text_only(model, processor, ocr_text, max_new_tokens, max_chars=max_chars)
        
        cleaned_path = output_dir / md_path.name
        cleaned_path.write_text(cleaned_text, encoding="utf-8")
        logger.info(f"   ✅ Clean xong: {cleaned_path.name} ({cleaned_path.stat().st_size/1024:.1f} KB)")
        return cleaned_path
        
    except Exception as e:
        logger.error(f"   ❌ Lỗi clean: {e}")
        # Fallback: copy nguyên file OCR
        cleaned_path = output_dir / md_path.name
        cleaned_path.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
        logger.warning(f"   ⚠️ Fallback: copy nguyên file OCR → {cleaned_path.name}")
        return cleaned_path
    finally:
        # LUÔN giải phóng VRAM
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("   🗑️ Đã giải phóng VRAM")


def main():
    log_file = setup_logging()
    logger = logging.getLogger(__name__)
    config = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))

    logger.info("=" * 60)
    logger.info("🏥 YHCT RESUME PIPELINE — Clean → Chunk → Embed")
    logger.info("=" * 60)

    md_dir = Path(config["paths"]["markdown_dir"])
    cleaned_dir = Path(config["paths"]["cleaned_dir"])
    chunks_dir = Path(config["paths"]["chunks_dir"])
    raw_dir = Path(config["paths"]["raw_dir"])
    
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Tìm file markdown chưa clean
    all_md = sorted(md_dir.glob("*.md"))
    
    # Lọc bỏ file trong danh sách skip
    skip_files = set(config.get("cleaning", {}).get("skip_files", []))
    if skip_files:
        skipped = [f for f in all_md if f.stem in skip_files]
        all_md = [f for f in all_md if f.stem not in skip_files]
        if skipped:
            logger.info(f"⏭️ Bỏ qua {len(skipped)} file (trùng nội dung):")
            for f in skipped:
                logger.info(f"   - {f.name}")
    
    need_clean = [f for f in all_md if not (cleaned_dir / f.name).exists()]
    already_cleaned = [f for f in all_md if (cleaned_dir / f.name).exists()]
    
    logger.info(f"📂 Tổng file markdown: {len(all_md)}")
    logger.info(f"✅ Đã clean: {len(already_cleaned)}")
    for f in already_cleaned:
        logger.info(f"   - {f.name}")
    logger.info(f"🧹 Cần clean: {len(need_clean)}")
    for f in need_clean:
        logger.info(f"   - {f.name} ({f.stat().st_size/1024:.1f} KB)")
    logger.info("")

    start_time = time.time()

    # === CLEAN TỪNG FILE ===
    if need_clean:
        logger.info("━" * 50)
        logger.info(f"🧹 BƯỚC 3: Clean từng file ({len(need_clean)} file)")
        logger.info("━" * 50)

        for i, md_file in enumerate(need_clean, 1):
            logger.info(f"\n🧹 [{i}/{len(need_clean)}] Đang clean: {md_file.name}")
            
            # Tìm file source gốc trong raw
            stem = md_file.stem
            source = None
            for ext in [".pdf", ".png", ".jpg", ".jpeg", ".tiff"]:
                candidate = raw_dir / f"{stem}{ext}"
                if candidate.exists():
                    source = candidate
                    break
            if source is None:
                source = md_file  # fallback
            
            t = time.time()
            clean_single_file(md_file, source, config["cleaning"], cleaned_dir)
            logger.info(f"   ⏱️ {time.time()-t:.1f}s")

    # === CHUNK ===
    # Tìm file cleaned chưa chunk
    all_cleaned = sorted(cleaned_dir.glob("*.md"))
    need_chunk = [f for f in all_cleaned if not (chunks_dir / f"{f.stem}.json").exists()]

    if need_chunk:
        logger.info("\n" + "━" * 50)
        logger.info(f"✂️ BƯỚC 4: Chunking {len(need_chunk)} file")
        logger.info("━" * 50)

        from step4_chunk import chunk
        
        clean_results = []
        for f in need_chunk:
            source = raw_dir / f"{f.stem}.pdf"
            clean_results.append({
                "source": source if source.exists() else f,
                "cleaned_path": f,
            })
        
        t = time.time()
        all_chunks = chunk(clean_results, config["chunking"], config["paths"]["chunks_dir"])
        logger.info(f"⏱️ Bước 4 xong trong {time.time()-t:.1f}s\n")
    else:
        all_chunks = []

    # === EMBED ===
    # Nếu không có chunks mới (vì chunk đã xong trước đó), load lại từ JSON
    if not all_chunks:
        import json
        for json_file in sorted(chunks_dir.glob("*.json")):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    file_chunks = json.load(f)
                    all_chunks.extend(file_chunks)
            except Exception:
                pass
    
    if all_chunks:
        # Giải phóng VRAM triệt để trước khi load embedding model
        logger.info("\\n-- Giai phong VRAM truoc khi embed --")
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2)  # Cho GPU ổn định
        
        logger.info("━" * 50)
        logger.info(f"[Step 5] Embedding {len(all_chunks)} chunks")
        logger.info("━" * 50)

        from step5_embed import embed
        t = time.time()
        embed_stats = embed(all_chunks, config["embedding"], config["paths"]["chroma_dir"], config["paths"]["chunks_dir"])
        logger.info(f"Step 5 xong trong {time.time()-t:.1f}s\\n")

    # === TỔNG KẾT ===
    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("RESUME PIPELINE HOAN THANH!")
    logger.info(f"Tong: {elapsed:.1f}s ({elapsed/60:.1f} phut)")
    logger.info(f"Da clean: {len(need_clean)} file")
    logger.info(f"Chunks: {len(all_chunks) if all_chunks else 0}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
