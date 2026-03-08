"""Run offline pipeline for a single file with page limit."""
import gc
import logging
import sys
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SRC_DIR / "config.yaml"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def setup_logging() -> None:
    log_dir = SRC_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config() -> dict:
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for key, value in config.get("paths", {}).items():
        p = Path(value)
        if not p.is_absolute():
            config["paths"][key] = str((SRC_DIR / p).resolve())
    return config


def main():
    from ocr.step2_digitize import PAGES_PER_BATCH, _run_marker_batch
    from ocr.step3_clean import clean
    from ocr.step4_chunk import chunk
    from ocr.step5_embed import embed

    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_config()

    pdf_file = SRC_DIR / "data" / "raw" / "[non-ocr] Nam Y Nghiem Phuong.pdf"
    max_pages = 300

    if not pdf_file.exists():
        logger.error(f"File khong ton tai: {pdf_file}")
        return

    out_md = Path(config["paths"]["markdown_dir"])
    out_md.mkdir(parents=True, exist_ok=True)

    all_text = []
    num_batches = (max_pages + PAGES_PER_BATCH - 1) // PAGES_PER_BATCH
    for batch_idx in range(num_batches):
        start = batch_idx * PAGES_PER_BATCH
        end = min(start + PAGES_PER_BATCH, max_pages)
        text, _ = _run_marker_batch(str(pdf_file), list(range(start, end)), config["marker"])
        all_text.append(text)
        gc.collect()

    md_path = out_md / f"{pdf_file.stem}.md"
    md_path.write_text("\n\n---\n\n".join(all_text), encoding="utf-8")

    digitize_results = [{"source": pdf_file, "markdown_path": md_path}]
    clean_results = clean(digitize_results, config["cleaning"], config["paths"]["cleaned_dir"])
    chunks = chunk(clean_results, config["chunking"], config["paths"]["chunks_dir"])
    stats = embed(chunks, config["embedding"], config["paths"]["chroma_dir"], config["paths"]["chunks_dir"])
    logger.info(f"Done. Embedded: {stats.get('embedded', 0)}")


if __name__ == "__main__":
    main()
