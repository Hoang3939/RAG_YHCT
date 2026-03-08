"""Resume pipeline: clean -> chunk -> embed remaining files."""
import gc
import logging
import sys
from pathlib import Path

import torch
import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SRC_DIR / "config.yaml"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_config() -> dict:
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for key, value in config.get("paths", {}).items():
        p = Path(value)
        if not p.is_absolute():
            config["paths"][key] = str((SRC_DIR / p).resolve())
    return config


def clean_single_file(md_path: Path, source: Path, config: dict, output_dir: Path):
    from ocr.step3_clean import _clean_single_page, _clean_text_only, _load_model

    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    model, processor = _load_model(config)
    try:
        ocr_text = md_path.read_text(encoding="utf-8")
        if source.suffix.lower() in image_extensions:
            cleaned_text = _clean_single_page(model, processor, str(source), ocr_text, config.get("max_new_tokens", 4096))
        else:
            cleaned_text = _clean_text_only(model, processor, ocr_text, config.get("max_new_tokens", 4096), max_chars=config.get("max_chars_per_chunk", 6000))
        cleaned_path = output_dir / md_path.name
        cleaned_path.write_text(cleaned_text, encoding="utf-8")
        return cleaned_path
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    from ocr.step4_chunk import chunk
    from ocr.step5_embed import embed

    config = load_config()
    md_dir = Path(config["paths"]["markdown_dir"])
    cleaned_dir = Path(config["paths"]["cleaned_dir"])
    chunks_dir = Path(config["paths"]["chunks_dir"])
    raw_dir = Path(config["paths"]["raw_dir"])

    cleaned_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    all_md = sorted(md_dir.glob("*.md"))
    skip_files = set(config.get("cleaning", {}).get("skip_files", []))
    all_md = [f for f in all_md if f.stem not in skip_files]

    for md_file in [f for f in all_md if not (cleaned_dir / f.name).exists()]:
        source = next((raw_dir / f"{md_file.stem}{ext}" for ext in [".pdf", ".png", ".jpg", ".jpeg", ".tiff"] if (raw_dir / f"{md_file.stem}{ext}").exists()), md_file)
        clean_single_file(md_file, source, config["cleaning"], cleaned_dir)

    need_chunk = [f for f in sorted(cleaned_dir.glob("*.md")) if not (chunks_dir / f"{f.stem}.json").exists()]
    all_chunks = chunk([{"source": f, "cleaned_path": f} for f in need_chunk], config["chunking"], config["paths"]["chunks_dir"]) if need_chunk else []

    if all_chunks:
        embed(all_chunks, config["embedding"], config["paths"]["chroma_dir"], config["paths"]["chunks_dir"])


if __name__ == "__main__":
    main()
