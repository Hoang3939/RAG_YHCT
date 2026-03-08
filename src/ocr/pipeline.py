import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SRC_DIR / "config.yaml"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def setup_logging() -> Path:
    log_dir = SRC_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(str(log_file), encoding="utf-8")],
    )
    return log_file


def load_config(config_path: str) -> dict:
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        candidate = (Path.cwd() / cfg_path).resolve()
        cfg_path = candidate if candidate.exists() else DEFAULT_CONFIG_PATH

    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for key, value in config.get("paths", {}).items():
        p = Path(value)
        if not p.is_absolute():
            config["paths"][key] = str((SRC_DIR / p).resolve())
    config["_meta"] = {"config_path": str(cfg_path.resolve())}
    return config


def run_step1(config: dict) -> list[dict]:
    from ocr.step1_ingest import ingest

    return ingest(config["paths"]["raw_dir"])


def run_step2(files: list[dict], config: dict) -> list[dict]:
    from ocr.step2_digitize import digitize

    return digitize(files, config["marker"], config["paths"]["markdown_dir"])


def run_step3(digitize_results: list[dict], config: dict) -> list[dict]:
    from ocr.step3_clean import clean

    return clean(digitize_results, config["cleaning"], config["paths"]["cleaned_dir"])


def run_step4(clean_results: list[dict], config: dict) -> list[dict]:
    from ocr.step4_chunk import chunk

    return chunk(clean_results, config["chunking"], config["paths"]["chunks_dir"])


def run_step5(chunks: list[dict], config: dict) -> dict:
    from ocr.step5_embed import embed

    return embed(chunks, config["embedding"], config["paths"]["chroma_dir"], config["paths"]["chunks_dir"])


def _load_existing_markdown(config: dict) -> list[dict]:
    md_dir = Path(config["paths"]["markdown_dir"])
    raw_dir = Path(config["paths"]["raw_dir"])
    skip_files = set(config.get("cleaning", {}).get("skip_files", []))
    results = []
    for md_file in sorted(md_dir.glob("*.md")):
        if md_file.stem in skip_files:
            continue
        source = next(
            (
                raw_dir / f"{md_file.stem}{ext}"
                for ext in [".pdf", ".png", ".jpg", ".jpeg", ".tiff"]
                if (raw_dir / f"{md_file.stem}{ext}").exists()
            ),
            md_file,
        )
        results.append({"source": source, "markdown_path": md_file})
    return results


def _load_existing_cleaned(config: dict) -> list[dict]:
    cleaned_dir = Path(config["paths"]["cleaned_dir"])
    return [{"source": p, "markdown_path": p, "cleaned_path": p} for p in sorted(cleaned_dir.glob("*.md"))]


def _load_existing_chunks(config: dict) -> list[dict]:
    import json

    chunks = []
    for json_file in sorted(Path(config["paths"]["chunks_dir"]).glob("*.json")):
        chunks.extend(json.loads(json_file.read_text(encoding="utf-8")))
    return chunks


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="YHCT offline pipeline")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--step", type=int, action="append")
    args = parser.parse_args(argv)

    logger = logging.getLogger(__name__)
    logger.info(f"Log: {setup_logging()}")
    config = load_config(args.config)
    logger.info(f"Config: {config['_meta']['config_path']}")

    steps = sorted(set(args.step)) if args.step else [1, 2, 3, 4, 5]
    files = digitize_results = clean_results = chunks = None

    if 1 in steps:
        files = run_step1(config)
        if not files:
            logger.error("Khong co file dau vao")
            return
    if 2 in steps:
        files = files or run_step1(config)
        digitize_results = run_step2(files, config)
    if 3 in steps:
        digitize_results = digitize_results or _load_existing_markdown(config)
        if not digitize_results:
            logger.error("Khong co markdown")
            return
        clean_results = run_step3(digitize_results, config)
    if 4 in steps:
        clean_results = clean_results or _load_existing_cleaned(config)
        if not clean_results:
            logger.error("Khong co cleaned")
            return
        chunks = run_step4(clean_results, config)
    if 5 in steps:
        chunks = chunks or _load_existing_chunks(config)
        if not chunks:
            logger.error("Khong co chunks")
            return
        run_step5(chunks, config)


if __name__ == "__main__":
    main()
