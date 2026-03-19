"""
Step 5 only: Load existing chunk JSON files from data/chunks and embed to ChromaDB.
Usage: python src/step5_only.py
"""
import json
import logging
from pathlib import Path

import yaml

from step5_embed import embed


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def load_chunks(chunks_dir: Path) -> list[dict]:
    chunks: list[dict] = []
    for json_file in sorted(chunks_dir.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                chunks.extend(json.load(f))
        except Exception as exc:
            logging.warning("Skip %s: %s", json_file.name, exc)
    return chunks


def main():
    setup_logging()
    project_root = Path(__file__).resolve().parent.parent
    config = yaml.safe_load(open(project_root / "src" / "config.yaml", "r", encoding="utf-8"))

    chunks_dir = project_root / config["paths"]["chunks_dir"]
    chroma_dir = str(project_root / config["paths"]["chroma_dir"])

    logging.info("Loading chunk JSONs from %s", chunks_dir)
    chunks = load_chunks(chunks_dir)
    if not chunks:
        logging.error("No chunks found in %s", chunks_dir)
        return

    logging.info("Loaded %d chunks. Running embedding...", len(chunks))
    embed_stats = embed(chunks, config["embedding"], chroma_dir, str(chunks_dir))
    logging.info("Done. Embedded %s chunks.", embed_stats.get("embedded", 0))


if __name__ == "__main__":
    main()
