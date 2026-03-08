import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="YHCT CLI")
    sub = parser.add_subparsers(dest="phase", required=True)

    offline = sub.add_parser("offline", help="Run offline OCR pipeline")
    offline.add_argument("--config", default=str(SRC_DIR / "config.yaml"))
    offline.add_argument("--step", type=int, action="append", help="Specific steps 1-5")

    sub.add_parser("online", help="Run online RAG query app")

    args = parser.parse_args(argv)

    if args.phase == "offline":
        from ocr.pipeline import main as offline_main

        forwarded = ["--config", args.config]
        if args.step:
            for s in args.step:
                forwarded.extend(["--step", str(s)])
        offline_main(forwarded)
    else:
        from rag.app import main as online_main

        online_main()


if __name__ == "__main__":
    main()
