"""Analyze stored complaints for named entities.

This command is not started with the web application. Dry-run mode does not
write entity records. Administrator corrections stay in place.
"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from app.ner_records import analyze_existing_entities
from ml.ner_detection import model_info, reset_ner_cache


def main():
    parser = argparse.ArgumentParser(description="Analyze stored complaint entities.")
    parser.add_argument("--config", default="development")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--missing-only", action="store_true", help="Analyze missing results (default).")
    mode.add_argument("--all", action="store_true", help="Re-analyze every complaint.")
    parser.add_argument("--reanalyze-version", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    app = create_app(args.config)
    reset_ner_cache()
    with app.app_context():
        info = model_info()
        print("model_name", info["model_name"])
        print("available", info["available"])
        if not info["available"]:
            print("error", info["error"])
        result = analyze_existing_entities(
            missing_only=not args.all,
            reanalyze_version=args.reanalyze_version,
            dry_run=args.dry_run,
            batch_size=max(1, args.batch_size),
            reanalyze_all=args.all,
        )
        print("ok", result.get("ok"))
        for key in ("dry_run", "pending", "processed", "skipped", "failed", "error"):
            if key in result:
                print(key, result[key])
        return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
