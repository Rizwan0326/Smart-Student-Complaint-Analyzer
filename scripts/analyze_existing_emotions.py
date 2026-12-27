"""Analyze stored complaints for emotion labels.

This command is not started with the web application. Dry-run mode does not
write emotion results.
"""

import argparse

from app import create_app
from app.emotion_records import analyze_existing_complaints
from ml.emotion_detection import model_info, reset_emotion_cache


def main():
    parser = argparse.ArgumentParser(description="Analyze stored complaint emotions.")
    parser.add_argument("--config", default="development")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--missing-only", action="store_true", default=True)
    parser.add_argument("--all", action="store_true", help="Re-analyze every complaint.")
    parser.add_argument("--reanalyze-version", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    app = create_app(args.config)
    reset_emotion_cache()
    with app.app_context():
        info = model_info()
        print("model_name", info["model_name"])
        print("available", info["available"])
        if not info["available"]:
            print("error", info["error"])
        result = analyze_existing_complaints(
            missing_only=not args.all,
            reanalyze_version=args.reanalyze_version,
            dry_run=args.dry_run,
            batch_size=max(1, args.batch_size),
        )
        print("ok", result.get("ok"))
        for key in ("dry_run", "pending", "processed", "skipped", "failed", "error"):
            if key in result:
                print(key, result[key])


if __name__ == "__main__":
    main()
