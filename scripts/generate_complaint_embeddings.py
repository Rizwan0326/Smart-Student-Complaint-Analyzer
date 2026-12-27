"""Generate embeddings for complaints already stored in the database.

This command is idempotent. It does not delete complaints or duplicate
suggestions. It is not run automatically when the application starts.
"""

import argparse

from app import create_app
from app.models import Complaint
from ml.similarity import active_model_info, embedding_for_text, reset_similarity_cache


def main():
    parser = argparse.ArgumentParser(
        description="Cache embeddings for existing complaints."
    )
    parser.add_argument(
        "--config",
        default="development",
        help="Flask config name. Use development for the local database.",
    )
    args = parser.parse_args()
    app = create_app(args.config)
    reset_similarity_cache()
    with app.app_context():
        info = active_model_info()
        print("active_backend", info["backend"])
        print("model_name", info["model_name"])
        if info["error"]:
            print("model_error", info["error"])
        updated = 0
        for complaint in Complaint.query.order_by(Complaint.id).all():
            text = f"{complaint.title}. {complaint.description}"
            vector, _backend, _name, _version = embedding_for_text(
                text, complaint_id=complaint.id
            )
            if vector is not None:
                updated += 1
        print("complaints_processed", updated)


if __name__ == "__main__":
    main()
