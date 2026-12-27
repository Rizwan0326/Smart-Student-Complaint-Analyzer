"""Run complaint clustering from the command line.

Dry-run mode calculates results and does not write clustering rows.
This command is not started automatically with the web application.
"""

import argparse
import json

from app import create_app
from app.cluster_records import execute_clustering_run
from app.models import Complaint
from ml.clustering import run_clustering_analysis
from ml.similarity import active_model_info, reset_similarity_cache


def main():
    parser = argparse.ArgumentParser(description="Cluster stored complaints.")
    parser.add_argument("--config", default="development")
    parser.add_argument("--k", type=int, default=None, help="Manual K. Omit for automatic selection.")
    parser.add_argument("--dry-run", action="store_true", help="Calculate only. Do not save a clustering run.")
    parser.add_argument(
        "--reuse-embeddings",
        action="store_true",
        help="Use cached embeddings and skip generating missing ones.",
    )
    args = parser.parse_args()
    app = create_app(args.config)
    reset_similarity_cache()
    with app.app_context():
        info = active_model_info()
        print("active_backend", info["backend"])
        print("model_name", info["model_name"])
        if args.dry_run:
            complaints = Complaint.query.order_by(Complaint.id).all()
            result = run_clustering_analysis(
                complaints,
                manual_k=args.k,
                generate_missing=not args.reuse_embeddings,
                persist_cache=False,
            )
        else:
            result = execute_clustering_run(
                manual_k=args.k,
                persist=True,
                generate_missing=not args.reuse_embeddings,
            )
        print("ok", result.get("ok"))
        if not result.get("ok"):
            print("error", result.get("error"))
            return
        selection = result.get("selection") or {}
        metrics = result.get("metrics") or {}
        print("selected_k", selection.get("k"))
        print("method", selection.get("method"))
        print("explanation", selection.get("explanation"))
        if result.get("warning"):
            print("warning", result.get("warning"))
        prepared = result.get("prepared") or {}
        if prepared:
            print("included", prepared.get("included_count"))
            print("excluded", prepared.get("excluded_count"))
            print("missing_embeddings", prepared.get("missing_embedding_count") or 0)
            print("assigned", prepared.get("assigned_count") or len(result.get("assignments") or []))
        print("metrics", json.dumps(metrics, indent=2))
        print("elbow", json.dumps(selection.get("elbow") or [], indent=2))
        print("silhouette", json.dumps(selection.get("silhouette") or [], indent=2))
        for cluster in result.get("clusters") or []:
            print(
                "cluster",
                cluster["cluster_index"] + 1,
                cluster["generated_name"],
                cluster["size"],
            )


if __name__ == "__main__":
    main()
