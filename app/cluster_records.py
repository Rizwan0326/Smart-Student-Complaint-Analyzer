"""Persist clustering runs without publishing a partial result."""

import json
import logging
from datetime import datetime, timezone

from app.models import (
    ClusteringRun,
    Complaint,
    ComplaintCluster,
    ComplaintClusterAssignment,
    db,
)
from ml.clustering import dumps, run_clustering_analysis

logger = logging.getLogger(__name__)


def latest_completed_run():
    return (
        ClusteringRun.query.filter_by(status="completed")
        .order_by(ClusteringRun.completed_at.desc(), ClusteringRun.id.desc())
        .first()
    )


def running_run():
    return ClusteringRun.query.filter_by(status="running").first()


def clustering_summary():
    """Compact dashboard facts from the latest completed run."""
    run = latest_completed_run()
    total = Complaint.query.count()
    if run is None:
        return {
            "run": None,
            "analyzed": 0,
            "clusters": 0,
            "optimal_k": None,
            "silhouette": None,
            "largest": None,
            "new_complaints": total,
            "empty": True,
        }
    clusters = (
        ComplaintCluster.query.filter_by(run_id=run.id)
        .order_by(ComplaintCluster.size.desc())
        .all()
    )
    assigned_ids = {
        row.complaint_id
        for row in ComplaintClusterAssignment.query.filter_by(run_id=run.id).all()
    }
    current_ids = {row.id for row in Complaint.query.with_entities(Complaint.id).all()}
    return {
        "run": run,
        "analyzed": run.complaint_count or 0,
        "clusters": len(clusters),
        "optimal_k": run.selected_k,
        "silhouette": run.silhouette,
        "largest": clusters[0] if clusters else None,
        "new_complaints": len(current_ids - assigned_ids),
        "empty": False,
        "cluster_rows": clusters,
    }


def execute_clustering_run(manual_k=None, persist=True, generate_missing=True):
    """Run clustering and publish results only after the full calculation succeeds."""
    if persist and running_run() is not None:
        return {"ok": False, "error": "A clustering run is already in progress."}

    run = None
    if persist:
        run = ClusteringRun(status="running")
        db.session.add(run)
        db.session.commit()

    try:
        # Invoke the embedding/K-Means pipeline, then persist its run and cluster results.
        complaints = Complaint.query.order_by(Complaint.id).all()
        result = run_clustering_analysis(
            complaints,
            manual_k=manual_k,
            generate_missing=generate_missing,
            persist_cache=persist,
        )
        if not result.get("ok"):
            if persist and run is not None:
                run.status = "failed"
                run.error_message = result.get("error") or "Clustering failed."
                run.completed_at = datetime.now(timezone.utc)
                db.session.commit()
            return result

        if not persist:
            return result

        prepared = result["prepared"]
        embedded = result["embedded"]
        metrics = result["metrics"]
        selection = result["selection"]
        run.selected_k = selection["k"]
        run.selection_method = selection["method"]
        run.embedding_backend = embedded["backend"]
        run.embedding_model = embedded["model_name"]
        run.model_version = embedded["model_version"]
        assigned_count = len(result.get("assignments") or [])
        run.complaint_count = assigned_count
        run.excluded_count = prepared["excluded_count"]
        run.silhouette = metrics["silhouette"]
        run.davies_bouldin = metrics["davies_bouldin"]
        run.calinski_harabasz = metrics["calinski_harabasz"]
        run.inertia = metrics["inertia"]
        run.iterations = metrics["iterations"]
        run.execution_time = metrics["execution_time"]
        run.elbow_k = selection.get("elbow_k")
        run.warning = result.get("warning") or None
        run.explanation = selection.get("explanation")
        run.metrics_json = dumps(
            {
                "elbow": selection.get("elbow") or [],
                "silhouette_curve": selection.get("silhouette") or [],
                "cluster_sizes": metrics.get("cluster_sizes") or {},
                "projection": result.get("projection"),
                "kmeans": result.get("kmeans"),
                "included_count": prepared["included_count"],
                "excluded_count": prepared["excluded_count"],
                "missing_embedding_count": prepared.get("missing_embedding_count") or 0,
                "assigned_count": assigned_count,
                "dimensions": embedded.get("dimensions"),
            }
        )
        cluster_rows = {}
        for cluster in result["clusters"]:
            row = ComplaintCluster(
                run_id=run.id,
                cluster_index=cluster["cluster_index"],
                generated_name=cluster["generated_name"],
                keywords=dumps(cluster["keywords"]),
                centroid=dumps(cluster["centroid"]),
                size=cluster["size"],
                average_distance=cluster["average_distance"],
                silhouette=cluster["silhouette"],
                representative_ids=dumps(cluster["representative_ids"]),
            )
            db.session.add(row)
            db.session.flush()
            cluster_rows[cluster["cluster_index"]] = row
        for assignment in result["assignments"]:
            db.session.add(
                ComplaintClusterAssignment(
                    run_id=run.id,
                    cluster_id=cluster_rows[assignment["cluster_index"]].id,
                    complaint_id=assignment["complaint_id"],
                    distance=assignment["distance"],
                    silhouette=assignment["silhouette"],
                    pca_x=assignment["pca_x"],
                    pca_y=assignment["pca_y"],
                )
            )
        run.status = "completed"
        run.completed_at = datetime.now(timezone.utc)
        db.session.commit()
        result["run_id"] = run.id
        return result
    except Exception as exc:
        logger.exception("Clustering run failed")
        db.session.rollback()
        if persist and run is not None:
            failed = db.session.get(ClusteringRun, run.id)
            if failed is not None:
                failed.status = "failed"
                failed.error_message = str(exc)
                failed.completed_at = datetime.now(timezone.utc)
                db.session.commit()
        return {"ok": False, "error": "Clustering failed and no partial results were published."}


def cluster_insights(run):
    """Factual insights calculated from stored assignments."""
    if run is None:
        return []
    clusters = ComplaintCluster.query.filter_by(run_id=run.id).all()
    assignments = ComplaintClusterAssignment.query.filter_by(run_id=run.id).all()
    if not clusters or not assignments:
        return []
    by_cluster = {cluster.id: [] for cluster in clusters}
    for row in assignments:
        by_cluster.setdefault(row.cluster_id, []).append(row)
    insights = []
    largest = max(clusters, key=lambda item: item.size)
    insights.append(
        f"The largest recurring group is {largest.display_name} with {largest.size} complaints."
    )
    unresolved = []
    high = []
    departments = {}
    total = len(assignments)
    for cluster in clusters:
        rows = by_cluster.get(cluster.id) or []
        open_count = 0
        high_count = 0
        for assignment in rows:
            complaint = assignment.complaint
            if complaint is None:
                continue
            if complaint.status in {"Pending", "In Progress"}:
                open_count += 1
            if complaint.priority == "High":
                high_count += 1
            departments[complaint.department] = departments.get(complaint.department, 0) + 1
        unresolved.append((cluster, open_count))
        high.append((cluster, high_count))
        percent = round((cluster.size / total) * 100, 1) if total else 0
        insights.append(
            f"{cluster.display_name} contains {percent}% of the analyzed complaints."
        )
    most_open = max(unresolved, key=lambda item: item[1])
    most_high = max(high, key=lambda item: item[1])
    insights.append(
        f"{most_open[0].display_name} has the most unresolved complaints ({most_open[1]})."
    )
    insights.append(
        f"{most_high[0].display_name} has the most high-priority complaints ({most_high[1]})."
    )
    if departments:
        top_dept = max(departments, key=departments.get)
        insights.append(
            f"{top_dept} is the most affected department in this run ({departments[top_dept]} complaints)."
        )
    return insights
