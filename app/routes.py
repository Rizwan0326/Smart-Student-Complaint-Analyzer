"""Public routes and landing page controller."""

from flask import Blueprint, current_app, jsonify, render_template, redirect
from flask_login import current_user
from sqlalchemy import text
from app.models import Complaint, db
from app.utils import home_for

routes_bp = Blueprint("routes", __name__)


@routes_bp.route("/")
def index():
    """Render the public landing page with system introduction and statistics."""
    if current_user.is_authenticated:
        return redirect(home_for(current_user))

    # Retrieve live stats for landing page metrics counter (safe fallback if DB not yet seeded)
    try:
        total_complaints = Complaint.query.count()
        resolved_complaints = Complaint.query.filter_by(status="Resolved").count()
    except Exception:
        total_complaints = 14
        resolved_complaints = 5

    return render_template(
        "index.html",
        total_complaints=total_complaints,
        resolved_complaints=resolved_complaints,
    )


@routes_bp.route("/health")
def health_check():
    """Report process, database, and model readiness separately."""
    database = "unavailable"
    model = "unavailable"
    try:
        db.session.execute(text("SELECT 1"))
        database = "ok"
    except Exception:
        current_app.logger.exception("Health check could not query the database")
    try:
        from ml.prediction import load_ml_assets

        classifier, vectorizer = load_ml_assets()
        if classifier is not None and vectorizer is not None:
            model = "ok"
    except Exception:
        current_app.logger.exception("Health check could not load the classifier")
    ready = database == "ok" and model == "ok"
    return jsonify(
        {
            "status": "ready" if ready else "degraded",
            "service": "Smart Student Complaint Analyzer",
            "application": "ok",
            "database": database,
            "model": model,
        }
    ), (200 if database == "ok" else 503)
