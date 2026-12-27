"""Flask Application Factory and Extensions Initialization."""

import os
from pathlib import Path
from flask import Flask, flash, redirect, render_template, request, url_for, jsonify
from flask_login import LoginManager, current_user, logout_user
from flask_cors import CORS
from config import DEV_SECRET_KEY, config_by_name
from app.models import db, User
from app.utils import (
    DEMO_ADMIN_EMAIL,
    DEMO_STUDENT_EMAIL,
    LEGACY_EMAIL_MAP,
    CONFIDENCE_REVIEW_NOTE,
    format_priority_badge,
    format_status_badge,
    format_sentiment_badge,
)

login_manager = LoginManager()


def create_app(config_name=None):
    """Application factory for Smart Student Complaint Analyzer."""
    if config_name is None:
        config_name = os.environ.get("FLASK_ENV", "production")

    base_dir = Path(__file__).resolve().parent.parent

    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )

    # Load configuration
    app_config = config_by_name.get(config_name, config_by_name["default"])
    app.config.from_object(app_config)
    if config_name == "production":
        secret = os.environ.get("SECRET_KEY", "")
        if len(secret) < 32 or secret == DEV_SECRET_KEY:
            raise RuntimeError(
                "Production requires SECRET_KEY set to a unique value of at least 32 characters."
            )
        app.config["SECRET_KEY"] = secret
        app.config["DEBUG"] = False
        app.config["SESSION_COOKIE_SECURE"] = True

    # Initialize Extensions
    db.init_app(app)
    origins = [
        item.strip()
        for item in str(app.config.get("CORS_ORIGINS", "")).split(",")
        if item.strip()
    ]
    CORS(app, resources={r"/api/*": {"origins": origins or []}})
    from app.security import init_security

    init_security(app)

    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "warning"

    @app.before_request
    def end_deactivated_sessions():
        if request.endpoint == "static" or not current_user.is_authenticated:
            return None
        # Reload the row so a renamed or deactivated account is not kept from an older session object.
        try:
            db.session.refresh(current_user._get_current_object())
        except Exception:
            logout_user()
            if request.path.startswith("/api/"):
                return jsonify({"error": "This account is deactivated."}), 403
            flash(
                "This account is deactivated. An administrator can turn it back on.",
                "danger",
            )
            return redirect(url_for("auth.login"))
        if current_user.account_active:
            return None
        logout_user()
        if request.path.startswith("/api/"):
            return jsonify({"error": "This account is deactivated."}), 403
        flash(
            "This account is deactivated. An administrator can turn it back on.",
            "danger",
        )
        return redirect(url_for("auth.login"))

    @login_manager.user_loader
    def load_user(user_id):
        try:
            return db.session.get(User, int(user_id))
        except Exception:
            return None

    # Register Jinja context filters & global helpers
    app.jinja_env.filters["priority_badge"] = format_priority_badge
    app.jinja_env.filters["status_badge"] = format_status_badge
    app.jinja_env.filters["sentiment_badge"] = format_sentiment_badge
    app.jinja_env.globals["confidence_review_note"] = CONFIDENCE_REVIEW_NOTE

    # Register Blueprints
    from app.routes import routes_bp
    from app.auth import auth_bp
    from app.student import student_bp
    from app.admin import admin_bp
    from app.staff import staff_bp
    from app.api import api_bp

    app.register_blueprint(routes_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(student_bp, url_prefix="/student")
    app.register_blueprint(admin_bp, url_prefix="/admin")
    app.register_blueprint(staff_bp, url_prefix="/staff")
    app.register_blueprint(api_bp, url_prefix="/api")

    # Register Error Handlers
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template("500.html"), 500

    @app.errorhandler(403)
    def forbidden_error(e):
        return render_template("404.html", message="Access Forbidden"), 403

    # Initialize tables. Demo accounts are optional and never replace existing rows.
    if not app.config.get("TESTING"):
        with app.app_context():
            try:
                db.create_all()
                ensure_approval_column()
                ensure_user_columns()
                ensure_ai_columns()
                ensure_spam_columns()
                ensure_semantic_schema()
                ensure_clustering_schema()
                ensure_emotion_columns()
                ensure_multilabel_schema()
                ensure_smart_reply_schema()
                ensure_ner_schema()
                from app.offices import ensure_departments

                ensure_departments()
                if not _seed_demo_accounts(config_name):
                    return app
                ensure_demo_staff()

                def account_exists(email):
                    """True when the current or legacy address is already stored."""
                    legacy = next(
                        (old for old, new in LEGACY_EMAIL_MAP.items() if new == email),
                        None,
                    )
                    candidates = [email] if legacy is None else [email, legacy]
                    return (
                        User.query.filter(User.email.in_(candidates)).first()
                        is not None
                    )

                pending = []
                if not account_exists(DEMO_ADMIN_EMAIL):
                    admin = User(
                        name="Campus Administrator",
                        email=DEMO_ADMIN_EMAIL,
                        role="admin",
                        approval_status="approved",
                    )
                    admin.set_password("Admin@123")
                    pending.append(admin)

                if not account_exists(DEMO_STUDENT_EMAIL):
                    demo_student = User(
                        name="Ali Raza",
                        email=DEMO_STUDENT_EMAIL,
                        role="student",
                        approval_status="approved",
                    )
                    demo_student.set_password("Student@123")
                    pending.append(demo_student)

                if pending:
                    db.session.add_all(pending)
                    db.session.commit()
            except Exception:
                app.logger.exception("Database initialization failed")

    return app


def _seed_demo_accounts(config_name):
    """Local demos create the sample accounts. Production does not, unless asked."""
    flag = os.environ.get("SEED_DEMO_ACCOUNTS")
    if flag is not None and flag.strip() != "":
        return flag.strip().lower() in {"1", "true", "yes", "on"}
    return config_name != "production"


def _sql_type(kind):
    """Use a type the current database accepts."""
    if kind == "DATETIME" and db.engine.dialect.name == "postgresql":
        return "TIMESTAMP"
    return kind


def ensure_approval_column():
    """Add approval status without changing existing accounts or complaints.

    Rows already in the database stay approved. Only later self-registrations
    are stored as pending.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "users" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("users")}
    if "approval_status" in columns:
        return
    db.session.execute(
        text(
            "ALTER TABLE users ADD COLUMN approval_status VARCHAR(20) DEFAULT 'approved'"
        )
    )
    db.session.execute(
        text(
            "UPDATE users SET approval_status = 'approved' "
            "WHERE approval_status IS NULL OR approval_status = ''"
        )
    )
    db.session.commit()


def ensure_user_columns():
    """Add staff fields. Existing accounts stay active and are not deleted."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "users" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("users")}
    additions = {
        "department": "VARCHAR(100)",
        "login_enabled": "BOOLEAN",
    }
    pending_sql = [
        f"ALTER TABLE users ADD COLUMN {name} {_sql_type(kind)}"
        for name, kind in additions.items()
        if name not in columns
    ]
    for statement in pending_sql:
        db.session.execute(text(statement))
    if pending_sql:
        db.session.commit()


def ensure_spam_columns():
    """Add spam-detection columns. Existing complaints stay not analyzed."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "complaints" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("complaints")}
    additions = {
        "spam_label": "VARCHAR(30)",
        "spam_confidence": "FLOAT",
        "spam_reason": "TEXT",
        "needs_spam_review": "BOOLEAN",
        "spam_model_version": "VARCHAR(80)",
        "spam_original_label": "VARCHAR(30)",
        "spam_original_confidence": "FLOAT",
    }
    pending_sql = [
        f"ALTER TABLE complaints ADD COLUMN {name} {_sql_type(kind)}"
        for name, kind in additions.items()
        if name not in columns
    ]
    for statement in pending_sql:
        db.session.execute(text(statement))
    db.session.execute(
        text(
            "UPDATE complaints SET spam_label = 'not_analyzed' "
            "WHERE spam_label IS NULL OR spam_label = ''"
        )
    )
    db.session.execute(
        text(
            "UPDATE complaints SET needs_spam_review = FALSE "
            "WHERE needs_spam_review IS NULL"
        )
    )
    db.session.commit()


def ensure_semantic_schema():
    """Add duplicate-review columns. Existing suggestion rows stay in place."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    if "complaint_duplicates" in tables:
        columns = {column["name"] for column in inspector.get_columns("complaint_duplicates")}
        additions = {
            "detection_method": "VARCHAR(40)",
            "model_version": "VARCHAR(80)",
            "review_status": "VARCHAR(30)",
        }
        pending_sql = [
            f"ALTER TABLE complaint_duplicates ADD COLUMN {name} {_sql_type(kind)}"
            for name, kind in additions.items()
            if name not in columns
        ]
        for statement in pending_sql:
            db.session.execute(text(statement))
        db.session.execute(
            text(
                "UPDATE complaint_duplicates SET review_status = 'pending' "
                "WHERE review_status IS NULL OR review_status = ''"
            )
        )
        db.session.commit()


def ensure_emotion_columns():
    """Add emotion-analysis columns. Existing complaints stay not analyzed."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "complaints" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("complaints")}
    additions = {
        "primary_emotion": "VARCHAR(40)",
        "emotion_score": "FLOAT",
        "emotion_scores_json": "TEXT",
        "emotion_analysis_status": "VARCHAR(40)",
        "emotion_model_name": "VARCHAR(160)",
        "emotion_model_version": "VARCHAR(80)",
        "emotion_analyzed_at": "DATETIME",
        "emotion_needs_review": "BOOLEAN",
        "emotion_original_primary": "VARCHAR(40)",
        "emotion_original_score": "FLOAT",
        "emotion_original_scores_json": "TEXT",
        "emotion_original_status": "VARCHAR(40)",
    }
    pending_sql = [
        f"ALTER TABLE complaints ADD COLUMN {name} {_sql_type(kind)}"
        for name, kind in additions.items()
        if name not in columns
    ]
    for statement in pending_sql:
        db.session.execute(text(statement))
    db.session.execute(
        text(
            "UPDATE complaints SET emotion_analysis_status = 'not_analyzed' "
            "WHERE emotion_analysis_status IS NULL OR emotion_analysis_status = ''"
        )
    )
    db.session.execute(
        text(
            "UPDATE complaints SET emotion_needs_review = FALSE "
            "WHERE emotion_needs_review IS NULL"
        )
    )
    db.session.commit()


def ensure_multilabel_schema():
    """Add multi-label columns and tables. Existing complaints stay not analyzed."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    if "complaints" in tables:
        columns = {column["name"] for column in inspector.get_columns("complaints")}
        additions = {
            "multilabel_analysis_status": "VARCHAR(40)",
            "multilabel_model_version": "VARCHAR(80)",
            "multilabel_analyzed_at": "DATETIME",
            "multilabel_needs_review": "BOOLEAN",
            "multilabel_original_json": "TEXT",
            "multilabel_detected_count": "INTEGER",
        }
        pending_sql = [
            f"ALTER TABLE complaints ADD COLUMN {name} {_sql_type(kind)}"
            for name, kind in additions.items()
            if name not in columns
        ]
        for statement in pending_sql:
            db.session.execute(text(statement))
        db.session.execute(
            text(
                "UPDATE complaints SET multilabel_analysis_status = 'not_analyzed' "
                "WHERE multilabel_analysis_status IS NULL OR multilabel_analysis_status = ''"
            )
        )
        db.session.execute(
            text(
                "UPDATE complaints SET multilabel_needs_review = FALSE "
                "WHERE multilabel_needs_review IS NULL"
            )
        )
        db.session.commit()
    needed = {
        "complaint_category_predictions",
        "complaint_category_review_events",
    }
    if needed - tables:
        db.create_all()


def ensure_smart_reply_schema():
    """Create smart-reply tables when they are missing. Existing rows stay in place."""
    from sqlalchemy import inspect

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    needed = {"smart_reply_predictions", "smart_reply_feedback"}
    if needed - tables:
        db.create_all()


def ensure_ner_schema():
    """Add NER columns and tables. Existing complaints stay not analyzed."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    if "complaints" in tables:
        columns = {column["name"] for column in inspector.get_columns("complaints")}
        additions = {
            "ner_analysis_status": "VARCHAR(40)",
            "ner_model_version": "VARCHAR(80)",
            "ner_analyzed_at": "DATETIME",
            "ner_needs_review": "BOOLEAN",
            "ner_entity_count": "INTEGER",
            "ner_source_json": "TEXT",
        }
        for name, kind in additions.items():
            if name not in columns:
                db.session.execute(text(f"ALTER TABLE complaints ADD COLUMN {name} {_sql_type(kind)}"))
        db.session.execute(
            text(
                "UPDATE complaints SET ner_analysis_status = 'not_analyzed' "
                "WHERE ner_analysis_status IS NULL OR ner_analysis_status = ''"
            )
        )
        db.session.commit()
    needed = {"complaint_entities", "ner_review_events"}
    if needed - tables:
        db.create_all()


def ensure_clustering_schema():
    """Create clustering tables when they are missing. Existing rows stay in place."""
    from sqlalchemy import inspect

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    needed = {
        "clustering_runs",
        "complaint_clusters",
        "complaint_cluster_assignments",
    }
    if needed - tables:
        db.create_all()


def ensure_demo_staff():
    """Create one department staff login when that email is not already used."""
    from app.offices import department_names

    email = "100002@students.au.edu.pk"
    names = department_names()
    department = (
        "IT Department" if "IT Department" in names else (names[0] if names else None)
    )
    existing = User.query.filter_by(email=email).first()
    if existing is not None:
        if (
            existing.role == "staff"
            and existing.department == "IT Support"
            and department
        ):
            existing.department = department
            db.session.commit()
        return
    staff = User(
        name="IT Support Staff",
        email=email,
        role="staff",
        approval_status="approved",
        department=department,
        login_enabled=True,
    )
    staff.set_password("Staff@123")
    db.session.add(staff)
    db.session.commit()


def ensure_ai_columns():
    """Add AI result columns. Existing complaint rows are left unchanged."""
    from sqlalchemy import inspect, text

    inspector = inspect(db.engine)
    if "complaints" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("complaints")}
    additions = {
        "ai_summary": "TEXT",
        "ai_explanation": "TEXT",
        "ai_model_version": "VARCHAR(80)",
        "predicted_at": "DATETIME",
        "confidence_missing": "BOOLEAN",
    }
    pending_sql = [
        f"ALTER TABLE complaints ADD COLUMN {name} {_sql_type(kind)}"
        for name, kind in additions.items()
        if name not in columns
    ]
    for statement in pending_sql:
        db.session.execute(text(statement))
    if pending_sql:
        db.session.commit()
