"""REST API Endpoints for external integration, live frontend analysis, and complaint manipulation."""

from flask import Blueprint, current_app, request, jsonify
from flask_login import current_user
from app.models import db, Complaint, delete_complaint_record
from app.ai_records import (
    apply_analysis,
    persist_pending_multilabel,
    persist_pending_ner,
    record_duplicate_suggestions,
)
from app.ner_records import filtered_entities
from app.offices import department_names
from app.workflow import add_response, record_initial_status, record_status_change
from ml.ner_detection import extract_entities
from ml.prediction import analyze_complaint

api_bp = Blueprint("api", __name__)

TITLE_MAX = 200
DESCRIPTION_MAX = 5000
TEXT_MAX = 6000
ALLOWED_STATUSES = {"Pending", "In Progress", "Resolved", "Rejected"}


def _error(message, status):
    return jsonify({"error": message}), status


def _json_object():
    """Return a JSON object, or an error response for a bad request body."""
    if (
        request.content_type
        and "json" not in request.content_type.lower()
        and request.data
    ):
        return None, _error("Content-Type must be application/json", 415)
    data = request.get_json(silent=True)
    if data is None:
        if request.data:
            return None, _error("Invalid JSON", 400)
        data = {}
    if not isinstance(data, dict):
        return None, _error("JSON body must be an object", 400)
    return data, None


def _text_field(data, field, max_length, required=True):
    if field not in data:
        if required:
            return None, f'Missing required field: "{field}"'
        return None, None
    value = data.get(field)
    if value is None or not isinstance(value, str):
        return None, f'"{field}" must be a string'
    value = value.strip()
    if required and not value:
        return None, f'"{field}" cannot be empty'
    if len(value) > max_length:
        return None, f'"{field}" must be {max_length} characters or fewer'
    return value, None


def _guard_account():
    if not current_user.is_authenticated:
        return _error("Unauthorized: Please log in", 401)
    if not current_user.account_active:
        return _error("This account is deactivated.", 403)
    return None


def _visible_complaint(complaint):
    if current_user.is_admin:
        return None
    if current_user.is_staff:
        if complaint.department != current_user.department:
            return _error("Forbidden: Access denied", 403)
        return None
    if current_user.role != "student" or not current_user.is_approved:
        return _error(
            "Account approval is required before complaints can be viewed.", 403
        )
    if complaint.student_id != current_user.id:
        return _error("Forbidden: Access denied", 403)
    return None


@api_bp.route("/analyze", methods=["POST"])
def api_analyze_text():
    """Analyze complaint text. This does not write to the database."""
    data, error = _json_object()
    if error:
        return error
    text, message = _text_field(data, "text", TEXT_MAX, required=True)
    if message:
        return _error(message, 400)
    if len(text) < 5:
        return _error("Enter at least a few words to analyze.", 400)
    # The public preview does not display private admin-only emotion scores.
    result = analyze_complaint(text, include_emotion=False)
    public = dict(result)
    public.pop("emotion", None)
    # Run the separate CRF entity-extraction model for the preview response.
    public["ner"] = extract_entities(text)
    return jsonify(public), 200


@api_bp.route("/ner-preview", methods=["POST"])
def api_ner_preview():
    """Preview entities for the complaint form. This does not write to the database."""
    blocked = _guard_account()
    if blocked:
        return blocked
    data, error = _json_object()
    if error:
        return error
    fields = {}
    for name in ("title", "description", "location"):
        value = data.get(name) or ""
        if not isinstance(value, str):
            return _error("Each complaint field must be text.", 400)
        fields[name] = value
    payload = {"fields": {}, "grouped_entities": {}, "entity_count": 0, "model_available": True}
    grouped = {}
    count = 0
    available = True
    version = ""
    for name, text in fields.items():
        # Run the CRF model separately on each non-empty complaint field.
        result = extract_entities(text) if text.strip() else {
            "entities": [],
            "grouped_entities": {},
            "entity_count": 0,
            "model_available": True,
            "needs_manual_review": False,
            "model_version": "",
            "inference_time": 0,
            "source_text": text,
        }
        payload["fields"][name] = {
            "text": text,
            "entities": result.get("entities") or [],
        }
        available = available and bool(result.get("model_available", True))
        version = result.get("model_version") or version
        for entity in result.get("entities") or []:
            grouped.setdefault(entity["label"], []).append(entity["text"])
            count += 1
    if not available:
        # Keep preview and persistence atomic across all three source fields.
        for field in payload["fields"].values():
            field["entities"] = []
    payload["grouped_entities"] = grouped if available else {}
    payload["entity_count"] = count if available else 0
    payload["model_available"] = available
    payload["model_version"] = version
    return jsonify(payload), 200


@api_bp.route("/entities", methods=["GET"])
def api_entities():
    """Search saved entities. Staff stay inside their department."""
    blocked = _guard_account()
    if blocked:
        return blocked
    if current_user.role == "student":
        return _error("Forbidden: Access denied", 403)
    department = None
    if current_user.is_staff:
        department = current_user.department
        if not department:
            return jsonify({"count": 0, "entities": []}), 200
    rows = [
        row
        for row in filtered_entities(request.args, department=department).limit(100).all()
        if row.is_active and row.review_status != "rejected"
    ]
    return jsonify(
        {
            "count": len(rows),
            "entities": [
                {
                    "complaint_id": row.complaint_id,
                    "text": row.entity_text,
                    "label": row.entity_label,
                    "start": row.start_pos,
                    "end": row.end_pos,
                    "source_field": row.source_field,
                    "review_status": row.review_status,
                }
                for row in rows
            ],
        }
    ), 200


@api_bp.route("/complaints", methods=["GET"])
def api_get_complaints():
    """Retrieve complaints list formatted in JSON."""
    blocked = _guard_account()
    if blocked:
        return blocked
    if current_user.is_admin:
        complaints_query = Complaint.query.order_by(Complaint.created_at.desc()).all()
    elif current_user.is_staff:
        complaints_query = (
            Complaint.query.filter_by(department=current_user.department)
            .order_by(Complaint.created_at.desc())
            .all()
        )
    elif current_user.role == "student" and current_user.is_approved:
        complaints_query = (
            Complaint.query.filter_by(student_id=current_user.id)
            .order_by(Complaint.created_at.desc())
            .all()
        )
    else:
        return _error(
            "Account approval is required before complaints can be viewed.", 403
        )

    return (
        jsonify(
            {
                "count": len(complaints_query),
                "complaints": [c.to_dict() for c in complaints_query],
            }
        ),
        200,
    )


@api_bp.route("/complaints/<int:complaint_id>", methods=["GET"])
def api_get_complaint(complaint_id):
    """Retrieve specific complaint by ID."""
    blocked = _guard_account()
    if blocked:
        return blocked
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        return _error("Complaint not found", 404)
    denied = _visible_complaint(complaint)
    if denied:
        return denied
    return jsonify(complaint.to_dict()), 200


@api_bp.route("/complaints", methods=["POST"])
def api_create_complaint():
    """Submit a complaint via REST API."""
    blocked = _guard_account()
    if blocked:
        return blocked
    if current_user.role != "student" or not current_user.is_approved:
        return _error("Only an approved student can submit a complaint.", 403)

    data, error = _json_object()
    if error:
        return error
    title, title_error = _text_field(data, "title", TITLE_MAX)
    if title_error:
        return _error(title_error, 400)
    description, description_error = _text_field(data, "description", DESCRIPTION_MAX)
    if description_error:
        return _error(description_error, 400)

    source_text = f"{title}. {description}"
    # Run the same full complaint-analysis pipeline used by the student form.
    analysis = analyze_complaint(source_text)
    complaint = Complaint(
        student_id=current_user.id,
        title=title,
        description=description,
        category=analysis["category"],
        sentiment=analysis["sentiment"],
        sentiment_score=analysis["sentiment_score"],
        priority=analysis["priority"],
        department=analysis["department"],
        confidence=(
            0.0 if analysis.get("confidence") is None else analysis["confidence"]
        ),
        status="Pending",
    )
    complaint.set_keywords(analysis["keywords"])
    apply_analysis(complaint, analysis)

    try:
        db.session.add(complaint)
        db.session.flush()
        record_initial_status(complaint, current_user.id)
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Complaint create failed")
        return _error("The complaint could not be saved.", 500)
    # Post-save pipelines persist multi-label and NER results, then find similar complaints.
    persist_pending_multilabel(complaint, analysis)
    persist_pending_ner(complaint)
    record_duplicate_suggestions(complaint, source_text)

    return (
        jsonify(
            {
                "message": "Complaint submitted successfully",
                "complaint": complaint.to_dict(),
            }
        ),
        201,
    )


@api_bp.route("/complaints/<int:complaint_id>", methods=["PUT"])
def api_update_complaint(complaint_id):
    """Update complaint status or department (Admin only)."""
    blocked = _guard_account()
    if blocked:
        return blocked
    if not current_user.is_admin:
        return _error("Forbidden: Admin access required", 403)

    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        return _error("Complaint not found", 404)

    data, error = _json_object()
    if error:
        return error

    if "status" in data:
        status = data.get("status")
        if not isinstance(status, str) or status not in ALLOWED_STATUSES:
            return _error("Invalid complaint status.", 400)
    else:
        status = None

    if "department" in data:
        department, department_error = _text_field(
            data, "department", 100, required=True
        )
        if department_error:
            return _error(department_error, 400)
        if department not in department_names(complaint.department):
            return _error("Invalid department name.", 400)
    else:
        department = None

    if "admin_response" in data:
        admin_response, response_error = _text_field(
            data, "admin_response", DESCRIPTION_MAX, required=False
        )
        if response_error:
            return _error(response_error, 400)
    else:
        admin_response = None

    try:
        if status is not None:
            record_status_change(complaint, complaint.status, status, current_user.id)
        if department is not None:
            complaint.department = department
        if admin_response is not None:
            add_response(complaint, current_user, admin_response)
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Complaint update failed")
        return _error("The complaint could not be updated.", 500)

    return (
        jsonify(
            {
                "message": "Complaint updated successfully",
                "complaint": complaint.to_dict(),
            }
        ),
        200,
    )


@api_bp.route("/complaints/<int:complaint_id>", methods=["DELETE"])
def api_delete_complaint(complaint_id):
    """Delete one complaint and its related rows. Other complaints stay."""
    blocked = _guard_account()
    if blocked:
        return blocked
    if not current_user.is_admin:
        return _error("Forbidden: Admin access required", 403)

    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        return _error("Complaint not found", 404)

    try:
        delete_complaint_record(complaint)
        db.session.commit()
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Complaint delete failed")
        return _error("The complaint could not be deleted.", 500)

    return jsonify({"message": f"Complaint #{complaint_id} deleted successfully"}), 200
