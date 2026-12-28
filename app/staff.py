"""Department staff portal: one office, its complaints, replies, and status updates."""

from datetime import datetime, timezone

from flask import Blueprint, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import case

from app.models import Complaint, db
from app.utils import staff_required
from app.smart_reply_records import (
    feedback_from_submission,
    generate_for_complaint,
    latest_prediction,
    prediction_payload,
    discard_prediction,
)
from app.ner_records import entity_payload
from app.workflow import add_response, record_status_change

staff_bp = Blueprint("staff", __name__)


def _department_complaints():
    priority_rank = case(
        (Complaint.priority == "High", 0),
        (Complaint.priority == "Medium", 1),
        else_=2,
    )
    return Complaint.query.filter_by(department=current_user.department).order_by(
        priority_rank, Complaint.created_at.desc()
    )


@staff_bp.route("/dashboard")
@login_required
@staff_required
def dashboard():
    """Show only this staff member's department, highest priority first."""
    complaints = _department_complaints().all() if current_user.department else []
    return render_template(
        "staff/dashboard.html",
        complaints=complaints,
        department=current_user.department,
        pending=sum(1 for row in complaints if row.status == "Pending"),
        in_progress=sum(1 for row in complaints if row.status == "In Progress"),
        resolved=sum(1 for row in complaints if row.status == "Resolved"),
    )


@staff_bp.route("/complaints/<int:complaint_id>")
@login_required
@staff_required
def complaint_detail(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        flash("That complaint is not assigned to your department.", "warning")
        return redirect(url_for("staff.dashboard"))
    return render_template(
        "staff/complaint_detail.html",
        complaint=complaint,
        smart_reply=prediction_payload(latest_prediction(complaint.id, current_user.id)),
        smart_reply_generate_url=url_for(
            "staff.generate_smart_reply", complaint_id=complaint.id
        ),
        smart_reply_feedback_url=url_for(
            "staff.smart_reply_feedback", complaint_id=complaint.id
        ),
        smart_reply_textarea_id="response",
        ner=entity_payload(complaint),
    )


@staff_bp.route("/complaints/<int:complaint_id>/update", methods=["POST"])
@login_required
@staff_required
def update_complaint(complaint_id):
    """Reply to the student and move the complaint forward. Other departments stay closed."""
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        flash("That complaint is not assigned to your department.", "warning")
        return redirect(url_for("staff.dashboard"))

    new_status = request.form.get("status", complaint.status)
    note = request.form.get("response", "").strip()
    allowed = {"Pending", "In Progress", "Resolved"}
    if new_status not in allowed:
        flash("Choose Pending, In Progress, or Resolved.", "warning")
        return redirect(url_for("staff.complaint_detail", complaint_id=complaint.id))
    if new_status == "Resolved" and not note and not complaint.admin_response:
        flash("Add a resolution note before closing this complaint.", "warning")
        return redirect(url_for("staff.complaint_detail", complaint_id=complaint.id))

    record_status_change(complaint, complaint.status, new_status, current_user.id)
    if note and add_response(complaint, current_user, note):
        if not feedback_from_submission(complaint, current_user, request.form, note):
            db.session.rollback()
            flash("This draft is unavailable. Review the complaint before sending a new reply.", "warning")
            return redirect(url_for("staff.complaint_detail", complaint_id=complaint_id))
    complaint.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash(f"Complaint #{complaint.id} updated.", "success")
    return redirect(url_for("staff.complaint_detail", complaint_id=complaint.id))


@staff_bp.route("/complaints/<int:complaint_id>/smart-reply", methods=["POST"])
@login_required
@staff_required
def generate_smart_reply(complaint_id):
    """Recommend a reply draft for this department only. Nothing is sent."""
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        return jsonify({"error": "That complaint is not assigned to your department."}), 403
    before = {
        "status": complaint.status,
        "priority": complaint.priority,
        "category": complaint.category,
        "department": complaint.department,
        "admin_response": complaint.admin_response,
    }
    # Run smart-reply inference for a staff-reviewed draft only.
    payload = generate_for_complaint(complaint, current_user)
    db.session.refresh(complaint)
    payload["complaint_unchanged"] = (
        complaint.status == before["status"]
        and complaint.priority == before["priority"]
        and complaint.category == before["category"]
        and complaint.department == before["department"]
        and complaint.admin_response == before["admin_response"]
    )
    payload["sent"] = False
    return jsonify(payload)


@staff_bp.route("/complaints/<int:complaint_id>/smart-reply/feedback", methods=["POST"])
@login_required
@staff_required
def smart_reply_feedback(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        return jsonify({"error": "That complaint is not assigned to your department."}), 403
    data = request.get_json(silent=True) or request.form
    row = discard_prediction(complaint, current_user, data)
    if row is None:
        return jsonify({"error": "Feedback could not be recorded"}), 400
    db.session.commit()
    return jsonify({"ok": True, "action": row.action, "sent": False})
