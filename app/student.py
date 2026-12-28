"""Student portal controller: Dashboard, Complaint Submission, Tracking, and Details."""

from flask import Blueprint, render_template, redirect, url_for, flash, request, abort
from flask_login import login_required, current_user
from app.ai_records import (
    apply_analysis,
    persist_pending_multilabel,
    persist_pending_ner,
    record_duplicate_suggestions,
)
from app.ner_records import entity_payload
from app.models import db, Complaint, ComplaintDuplicate
from app.utils import student_required
from app.offices import category_names
from app.workflow import record_initial_status
from ml.prediction import analyze_complaint

student_bp = Blueprint("student", __name__)


@student_bp.before_request
def block_unapproved_students():
    """Students use these pages. Other roles stay in their own areas."""
    if not current_user.is_authenticated:
        return None
    if not current_user.account_active:
        return None
    if current_user.is_admin:
        return redirect(url_for("admin.dashboard"))
    if current_user.is_staff:
        return redirect(url_for("staff.dashboard"))
    if current_user.is_approved:
        return None
    if request.endpoint == "student.account_status":
        return None
    return redirect(url_for("student.account_status"))


@student_bp.route("/account-status")
@login_required
def account_status():
    """Explain that a new student cannot use the portal until an admin approves them."""
    if current_user.is_admin or current_user.is_staff or current_user.is_approved:
        return redirect(
            url_for("admin.dashboard")
            if current_user.is_admin
            else (
                url_for("staff.dashboard")
                if current_user.is_staff
                else url_for("student.dashboard")
            )
        )
    return render_template("student/account_status.html")


@student_bp.route("/dashboard")
@student_required
def dashboard():
    """Render the student dashboard with overview statistics and recent complaints."""
    user_id = current_user.id

    # Compute personal statistics
    total = Complaint.query.filter_by(student_id=user_id).count()
    pending = Complaint.query.filter_by(student_id=user_id, status="Pending").count()
    in_progress = Complaint.query.filter_by(
        student_id=user_id, status="In Progress"
    ).count()
    resolved = Complaint.query.filter_by(student_id=user_id, status="Resolved").count()

    recent_complaints = (
        Complaint.query.filter_by(student_id=user_id)
        .order_by(Complaint.created_at.desc())
        .limit(5)
        .all()
    )

    return render_template(
        "student/dashboard.html",
        total=total,
        pending=pending,
        in_progress=in_progress,
        resolved=resolved,
        recent_complaints=recent_complaints,
    )


@student_bp.route("/complaints/new", methods=["GET", "POST"])
@student_required
def new_complaint():
    """Submit a new grievance with automatic real-time NLP classification & prioritization."""
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        description = request.form.get("description", "").strip()
        location = request.form.get("location", "").strip()

        if not title or not description:
            flash(
                "Please provide both a title and a detailed description for your complaint.",
                "warning",
            )
            return render_template(
                "student/new_complaint.html",
                title=title,
                description=description,
                location=location,
            )

        # Full NLP model pipeline starts: analyze complaint text for the primary fields.
        full_text = (
            f"{title}. {description}"
            if location == ""
            else f"{title}. {description}. Location: {location}"
        )
        analysis = analyze_complaint(full_text)

        # Create Complaint record in database
        complaint = Complaint(
            student_id=current_user.id,
            title=title,
            description=(
                f"{description}\n\n[Location/Unit: {location}]"
                if location
                else description
            ),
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

        db.session.add(complaint)
        db.session.flush()
        record_initial_status(complaint, current_user.id)
        db.session.commit()
        # Post-save pipelines persist multi-label and NER results, then find similar complaints.
        persist_pending_multilabel(complaint, analysis)
        persist_pending_ner(complaint)
        record_duplicate_suggestions(complaint, full_text)

        flash(
            f"Complaint #{complaint.id} successfully submitted and analyzed by NLP!",
            "success",
        )
        return redirect(url_for("student.complaint_detail", complaint_id=complaint.id))

    return render_template("student/new_complaint.html")


@student_bp.route("/complaints")
@student_required
def complaints():
    """List all complaints filed by the logged-in student with search & multi-filter support."""
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    status = request.args.get("status", "").strip()
    priority = request.args.get("priority", "").strip()

    query = Complaint.query.filter_by(student_id=current_user.id)

    if search:
        query = query.filter(
            (Complaint.title.ilike(f"%{search}%"))
            | (Complaint.description.ilike(f"%{search}%"))
        )
    if category:
        query = query.filter_by(category=category)
    if status:
        query = query.filter_by(status=status)
    if priority:
        query = query.filter_by(priority=priority)

    complaint_list = query.order_by(Complaint.created_at.desc()).all()

    # Distinct categories for the filter dropdown
    categories = category_names()

    return render_template(
        "student/complaints.html",
        complaints=complaint_list,
        categories=categories,
        search=search,
        selected_category=category,
        selected_status=status,
        selected_priority=priority,
    )


@student_bp.route("/complaints/<int:complaint_id>")
@student_required
def complaint_detail(complaint_id):
    """View complete status history, NLP analytics breakdown, and admin response for a complaint."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found.", "warning")
        return redirect(url_for("student.dashboard"))

    if complaint.student_id != current_user.id:
        flash("You are not authorized to view this complaint.", "danger")
        return redirect(url_for("student.dashboard"))

    similar_count = ComplaintDuplicate.query.filter_by(
        complaint_id=complaint.id
    ).count()
    return render_template(
        "student/complaint_detail.html",
        complaint=complaint,
        similar_count=similar_count,
        multilabel=complaint.multilabel_data,
        ner=entity_payload(complaint),
    )
