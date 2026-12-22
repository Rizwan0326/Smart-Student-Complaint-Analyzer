"""Administrator portal controller: Dashboard, Complaint Management, Analytics, and Settings."""

import json
from datetime import datetime, timedelta, timezone
from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify
from config import Config
from flask_login import login_required, current_user
from sqlalchemy import case, func
from app.ai_records import related_suggestions
from app.models import (
    db,
    User,
    Complaint,
    ComplaintDuplicate,
    DepartmentOffice,
    StudentInvite,
)
from app.offices import category_names, department_names, rename_department
from ml.similarity import embedding_backend, rank_complaints
from app.utils import (
    INSTITUTIONAL_EMAIL_MESSAGE,
    admin_required,
    is_valid_institutional_email,
    normalize_email,
)
from app.workflow import (
    add_response,
    apply_category_correction,
    average_resolution_hours,
    is_overdue,
    overdue_complaints,
    record_status_change,
    unresolved_high_priority,
)


def _valid_day(value):
    if not value:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/dashboard")
@login_required
@admin_required
def dashboard():
    """Render administrative command dashboard with live aggregated KPIs and charts."""
    total = Complaint.query.count()
    pending = Complaint.query.filter_by(status="Pending").count()
    in_progress = Complaint.query.filter_by(status="In Progress").count()
    resolved = Complaint.query.filter_by(status="Resolved").count()
    high_priority = Complaint.query.filter_by(priority="High").count()
    pending_students = User.query.filter_by(
        role="student", approval_status="pending"
    ).count()

    # Category aggregation for Chart.js
    category_counts = (
        db.session.query(Complaint.category, func.count(Complaint.id))
        .group_by(Complaint.category)
        .all()
    )

    # Sentiment aggregation
    sentiment_counts = (
        db.session.query(Complaint.sentiment, func.count(Complaint.id))
        .group_by(Complaint.sentiment)
        .all()
    )

    # Priority aggregation
    priority_counts = (
        db.session.query(Complaint.priority, func.count(Complaint.id))
        .group_by(Complaint.priority)
        .all()
    )

    # Status aggregation
    status_counts = (
        db.session.query(Complaint.status, func.count(Complaint.id))
        .group_by(Complaint.status)
        .all()
    )

    recent_complaints = (
        Complaint.query.order_by(Complaint.created_at.desc()).limit(8).all()
    )
    overdue = overdue_complaints()
    high_open = unresolved_high_priority()

    return render_template(
        "admin/dashboard.html",
        total=total,
        pending=pending,
        in_progress=in_progress,
        resolved=resolved,
        high_priority=high_priority,
        category_data=dict(category_counts),
        sentiment_data=dict(sentiment_counts),
        priority_data=dict(priority_counts),
        status_data=dict(status_counts),
        recent_complaints=recent_complaints,
        pending_students=pending_students,
        overdue=overdue[:8],
        overdue_count=len(overdue),
        high_open=high_open[:8],
        high_open_count=len(high_open),
        avg_resolution_hours=average_resolution_hours(
            Complaint.query.filter_by(status="Resolved").all()
        ),
    )


@admin_bp.route("/complaints")
@login_required
@admin_required
def complaints():
    """Manage, search, and filter all complaints submitted across the institution."""
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    priority = request.args.get("priority", "").strip()
    status = request.args.get("status", "").strip()
    sentiment = request.args.get("sentiment", "").strip()
    department = request.args.get("department", "").strip()
    semantic = request.args.get("semantic", "").strip()
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()

    query = Complaint.query

    if search:
        query = query.join(User).filter(
            (Complaint.title.ilike(f"%{search}%"))
            | (Complaint.description.ilike(f"%{search}%"))
            | (User.name.ilike(f"%{search}%"))
            | (User.email.ilike(f"%{search}%"))
        )
    if category:
        query = query.filter(Complaint.category == category)
    if priority:
        query = query.filter(Complaint.priority == priority)
    if status:
        query = query.filter(Complaint.status == status)
    if sentiment:
        query = query.filter(Complaint.sentiment == sentiment)
    if department:
        query = query.filter(Complaint.department == department)
    if _valid_day(date_from):
        query = query.filter(func.date(Complaint.created_at) >= date_from)
    if _valid_day(date_to):
        query = query.filter(func.date(Complaint.created_at) <= date_to)

    complaint_list = query.order_by(Complaint.created_at.desc()).all()
    similarities = {}
    if semantic:
        ranked = rank_complaints(semantic, complaint_list)
        complaint_list = [row["complaint"] for row in ranked]
        similarities = {row["complaint"].id: row["similarity"] for row in ranked}

    # Distinct categories and departments for filter dropdowns
    categories = category_names()
    departments = department_names()

    return render_template(
        "admin/complaints.html",
        complaints=complaint_list,
        categories=categories,
        departments=departments,
        search=search,
        selected_category=category,
        selected_priority=priority,
        selected_status=status,
        selected_sentiment=sentiment,
        selected_department=department,
        semantic=semantic,
        similarities=similarities,
        date_from=date_from,
        date_to=date_to,
    )


@admin_bp.route("/complaints/<int:complaint_id>")
@login_required
@admin_required
def complaint_detail(complaint_id):
    """View detailed grievance information and administer response actions."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))

    duplicates = related_suggestions(complaint.id)
    return render_template(
        "admin/complaint_detail.html",
        complaint=complaint,
        departments=department_names(complaint.department),
        categories=category_names(),
        duplicates=duplicates,
    )


@admin_bp.route("/complaints/<int:complaint_id>/update", methods=["POST"])
@login_required
@admin_required
def update_complaint(complaint_id):
    """Update complaint status, assigned department, or official admin response."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))

    new_status = request.form.get("status", complaint.status)
    new_department = request.form.get("department", complaint.department)
    new_category = request.form.get("category", complaint.category)
    admin_response = request.form.get("admin_response", "").strip()
    old_status = complaint.status

    valid_statuses = {"Pending", "In Progress", "Resolved", "Rejected"}
    if new_status not in valid_statuses:
        flash("Choose a valid complaint status.", "warning")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))
    allowed_departments = set(department_names(complaint.department))
    if new_department not in allowed_departments:
        new_department = complaint.department
    record_status_change(complaint, old_status, new_status, current_user.id)

    apply_category_correction(complaint, new_category, new_department)
    if admin_response:
        add_response(complaint, current_user, admin_response)

    complaint.updated_at = datetime.now(timezone.utc)
    db.session.commit()

    flash(f"Complaint #{complaint.id} updated successfully.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))


@admin_bp.route("/analytics")
@login_required
@admin_required
def analytics():
    """Render comprehensive analytical reports and trend charts with time window filtering."""
    time_filter = request.args.get("time_filter", "all")

    query = Complaint.query
    now = datetime.now(timezone.utc)

    if time_filter == "7days":
        query = query.filter(Complaint.created_at >= now - timedelta(days=7))
    elif time_filter == "30days":
        query = query.filter(Complaint.created_at >= now - timedelta(days=30))
    elif time_filter == "3months":
        query = query.filter(Complaint.created_at >= now - timedelta(days=90))

    filtered_complaints = query.all()
    total_count = len(filtered_complaints)

    if total_count > 0:
        resolved_count = sum(1 for c in filtered_complaints if c.status == "Resolved")
        resolution_rate = round((resolved_count / total_count) * 100, 1)

        negative_count = sum(
            1 for c in filtered_complaints if c.sentiment == "Negative"
        )
        negative_pct = round((negative_count / total_count) * 100, 1)

        high_priority_count = sum(
            1 for c in filtered_complaints if c.priority == "High"
        )

        # Most common category
        cat_freq = {}
        for c in filtered_complaints:
            cat_freq[c.category] = cat_freq.get(c.category, 0) + 1
        most_common_category = max(cat_freq, key=cat_freq.get) if cat_freq else "N/A"

        # Most common department
        dept_freq = {}
        for c in filtered_complaints:
            dept_freq[c.department] = dept_freq.get(c.department, 0) + 1
        most_common_dept = max(dept_freq, key=dept_freq.get) if dept_freq else "N/A"
        avg_resolution_hours = average_resolution_hours(filtered_complaints)
    else:
        resolution_rate = 0.0
        negative_pct = 0.0
        high_priority_count = 0
        most_common_category = "N/A"
        most_common_dept = "N/A"
        avg_resolution_hours = None

    # Category counts for chart
    category_chart = {}
    sentiment_chart = {"Positive": 0, "Neutral": 0, "Negative": 0}
    priority_chart = {"High": 0, "Medium": 0, "Low": 0}

    for c in filtered_complaints:
        category_chart[c.category] = category_chart.get(c.category, 0) + 1
        sentiment_chart[c.sentiment] = sentiment_chart.get(c.sentiment, 0) + 1
        priority_chart[c.priority] = priority_chart.get(c.priority, 0) + 1

    return render_template(
        "admin/analytics.html",
        time_filter=time_filter,
        total_count=total_count,
        resolution_rate=resolution_rate,
        negative_pct=negative_pct,
        high_priority_count=high_priority_count,
        most_common_category=most_common_category,
        most_common_dept=most_common_dept,
        avg_resolution_hours=avg_resolution_hours,
        overdue_count=sum(
            1 for complaint in filtered_complaints if is_overdue(complaint)
        ),
        category_chart=category_chart,
        sentiment_chart=sentiment_chart,
        priority_chart=priority_chart,
    )


@admin_bp.route("/insights")
@login_required
@admin_required
def insights():
    """Campus-wide AI totals, repeated issues, and the saved model evaluation."""
    total = Complaint.query.count()
    high_priority = Complaint.query.filter_by(priority="High").count()
    category_counts = (
        db.session.query(Complaint.category, func.count(Complaint.id))
        .group_by(Complaint.category)
        .order_by(func.count(Complaint.id).desc())
        .all()
    )
    category_data = {name: count for name, count in category_counts}
    sentiment_counts = (
        db.session.query(Complaint.sentiment, func.count(Complaint.id))
        .group_by(Complaint.sentiment)
        .all()
    )
    department_counts = (
        db.session.query(Complaint.department, func.count(Complaint.id))
        .group_by(Complaint.department)
        .order_by(func.count(Complaint.id).desc())
        .all()
    )
    duplicate_total = ComplaintDuplicate.query.count()
    duplicates = (
        ComplaintDuplicate.query.order_by(ComplaintDuplicate.similarity.desc())
        .limit(15)
        .all()
    )
    metrics = {}
    report_path = Config.MODELS_DIR / "evaluation.json"
    if report_path.exists():
        try:
            metrics = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    return render_template(
        "admin/insights.html",
        total=total,
        high_priority=high_priority,
        category_counts=category_counts,
        category_data=category_data,
        sentiment_counts=sentiment_counts,
        department_counts=department_counts,
        duplicate_total=duplicate_total,
        duplicates=duplicates,
        metrics=metrics,
        embedding_backend=embedding_backend(),
    )


@admin_bp.route("/students")
@login_required
@admin_required
def students():
    """Review student accounts. New registrations stay pending until approved."""
    student_accounts = (
        User.query.filter(User.role == "student")
        .order_by(
            case((User.approval_status == "pending", 0), else_=1),
            User.created_at.desc(),
        )
        .all()
    )
    pending_count = sum(
        1 for student in student_accounts if student.approval_status == "pending"
    )
    invites = StudentInvite.query.order_by(StudentInvite.created_at.desc()).all()
    return render_template(
        "admin/students.html",
        students=student_accounts,
        pending_count=pending_count,
        invites=invites,
    )


@admin_bp.route("/students/add", methods=["POST"])
@login_required
@admin_required
def add_student():
    """Add a student's name and email before they sign up. They are already approved."""
    name = request.form.get("name", "").strip()
    email = normalize_email(request.form.get("email", ""))

    if not name or not email:
        flash("Enter both the student name and Air University email.", "warning")
        return redirect(url_for("admin.students"))

    if not is_valid_institutional_email(email):
        flash(INSTITUTIONAL_EMAIL_MESSAGE, "warning")
        return redirect(url_for("admin.students"))

    existing = User.query.filter_by(email=email).first()
    if existing is not None:
        if existing.role != "student":
            flash(
                "That email already belongs to another account and cannot be added as a student.",
                "warning",
            )
            return redirect(url_for("admin.students"))
        existing.approval_status = "approved"
        existing.name = name
        StudentInvite.query.filter_by(email=email).delete()
        db.session.commit()
        flash(f"{name} already had an account. It is approved now.", "success")
        return redirect(url_for("admin.students"))

    invite = StudentInvite.query.filter_by(email=email).first()
    if invite is None:
        invite = StudentInvite(name=name, email=email)
        db.session.add(invite)
        flash(
            f"{name} is approved. They can sign up with this email and will not need another approval.",
            "success",
        )
    else:
        invite.name = name
        flash(f"{name} was already on the approved list. The name was updated.", "info")

    db.session.commit()
    return redirect(url_for("admin.students"))


@admin_bp.route("/students/invites/<int:invite_id>/remove", methods=["POST"])
@login_required
@admin_required
def remove_student_invite(invite_id):
    """Remove an unused pre-approval. Signed-up accounts and complaints stay untouched."""
    invite = db.session.get(StudentInvite, invite_id)
    if invite is None:
        flash("That approved entry was not found.", "warning")
        return redirect(url_for("admin.students"))
    email = invite.email
    db.session.delete(invite)
    db.session.commit()
    flash(
        f"{email} was removed from the approved list. No account was deleted.", "info"
    )
    return redirect(url_for("admin.students"))


@admin_bp.route("/students/<int:user_id>/approval", methods=["POST"])
@login_required
@admin_required
def set_student_approval(user_id):
    """Approve or reject a student without deleting the account or their complaints."""
    student = db.session.get(User, user_id)
    if student is None or student.role != "student":
        flash("Only student accounts can be reviewed.", "warning")
        return redirect(url_for("admin.students"))

    action = request.form.get("action", "")
    if action == "approve":
        student.approval_status = "approved"
        flash(
            f"{student.name} can now open the dashboard and submit complaints.",
            "success",
        )
    elif action == "reject":
        student.approval_status = "rejected"
        flash(f"{student.name} cannot use the dashboard or submit complaints.", "info")
    else:
        flash("Choose approve or reject.", "warning")
        return redirect(url_for("admin.students"))

    db.session.commit()
    return redirect(url_for("admin.students"))


@admin_bp.route("/staff", methods=["GET", "POST"])
@login_required
@admin_required
def staff_accounts():
    """Create and deactivate department staff. Accounts are not deleted."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = normalize_email(request.form.get("email", ""))
        password = request.form.get("password", "")
        department = request.form.get("department", "").strip()
        offices = department_names()
        if not name or not email or not password or not department:
            flash("Name, email, password, and department are required.", "warning")
        elif not is_valid_institutional_email(email):
            flash(INSTITUTIONAL_EMAIL_MESSAGE, "warning")
        elif department not in offices:
            flash("Choose one of the saved departments.", "warning")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "warning")
        elif User.query.filter_by(email=email).first() is not None:
            flash("An account with this email already exists.", "warning")
        else:
            staff = User(
                name=name,
                email=email,
                role="staff",
                approval_status="approved",
                department=department,
                login_enabled=True,
            )
            staff.set_password(password)
            db.session.add(staff)
            db.session.commit()
            flash(f"{name} can now sign in for {department}.", "success")
        return redirect(url_for("admin.staff_accounts"))

    staff_rows = User.query.filter_by(role="staff").order_by(User.name).all()
    return render_template(
        "admin/staff.html",
        staff_rows=staff_rows,
        departments=department_names(),
        offices=DepartmentOffice.query.order_by(DepartmentOffice.name).all(),
    )


@admin_bp.route("/staff/<int:user_id>/department", methods=["POST"])
@login_required
@admin_required
def set_staff_department(user_id):
    """Link a staff account to one department without deleting the account."""
    staff = db.session.get(User, user_id)
    department = request.form.get("department", "").strip()
    if staff is None or staff.role != "staff":
        flash("That staff account was not found.", "warning")
        return redirect(url_for("admin.staff_accounts"))
    if department not in department_names():
        flash("Choose one of the saved departments.", "warning")
        return redirect(url_for("admin.staff_accounts"))
    staff.department = department
    db.session.commit()
    flash(f"{staff.name} is now linked to {department}.", "success")
    return redirect(url_for("admin.staff_accounts"))


@admin_bp.route("/staff/<int:user_id>/active", methods=["POST"])
@login_required
@admin_required
def set_staff_active(user_id):
    """Deactivate or restore a staff login. The account and complaints stay."""
    staff = db.session.get(User, user_id)
    if staff is None or staff.role != "staff":
        flash("That staff account was not found.", "warning")
        return redirect(url_for("admin.staff_accounts"))
    staff.login_enabled = request.form.get("active") == "1"
    db.session.commit()
    if staff.account_active:
        flash(f"{staff.name} can sign in again.", "success")
    else:
        flash(f"{staff.name} is deactivated and cannot sign in.", "info")
    return redirect(url_for("admin.staff_accounts"))


@admin_bp.route("/departments/<int:office_id>/rename", methods=["POST"])
@login_required
@admin_required
def rename_office(office_id):
    """Rename a department. Matching complaint labels are updated. Nothing is deleted."""
    office = db.session.get(DepartmentOffice, office_id)
    if office is None:
        flash("That department was not found.", "warning")
        return redirect(url_for("admin.staff_accounts"))
    ok, message = rename_department(office, request.form.get("name", ""))
    flash(message, "success" if ok else "warning")
    return redirect(url_for("admin.staff_accounts"))


@admin_bp.route("/settings", methods=["GET", "POST"])
@login_required
@admin_required
def settings():
    """Allow administrative users to manage their account details and credentials."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = normalize_email(request.form.get("email", ""))
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email:
            flash("Name and email cannot be empty.", "warning")
            return redirect(url_for("admin.settings"))

        if not is_valid_institutional_email(email):
            flash(INSTITUTIONAL_EMAIL_MESSAGE, "warning")
            return redirect(url_for("admin.settings"))

        # Check email uniqueness if modified
        if email != current_user.email:
            existing = User.query.filter_by(email=email).first()
            if existing:
                flash("This email address is already in use.", "danger")
                return redirect(url_for("admin.settings"))
            current_user.email = email

        current_user.name = name

        if new_password:
            if len(new_password) < 6:
                flash("New password must be at least 6 characters long.", "warning")
                return redirect(url_for("admin.settings"))
            if new_password != confirm_password:
                flash("Passwords do not match.", "danger")
                return redirect(url_for("admin.settings"))
            current_user.set_password(new_password)

        db.session.commit()
        flash("Account settings updated successfully.", "success")
        return redirect(url_for("admin.settings"))

    return render_template("admin/settings.html")
