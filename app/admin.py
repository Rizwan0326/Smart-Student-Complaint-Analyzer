"""Administrator portal controller: Dashboard, Complaint Management, Analytics, and Settings."""

import json
from datetime import datetime, timedelta, timezone
from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify
from config import Config
from flask_login import login_required, current_user
from sqlalchemy import case, func
from app.ai_records import related_suggestions, review_duplicate_pair
from app.cluster_records import (
    cluster_insights,
    clustering_summary,
    execute_clustering_run,
    latest_completed_run,
)
from app.emotion_records import (
    analyze_existing_complaints,
    emotion_payload,
    emotion_summary,
    running_emotion_batch,
)
from app.multilabel_records import (
    admin_multilabel_payload,
    analyze_existing_complaints as analyze_existing_multilabel,
    multilabel_chart_data,
    multilabel_complaints,
    multilabel_state,
    multilabel_summary,
    review_category,
    running_multilabel_batch,
    sync_multilabel_review,
)
from app.models import (
    db,
    User,
    Complaint,
    ComplaintDuplicate,
    ComplaintEmbedding,
    ComplaintCluster,
    ComplaintClusterAssignment,
    ClusteringRun,
    DepartmentOffice,
    SpamReviewEvent,
    StudentInvite,
)
from ml.spam_features import SPAM_LABELS
from app.offices import category_names, department_names, rename_department
from ml.similarity import active_model_info, embedding_backend, rank_complaints
from app.utils import (
    INSTITUTIONAL_EMAIL_MESSAGE,
    admin_required,
    is_valid_institutional_email,
    normalize_email,
)
from app.ner_records import (
    analyze_existing_entities,
    entity_payload,
    filtered_entities,
    ner_chart_data,
    ner_summary,
    review_entity,
    running_ner_batch,
)
from app.smart_reply_records import (
    feedback_from_submission,
    generate_for_complaint,
    latest_prediction,
    prediction_payload,
    discard_prediction,
    smart_reply_summary,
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
        clustering=clustering_summary(),
        emotions=emotion_summary(),
        multilabel=multilabel_summary(),
        ner=ner_summary(),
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
    spam_label = request.args.get("spam_label", "").strip()
    spam_review = request.args.get("spam_review", "").strip()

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
    if spam_label:
        if spam_label == "not_analyzed":
            query = query.filter(
                db.or_(
                    Complaint.spam_label.is_(None),
                    Complaint.spam_label == "",
                    Complaint.spam_label == "not_analyzed",
                )
            )
        else:
            query = query.filter(Complaint.spam_label == spam_label)
    if spam_review == "1":
        query = query.filter(Complaint.needs_spam_review.is_(True))
    elif spam_review == "0":
        query = query.filter(
            db.or_(
                Complaint.needs_spam_review.is_(False),
                Complaint.needs_spam_review.is_(None),
            )
        )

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
        selected_spam_label=spam_label,
        selected_spam_review=spam_review,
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
    spam_history = (
        SpamReviewEvent.query.filter_by(complaint_id=complaint.id)
        .order_by(SpamReviewEvent.created_at.desc())
        .all()
    )
    return render_template(
        "admin/complaint_detail.html",
        complaint=complaint,
        departments=department_names(complaint.department),
        categories=category_names(),
        duplicates=duplicates,
        spam_history=spam_history,
        spam_labels=SPAM_LABELS,
        emotion=emotion_payload(complaint),
        multilabel=admin_multilabel_payload(complaint),
        smart_reply=prediction_payload(latest_prediction(complaint.id, current_user.id)),
        smart_reply_generate_url=url_for(
            "admin.generate_smart_reply", complaint_id=complaint.id
        ),
        smart_reply_feedback_url=url_for(
            "admin.smart_reply_feedback", complaint_id=complaint.id
        ),
        smart_reply_textarea_id="admin_response",
        ner=entity_payload(complaint, include_rejected=True),
        allow_ner_review=True,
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

    previous_category = complaint.category
    apply_category_correction(complaint, new_category, new_department)
    if previous_category != complaint.category and complaint.multilabel_analysis_status in {"analyzed", "uncertain"}:
        sync_multilabel_review(complaint)
    if admin_response and add_response(complaint, current_user, admin_response):
        if not feedback_from_submission(complaint, current_user, request.form, admin_response):
            db.session.rollback()
            flash("This draft is unavailable. Review the complaint before sending a new reply.", "warning")
            return redirect(url_for("admin.complaint_detail", complaint_id=complaint_id))

    complaint.updated_at = datetime.now(timezone.utc)
    db.session.commit()

    flash(f"Complaint #{complaint.id} updated successfully.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))


@admin_bp.route("/complaints/<int:complaint_id>/smart-reply", methods=["POST"])
@login_required
@admin_required
def generate_smart_reply(complaint_id):
    """Recommend a reply draft. Status, priority, category, and department stay unchanged."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        return jsonify({"error": "Complaint not found"}), 404
    before = {
        "status": complaint.status,
        "priority": complaint.priority,
        "category": complaint.category,
        "department": complaint.department,
        "admin_response": complaint.admin_response,
    }
    # Run smart-reply inference for an admin-reviewed draft only.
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


@admin_bp.route("/complaints/<int:complaint_id>/smart-reply/feedback", methods=["POST"])
@login_required
@admin_required
def smart_reply_feedback(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        return jsonify({"error": "Complaint not found"}), 404
    data = request.get_json(silent=True) or request.form
    row = discard_prediction(complaint, current_user, data)
    if row is None:
        return jsonify({"error": "Feedback could not be recorded"}), 400
    db.session.commit()
    return jsonify({"ok": True, "action": row.action, "sent": False})


@admin_bp.route("/complaints/<int:complaint_id>/spam-review", methods=["POST"])
@login_required
@admin_required
def review_spam(complaint_id):
    """Record an administrator spam decision. The original AI label stays stored."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))

    action = request.form.get("action", "").strip()
    previous = complaint.spam_label or "not_analyzed"
    new_label = previous
    note = request.form.get("note", "").strip()

    if action == "mark_genuine":
        new_label = "genuine"
        complaint.spam_label = "genuine"
        complaint.needs_spam_review = False
        complaint.spam_reason = "An administrator marked this complaint as genuine."
    elif action == "confirm_spam":
        new_label = "spam"
        complaint.spam_label = "spam"
        complaint.needs_spam_review = False
        complaint.spam_reason = "An administrator confirmed this complaint as spam."
    elif action == "correct":
        corrected = request.form.get("corrected_label", "").strip()
        if corrected not in SPAM_LABELS:
            flash("Choose a valid spam label.", "warning")
            return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))
        new_label = corrected
        complaint.spam_label = corrected
        complaint.needs_spam_review = False
        complaint.spam_reason = "An administrator corrected the spam prediction."
    elif action == "clear_review":
        complaint.needs_spam_review = False
        complaint.spam_reason = (
            complaint.spam_reason or "An administrator removed the review flag."
        )
    else:
        flash("Choose a valid spam review action.", "warning")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))

    if not complaint.spam_original_label:
        complaint.spam_original_label = previous
        complaint.spam_original_confidence = complaint.spam_confidence

    db.session.add(
        SpamReviewEvent(
            complaint_id=complaint.id,
            actor_id=current_user.id,
            action=action,
            previous_label=previous,
            new_label=new_label,
            note=note or None,
        )
    )
    complaint.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash("Spam review saved. The original AI prediction is still stored.", "success")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))


@admin_bp.route("/complaints/<int:complaint_id>/duplicate-review", methods=["POST"])
@login_required
@admin_required
def review_duplicate(complaint_id):
    """Record a duplicate decision. Complaints are not merged, closed, or deleted."""
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))
    related_id = request.form.get("related_id", type=int)
    action = request.form.get("action", "").strip()
    if not related_id or related_id == complaint.id:
        flash("Choose a related complaint to review.", "warning")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))
    if not review_duplicate_pair(
        complaint.id,
        related_id,
        action,
        actor_id=current_user.id,
        note=request.form.get("note", ""),
    ):
        flash("That duplicate suggestion could not be updated.", "warning")
        return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))
    flash("Duplicate review saved. No complaint was merged or deleted.", "success")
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
    spam_metrics = {}
    spam_report = getattr(Config, "SPAM_EVALUATION_PATH", Config.MODELS_DIR / "spam_evaluation.json")
    if spam_report.exists():
        try:
            spam_metrics = json.loads(spam_report.read_text(encoding="utf-8"))
        except Exception:
            spam_metrics = {}
    analyzed = Complaint.query.filter(
        Complaint.spam_label.isnot(None),
        Complaint.spam_label != "",
        Complaint.spam_label != "not_analyzed",
    ).count()
    spam_counts = {
        "genuine": Complaint.query.filter_by(spam_label="genuine").count(),
        "spam": Complaint.query.filter_by(spam_label="spam").count(),
        "meaningless": Complaint.query.filter_by(spam_label="meaningless").count(),
        "irrelevant": Complaint.query.filter_by(spam_label="irrelevant").count(),
        "review": Complaint.query.filter(Complaint.needs_spam_review.is_(True)).count(),
        "not_analyzed": Complaint.query.filter(
            db.or_(
                Complaint.spam_label.is_(None),
                Complaint.spam_label == "",
                Complaint.spam_label == "not_analyzed",
            )
        ).count(),
    }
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
        spam_analyzed=analyzed,
        spam_counts=spam_counts,
        spam_metrics=spam_metrics,
        spam_chart={
            "Genuine": spam_counts["genuine"],
            "Spam": spam_counts["spam"],
            "Meaningless": spam_counts["meaningless"],
            "Irrelevant": spam_counts["irrelevant"],
        },
        semantic=semantic_insight_stats(),
        clustering=clustering_summary(),
        emotions=emotion_summary(),
        multilabel=multilabel_summary(),
        smart_reply=smart_reply_summary(),
        ner=ner_summary(),
        ner_charts=ner_chart_data(),
    )


def _cluster_page_payload(run):
    if run is None:
        return None
    clusters = (
        ComplaintCluster.query.filter_by(run_id=run.id)
        .order_by(ComplaintCluster.cluster_index)
        .all()
    )
    assignments = ComplaintClusterAssignment.query.filter_by(run_id=run.id).all()
    cards = []
    total = run.complaint_count or len(assignments) or 1
    scatter = []
    centroids = {}
    for cluster in clusters:
        rows = [row for row in assignments if row.cluster_id == cluster.id]
        pending = in_progress = resolved = high = 0
        departments = {}
        for assignment in rows:
            complaint = assignment.complaint
            if complaint is None:
                continue
            if complaint.status == "Pending":
                pending += 1
            elif complaint.status == "In Progress":
                in_progress += 1
            elif complaint.status == "Resolved":
                resolved += 1
            if complaint.priority == "High":
                high += 1
            departments[complaint.department] = departments.get(complaint.department, 0) + 1
            if assignment.pca_x is not None and assignment.pca_y is not None:
                scatter.append(
                    {
                        "x": assignment.pca_x,
                        "y": assignment.pca_y,
                        "cluster": cluster.cluster_index,
                        "name": cluster.display_name,
                        "title": complaint.title,
                        "id": complaint.id,
                    }
                )
        cards.append(
            {
                "cluster": cluster,
                "percent": round((cluster.size / total) * 100, 1),
                "pending": pending,
                "in_progress": in_progress,
                "resolved": resolved,
                "high": high,
                "departments": sorted(departments, key=departments.get, reverse=True),
            }
        )
    projection = (run.metrics or {}).get("projection") or {}
    for index, point in enumerate(projection.get("centroids") or []):
        centroids[index] = point
    return {
        "run": run,
        "cards": cards,
        "scatter": scatter,
        "centroids": [
            {"x": point[0], "y": point[1], "cluster": index}
            for index, point in centroids.items()
        ],
        "distribution": {card["cluster"].display_name: card["cluster"].size for card in cards},
        "insights": cluster_insights(run),
        "history": ClusteringRun.query.order_by(ClusteringRun.id.desc()).limit(12).all(),
        "summary": clustering_summary(),
    }


@admin_bp.route("/clustering")
@login_required
@admin_required
def clustering():
    run = latest_completed_run()
    payload = _cluster_page_payload(run)
    return render_template(
        "admin/clustering.html",
        payload=payload,
        clustering=clustering_summary(),
        history=ClusteringRun.query.order_by(ClusteringRun.id.desc()).limit(12).all(),
    )


@admin_bp.route("/clustering/run", methods=["POST"])
@login_required
@admin_required
def run_clustering():
    mode = request.form.get("mode", "auto")
    manual_k = request.form.get("manual_k", "").strip()
    chosen = None
    if mode == "manual":
        from ml.clustering import validate_manual_k_basic

        chosen, message = validate_manual_k_basic(manual_k)
        if chosen is None:
            flash(message, "warning")
            return redirect(url_for("admin.clustering"))
    result = execute_clustering_run(manual_k=chosen, persist=True)
    if not result.get("ok"):
        flash(result.get("error") or "Clustering could not be completed.", "warning")
    else:
        flash("Clustering run saved. Previous runs were kept.", "success")
    return redirect(url_for("admin.clustering"))


@admin_bp.route("/clustering/<int:cluster_id>")
@login_required
@admin_required
def cluster_detail(cluster_id):
    cluster = db.session.get(ComplaintCluster, cluster_id)
    if cluster is None:
        flash("That cluster was not found.", "warning")
        return redirect(url_for("admin.clustering"))
    search = request.args.get("search", "").strip()
    status = request.args.get("status", "").strip()
    priority = request.args.get("priority", "").strip()
    sort = request.args.get("sort", "distance").strip()
    page = request.args.get("page", 1, type=int) or 1
    query = ComplaintClusterAssignment.query.filter_by(cluster_id=cluster.id)
    rows = query.all()
    filtered = []
    for assignment in rows:
        complaint = assignment.complaint
        if complaint is None:
            continue
        haystack = f"{complaint.title} {complaint.description}".lower()
        if search and search.lower() not in haystack:
            continue
        if status and complaint.status != status:
            continue
        if priority and complaint.priority != priority:
            continue
        filtered.append(assignment)
    if sort == "priority":
        rank = {"High": 0, "Medium": 1, "Low": 2}
        filtered.sort(key=lambda row: rank.get(row.complaint.priority, 9))
    elif sort == "status":
        filtered.sort(key=lambda row: row.complaint.status or "")
    else:
        filtered.sort(key=lambda row: row.distance if row.distance is not None else 10**9)
    per_page = 10
    pages = max(1, (len(filtered) + per_page - 1) // per_page)
    page = min(max(page, 1), pages)
    start = (page - 1) * per_page
    representative_ids = []
    if cluster.representative_ids:
        try:
            representative_ids = json.loads(cluster.representative_ids)
        except Exception:
            representative_ids = []
    representatives = [
        db.session.get(Complaint, complaint_id) for complaint_id in representative_ids
    ]
    return render_template(
        "admin/cluster_detail.html",
        cluster=cluster,
        assignments=filtered[start : start + per_page],
        representatives=[row for row in representatives if row is not None],
        search=search,
        selected_status=status,
        selected_priority=priority,
        sort=sort,
        page=page,
        pages=pages,
        total=len(filtered),
    )


@admin_bp.route("/clustering/<int:cluster_id>/rename", methods=["POST"])
@login_required
@admin_required
def rename_cluster(cluster_id):
    cluster = db.session.get(ComplaintCluster, cluster_id)
    if cluster is None:
        flash("That cluster was not found.", "warning")
        return redirect(url_for("admin.clustering"))
    custom = request.form.get("custom_name", "").strip()
    cluster.custom_name = custom[:120] or None
    db.session.commit()
    flash("Cluster display name saved. The generated name was kept.", "success")
    return redirect(url_for("admin.cluster_detail", cluster_id=cluster.id))


def _emotion_table_rows():
    search = request.args.get("search", "").strip()
    emotion = request.args.get("emotion", "").strip()
    department = request.args.get("department", "").strip()
    category = request.args.get("category", "").strip()
    status = request.args.get("status", "").strip()
    day = request.args.get("day", "").strip()
    page = request.args.get("page", 1, type=int) or 1
    query = Complaint.query.order_by(Complaint.id.desc())
    rows = []
    for complaint in query.all():
        payload = emotion_payload(complaint)
        haystack = f"{complaint.id} {complaint.title} {complaint.description}".lower()
        if search and search.lower() not in haystack:
            continue
        if emotion and complaint.primary_emotion != emotion and not any(
            (item.get("label") if isinstance(item, dict) else item) == emotion
            for item in payload["secondary_emotions"]
        ):
            continue
        if department and complaint.department != department:
            continue
        if category and complaint.category != category:
            continue
        current_status = complaint.emotion_analysis_status or "not_analyzed"
        if status and current_status != status:
            continue
        if day and (not complaint.created_at or complaint.created_at.strftime("%Y-%m-%d") != day):
            continue
        rows.append({"complaint": complaint, "emotion": payload})
    per_page = 12
    pages = max(1, (len(rows) + per_page - 1) // per_page)
    page = min(max(page, 1), pages)
    start = (page - 1) * per_page
    return {
        "rows": rows[start : start + per_page],
        "page": page,
        "pages": pages,
        "total": len(rows),
        "search": search,
        "emotion": emotion,
        "department": department,
        "category": category,
        "status": status,
        "day": day,
    }


@admin_bp.route("/emotions")
@login_required
@admin_required
def emotions():
    from app.emotion_records import emotion_chart_data
    from ml.emotion_detection import model_info, supported_labels

    table = _emotion_table_rows()
    info = model_info()
    return render_template(
        "admin/emotions.html",
        summary=emotion_summary(),
        charts=emotion_chart_data(),
        table=table,
        model=info,
        labels=supported_labels() or [],
        departments=department_names(),
        categories=category_names(),
        running=running_emotion_batch(),
    )


@admin_bp.route("/emotions/analyze", methods=["POST"])
@login_required
@admin_required
def analyze_emotions_route():
    if running_emotion_batch():
        flash("Emotion analysis is already in progress.", "warning")
        return redirect(url_for("admin.emotions"))
    result = analyze_existing_complaints(missing_only=True, reanalyze_version=True)
    if not result.get("ok"):
        flash(result.get("error") or "Emotion analysis could not be completed.", "warning")
    elif result.get("failed"):
        flash(f"Processed {result['processed']} complaints. {result['failed']} failed and can be retried.", "warning")
    else:
        flash(
            f"Emotion analysis finished. Processed {result.get('processed', 0)} complaints.",
            "success",
        )
    return redirect(url_for("admin.emotions"))


def _multilabel_table_rows(complaints=None):
    search = request.args.get("search", "").strip()
    category = request.args.get("category", "").strip()
    department = request.args.get("department", "").strip()
    review = request.args.get("review", "").strip()
    scope = request.args.get("scope", "").strip()
    day = request.args.get("day", "").strip()
    sort = request.args.get("sort", "id").strip() or "id"
    page = request.args.get("page", 1, type=int) or 1
    rows = []
    if complaints is None:
        complaints = multilabel_complaints()
    for complaint in complaints:
        payload = multilabel_state(complaint)
        visible = [row.category for row in payload["visible"]]
        additional = [name for name in visible if name != complaint.category]
        haystack = f"{complaint.id} {complaint.title} {complaint.description}".lower()
        if search and search.lower() not in haystack:
            continue
        if category and complaint.category != category and category not in visible:
            continue
        if department and complaint.department != department:
            continue
        statuses = {(row.review_status or "pending") for row in payload["rows"]}
        if review == "awaiting" and not complaint.multilabel_needs_review:
            continue
        if review and review != "awaiting" and review not in statuses:
            continue
        if scope and scope != payload["scope"]:
            continue
        if day and (
            not complaint.created_at
            or complaint.created_at.strftime("%Y-%m-%d") != day
        ):
            continue
        rows.append(
            {
                "complaint": complaint,
                "additional": additional,
                "count": len(visible),
                "review": (
                    "awaiting"
                    if complaint.multilabel_needs_review
                    else (complaint.multilabel_analysis_status or "not_analyzed")
                ),
                "status": complaint.multilabel_analysis_status or "not_analyzed",
            }
        )
    if sort == "title":
        rows.sort(key=lambda item: (item["complaint"].title or "").lower())
    elif sort == "count":
        rows.sort(key=lambda item: item["count"], reverse=True)
    elif sort == "date":
        rows.sort(
            key=lambda item: item["complaint"].created_at or datetime.min,
            reverse=True,
        )
    else:
        rows.sort(key=lambda item: item["complaint"].id, reverse=True)
    per_page = 12
    pages = max(1, (len(rows) + per_page - 1) // per_page)
    page = min(max(page, 1), pages)
    start = (page - 1) * per_page
    return {
        "rows": rows[start : start + per_page],
        "page": page,
        "pages": pages,
        "total": len(rows),
        "search": search,
        "category": category,
        "department": department,
        "review": review,
        "scope": scope,
        "day": day,
        "sort": sort,
    }


@admin_bp.route("/multilabel")
@login_required
@admin_required
def multilabel():
    from ml.multilabel_detection import model_info

    complaints = multilabel_complaints()
    return render_template(
        "admin/multilabel.html",
        summary=multilabel_summary(complaints),
        charts=multilabel_chart_data(complaints),
        table=_multilabel_table_rows(complaints),
        model=model_info(),
        departments=department_names(),
        categories=category_names(),
        running=running_multilabel_batch(),
    )


@admin_bp.route("/multilabel/analyze", methods=["POST"])
@login_required
@admin_required
def analyze_multilabel_route():
    if running_multilabel_batch():
        flash("Multi-category analysis is already in progress.", "warning")
        return redirect(url_for("admin.multilabel"))
    result = analyze_existing_multilabel(missing_only=True, reanalyze_version=True)
    if not result.get("ok"):
        flash(result.get("error") or "Multi-category analysis could not be completed.", "warning")
    elif result.get("failed"):
        flash(
            f"Processed {result['processed']} complaints. {result['failed']} failed and can be retried.",
            "warning",
        )
    else:
        flash(
            f"Multi-category analysis finished. Processed {result.get('processed', 0)} complaints.",
            "success",
        )
    return redirect(url_for("admin.multilabel"))


@admin_bp.route("/complaints/<int:complaint_id>/category-review", methods=["POST"])
@login_required
@admin_required
def review_multilabel_category(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))
    ok, message = review_category(
        complaint,
        request.form.get("action", ""),
        category=request.form.get("category", ""),
        actor_id=current_user.id,
        note=request.form.get("note", ""),
        new_primary=request.form.get("new_primary", ""),
    )
    flash(message, "success" if ok else "warning")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))


def semantic_insight_stats():
    """Database counts for semantic duplicate review. Suggestions are not merged."""
    info = active_model_info()
    pending = ComplaintDuplicate.query.filter(
        db.or_(
            ComplaintDuplicate.review_status.is_(None),
            ComplaintDuplicate.review_status == "",
            ComplaintDuplicate.review_status == "pending",
        )
    ).count()
    confirmed = ComplaintDuplicate.query.filter_by(review_status="confirmed").count()
    dismissed = ComplaintDuplicate.query.filter_by(review_status="dismissed").count()
    analyzed = ComplaintEmbedding.query.count()
    repeated = (
        db.session.query(Complaint.category, func.count(ComplaintDuplicate.id))
        .join(
            ComplaintDuplicate,
            ComplaintDuplicate.related_complaint_id == Complaint.id,
        )
        .group_by(Complaint.category)
        .order_by(func.count(ComplaintDuplicate.id).desc())
        .limit(8)
        .all()
    )
    evaluation = {}
    report_path = getattr(
        Config,
        "SEMANTIC_EVALUATION_PATH",
        Config.MODELS_DIR / "semantic_similarity_evaluation.json",
    )
    if report_path.exists():
        try:
            evaluation = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            evaluation = {}
    return {
        "analyzed": analyzed,
        "pairs": ComplaintDuplicate.query.count(),
        "confirmed": confirmed,
        "dismissed": dismissed,
        "pending": pending,
        "repeated": repeated,
        "backend": info["backend"],
        "available": info["available"],
        "threshold": info["threshold"],
        "model_name": info["model_name"],
        "error": info["error"],
        "evaluation": evaluation,
        "chart": {
            "Pending": pending,
            "Confirmed": confirmed,
            "Dismissed": dismissed,
        },
    }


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


@admin_bp.route("/entities")
@login_required
@admin_required
def entities():
    page = max(1, request.args.get("page", 1, type=int) or 1)
    query = filtered_entities(request.args)
    pagination = query.paginate(page=page, per_page=20, error_out=False)
    return render_template(
        "admin/entities.html",
        summary=ner_summary(),
        charts=ner_chart_data(),
        rows=pagination.items,
        pagination=pagination,
        filters=request.args,
    )


@admin_bp.route("/entities/analyze", methods=["POST"])
@login_required
@admin_required
def analyze_entities_route():
    if running_ner_batch():
        flash("Entity analysis is already in progress.", "warning")
        return redirect(url_for("admin.entities"))
    result = analyze_existing_entities(missing_only=True, reanalyze_version=True)
    if not result.get("ok"):
        flash(result.get("error") or "Entity analysis could not be completed.", "warning")
    else:
        flash(
            f"Entity analysis finished. Processed {result.get('processed', 0)} complaints.",
            "success",
        )
    return redirect(url_for("admin.entities"))


@admin_bp.route("/complaints/<int:complaint_id>/entities", methods=["POST"])
@login_required
@admin_required
def review_complaint_entity(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if not complaint:
        flash("Complaint not found", "danger")
        return redirect(url_for("admin.complaints"))
    ok, message = review_entity(
        complaint, current_user, request.form.get("action", ""), request.form
    )
    flash(message, "success" if ok else "warning")
    return redirect(url_for("admin.complaint_detail", complaint_id=complaint.id))
