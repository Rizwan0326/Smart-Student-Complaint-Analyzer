"""Status history, staff replies, category corrections, and review lists.

These helpers add rows. They do not delete users or complaints.
"""

from datetime import datetime, timedelta, timezone

from app.models import (
    db,
    Complaint,
    ComplaintCorrection,
    ComplaintResponse,
    ComplaintStatusEvent,
)

OVERDUE_DAYS = 7
OPEN_STATUSES = ("Pending", "In Progress")


def as_utc(value):
    """SQLite often returns naive timestamps. Treat those as UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def record_initial_status(complaint, actor_id=None):
    """Store the first Pending event after the complaint row has an id."""
    db.session.add(
        ComplaintStatusEvent(
            complaint_id=complaint.id,
            old_status=None,
            new_status=complaint.status or "Pending",
            actor_id=actor_id,
        )
    )


def record_status_change(complaint, old_status, new_status, actor_id=None):
    """Store a status change when the status actually moves."""
    if not new_status or old_status == new_status:
        return False
    db.session.add(
        ComplaintStatusEvent(
            complaint_id=complaint.id,
            old_status=old_status,
            new_status=new_status,
            actor_id=actor_id,
        )
    )
    complaint.status = new_status
    return True


def add_response(complaint, author, body):
    """Append a reply and keep the latest text on the complaint for older pages."""
    text = (body or "").strip()
    if not text or text == (complaint.admin_response or "").strip():
        return False
    previous = (complaint.admin_response or "").strip()
    if previous and not complaint.responses:
        db.session.add(
            ComplaintResponse(
                complaint_id=complaint.id,
                author_id=None,
                body=previous,
                created_at=complaint.updated_at or complaint.created_at,
            )
        )
    db.session.add(
        ComplaintResponse(
            complaint_id=complaint.id,
            author_id=author.id if author is not None else None,
            body=text,
        )
    )
    complaint.admin_response = text
    return True


def apply_category_correction(complaint, new_category, chosen_department):
    """Save a category correction and follow the routing table when the office was not changed."""
    from ml.prediction import CATEGORY_DEPARTMENT_MAP
    from app.offices import department_for_category

    if new_category not in CATEGORY_DEPARTMENT_MAP:
        new_category = complaint.category
    old_category = complaint.category
    old_department = complaint.department
    if new_category != old_category:
        db.session.add(
            ComplaintCorrection(
                complaint_id=complaint.id,
                original_category=old_category,
                corrected_category=new_category,
                complaint_text=f"{complaint.title}. {complaint.description}",
            )
        )
        complaint.category = new_category
        if not chosen_department or chosen_department == old_department:
            chosen_department = department_for_category(new_category)
    if chosen_department:
        complaint.department = chosen_department


def average_resolution_hours(complaints):
    """Mean hours from creation to the last update for resolved complaints."""
    hours = []
    for complaint in complaints:
        if complaint.status != "Resolved":
            continue
        start = as_utc(complaint.created_at)
        end = as_utc(complaint.updated_at)
        if start and end and end >= start:
            hours.append((end - start).total_seconds() / 3600)
    if not hours:
        return None
    return round(sum(hours) / len(hours), 1)


def is_overdue(complaint, now=None):
    """An open complaint is overdue after seven days."""
    if complaint.status not in OPEN_STATUSES:
        return False
    created = as_utc(complaint.created_at)
    if created is None:
        return False
    now = now or datetime.now(timezone.utc)
    return created <= now - timedelta(days=OVERDUE_DAYS)


def overdue_complaints(now=None):
    rows = Complaint.query.filter(Complaint.status.in_(OPEN_STATUSES)).all()
    overdue = [row for row in rows if is_overdue(row, now)]
    overdue.sort(
        key=lambda row: as_utc(row.created_at)
        or datetime.min.replace(tzinfo=timezone.utc)
    )
    return overdue


def unresolved_high_priority():
    return (
        Complaint.query.filter(
            Complaint.priority == "High",
            Complaint.status.in_(OPEN_STATUSES),
        )
        .order_by(Complaint.created_at.asc())
        .all()
    )
