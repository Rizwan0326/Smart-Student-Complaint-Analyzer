"""Department staff portal: one office, its complaints, replies, and status updates."""

from datetime import datetime, timezone

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import case

from app.models import Complaint, db
from app.utils import staff_required
from app.workflow import add_response, record_status_change

staff_bp = Blueprint('staff', __name__)


def _department_complaints():
    priority_rank = case(
        (Complaint.priority == 'High', 0),
        (Complaint.priority == 'Medium', 1),
        else_=2,
    )
    return (
        Complaint.query.filter_by(department=current_user.department)
        .order_by(priority_rank, Complaint.created_at.desc())
    )


@staff_bp.route('/dashboard')
@login_required
@staff_required
def dashboard():
    """Show only this staff member's department, highest priority first."""
    complaints = _department_complaints().all() if current_user.department else []
    return render_template(
        'staff/dashboard.html',
        complaints=complaints,
        department=current_user.department,
        pending=sum(1 for row in complaints if row.status == 'Pending'),
        in_progress=sum(1 for row in complaints if row.status == 'In Progress'),
        resolved=sum(1 for row in complaints if row.status == 'Resolved'),
    )


@staff_bp.route('/complaints/<int:complaint_id>')
@login_required
@staff_required
def complaint_detail(complaint_id):
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        flash('That complaint is not assigned to your department.', 'warning')
        return redirect(url_for('staff.dashboard'))
    return render_template('staff/complaint_detail.html', complaint=complaint)


@staff_bp.route('/complaints/<int:complaint_id>/update', methods=['POST'])
@login_required
@staff_required
def update_complaint(complaint_id):
    """Reply to the student and move the complaint forward. Other departments stay closed."""
    complaint = db.session.get(Complaint, complaint_id)
    if complaint is None or complaint.department != current_user.department:
        flash('That complaint is not assigned to your department.', 'warning')
        return redirect(url_for('staff.dashboard'))

    new_status = request.form.get('status', complaint.status)
    note = request.form.get('response', '').strip()
    allowed = {'Pending', 'In Progress', 'Resolved'}
    if new_status not in allowed:
        flash('Choose Pending, In Progress, or Resolved.', 'warning')
        return redirect(url_for('staff.complaint_detail', complaint_id=complaint.id))
    if new_status == 'Resolved' and not note and not complaint.admin_response:
        flash('Add a resolution note before closing this complaint.', 'warning')
        return redirect(url_for('staff.complaint_detail', complaint_id=complaint.id))

    record_status_change(complaint, complaint.status, new_status, current_user.id)
    if note:
        add_response(complaint, current_user, note)
    complaint.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash(f'Complaint #{complaint.id} updated.', 'success')
    return redirect(url_for('staff.complaint_detail', complaint_id=complaint.id))
