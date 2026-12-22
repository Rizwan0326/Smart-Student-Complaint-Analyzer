"""Staff desk, review flag, history, replies, and negation handling."""

from datetime import datetime, timedelta, timezone

import pytest

from app import create_app
from app.models import Complaint, ComplaintCorrection, DepartmentOffice, User, db
from app.offices import ensure_departments, rename_department
from app.workflow import is_overdue
from ml.preprocessing import preprocess_pipeline


@pytest.fixture
def app():
    application = create_app("testing")
    with application.app_context():
        db.create_all()
        ensure_departments()
        admin = User(
            name="Campus Administrator", email="100010@students.au.edu.pk", role="admin"
        )
        admin.set_password("Admin@123")
        student = User(
            name="Ali Raza",
            email="242750@students.au.edu.pk",
            role="student",
            approval_status="approved",
        )
        student.set_password("Student@123")
        staff = User(
            name="IT Support Staff",
            email="100011@students.au.edu.pk",
            role="staff",
            department="IT Support",
            login_enabled=True,
            approval_status="approved",
        )
        staff.set_password("Staff@123")
        other = User(
            name="Hostel Staff",
            email="100012@students.au.edu.pk",
            role="staff",
            department="Hostel Administration",
            login_enabled=True,
            approval_status="approved",
        )
        other.set_password("Staff@123")
        db.session.add_all([admin, student, staff, other])
        db.session.commit()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def _login(client, email, password):
    return client.post(
        "/login", data={"email": email, "password": password}, follow_redirects=True
    )


def _complaint(student_id, department, **kwargs):
    values = dict(
        student_id=student_id,
        title="Library Wi-Fi keeps dropping",
        description="The connection fails during class.",
        category="IT & Wi-Fi",
        sentiment="Negative",
        sentiment_score=-0.4,
        priority="High",
        department=department,
        confidence=22.0,
        confidence_missing=False,
        status="Pending",
    )
    values.update(kwargs)
    row = Complaint(**values)
    db.session.add(row)
    db.session.commit()
    return row


def test_negations_stay_in_the_cleaned_text():
    tokens = preprocess_pipeline(
        "The wifi is not working and there is no internet."
    ).split()
    assert "not" in tokens
    assert "no" in tokens


def test_staff_sees_only_their_department(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        own = _complaint(student.id, "IT Support", title="Portal login fails")
        _complaint(student.id, "Hostel Administration", title="Hostel water stopped")
        own_title = own.title
    page = _login(client, "100011@students.au.edu.pk", "Staff@123")
    assert b"Portal login fails" in page.data
    assert b"Hostel water stopped" not in page.data
    assert own_title == "Portal login fails"


def test_staff_reply_is_visible_to_the_student_only(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        row = _complaint(student.id, "IT Support")
        complaint_id = row.id
    _login(client, "100011@students.au.edu.pk", "Staff@123")
    saved = client.post(
        f"/staff/complaints/{complaint_id}/update",
        data={"status": "In Progress", "response": "The access point was restarted."},
        follow_redirects=True,
    )
    assert b"The access point was restarted." in saved.data
    client.get("/logout", follow_redirects=True)
    student_page = _login(client, "242750@students.au.edu.pk", "Student@123")
    detail = client.get(f"/student/complaints/{complaint_id}")
    assert b"The access point was restarted." in detail.data
    assert b"In Progress" in student_page.data or b"In Progress" in detail.data


def test_other_department_staff_cannot_open_the_complaint(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        row = _complaint(student.id, "IT Support")
        complaint_id = row.id
    _login(client, "100012@students.au.edu.pk", "Staff@123")
    blocked = client.get(f"/staff/complaints/{complaint_id}", follow_redirects=True)
    assert b"not assigned to your department" in blocked.data


def test_low_confidence_is_flagged_without_changing_department(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        row = _complaint(student.id, "IT Support", confidence=18.5)
        complaint_id = row.id
        department_before = row.department
    _login(client, "100010@students.au.edu.pk", "Admin@123")
    page = client.get("/admin/complaints")
    assert b"Needs Admin Review" in page.data
    with app.app_context():
        stored = db.session.get(Complaint, complaint_id)
        assert stored.department == department_before
        assert stored.status == "Pending"


def test_category_correction_is_stored(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        row = _complaint(student.id, "General Administration", category="Other")
        complaint_id = row.id
    _login(client, "100010@students.au.edu.pk", "Admin@123")
    client.post(
        f"/admin/complaints/{complaint_id}/update",
        data={
            "status": "Pending",
            "category": "Technical Support",
            "department": "General Administration",
            "admin_response": "",
        },
        follow_redirects=True,
    )
    with app.app_context():
        stored = db.session.get(Complaint, complaint_id)
        correction = ComplaintCorrection.query.filter_by(
            complaint_id=complaint_id
        ).one()
        assert stored.category == "Technical Support"
        assert stored.department == "IT Department"
        assert correction.original_category == "Other"
        assert correction.corrected_category == "Technical Support"


def test_date_filter_and_overdue_list(app, client):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        old = _complaint(student.id, "IT Support", title="Old open portal fault")
        old.created_at = datetime.now(timezone.utc) - timedelta(days=10)
        recent = _complaint(student.id, "IT Support", title="Fresh portal fault")
        recent.created_at = datetime.now(timezone.utc)
        db.session.commit()
        assert is_overdue(old) is True
        assert is_overdue(recent) is False
    _login(client, "100010@students.au.edu.pk", "Admin@123")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    filtered = client.get(f"/admin/complaints?date_from={today}&date_to={today}")
    assert b"Fresh portal fault" in filtered.data
    assert b"Old open portal fault" not in filtered.data
    dashboard = client.get("/admin/dashboard")
    assert b"Old open portal fault" in dashboard.data
    assert b"Overdue open complaints" in dashboard.data


def test_deactivated_staff_cannot_sign_in(app, client):
    with app.app_context():
        staff = User.query.filter_by(email="100011@students.au.edu.pk").first()
        staff.login_enabled = False
        db.session.commit()
    page = _login(client, "100011@students.au.edu.pk", "Staff@123")
    assert b"deactivated" in page.data
    assert b"My Department" not in page.data


def test_rename_updates_the_label_and_keeps_the_complaint(app):
    with app.app_context():
        student = User.query.filter_by(email="242750@students.au.edu.pk").first()
        row = _complaint(student.id, "IT Department", title="Keep this complaint")
        office = DepartmentOffice.query.filter_by(name="IT Department").one()
        ok, _message = rename_department(office, "Campus Network Office")
        stored = db.session.get(Complaint, row.id)
        assert ok is True
        assert stored.title == "Keep this complaint"
        assert stored.department == "Campus Network Office"
