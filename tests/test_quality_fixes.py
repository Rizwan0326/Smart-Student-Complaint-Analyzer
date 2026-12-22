"""Regression tests for routing, deletion, access control, validation, and NLTK startup."""

import pytest
from sqlalchemy import text

from app import create_app
from app.models import (
    Complaint,
    ComplaintCorrection,
    ComplaintDuplicate,
    ComplaintResponse,
    ComplaintStatusEvent,
    DepartmentOffice,
    User,
    db,
    delete_complaint_record,
)
from app.offices import ensure_departments, rename_department


@pytest.fixture
def app():
    application = create_app("testing")
    with application.app_context():
        db.create_all()
        ensure_departments()
        admin = User(
            name="Admin",
            email="100001@students.au.edu.pk",
            role="admin",
            login_enabled=True,
        )
        admin.set_password("Admin@123")
        student = User(
            name="Ali",
            email="242715@students.au.edu.pk",
            role="student",
            approval_status="approved",
            login_enabled=True,
        )
        student.set_password("Student@123")
        pending = User(
            name="Pending",
            email="242799@students.au.edu.pk",
            role="student",
            approval_status="pending",
            login_enabled=True,
        )
        pending.set_password("Student@123")
        staff = User(
            name="IT Staff",
            email="100002@students.au.edu.pk",
            role="staff",
            department="IT Department",
            login_enabled=True,
        )
        staff.set_password("Staff@123")
        db.session.add_all([admin, student, pending, staff])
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


def test_renamed_department_is_used_and_not_recreated(app, monkeypatch):
    monkeypatch.setattr(
        "ml.prediction.predict_category", lambda text: ("Technical Support", 91.0)
    )
    with app.app_context():
        office = DepartmentOffice.query.filter_by(category="Technical Support").one()
        ok, _message = rename_department(office, "Campus Network Office")
        assert ok is True
        ensure_departments()
        names = [
            row.name
            for row in DepartmentOffice.query.filter_by(
                category="Technical Support"
            ).all()
        ]
        assert names == ["Campus Network Office"]
        from ml.prediction import analyze_complaint

        result = analyze_complaint("The campus Wi-Fi is not working in the laboratory.")
        assert result["category"] == "Technical Support"
        assert result["department"] == "Campus Network Office"
        staff = User.query.filter_by(email="100002@students.au.edu.pk").one()
        assert staff.department == "Campus Network Office"


def test_delete_removes_only_the_selected_complaint_graph(app):
    with app.app_context():
        assert db.session.execute(text("PRAGMA foreign_keys")).scalar() == 1
        student = User.query.filter_by(role="student", approval_status="approved").one()
        first = Complaint(
            student_id=student.id,
            title="First",
            description="Alpha",
            category="Other",
            sentiment="Neutral",
            sentiment_score=0,
            priority="Low",
            department="IT Department",
            confidence=50,
            status="Pending",
        )
        second = Complaint(
            student_id=student.id,
            title="Second",
            description="Beta",
            category="Other",
            sentiment="Neutral",
            sentiment_score=0,
            priority="Low",
            department="IT Department",
            confidence=50,
            status="Pending",
        )
        db.session.add_all([first, second])
        db.session.flush()
        db.session.add(
            ComplaintResponse(complaint_id=first.id, author_id=student.id, body="Reply")
        )
        db.session.add(
            ComplaintStatusEvent(
                complaint_id=first.id, old_status=None, new_status="Pending"
            )
        )
        db.session.add(
            ComplaintCorrection(
                complaint_id=first.id,
                original_category="Other",
                corrected_category="Technical Support",
                complaint_text="First. Alpha",
            )
        )
        db.session.add(
            ComplaintDuplicate(
                complaint_id=first.id, related_complaint_id=second.id, similarity=80
            )
        )
        db.session.add(
            ComplaintDuplicate(
                complaint_id=second.id, related_complaint_id=first.id, similarity=75
            )
        )
        db.session.commit()
        kept_id = second.id
        delete_complaint_record(first)
        db.session.commit()
        assert db.session.get(Complaint, kept_id) is not None
        assert Complaint.query.count() == 1
        assert ComplaintResponse.query.count() == 0
        assert ComplaintStatusEvent.query.count() == 0
        assert ComplaintCorrection.query.count() == 0
        assert ComplaintDuplicate.query.count() == 0


def test_roles_cannot_cross_into_another_portal(client):
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    admin_attempt = client.post(
        "/student/complaints/new",
        data={
            "title": "Admin should not file this",
            "description": "This request must be rejected.",
        },
        follow_redirects=True,
    )
    assert (
        b"Administrative Overview" in admin_attempt.data
        or b"Access denied" in admin_attempt.data
    )
    client.get("/logout", follow_redirects=True)

    _login(client, "242799@students.au.edu.pk", "Student@123")
    pending = client.get("/student/dashboard", follow_redirects=True)
    assert (
        b"Waiting for approval" in pending.data
        or b"Account not approved" in pending.data
    )
    client.get("/logout", follow_redirects=True)

    _login(client, "242715@students.au.edu.pk", "Student@123")
    blocked = client.get("/staff/dashboard", follow_redirects=False)
    assert blocked.status_code in {302, 403}
    client.get("/logout", follow_redirects=True)

    _login(client, "100002@students.au.edu.pk", "Staff@123")
    student_page = client.get("/student/dashboard", follow_redirects=True)
    assert (
        b"My Department" in student_page.data or b"IT Department" in student_page.data
    )


def test_deactivated_staff_session_is_closed(app, client):
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    with app.app_context():
        staff = User.query.filter_by(email="100002@students.au.edu.pk").one()
        staff.login_enabled = False
        db.session.commit()
    page = client.get("/staff/dashboard", follow_redirects=True)
    assert b"deactivated" in page.data.lower() or b"Login" in page.data


def test_api_rejects_bad_input_without_writing(app, client):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    missing = client.post(
        "/api/complaints", json={"title": None, "description": "A real problem"}
    )
    assert missing.status_code == 400
    wrong_type = client.post("/api/analyze", json={"text": 15})
    assert wrong_type.status_code == 400
    with app.app_context():
        assert Complaint.query.count() == 0
    client.get("/logout", follow_redirects=True)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").one()
        row = Complaint(
            student_id=student.id,
            title="Keep",
            description="Keep",
            category="Other",
            sentiment="Neutral",
            sentiment_score=0,
            priority="Low",
            department="IT Department",
            confidence=10,
            status="Pending",
        )
        db.session.add(row)
        db.session.commit()
        complaint_id = row.id
    updated = client.put(
        f"/api/complaints/{complaint_id}",
        json={
            "status": "Closed",
            "department": "Not A Department",
        },
    )
    assert updated.status_code == 400
    with app.app_context():
        stored = db.session.get(Complaint, complaint_id)
        assert stored.status == "Pending"
        assert stored.department == "IT Department"


def test_admin_cannot_submit_through_the_api(client):
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    response = client.post(
        "/api/complaints",
        json={
            "title": "Not a student complaint",
            "description": "Administrators manage complaints instead of filing them here.",
        },
    )
    assert response.status_code == 403


def test_nltk_uses_installed_data_and_can_stay_offline(monkeypatch):
    import ml.preprocessing as preprocessing

    downloads = []
    monkeypatch.setattr(
        preprocessing.nltk, "download", lambda *args, **kwargs: downloads.append(args)
    )
    monkeypatch.setattr(preprocessing, "_resource_present", lambda name: True)
    preprocessing._NLTK_READY = False
    preprocessing.ensure_nltk_resources()
    assert downloads == []

    monkeypatch.setenv("NLTK_DOWNLOAD", "0")
    monkeypatch.setattr(preprocessing, "_resource_present", lambda name: False)
    preprocessing._NLTK_READY = False
    preprocessing.ensure_nltk_resources()
    assert downloads == []
    preprocessing._NLTK_READY = False


def test_csrf_rejects_a_browser_post_without_a_token():
    application = create_app("testing")
    application.config["CSRF_ENABLED"] = True
    response = application.test_client().post(
        "/login",
        data={
            "email": "242715@students.au.edu.pk",
            "password": "Student@123",
        },
    )
    assert response.status_code == 400


def test_production_refuses_the_development_secret(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app("production")
