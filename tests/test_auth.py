"""Unit and integration tests for user authentication and Role-Based Access Control."""

import pytest
from app import create_app
from app.models import db, User, Complaint


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        # Seed test admin and test student
        admin = User(name="Test Admin", email="100002@students.au.edu.pk", role="admin")
        admin.set_password("AdminPass123")
        db.session.add(admin)

        student = User(
            name="Test Student", email="242718@students.au.edu.pk", role="student"
        )
        student.set_password("StudentPass123")
        db.session.add(student)

        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def test_password_hashing():
    user = User(name="Demo", email="242719@students.au.edu.pk", role="student")
    user.set_password("Secret123")
    assert user.password_hash != "Secret123"
    assert user.check_password("Secret123") is True
    assert user.check_password("WrongPass") is False


def test_user_roles(app):
    with app.app_context():
        admin = User.query.filter_by(email="100002@students.au.edu.pk").first()
        student = User.query.filter_by(email="242718@students.au.edu.pk").first()

        assert admin.is_admin is True
        assert student.is_admin is False


def test_login_success(client):
    res = client.post(
        "/login",
        data={"email": "242718@students.au.edu.pk", "password": "StudentPass123"},
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Student Dashboard" in res.data or b"Dashboard" in res.data


def test_login_invalid_password(client):
    res = client.post(
        "/login",
        data={"email": "242718@students.au.edu.pk", "password": "WrongPassword"},
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Invalid email or password" in res.data


def test_student_registration(client, app):
    res = client.post(
        "/register",
        data={
            "name": "New Student",
            "email": "242720@students.au.edu.pk",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Waiting for approval" in res.data
    with app.app_context():
        user = User.query.filter_by(email="242720@students.au.edu.pk").first()
        assert user is not None
        assert user.role == "student"
        assert user.approval_status == "pending"

    dashboard = client.get("/student/dashboard", follow_redirects=False)
    assert dashboard.status_code == 302
    assert "/student/account-status" in dashboard.headers["Location"]

    client.post(
        "/student/complaints/new",
        data={
            "title": "Random complaint",
            "description": "This should not be stored before approval.",
        },
        follow_redirects=True,
    )
    with app.app_context():
        assert Complaint.query.count() == 0


def test_admin_can_preapprove_student_before_signup(client, app):
    client.post(
        "/login",
        data={"email": "100002@students.au.edu.pk", "password": "AdminPass123"},
        follow_redirects=True,
    )
    added = client.post(
        "/admin/students/add",
        data={"name": "New Joiner", "email": "242730@students.au.edu.pk"},
        follow_redirects=True,
    )
    assert added.status_code == 200
    assert b"will not need another approval" in added.data
    client.get("/logout", follow_redirects=True)

    registered = client.post(
        "/register",
        data={
            "name": "New Joiner",
            "email": "242730@students.au.edu.pk",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert b"Student Dashboard" in registered.data
    with app.app_context():
        user = User.query.filter_by(email="242730@students.au.edu.pk").first()
        assert user is not None
        assert user.approval_status == "approved"
        assert user.name == "New Joiner"


def test_admin_approval_opens_dashboard_and_complaints(client, app):
    client.post(
        "/register",
        data={
            "name": "Waiting Student",
            "email": "242722@students.au.edu.pk",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    client.get("/logout", follow_redirects=True)

    client.post(
        "/login",
        data={"email": "100002@students.au.edu.pk", "password": "AdminPass123"},
        follow_redirects=True,
    )
    with app.app_context():
        student = User.query.filter_by(email="242722@students.au.edu.pk").first()
        student_id = student.id
    approved = client.post(
        f"/admin/students/{student_id}/approval",
        data={"action": "approve"},
        follow_redirects=True,
    )
    assert approved.status_code == 200
    assert b"can now open the dashboard" in approved.data
    client.get("/logout", follow_redirects=True)

    opened = client.post(
        "/login",
        data={"email": "242722@students.au.edu.pk", "password": "Password123"},
        follow_redirects=True,
    )
    assert b"Student Dashboard" in opened.data

    submitted = client.post(
        "/student/complaints/new",
        data={
            "title": "Approved student complaint",
            "description": "The library lights are out after approval.",
        },
        follow_redirects=True,
    )
    assert submitted.status_code == 200
    with app.app_context():
        complaint = Complaint.query.filter_by(
            title="Approved student complaint"
        ).first()
        assert complaint is not None


def test_admin_route_protection_for_students(client):
    # Log in as student
    client.post(
        "/login",
        data={"email": "242718@students.au.edu.pk", "password": "StudentPass123"},
        follow_redirects=True,
    )

    # Attempt to visit admin dashboard
    res = client.get("/admin/dashboard", follow_redirects=True)
    assert res.status_code == 200
    assert b"Access denied" in res.data or b"Student Dashboard" in res.data


def test_institutional_email_accepts_any_role_format():
    from app.utils import is_valid_institutional_email

    assert is_valid_institutional_email("  242715@Students.AU.EDU.PK ") is True
    assert is_valid_institutional_email("100001@students.au.edu.pk") is True
    assert is_valid_institutional_email("242716@students.au.edu.pk") is True
    assert is_valid_institutional_email("student@smartcampus.com") is False
    assert is_valid_institutional_email("abc@students.au.edu.pk") is False
    assert is_valid_institutional_email("242715@students.au.edu.pk.evil") is False


def test_registration_rejects_non_au_email(client, app):
    res = client.post(
        "/register",
        data={
            "name": "New Student",
            "email": "new_student@test.com",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"numbers@students.au.edu.pk" in res.data
    with app.app_context():
        assert User.query.filter_by(email="new_student@test.com").first() is None


def test_registration_stores_lowercase_email(client, app):
    res = client.post(
        "/register",
        data={
            "name": "Mixed Case",
            "email": " 242721@STUDENTS.AU.EDU.PK ",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    with app.app_context():
        user = User.query.filter_by(email="242721@students.au.edu.pk").first()
        assert user is not None
        assert user.role == "student"


def test_login_rejects_legacy_email(client):
    res = client.post(
        "/login",
        data={"email": "student@smartcampus.com", "password": "Student@123"},
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"numbers@students.au.edu.pk" in res.data


def test_auth_forms_and_demo_fill_use_au_emails(client):
    login_page = client.get("/login")
    register_page = client.get("/register")
    script = client.get("/static/js/main.js")
    pattern = b'pattern="^[0-9]+@students\\.au\\.edu\\.pk$"'

    assert pattern in login_page.data
    assert b"numbers@students.au.edu.pk" in login_page.data
    assert b"242715@students.au.edu.pk" not in login_page.data
    assert pattern in register_page.data
    assert b"numbers@students.au.edu.pk" in register_page.data
    assert b"e.g. Aarav Sharma" not in register_page.data
    assert b"emailInput.value = '100001@students.au.edu.pk'" in script.data
    assert b"emailInput.value = '242715@students.au.edu.pk'" in script.data
    assert b"passwordInput.value = 'Admin@123'" in script.data
    assert b"passwordInput.value = 'Student@123'" in script.data


def test_admin_settings_rejects_non_au_email(client, app):
    client.post(
        "/login",
        data={"email": "100002@students.au.edu.pk", "password": "AdminPass123"},
        follow_redirects=True,
    )
    settings_page = client.get("/admin/settings")
    assert b'pattern="^[0-9]+@students\\.au\\.edu\\.pk$"' in settings_page.data
    assert b"numbers@students.au.edu.pk" in settings_page.data
    res = client.post(
        "/admin/settings",
        data={"name": "Test Admin", "email": "admin@smartcampus.com"},
        follow_redirects=True,
    )
    assert b"numbers@students.au.edu.pk" in res.data
    with app.app_context():
        admin = User.query.filter_by(email="100002@students.au.edu.pk").first()
        assert admin is not None
        assert admin.name == "Test Admin"


def test_admin_settings_accepts_au_email(client, app):
    client.post(
        "/login",
        data={"email": "100002@students.au.edu.pk", "password": "AdminPass123"},
        follow_redirects=True,
    )
    res = client.post(
        "/admin/settings",
        data={"name": "Campus Administrator", "email": "100003@students.au.edu.pk"},
        follow_redirects=True,
    )
    assert res.status_code == 200
    with app.app_context():
        admin = User.query.filter_by(email="100003@students.au.edu.pk").first()
        assert admin is not None
        assert admin.role == "admin"
        assert admin.check_password("AdminPass123") is True
