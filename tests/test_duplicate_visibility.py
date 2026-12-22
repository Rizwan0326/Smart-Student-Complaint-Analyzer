"""Duplicate suggestions stay stored. These tests only check how they are shown."""

import re

import pytest

from app import create_app
from app.ai_records import related_suggestions
from app.models import db, User, Complaint, ComplaintDuplicate


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        admin = User(
            name="Campus Administrator", email="100004@students.au.edu.pk", role="admin"
        )
        admin.set_password("Admin@123")
        owner = User(name="Ali Raza", email="242741@students.au.edu.pk", role="student")
        owner.set_password("Student@123")
        other = User(
            name="Ayesha Khan", email="242742@students.au.edu.pk", role="student"
        )
        other.set_password("Student@123")
        db.session.add_all([admin, owner, other])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def _complaint(
    student_id, title, description, category="Library", department="Library Department"
):
    return Complaint(
        student_id=student_id,
        title=title,
        description=description,
        category=category,
        sentiment="Neutral",
        sentiment_score=0.0,
        priority="Low",
        department=department,
        confidence=50.0,
        status="Pending",
    )


def _login(client, email, password):
    client.post(
        "/login", data={"email": email, "password": password}, follow_redirects=True
    )


def test_insights_total_counts_every_stored_row_and_table_keeps_15(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242741@students.au.edu.pk").first()
        hub = _complaint(
            student.id, "Hub complaint", "A complaint used only as the newer side."
        )
        db.session.add(hub)
        db.session.flush()
        related = []
        for number in range(1, 17):
            row = _complaint(
                student.id,
                f"Stored suggestion {number:02d}",
                f"Stored description {number:02d} for the visibility count.",
            )
            db.session.add(row)
            related.append(row)
        db.session.flush()
        for index, row in enumerate(related):
            db.session.add(
                ComplaintDuplicate(
                    complaint_id=hub.id,
                    related_complaint_id=row.id,
                    similarity=100 - index,
                )
            )
        db.session.commit()

    _login(client, "100004@students.au.edu.pk", "Admin@123")
    html = client.get("/admin/insights").get_data(as_text=True)
    match = re.search(r"Duplicate suggestions</span>\s*<h3[^>]*>(\d+)</h3>", html)
    assert match is not None
    assert match.group(1) == "16"
    assert "Top 15 Duplicate Suggestions" in html
    assert html.count("duplicate-suggestion-row") == 15
    assert "Stored suggestion 01" in html
    assert "Stored suggestion 16" not in html


def test_outgoing_and_incoming_suggestions_are_both_visible(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242741@students.au.edu.pk").first()
        older = _complaint(
            student.id,
            "Older library hours request",
            "Please keep the library open later.",
            category="Library",
            department="Library Department",
        )
        newer = _complaint(
            student.id,
            "Newer library wifi outage",
            "The library wifi is not working.",
            category="IT & Wi-Fi",
            department="IT Support",
        )
        db.session.add_all([older, newer])
        db.session.flush()
        db.session.add(
            ComplaintDuplicate(
                complaint_id=newer.id,
                related_complaint_id=older.id,
                similarity=70.6,
            )
        )
        db.session.commit()
        older_id, newer_id = older.id, newer.id
        outgoing = related_suggestions(newer_id)
        incoming = related_suggestions(older_id)

    assert [row["id"] for row in outgoing] == [older_id]
    assert outgoing[0]["title"] == "Older library hours request"
    assert outgoing[0]["category"] == "Library"
    assert outgoing[0]["department"] == "Library Department"
    assert outgoing[0]["similarity"] == 70.6
    assert [row["id"] for row in incoming] == [newer_id]
    assert incoming[0]["category"] == "IT & Wi-Fi"
    assert incoming[0]["department"] == "IT Support"

    _login(client, "100004@students.au.edu.pk", "Admin@123")
    older_page = client.get(f"/admin/complaints/{older_id}").get_data(as_text=True)
    newer_page = client.get(f"/admin/complaints/{newer_id}").get_data(as_text=True)
    assert "Newer library wifi outage" in older_page
    assert "IT &amp; Wi-Fi" in older_page or "IT & Wi-Fi" in older_page
    assert "IT Support" in older_page
    assert "70.6%" in older_page
    assert "Older library hours request" in newer_page
    assert "Library Department" in newer_page
    assert "70.6%" in newer_page


def test_the_same_pair_is_shown_once(app):
    with app.app_context():
        student = User.query.filter_by(email="242741@students.au.edu.pk").first()
        first = _complaint(student.id, "First fan report", "The library fan is slow.")
        second = _complaint(
            student.id, "Second fan report", "The library fan is still slow."
        )
        db.session.add_all([first, second])
        db.session.flush()
        db.session.add_all(
            [
                ComplaintDuplicate(
                    complaint_id=second.id,
                    related_complaint_id=first.id,
                    similarity=60.0,
                ),
                ComplaintDuplicate(
                    complaint_id=first.id,
                    related_complaint_id=second.id,
                    similarity=93.7,
                ),
            ]
        )
        db.session.commit()
        shown = related_suggestions(first.id)

    assert len(shown) == 1
    assert shown[0]["id"] == second.id
    assert shown[0]["title"] == "Second fan report"
    assert shown[0]["similarity"] == 93.7


def test_student_page_hides_the_other_complaint_text(client, app):
    with app.app_context():
        owner = User.query.filter_by(email="242741@students.au.edu.pk").first()
        other = User.query.filter_by(email="242742@students.au.edu.pk").first()
        mine = _complaint(
            owner.id,
            "My own hostel tap",
            "The tap in my room is dry.",
            category="Hostel",
            department="Hostel Administration",
        )
        theirs = _complaint(
            other.id,
            "Other student private library title",
            "Secret description written by the other student.",
            category="Library",
            department="Library Department",
        )
        db.session.add_all([mine, theirs])
        db.session.flush()
        db.session.add(
            ComplaintDuplicate(
                complaint_id=mine.id,
                related_complaint_id=theirs.id,
                similarity=76.6,
            )
        )
        db.session.commit()
        mine_id = mine.id

    _login(client, "242741@students.au.edu.pk", "Student@123")
    student_page = client.get(f"/student/complaints/{mine_id}").get_data(as_text=True)
    assert "My own hostel tap" in student_page
    assert "Other student private library title" not in student_page
    assert "Secret description written by the other student." not in student_page

    client.get("/logout", follow_redirects=True)
    _login(client, "100004@students.au.edu.pk", "Admin@123")
    admin_page = client.get(f"/admin/complaints/{mine_id}").get_data(as_text=True)
    assert "Other student private library title" in admin_page
    assert "Library Department" in admin_page
    assert "76.6%" in admin_page
