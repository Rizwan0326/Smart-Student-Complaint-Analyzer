"""Confidence is shown as stored. A missing score is not displayed as 0%."""

import json
from pathlib import Path

import pytest
from flask import render_template

from app import create_app
from app.ai_records import apply_analysis
from app.models import db, User, Complaint
from app.utils import CONFIDENCE_REVIEW_NOTE
from ml.prediction import analyze_complaint


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        admin = User(
            name="Campus Administrator", email="100003@students.au.edu.pk", role="admin"
        )
        admin.set_password("Admin@123")
        student = User(
            name="Ali Raza",
            email="242740@students.au.edu.pk",
            role="student",
            approval_status="approved",
        )
        student.set_password("Student@123")
        db.session.add_all([admin, student])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def _analysis(confidence, category="Classroom", department="Administration"):
    return {
        "category": category,
        "sentiment": "Neutral",
        "sentiment_score": 0.2,
        "priority": "Low",
        "department": department,
        "confidence": confidence,
        "keywords": [],
        "summary": None,
        "explanation": {
            "category": category,
            "confidence": confidence,
            "important_words": [],
            "model": "Logistic Regression",
            "priority_reason": "Shown for review.",
            "department_reason": department,
        },
    }


def _complaint(student_id, confidence, missing, category, department, title):
    complaint = Complaint(
        student_id=student_id,
        title=title,
        description="Stored complaint used only to check the confidence display.",
        category=category,
        sentiment="Neutral",
        sentiment_score=0.2,
        priority="Low",
        department=department,
        confidence=0.0 if confidence is None else confidence,
        confidence_missing=missing,
        status="Pending",
    )
    complaint.ai_explanation = json.dumps(
        {
            "category": category,
            "confidence": confidence,
            "important_words": [],
            "model": "Logistic Regression",
            "priority_reason": "Shown for review.",
            "department_reason": department,
        }
    )
    return complaint


def test_normal_confidence_is_shown_and_not_flagged(app):
    with app.app_context():
        student = User.query.filter_by(email="242740@students.au.edu.pk").first()
        complaint = _complaint(
            student.id,
            74.6,
            None,
            "Library",
            "Library Department",
            "Normal library score",
        )
        saved_status = complaint.status
        saved_department = complaint.department
        apply_analysis(complaint, _analysis(74.6, "Library", "Library Department"))
        db.session.add(complaint)
        db.session.commit()

        assert complaint.confidence == 74.6
        assert complaint.confidence_missing is False
        assert complaint.confidence_text == "74.6%"
        assert complaint.confidence_is_low is False
        assert complaint.to_dict()["confidence"] == 74.6
        assert complaint.status == saved_status
        assert complaint.department == saved_department


def test_low_confidence_warns_without_changing_routing(app):
    with app.app_context():
        student = User.query.filter_by(email="242740@students.au.edu.pk").first()
        complaint = _complaint(
            student.id,
            24.6,
            False,
            "Classroom",
            "Administration",
            "Low classroom score",
        )
        apply_analysis(complaint, _analysis(24.6, "Classroom", "Administration"))
        db.session.add(complaint)
        db.session.commit()

        assert complaint.confidence == 24.6
        assert complaint.confidence_text == "24.6%"
        assert complaint.confidence_is_low is True
        assert complaint.category == "Classroom"
        assert complaint.department == "Administration"
        assert complaint.status == "Pending"
        assert complaint.priority == "Low"


def test_genuine_zero_is_kept(app):
    with app.app_context():
        student = User.query.filter_by(email="242740@students.au.edu.pk").first()
        complaint = _complaint(
            student.id, 55.0, False, "Classroom", "Administration", "Zero score"
        )
        apply_analysis(complaint, _analysis(0.0, "Classroom", "Administration"))
        db.session.add(complaint)
        db.session.commit()

        assert complaint.confidence == 0.0
        assert complaint.confidence_missing is False
        assert complaint.confidence_text == "0.0%"
        assert complaint.confidence_is_low is True
        assert complaint.to_dict()["confidence"] == 0.0
        assert complaint.department == "Administration"
        assert complaint.status == "Pending"


def test_missing_confidence_is_not_shown_as_zero(app):
    with app.app_context():
        student = User.query.filter_by(email="242740@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title="Missing score",
            description="The model did not return a confidence score.",
            category="Library",
            sentiment="Neutral",
            sentiment_score=0.2,
            priority="Low",
            department="Library Department",
            confidence=None,
            status="Pending",
        )
        apply_analysis(complaint, _analysis(None, "Library", "Library Department"))
        db.session.add(complaint)
        db.session.commit()

        assert complaint.confidence_missing is True
        assert complaint.confidence_text == "Not available"
        assert complaint.confidence_is_low is False
        assert complaint.to_dict()["confidence"] is None
        assert "0.0%" != complaint.confidence_text
        assert complaint.category == "Library"
        assert complaint.department == "Library Department"
        assert complaint.status == "Pending"


def test_explanation_keeps_a_genuine_zero(app):
    with app.app_context():
        complaint = Complaint(
            title="Explanation zero",
            description="A stored explanation score of zero.",
            category="Classroom",
            sentiment="Neutral",
            sentiment_score=0.2,
            priority="Low",
            department="Administration",
            confidence=80.0,
            confidence_missing=False,
            status="Pending",
        )
        complaint.ai_explanation = json.dumps(
            {
                "category": "Classroom",
                "confidence": 0.0,
                "important_words": [],
                "model": "Logistic Regression",
                "priority_reason": "Shown for review.",
                "department_reason": "Administration",
            }
        )
        with app.test_request_context():
            html = render_template("partials/ai_explanation.html", complaint=complaint)
        assert "at 0.0% confidence" in html
        assert "at 80" not in html
        assert CONFIDENCE_REVIEW_NOTE in html


def test_explanation_says_not_available_when_the_score_is_missing(app):
    with app.app_context():
        complaint = Complaint(
            title="Explanation missing",
            description="No confidence was returned.",
            category="Library",
            sentiment="Neutral",
            sentiment_score=0.2,
            priority="Low",
            department="Library Department",
            confidence=0.0,
            confidence_missing=True,
            status="Pending",
        )
        complaint.ai_explanation = json.dumps(
            {
                "category": "Library",
                "confidence": None,
                "important_words": [],
                "model": "Logistic Regression",
                "priority_reason": "Shown for review.",
                "department_reason": "Library Department",
            }
        )
        with app.test_request_context():
            html = render_template("partials/ai_explanation.html", complaint=complaint)
        assert "at Not available confidence" in html
        assert "0.0%" not in html
        assert "0%" not in html
        assert CONFIDENCE_REVIEW_NOTE not in html


def test_low_and_missing_predictions_still_assign_the_existing_department(monkeypatch):
    monkeypatch.setattr(
        "ml.prediction.predict_category", lambda text: ("Attendance", 24.6)
    )
    low = analyze_complaint("I request a classroom section change.")
    assert low["confidence"] == 24.6
    assert low["category"] == "Attendance"
    assert low["department"] == "Academic Affairs / Department Office"

    monkeypatch.setattr(
        "ml.prediction.predict_category", lambda text: ("Attendance", 0.0)
    )
    zero = analyze_complaint("I request a classroom section change.")
    assert zero["confidence"] == 0.0
    assert zero["department"] == "Academic Affairs / Department Office"

    monkeypatch.setattr(
        "ml.prediction.predict_category", lambda text: ("Technical Support", None)
    )
    missing = analyze_complaint("The library lights are dim.")
    assert missing["confidence"] is None
    assert missing["category"] == "Technical Support"
    assert missing["department"] == "IT Department"


def test_admin_list_and_both_detail_pages_show_confidence(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242740@students.au.edu.pk").first()
        rows = [
            _complaint(
                student.id,
                74.6,
                None,
                "Library",
                "Library Department",
                "Normal library score",
            ),
            _complaint(
                student.id,
                24.6,
                False,
                "Classroom",
                "Administration",
                "Low classroom score",
            ),
            _complaint(
                student.id,
                0.0,
                False,
                "Classroom",
                "Administration",
                "Genuine zero score",
            ),
            _complaint(
                student.id, None, True, "Library", "Library Department", "Missing score"
            ),
        ]
        db.session.add_all(rows)
        db.session.commit()
        ids = {row.title: row.id for row in rows}

    client.post(
        "/login",
        data={
            "email": "100003@students.au.edu.pk",
            "password": "Admin@123",
        },
        follow_redirects=True,
    )
    listing = client.get("/admin/complaints")
    assert listing.status_code == 200
    list_html = listing.get_data(as_text=True)
    assert "74.6%" in list_html
    assert "24.6%" in list_html
    assert "0.0%" in list_html
    assert "Not available" in list_html
    assert list_html.count(CONFIDENCE_REVIEW_NOTE) == 2

    low_admin = client.get(f"/admin/complaints/{ids['Low classroom score']}")
    low_html = low_admin.get_data(as_text=True)
    assert "Confidence: 24.6%" in low_html
    assert low_html.count(CONFIDENCE_REVIEW_NOTE) == 1
    assert "Administration" in low_html
    assert "Pending" in low_html

    zero_admin = client.get(f"/admin/complaints/{ids['Genuine zero score']}")
    zero_html = zero_admin.get_data(as_text=True)
    assert "Confidence: 0.0%" in zero_html
    assert "at 0.0% confidence" in zero_html
    assert zero_html.count(CONFIDENCE_REVIEW_NOTE) == 1

    missing_admin = client.get(f"/admin/complaints/{ids['Missing score']}")
    missing_html = missing_admin.get_data(as_text=True)
    assert "Confidence: Not available" in missing_html
    assert "at Not available confidence" in missing_html
    assert "0.0%" not in missing_html
    assert CONFIDENCE_REVIEW_NOTE not in missing_html
    assert "Library Department" in missing_html
    assert "Pending" in missing_html

    normal_admin = client.get(f"/admin/complaints/{ids['Normal library score']}")
    normal_html = normal_admin.get_data(as_text=True)
    assert "Confidence: 74.6%" in normal_html
    assert CONFIDENCE_REVIEW_NOTE not in normal_html

    client.get("/logout", follow_redirects=True)
    client.post(
        "/login",
        data={
            "email": "242740@students.au.edu.pk",
            "password": "Student@123",
        },
        follow_redirects=True,
    )

    student_normal = client.get(
        f"/student/complaints/{ids['Normal library score']}"
    ).get_data(as_text=True)
    student_low = client.get(
        f"/student/complaints/{ids['Low classroom score']}"
    ).get_data(as_text=True)
    student_zero = client.get(
        f"/student/complaints/{ids['Genuine zero score']}"
    ).get_data(as_text=True)
    student_missing = client.get(
        f"/student/complaints/{ids['Missing score']}"
    ).get_data(as_text=True)

    assert "Confidence: 74.6%" in student_normal
    assert CONFIDENCE_REVIEW_NOTE not in student_normal
    assert "Confidence: 24.6%" in student_low
    assert student_low.count(CONFIDENCE_REVIEW_NOTE) == 1
    assert "Confidence: 0.0%" in student_zero
    assert "at 0.0% confidence" in student_zero
    assert student_zero.count(CONFIDENCE_REVIEW_NOTE) == 1
    assert "Confidence: Not available" in student_missing
    assert "0.0%" not in student_missing
    assert CONFIDENCE_REVIEW_NOTE not in student_missing


def test_preview_script_uses_the_same_wording():
    script = Path("static/js/complaint.js").read_text(encoding="utf-8")
    assert "Not available" in script
    assert CONFIDENCE_REVIEW_NOTE in script
