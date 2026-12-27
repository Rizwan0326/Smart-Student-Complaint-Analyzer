"""Spam, irrelevant, and meaningless complaint detection checks."""

from pathlib import Path

import pytest

from app import create_app
from app.models import Complaint, SpamReviewEvent, User, db
from config import Config
from ml.prediction import analyze_complaint
from ml.spam_detection import detect_spam, reset_spam_cache


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        admin = User(name="Admin User", email="100001@students.au.edu.pk", role="admin")
        admin.set_password("Admin@123")
        student = User(
            name="Student User", email="242715@students.au.edu.pk", role="student"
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


def _login(client, email, password):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def test_required_examples_use_actual_model_predictions():
    samples = {
        "My attendance is incorrectly marked absent.": "genuine",
        "asdfghjkl qwertyuiop xyzabc": "meaningless",
        "Buy now and get 90 percent discount.": "spam",
        "Meri fees jama ho gai hai lekin portal update nahi hua.": "genuine",
        "WiFi down": "genuine",
        "aaaaaaaaaaaaaaaaaaaa": "meaningless",
        "My classroom AC is not working.": "genuine",
        "There is an electrical fire in the laboratory.": "genuine",
    }
    for text, expected in samples.items():
        result = detect_spam(text)
        assert result["model_available"] is True
        assert result["label"] == expected
        assert 0.0 <= result["confidence"] <= 1.0
        assert "needs_review" in result
        assert result["reason"]


def test_empty_input_is_handled():
    result = detect_spam("   ")
    assert result["label"] == "meaningless"
    assert result["needs_review"] is True
    assert result["confidence"] == 0.0


def test_analyze_complaint_keeps_existing_fields_and_adds_spam():
    result = analyze_complaint("The library Wi-Fi is not working for two days.")
    for key in (
        "category",
        "sentiment",
        "priority",
        "department",
        "keywords",
        "summary",
        "explanation",
        "spam",
    ):
        assert key in result
    assert result["spam"]["label"] in {
        "genuine",
        "spam",
        "meaningless",
        "irrelevant",
        "not_analyzed",
    }


def test_missing_model_fallback(monkeypatch):
    missing = Path("missing-spam-model.pkl")
    monkeypatch.setattr(Config, "SPAM_MODEL_PATH", missing)
    monkeypatch.setattr(Config, "SPAM_VECTORIZER_PATH", missing)
    reset_spam_cache()
    try:
        result = detect_spam("My attendance is incorrectly marked absent.")
        assert result["model_available"] is False
        assert result["label"] == "not_analyzed"
        analysis = analyze_complaint("The classroom projector is blank.")
        assert analysis["category"]
        assert analysis["spam"]["model_available"] is False
    finally:
        reset_spam_cache()


def test_low_confidence_sets_review_flag(monkeypatch):
    monkeypatch.setattr(Config, "SPAM_REVIEW_THRESHOLD", 1.1)
    result = detect_spam("My classroom AC is not working.")
    assert result["model_available"] is True
    assert result["needs_review"] is True


def test_api_analyze_includes_spam(client):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/api/analyze",
        json={"text": "My attendance is incorrectly marked absent."},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert "spam" in payload
    assert payload["spam"]["model_available"] is True
    assert payload["category"]


def test_complaint_submission_persists_spam_result(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "Attendance marked absent",
            "description": "My attendance is incorrectly marked absent.",
            "location": "",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint is not None
        assert complaint.status == "Pending"
        assert complaint.spam_label in {
            "genuine",
            "spam",
            "meaningless",
            "irrelevant",
            "not_analyzed",
        }
        assert complaint.spam_original_label == complaint.spam_label
        assert complaint.category


def test_urgent_complaint_can_still_be_submitted(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "Laboratory fire",
            "description": "There is an electrical fire in the laboratory.",
            "location": "Physics laboratory",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    with app.app_context():
        complaint = Complaint.query.filter_by(title="Laboratory fire").first()
        assert complaint is not None
        assert complaint.status == "Pending"


def test_existing_rows_stay_not_analyzed_until_scored(app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title="Older complaint",
            description="The hostel water supply stopped last night.",
            category="Other",
            status="Pending",
        )
        db.session.add(complaint)
        db.session.commit()
        saved = Complaint.query.filter_by(title="Older complaint").first()
        assert saved.spam_label in (None, "not_analyzed")


def test_student_cannot_review_spam(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title="Spam review target",
            description="Buy now and get 90 percent discount.",
            category="Other",
            status="Pending",
            spam_label="spam",
            spam_original_label="spam",
            needs_spam_review=True,
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        f"/admin/complaints/{complaint_id}/spam-review",
        data={"action": "mark_genuine"},
        follow_redirects=False,
    )
    assert response.status_code in {302, 401, 403}
    with app.app_context():
        saved = db.session.get(Complaint, complaint_id)
        assert saved.spam_label == "spam"


def test_admin_manual_review_keeps_original_prediction(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title="Review me",
            description="Buy now and get 90 percent discount.",
            category="Other",
            status="Pending",
            spam_label="spam",
            spam_confidence=0.91,
            spam_original_label="spam",
            spam_original_confidence=0.91,
            needs_spam_review=True,
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id

    _login(client, "100001@students.au.edu.pk", "Admin@123")
    genuine = client.post(
        f"/admin/complaints/{complaint_id}/spam-review",
        data={"action": "mark_genuine", "note": "This is a real issue."},
        follow_redirects=True,
    )
    assert genuine.status_code == 200
    confirm = client.post(
        f"/admin/complaints/{complaint_id}/spam-review",
        data={"action": "confirm_spam"},
        follow_redirects=True,
    )
    assert confirm.status_code == 200
    correct = client.post(
        f"/admin/complaints/{complaint_id}/spam-review",
        data={"action": "correct", "corrected_label": "irrelevant"},
        follow_redirects=True,
    )
    assert correct.status_code == 200
    clear = client.post(
        f"/admin/complaints/{complaint_id}/spam-review",
        data={"action": "clear_review"},
        follow_redirects=True,
    )
    assert clear.status_code == 200

    with app.app_context():
        saved = db.session.get(Complaint, complaint_id)
        assert saved.spam_original_label == "spam"
        assert saved.spam_original_confidence == 0.91
        assert saved.spam_label == "irrelevant"
        assert saved.needs_spam_review is False
        assert SpamReviewEvent.query.filter_by(complaint_id=complaint_id).count() == 4


def test_admin_insights_and_filters_show_spam_section(client, app):
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    insights = client.get("/admin/insights")
    assert insights.status_code == 200
    assert b"AI Spam Detection" in insights.data
    listing = client.get("/admin/complaints?spam_label=not_analyzed")
    assert listing.status_code == 200
