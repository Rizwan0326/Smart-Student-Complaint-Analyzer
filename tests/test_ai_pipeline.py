"""Checks for summary, explanation, duplicate suggestions, and student privacy."""

import pytest

from app import create_app
from app.models import db, User, Complaint
from ml.prediction import analyze_complaint
from ml.similarity import pairwise_score, parse_semantic_query, similarity_threshold
from ml.summarize import summarize_complaint


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        student = User(name="Aarav", email="242715@students.au.edu.pk", role="student")
        student.set_password("Student@123")
        other = User(name="Priya", email="242716@students.au.edu.pk", role="student")
        other.set_password("Student@123")
        db.session.add_all([student, other])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def test_summary_uses_original_sentences_only():
    text = "The library lights stay off after 6 pm. Students cannot read there. Please restore the power."
    summary = summarize_complaint(text)
    for sentence in summary.split(". "):
        assert sentence.rstrip(".") in text


def test_empty_summary():
    assert summarize_complaint("   ") == ""


def test_explanation_comes_from_model_weights():
    result = analyze_complaint(
        "The library wifi is not working and there is no internet."
    )
    words = result["explanation"]["important_words"]
    assert result["explanation"]["method"] == "model_coefficients"
    assert words
    assert all(item["weight"] > 0 for item in words)


def test_related_wifi_wording_scores_above_threshold():
    score = pairwise_score(
        "University library Wi-Fi is not working.",
        "There is no internet connection in the library.",
    )
    assert score >= similarity_threshold() * 100


def test_unresolved_query_does_not_mean_resolved():
    hints = parse_semantic_query("Show unresolved hostel complaints")
    assert hints["category"] == "Hostel"
    assert "Resolved" not in hints["statuses"]
    assert "Pending" in hints["statuses"]


def test_student_cannot_open_another_students_complaint(client, app):
    with app.app_context():
        owner = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=owner.id,
            title="Private hostel water issue",
            description="The water tap in my room is dry.",
            category="Hostel",
            priority="Medium",
            status="Pending",
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id

    client.post(
        "/login",
        data={
            "email": "242716@students.au.edu.pk",
            "password": "Student@123",
        },
        follow_redirects=True,
    )
    response = client.get(f"/student/complaints/{complaint_id}", follow_redirects=True)
    assert b"Private hostel water issue" not in response.data
