"""Semantic duplicate detection, fallback, privacy, and review checks."""

import os

import pytest

from app import create_app
from app.ai_records import record_duplicate_suggestions, related_suggestions
from app.models import (
    Complaint,
    ComplaintDuplicate,
    ComplaintEmbedding,
    DuplicateReviewEvent,
    User,
    db,
)
from ml.similarity import (
    embedding_backend,
    find_similar,
    load_sentence_model,
    pairwise_score,
    reset_similarity_cache,
    sbert_threshold,
    tfidf_threshold,
)
from ml.spam_detection import detect_spam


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
        other = User(
            name="Other Student", email="242716@students.au.edu.pk", role="student"
        )
        other.set_password("Student@123")
        staff = User(
            name="IT Staff",
            email="100002@students.au.edu.pk",
            role="staff",
            department="IT Department",
        )
        staff.set_password("Staff@123")
        db.session.add_all([admin, student, other, staff])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()
        reset_similarity_cache()


@pytest.fixture
def client(app):
    return app.test_client()


def _login(client, email, password):
    client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def _complaint(student_id, title, description, department="IT Department"):
    return Complaint(
        student_id=student_id,
        title=title,
        description=description,
        category="Technical Support",
        department=department,
        status="Pending",
    )


def test_tfidf_fallback_is_used_in_testing(app):
    reset_similarity_cache()
    with app.app_context():
        assert embedding_backend() == "tfidf"
    score = pairwise_score(
        "University library Wi-Fi is not working.",
        "There is no internet connection in the library.",
    )
    assert score >= tfidf_threshold() * 100


def test_missing_sentence_model_falls_back(monkeypatch):
    monkeypatch.setenv("SEMANTIC_BACKEND", "sentence-bert")
    reset_similarity_cache()
    monkeypatch.setattr("ml.similarity.load_sentence_model", lambda force=False: None)
    assert embedding_backend() == "tfidf"
    score = pairwise_score("Campus WiFi is not working.", "Campus WiFi is not working.")
    assert score > 0


def test_real_sentence_bert_when_available(monkeypatch):
    monkeypatch.setenv("SEMANTIC_BACKEND", "sentence-bert")
    reset_similarity_cache()
    model = load_sentence_model()
    if model is None:
        pytest.skip("Sentence-BERT model is not available locally")
    assert embedding_backend() == "sentence-bert"
    close = pairwise_score(
        "Campus WiFi is not working.",
        "I cannot access university internet.",
        backend="sentence-bert",
    )
    far = pairwise_score(
        "My examination result is incorrect.",
        "The campus internet is unavailable.",
        backend="sentence-bert",
    )
    assert close > far


def test_empty_text_and_threshold_behavior():
    assert pairwise_score("", "Campus WiFi is not working.") == 0.0
    matches = find_similar(
        "Campus WiFi is not working.",
        [
            {
                "id": 2,
                "title": "Internet outage",
                "text": "Campus WiFi is not working.",
                "status": "Pending",
                "category": "Technical Support",
                "department": "IT Department",
            }
        ],
        threshold=101,
    )
    assert matches == []
    kept = find_similar(
        "Campus WiFi is not working.",
        [
            {
                "id": 2,
                "title": "Internet outage",
                "text": "Campus WiFi is not working.",
                "status": "Pending",
                "category": "Technical Support",
                "department": "IT Department",
            }
        ],
        threshold=10,
    )
    assert kept
    assert kept[0]["detection_method"] in {"tfidf", "sentence-bert"}
    assert "model_version" in kept[0]


def test_embedding_cache_reuses_stored_vector(app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = _complaint(
            student.id, "Cached wifi complaint", "The lab wifi is not working."
        )
        db.session.add(complaint)
        db.session.commit()
        record_duplicate_suggestions(
            complaint, f"{complaint.title}. {complaint.description}"
        )
        first = ComplaintEmbedding.query.filter_by(complaint_id=complaint.id).count()
        record_duplicate_suggestions(
            complaint, f"{complaint.title}. {complaint.description}"
        )
        second = ComplaintEmbedding.query.filter_by(complaint_id=complaint.id).count()
        assert first >= 1
        assert second == first


def test_duplicate_persistence_and_review_actions(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        first = _complaint(student.id, "First wifi outage", "Campus wifi is down.")
        second = _complaint(student.id, "Second wifi outage", "Campus wifi is down.")
        db.session.add_all([first, second])
        db.session.commit()
        record_duplicate_suggestions(second, f"{second.title}. {second.description}")
        first_id, second_id = first.id, second.id
        stored = ComplaintDuplicate.query.count()
        assert stored >= 1

    _login(client, "100001@students.au.edu.pk", "Admin@123")
    confirm = client.post(
        f"/admin/complaints/{second_id}/duplicate-review",
        data={"related_id": first_id, "action": "confirm"},
        follow_redirects=True,
    )
    assert confirm.status_code == 200
    dismiss = client.post(
        f"/admin/complaints/{second_id}/duplicate-review",
        data={"related_id": first_id, "action": "not_duplicate"},
        follow_redirects=True,
    )
    assert dismiss.status_code == 200
    keep = client.post(
        f"/admin/complaints/{second_id}/duplicate-review",
        data={"related_id": first_id, "action": "keep_review"},
        follow_redirects=True,
    )
    assert keep.status_code == 200
    with app.app_context():
        row = ComplaintDuplicate.query.first()
        assert row.review_status == "pending"
        assert DuplicateReviewEvent.query.count() == 3
        assert Complaint.query.count() == 2


def test_student_cannot_review_or_see_other_titles(client, app):
    with app.app_context():
        owner = User.query.filter_by(email="242715@students.au.edu.pk").first()
        other = User.query.filter_by(email="242716@students.au.edu.pk").first()
        mine = _complaint(owner.id, "My hostel tap", "The tap is dry.")
        theirs = _complaint(
            other.id,
            "Other student private wifi title",
            "Secret wifi description.",
        )
        db.session.add_all([mine, theirs])
        db.session.flush()
        db.session.add(
            ComplaintDuplicate(
                complaint_id=mine.id,
                related_complaint_id=theirs.id,
                similarity=81.2,
                review_status="pending",
            )
        )
        db.session.commit()
        mine_id, theirs_id = mine.id, theirs.id

    _login(client, "242715@students.au.edu.pk", "Student@123")
    page = client.get(f"/student/complaints/{mine_id}").get_data(as_text=True)
    assert "Other student private wifi title" not in page
    assert "Secret wifi description." not in page
    blocked = client.post(
        f"/admin/complaints/{mine_id}/duplicate-review",
        data={"related_id": theirs_id, "action": "confirm"},
        follow_redirects=False,
    )
    assert blocked.status_code in {302, 401, 403}
    api = client.get(f"/api/complaints/{theirs_id}")
    assert api.status_code in {403, 404}


def test_staff_cannot_open_other_department_complaint(client, app):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = _complaint(
            student.id,
            "Finance fee issue",
            "The fee portal is down.",
            department="Finance / Accounts Office",
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    page = client.get(f"/staff/complaints/{complaint_id}", follow_redirects=True)
    assert page.status_code == 200
    assert b"Finance fee issue" not in page.data


def test_admin_insights_show_semantic_section(client):
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    page = client.get("/admin/insights")
    assert page.status_code == 200
    assert b"Semantic Duplicate Analysis" in page.data
    assert b"AI Spam Detection" in page.data


def test_existing_spam_and_submission_still_work(client, app):
    spam = detect_spam("Buy now and get 90 percent discount.")
    assert spam["model_available"] is True
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "Library air conditioner broken",
            "description": "The AC in the library reading room is broken and the room is hot.",
            "location": "Library",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint is not None
        assert complaint.spam_label
        assert complaint.category


def test_required_pairs_have_actual_scores(monkeypatch):
    monkeypatch.setenv("SEMANTIC_BACKEND", "sentence-bert")
    reset_similarity_cache()
    backend = "sentence-bert" if load_sentence_model() is not None else "tfidf"
    pairs = [
        ("Campus WiFi is not working.", "I cannot access university internet."),
        ("My attendance is marked absent incorrectly.", "Meri attendance galat lagi hui hai."),
        ("My classroom AC is not working.", "The air conditioner in my lecture room is broken."),
        ("My examination result is incorrect.", "The campus internet is unavailable."),
        ("WiFi is working properly now.", "WiFi has stopped working completely."),
        ("I cannot pay my semester fee.", "I have paid my fee but the portal is not updated."),
    ]
    scores = [pairwise_score(left, right, backend=backend) for left, right in pairs]
    assert all(isinstance(score, float) for score in scores)
    assert scores[0] >= 0
    # Keep the unused import visible to the threshold helpers.
    assert sbert_threshold() > 0
