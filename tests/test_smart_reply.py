"""Smart reply dataset, SVM inference, authorization, and feedback checks."""

import csv
from pathlib import Path

import pytest

from app import create_app
from app.models import Complaint, SmartReplyFeedback, SmartReplyPrediction, User, db
from app.smart_reply_records import generate_for_complaint, smart_reply_summary
from ml.prediction import analyze_complaint
from ml.smart_reply import (
    load_smart_reply_assets,
    recommend_smart_reply,
    reset_smart_reply_cache,
)
from ml.train_smart_reply import assert_group_separation, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "smart_reply_dataset.csv"
INTENTS = {
    "Request Payment Reference",
    "Request Attendance Details",
    "Request Course Information",
    "Request Examination Details",
    "Request Technical Error Details",
    "Request Device Information",
    "Request Classroom Location",
    "Request Registration Details",
    "Request Supporting Documents",
    "Request Additional Information",
    "Acknowledge Complaint",
    "Urgent Human Review",
    "Multiple Issues Review",
}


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
        staff = User(
            name="IT Staff",
            email="100002@students.au.edu.pk",
            role="staff",
            department="IT Department",
        )
        staff.set_password("Staff@123")
        other_staff = User(
            name="Finance Staff",
            email="100003@students.au.edu.pk",
            role="staff",
            department="Finance / Accounts Office",
        )
        other_staff.set_password("Staff@123")
        db.session.add_all([admin, student, staff, other_staff])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()
        reset_smart_reply_cache()


@pytest.fixture
def client(app):
    return app.test_client()


def _login(client, email, password):
    client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def _seed_complaint(
    app,
    title="WiFi down",
    description="I cannot connect to university WiFi.",
    department="IT Department",
    category="Technical Support",
):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title=title,
            description=description,
            category=category,
            department=department,
            status="Pending",
            priority="Medium",
        )
        db.session.add(complaint)
        db.session.commit()
        return complaint.id


def test_dataset_integrity_and_group_separation():
    assert DATASET.exists()
    frame = load_dataset()
    assert_group_separation(frame)
    assert len(frame) >= 2000
    assert frame["complaint_text"].nunique() == len(frame)
    assert set(frame["split"]) == {"train", "validation", "test"}
    assert set(frame["language"]) <= {"english", "roman", "mixed"}
    assert INTENTS <= set(frame["response_intent"])
    with DATASET.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "id",
            "complaint_text",
            "response_intent",
            "language",
            "group_id",
            "split",
        ]


def test_model_loading_and_caching():
    reset_smart_reply_cache()
    first = load_smart_reply_assets()
    second = load_smart_reply_assets()
    assert first[0] is not None
    assert first[0] is second[0]
    assert first[1] is second[1]
    assert first[2] is second[2]


def test_actual_trained_model_inference_languages():
    english = recommend_smart_reply("I cannot connect to university WiFi.")
    roman = recommend_smart_reply("Meri fees jama ho gai hai lekin portal update nahi hua.")
    mixed = recommend_smart_reply("Fee pay ho gayi hai but portal still shows unpaid.")
    for result in (english, roman, mixed):
        assert result["model_available"] is True
        assert result["predicted_intent"] in INTENTS
        assert result["suggested_reply"]
        assert result["model_version"]
        assert result["inference_time"] is not None
        lowered = result["suggested_reply"].lower()
        assert "enter your password" not in lowered
        assert "send your password" not in lowered
        assert "send your otp" not in lowered
        assert "card number" not in lowered or "do not" in lowered


def test_low_confidence_empty_and_urgent_handling():
    empty = recommend_smart_reply("")
    assert empty["needs_manual_review"] is True
    assert empty["predicted_intent"] is None
    gibberish = recommend_smart_reply("asdfghjkl xyzabc")
    assert gibberish["needs_manual_review"] is True
    urgent = recommend_smart_reply(
        "There is a dangerous exposed electrical wire in the laboratory."
    )
    assert urgent["urgent_human_review"] is True
    assert urgent["needs_manual_review"] is True
    confident = recommend_smart_reply("I cannot connect to university WiFi.")
    assert confident["alternative_replies"]
    assert len(confident["recommendations"]) <= 3


def test_missing_model_fallback(monkeypatch, tmp_path):
    reset_smart_reply_cache()
    monkeypatch.setattr(
        "ml.smart_reply._paths",
        lambda: {
            "model": tmp_path / "missing_svm.pkl",
            "vectorizer": tmp_path / "missing_vectorizer.pkl",
            "encoder": tmp_path / "missing_encoder.pkl",
            "evaluation": tmp_path / "missing_evaluation.json",
            "metadata": tmp_path / "missing_metadata.json",
        },
    )
    result = recommend_smart_reply("I cannot connect to university WiFi.")
    assert result["model_available"] is False
    assert result["needs_manual_review"] is True
    reset_smart_reply_cache()


def test_admin_generate_does_not_change_complaint_or_send(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    with app.app_context():
        before = db.session.get(Complaint, complaint_id)
        snapshot = (
            before.status,
            before.priority,
            before.category,
            before.department,
            before.admin_response,
        )
    response = client.post(f"/admin/complaints/{complaint_id}/smart-reply")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["sent"] is False
    assert payload["complaint_unchanged"] is True
    assert payload["predicted_intent"]
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        assert (
            complaint.status,
            complaint.priority,
            complaint.category,
            complaint.department,
            complaint.admin_response,
        ) == snapshot
        assert SmartReplyPrediction.query.filter_by(complaint_id=complaint_id).count() == 1
        assert complaint.admin_response in (None, "")


def test_staff_department_isolation_and_student_block(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "100003@students.au.edu.pk", "Staff@123")
    blocked = client.post(f"/staff/complaints/{complaint_id}/smart-reply")
    assert blocked.status_code == 403
    client.get("/logout")
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    allowed = client.post(f"/staff/complaints/{complaint_id}/smart-reply")
    assert allowed.status_code == 200
    client.get("/logout")
    _login(client, "242715@students.au.edu.pk", "Student@123")
    student_admin = client.post(f"/admin/complaints/{complaint_id}/smart-reply")
    student_staff = client.post(f"/staff/complaints/{complaint_id}/smart-reply")
    assert student_admin.status_code in {302, 401, 403}
    assert student_staff.status_code in {302, 401, 403}
    page = client.get(f"/student/complaints/{complaint_id}")
    assert page.status_code == 200
    assert b"AI Smart Reply Assistant" not in page.data
    assert b"Generate AI Reply" not in page.data


def test_feedback_and_existing_response_workflow(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    generated = client.post(f"/admin/complaints/{complaint_id}/smart-reply").get_json()
    detail = client.get(f"/admin/complaints/{complaint_id}")
    assert b"AI Smart Reply Assistant" in detail.data
    assert b"Generate AI Reply" in detail.data
    saved = client.post(
        f"/admin/complaints/{complaint_id}/update",
        data={
            "status": "Pending",
            "category": "Technical Support",
            "department": "IT Department",
            "admin_response": generated["suggested_reply"],
            "smart_reply_prediction_id": generated["prediction_id"],
            "smart_reply_feedback": "accepted",
            "smart_reply_suggested": generated["suggested_reply"],
        },
        follow_redirects=True,
    )
    assert saved.status_code == 200
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        assert complaint.status == "Pending"
        assert complaint.admin_response == generated["suggested_reply"]
        feedback = SmartReplyFeedback.query.filter_by(complaint_id=complaint_id).first()
        assert feedback is not None
        assert feedback.action == "accepted"


def test_discard_feedback_and_insights(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    generated = client.post(f"/admin/complaints/{complaint_id}/smart-reply").get_json()
    discarded = client.post(
        f"/admin/complaints/{complaint_id}/smart-reply/feedback",
        json={
            "prediction_id": generated["prediction_id"],
            "action": "rejected",
        },
    )
    assert discarded.status_code == 200
    insights = client.get("/admin/insights")
    assert insights.status_code == 200
    assert b"AI Smart Reply Analytics" in insights.data
    assert b"No smart-reply feedback has been recorded yet." not in insights.data
    with app.app_context():
        summary = smart_reply_summary()
        assert summary["rejected"] >= 1
        complaint = db.session.get(Complaint, complaint_id)
        assert complaint.status == "Pending"
        assert not complaint.admin_response


def test_insights_empty_feedback_state(client):
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    insights = client.get("/admin/insights")
    assert insights.status_code == 200
    assert b"AI Smart Reply Analytics" in insights.data
    assert b"No smart-reply feedback has been recorded yet." in insights.data


def test_csrf_protects_smart_reply():
    app = create_app("testing")
    app.config["CSRF_ENABLED"] = True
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
        complaint = Complaint(
            student_id=student.id,
            title="WiFi down",
            description="I cannot connect to university WiFi.",
            category="Technical Support",
            department="IT Department",
            status="Pending",
            priority="Medium",
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id
    client = app.test_client()
    login_page = client.get("/login").get_data(as_text=True)
    token = ""
    marker = 'name="csrf_token" value="'
    if marker in login_page:
        token = login_page.split(marker, 1)[1].split('"', 1)[0]
    client.post(
        "/login",
        data={
            "email": "100001@students.au.edu.pk",
            "password": "Admin@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    blocked = client.post(f"/admin/complaints/{complaint_id}/smart-reply")
    assert blocked.status_code == 400
    with app.app_context():
        db.session.remove()
        db.drop_all()


def test_existing_ai_pipeline_still_runs():
    result = analyze_complaint(
        "I cannot connect to university WiFi.", include_emotion=False
    )
    assert result["category"]
    assert "priority" in result
    reply = recommend_smart_reply("I cannot connect to university WiFi.")
    assert reply["model_available"] is True


def test_generate_helper_keeps_status(app):
    complaint_id = _seed_complaint(app)
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        admin = User.query.filter_by(role="admin").first()
        generate_for_complaint(complaint, admin)
        refreshed = db.session.get(Complaint, complaint_id)
        assert refreshed.status == "Pending"
        assert refreshed.priority == "Medium"
