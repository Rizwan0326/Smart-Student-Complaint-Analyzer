"""Emotion detection, privacy, persistence, and pipeline checks."""

import pytest

from app import create_app
from app.emotion_records import analyze_existing_complaints
from app.models import Complaint, User, db
from ml.emotion_detection import (
    analyze_emotions,
    detect_language_status,
    load_emotion_model,
    reset_emotion_cache,
    supported_labels,
)
from ml.prediction import analyze_complaint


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
        db.session.add_all([admin, student, staff])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()
        reset_emotion_cache()


@pytest.fixture
def client(app):
    return app.test_client()


def _login(client, email, password):
    client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def _seed_complaint(app, title="WiFi down", description="The library wifi is not working."):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        complaint = Complaint(
            student_id=student.id,
            title=title,
            description=description,
            category="Other",
            department="IT Department",
            status="Pending",
            priority="Medium",
            emotion_analysis_status="not_analyzed",
        )
        db.session.add(complaint)
        db.session.commit()
        return complaint.id


def test_empty_input_is_not_analyzed():
    result = analyze_emotions("   ")
    assert result["analysis_status"] == "not_analyzed"
    assert result["primary_emotion"] is None


def test_roman_urdu_is_marked_unsupported():
    assert detect_language_status("Meri attendance galat lagi hui hai.") == "roman_urdu"
    result = analyze_emotions("Meri attendance galat lagi hui hai.")
    assert result["analysis_status"] == "unsupported_language"
    assert result["primary_emotion"] is None


def test_missing_model_fallback(monkeypatch):
    reset_emotion_cache()
    monkeypatch.setattr("ml.emotion_detection.load_emotion_model", lambda force=False: None)
    result = analyze_emotions("I am angry about my attendance.")
    assert result["analysis_status"] == "model_unavailable"
    pipeline = analyze_complaint("The library Wi-Fi is not working for two days.")
    assert pipeline["category"]
    assert pipeline["priority"] in {"High", "Medium", "Low"}


def test_real_model_predictions_when_available():
    reset_emotion_cache()
    model = load_emotion_model()
    if model is None:
        pytest.skip("Emotion model is not available in this environment.")
    labels = supported_labels()
    assert "anger" in labels
    assert "neutral" in labels
    angry = analyze_emotions("I am extremely angry about my incorrect attendance.")
    thanks = analyze_emotions("Thank you for fixing my attendance problem.")
    assert angry["model_available"] is True
    assert angry["all_scores"]
    assert set(angry["all_scores"]) == set(labels)
    assert all(0.0 <= score <= 1.0 for score in angry["all_scores"].values())
    assert thanks["analysis_status"] in {"analyzed", "neutral", "uncertain"}
    long_text = "The projector is not working. " * 80
    long_result = analyze_emotions(long_text)
    assert long_result["analysis_status"] in {
        "analyzed",
        "neutral",
        "uncertain",
        "unsupported_language",
    }


def test_negation_and_neutral_wording_do_not_crash():
    result = analyze_emotions("I am not angry, I just need my record corrected.")
    assert result["analysis_status"] in {
        "analyzed",
        "neutral",
        "uncertain",
        "model_unavailable",
        "unsupported_language",
    }


def test_emergency_priority_stays_independent():
    result = analyze_complaint("There is an exposed electrical wire in the laboratory.")
    assert result["priority"] == "High"
    assert result["emotion"]["analysis_status"] in {
        "analyzed",
        "neutral",
        "uncertain",
        "model_unavailable",
        "unsupported_language",
    }


def test_submission_persists_emotion_without_changing_priority(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    source = "Library WiFi down. The library Wi-Fi is not working for two days."
    baseline = analyze_complaint(source, include_emotion=False)
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "Library WiFi down",
            "description": "The library Wi-Fi is not working for two days.",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint is not None
        assert complaint.emotion_analysis_status != "not_analyzed" or complaint.emotion_analysis_status == "model_unavailable"
        assert complaint.priority in {"High", "Medium", "Low"}
        assert complaint.priority == baseline["priority"]
        assert complaint.category == baseline["category"]
        assert complaint.department == baseline["department"]
        assert complaint.status == "Pending"


def test_student_and_api_do_not_expose_emotions(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "242715@students.au.edu.pk", "Student@123")
    page = client.get(f"/student/complaints/{complaint_id}")
    assert page.status_code == 200
    assert b"AI Emotion Analysis" not in page.data
    api = client.get(f"/api/complaints/{complaint_id}")
    assert api.status_code == 200
    payload = api.get_json()
    assert "primary_emotion" not in payload
    assert "emotion_score" not in payload
    analyze = client.post("/api/analyze", json={"text": "I am angry about attendance."})
    assert analyze.status_code == 200
    assert "emotion" not in analyze.get_json()


def test_staff_cannot_open_emotion_dashboard(client):
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    response = client.get("/admin/emotions", follow_redirects=False)
    assert response.status_code in {302, 401, 403}


def test_admin_dashboard_and_batch(client, app):
    _seed_complaint(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    page = client.get("/admin/emotions")
    assert page.status_code == 200
    assert b"Emotion Analysis" in page.data
    dashboard = client.get("/admin/dashboard")
    insights = client.get("/admin/insights")
    assert b"Emotion Analysis" in dashboard.data
    assert b"Emotion Analysis" in insights.data
    detail_id = None
    with app.app_context():
        detail_id = Complaint.query.first().id
    detail = client.get(f"/admin/complaints/{detail_id}")
    assert b"AI Emotion Analysis" in detail.data
    run = client.post("/admin/emotions/analyze", follow_redirects=True)
    assert run.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint.emotion_analysis_status != "not_analyzed"


def test_batch_dry_run_does_not_write(app):
    _seed_complaint(app)
    with app.app_context():
        result = analyze_existing_complaints(dry_run=True)
        assert result["ok"] is True
        complaint = Complaint.query.first()
        assert (complaint.emotion_analysis_status or "not_analyzed") == "not_analyzed"


def test_csrf_protects_emotion_batch():
    app = create_app("testing")
    app.config["CSRF_ENABLED"] = True
    with app.app_context():
        db.create_all()
        admin = User(name="Admin User", email="100001@students.au.edu.pk", role="admin")
        admin.set_password("Admin@123")
        db.session.add(admin)
        db.session.commit()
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
    blocked = client.post("/admin/emotions/analyze")
    assert blocked.status_code == 400
    with app.app_context():
        db.session.remove()
        db.drop_all()


def test_model_cache_reuses_loaded_model():
    reset_emotion_cache()
    first = load_emotion_model()
    second = load_emotion_model()
    if first is None:
        pytest.skip("Emotion model is not available in this environment.")
    assert first is second


@pytest.mark.parametrize("text", [
    "The screen in the classroom is broken.",
    "Please check the main gate and the library.",
    "Sir, please check my fees.",
])
def test_shared_english_words_are_not_urdu_evidence(text):
    assert detect_language_status(text) == "english"


@pytest.mark.parametrize("text", [
    "Meri hazri theek karo.", "The network is kharab.", "Please check mera form.",
    "1234 !!!", "میری حاضری درست کریں",
])
def test_unsupported_text_abstains_before_inference(text, monkeypatch):
    monkeypatch.setattr("ml.emotion_detection.load_emotion_model", lambda: pytest.fail("unexpected load"))
    result = analyze_emotions(text)
    assert result["analysis_status"] == "unsupported_language"
    assert not result["primary_emotion"] and not result["all_scores"]


def test_neutral_and_evaluation_use_the_same_threshold():
    from ml.evaluate_emotions import _predicted_labels
    scores = {"anger": 0.53, "fear": 0.47, "neutral": 0.70}
    row = {"all_scores": scores, "primary_emotion": "anger"}
    assert _predicted_labels(row, 0.45) == ["anger", "fear"]
    assert _predicted_labels(row, 0.60) == ["neutral"]
    assert _predicted_labels(row, 0.75) == []
    with pytest.raises(RuntimeError):
        _predicted_labels({"analysis_status": "model_unavailable"}, 0.40)


def test_batch_keeps_scores_separate_and_preserves_order(monkeypatch):
    from ml import emotion_detection as detector
    monkeypatch.setattr(detector, "load_emotion_model", lambda: object())
    monkeypatch.setattr(detector, "_TOKENIZER", object())
    monkeypatch.setattr(detector, "_LABELS", ["anger", "fear", "neutral"])
    monkeypatch.setattr(detector, "current_threshold", lambda: 0.45)
    monkeypatch.setattr(detector, "_chunks", lambda text: text.split(" / "))

    def score(texts):
        assert texts == ["First", "Second", "Last"]
        return [[0.90, 0.15, 0.12], [0.35, 0.62, 0.60], [0.08, 0.10, 0.93]]

    monkeypatch.setattr(detector, "_scores_for_texts", score)
    results = detector.analyze_emotions_batch(["First / Second", "Meri fee", "", "Last"])
    assert [r["analysis_status"] for r in results] == [
        "analyzed", "unsupported_language", "not_analyzed", "neutral"
    ]
    assert results[0]["primary_emotion"] == "anger"
    assert results[0]["secondary_emotions"] == [{"label": "fear", "score": 0.62}]
    assert results[-1]["primary_emotion"] == "neutral"


def test_missing_model_keeps_previous_results_and_charts_clean(app, monkeypatch):
    from app import emotion_records as records
    _seed_complaint(app)
    with app.app_context():
        row = Complaint.query.first()
        row.primary_emotion = "fear"
        row.emotion_analysis_status = "analyzed"
        db.session.commit()
        monkeypatch.setattr(records, "model_info", lambda: {"available": False})
        assert not records.analyze_existing_complaints(missing_only=False)["ok"]
        assert row.primary_emotion == "fear"
        assert records.emotion_chart_data()["primary"] == {"fear": 1}
        row.emotion_analysis_status = "unsupported_language"
        row.primary_emotion = None
        db.session.commit()
        assert records.emotion_chart_data()["primary"] == {}
        summary = records.emotion_summary()
        assert summary["analyzed"] == 0 and summary["unsupported"] == 1


def test_preview_skips_private_emotion_inference(client, monkeypatch):
    monkeypatch.setattr("ml.prediction._emotion_result", lambda text: pytest.fail("preview inference"))
    response = client.post("/api/analyze", json={"text": "The WiFi keeps disconnecting."})
    assert response.status_code == 200
    assert "emotion" not in response.get_json()
