"""Multi-label category detection, review, privacy, and pipeline checks."""

import csv
from pathlib import Path

import pytest

from app import create_app
from app.models import (
    Complaint,
    ComplaintCategoryPrediction,
    ComplaintCategoryReviewEvent,
    User,
    db,
)
from app.multilabel_records import (
    analyze_existing_complaints,
    multilabel_chart_data,
    review_category,
)
from app.offices import department_for_category
from config import Config
from ml.multilabel_detection import (
    detect_multiple_categories,
    official_categories,
    reset_multilabel_cache,
)
from ml.prediction import analyze_complaint, predict_category
from ml.train_multilabel import assert_group_separation, load_dataset


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "multilabel_complaints.csv"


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
        reset_multilabel_cache()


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
    description="The library wifi is not working.",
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
            multilabel_analysis_status="not_analyzed",
        )
        db.session.add(complaint)
        db.session.commit()
        return complaint.id


def test_dataset_integrity_and_official_categories():
    assert DATASET.exists()
    rows = list(csv.DictReader(DATASET.open(encoding="utf-8")))
    assert len(rows) >= 1800
    texts = [row["text"].strip().lower() for row in rows]
    assert len(texts) == len(set(texts))
    official = set(official_categories())
    languages = {row["language"] for row in rows}
    assert {"english", "roman_urdu", "mixed"} <= languages
    cardinalities = set()
    for row in rows:
        labels = [item for item in row["categories"].split("|") if item]
        assert labels
        assert set(labels) <= official
        cardinalities.add(len(labels))
        assert row["split"] in {"train", "validation", "test"}
        assert row["group_id"]
    assert {1, 2, 3, 4} <= cardinalities


def test_training_validation_and_test_groups_do_not_overlap():
    frame = load_dataset()
    assert_group_separation(frame)
    train_groups = set(frame.loc[frame["split"] == "train", "group_id"])
    val_groups = set(frame.loc[frame["split"] == "validation", "group_id"])
    test_groups = set(frame.loc[frame["split"] == "test", "group_id"])
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_thresholds_were_selected_and_saved():
    payload = Config.MULTILABEL_THRESHOLDS_PATH.read_text(encoding="utf-8")
    assert "thresholds" in payload
    result = detect_multiple_categories("The projector is not working.")
    assert result["model_available"] is True
    for category in official_categories():
        assert category in result["category_thresholds"]
        assert 0.2 <= result["category_thresholds"][category] <= 0.8


def test_single_and_multiple_category_detection():
    single = detect_multiple_categories("The projector is not working.")
    assert single["model_available"] is True
    assert single["detected_count"] >= 1
    assert "Classroom & Laboratory Facilities" in single["detected_categories"]
    multi = detect_multiple_categories(
        "The classroom AC is broken and WiFi is down."
    )
    assert multi["multi_category"] is True
    assert multi["detected_count"] >= 2
    scores = list(multi["category_scores"].values())
    assert abs(sum(scores) - 1.0) > 0.05


def test_negation_and_mention_only_wording():
    result = detect_multiple_categories(
        "My WiFi is working properly but my attendance is incorrect."
    )
    assert "Attendance" in result["detected_categories"]
    assert "Technical Support" not in result["detected_categories"]


def test_empty_input_and_unknown_vocabulary():
    empty = detect_multiple_categories("   ")
    assert empty["analysis_status"] == "not_analyzed"
    assert empty["detected_categories"] == []
    unknown = detect_multiple_categories("asdfghjkl xyzabc")
    assert unknown["detected_categories"] == []
    assert unknown["analysis_status"] in {"uncertain", "analyzed"}


def test_missing_model_fallback(monkeypatch):
    missing = Path("missing-multilabel-model.pkl")
    monkeypatch.setattr(Config, "MULTILABEL_MODEL_PATH", missing)
    monkeypatch.setattr(Config, "MULTILABEL_VECTORIZER_PATH", missing)
    monkeypatch.setattr(Config, "MULTILABEL_BINARIZER_PATH", missing)
    monkeypatch.setattr(Config, "MULTILABEL_THRESHOLDS_PATH", missing)
    reset_multilabel_cache()
    try:
        result = detect_multiple_categories("The projector is not working.")
        assert result["model_available"] is False
        assert result["analysis_status"] == "model_unavailable"
        analysis = analyze_complaint("The classroom projector is blank.")
        assert analysis["category"]
        assert analysis["multilabel"]["model_available"] is False
    finally:
        reset_multilabel_cache()


def test_roman_urdu_prediction_is_real_model_output():
    result = detect_multiple_categories(
        "Meri attendance galat hai aur university ka internet bhi nahi chal raha."
    )
    assert result["model_available"] is True
    assert isinstance(result["category_scores"], dict)
    assert set(result["category_scores"]) == set(official_categories())


def test_existing_primary_category_is_preserved():
    text = "The classroom AC is broken and WiFi is down."
    primary, _confidence = predict_category(text)
    analysis = analyze_complaint(text)
    assert analysis["category"] == primary
    assert analysis["department"]
    assert "multilabel" in analysis
    if analysis["multilabel"]["primary_predicted_category"]:
        if analysis["multilabel"]["primary_predicted_category"] != primary:
            assert analysis["multilabel"]["primary_disagreement"] is True


def test_department_suggestions_use_existing_mapping(app):
    with app.app_context():
        result = detect_multiple_categories(
            "My attendance is incorrect and my semester fee is still pending."
        )
        for category, department in result["suggested_departments"].items():
            assert department == department_for_category(category)


def test_database_persistence_on_submission(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "AC and WiFi",
            "description": "The classroom AC is broken and WiFi is down.",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint is not None
        baseline = analyze_complaint(f"{complaint.title}. {complaint.description}")
        assert complaint.category == baseline["category"]
        assert complaint.department == baseline["department"]
        assert complaint.priority == baseline["priority"]
        assert complaint.status == "Pending"
        assert complaint.multilabel_analysis_status != "not_analyzed" or (
            complaint.multilabel_analysis_status == "model_unavailable"
        )
        rows = ComplaintCategoryPrediction.query.filter_by(complaint_id=complaint.id).all()
        if complaint.multilabel_analysis_status == "analyzed":
            assert rows


def test_admin_corrections_and_audit_history(client, app):
    complaint_id = _seed_complaint(app)
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        from app.multilabel_records import analyze_complaint_multilabel

        analyze_complaint_multilabel(complaint)
        db.session.commit()
        original_primary = complaint.category
        original_department = complaint.department
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    confirm = client.post(
        f"/admin/complaints/{complaint_id}/category-review",
        data={"action": "confirm", "category": "Technical Support"},
        follow_redirects=True,
    )
    assert confirm.status_code == 200
    add = client.post(
        f"/admin/complaints/{complaint_id}/category-review",
        data={"action": "add_missing", "category": "Attendance"},
        follow_redirects=True,
    )
    assert add.status_code == 200
    change = client.post(
        f"/admin/complaints/{complaint_id}/category-review",
        data={"action": "change_primary", "new_primary": "Attendance"},
        follow_redirects=True,
    )
    assert change.status_code == 200
    restore = client.post(
        f"/admin/complaints/{complaint_id}/category-review",
        data={"action": "restore_original"},
        follow_redirects=True,
    )
    assert restore.status_code == 200
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        assert complaint.category == original_primary
        assert complaint.department == original_department
        events = ComplaintCategoryReviewEvent.query.filter_by(
            complaint_id=complaint_id
        ).all()
        actions = {event.action for event in events}
        assert {"confirm", "add_missing", "change_primary", "restore_original"} <= actions


def test_student_privacy_and_api_compatibility(client, app):
    complaint_id = _seed_complaint(app)
    _login(client, "242715@students.au.edu.pk", "Student@123")
    page = client.get(f"/student/complaints/{complaint_id}")
    assert page.status_code == 200
    assert b"Confirm Category" not in page.data
    assert b"AI Emotion Analysis" not in page.data
    api = client.get(f"/api/complaints/{complaint_id}")
    payload = api.get_json()
    assert "primary_emotion" not in payload
    assert "review_status" not in payload
    assert "applicable_categories" in payload
    analyze = client.post(
        "/api/analyze",
        json={"text": "The classroom AC is broken and WiFi is down."},
    )
    body = analyze.get_json()
    assert "emotion" not in body
    assert "multilabel" in body
    assert "category" in body


def test_staff_department_isolation_and_admin_authorization(client, app):
    complaint_id = _seed_complaint(
        app,
        title="Fee pending",
        description="My semester fee is still pending.",
        department="Finance / Accounts Office",
        category="Fee & Payment",
    )
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    dashboard = client.get("/admin/multilabel", follow_redirects=False)
    assert dashboard.status_code in {302, 401, 403}
    detail = client.get(f"/staff/complaints/{complaint_id}", follow_redirects=True)
    assert b"Fee pending" not in detail.data
    client.get("/logout", follow_redirects=True)
    _login(client, "100003@students.au.edu.pk", "Staff@123")
    allowed = client.get(f"/staff/complaints/{complaint_id}")
    assert allowed.status_code == 200


def test_dashboard_rendering_and_batch(client, app):
    _seed_complaint(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    page = client.get("/admin/multilabel")
    assert page.status_code == 200
    assert b"Multi-Category Analysis" in page.data
    dashboard = client.get("/admin/dashboard")
    insights = client.get("/admin/insights")
    assert b"Multi-Category Analysis" in dashboard.data
    assert b"Multi-Category Analysis" in insights.data
    assert b"Emotion Analysis" in insights.data
    assert b"AI Clustering" in insights.data
    detail_id = None
    with app.app_context():
        detail_id = Complaint.query.first().id
    detail = client.get(f"/admin/complaints/{detail_id}")
    assert b"AI Multi-Category Analysis" in detail.data
    run = client.post("/admin/multilabel/analyze", follow_redirects=True)
    assert run.status_code == 200
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint.multilabel_analysis_status != "not_analyzed"


def test_csrf_protects_multilabel_actions():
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
    marker = 'name="csrf_token" value="'
    token = ""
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
    blocked = client.post("/admin/multilabel/analyze", follow_redirects=False)
    assert blocked.status_code == 400
    page = client.get("/admin/multilabel")
    html = page.get_data(as_text=True)
    token = html.split(marker, 1)[1].split('"', 1)[0]
    allowed = client.post(
        "/admin/multilabel/analyze",
        data={"csrf_token": token},
        follow_redirects=True,
    )
    assert allowed.status_code == 200
    with app.app_context():
        db.session.remove()
        db.drop_all()


def test_batch_dry_run_and_missing_only(app):
    _seed_complaint(app)
    with app.app_context():
        dry = analyze_existing_complaints(missing_only=True, dry_run=True)
        assert dry["ok"] is True
        assert dry["pending"] == 1
        complaint = Complaint.query.first()
        assert complaint.multilabel_analysis_status == "not_analyzed"
        live = analyze_existing_complaints(missing_only=True, dry_run=False)
        assert live["ok"] is True
        assert live["processed"] == 1
        again = analyze_existing_complaints(missing_only=True, dry_run=False)
        assert again["skipped"] == 1


def test_model_caching_and_cooccurrence(app):
    first = detect_multiple_categories("The projector is not working.")
    second = detect_multiple_categories("The projector is not working.")
    assert first["category_scores"] == second["category_scores"]
    complaint_id = _seed_complaint(
        app,
        title="AC and WiFi",
        description="The classroom AC is broken and WiFi is down.",
    )
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        from app.multilabel_records import analyze_complaint_multilabel

        analyze_complaint_multilabel(complaint)
        db.session.commit()
        charts = multilabel_chart_data()
        assert "frequency" in charts
        assert "cooccurrence" in charts
        for category in official_categories():
            assert category in charts["cooccurrence"]


def test_existing_pipeline_features_still_run():
    result = analyze_complaint(
        "There is an exposed electrical wire in the laboratory and the internet is disconnected."
    )
    assert result["priority"] == "High"
    assert result["spam"]["label"]
    assert result["emotion"]["analysis_status"]
    assert result["category"]
    assert "multilabel" in result
    wifi = analyze_complaint("The library Wi-Fi is not working for two days.")
    assert wifi["category"]
    assert wifi["sentiment"]
