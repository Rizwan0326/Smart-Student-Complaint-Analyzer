"""NER dataset, CRF inference, persistence, review, and authorization checks."""

import json
from pathlib import Path

import pytest

from app import create_app
from app.models import Complaint, ComplaintEntity, NerReviewEvent, User, db
from app.ner_records import (
    analyze_complaint_entities,
    analyze_existing_entities,
    complaint_fields,
    ner_chart_data,
    ner_summary,
    persist_complaint_entities,
    review_entity,
)
from ml.ner_detection import extract_entities, load_ner_assets, reset_ner_cache
from ml.ner_features import (
    ENTITY_LABELS,
    bio_to_entities,
    sentence_features,
    spans_to_bio,
    tokenize_with_offsets,
)
from ml.prediction import analyze_complaint
from ml.train_ner_model import assert_group_separation, load_dataset
from scripts.build_ner_dataset import HELD_OUT_SAMPLES

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "ner_dataset.jsonl"
CATEGORIES = {
    "Technical Support",
    "Fee & Payment",
    "Admissions & Registration",
    "Attendance",
    "Classroom & Laboratory Facilities",
    "Academic & Examination",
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
        other_staff = User(
            name="Finance Staff",
            email="100003@students.au.edu.pk",
            role="staff",
            department="Finance / Accounts Office",
        )
        other_staff.set_password("Staff@123")
        db.session.add_all([admin, student, other, staff, other_staff])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()
        reset_ner_cache()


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
    title="Projector fault",
    description="The projector in Room 204 is broken.",
    department="IT Department",
    student_email="242715@students.au.edu.pk",
):
    with app.app_context():
        student = User.query.filter_by(email=student_email).first()
        complaint = Complaint(
            student_id=student.id,
            title=title,
            description=description,
            category="Classroom & Laboratory Facilities",
            department=department,
            status="Pending",
            priority="Medium",
        )
        db.session.add(complaint)
        db.session.commit()
        return complaint.id


def test_dataset_integrity_offsets_and_group_separation():
    assert DATASET.exists()
    rows = load_dataset()
    assert_group_separation(rows)
    assert len(rows) >= 3000
    assert len({row["text"] for row in rows}) == len(rows)
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
    assert {row["language"] for row in rows} <= {"english", "roman", "mixed"}
    assert CATEGORIES <= {row["category"] for row in rows}
    assert not any(row["text"] in HELD_OUT_SAMPLES for row in rows)
    labels = set()
    empty = 0
    for row in rows:
        if not row["entities"]:
            empty += 1
        for entity in row["entities"]:
            assert row["text"][entity["start"] : entity["end"]] == entity["text"]
            labels.add(entity["label"])
    assert set(ENTITY_LABELS) <= labels
    assert empty >= 50
    readme = (ROOT / "data" / "ner_dataset_README.md").read_text(encoding="utf-8")
    assert "synthetic" in readme.lower()


def test_tokenizer_bio_and_features_keep_offsets():
    text = "The projector in Room 204 is broken."
    tokens = tokenize_with_offsets(text)
    assert [token["text"] for token in tokens][:6] == [
        "The",
        "projector",
        "in",
        "Room",
        "204",
        "is",
    ]
    for token in tokens:
        assert text[token["start"] : token["end"]] == token["text"]
    entities = [
        {"start": 4, "end": 13, "label": "EQUIPMENT", "text": "projector"},
        {"start": 17, "end": 25, "label": "ROOM", "text": "Room 204"},
    ]
    tags = spans_to_bio(tokens, entities)
    assert tags[1] == "B-EQUIPMENT"
    assert tags[3] == "B-ROOM"
    assert tags[4] == "I-ROOM"
    rebuilt = bio_to_entities(text, tokens, tags)
    assert {(item["start"], item["end"], item["label"]) for item in rebuilt} == {
        (4, 13, "EQUIPMENT"),
        (17, 25, "ROOM"),
    }
    features = sentence_features(tokens)
    assert "token" in features[0]
    assert "gold" not in features[0]
    hyphen = tokenize_with_offsets("CS-301 starts at 10:30 AM.")
    assert any(token["text"] == "CS-301" for token in hyphen)
    assert any(token["text"] == "10:30" for token in hyphen)


def test_invalid_bio_transitions_are_handled():
    text = "Room 204"
    tokens = tokenize_with_offsets(text)
    entities = bio_to_entities(text, tokens, ["I-ROOM", "I-ROOM"])
    assert entities
    assert entities[0]["label"] == "ROOM"


def test_crf_inference_multiple_languages_and_cache():
    reset_ner_cache()
    first = extract_entities("The projector in Room 204 is broken.")
    second = extract_entities("The projector in Room 204 is broken.")
    assert first["model_available"] is True
    assert first["entities"]
    assert first["entity_count"] == len(first["entities"])
    assert set(first["grouped_entities"]) == set(ENTITY_LABELS)
    assert all("confidence" in entity for entity in first["entities"])
    assert first["model_version"]
    model_a, _, _ = load_ner_assets()
    model_b, _, _ = load_ner_assets()
    assert model_a is model_b
    roman = extract_entities("Block A ke Room 203 ka AC kharab hai.")
    mixed = extract_entities("Library ka WiFi kal se nahi chal raha.")
    unknown = extract_entities("The router in Room 888 of Science Block failed.")
    empty = extract_entities("   ")
    none = extract_entities("Please help me with this general issue today.")
    repeated = extract_entities("Room 101 and Room 102 both have broken fans.")
    assert roman["model_available"] is True
    assert mixed["model_available"] is True
    assert unknown["model_available"] is True
    assert empty["entities"] == []
    assert none["model_available"] is True
    rooms = [entity["text"] for entity in repeated["entities"] if entity["label"] == "ROOM"]
    assert len(rooms) >= 1
    for payload in (first, roman, mixed, unknown, repeated):
        for entity in payload["entities"]:
            source = payload["source_text"]
            assert source[entity["start"] : entity["end"]] == entity["text"]


def test_sensitive_numbers_are_not_returned():
    fee = extract_entities("My semester fee of 25000 is still pending.")
    registration = extract_entities(
        "My registration number is 242715 and my attendance is missing."
    )
    phone = extract_entities("Please call 03001234567 about the hostel issue.")
    for payload in (fee, registration, phone):
        texts = {entity["text"] for entity in payload["entities"]}
        assert "25000" not in texts
        assert "242715" not in texts
        assert "03001234567" not in texts


def test_missing_and_corrupted_model_fallback(tmp_path, monkeypatch):
    missing = tmp_path / "missing.pkl"
    monkeypatch.setattr("config.Config.NER_MODEL_PATH", missing)
    reset_ner_cache()
    result = extract_entities("The projector in Room 204 is broken.")
    assert result["model_available"] is False
    assert result["entities"] == []
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"not-a-model")
    monkeypatch.setattr("config.Config.NER_MODEL_PATH", corrupt)
    reset_ner_cache()
    broken = extract_entities("The projector in Room 204 is broken.")
    assert broken["model_available"] is False
    assert broken["needs_manual_review"] is True
    reset_ner_cache()


def test_complaint_submission_persists_entities_without_changing_routing(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    response = client.post(
        "/student/complaints/new",
        data={
            "title": "Projector fault",
            "description": "The projector in Room 204 is broken.",
            "location": "Block B",
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"AI Detected Information" in response.data
    with app.app_context():
        complaint = Complaint.query.first()
        assert complaint is not None
        assert complaint.status == "Pending"
        snapshot = (complaint.category, complaint.priority, complaint.department)
        persist_complaint_entities(complaint)
        db.session.refresh(complaint)
        assert (complaint.category, complaint.priority, complaint.department) == snapshot
        assert complaint.ner_analysis_status in {
            "analyzed",
            "no_entities",
            "needs_review",
        }
        fields = complaint_fields(complaint)
        assert fields["location"] == "Block B"
        assert "[Location/Unit:" not in fields["description"]


def test_failed_prediction_and_reanalysis_protection(app, monkeypatch):
    complaint_id = _seed_complaint(app)
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        first = analyze_complaint_entities(complaint)
        assert first["ok"] is True
        saved = ComplaintEntity.query.filter_by(complaint_id=complaint_id).count()
        status = complaint.ner_analysis_status

        def boom(_text):
            raise RuntimeError("forced failure")

        monkeypatch.setattr("app.ner_records.extract_entities", boom)
        failed = analyze_complaint_entities(complaint)
        assert failed["ok"] is False
        assert failed["preserved"] is True
        db.session.refresh(complaint)
        assert complaint.ner_analysis_status == status
        assert ComplaintEntity.query.filter_by(complaint_id=complaint_id).count() == saved


def test_admin_corrections_audit_and_rejected_hidden(client, app):
    complaint_id = _seed_complaint(app)
    with app.app_context():
        complaint = db.session.get(Complaint, complaint_id)
        analyze_complaint_entities(complaint)
        entity = ComplaintEntity.query.filter_by(complaint_id=complaint_id).first()
        assert entity is not None
        entity_id = entity.id
        admin = User.query.filter_by(role="admin").first()
        ok, _ = review_entity(complaint, admin, "confirm", {"entity_id": entity_id})
        assert ok is True
        ok, _ = review_entity(
            complaint,
            admin,
            "correct",
            {
                "entity_id": entity_id,
                "label": entity.entity_label,
                "source_field": entity.source_field,
                "start": entity.start_pos,
                "end": entity.end_pos,
            },
        )
        assert ok is True
        ok, _ = review_entity(complaint, admin, "restore", {"entity_id": entity_id})
        assert ok is True
        ok, _ = review_entity(complaint, admin, "reject", {"entity_id": entity_id})
        assert ok is True
        assert NerReviewEvent.query.filter_by(complaint_id=complaint_id).count() >= 4
        rejected = db.session.get(ComplaintEntity, entity_id)
        assert rejected.review_status == "rejected"
        assert rejected.is_active is False
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    page = client.get(f"/admin/complaints/{complaint_id}")
    assert page.status_code == 200
    assert b"Confirm Entity" in page.data
    assert b"AI Multi-Category Analysis" in page.data
    dashboard = client.get("/admin/entities")
    assert dashboard.status_code == 200
    assert b"AI Entity Extraction" in dashboard.data
    insights = client.get("/admin/insights")
    assert insights.status_code == 200
    assert b"AI Entity Extraction" in insights.data


def test_student_privacy_and_staff_isolation(client, app):
    own_id = _seed_complaint(app, description="The projector in Room 204 is broken.")
    other_id = _seed_complaint(
        app,
        title="Finance issue",
        description="The printer in Room 105 is jammed.",
        department="Finance / Accounts Office",
        student_email="242716@students.au.edu.pk",
    )
    with app.app_context():
        analyze_complaint_entities(db.session.get(Complaint, own_id))
        analyze_complaint_entities(db.session.get(Complaint, other_id))
    _login(client, "242715@students.au.edu.pk", "Student@123")
    own = client.get(f"/student/complaints/{own_id}")
    blocked = client.get(f"/student/complaints/{other_id}", follow_redirects=True)
    assert own.status_code == 200
    assert b"AI Detected Information" in own.data
    assert b"Finance issue" not in blocked.data
    student_api = client.get("/api/entities")
    assert student_api.status_code == 403
    client.get("/logout")
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    allowed = client.get(f"/staff/complaints/{own_id}")
    denied = client.get(f"/staff/complaints/{other_id}", follow_redirects=True)
    search = client.get("/api/entities?room=105")
    assert allowed.status_code == 200
    assert b"AI Detected Information" in allowed.data
    assert b"Confirm Entity" not in allowed.data
    assert b"Finance issue" not in denied.data
    payload = search.get_json()
    assert all(item["complaint_id"] != other_id for item in payload["entities"])
    staff_admin = client.get("/admin/entities")
    assert staff_admin.status_code in {302, 401, 403}


def test_csrf_protects_entity_review():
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
            title="Projector fault",
            description="The projector in Room 204 is broken.",
            category="Classroom & Laboratory Facilities",
            department="IT Department",
            status="Pending",
            priority="Medium",
        )
        db.session.add(complaint)
        db.session.commit()
        complaint_id = complaint.id
    client = app.test_client()
    login_page = client.get("/login").get_data(as_text=True)
    marker = 'name="csrf_token" value="'
    token = login_page.split(marker, 1)[1].split('"', 1)[0] if marker in login_page else ""
    client.post(
        "/login",
        data={
            "email": "100001@students.au.edu.pk",
            "password": "Admin@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    blocked = client.post(
        f"/admin/complaints/{complaint_id}/entities",
        data={"action": "confirm", "entity_id": 1},
    )
    assert blocked.status_code == 400
    with app.app_context():
        db.session.remove()
        db.drop_all()


def test_dashboard_chart_data_and_batch_modes(app):
    first = _seed_complaint(app)
    second = _seed_complaint(app, title="Second", description="Please help me.")
    with app.app_context():
        dry = analyze_existing_entities(dry_run=True, missing_only=True)
        assert dry["dry_run"] is True
        assert ComplaintEntity.query.count() == 0
        assert db.session.get(Complaint, first).ner_analysis_status in {None, "not_analyzed"}
        result = analyze_existing_entities(missing_only=True, batch_size=1)
        assert result["ok"] is True
        assert result["processed"] == 2
        summary = ner_summary()
        charts = ner_chart_data()
        assert summary["analyzed"] == 2
        assert summary["entities"] == ComplaintEntity.query.filter(
            ComplaintEntity.is_active.is_(True),
            ComplaintEntity.review_status != "rejected",
        ).count()
        assert sum(charts["types"].values()) == summary["entities"]
        skipped = analyze_existing_entities(missing_only=True)
        assert skipped["skipped"] == 2
        complaint = db.session.get(Complaint, second)
        assert complaint.ner_analysis_status in {"analyzed", "no_entities", "needs_review"}


def test_existing_ai_pipeline_still_runs():
    result = analyze_complaint("The Wi-Fi in the library has not been working for two days.")
    assert result["category"]
    assert result["priority"]
    preview = extract_entities("The Wi-Fi in the library has not been working for two days.")
    assert "entities" in preview


def test_new_complaint_page_has_detection_section(client):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    page = client.get("/student/complaints/new")
    assert page.status_code == 200
    assert b"AI Detected Information" in page.data
    preview = client.post(
        "/api/ner-preview",
        json={
            "title": "Projector fault",
            "description": "The projector in Room 204 is broken.",
            "location": "Block B",
        },
    )
    assert preview.status_code == 200
    payload = preview.get_json()
    assert "grouped_entities" in payload
    assert payload["fields"]["description"]["text"] == "The projector in Room 204 is broken."
