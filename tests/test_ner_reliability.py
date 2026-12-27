"""Phase 7 regression tests with real CRF inference and isolated SQLite."""
from unittest.mock import patch

import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app import create_app, ner_records as ner
from app.models import Complaint, ComplaintEntity, NerReviewEvent, User, db
from ml.ner_detection import load_ner_assets
from ml.train_ner_model import evaluate_entities


@pytest.fixture
def record():
    app = create_app("testing")
    with app.app_context():
        assert db.engine.url.database == ":memory:"
        db.create_all()
        admin = User(id=1, name="Admin", email="admin@example.test", role="admin", password_hash="unused")
        student = User(id=2, name="Student", email="s@example.test", role="student", password_hash="unused")
        db.session.add_all([admin, student])
        db.session.flush()
        complaint = Complaint(
            title="Help needed", description="The projector in Room 204 of Block B is broken.",
            student_id=2, department="IT Department", category="Technical Support",
            status="Pending", priority="Medium",
        )
        db.session.add(complaint)
        db.session.commit()
        yield complaint, admin
        db.session.remove()
        db.drop_all()


def analyze(complaint):
    assert ner.analyze_complaint_entities(complaint)["ok"]
    return {r.entity_label: r.id for r in ner.visible_entities(complaint)}


def snapshot(complaint):
    rows = [(r.id, r.source_field, r.start_pos, r.end_pos, r.entity_text, r.review_status,
             r.confidence, r.predicted_at) for r in ner.visible_entities(complaint, True)]
    return (rows, complaint.ner_analyzed_at, complaint.ner_analysis_status,
            complaint.ner_needs_review, complaint.ner_entity_count, complaint.ner_source_json)


@pytest.mark.parametrize("method", ["predict_single", "predict_marginals_single"])
def test_partial_inference_failure_keeps_last_success(record, method):
    complaint, _ = record
    assert len(analyze(complaint)) == 3
    before = snapshot(complaint)
    model = load_ner_assets()[0]
    predict = getattr(model, method)

    def fail_description(features):
        if len(features) > 2:
            raise ValueError("private error details")
        return predict(features)

    with patch.object(model, method, side_effect=fail_description):
        result = ner.analyze_complaint_entities(complaint)
        assert not result["ok"] and result["preserved"]
        assert "private error details" not in str(result)
        assert snapshot(complaint) == before
        batch = ner.analyze_existing_entities(reanalyze_all=True)
        assert not batch["ok"] and batch["error"]
        assert batch["processed"] == 0 and batch["failed"] == 1
        assert snapshot(complaint) == before


def test_incomplete_tags_are_retryable(record):
    complaint, _ = record
    with patch.object(load_ner_assets()[0], "predict_single", return_value=[]):
        ner.persist_complaint_entities(complaint)
        assert complaint.ner_analysis_status == "model_unavailable"
        assert complaint.ner_needs_review and not ner.visible_entities(complaint)
    assert ner.analyze_existing_entities()["processed"] == 1
    assert complaint.ner_entity_count == 3


def test_reanalysis_retains_decisions_and_audit_links(record):
    complaint, admin = record
    ids = analyze(complaint)
    for action, label in [("confirm", "EQUIPMENT"), ("reject", "BUILDING")]:
        assert ner.review_entity(complaint, admin, action, {"entity_id": ids[label]})[0]
    assert ner.review_entity(complaint, admin, "correct", {
        "entity_id": ids["ROOM"], "label": "LOCATION", "source_field": "title", "start": 0, "end": 4,
    })[0]
    assert ner.review_entity(complaint, admin, "add", {
        "label": "COURSE", "source_field": "title", "start": 5, "end": 11,
    })[0]
    before = snapshot(complaint)[0]
    for _ in range(2):
        assert len(analyze(complaint)) == complaint.ner_entity_count == 3
        assert snapshot(complaint)[0] == before
        assert complaint.ner_analysis_status == "analyzed"
        assert complaint.ner_needs_review is False
        assert {e.entity_id for e in NerReviewEvent.query} == {r[0] for r in before}
        assert db.session.execute(text("PRAGMA foreign_key_check")).all() == []
    assert ner.entity_payload(complaint)["history"] == []
    assert len(ner.entity_payload(complaint, True)["history"]) == 4
    assert ner.review_entity(complaint, admin, "restore", {"entity_id": ids["ROOM"]})[0]
    restored = db.session.get(ComplaintEntity, ids["ROOM"])
    assert (restored.source_field, restored.entity_text) == ("description", "Room 204")
    assert analyze(complaint)["ROOM"] == ids["ROOM"]


def test_stale_restored_span_does_not_break_foreign_key(record):
    complaint, admin = record
    room_id = analyze(complaint)["ROOM"]
    for action in ("reject", "restore"):
        assert ner.review_entity(complaint, admin, action, {"entity_id": room_id})[0]
    with patch("app.ner_records.extract_entities", return_value={"model_available": True, "entities": []}):
        assert analyze(complaint) == {}
    assert complaint.ner_analysis_status == "no_entities"
    assert not ner.visible_entities(complaint, True)
    assert not ner.filtered_entities({}).all()
    assert NerReviewEvent.query.filter_by(entity_id=room_id).count() == 2
    assert db.session.get(ComplaintEntity, room_id) is not None
    assert db.session.execute(text("PRAGMA foreign_key_check")).all() == []


def test_bad_reviews_do_not_modify_entities(record):
    complaint, admin = record
    ids = analyze(complaint)
    before = snapshot(complaint)
    for action, form in [
        ("add", {"start": 17, "end": 25, "label": "ROOM"}),
        ("correct", {"entity_id": ids["BUILDING"], "start": 20, "end": 25, "label": "ROOM"}),
        ("add", {"start": 3, "end": 4, "label": "ROOM"}),
        ("confirm", {"entity_id": "abc"}),
        ("confirm", {"entity_id": "9" * 100}),
    ]:
        assert not ner.review_entity(complaint, admin, action, form)[0]
    assert snapshot(complaint) == before
    assert NerReviewEvent.query.count() == 0


def test_multi_filter_and_all_rejected(record):
    complaint, admin = record
    ids = analyze(complaint)
    filters = {"room": "204", "building": "Block B"}
    assert {r.entity_label for r in ner.filtered_entities(filters)} == {"BUILDING", "ROOM"}
    assert not ner.filtered_entities(filters, department="Finance").all()
    assert not ner.filtered_entities({**filters, "room": "105"}).all()
    for entity_id in ids.values():
        assert ner.review_entity(complaint, admin, "reject", {"entity_id": entity_id})[0]
    assert complaint.ner_analysis_status == "no_entities"
    assert not ner.filtered_entities(filters).all()
    assert ner.filtered_entities({"review": "rejected"}).count() == 3
    assert not analyze(complaint)
    assert complaint.ner_entity_count == 0 and not complaint.ner_needs_review


def test_low_confidence_is_not_hidden_by_higher_scores(record):
    complaint, admin = record
    with patch("ml.ner_detection._combine_confidence", side_effect=[0.99, 0.20, 0.99]):
        ids = analyze(complaint)
    assert complaint.ner_needs_review and complaint.ner_analysis_status == "needs_review"
    assert ner.review_entity(complaint, admin, "confirm", {"entity_id": ids["ROOM"]})[0]
    assert not complaint.ner_needs_review and complaint.ner_analysis_status == "analyzed"
    assert ner.review_entity(complaint, admin, "restore", {"entity_id": ids["ROOM"]})[0]
    assert complaint.ner_needs_review and complaint.ner_analysis_status == "needs_review"


def test_database_write_failure_rolls_back_predictions_and_reviews(record):
    complaint, admin = record
    room = analyze(complaint)["ROOM"]
    before = snapshot(complaint)
    with patch.object(db.session, "commit", side_effect=SQLAlchemyError("write failed")):
        assert not ner.review_entity(complaint, admin, "reject", {"entity_id": room})[0]
        assert snapshot(complaint) == before
        assert NerReviewEvent.query.count() == 0
        with patch("app.ner_records.extract_entities", return_value={"model_available": True, "entities": []}):
            assert not ner.analyze_complaint_entities(complaint)["ok"]
        assert snapshot(complaint) == before
    assert analyze(complaint)["ROOM"] == room


def test_preview_does_not_publish_partial_results(record):
    from flask import current_app

    client = current_app.test_client()
    with client.session_transaction() as session:
        session["_user_id"] = "2"
        session["_fresh"] = True
    results = [
        {"model_available": True, "entities": [{"text": "Block B", "label": "BUILDING"}]},
        {"model_available": False, "entities": []},
    ]
    with patch("app.api.extract_entities", side_effect=results):
        response = client.post("/api/ner-preview", json={"title": "Block B", "description": "Fault"})
    assert response.status_code == 200
    data = response.get_json()
    assert not data["model_available"] and data["entity_count"] == 0
    assert not data["grouped_entities"] and not data["fields"]["title"]["entities"]
    assert ComplaintEntity.query.count() == 0


def test_strict_false_positives_include_wrong_boundaries():
    row = {"text": "Room 204", "entities": [{"start": 0, "end": 8, "label": "ROOM"}]}
    scores = evaluate_entities([row], lambda _: [{"start": 5, "end": 8, "label": "ROOM"}])
    assert scores["false_positive_entities"] == scores["false_negative_entities"] == 1
    assert scores["incorrect_boundaries"] == 1
    assert scores["non_overlapping_false_positives"] == 0
