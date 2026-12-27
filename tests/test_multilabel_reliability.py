"""Phase 5 regression tests. Use the real ORM and synthetic predictions."""

from datetime import datetime

import pytest
from sqlalchemy import event

from app import create_app
from app import multilabel_records as records
from app.admin import _multilabel_table_rows
from app.ai_records import apply_analysis, persist_pending_multilabel
from app.models import (
    Complaint, ComplaintCategoryPrediction as Prediction,
    ComplaintCategoryReviewEvent as Review, User, db,
)

IT = "Technical Support"
ROOM = "Classroom & Laboratory Facilities"
FEE = "Fee & Payment"
ATTENDANCE = "Attendance"


@pytest.fixture
def app(monkeypatch):
    app = create_app("testing")
    with app.app_context():
        assert db.engine.url.database == ":memory:"
        db.create_all()
        db.session.add(User(id=1, name="Student", email="s@example.test", password_hash="unused"))
        db.session.add(User(id=2, name="Admin", email="a@example.test", password_hash="unused", role="admin"))
        db.session.commit()
        monkeypatch.setattr(records, "model_info", lambda: {"available": True, "model_version": "v1"})
        yield app
        db.session.remove()
        db.drop_all()


def make_complaint(title="WiFi"):
    complaint = Complaint(
        title=title, description="Network is down", student_id=1, category=IT,
        department="IT Department", status="Pending", priority="Medium",
        created_at=datetime(2026, 1, 10),
    )
    db.session.add(complaint)
    db.session.flush()
    return complaint


def result(*labels, version="v1", score=0.8, threshold=0.4):
    return {
        "analysis_status": "analyzed" if labels else "uncertain",
        "model_version": version, "detected_categories": list(labels),
        "primary_predicted_category": labels[0] if labels else None,
        "category_scores": {name: score for name in labels},
        "category_thresholds": {name: threshold for name in labels},
        "needs_manual_review": labels != (IT,), "detected_count": len(labels),
    }


def save(complaint, *labels, **kwargs):
    records.apply_multilabel_result(complaint, result(*labels, **kwargs))
    db.session.commit()


def review(complaint, action, label=None):
    ok, message = records.review_category(complaint, action, category=label, actor_id=2)
    assert ok, message


def assert_state(complaint, count, awaiting):
    db.session.expire_all()
    assert complaint.multilabel_detected_count == count
    assert complaint.multilabel_needs_review is awaiting
    assert records.admin_multilabel_payload(complaint)["detected_count"] == count
    assert complaint.multilabel_data["detected_count"] == count
    assert len(complaint.to_dict()["applicable_categories"]) == count


def test_complete_review_and_restore(app):
    c = make_complaint()
    save(c, ROOM, IT)
    original = c.multilabel_original_json
    review(c, "confirm", IT)
    assert_state(c, 2, True)
    assert records.admin_multilabel_payload(c)["disagreement"]
    review(c, "reject", ROOM)
    assert_state(c, 1, False)
    assert not records.admin_multilabel_payload(c)["disagreement"]
    assert records.multilabel_summary()["review"] == 0
    review(c, "add_missing", FEE)
    review(c, "add_missing", ATTENDANCE)
    assert_state(c, 3, False)
    review(c, "change_primary", FEE)
    assert c.category == FEE
    assert_state(c, 3, False)
    review(c, "restore_original")
    assert c.category == IT and c.department == "IT Department"
    assert_state(c, 2, True)
    assert c.multilabel_original_json == original
    assert Review.query.count() == 6


def test_last_rejection_is_not_a_single_category(app):
    c = make_complaint()
    save(c, IT, ROOM)
    review(c, "reject", ROOM)
    assert_state(c, 1, True)
    review(c, "reject", IT)
    assert_state(c, 0, False)
    assert c.multilabel_analysis_status == "uncertain"
    assert records.multilabel_summary()["single"] == 0
    assert records.multilabel_chart_data()["single_multi"]["Uncertain"] == 1
    review(c, "add_missing", ATTENDANCE)
    assert_state(c, 1, False)
    assert records.multilabel_summary()["single"] == 1
    assert c.category == IT


def test_changing_primary_resolves_pending_disagreement(app):
    c = make_complaint()
    save(c, ROOM)
    assert_state(c, 1, True)
    review(c, "change_primary", ROOM)
    assert_state(c, 1, False)
    assert not records.admin_multilabel_payload(c)["disagreement"]
    assert Prediction.query.one().review_status == "confirmed"


def test_legacy_primary_name_does_not_create_false_disagreement(app):
    c = make_complaint()
    c.category = "IT & Wi-Fi"
    save(c, IT)
    assert_state(c, 1, False)
    assert not records.admin_multilabel_payload(c)["disagreement"]
    assert c.category == "IT & Wi-Fi"


def test_missing_only_recovers_incomplete_legacy_save_and_keeps_manual_entry(app, monkeypatch):
    broken = make_complaint("Incomplete")
    broken.multilabel_analysis_status = "analyzed"
    broken.multilabel_detected_count = 2
    manual = make_complaint("Manual")
    review(manual, "add_missing", FEE)
    monkeypatch.setattr(records, "detect_multiple_categories", lambda *a, **kw: result(IT))
    dry = records.analyze_existing_complaints(dry_run=True)
    assert (dry["pending"], dry["skipped"]) == (1, 1)
    assert broken.multilabel_detected_count == 2
    run = records.analyze_existing_complaints()
    assert (run["processed"], run["skipped"]) == (1, 1)
    assert_state(broken, 1, False)
    assert manual.multilabel_data["applicable_categories"] == [FEE]


def test_dashboard_scope_filters_and_monthly_totals(app):
    save(make_complaint("single"), IT)
    save(make_complaint("multiple"), IT, ROOM)
    save(make_complaint("uncertain"))
    missing = make_complaint("not_analyzed")
    unavailable = make_complaint("model_unavailable")
    unavailable.multilabel_analysis_status = "model_unavailable"
    db.session.commit()
    assert missing.multilabel_data["detected_count"] == 0
    for scope, count in (("single", 1), ("multiple", 2), ("uncertain", 0),
                         ("not_analyzed", 0), ("model_unavailable", 0)):
        with app.test_request_context("/admin/multilabel?scope=" + scope):
            table = _multilabel_table_rows()
            assert table["total"] == 1
            row = table["rows"][0]
            assert (row["complaint"].title, row["count"]) == (scope, count)
    summary = records.multilabel_summary()
    assert summary["average_categories"] == 1
    assert summary["analyzed"] == 3
    assert summary["unavailable"] == summary["awaiting"] == 1
    series = records.multilabel_chart_data()["monthly"]["series"]
    assert series == {"Single category": [1], "Multiple categories": [1], "Uncertain": [1]}


def test_inference_failure_keeps_prior_predictions_and_review(app, monkeypatch):
    c = make_complaint()
    save(c, IT, ROOM)
    review(c, "confirm", IT)
    before = (c.multilabel_analyzed_at, c.multilabel_original_json)
    monkeypatch.setattr(records, "detect_multiple_categories", lambda *a, **kw: {
        "analysis_status": "model_unavailable", "model_version": "v2",
    })
    run = records.analyze_existing_complaints(missing_only=False)
    assert (run["processed"], run["failed"]) == (0, 1)
    assert c.multilabel_analysis_status == "analyzed"
    assert c.multilabel_model_version == "v1"
    assert (c.multilabel_analyzed_at, c.multilabel_original_json) == before
    assert_state(c, 2, True)
    assert Prediction.query.filter_by(review_status="confirmed").count() == 1
    assert Review.query.count() == 1


def fail_writes_for(complaint_id):
    def fail(mapper, connection, target):
        if target.complaint_id == complaint_id:
            raise RuntimeError("Simulated prediction write failure")
    return fail


def test_failed_first_save_stays_retryable(app, monkeypatch):
    c = make_complaint()
    analysis = {"category": IT, "multilabel": result(IT, ROOM)}
    apply_analysis(c, analysis)
    db.session.commit()
    fail = fail_writes_for(c.id)
    event.listen(Prediction, "before_insert", fail)
    try:
        persist_pending_multilabel(c, analysis)
    finally:
        event.remove(Prediction, "before_insert", fail)
    assert Complaint.query.count() == 1 and Prediction.query.count() == 0
    assert c.multilabel_analysis_status == "not_analyzed"
    assert c.multilabel_analyzed_at is None and not c.multilabel_detected_count
    monkeypatch.setattr(records, "detect_multiple_categories", lambda *a, **kw: result(IT, ROOM))
    assert records.analyze_existing_complaints()["processed"] == 1
    assert_state(c, 2, True)
    assert records.analyze_existing_complaints()["skipped"] == 1


def test_batch_savepoint_keeps_neighbours_and_retries_failure(app, monkeypatch):
    first, bad, last = [make_complaint(str(i)) for i in range(3)]
    db.session.commit()
    monkeypatch.setattr(records, "detect_multiple_categories", lambda *a, **kw: result(IT))
    fail = fail_writes_for(bad.id)
    event.listen(Prediction, "before_insert", fail)
    try:
        run = records.analyze_existing_complaints(batch_size=3)
    finally:
        event.remove(Prediction, "before_insert", fail)
    assert run["ok"] and (run["processed"], run["failed"]) == (2, 1)
    assert {r.complaint_id for r in Prediction.query.all()} == {first.id, last.id}
    assert bad.multilabel_analysis_status == "not_analyzed"
    assert records.analyze_existing_complaints()["processed"] == 1
    assert Prediction.query.count() == 3


def test_model_upgrade_keeps_history_and_only_counts_active_rows(app):
    c = make_complaint()
    save(c, IT, ROOM)
    review(c, "confirm", IT)
    review(c, "reject", ROOM)
    review(c, "add_missing", ATTENDANCE)
    save(c, IT, ROOM, FEE, version="v2", score=0.91, threshold=0.6)
    old = Prediction.query.filter_by(category=IT, model_version="v1").one()
    assert (old.prediction_score, old.selected_threshold) == (0.8, 0.4)
    admin = records.admin_multilabel_payload(c)
    assert admin["scores"][IT] == 0.91 and admin["thresholds"][IT] == 0.6
    assert admin["original"]["category_scores"][IT] == 0.8
    assert {r.model_version for r in admin["rows"]} == {"v2"}
    assert {r.category: r.review_status for r in admin["rows"]} == {
        IT: "confirmed", ROOM: "rejected", FEE: "pending", ATTENDANCE: "added",
    }
    assert_state(c, 3, True)
    assert set(c.multilabel_data["applicable_categories"]) == {IT, ATTENDANCE, FEE}
    assert records.multilabel_chart_data()["frequency"][IT] == 1
    review(c, "confirm", FEE)
    assert_state(c, 3, False)
    save(c, IT, ROOM, FEE, version="v2", score=0.91, threshold=0.6)
    assert_state(c, 3, False)
    review(c, "restore_original")
    assert c.multilabel_model_version == "v1"
    assert_state(c, 2, True)
    assert Prediction.query.filter_by(model_version="v2").count() == 4
    assert Review.query.count() == 5
