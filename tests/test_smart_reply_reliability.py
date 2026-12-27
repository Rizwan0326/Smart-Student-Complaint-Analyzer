"""Recommendations, draft lifecycle and feedback on an isolated database."""

import pytest

from app import create_app
from app.models import Complaint, ComplaintResponse, SmartReplyFeedback, User, db
from ml import smart_reply as engine


@pytest.fixture
def portal():
    app = create_app("testing")
    with app.app_context():
        assert db.engine.url.database == ":memory:"
        db.create_all()
        for uid, role in enumerate(("student", "admin", "staff"), 1):
            db.session.add(User(id=uid, name=role, email=f"{uid}@example.test", role=role,
                                password_hash="unused", department="IT Department"))
        db.session.flush()
        db.session.add(Complaint(
            id=1, student_id=1, title="WiFi", description="I cannot connect to university WiFi.",
            category="Technical Support", department="IT Department", status="Pending",
            priority="Medium", admin_response="Previous reply",
        ))
        db.session.commit()
        clients = {}
        for uid, role in enumerate(("student", "admin", "staff"), 1):
            client = app.test_client()
            with client.session_transaction() as session:
                session["_user_id"] = str(uid)
                session["_fresh"] = True
            clients[role] = client
        yield clients
        db.session.remove()
        db.drop_all()


URL = "/admin/complaints/1"


def generate(client):
    response = client.post(URL + "/smart-reply")
    assert response.status_code == 200
    return response.get_json()


def test_urgent_model_prediction_without_keyword_match(monkeypatch):
    monkeypatch.setattr(engine, "_safety_flag", lambda text: False)
    result = engine.recommend_smart_reply("The UPS in the computer lab is smoking.")
    assert result["predicted_intent"] == "Urgent Human Review"
    assert result["urgent_human_review"] and result["needs_manual_review"]


def test_safety_rules_do_not_treat_service_outages_as_hazards():
    assert not engine._safety_flag("The campus WiFi is down.")
    assert not engine._safety_flag("There is no fire in the lab.")
    assert engine._safety_flag("The UPS in the computer lab is smoking.")
    assert engine._safety_flag("An exposed electrical wire is next to the door.")


def test_rule_override_has_only_urgent_alternatives(monkeypatch):
    monkeypatch.setattr(engine, "_safety_flag", lambda text: True)
    result = engine.recommend_smart_reply("I cannot connect to university WiFi.")
    assert result["urgent_human_review"] and result["needs_manual_review"]
    assert all(r["intent"] == "Urgent Human Review" for r in result["alternative_replies"])
    assert len(set(result["recommendations"])) == 3
    assert result["suggested_reply"] not in [r["reply"] for r in result["alternative_replies"]]


def test_low_confidence_cannot_copy_internal_warning(portal):
    c = db.session.get(Complaint, 1)
    c.title = c.description = "Meri attendance galat lagi hui hai."
    db.session.commit()
    result = generate(portal["admin"])
    assert result["needs_manual_review"] and not result["urgent_human_review"]
    assert result["confidence"] < result["threshold"]
    assert not result["suggested_reply"] and not result["alternative_replies"]
    assert not result["recommendations"]
    assert b"model confidence is below" not in portal["admin"].get(URL).data
    assert not SmartReplyFeedback.query.count()


def test_inference_failure_falls_back_to_manual(monkeypatch):
    model, *_ = engine.load_smart_reply_assets()

    def fail(*args):
        raise ValueError("broken model dimensions")

    monkeypatch.setattr(model, "predict_proba", fail)
    result = engine.recommend_smart_reply("My WiFi is unavailable.")
    assert not result["model_available"] and result["needs_manual_review"]
    assert not result["suggested_reply"]
    urgent = engine.recommend_smart_reply("There is an exposed electrical wire in the laboratory.")
    assert urgent["urgent_human_review"] and urgent["needs_manual_review"]


def test_status_only_update_does_not_count_as_edited(portal):
    admin = portal["admin"]
    draft = generate(admin)
    saved = admin.post(URL + "/update", data={
        "status": "In Progress", "admin_response": "Previous reply",
        "smart_reply_prediction_id": draft["prediction_id"],
        "smart_reply_suggested": draft["suggested_reply"], "smart_reply_feedback": "",
    })
    assert saved.status_code == 302
    assert not ComplaintResponse.query.count() and not SmartReplyFeedback.query.count()


def test_discard_does_not_resurrect_latest_or_older_drafts(portal):
    admin = portal["admin"]
    generate(admin)
    draft = generate(admin)
    assert draft["suggested_reply"].encode() in admin.get(URL).data
    for _ in range(2):
        rejected = admin.post(URL + "/smart-reply/feedback", json={
            "prediction_id": draft["prediction_id"], "action": "rejected",
        })
        assert rejected.status_code == 200
    assert SmartReplyFeedback.query.one().action == "rejected"
    assert draft["suggested_reply"].encode() not in admin.get(URL).data
    assert not ComplaintResponse.query.count()
    # A copy left in a different tab cannot be used after discard.
    admin.post(URL + "/update", data={
        "status": "Resolved", "admin_response": draft["suggested_reply"],
        "smart_reply_prediction_id": draft["prediction_id"], "smart_reply_feedback": "accepted",
    })
    assert db.session.get(Complaint, 1).status == "Pending"
    assert not ComplaintResponse.query.count()
    assert SmartReplyFeedback.query.one().action == "rejected"


def test_drafts_are_private_to_their_author_and_acceptance_requires_reply(portal):
    draft = generate(portal["admin"])
    staff_url = "/staff/complaints/1"
    data = {"prediction_id": draft["prediction_id"], "action": "rejected"}
    # Flask-Login caches current_user for the lifetime of an app context.
    with portal["staff"].application.app_context():
        detail = portal["staff"].get(staff_url)
        assert detail.status_code == 200
        assert draft["suggested_reply"].encode() not in detail.data
        assert portal["staff"].post(staff_url + "/smart-reply/feedback", json=data).status_code in (400, 403)
    data["action"] = "accepted"
    assert portal["admin"].post(URL + "/smart-reply/feedback", json=data).status_code == 400
    assert not SmartReplyFeedback.query.count()


@pytest.mark.parametrize("use_alternative,expected", [(False, "edited"), (True, "accepted")])
def test_feedback_compares_sent_text_to_stored_templates(portal, use_alternative, expected):
    admin = portal["admin"]
    draft = generate(admin)
    alternate = draft["alternative_replies"][0]["reply"]
    sent = alternate if use_alternative else "Please also confirm which network is affected."
    response = admin.post(URL + "/update", data={
        "admin_response": sent, "smart_reply_prediction_id": draft["prediction_id"],
        "smart_reply_suggested": draft["suggested_reply"] if use_alternative else sent,
        "smart_reply_feedback": "accepted",
    })
    assert response.status_code == 302
    assert SmartReplyFeedback.query.one().action == expected
    assert db.session.get(Complaint, 1).admin_response == sent
    assert draft["suggested_reply"].encode() not in admin.get(URL).data


def test_manual_staff_reply_without_use_is_not_feedback(portal):
    staff = portal["staff"]
    path = "/staff/complaints/1"
    draft = staff.post(path + "/smart-reply").get_json()
    response = staff.post(path + "/update", data={
        "status": "In Progress", "response": "Please confirm the network name.",
        "smart_reply_prediction_id": draft["prediction_id"], "smart_reply_feedback": "",
    })
    assert response.status_code == 302
    assert db.session.get(Complaint, 1).admin_response == "Please confirm the network name."
    assert SmartReplyFeedback.query.count() == 0


def test_review_metrics_include_urgent_but_do_not_double_count():
    from ml.train_smart_reply import review_metrics

    urgent = engine.URGENT_INTENT
    ordinary = "Request Device Information"
    stats = review_metrics(
        ["Issue one", "There is a fire.", "Issue three", "Issue four"],
        [urgent, urgent, ordinary, ordinary],
        [urgent, ordinary, ordinary, ordinary],
        [0.9, 0.1, 0.7, 0.3], 0.55,
    )
    assert stats["urgent_flagged_correctly"] == 2
    assert stats["below_threshold_rate"] == 0.5
    assert stats["manual_review_count"] == 3
    assert stats["manual_review_rate"] == 0.75


def test_held_out_runtime_review_matches_report():
    import json
    from pathlib import Path
    from ml.train_smart_reply import load_dataset, review_metrics

    model, vectorizer, encoder, metadata, error = engine.load_smart_reply_assets()
    assert not error
    frame = load_dataset()
    test = frame[frame["split"] == "test"]
    features = vectorizer.transform(test["complaint_text"].map(engine.smart_reply_preprocess))
    probabilities = model.predict_proba(features)
    predicted = encoder.inverse_transform(probabilities.argmax(axis=1))
    actual = review_metrics(
        test["complaint_text"], test["response_intent"], predicted,
        probabilities.max(axis=1), metadata["selected_threshold"],
    )
    report = Path(__file__).resolve().parents[1] / "models" / "smart_reply_evaluation.json"
    expected = json.loads(report.read_text(encoding="utf-8"))["test"]
    assert {key: expected[key] for key in actual} == actual
    assert actual["urgent_flagged_correctly"] + actual["urgent_missed"] == actual["urgent_examples"]
