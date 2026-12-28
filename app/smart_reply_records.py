"""Persist smart-reply recommendations and staff feedback.

Generating a suggestion does not change complaint status, priority, category,
or department. Feedback is stored for review and is not used to retrain.
"""

from __future__ import annotations

import json
from collections import Counter

from app.models import SmartReplyFeedback, SmartReplyPrediction, db
from ml.smart_reply import URGENT_INTENT, REPLY_TEMPLATES, model_info, recommend_smart_reply


def complaint_text(complaint) -> str:
    title = (complaint.title or "").strip()
    description = (complaint.description or "").strip()
    if title and description and title.lower() not in description.lower():
        return f"{title}. {description}"
    return description or title


def latest_prediction(complaint_id, actor_id):
    """Show only this author's newest draft. Never revive an older discarded one."""
    row = (
        SmartReplyPrediction.query.filter_by(complaint_id=complaint_id, actor_id=actor_id)
        .order_by(SmartReplyPrediction.created_at.desc(), SmartReplyPrediction.id.desc())
        .first()
    )
    if row and SmartReplyFeedback.query.filter_by(prediction_id=row.id).first():
        return None
    return row


def prediction_payload(row):
    if row is None:
        return None
    try:
        items = json.loads(row.alternative_replies_json or "[]")
    except (ValueError, TypeError):
        items = []
    alternatives = []
    for item in items if isinstance(items, list) else []:
        text = item.get("reply") if isinstance(item, dict) else item
        if isinstance(text, str) and text.strip():
            alternatives.append({"intent": row.predicted_intent, "reply": text.strip()})

    # Older saved drafts may contain internal warnings or unrelated alternatives.
    urgent = bool(row.urgent_human_review or row.predicted_intent == URGENT_INTENT)
    manual = bool(row.needs_manual_review or urgent)
    suggested = row.suggested_reply or ""
    if urgent:
        templates = REPLY_TEMPLATES[URGENT_INTENT]
        suggested = templates[0]
        alternatives = [{"intent": URGENT_INTENT, "reply": text} for text in templates[1:3]]
    elif manual:
        suggested, alternatives = "", []
    return {
        "id": row.id,
        "predicted_intent": row.predicted_intent,
        "confidence": row.confidence,
        "suggested_reply": suggested,
        "alternative_replies": alternatives,
        "model_name": row.model_name,
        "model_version": row.model_version,
        "needs_manual_review": manual,
        "urgent_human_review": urgent,
        "inference_time": row.inference_time,
        "created_at": row.created_at,
    }


def generate_for_complaint(complaint, actor):
    """Run the trained model and store the recommendation. Do not send a reply."""
    # Smart-reply inference pipeline returns a draft; it never sends or applies it automatically.
    result = recommend_smart_reply(complaint_text(complaint))
    if not result.get("model_available") and not result.get("urgent_human_review"):
        return {**result, "prediction_id": None}
    row = SmartReplyPrediction(
        complaint_id=complaint.id,
        actor_id=actor.id if actor is not None else None,
        predicted_intent=result.get("predicted_intent"),
        confidence=result.get("confidence"),
        suggested_reply=result.get("suggested_reply") or "",
        alternative_replies_json=json.dumps(result.get("alternative_replies") or []),
        model_name=result.get("model_name"),
        model_version=result.get("model_version"),
        needs_manual_review=bool(result.get("needs_manual_review")),
        urgent_human_review=bool(result.get("urgent_human_review")),
        inference_time=result.get("inference_time"),
    )
    db.session.add(row)
    db.session.commit()
    payload = dict(result)
    payload["prediction_id"] = row.id
    return payload


def _owned_prediction(complaint, actor, prediction_id):
    if not actor or not isinstance(prediction_id, (str, int)) or isinstance(prediction_id, bool):
        return None
    try:
        prediction_id = int(prediction_id)
    except ValueError:
        return None
    if not 0 < prediction_id < 2**63:
        return None
    return SmartReplyPrediction.query.filter_by(
        id=prediction_id, complaint_id=complaint.id, actor_id=actor.id
    ).with_for_update().first()


def _save_feedback(prediction, action, text=None):
    existing = SmartReplyFeedback.query.filter_by(prediction_id=prediction.id).first()
    if existing:
        return existing if existing.action == action else None
    row = SmartReplyFeedback(
        prediction_id=prediction.id,
        complaint_id=prediction.complaint_id,
        actor_id=prediction.actor_id,
        action=action,
        submitted_text=text,
    )
    db.session.add(row)
    return row


def discard_prediction(complaint, actor, data):
    """Only the real reply submission can record acceptance or editing."""
    if not hasattr(data, "get") or data.get("action") != "rejected":
        return None
    prediction = _owned_prediction(complaint, actor, data.get("prediction_id"))
    return _save_feedback(prediction, "rejected") if prediction else None


def feedback_from_submission(complaint, actor, form, submitted_text):
    """Run only when add_response appended a reply. Reject stale draft submissions."""
    text = (submitted_text or "").strip()
    if text.startswith("Manual review is required because the model confidence"):
        return False
    if form.get("smart_reply_feedback") not in {"accepted", "edited"}:
        return True  # Manually written reply, unrelated to any visible suggestion.
    prediction = _owned_prediction(complaint, actor, form.get("smart_reply_prediction_id"))
    if not prediction or SmartReplyFeedback.query.filter_by(prediction_id=prediction.id).first():
        return False
    payload = prediction_payload(prediction)
    if not payload["suggested_reply"]:
        return False
    drafts = {payload["suggested_reply"], *(item["reply"] for item in payload["alternative_replies"])}
    action = "accepted" if text in drafts else "edited"
    return _save_feedback(prediction, action, text) is not None


def smart_reply_summary() -> dict:
    predictions = SmartReplyPrediction.query.all()
    feedback = SmartReplyFeedback.query.all()
    counts = Counter(row.action for row in feedback)
    accepted = counts.get("accepted", 0)
    edited = counts.get("edited", 0)
    rejected = counts.get("rejected", 0)
    reviewed = accepted + edited + rejected
    confidences = [row.confidence for row in predictions if row.confidence is not None]
    intents = Counter(
        row.predicted_intent for row in predictions if row.predicted_intent
    )
    info = model_info()
    evaluation = info.get("evaluation") or {}
    test = evaluation.get("test") or {}
    return {
        "empty_usage": len(predictions) == 0,
        "empty_feedback": reviewed == 0,
        "total_recommendations": len(predictions),
        "accepted": accepted,
        "edited": edited,
        "rejected": rejected,
        "acceptance_rate": round(accepted / reviewed, 4) if reviewed else None,
        "average_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        ),
        "intent_counts": dict(intents),
        "feedback_chart": {
            "Accepted": accepted,
            "Edited": edited,
            "Rejected": rejected,
        },
        "model_available": info.get("available"),
        "model_name": info.get("model_name"),
        "model_version": info.get("model_version"),
        "accuracy": test.get("accuracy"),
        "precision": test.get("precision") or test.get("macro_precision"),
        "recall": test.get("recall") or test.get("macro_recall"),
        "f1": test.get("macro_f1"),
        "dataset_size": evaluation.get("dataset_size"),
        "evaluation": evaluation,
        "comparison_chart": _comparison_chart(evaluation),
        "confusion": (test.get("confusion_matrix") or {}),
    }


def _comparison_chart(evaluation: dict) -> dict:
    comparison = evaluation.get("algorithm_comparison") or {}
    labels = []
    accuracy = []
    macro_f1 = []
    names = {
        "naive_bayes": "Naive Bayes",
        "logistic_regression": "Logistic Regression",
        "linear_svm": "Linear SVM",
    }
    for key, label in names.items():
        row = (comparison.get(key) or {}).get("test") or {}
        if not row:
            continue
        labels.append(label)
        accuracy.append(row.get("accuracy") or 0)
        macro_f1.append(row.get("macro_f1") or 0)
    return {"labels": labels, "accuracy": accuracy, "macro_f1": macro_f1}
