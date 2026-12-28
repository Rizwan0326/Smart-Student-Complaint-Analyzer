"""Save AI fields and duplicate suggestions without blocking the complaint itself."""

import json
import logging
from datetime import datetime, timezone

from app.models import db, Complaint, ComplaintDuplicate, DuplicateReviewEvent
from ml.explain import MODEL_VERSION
from ml.similarity import embedding_for_text, find_similar

logger = logging.getLogger(__name__)


def persist_pending_ner(complaint: Complaint) -> None:
    """Save NER results after a complaint is stored. Failure must not undo submission."""
    from app.ner_records import persist_complaint_entities

    persist_complaint_entities(complaint)


def apply_analysis(complaint: Complaint, analysis: dict) -> None:
    """Copy pipeline output onto a complaint. Missing optional pieces stay empty."""
    complaint.category = analysis.get("category") or complaint.category or "Other"
    complaint.sentiment = analysis.get("sentiment") or "Neutral"
    complaint.sentiment_score = analysis.get("sentiment_score") or 0.0
    complaint.priority = analysis.get("priority") or "Low"
    complaint.department = analysis.get("department") or "Administrative Office"
    if "confidence" in analysis and analysis["confidence"] is None:
        complaint.confidence_missing = True
        if complaint.confidence is None:
            complaint.confidence = 0.0
    elif "confidence" in analysis:
        complaint.confidence_missing = False
        complaint.confidence = analysis["confidence"]
    complaint.set_keywords(analysis.get("keywords") or [])
    complaint.ai_summary = analysis.get("summary") or None
    explanation = analysis.get("explanation") or {}
    if analysis.get("priority_reason") and "priority_reason" not in explanation:
        explanation = dict(explanation)
        explanation["priority_reason"] = analysis["priority_reason"]
    try:
        complaint.ai_explanation = json.dumps(explanation) if explanation else None
    except TypeError:
        complaint.ai_explanation = None
    complaint.ai_model_version = explanation.get("model_version") or MODEL_VERSION
    complaint.predicted_at = datetime.now(timezone.utc)
    spam = analysis.get("spam") or {}
    label = spam.get("label") or "not_analyzed"
    complaint.spam_label = label
    complaint.spam_confidence = spam.get("confidence")
    complaint.spam_reason = spam.get("reason")
    complaint.needs_spam_review = bool(spam.get("needs_review"))
    complaint.spam_model_version = spam.get("model_version")
    if not complaint.spam_original_label:
        complaint.spam_original_label = label
        complaint.spam_original_confidence = spam.get("confidence")
    emotion = analysis.get("emotion")
    if emotion:
        from app.emotion_records import apply_emotion_result

        apply_emotion_result(complaint, emotion)
    multilabel = analysis.get("multilabel")
    if multilabel:
        # The submission commits first. Publish its analysis status only in the
        # same transaction as the prediction rows so a failed save is retryable.
        complaint._pending_multilabel = multilabel


def persist_pending_multilabel(complaint: Complaint, analysis: dict = None) -> None:
    """Write category rows after the complaint has an id. Primary routing stays unchanged."""
    result = None
    if analysis:
        result = analysis.get("multilabel")
    if result is None:
        result = getattr(complaint, "_pending_multilabel", None)
    if not result or not complaint.id:
        return
    complaint_id = complaint.id
    try:
        from app.multilabel_records import apply_multilabel_result

        apply_multilabel_result(complaint, result, preserve_reviews=True)
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception("Multi-label persistence failed for complaint %s", complaint_id)


def related_suggestions(complaint_id: int) -> list:
    """Suggestions that mention this complaint, from either stored direction.

    A pair stored as both A→B and B→A is returned once, keeping the higher score.
    This reads stored rows and does not recalculate similarity.
    """
    outgoing = ComplaintDuplicate.query.filter_by(complaint_id=complaint_id).all()
    incoming = ComplaintDuplicate.query.filter_by(
        related_complaint_id=complaint_id
    ).all()
    chosen = {}
    for row in outgoing + incoming:
        if row.complaint_id == complaint_id:
            other = row.related
            other_id = row.related_complaint_id
        else:
            other = row.complaint
            other_id = row.complaint_id
        if other_id == complaint_id:
            continue
        pair = (min(complaint_id, other_id), max(complaint_id, other_id))
        current = chosen.get(pair)
        if current is not None and row.similarity <= current["similarity"]:
            continue
        chosen[pair] = {
            "id": other_id,
            "title": other.title if other else None,
            "category": other.category if other else None,
            "department": other.department if other else None,
            "status": other.status if other else None,
            "similarity": row.similarity,
            "detection_method": row.detection_method or "stored",
            "model_version": row.model_version,
            "review_status": row.review_status or "pending",
            "suggestion_id": row.id,
        }
    return sorted(chosen.values(), key=lambda item: item["similarity"], reverse=True)


def record_duplicate_suggestions(complaint: Complaint, source_text: str) -> list:
    """Store similar complaints for admin review. Never merges or deletes rows."""
    try:
        others = Complaint.query.filter(Complaint.id != complaint.id).all()
        # SEMANTIC-SIMILARITY PIPELINE: embed the new complaint and rank it against existing complaints.
        embedding_for_text(source_text, complaint_id=complaint.id)
        candidates = [
            {
                "id": other.id,
                "title": other.title,
                "status": other.status,
                "category": other.category,
                "department": other.department,
                "text": f"{other.title}. {other.description}",
            }
            for other in others
        ]
        matches = find_similar(source_text, candidates)
        saved = []
        for match in matches:
            if match["id"] == complaint.id:
                continue
            exists = ComplaintDuplicate.query.filter(
                db.or_(
                    db.and_(
                        ComplaintDuplicate.complaint_id == complaint.id,
                        ComplaintDuplicate.related_complaint_id == match["id"],
                    ),
                    db.and_(
                        ComplaintDuplicate.complaint_id == match["id"],
                        ComplaintDuplicate.related_complaint_id == complaint.id,
                    ),
                )
            ).first()
            if exists:
                exists.similarity = match["similarity"]
                exists.detection_method = match.get("detection_method")
                exists.model_version = match.get("model_version")
                if not exists.review_status:
                    exists.review_status = "pending"
                saved.append(match)
                continue
            db.session.add(
                ComplaintDuplicate(
                    complaint_id=complaint.id,
                    related_complaint_id=match["id"],
                    similarity=match["similarity"],
                    detection_method=match.get("detection_method"),
                    model_version=match.get("model_version"),
                    review_status="pending",
                )
            )
            saved.append(match)
        db.session.commit()
        return saved
    except Exception:
        logger.exception("Duplicate detection failed for complaint %s", complaint.id)
        db.session.rollback()
        return []


def review_duplicate_pair(complaint_id, related_id, action, actor_id=None, note=None):
    """Store an administrator duplicate decision. Complaints stay unchanged."""
    status_map = {
        "confirm": "confirmed",
        "not_duplicate": "dismissed",
        "keep_review": "pending",
    }
    if action not in status_map:
        return False
    row = ComplaintDuplicate.query.filter(
        db.or_(
            db.and_(
                ComplaintDuplicate.complaint_id == complaint_id,
                ComplaintDuplicate.related_complaint_id == related_id,
            ),
            db.and_(
                ComplaintDuplicate.complaint_id == related_id,
                ComplaintDuplicate.related_complaint_id == complaint_id,
            ),
        )
    ).first()
    if row is None:
        return False
    previous = row.review_status or "pending"
    row.review_status = status_map[action]
    db.session.add(
        DuplicateReviewEvent(
            complaint_id=complaint_id,
            related_complaint_id=related_id,
            actor_id=actor_id,
            action=action,
            previous_status=previous,
            new_status=row.review_status,
            note=(note or "").strip() or None,
        )
    )
    db.session.commit()
    return True
