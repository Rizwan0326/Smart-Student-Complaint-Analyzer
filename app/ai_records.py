"""Save AI fields and duplicate suggestions without blocking the complaint itself."""

import json
import logging
from datetime import datetime, timezone

from app.models import db, Complaint, ComplaintDuplicate
from ml.explain import MODEL_VERSION
from ml.similarity import find_similar

logger = logging.getLogger(__name__)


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
            "similarity": row.similarity,
        }
    return sorted(chosen.values(), key=lambda item: item["similarity"], reverse=True)


def record_duplicate_suggestions(complaint: Complaint, source_text: str) -> list:
    """Store similar complaints for admin review. Never merges or deletes rows."""
    try:
        others = Complaint.query.filter(Complaint.id != complaint.id).all()
        candidates = [
            {
                "id": other.id,
                "title": other.title,
                "status": other.status,
                "category": other.category,
                "text": f"{other.title}. {other.description}",
            }
            for other in others
        ]
        matches = find_similar(source_text, candidates)
        saved = []
        for match in matches:
            exists = ComplaintDuplicate.query.filter_by(
                complaint_id=complaint.id,
                related_complaint_id=match["id"],
            ).first()
            if exists:
                exists.similarity = match["similarity"]
                saved.append(match)
                continue
            db.session.add(
                ComplaintDuplicate(
                    complaint_id=complaint.id,
                    related_complaint_id=match["id"],
                    similarity=match["similarity"],
                )
            )
            saved.append(match)
        db.session.commit()
        return saved
    except Exception:
        logger.exception("Duplicate detection failed for complaint %s", complaint.id)
        db.session.rollback()
        return []
