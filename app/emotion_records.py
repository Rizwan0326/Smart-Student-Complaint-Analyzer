"""Persist emotion analysis without changing category, priority, or status."""

import json
import logging
import threading
from datetime import datetime, timezone

from app.models import Complaint, db
from ml.emotion_detection import analyze_emotions, analyze_emotions_batch, model_info

logger = logging.getLogger(__name__)
_RUN_LOCK = threading.Lock()
_RUNNING = False


def apply_emotion_result(complaint: Complaint, result: dict) -> None:
    """Save model output. Original AI values stay in the original columns."""
    complaint.primary_emotion = result.get("primary_emotion")
    complaint.emotion_score = result.get("primary_score")
    try:
        complaint.emotion_scores_json = json.dumps(
            {
                "all_scores": result.get("all_scores") or {},
                "secondary_emotions": result.get("secondary_emotions") or [],
                "language_status": result.get("language_status"),
                "uncertainty": result.get("uncertainty"),
                "reason": result.get("reason") or "",
                "inference_time": result.get("inference_time"),
            }
        )
    except TypeError:
        complaint.emotion_scores_json = None
    complaint.emotion_analysis_status = result.get("analysis_status") or "not_analyzed"
    complaint.emotion_model_name = result.get("model_name")
    complaint.emotion_model_version = result.get("model_version")
    complaint.emotion_analyzed_at = datetime.now(timezone.utc)
    complaint.emotion_needs_review = bool(result.get("needs_review"))
    if (complaint.emotion_analysis_status not in {"model_unavailable", "not_analyzed"}
            and not complaint.emotion_original_primary and not complaint.emotion_original_scores_json):
        complaint.emotion_original_primary = complaint.primary_emotion
        complaint.emotion_original_score = complaint.emotion_score
        complaint.emotion_original_scores_json = complaint.emotion_scores_json
        complaint.emotion_original_status = complaint.emotion_analysis_status


# EMOTION PIPELINE: run emotion inference and apply the result to the complaint record.
def analyze_complaint_emotions(complaint: Complaint, text: str = None) -> dict:
    source = text or f"{complaint.title or ''}. {complaint.description or ''}"
    result = analyze_emotions(source)
    apply_emotion_result(complaint, result)
    return result


def emotion_payload(complaint: Complaint) -> dict:
    data = {}
    if complaint.emotion_scores_json:
        try:
            loaded = json.loads(complaint.emotion_scores_json)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    return {
        "primary_emotion": complaint.primary_emotion,
        "emotion_score": complaint.emotion_score,
        "secondary_emotions": data.get("secondary_emotions") or [],
        "all_scores": data.get("all_scores") or {},
        "status": complaint.emotion_analysis_status or "not_analyzed",
        "model_name": complaint.emotion_model_name,
        "model_version": complaint.emotion_model_version,
        "analyzed_at": complaint.emotion_analyzed_at,
        "needs_review": bool(complaint.emotion_needs_review),
        "language_status": data.get("language_status"),
        "uncertainty": data.get("uncertainty"),
        "reason": data.get("reason") or "",
        "original_primary": complaint.emotion_original_primary,
        "original_status": complaint.emotion_original_status,
    }


def _status_of(complaint: Complaint) -> str:
    return (complaint.emotion_analysis_status or "not_analyzed").strip() or "not_analyzed"


def emotion_summary() -> dict:
    complaints = Complaint.query.all()
    analyzed = [r for r in complaints if _status_of(r) in {"neutral", "analyzed", "uncertain"}]
    unsupported = sum(_status_of(r) == "unsupported_language" for r in complaints)
    unavailable = sum(_status_of(r) == "model_unavailable" for r in complaints)
    awaiting = sum(_status_of(r) == "not_analyzed" for r in complaints)
    counts = {}
    multi = 0
    uncertain = 0
    neutral = 0
    for row in analyzed:
        status = _status_of(row)
        if status == "uncertain":
            uncertain += 1
        if status == "neutral" or (row.primary_emotion or "").lower() == "neutral":
            neutral += 1
        payload = emotion_payload(row)
        labels = []
        if row.primary_emotion:
            labels.append(row.primary_emotion)
        for item in payload["secondary_emotions"]:
            label = item.get("label") if isinstance(item, dict) else item
            if label and label not in labels:
                labels.append(label)
        if len(labels) > 1:
            multi += 1
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
    most = max(counts, key=counts.get) if counts else None
    return {
        "analyzed": len(analyzed),
        "awaiting": awaiting,
        "unsupported": unsupported,
        "unavailable": unavailable,
        "most_frequent": most,
        "neutral": neutral,
        "multi": multi,
        "uncertain": uncertain,
        "empty": len(analyzed) == 0,
        "counts": counts,
    }


def _month_key(value):
    if value is None:
        return None
    return value.strftime("%Y-%m")


def emotion_chart_data() -> dict:
    complaints = Complaint.query.all()
    analyzed = [
        row
        for row in complaints
        if _status_of(row) in {"analyzed", "neutral"} and row.primary_emotion
    ]
    primary = {}
    frequency = {}
    monthly = {}
    by_department = {}
    by_category = {}
    sentiment_vs = {}
    score_buckets = {"0.00-0.19": 0, "0.20-0.39": 0, "0.40-0.59": 0, "0.60-0.79": 0, "0.80-1.00": 0}
    months = set()
    for row in analyzed:
        payload = emotion_payload(row)
        label = row.primary_emotion or _status_of(row)
        primary[label] = primary.get(label, 0) + 1
        labels = []
        if row.primary_emotion:
            labels.append(row.primary_emotion)
        for item in payload["secondary_emotions"]:
            extra = item.get("label") if isinstance(item, dict) else item
            if extra and extra not in labels:
                labels.append(extra)
        for item in labels:
            frequency[item] = frequency.get(item, 0) + 1
        month = _month_key(row.created_at)
        if month:
            months.add(month)
            monthly.setdefault(month, {})
            monthly[month][label] = monthly[month].get(label, 0) + 1
        by_department.setdefault(row.department, {})
        by_department[row.department][label] = by_department[row.department].get(label, 0) + 1
        by_category.setdefault(row.category, {})
        by_category[row.category][label] = by_category[row.category].get(label, 0) + 1
        sentiment_vs.setdefault(row.sentiment or "Neutral", {})
        sentiment_vs[row.sentiment or "Neutral"][label] = (
            sentiment_vs[row.sentiment or "Neutral"].get(label, 0) + 1
        )
        if row.emotion_score is not None:
            score = float(row.emotion_score)
            if score < 0.20:
                score_buckets["0.00-0.19"] += 1
            elif score < 0.40:
                score_buckets["0.20-0.39"] += 1
            elif score < 0.60:
                score_buckets["0.40-0.59"] += 1
            elif score < 0.80:
                score_buckets["0.60-0.79"] += 1
            else:
                score_buckets["0.80-1.00"] += 1
    month_labels = sorted(months)
    trend_emotions = sorted({label for values in monthly.values() for label in values})
    return {
        "primary": primary,
        "frequency": frequency,
        "monthly": {
            "enough_history": len(month_labels) >= 2,
            "labels": month_labels,
            "series": {
                emotion: [monthly.get(month, {}).get(emotion, 0) for month in month_labels]
                for emotion in trend_emotions
            },
        },
        "department": by_department,
        "category": by_category,
        "sentiment_vs": sentiment_vs,
        "scores": score_buckets,
    }


def running_emotion_batch() -> bool:
    return _RUNNING


def analyze_existing_complaints(missing_only=True, reanalyze_version=False, dry_run=False, batch_size=8):
    """Analyze stored complaints. Dry-run does not write results."""
    global _RUNNING
    if not _RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "Emotion analysis is already in progress."}
    _RUNNING = True
    processed = 0
    skipped = 0
    failed = 0
    try:
        info = model_info()
        query = Complaint.query.order_by(Complaint.id)
        rows = query.all()
        pending = []
        current_version = info.get("model_version")
        for complaint in rows:
            status = _status_of(complaint)
            version_changed = (
                reanalyze_version
                and complaint.emotion_model_version
                and complaint.emotion_model_version != current_version
            )
            if missing_only and status not in {"not_analyzed", "model_unavailable"} and not version_changed:
                skipped += 1
                continue
            pending.append(complaint)
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "pending": len(pending),
                "skipped": skipped,
                "model_available": info.get("available"),
            }
        if pending and not info["available"]:
            return {"ok": False, "error": "Emotion model unavailable. No previous results were changed."}
        batch_size = max(1, batch_size)
        for index in range(0, len(pending), batch_size):
            batch = pending[index : index + batch_size]
            texts = [f"{r.title or ''}. {r.description or ''}" for r in batch]
            results = analyze_emotions_batch(texts)
            for complaint, result in zip(batch, results, strict=True):
                if result["analysis_status"] == "model_unavailable":
                    failed += 1
                    continue
                apply_emotion_result(complaint, result)
                processed += 1
            db.session.commit()
        return {
            "ok": True,
            "dry_run": False,
            "processed": processed,
            "skipped": skipped,
            "failed": failed,
            "model_available": info.get("available"),
        }
    except Exception as exc:
        db.session.rollback()
        logger.exception("Emotion batch failed")
        return {"ok": False, "error": str(exc)}
    finally:
        _RUNNING = False
        _RUN_LOCK.release()
