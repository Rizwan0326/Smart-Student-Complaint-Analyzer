"""Persist multi-label category predictions without changing primary routing."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from datetime import datetime, timezone

from app.models import (
    Complaint,
    ComplaintCategoryPrediction,
    ComplaintCategoryReviewEvent,
    db,
)
from app.offices import department_for_category
from app.workflow import apply_category_correction
from ml.multilabel_detection import (
    MODEL_VERSION, detect_multiple_categories, model_info, official_categories,
)
from ml.prediction import CATEGORY_DEPARTMENT_MAP

logger = logging.getLogger(__name__)
_RUN_LOCK = threading.Lock()
_RUNNING = False
PRESERVED_STATUSES = {"confirmed", "rejected", "added"}


def _status_of(complaint: Complaint) -> str:
    return (complaint.multilabel_analysis_status or "not_analyzed").strip() or "not_analyzed"


def _original_payload(complaint: Complaint) -> dict:
    if not complaint.multilabel_original_json:
        return {}
    try:
        loaded = json.loads(complaint.multilabel_original_json)
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _current_rows(complaint):
    """Only the active model version contributes to review and reporting."""
    version = complaint.multilabel_model_version or MODEL_VERSION
    return [
        row for row in complaint.category_predictions
        if row.model_version == version
    ]


def _pending_disagreement(complaint, rows):
    # Legacy complaints used a different category taxonomy. Match the
    # detector's comparison rule instead of flagging every legacy name.
    if complaint.category not in CATEGORY_DEPARTMENT_MAP:
        return False
    return any(
        row.is_primary_prediction and row.category != complaint.category
        and row.review_status not in PRESERVED_STATUSES
        for row in rows
    )


def sync_multilabel_review(complaint, *, model_flag=False):
    """Update the stored totals in the same transaction as the decision."""
    rows = _current_rows(complaint)
    count = sum(row.review_status != "rejected" for row in rows)
    pending = any(row.review_status not in PRESERVED_STATUSES for row in rows)
    complaint.multilabel_detected_count = count
    complaint.multilabel_analysis_status = "analyzed" if count else "uncertain"
    # A single matching prediction needs no intervention. A partially reviewed
    # set stays in the queue until its last outstanding decision is made.
    requires_decision = model_flag or len(rows) > 1 or _pending_disagreement(complaint, rows)
    complaint.multilabel_needs_review = not rows or (pending and requires_decision)


def _new_prediction(complaint, category, version):
    row = ComplaintCategoryPrediction(category=category, model_version=version)
    complaint.category_predictions.append(row)
    return row


def apply_multilabel_result(complaint: Complaint, result: dict, preserve_reviews=True) -> None:
    """Publish one successful version without mutating older predictions."""
    status = result.get("analysis_status")
    if status not in {"analyzed", "uncertain"}:
        # A failed retry is not a prediction. Keep any previously published result.
        if _status_of(complaint) not in {"analyzed", "uncertain"}:
            complaint.multilabel_analysis_status = (
                "model_unavailable" if status == "model_unavailable" else "not_analyzed"
            )
            complaint.multilabel_needs_review = False
            complaint.multilabel_detected_count = 0
        return

    detected = list(dict.fromkeys(result.get("detected_categories") or []))
    if (status == "analyzed") != bool(detected) or any(
        category not in CATEGORY_DEPARTMENT_MAP for category in detected
    ):
        raise ValueError("Inconsistent multi-category prediction.")
    version = result.get("model_version") or MODEL_VERSION
    scores = result.get("category_scores") or {}
    thresholds = result.get("category_thresholds") or {}
    suggested = result.get("suggested_departments") or {}
    primary = result.get("primary_predicted_category")
    if not complaint.multilabel_original_json:
        complaint.multilabel_original_json = json.dumps({
            "detected_categories": detected,
            "primary_predicted_category": primary,
            "additional_categories": result.get("additional_categories") or [],
            "category_scores": scores,
            "category_thresholds": thresholds,
            "suggested_departments": suggested,
            "existing_primary_category": complaint.category,
            "existing_department": complaint.department,
            "analysis_status": status,
            "model_version": version,
            "needs_manual_review": bool(result.get("needs_manual_review")),
            "reason": result.get("reason") or "",
        })

    decisions = {
        row.category: (row.review_status, row.source)
        for row in _current_rows(complaint)
        if preserve_reviews and row.review_status in PRESERVED_STATUSES
    }
    existing = {
        row.category: row for row in complaint.category_predictions
        if row.model_version == version
    }
    # Carry the human decision across versions, never the old model's scores.
    for category in dict.fromkeys([*detected, *decisions]):
        row = existing.pop(category, None)
        if row is None:
            row = _new_prediction(complaint, category, version)
        row.review_status, row.source = decisions.get(category, ("pending", "model"))
        row.prediction_score = scores.get(category)
        row.selected_threshold = thresholds.get(category)
        row.suggested_department = suggested.get(category) or department_for_category(category)
        row.is_primary_prediction = category == primary
        row.updated_at = datetime.now(timezone.utc)
    for stale in existing.values():
        complaint.category_predictions.remove(stale)

    complaint.multilabel_model_version = version
    complaint.multilabel_analyzed_at = datetime.now(timezone.utc)
    sync_multilabel_review(complaint, model_flag=bool(result.get("needs_manual_review")))
    db.session.flush()


# MULTI-LABEL PIPELINE: infer additional categories and persist them without replacing the primary category.
def analyze_complaint_multilabel(complaint: Complaint, text: str = None, preserve_reviews=True) -> dict:
    source = text or f"{complaint.title or ''}. {complaint.description or ''}"
    result = detect_multiple_categories(source, existing_primary=complaint.category)
    apply_multilabel_result(complaint, result, preserve_reviews=preserve_reviews)
    return result


def multilabel_state(complaint):
    """Use the same active predictions for the list, charts, detail and API."""
    status = _status_of(complaint)
    rows = _current_rows(complaint)
    visible = [row for row in rows if row.review_status != "rejected"]
    if status in {"not_analyzed", "model_unavailable"}:
        scope = status
        visible = []
    elif status == "uncertain" or not visible:
        scope = "uncertain"
        visible = []
    else:
        scope = "single" if len(visible) == 1 else "multiple"
    return {"rows": rows, "visible": visible, "scope": scope, "status": status}


def student_multilabel_payload(complaint: Complaint) -> dict:
    """Student-safe categories. Administrator review decisions stay hidden."""
    state = multilabel_state(complaint)
    rows = state["visible"]
    applicable = [row.category for row in rows]
    return {
        "status": state["status"],
        "applicable_categories": applicable,
        "additional_categories": [name for name in applicable if name != complaint.category],
        "suggested_departments": {
            row.category: row.suggested_department or department_for_category(row.category)
            for row in rows
        },
        "primary_department": complaint.department,
        "detected_count": len(applicable),
        "multi_category": len(applicable) > 1,
    }


def admin_multilabel_payload(complaint: Complaint) -> dict:
    state = multilabel_state(complaint)
    rows = state["rows"]
    original = _original_payload(complaint)
    history = (
        ComplaintCategoryReviewEvent.query.filter_by(complaint_id=complaint.id)
        .order_by(ComplaintCategoryReviewEvent.created_at.desc())
        .all()
    )
    return {
        "status": state["status"],
        "model_version": complaint.multilabel_model_version,
        "analyzed_at": complaint.multilabel_analyzed_at,
        "needs_review": bool(complaint.multilabel_needs_review),
        "detected_count": len(state["visible"]),
        "rows": rows,
        "history": history,
        "original": original,
        "primary_category": complaint.category,
        "primary_department": complaint.department,
        "disagreement": _pending_disagreement(complaint, rows),
        "scores": {row.category: row.prediction_score for row in rows},
        "thresholds": {row.category: row.selected_threshold for row in rows},
    }


def review_category(complaint, action, category=None, actor_id=None, note=None, new_primary=None):
    """Save one review, its effective state and its audit event atomically."""
    action = (action or "").strip()
    category = (category or "").strip() or None
    previous_primary = complaint.category
    previous_status = None
    if action == "restore_original":
        original = _original_payload(complaint)
        if not original:
            return False, "No original multi-label prediction is stored."
        restored_primary = original.get("existing_primary_category") or previous_primary
        if restored_primary in CATEGORY_DEPARTMENT_MAP:
            apply_category_correction(complaint, restored_primary, original.get("existing_department"))
        apply_multilabel_result(complaint, original, preserve_reviews=False)
        category = None
        new_status = "pending"
        message = "The original multi-label prediction was restored."
    else:
        if action not in {"change_primary", "add_missing", "confirm", "reject"}:
            return False, "Choose a valid category review action."
        if action == "change_primary":
            category = (new_primary or category or "").strip()
        if category not in CATEGORY_DEPARTMENT_MAP:
            return False, "Choose one of the official categories."

        row = next((r for r in _current_rows(complaint) if r.category == category), None)
        if row is None and action in {"confirm", "reject"}:
            return False, "That category is not currently suggested."
        previous_status = row.review_status if row else None
        if row is None:
            version = complaint.multilabel_model_version or model_info().get("model_version") or MODEL_VERSION
            complaint.multilabel_model_version = version
            row = _new_prediction(complaint, category, version)
            row.source = "admin"
            row.suggested_department = department_for_category(category)
        message = "The category review decision was saved."
        if action == "change_primary":
            apply_category_correction(complaint, category, None)
            message = f"Primary category is now {complaint.category}."
        if action == "add_missing":
            row.source = "admin"
            new_status = "added"
        elif action == "reject":
            new_status = "rejected"
        else:
            new_status = "confirmed"
        row.review_status = new_status
        row.updated_at = datetime.now(timezone.utc)
        sync_multilabel_review(complaint)

    db.session.add(
        ComplaintCategoryReviewEvent(
            complaint_id=complaint.id,
            actor_id=actor_id,
            action=action,
            category=category,
            previous_status=previous_status,
            new_status=new_status,
            previous_primary=previous_primary,
            new_primary=complaint.category,
            note=(note or "").strip() or None,
        )
    )
    db.session.commit()
    return True, message


def multilabel_complaints():
    return Complaint.query.options(db.selectinload(Complaint.category_predictions)).all()


def multilabel_summary(complaints=None) -> dict:
    if complaints is None:
        complaints = multilabel_complaints()
    scopes = Counter()
    review = 0
    count = 0
    for complaint in complaints:
        state = multilabel_state(complaint)
        scopes[state["scope"]] += 1
        count += len(state["visible"])
        if state["scope"] not in {"not_analyzed", "model_unavailable"}:
            review += bool(complaint.multilabel_needs_review)
    analyzed = scopes["single"] + scopes["multiple"] + scopes["uncertain"]
    return {
        "analyzed": analyzed,
        "awaiting": scopes["not_analyzed"],
        "unavailable": scopes["model_unavailable"],
        "single": scopes["single"],
        "multi": scopes["multiple"],
        "uncertain": scopes["uncertain"],
        "review": review,
        "average_categories": round(count / analyzed, 2) if analyzed else 0.0,
        "empty": analyzed == 0,
    }


def _month_key(value):
    if value is None:
        return None
    return value.strftime("%Y-%m")


def multilabel_chart_data(complaints=None) -> dict:
    if complaints is None:
        complaints = multilabel_complaints()
    scope_labels = {
        "single": "Single category", "multiple": "Multiple categories", "uncertain": "Uncertain"
    }
    single_multi = dict.fromkeys(scope_labels.values(), 0)
    frequency = {name: 0 for name in official_categories()}
    combinations = {}
    cooccurrence = {
        left: {right: 0 for right in official_categories()} for left in official_categories()
    }
    monthly = {}
    score_buckets = {
        "0.00-0.19": 0,
        "0.20-0.39": 0,
        "0.40-0.59": 0,
        "0.60-0.79": 0,
        "0.80-1.00": 0,
    }
    months = set()
    for complaint in complaints:
        state = multilabel_state(complaint)
        scope = state["scope"]
        if scope not in scope_labels:
            continue
        labels = [row.category for row in state["visible"] if row.category in frequency]
        single_multi[scope_labels[scope]] += 1
        for label in labels:
            frequency[label] += 1
        if labels:
            key = " + ".join(sorted(labels))
            combinations[key] = combinations.get(key, 0) + 1
        for left in labels:
            for right in labels:
                cooccurrence[left][right] += 1
        month = _month_key(complaint.created_at)
        if month:
            months.add(month)
            monthly.setdefault(month, dict.fromkeys(scope_labels, 0))
            monthly[month][scope] += 1
        for row in state["visible"]:
            if row.prediction_score is None:
                continue
            score = float(row.prediction_score)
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
    top_combinations = dict(
        sorted(combinations.items(), key=lambda item: item[1], reverse=True)[:8]
    )
    month_labels = sorted(months)
    evaluation = model_info().get("evaluation") or {}
    per_label = ((evaluation.get("test") or {}).get("per_label") or {})
    metrics_chart = {
        "labels": official_categories(),
        "precision": [((per_label.get(name) or {}).get("precision") or 0) for name in official_categories()],
        "recall": [((per_label.get(name) or {}).get("recall") or 0) for name in official_categories()],
        "f1": [((per_label.get(name) or {}).get("f1") or 0) for name in official_categories()],
    }
    return {
        "single_multi": single_multi,
        "frequency": frequency,
        "combinations": top_combinations,
        "cooccurrence": cooccurrence,
        "monthly": {
            "enough_history": len(month_labels) >= 2,
            "labels": month_labels,
            "series": {
                name: [monthly[month][scope] for month in month_labels]
                for scope, name in scope_labels.items()
            },
        },
        "scores": score_buckets,
        "metrics": metrics_chart,
    }


def running_multilabel_batch() -> bool:
    return _RUNNING


def analyze_existing_complaints(
    missing_only=True, reanalyze_version=False, dry_run=False, batch_size=16
):
    """Analyze stored complaints. Confirmed administrator categories stay in place."""
    global _RUNNING
    if not _RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "Multi-label analysis is already in progress."}
    _RUNNING = True
    processed = 0
    skipped = 0
    failed = 0
    try:
        info = model_info()
        rows = Complaint.query.order_by(Complaint.id).all()
        pending = []
        current_version = info.get("model_version")
        for complaint in rows:
            status = _status_of(complaint)
            # Older submissions could commit "analyzed" before the second
            # transaction failed. Retry these without revisiting manual entries.
            incomplete = (
                status in {"analyzed", "uncertain"}
                and complaint.multilabel_analyzed_at is None
                and not complaint.multilabel_original_json
                and not _current_rows(complaint)
            )
            version_changed = (
                reanalyze_version
                and complaint.multilabel_model_version
                and complaint.multilabel_model_version != current_version
            )
            if (
                missing_only
                and status not in {"not_analyzed", "model_unavailable"}
                and not incomplete
                and not version_changed
            ):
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
            return {
                "ok": False,
                "error": "Multi-label model unavailable. No previous results were changed.",
            }
        batch_size = max(1, batch_size)
        for index in range(0, len(pending), batch_size):
            batch = pending[index : index + batch_size]
            for complaint in batch:
                complaint_id = complaint.id
                try:
                    # A flush failure rolls back just this complaint, including
                    # status and timestamp, without poisoning the next write.
                    with db.session.begin_nested():
                        result = analyze_complaint_multilabel(complaint, preserve_reviews=True)
                    if result.get("analysis_status") in {"analyzed", "uncertain"}:
                        processed += 1
                    else:
                        failed += 1
                except Exception:
                    logger.exception("Multi-label analysis failed for complaint %s", complaint_id)
                    failed += 1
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
        logger.exception("Multi-label batch failed")
        return {"ok": False, "error": str(exc)}
    finally:
        _RUNNING = False
        _RUN_LOCK.release()
