"""Save and review named entities without changing complaint routing."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from sqlalchemy.exc import SQLAlchemyError

from app.models import Complaint, ComplaintEntity, NerReviewEvent, db
from ml.ner_detection import REVIEW_THRESHOLD, extract_entities, model_info
from ml.ner_features import ENTITY_LABELS

logger = logging.getLogger(__name__)
LOCATION_SUFFIX = re.compile(r"\n\n\[Location/Unit: (.*)\]\s*$", re.S)

_BATCH = {"running": False}


def complaint_fields(complaint: Complaint) -> dict:
    description = complaint.description or ""
    location = ""
    match = LOCATION_SUFFIX.search(description)
    if match:
        location = match.group(1)
        description = description[: match.start()]
    return {
        "title": complaint.title or "",
        "description": description,
        "location": location,
    }


def _sync_state(complaint):
    """Summarize the active results after merging model output and human decisions."""
    active = visible_entities(complaint)
    needs_review = any(
        row.review_status == "pending"
        and (row.confidence is None or row.confidence < REVIEW_THRESHOLD)
        for row in active
    )
    complaint.ner_entity_count = len(active)
    complaint.ner_needs_review = needs_review
    complaint.ner_analysis_status = "analyzed" if active else "no_entities"
    if needs_review:
        complaint.ner_analysis_status = "needs_review"


def _original_fields(complaint):
    # Only cross-field corrections need extra metadata in the source snapshot.
    snapshot = json.loads(complaint.ner_source_json or "{}")
    return snapshot.get("_original_fields", {})


def _original_field(row, fields, origins):
    saved = origins.get(str(row.id))
    if saved:
        return saved
    # Recover a pre-fix correction only when its original text identifies the field.
    candidates = [
        field for field, text in fields.items()
        if text[row.original_start:row.original_end] == row.original_text
    ]
    if row.source_field in candidates or len(candidates) != 1:
        return row.source_field
    return candidates[0]


def _overlaps(span, other):
    return span[0] == other[0] and span[1] < other[2] and other[1] < span[2]


def _merge_predictions(complaint, fields, extracted, version):
    """Update matching predictions in place. Never detach an audit event."""
    origins = _original_fields(complaint)
    previous = ComplaintEntity.query.filter_by(complaint_id=complaint.id).all()
    audited = {
        entity_id for (entity_id,) in db.session.query(NerReviewEvent.entity_id)
        .filter_by(complaint_id=complaint.id).distinct()
    }
    pending = {}
    protected = []
    for row in previous:
        span = (row.source_field, row.start_pos, row.end_pos)
        if row.review_status == "pending":
            key = (*span, row.entity_label, row.entity_text)
            pending[key] = row
            continue
        protected.append(span)
        if row.original_text is not None:
            # A correction can move a span. Do not rediscover the old position.
            protected.append((_original_field(row, fields, origins), row.original_start, row.original_end))

    now = datetime.now(timezone.utc)
    retained = set()
    for entity in extracted:
        field, start, end = entity["source_field"], entity["start"], entity["end"]
        span = (field, start, end)
        if any(_overlaps(span, other) for other in protected):
            continue
        row = pending.get((*span, entity["label"], entity["text"]))
        if row is None:
            row = ComplaintEntity(
                complaint_id=complaint.id, source_field=field, review_status="pending",
                start_pos=start, end_pos=end, original_start=start, original_end=end,
                entity_text=entity["text"], original_text=entity["text"],
                entity_label=entity["label"], original_label=entity["label"],
            )
            db.session.add(row)
        else:
            retained.add(row.id)
        row.is_active = True
        row.confidence = entity.get("confidence")
        row.model_version = version
        row.predicted_at = now

    for row in previous:
        if row.review_status != "pending" or row.id in retained:
            continue
        if row.id in audited:
            # Restored predictions can have review history even while pending.
            row.is_active = False
        else:
            db.session.delete(row)

    snapshot = dict(fields)
    if origins:
        snapshot["_original_fields"] = origins
    complaint.ner_source_json = json.dumps(snapshot)
    complaint.ner_model_version = version
    complaint.ner_analyzed_at = now
    db.session.flush()
    _sync_state(complaint)


# NER PERSISTENCE PIPELINE: extract entities per complaint field, preserve reviews, and save results.
def analyze_complaint_entities(complaint: Complaint, preserve_reviews=True) -> dict:
    """Compute all fields before writing.

    The legacy preserve_reviews argument is accepted for compatibility.
    Audit-linked decisions are always retained, including on a submission retry.
    """
    complaint_id = complaint.id
    had_success = complaint.ner_analysis_status in {"analyzed", "no_entities", "needs_review"}
    try:
        fields = complaint_fields(complaint)
        extracted = []
        version = None
        for field_name, text in fields.items():
            if not text.strip():
                continue
            result = extract_entities(text)
            if not result.get("model_available") or not isinstance(result.get("entities"), list):
                raise RuntimeError("NER inference unavailable.")
            version = result.get("model_version") or version
            last_end = 0
            for entity in result["entities"]:
                start, end = entity["start"], entity["end"]
                if (not _valid_offsets(text, start, end, entity["label"])
                        or start < last_end or text[start:end] != entity["text"]):
                    raise ValueError("Invalid NER prediction.")
                last_end = end
                extracted.append({**entity, "source_field": field_name})
        _merge_predictions(complaint, fields, extracted, version)
        response = {"ok": True, "status": complaint.ner_analysis_status, "count": complaint.ner_entity_count}
        db.session.commit()
        return response
    except Exception as error:
        db.session.rollback()
        logger.warning("NER analysis failed for complaint %s (%s)", complaint_id, type(error).__name__)
        if not had_success:
            try:
                complaint.ner_analysis_status = "model_unavailable"
                complaint.ner_needs_review = True
                db.session.commit()
            except Exception:
                db.session.rollback()
                logger.warning("Could not save NER retry status for complaint %s", complaint_id)
        return {"ok": False, "error": "NER analysis failed. Please retry.", "preserved": had_success}


def persist_complaint_entities(complaint: Complaint) -> None:
    """Run after submission. Failure must not undo the complaint itself."""
    if not complaint or not complaint.id:
        return
    try:
        analyze_complaint_entities(complaint)
    except Exception:
        logger.exception("NER persistence failed for complaint %s", complaint.id)


def visible_entities(complaint: Complaint, include_rejected=False):
    query = ComplaintEntity.query.filter_by(complaint_id=complaint.id)
    active = db.and_(ComplaintEntity.is_active.is_(True), ComplaintEntity.review_status != "rejected")
    if include_rejected:
        active = db.or_(active, ComplaintEntity.review_status == "rejected")
    return query.filter(active).order_by(ComplaintEntity.id).all()


def entity_payload(complaint: Complaint, include_rejected=False) -> dict:
    fields = complaint_fields(complaint)
    rows = visible_entities(complaint, include_rejected=include_rejected)
    grouped = {label: [] for label in ENTITY_LABELS}
    entities = []
    field_entities = {name: [] for name in fields}
    for row in rows:
        item = {
            "id": row.id,
            "text": row.entity_text,
            "label": row.entity_label,
            "start": row.start_pos,
            "end": row.end_pos,
            "source_field": row.source_field,
            "confidence": row.confidence,
            "review_status": row.review_status,
            "model_version": row.model_version,
        }
        entities.append(item)
        if row.entity_label in grouped and row.review_status != "rejected" and row.is_active:
            grouped[row.entity_label].append(row.entity_text)
            field_entities.setdefault(row.source_field, []).append(item)
    history = (
        NerReviewEvent.query.filter_by(complaint_id=complaint.id)
        .order_by(NerReviewEvent.created_at.desc())
        .all()
    ) if include_rejected else []
    return {
        "status": complaint.ner_analysis_status or "not_analyzed",
        "model_version": complaint.ner_model_version,
        "needs_review": bool(complaint.ner_needs_review),
        "entity_count": len([row for row in rows if row.review_status != "rejected"]),
        "entities": entities,
        "grouped_entities": grouped,
        "fields": fields,
        "field_entities": field_entities,
        "history": [
            {
                "action": event.action,
                "previous_label": event.previous_label,
                "new_label": event.new_label,
                "previous_text": event.previous_text,
                "new_text": event.new_text,
                "created_at": event.created_at,
            }
            for event in history
        ],
        "confidence_note": model_info().get("confidence_note"),
    }


def _valid_offsets(text, start, end, label):
    if label not in ENTITY_LABELS:
        return False
    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError, OverflowError):
        return False
    return (0 <= start < end <= len(text) and end - start <= 200
            and bool(text[start:end].strip()))


def review_entity(complaint, actor, action, form) -> tuple[bool, str]:
    if action not in {"add", "correct", "confirm", "reject", "restore"}:
        return False, "Choose a valid entity action."
    fields = complaint_fields(complaint)
    row = None
    if action != "add":
        try:
            entity_id = int(form.get("entity_id"))
        except (TypeError, ValueError, OverflowError):
            return False, "That entity was not found."
        if 0 < entity_id <= 2**63 - 1:
            row = db.session.get(ComplaintEntity, entity_id)
        if (row is None or row.complaint_id != complaint.id
                or (not row.is_active and row.review_status != "rejected")):
            return False, "That entity was not found."

    previous_label = row.entity_label if row else None
    previous_text = row.entity_text if row else None
    field = row.source_field if row else "description"
    if action in {"add", "correct"}:
        field = (form.get("source_field") or field).strip()
        label = (form.get("label") or "").strip()
        start, end = form.get("start"), form.get("end")
    elif action == "restore":
        if row.original_text is None:
            return False, "This entity has no original prediction to restore."
        field = _original_field(row, fields, _original_fields(complaint))
        label, start, end = row.original_label, row.original_start, row.original_end
    else:
        label, start, end = row.entity_label, row.start_pos, row.end_pos

    if action != "reject":
        if field not in fields or not _valid_offsets(fields[field], start, end, label):
            return False, "The entity offsets or label are not valid."
        start, end = int(start), int(end)
        value = fields[field][start:end]
        if ((action == "restore" and value != row.original_text)
                or (action == "confirm" and value != row.entity_text)):
            return False, "The source text has changed. Check the entity offsets."
        if any(other is not row and _overlaps(
                (field, start, end), (other.source_field, other.start_pos, other.end_pos))
                for other in visible_entities(complaint)):
            return False, "This selection overlaps an existing entity."

    try:
        if action == "add":
            row = ComplaintEntity(complaint_id=complaint.id, model_version=complaint.ner_model_version)
            db.session.add(row)
        elif action == "correct" and field != row.source_field and row.original_text is not None:
            origins = _original_fields(complaint)
            origins.setdefault(str(row.id), _original_field(row, fields, origins))
            complaint.ner_source_json = json.dumps({**fields, "_original_fields": origins})
        if action != "reject":
            row.entity_text, row.entity_label = value, label
            row.source_field, row.start_pos, row.end_pos = field, start, end
        row.review_status = {
            "confirm": "confirmed", "reject": "rejected", "restore": "pending",
            "correct": "corrected", "add": "added",
        }[action]
        row.is_active = action != "reject"
        db.session.flush()
        _event(complaint, actor, row, action, previous_label, row.entity_label,
               previous_text, row.entity_text)
        _sync_state(complaint)
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        logger.warning("Could not save NER review for complaint %s", complaint.id)
        return False, "Entity review could not be saved. Please retry."
    return True, "Entity review saved."


def _event(complaint, actor, row, action, previous_label, new_label, previous_text, new_text):
    db.session.add(
        NerReviewEvent(
            complaint_id=complaint.id,
            entity_id=row.id if row is not None else None,
            actor_id=actor.id if actor is not None else None,
            action=action,
            previous_label=previous_label,
            new_label=new_label,
            previous_text=previous_text,
            new_text=new_text,
        )
    )


def ner_summary() -> dict:
    complaints = Complaint.query.all()
    analyzed = [
        row
        for row in complaints
        if (row.ner_analysis_status or "not_analyzed")
        in {"analyzed", "no_entities", "needs_review"}
    ]
    entities = ComplaintEntity.query.filter(
        ComplaintEntity.is_active.is_(True),
        ComplaintEntity.review_status != "rejected",
    ).all()
    confidences = [row.confidence for row in entities if row.confidence is not None]
    locations = {row.entity_text for row in entities if row.entity_label == "LOCATION"}
    info = model_info()
    evaluation = info.get("evaluation") or {}
    test = evaluation.get("test") or {}
    return {
        "empty": len(analyzed) == 0,
        "analyzed": len(analyzed),
        "awaiting": sum(
            1
            for row in complaints
            if (row.ner_analysis_status or "not_analyzed") == "not_analyzed"
        ),
        "entities": len(entities),
        "locations": len(locations),
        "pending_reviews": sum(1 for row in entities if row.review_status == "pending"),
        "average_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "top_buildings": _top(entities, "BUILDING"),
        "top_rooms": _top(entities, "ROOM"),
        "top_equipment": _top(entities, "EQUIPMENT"),
        "top_courses": _top(entities, "COURSE"),
        "model_available": info.get("available"),
        "model_version": info.get("model_version"),
        "accuracy_note": "Synthetic held-out scores are separate from live application counts.",
        "test_micro_f1": test.get("entity_micro_f1"),
        "test_macro_f1": test.get("entity_macro_f1"),
        "test_precision": test.get("entity_precision"),
        "test_recall": test.get("entity_recall"),
        "evaluation": evaluation,
    }


def _top(entities, label, limit=5):
    counts = Counter(row.entity_text for row in entities if row.entity_label == label)
    return counts.most_common(limit)


def ner_chart_data() -> dict:
    entities = ComplaintEntity.query.filter(
        ComplaintEntity.is_active.is_(True),
        ComplaintEntity.review_status != "rejected",
    ).all()
    type_counts = Counter(row.entity_label for row in entities)
    monthly = defaultdict(int)
    for row in entities:
        if row.predicted_at:
            monthly[row.predicted_at.strftime("%Y-%m")] += 1
    evaluation = model_info().get("evaluation") or {}
    test = evaluation.get("test") or {}
    per_entity = test.get("per_entity") or {}
    baseline = evaluation.get("baseline_test") or {}
    return {
        "types": dict(type_counts),
        "locations": dict(Counter(row.entity_text for row in entities if row.entity_label == "LOCATION").most_common(10)),
        "equipment": dict(Counter(row.entity_text for row in entities if row.entity_label == "EQUIPMENT").most_common(10)),
        "rooms": dict(Counter(row.entity_text for row in entities if row.entity_label == "ROOM").most_common(10)),
        "courses": dict(Counter(row.entity_text for row in entities if row.entity_label in {"COURSE", "COURSE_CODE"}).most_common(10)),
        "monthly": {"labels": sorted(monthly), "counts": [monthly[key] for key in sorted(monthly)]},
        "metrics": {
            "labels": list(per_entity),
            "precision": [per_entity[label]["precision"] for label in per_entity],
            "recall": [per_entity[label]["recall"] for label in per_entity],
            "f1": [per_entity[label]["f1"] for label in per_entity],
        },
        "comparison": {
            "labels": ["Baseline", "CRF"],
            "micro_f1": [baseline.get("entity_micro_f1") or 0, test.get("entity_micro_f1") or 0],
        },
        "confusion": test.get("confusion_matrix") or {},
    }


def filtered_entities(args, department=None):
    query = ComplaintEntity.query.join(Complaint)
    if department:
        query = query.filter(Complaint.department == department)
    review = (args.get("review") or "").strip()
    if review:
        query = query.filter(ComplaintEntity.review_status == review)
    if review != "rejected":
        query = query.filter(ComplaintEntity.is_active.is_(True), ComplaintEntity.review_status != "rejected")

    label = (args.get("entity_type") or "").strip()
    if label:
        query = query.filter(ComplaintEntity.entity_label == label)
    # Multiple types can only match on separate rows of the same complaint.
    matches = {}
    for field, column in (
        ("building", "BUILDING"), ("room", "ROOM"),
        ("equipment", "EQUIPMENT"), ("course", "COURSE"),
    ):
        value = (args.get(field) or "").strip()
        if value:
            match = db.and_(ComplaintEntity.entity_label == column,
                            ComplaintEntity.entity_text.icontains(value, autoescape=True))
            matches[column] = match
            matching_ids = db.select(ComplaintEntity.complaint_id).where(match)
            if review == "rejected":
                matching_ids = matching_ids.where(ComplaintEntity.review_status == "rejected")
            else:
                matching_ids = matching_ids.where(ComplaintEntity.is_active.is_(True),
                                                  ComplaintEntity.review_status != "rejected")
            query = query.filter(Complaint.id.in_(matching_ids))
    if label in matches:
        query = query.filter(matches[label])
    elif matches and not label:
        query = query.filter(db.or_(*matches.values()))

    try:
        if args.get("date_from"):
            query = query.filter(Complaint.created_at >= datetime.strptime(args["date_from"], "%Y-%m-%d"))
        if args.get("date_to"):
            until = datetime.strptime(args["date_to"], "%Y-%m-%d") + timedelta(days=1)
            query = query.filter(Complaint.created_at < until)
    except (ValueError, OverflowError):
        return query.filter(False)
    return query.order_by(ComplaintEntity.id.desc())


def analyze_existing_entities(
    missing_only=True,
    reanalyze_version=False,
    dry_run=False,
    batch_size=16,
    reanalyze_all=False,
):
    info = model_info()
    if not info["available"] and not dry_run:
        return {"ok": False, "error": "NER model is unavailable."}
    complaints = Complaint.query.order_by(Complaint.id).all()
    pending = []
    skipped = 0
    for complaint in complaints:
        status = complaint.ner_analysis_status or "not_analyzed"
        version_changed = (
            reanalyze_version
            and complaint.ner_model_version
            and complaint.ner_model_version != info.get("model_version")
        )
        if reanalyze_all or status in {"not_analyzed", "model_unavailable"} or version_changed:
            pending.append(complaint)
        elif missing_only:
            skipped += 1
        else:
            pending.append(complaint)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "pending": len(pending),
            "skipped": skipped,
            "processed": 0,
            "failed": 0,
        }
    processed = 0
    failed = 0
    batch_size = max(1, batch_size)
    _BATCH["running"] = True
    try:
        for index in range(0, len(pending), batch_size):
            batch = pending[index : index + batch_size]
            for complaint in batch:
                result = analyze_complaint_entities(complaint, preserve_reviews=True)
                if result.get("ok"):
                    processed += 1
                else:
                    failed += 1
    finally:
        _BATCH["running"] = False
    summary = {
        "ok": failed == 0,
        "dry_run": False,
        "pending": len(pending),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
    }
    if failed:
        summary["error"] = f"Processed {processed} complaints. {failed} failed and can be retried."
    return summary


def running_ner_batch():
    return bool(_BATCH["running"])
