"""Smart reply intent recommendation.

This module loads a trained SVM and maps the predicted response intent to
reviewed professional templates. It does not generate free-form replies and
it never sends a message to a student.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import joblib
import numpy as np

from ml.preprocessing import normalize_acronyms_and_slang

MODEL_VERSION = "svm-tfidf-smart-reply-v1"
ALGORITHM_NAME = "Calibrated Linear SVM with TF-IDF"
MODEL_NAME = "Linear Support Vector Machine"
DEFAULT_THRESHOLD = 0.45

REPLY_TEMPLATES = {
    "Request Payment Reference": [
        "Thank you for reporting this fee issue. Please share the payment reference or challan number and the date of payment so the accounts office can check the portal status. Do not send card numbers, PINs, passwords, or one-time codes.",
        "The fee record still needs a payment reference before it can be reviewed. Please reply with the challan or transaction reference and the payment date. Do not include card details or banking passwords.",
        "To review the unpaid or missing fee status, please provide the payment reference, challan number, and the date the payment was made. Sensitive card or OTP details are not required.",
    ],
    "Request Attendance Details": [
        "Thank you for reporting the attendance issue. Please share the course name, class date, and whether the lecture, lab, or biometric record is affected so the office can check the sheet.",
        "To review the attendance mark, please provide the subject, section, and the date that shows the incorrect status.",
        "Please confirm the course, instructor or section, and the class date for the attendance entry that needs review.",
    ],
    "Request Course Information": [
        "Thank you for the course query. Please share the course name or code and the information you need, such as the outline, instructor, or credit hours.",
        "To answer the course question, please provide the subject name or code and the semester or section involved.",
        "Please confirm the course title and whether you need the outline, timetable, instructor, or prerequisite details.",
    ],
    "Request Examination Details": [
        "Thank you for reporting the examination issue. Please share the course name, exam type, and the result, hall ticket, or marks item that is missing or incorrect.",
        "To review the examination record, please provide the subject, exam session, and the specific result or admit-card problem.",
        "Please confirm the course, examination type, and whether the issue is a missing result, hall ticket, seating plan, or marks entry.",
    ],
    "Request Technical Error Details": [
        "Thank you for reporting the technical problem. Please share the system or website name, the error message if one appears, and the device or browser you used. Do not send passwords or one-time codes.",
        "To review the technical fault, please provide the portal or service name, what you were trying to do, and any error text shown on screen.",
        "Please confirm the affected service, the time the error started, and the exact message or blank screen you see. Account passwords are not required.",
    ],
    "Request Device Information": [
        "Thank you for reporting the device problem. Please share the device type, asset or lab number if known, and what happens when you try to use it.",
        "To review the equipment fault, please provide the device name, location, and whether it fails to start, display, print, or connect.",
        "Please confirm which device is affected and the room or lab where it is installed.",
    ],
    "Request Classroom Location": [
        "Thank you for reporting the classroom or laboratory issue. Please share the building, room or lab number, and the facility that needs attention.",
        "To route the facilities review, please provide the classroom or lab location and a short description of the problem.",
        "Please confirm the room number, block, and whether the issue is with furniture, power, cooling, lighting, or teaching equipment.",
    ],
    "Request Registration Details": [
        "Thank you for reporting the registration issue. Please share the course name or code, the section, and whether the problem is add, drop, or a missing enrollment.",
        "To review the registration record, please provide the semester, course code, and the status currently shown on the portal.",
        "Please confirm the courses involved and whether the registration, section change, or enrollment status needs review.",
    ],
    "Request Supporting Documents": [
        "Thank you for the document request. Please share which official document you need and the purpose, such as a transcript, bonafide letter, or fee receipt. Do not send passwords or identity-card PINs.",
        "To review the document request, please provide the document name and any reference number already issued for the request.",
        "Please confirm which supporting papers you already have and which official document you still need from the office.",
    ],
    "Request Additional Information": [
        "Thank you for contacting the helpdesk. The complaint does not yet include enough detail for a specific next step. Please add the location, course, date, or system involved so a staff member can review it.",
        "More information is needed before a specific reply can be prepared. Please describe what happened, where it happened, and when you noticed the issue.",
        "A staff member will review this complaint. Please add the missing details, such as the course, room, portal page, or fee item involved.",
    ],
    "Acknowledge Complaint": [
        "Thank you for the update. The complaint has been received and will stay on record for staff review. This message does not confirm that any further action has already been completed.",
        "The helpdesk has recorded this complaint. A staff member will review the current status. No resolution or deadline is confirmed in this recommendation.",
        "Thank you for informing the office. The report is acknowledged for review. Please wait for an authorized staff reply before treating the matter as closed.",
    ],
    "Urgent Human Review": [
        "This complaint may involve a safety or urgent campus risk and needs human attention. Please keep people away from the hazard if it is safe to do so, and contact campus security or emergency services if anyone is in immediate danger. This recommendation does not delay existing escalation.",
        "The wording suggests an urgent issue that should be reviewed by a person. Do not wait for an automated reply if there is an immediate safety risk. Contact campus security or emergency services when needed.",
        "A staff member should review this complaint promptly because it may describe a safety hazard. This draft does not confirm that the hazard has been inspected or resolved.",
    ],
    "Multiple Issues Review": [
        "Please describe each issue you need help with and include the relevant date, location or course so we can review your request.",
        "Could you confirm which part of your request needs attention first? If there are other issues, please list them separately.",
        "Please tell us what needs correcting and where you noticed it. Include a separate description for any additional issue.",
    ],
}

_MODEL = None
_VECTORIZER = None
_ENCODER = None
_METADATA = {}
_LOADED = False
_LOAD_ERROR = ""
_INFERENCE_TIMES = []
_LOCK = threading.Lock()


def smart_reply_preprocess(text: str) -> str:
    """Light cleaning that keeps negations, punctuation cues, and Roman Urdu."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = normalize_acronyms_and_slang(text)
    cleaned = cleaned.lower().strip()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s'\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def official_intents():
    return list(REPLY_TEMPLATES.keys())


def _paths():
    from config import Config

    models = Path(getattr(Config, "MODELS_DIR"))
    return {
        "model": Path(getattr(Config, "SMART_REPLY_MODEL_PATH", models / "smart_reply_svm.pkl")),
        "vectorizer": Path(
            getattr(Config, "SMART_REPLY_VECTORIZER_PATH", models / "smart_reply_vectorizer.pkl")
        ),
        "encoder": Path(
            getattr(Config, "SMART_REPLY_ENCODER_PATH", models / "smart_reply_label_encoder.pkl")
        ),
        "evaluation": Path(
            getattr(Config, "SMART_REPLY_EVALUATION_PATH", models / "smart_reply_evaluation.json")
        ),
        "metadata": Path(
            getattr(Config, "SMART_REPLY_METADATA_PATH", models / "smart_reply_metadata.json")
        ),
    }


def reset_smart_reply_cache():
    """Clear cached artifacts so tests can simulate a missing model."""
    global _MODEL, _VECTORIZER, _ENCODER, _METADATA
    global _LOADED, _LOAD_ERROR, _INFERENCE_TIMES
    with _LOCK:
        _MODEL = None
        _VECTORIZER = None
        _ENCODER = None
        _METADATA = {}
        _LOADED = False
        _LOAD_ERROR = ""
        _INFERENCE_TIMES = []


# ML MODEL START: load the calibrated SVM, TF-IDF vectorizer, intent encoder, and threshold.
def load_smart_reply_assets():
    """Load and cache the trained SVM artifacts. Missing files are not fatal."""
    global _MODEL, _VECTORIZER, _ENCODER, _METADATA, _LOADED, _LOAD_ERROR
    with _LOCK:
        if _LOADED:
            return _MODEL, _VECTORIZER, _ENCODER, _METADATA, _LOAD_ERROR
        paths = _paths()
        try:
            if not (
                paths["model"].exists()
                and paths["vectorizer"].exists()
                and paths["encoder"].exists()
            ):
                _LOAD_ERROR = "Smart reply model files are missing."
                _LOADED = True
                return None, None, None, {}, _LOAD_ERROR
            _MODEL = joblib.load(paths["model"])
            _VECTORIZER = joblib.load(paths["vectorizer"])
            _ENCODER = joblib.load(paths["encoder"])
            metadata = {}
            if paths["metadata"].exists():
                metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            elif paths["evaluation"].exists():
                metadata = json.loads(paths["evaluation"].read_text(encoding="utf-8"))
            threshold = float(metadata["selected_threshold"])
            if not 0.0 < threshold <= 1.0:
                raise ValueError("Invalid Smart Reply threshold")
            if set(_ENCODER.classes_) != set(official_intents()) or not np.array_equal(
                _MODEL.classes_, np.arange(len(_ENCODER.classes_))
            ):
                raise ValueError("Incompatible Smart Reply classes")
            _METADATA = metadata
            _LOAD_ERROR = ""
        except Exception as exc:
            _MODEL = None
            _VECTORIZER = None
            _ENCODER = None
            _METADATA = {}
            _LOAD_ERROR = f"Smart reply model could not be loaded: {exc}"
        _LOADED = True
        return _MODEL, _VECTORIZER, _ENCODER, _METADATA, _LOAD_ERROR


def model_info() -> dict:
    model, vectorizer, encoder, metadata, error = load_smart_reply_assets()
    available = model is not None and vectorizer is not None and encoder is not None
    evaluation = {}
    path = _paths()["evaluation"]
    if path.exists():
        try:
            evaluation = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            evaluation = {}
    return {
        "available": available,
        "model_name": MODEL_NAME,
        "model_version": metadata.get("model_version") or MODEL_VERSION,
        "algorithm": metadata.get("algorithm") or ALGORITHM_NAME,
        "threshold": float(metadata.get("selected_threshold") or DEFAULT_THRESHOLD),
        "error": error,
        "evaluation": evaluation if isinstance(evaluation, dict) else {},
        "metadata": metadata,
    }


def _empty_result(started, *, available, version, reason, urgent=False):
    elapsed = round(time.perf_counter() - started, 6)
    return {
        "predicted_intent": None,
        "confidence": None,
        "suggested_reply": "",
        "alternative_replies": [],
        "model_version": version,
        "model_name": MODEL_NAME,
        "model_available": available,
        "needs_manual_review": True,
        "inference_time": elapsed,
        "urgent_human_review": urgent,
        "reason": reason,
        "recommendations": [],
    }


def _safety_flag(text: str) -> bool:
    """An outage can be high priority without being a physical hazard."""
    from ml.prediction import has_present_safety_risk

    return has_present_safety_risk(text, (
        r"\bexposed\s+electric(?:al)?\s+wires?\b",
        r"\b(?:ups|battery|socket|outlet|computer|cable|charger|equipment)\b.{0,40}\bsmoking\b",
    ))


URGENT_INTENT = "Urgent Human Review"


def review_flags(predicted, confidence, threshold, safety):
    """Either signal can escalate. A high model score never clears a safety flag."""
    urgent = bool(safety or predicted == URGENT_INTENT)
    return urgent, bool(urgent or confidence is None or confidence < threshold)


def _drafts(intent):
    templates = REPLY_TEMPLATES[intent][:3] if intent else []
    return {
        "suggested_reply": templates[0] if templates else "",
        "alternative_replies": [{"intent": intent, "reply": text} for text in templates[1:]],
        "recommendations": templates,
    }


def _unavailable(started, version, urgent):
    result = _empty_result(
        started, available=False, version=version, urgent=urgent,
        reason="Smart Reply is unavailable. Please review this complaint manually.",
    )
    if urgent:
        result["predicted_intent"] = URGENT_INTENT
        result.update(_drafts(URGENT_INTENT))
    return result


# SMART-REPLY PIPELINE START: score complaint intent, apply safety/review checks, and select reviewed templates.
def recommend_smart_reply(complaint_text):
    """Keep internal warnings separate from text that can be sent to a student."""
    started = time.perf_counter()
    text = (complaint_text or "").strip()
    safety = _safety_flag(text)
    model, vectorizer, encoder, metadata, _error = load_smart_reply_assets()
    version = metadata.get("model_version") or MODEL_VERSION
    processed = smart_reply_preprocess(text)
    if not processed:
        return _empty_result(
            started, available=model is not None, version=version,
            reason="No usable complaint text.", urgent=safety,
        )
    if model is None or vectorizer is None or encoder is None:
        return _unavailable(started, version, safety)

    try:
        threshold = float(metadata["selected_threshold"])
        features = vectorizer.transform([processed])
        probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
        if (
            probabilities.shape != (len(encoder.classes_),)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.isclose(probabilities.sum(), 1.0)
        ):
            raise ValueError("Invalid intent probabilities")
        order = np.argsort(-probabilities, kind="stable")[:3]
        intents = encoder.inverse_transform(order)
        predicted = str(intents[0])
        confidence = float(probabilities[order[0]])
        if predicted not in REPLY_TEMPLATES:
            raise ValueError("Unknown response intent")
    except Exception:
        # A mismatched artifact must not interrupt the ordinary reply workflow.
        return _unavailable(started, version, safety)

    urgent, needs_review = review_flags(predicted, confidence, threshold, safety)
    if urgent:
        draft_intent = URGENT_INTENT
        reason = "Urgent issue flagged for human review."
    elif needs_review:
        draft_intent = None
        reason = "Confidence is below the validation threshold. Write a manual reply."
    else:
        draft_intent = predicted
        reason = "Intent predicted by the trained SVM."

    elapsed = round(time.perf_counter() - started, 6)
    with _LOCK:
        _INFERENCE_TIMES.append(elapsed)
        if len(_INFERENCE_TIMES) > 200:
            del _INFERENCE_TIMES[:-200]

    return {
        **_drafts(draft_intent),
        "predicted_intent": predicted,
        "confidence": round(confidence, 4),
        "model_version": version,
        "model_name": MODEL_NAME,
        "model_available": True,
        "needs_manual_review": needs_review,
        "inference_time": elapsed,
        "urgent_human_review": urgent,
        "threshold": threshold,
        "reason": reason,
        "ranked_intents": [
            {"intent": str(intent), "confidence": round(float(probabilities[index]), 4)}
            for intent, index in zip(intents, order)
        ],
    }


def average_inference_time():
    with _LOCK:
        if not _INFERENCE_TIMES:
            return None
        return round(sum(_INFERENCE_TIMES) / len(_INFERENCE_TIMES), 6)
