"""Local CRF named-entity extraction for student complaints.

The trained model performs entity recognition. Pattern checks only help
features and reject sensitive numeric strings. Confidence values are
uncalibrated CRF marginal scores, not guaranteed probabilities.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import joblib

from ml.ner_features import (
    ENTITY_LABELS,
    bio_to_entities,
    sentence_features,
    tokenize_with_offsets,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "crf-campus-ner-v1"
MODEL_NAME = "Conditional Random Fields"
REVIEW_THRESHOLD = 0.45
_VALID_TAGS = {"O"} | {f"{prefix}-{label}" for label in ENTITY_LABELS for prefix in ("B", "I")}
CONFIDENCE_NOTE = (
    "Entity confidence is the geometric mean of CRF token marginal scores. "
    "These scores are uncalibrated and are not guaranteed probabilities."
)

_LOCK = threading.Lock()
_PREDICT_LOCK = threading.Lock()
_CACHE = {"model": None, "metadata": None, "error": None, "loaded": False}
_INFERENCE_TIMES = []

SENSITIVE_RE_PARTS = (
    "password",
    "otp",
    "pin code",
)


def _paths():
    try:
        from config import Config

        return {
            "model": Path(Config.NER_MODEL_PATH),
            "evaluation": Path(Config.NER_EVALUATION_PATH),
            "metadata": Path(Config.NER_METADATA_PATH),
        }
    except Exception:
        models = ROOT / "models"
        return {
            "model": models / "ner_crf_model.pkl",
            "evaluation": models / "ner_evaluation.json",
            "metadata": models / "ner_metadata.json",
        }


def reset_ner_cache():
    with _LOCK:
        _CACHE.update({"model": None, "metadata": None, "error": None, "loaded": False})


# ML MODEL START: load the trained CRF named-entity model and its metadata.
def load_ner_assets():
    with _LOCK:
        if _CACHE["loaded"]:
            return _CACHE["model"], _CACHE["metadata"], _CACHE["error"]
        paths = _paths()
        try:
            model = joblib.load(paths["model"])
            metadata = {}
            if paths["metadata"].exists():
                metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            _CACHE.update(
                {"model": model, "metadata": metadata, "error": None, "loaded": True}
            )
        except Exception as error:
            _CACHE.update(
                {
                    "model": None,
                    "metadata": None,
                    "error": str(error),
                    "loaded": True,
                }
            )
        return _CACHE["model"], _CACHE["metadata"], _CACHE["error"]


def model_info() -> dict:
    model, metadata, error = load_ner_assets()
    evaluation = {}
    path = _paths()["evaluation"]
    if path.exists():
        try:
            evaluation = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            evaluation = {}
    return {
        "available": model is not None,
        "model_name": MODEL_NAME,
        "model_version": (metadata or {}).get("model_version") or MODEL_VERSION,
        "error": error,
        "evaluation": evaluation,
        "metadata": metadata or {},
        "confidence_note": CONFIDENCE_NOTE,
    }


def empty_grouped():
    return {label: [] for label in ENTITY_LABELS}


def _fallback(started, *, available, version, reason):
    return {
        "entities": [],
        "grouped_entities": empty_grouped(),
        "entity_count": 0,
        "model_available": available,
        "needs_manual_review": True,
        "model_version": version,
        "inference_time": round(time.perf_counter() - started, 6),
        "reason": reason,
        "confidence_note": CONFIDENCE_NOTE,
        "source_text": "",
    }


def _is_sensitive(text: str, entity: dict) -> bool:
    span = (entity.get("text") or "").strip()
    lowered = (text or "").lower()
    if any(part in lowered for part in SENSITIVE_RE_PARTS) and span.lower() in lowered:
        if span.isdigit() and len(span) >= 4:
            return True
    if span.isdigit() and len(span) >= 10:
        return True
    if span.isdigit() and len(span) == 6 and "registration" in lowered:
        return True
    if span.isdigit() and len(span) >= 5 and "fee" in lowered:
        return True
    return False


def _combine_confidence(scores: list[float]) -> float:
    usable = [max(min(float(score), 1.0), 1e-12) for score in scores if score is not None]
    if not usable:
        return 0.0
    return round(math.exp(sum(math.log(score) for score in usable) / len(usable)), 4)


def _marginals(model, features, tags):
    sequence = model.predict_marginals_single(features)
    if len(sequence) != len(tags):
        raise ValueError("Incomplete CRF marginals.")
    scores = [float(row[tag]) for row, tag in zip(sequence, tags)]
    if not all(0 <= score <= 1 for score in scores):
        raise ValueError("Invalid CRF score.")
    return scores


# NER PIPELINE START: tokenize complaint text, run CRF tagging, and group safe entity spans.
def extract_entities(text):
    """Extract entities from complaint text with the trained CRF model."""
    started = time.perf_counter()
    model, metadata, _ = load_ner_assets()
    source = text or ""
    version = (metadata or {}).get("model_version") or MODEL_VERSION
    if not source.strip():
        result = _fallback(
            started,
            available=model is not None,
            version=version,
            reason="Complaint text is empty.",
        )
        result["source_text"] = source
        return result
    if model is None:
        result = _fallback(
            started,
            available=False,
            version=version,
            reason="NER model is unavailable.",
        )
        result["source_text"] = source
        return result
    try:
        tokens = tokenize_with_offsets(source)
        if not tokens:
            result = _fallback(
                started,
                available=True,
                version=version,
                reason="No usable tokens were found.",
            )
            result["source_text"] = source
            result["model_available"] = True
            result["needs_manual_review"] = False
            return result
        features = sentence_features(tokens)
        # The cached CRFsuite tagger holds the current sequence internally.
        with _PREDICT_LOCK:
            tags = list(model.predict_single(features))
            if len(tags) != len(tokens) or any(tag not in _VALID_TAGS for tag in tags):
                raise ValueError("Invalid CRF tag sequence.")
            token_scores = _marginals(model, features, tags)
        raw_entities = bio_to_entities(source, tokens, tags)
        entities = []
        for entity in raw_entities:
            if _is_sensitive(source, entity):
                continue
            covered = [
                index
                for index, token in enumerate(tokens)
                if token["end"] > entity["start"] and token["start"] < entity["end"]
            ]
            confidence = _combine_confidence([token_scores[index] for index in covered])
            entities.append(
                {
                    "text": source[entity["start"] : entity["end"]],
                    "label": entity["label"],
                    "start": entity["start"],
                    "end": entity["end"],
                    "confidence": confidence,
                }
            )
        grouped = empty_grouped()
        for entity in entities:
            grouped[entity["label"]].append(entity["text"])
        elapsed = round(time.perf_counter() - started, 6)
        with _LOCK:
            _INFERENCE_TIMES.append(elapsed)
            if len(_INFERENCE_TIMES) > 200:
                del _INFERENCE_TIMES[:-200]
        return {
            "entities": entities,
            "grouped_entities": grouped,
            "entity_count": len(entities),
            "model_available": True,
            "needs_manual_review": any(e["confidence"] < REVIEW_THRESHOLD for e in entities),
            "model_version": version,
            "inference_time": elapsed,
            "reason": "Entities predicted by the trained CRF model.",
            "confidence_note": CONFIDENCE_NOTE,
            "source_text": source,
        }
    except Exception:
        result = _fallback(
            started,
            available=False,
            version=version,
            reason="NER inference failed.",
        )
        result["source_text"] = source
        return result


def average_inference_time():
    with _LOCK:
        if not _INFERENCE_TIMES:
            return None
        return round(sum(_INFERENCE_TIMES) / len(_INFERENCE_TIMES), 6)
