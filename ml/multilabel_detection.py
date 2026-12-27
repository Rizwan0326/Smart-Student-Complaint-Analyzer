"""Independent multi-label category detection for complaint text.

The existing Naive Bayes classifier remains responsible for the primary
category stored on the complaint. This module scores each official category
separately. Independent scores are not normalized to sum to 100 percent.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import joblib
import numpy as np

from ml.prediction import CATEGORY_DEPARTMENT_MAP
from ml.preprocessing import normalize_acronyms_and_slang

MODEL_VERSION = "ovr-logreg-tfidf-v1"
ALGORITHM_NAME = "One-vs-Rest Logistic Regression with TF-IDF"
DEFAULT_THRESHOLD = 0.50

_MODEL = None
_VECTORIZER = None
_BINARIZER = None
_THRESHOLDS = {}
_METADATA = {}
_LOADED = False
_LOAD_ERROR = ""
_INFERENCE_TIMES = []
_LOCK = threading.Lock()


def official_categories():
    """Return the six official category names from the existing mapping."""
    return list(CATEGORY_DEPARTMENT_MAP.keys())


def multilabel_preprocess(text: str) -> str:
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


def _paths():
    from config import Config

    models = Path(getattr(Config, "MODELS_DIR"))
    return {
        "model": Path(getattr(Config, "MULTILABEL_MODEL_PATH", models / "multilabel_classifier.pkl")),
        "vectorizer": Path(
            getattr(Config, "MULTILABEL_VECTORIZER_PATH", models / "multilabel_vectorizer.pkl")
        ),
        "binarizer": Path(
            getattr(Config, "MULTILABEL_BINARIZER_PATH", models / "multilabel_binarizer.pkl")
        ),
        "thresholds": Path(
            getattr(Config, "MULTILABEL_THRESHOLDS_PATH", models / "multilabel_thresholds.json")
        ),
        "evaluation": Path(
            getattr(Config, "MULTILABEL_EVALUATION_PATH", models / "multilabel_evaluation.json")
        ),
    }


def reset_multilabel_cache():
    """Clear cached artifacts so tests can simulate a missing model."""
    global _MODEL, _VECTORIZER, _BINARIZER, _THRESHOLDS, _METADATA
    global _LOADED, _LOAD_ERROR, _INFERENCE_TIMES
    with _LOCK:
        _MODEL = None
        _VECTORIZER = None
        _BINARIZER = None
        _THRESHOLDS = {}
        _METADATA = {}
        _LOADED = False
        _LOAD_ERROR = ""
        _INFERENCE_TIMES = []


def _compatible(model, vectorizer, binarizer, thresholds) -> str:
    categories = official_categories()
    classes = list(getattr(binarizer, "classes_", []))
    if classes != categories:
        return "Saved category order does not match the official category mapping."
    if not hasattr(model, "predict_proba"):
        return "Saved multi-label model does not expose predict_proba."
    estimators = getattr(model, "estimators_", None)
    if estimators is not None and len(estimators) != len(categories):
        return "Saved multi-label model does not contain one classifier per category."
    if not isinstance(thresholds, dict) or any(name not in thresholds for name in categories):
        return "Saved thresholds do not cover every official category."
    if not hasattr(vectorizer, "transform"):
        return "Saved vectorizer cannot transform complaint text."
    return ""


# ML MODEL START: load the One-vs-Rest Logistic Regression category model.
def load_multilabel_assets(force=False):
    """Load and cache the multi-label artifacts. Missing files stay unavailable."""
    global _MODEL, _VECTORIZER, _BINARIZER, _THRESHOLDS, _METADATA
    global _LOADED, _LOAD_ERROR
    with _LOCK:
        if _LOADED and not force:
            return _MODEL, _VECTORIZER, _BINARIZER, _THRESHOLDS
        _LOADED = True
        _MODEL = None
        _VECTORIZER = None
        _BINARIZER = None
        _THRESHOLDS = {}
        _METADATA = {}
        _LOAD_ERROR = ""
        paths = _paths()
        missing = [name for name, path in paths.items() if name != "evaluation" and not path.exists()]
        if missing:
            _LOAD_ERROR = "Multi-label model files are missing: " + ", ".join(missing)
            return None, None, None, {}
        try:
            model = joblib.load(paths["model"])
            vectorizer = joblib.load(paths["vectorizer"])
            binarizer = joblib.load(paths["binarizer"])
            payload = json.loads(paths["thresholds"].read_text(encoding="utf-8"))
        except Exception as exc:
            _LOAD_ERROR = f"Multi-label model could not be loaded: {exc}"
            return None, None, None, {}
        thresholds = payload.get("thresholds") if isinstance(payload, dict) else None
        if thresholds is None and isinstance(payload, dict):
            thresholds = payload
        problem = _compatible(model, vectorizer, binarizer, thresholds or {})
        if problem:
            _LOAD_ERROR = problem
            return None, None, None, {}
        _MODEL = model
        _VECTORIZER = vectorizer
        _BINARIZER = binarizer
        _THRESHOLDS = {name: float(thresholds[name]) for name in official_categories()}
        _METADATA = payload if isinstance(payload, dict) else {}
        return _MODEL, _VECTORIZER, _BINARIZER, _THRESHOLDS


def _department_for(category: str) -> str:
    try:
        from flask import has_app_context

        if has_app_context():
            from app.offices import department_for_category

            return department_for_category(category)
    except Exception:
        pass
    return CATEGORY_DEPARTMENT_MAP.get(category, "Admissions & Registration Office")


def _empty_result(status, reason, inference_time=0.0):
    return {
        "detected_categories": [],
        "primary_predicted_category": None,
        "additional_categories": [],
        "category_scores": {name: 0.0 for name in official_categories()},
        "category_thresholds": dict(_THRESHOLDS) if _THRESHOLDS else {
            name: DEFAULT_THRESHOLD for name in official_categories()
        },
        "suggested_departments": {},
        "detected_count": 0,
        "multi_category": False,
        "needs_manual_review": True,
        "model_available": False,
        "model_version": MODEL_VERSION,
        "model_name": ALGORITHM_NAME,
        "inference_time": inference_time,
        "analysis_status": status,
        "reason": reason,
        "primary_disagreement": False,
        "existing_primary_category": None,
    }


def detect_multiple_categories(text: str, existing_primary: str = None) -> dict:
    """Score every official category independently and apply saved thresholds."""
    started = time.perf_counter()
    source = (text or "").strip()
    if not source:
        result = _empty_result("not_analyzed", "The complaint text is empty.")
        result["needs_manual_review"] = False
        result["model_available"] = load_multilabel_assets()[0] is not None
        result["inference_time"] = round(time.perf_counter() - started, 4)
        return result

    model, vectorizer, binarizer, thresholds = load_multilabel_assets()
    if model is None or vectorizer is None or binarizer is None:
        result = _empty_result(
            "model_unavailable",
            _LOAD_ERROR or "The multi-label model is unavailable.",
        )
        result["existing_primary_category"] = existing_primary
        result["inference_time"] = round(time.perf_counter() - started, 4)
        return result

    processed = multilabel_preprocess(source)
    if not processed:
        result = _empty_result("uncertain", "The complaint text has no usable tokens.")
        result["model_available"] = True
        result["existing_primary_category"] = existing_primary
        result["inference_time"] = round(time.perf_counter() - started, 4)
        return result

    try:
        features = vectorizer.transform([processed])
        probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
    except Exception as exc:
        result = _empty_result("model_unavailable", f"Multi-label inference failed: {exc}")
        result["existing_primary_category"] = existing_primary
        result["inference_time"] = round(time.perf_counter() - started, 4)
        return result

    classes = list(binarizer.classes_)
    scores = {}
    detected = []
    for index, category in enumerate(classes):
        score = float(probabilities[index]) if index < len(probabilities) else 0.0
        scores[category] = round(score, 4)
        if score >= float(thresholds.get(category, DEFAULT_THRESHOLD)):
            detected.append(category)

    detected.sort(key=lambda name: scores.get(name, 0.0), reverse=True)
    primary = detected[0] if detected else None
    additional = detected[1:] if len(detected) > 1 else []
    suggested = {category: _department_for(category) for category in detected}
    unknown_vocab = False
    try:
        unknown_vocab = int(features.nnz) == 0
    except Exception:
        unknown_vocab = False

    if not detected:
        status = "uncertain"
        reason = (
            "No category score reached its validation threshold."
            if not unknown_vocab
            else "The complaint uses vocabulary the model has not seen, and no category passed its threshold."
        )
        needs_review = True
    else:
        status = "analyzed"
        reason = "Categories were selected only when the independent score met the saved threshold."
        needs_review = len(detected) > 1 or unknown_vocab

    disagreement = bool(
        existing_primary
        and primary
        and existing_primary != primary
        and existing_primary in official_categories()
    )
    if disagreement:
        needs_review = True
        reason += " The Naive Bayes primary category and the multi-label primary category disagree."

    elapsed = round(time.perf_counter() - started, 4)
    _INFERENCE_TIMES.append(elapsed)
    if len(_INFERENCE_TIMES) > 200:
        del _INFERENCE_TIMES[:-200]

    return {
        "detected_categories": detected,
        "primary_predicted_category": primary,
        "additional_categories": additional,
        "category_scores": scores,
        "category_thresholds": {name: float(thresholds[name]) for name in classes},
        "suggested_departments": suggested,
        "detected_count": len(detected),
        "multi_category": len(detected) > 1,
        "needs_manual_review": needs_review,
        "model_available": True,
        "model_version": (_METADATA.get("model_version") or MODEL_VERSION),
        "model_name": ALGORITHM_NAME,
        "inference_time": elapsed,
        "analysis_status": status,
        "reason": reason,
        "primary_disagreement": disagreement,
        "existing_primary_category": existing_primary,
        "unknown_vocabulary": unknown_vocab,
    }


def model_info() -> dict:
    """Return dashboard metadata without inventing evaluation numbers."""
    model, vectorizer, binarizer, thresholds = load_multilabel_assets()
    paths = _paths()
    evaluation = {}
    if paths["evaluation"].exists():
        try:
            evaluation = json.loads(paths["evaluation"].read_text(encoding="utf-8"))
        except Exception:
            evaluation = {}
    size = 0
    for key in ("model", "vectorizer", "binarizer", "thresholds", "evaluation"):
        if paths[key].exists():
            size += paths[key].stat().st_size
    average = None
    if _INFERENCE_TIMES:
        average = round(sum(_INFERENCE_TIMES) / len(_INFERENCE_TIMES), 4)
    elif evaluation.get("average_inference_time") is not None:
        average = evaluation.get("average_inference_time")
    return {
        "available": model is not None and vectorizer is not None and binarizer is not None,
        "error": _LOAD_ERROR,
        "algorithm": ALGORITHM_NAME,
        "model_name": ALGORITHM_NAME,
        "model_version": (_METADATA.get("model_version") or MODEL_VERSION),
        "training_date": _METADATA.get("training_date") or evaluation.get("training_date"),
        "categories": official_categories(),
        "category_count": len(official_categories()),
        "thresholds": dict(thresholds) if thresholds else evaluation.get("selected_thresholds") or {},
        "dataset_size": (_METADATA.get("dataset_size") or evaluation.get("dataset_size")),
        "evaluation": evaluation,
        "average_inference_time": average,
        "storage_bytes": size,
        "local_inference": True,
        "limitations": evaluation.get("limitations")
        or [
            "Scores are independent text predictions and may be incorrect.",
            "The existing Naive Bayes model still decides the stored primary category.",
            "Roman Urdu and mixed-language coverage is smaller than English coverage.",
            "The training data is synthetic and needs real-world validation.",
        ],
    }
