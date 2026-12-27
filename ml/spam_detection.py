"""Reusable spam, irrelevant, and meaningless complaint detection."""

from pathlib import Path

import joblib

from config import Config
from ml.spam_features import SPAM_LABELS, SPAM_MODEL_VERSION, transform_texts

_MODEL = None
_BUNDLE = None
_LOADED = False


def _review_threshold():
    return float(getattr(Config, "SPAM_REVIEW_THRESHOLD", 0.55))


def _low_confidence_threshold():
    return float(getattr(Config, "SPAM_LOW_CONFIDENCE", 0.45))


def _model_paths():
    model_path = Path(getattr(Config, "SPAM_MODEL_PATH", Config.MODELS_DIR / "spam_classifier.pkl"))
    vectorizer_path = Path(
        getattr(Config, "SPAM_VECTORIZER_PATH", Config.MODELS_DIR / "spam_vectorizer.pkl")
    )
    return model_path, vectorizer_path


# ML MODEL START: load the saved Random Forest spam/irrelevant-text classifier.
def load_spam_assets(force=False):
    """Load and cache the spam model. Missing files leave the detector unavailable."""
    global _MODEL, _BUNDLE, _LOADED
    if _LOADED and not force:
        return _MODEL, _BUNDLE
    _LOADED = True
    _MODEL = None
    _BUNDLE = None
    model_path, vectorizer_path = _model_paths()
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None
    try:
        _MODEL = joblib.load(model_path)
        _BUNDLE = joblib.load(vectorizer_path)
    except Exception:
        _MODEL = None
        _BUNDLE = None
    return _MODEL, _BUNDLE


def reset_spam_cache():
    """Used by tests that hide the model files."""
    global _MODEL, _BUNDLE, _LOADED
    _MODEL = None
    _BUNDLE = None
    _LOADED = False


def _fallback(reason, model_available=False):
    return {
        "label": "not_analyzed",
        "confidence": 0.0,
        "needs_review": True,
        "reason": reason,
        "model_available": model_available,
        "model_version": SPAM_MODEL_VERSION,
    }


def _reason_for(label, confidence, text):
    if not (text or "").strip():
        return "The complaint text is empty, so a person should review it."
    review_threshold = _review_threshold()
    if label == "genuine" and confidence < review_threshold:
        return "The model is not confident that this complaint is genuine."
    if label == "genuine":
        return "Your complaint appears valid."
    if label == "meaningless":
        return "Please provide more details about your issue."
    if label in {"spam", "irrelevant"}:
        return "This complaint may contain irrelevant or repetitive text."
    return "A person should review this complaint."


def detect_spam(text):
    """Return the spam-model result for one complaint text.

    Confidence is the Random Forest class probability. It is not invented.
    """
    raw = "" if text is None else str(text)
    model, bundle = load_spam_assets()
    if model is None or bundle is None:
        return _fallback("The spam detection model is unavailable.", False)

    if not raw.strip():
        result = _fallback("The complaint text is empty, so a person should review it.", True)
        result["label"] = "meaningless"
        return result

    try:
        matrix = transform_texts(bundle, [raw])
        probabilities = model.predict_proba(matrix)[0]
        best_index = int(probabilities.argmax())
        label = str(model.classes_[best_index])
        confidence = round(float(probabilities[best_index]), 4)
    except Exception:
        return _fallback("The spam detector could not score this text.", True)

    if label not in SPAM_LABELS:
        return _fallback("The spam detector returned an unknown label.", True)

    needs_review = (
        confidence < _review_threshold()
        or (label == "genuine" and confidence < _low_confidence_threshold())
        or label != "genuine"
    )
    return {
        "label": label,
        "confidence": confidence,
        "needs_review": bool(needs_review),
        "reason": _reason_for(label, confidence, raw),
        "model_available": True,
        "model_version": SPAM_MODEL_VERSION,
    }
