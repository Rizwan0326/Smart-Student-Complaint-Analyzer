"""Explanations taken from the trained classifier's own weights."""

import logging

from ml.prediction import load_ml_assets
from ml.preprocessing import preprocess_pipeline

logger = logging.getLogger(__name__)

MODEL_VERSION = "tfidf-naive-bayes-6cat"


def explain_prediction(
    text,
    category,
    confidence,
    sentiment,
    sentiment_score,
    priority,
    priority_reason,
    department,
    keywords,
) -> dict:
    """Build an explanation from coefficients of features that appear in this text."""
    important = _important_words(text, category)
    model, _vectorizer = load_ml_assets()
    model_name = type(model).__name__ if model is not None else "unavailable"
    method = "model_coefficients" if important else "no_overlapping_features"
    return {
        "category": category,
        "confidence": confidence,
        "important_words": important,
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "priority": priority,
        "priority_reason": priority_reason,
        "department": department,
        "department_reason": (
            f"{department} is the mapped department for the predicted category {category}."
        ),
        "keywords": keywords,
        "model": model_name,
        "model_version": MODEL_VERSION,
        "method": method,
    }


def _class_weights(model, class_index):
    """Positive weights are tokens that support the predicted class."""
    import numpy as np

    if hasattr(model, "coef_"):
        return model.coef_[class_index]
    if hasattr(model, "feature_log_prob_"):
        own = model.feature_log_prob_[class_index]
        others = np.delete(model.feature_log_prob_, class_index, axis=0)
        return own - others.mean(axis=0)
    return None


def _important_words(text: str, predicted_category: str) -> list:
    model, vectorizer = load_ml_assets()
    if model is None or vectorizer is None:
        return []
    processed = preprocess_pipeline(text)
    if not processed:
        return []
    try:
        vector = vectorizer.transform([processed])
        feature_names = vectorizer.get_feature_names_out()
        class_index = list(model.classes_).index(predicted_category)
        weights = _class_weights(model, class_index)
    except Exception:
        logger.exception("Could not align explanation features with the model")
        return []
    if weights is None:
        return []
    present = vector.nonzero()[1]
    scored = []
    for index in present:
        weight = float(weights[index])
        if weight > 0:
            scored.append(
                {"token": str(feature_names[index]), "weight": round(weight, 3)}
            )
    scored.sort(key=lambda item: item["weight"], reverse=True)
    return scored[:8]
