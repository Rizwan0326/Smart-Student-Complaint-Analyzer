"""Confidence comes from class probabilities, with no invented floor."""

import numpy as np

from ml.prediction import load_ml_assets, predict_category, preprocess_pipeline


class _Vectorizer:
    def transform(self, texts):
        return np.zeros((len(texts), 1))


class _ProbabilityModel:
    def __init__(self, probabilities):
        self._probabilities = np.array(probabilities, dtype=float)
        self.classes_ = np.array(["Hostel", "Library", "Other"])

    def predict_proba(self, matrix):
        return np.tile(self._probabilities, (len(matrix), 1))


class _LabelOnlyModel:
    def __init__(self):
        self.classes_ = np.array(["Library"])

    def predict(self, matrix):
        return np.array(["Library"] * len(matrix))

    def decision_function(self, matrix):
        return np.array([[2.5, 0.1, -1.0]] * len(matrix))


def _use_model(monkeypatch, model, vectorizer=_Vectorizer()):
    monkeypatch.setattr("ml.prediction.load_ml_assets", lambda: (model, vectorizer))
    monkeypatch.setattr(
        "ml.prediction.preprocess_pipeline", lambda text: "library wifi"
    )


def test_probability_below_40_is_not_raised(monkeypatch):
    _use_model(monkeypatch, _ProbabilityModel([0.37, 0.33, 0.30]))
    category, confidence = predict_category("The library lights are dim.")
    assert category == "Hostel"
    assert confidence == 37.0


def test_probability_above_40_is_not_capped(monkeypatch):
    _use_model(monkeypatch, _ProbabilityModel([0.11, 0.82, 0.07]))
    category, confidence = predict_category("The library wifi is down.")
    assert category == "Library"
    assert confidence == 82.0


def test_normal_probability_is_the_maximum_class_probability(monkeypatch):
    probabilities = [0.004, 0.996, 0.0]
    _use_model(monkeypatch, _ProbabilityModel(probabilities))
    category, confidence = predict_category("Library books are missing.")
    assert category == "Library"
    assert confidence == round(max(probabilities) * 100, 1)
    assert confidence == 99.6


def test_missing_model_or_vectorizer_has_no_invented_confidence(monkeypatch):
    monkeypatch.setattr(
        "ml.prediction.preprocess_pipeline", lambda text: "library wifi"
    )
    monkeypatch.setattr("ml.prediction.load_ml_assets", lambda: (None, _Vectorizer()))
    assert predict_category("Library wifi") == ("Other", None)

    monkeypatch.setattr(
        "ml.prediction.load_ml_assets",
        lambda: (_ProbabilityModel([0.5, 0.5, 0.0]), None),
    )
    assert predict_category("Library wifi") == ("Other", None)


def test_unsupported_method_does_not_turn_decision_scores_into_confidence(monkeypatch):
    _use_model(monkeypatch, _LabelOnlyModel())
    category, confidence = predict_category("The library is closed.")
    assert category == "Library"
    assert confidence is None


def test_saved_model_confidence_matches_its_own_probability():
    model, vectorizer = load_ml_assets()
    text = "The library wifi is not working."
    category, confidence = predict_category(text)
    probabilities = model.predict_proba(
        vectorizer.transform([preprocess_pipeline(text)])
    )[0]
    assert category == model.classes_[int(np.argmax(probabilities))]
    assert confidence == round(float(np.max(probabilities)) * 100, 1)
    assert isinstance(confidence, float)
