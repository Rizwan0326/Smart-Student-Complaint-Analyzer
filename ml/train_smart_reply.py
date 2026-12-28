"""Train the smart-reply SVM without touching earlier model files.

The confidence threshold is chosen on the validation split only. Held-out test
metrics are measured after that threshold is frozen. Naive Bayes and Logistic
Regression are trained on the same split for comparison.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from config import Config
from ml.smart_reply import (
    ALGORITHM_NAME,
    MODEL_VERSION,
    URGENT_INTENT,
    _safety_flag,
    review_flags,
    reset_smart_reply_cache,
    smart_reply_preprocess,
)

DATASET_PATH = Config.DATA_DIR / "smart_reply_dataset.csv"
THRESHOLD_GRID = [round(value, 2) for value in np.arange(0.20, 0.81, 0.05)]


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "id",
        "complaint_text",
        "response_intent",
        "language",
        "group_id",
        "split",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return frame


def assert_group_separation(frame: pd.DataFrame) -> None:
    grouped = frame.groupby("group_id")["split"].nunique()
    leaked = grouped[grouped > 1]
    if not leaked.empty:
        raise ValueError(f"Group leakage across splits: {list(leaked.index[:8])}")


def build_vectorizer() -> FeatureUnion:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word), ("char", char)])


def _metrics(y_true, y_pred, labels) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    micro = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    per_class = {}
    for index, label in enumerate(labels):
        per_class[label] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(micro[0]), 4),
        "recall": round(float(micro[1]), 4),
        "micro_f1": round(float(micro[2]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "weighted_f1": round(float(weighted[2]), 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": matrix.astype(int).tolist(),
        },
        "coverage": 1.0,
        "examples": int(len(y_true)),
    }


def _subset_metrics(frame, y_true, y_pred, labels, mask) -> dict:
    if int(np.sum(mask)) == 0:
        return {"examples": 0}
    subset_true = np.asarray(y_true)[mask]
    subset_pred = np.asarray(y_pred)[mask]
    present = [
        label
        for label in labels
        if label in set(subset_true) or label in set(subset_pred)
    ]
    metrics = _metrics(subset_true, subset_pred, present or labels)
    metrics["labels_evaluated"] = present
    return metrics


def _predict(model, features):
    return model.predict(features)


def _predict_proba(model, features):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features), dtype=float)
    scores = np.asarray(model.decision_function(features), dtype=float)
    if scores.ndim == 1:
        scores = np.vstack([-scores, scores]).T
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def select_threshold(y_true, probabilities, labels) -> tuple:
    """Choose a confidence threshold on validation predictions only."""
    predicted_index = np.argmax(probabilities, axis=1)
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(labels)[predicted_index]
    curves = []
    eligible = []
    for threshold in THRESHOLD_GRID:
        covered = confidence >= threshold
        coverage = float(np.mean(covered)) if len(covered) else 0.0
        if int(np.sum(covered)) == 0:
            covered_metrics = {"macro_f1": 0.0, "accuracy": 0.0}
        else:
            covered_metrics = _metrics(np.asarray(y_true)[covered], predicted[covered], labels)
        score = covered_metrics["macro_f1"] * coverage
        row = {
            "threshold": threshold,
            "coverage": round(coverage, 4),
            "covered_accuracy": covered_metrics["accuracy"],
            "covered_macro_f1": covered_metrics["macro_f1"],
            "score": round(score, 4),
        }
        curves.append(row)
        if coverage >= 0.80:
            eligible.append(row)
    pool = eligible or curves
    best = max(
        pool,
        key=lambda row: (row["covered_macro_f1"], row["coverage"], -row["threshold"]),
    )
    selected = float(best["threshold"] if best else 0.45)
    return selected, curves


def _dataset_stats(frame: pd.DataFrame) -> dict:
    return {
        "examples": int(len(frame)),
        "unique_texts": int(frame["complaint_text"].nunique()),
        "groups": int(frame["group_id"].nunique()),
        "splits": dict(Counter(frame["split"])),
        "languages": dict(Counter(frame["language"])),
        "intent_distribution": dict(Counter(frame["response_intent"])),
    }


def review_metrics(texts, truth, predicted, confidence, threshold):
    """Measure confidence coverage separately from the runtime review policy."""
    flags = [
        review_flags(label, score, threshold, _safety_flag(text))
        for text, label, score in zip(texts, predicted, confidence)
    ]
    urgent, manual = np.asarray(flags, dtype=bool).T
    expected = np.asarray(truth) == URGENT_INTENT
    covered = np.asarray(confidence) >= threshold
    return {
        "coverage": round(float(covered.mean()), 4),
        "below_threshold_rate": round(float((~covered).mean()), 4),
        "manual_review_rate": round(float(manual.mean()), 4),
        "manual_review_count": int(manual.sum()),
        "urgent_flag_count": int(urgent.sum()),
        "urgent_examples": int(expected.sum()),
        "urgent_flagged_correctly": int((urgent & expected).sum()),
        "urgent_false_positives": int((urgent & ~expected).sum()),
        "urgent_missed": int((~urgent & expected).sum()),
    }


def grouped_model_scores(train):
    """Fit vocabulary, IDF and balanced weights inside each training fold."""
    texts = train["complaint_text"].map(smart_reply_preprocess).to_numpy()
    labels = train["response_intent"].to_numpy()
    scores = {"naive_bayes": [], "logistic_regression": [], "linear_svm": []}
    folds = GroupKFold(n_splits=3).split(texts, labels, groups=train["group_id"])
    for fit, check in folds:
        vectorizer = build_vectorizer()
        x_fit = vectorizer.fit_transform(texts[fit])
        x_check = vectorizer.transform(texts[check])
        for name, estimator in (
            ("naive_bayes", MultinomialNB()),
            ("logistic_regression", LogisticRegression(
                max_iter=400, solver="lbfgs", class_weight="balanced", random_state=42
            )),
            ("linear_svm", LinearSVC(
                class_weight="balanced", random_state=42, max_iter=8000, dual="auto"
            )),
        ):
            kwargs = {}
            if name == "naive_bayes":
                kwargs["sample_weight"] = compute_sample_weight("balanced", labels[fit])
            estimator.fit(x_fit, labels[fit], **kwargs)
            scores[name].append(f1_score(
                labels[check], estimator.predict(x_check), average="macro", zero_division=0
            ))
    return {
        name: {
            "folds": len(values), "scoring": "f1_macro",
            "scores": [round(float(value), 4) for value in values],
            "mean_macro_f1": round(float(np.mean(values)), 4),
            "preprocessing": "TF-IDF fitted separately in each training fold",
        }
        for name, values in scores.items()
    }


# SMART-REPLY TRAINING PIPELINE: compare intent classifiers, calibrate the selected SVM, and save its artifacts.
def train_and_evaluate():
    frame = load_dataset()
    assert_group_separation(frame)
    encoder = LabelEncoder()
    encoder.fit(sorted(frame["response_intent"].unique()))
    labels = list(encoder.classes_)

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if train.empty or validation.empty or test.empty:
        raise RuntimeError("Train, validation, and test splits must all contain rows.")

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(
        [smart_reply_preprocess(text) for text in train["complaint_text"]]
    )
    x_val = vectorizer.transform(
        [smart_reply_preprocess(text) for text in validation["complaint_text"]]
    )
    x_test = vectorizer.transform(
        [smart_reply_preprocess(text) for text in test["complaint_text"]]
    )
    y_train = encoder.transform(train["response_intent"])
    y_val = encoder.transform(validation["response_intent"])
    y_test = encoder.transform(test["response_intent"])
    y_train_labels = train["response_intent"].to_numpy()
    y_val_labels = validation["response_intent"].to_numpy()
    y_test_labels = test["response_intent"].to_numpy()
    train_groups = train["group_id"].to_numpy()
    sample_weight = compute_sample_weight("balanced", y_train)

    naive_bayes = MultinomialNB()
    naive_bayes.fit(x_train, y_train, sample_weight=sample_weight)

    logistic = LogisticRegression(
        max_iter=400,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
    )
    logistic.fit(x_train, y_train)

    # Candidate smart-reply model; calibration below enables intent confidence scoring.
    linear_svm = LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=8000,
        dual="auto",
    )
    calibration_splits = list(
        GroupKFold(n_splits=3).split(x_train, y_train, groups=train_groups)
    )
    calibrated_svm = CalibratedClassifierCV(
        estimator=linear_svm,
        method="sigmoid",
        cv=calibration_splits,
    )
    calibrated_svm.fit(x_train, y_train)

    comparison = {}
    for name, model in (
        ("naive_bayes", naive_bayes),
        ("logistic_regression", logistic),
        ("linear_svm", calibrated_svm),
    ):
        comparison[name] = {
            "validation": _metrics(y_val_labels, encoder.inverse_transform(_predict(model, x_val)), labels),
            "test": _metrics(y_test_labels, encoder.inverse_transform(_predict(model, x_test)), labels),
        }

    val_proba = _predict_proba(calibrated_svm, x_val)
    threshold, curves = select_threshold(y_val_labels, val_proba, labels)

    started = time.perf_counter()
    test_pred = encoder.inverse_transform(_predict(calibrated_svm, x_test))
    elapsed = time.perf_counter() - started
    average_inference = round(elapsed / max(len(test), 1), 6)
    test_proba = _predict_proba(calibrated_svm, x_test)
    test_confidence = test_proba.max(axis=1)

    training_metrics = _metrics(
        y_train_labels,
        encoder.inverse_transform(_predict(calibrated_svm, x_train)),
        labels,
    )
    validation_metrics = _metrics(
        y_val_labels,
        encoder.inverse_transform(_predict(calibrated_svm, x_val)),
        labels,
    )
    test_metrics = _metrics(y_test_labels, test_pred, labels)
    test_metrics.update(review_metrics(
        test["complaint_text"], y_test_labels, test_pred, test_confidence, threshold
    ))

    language_metrics = {}
    for language in ("english", "roman", "mixed"):
        mask = test["language"].to_numpy() == language
        language_metrics[language] = _subset_metrics(
            test, y_test_labels, test_pred, labels, mask
        )

    cv_results = grouped_model_scores(train)
    stats = _dataset_stats(frame)
    training_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "model_version": MODEL_VERSION,
        "algorithm": ALGORITHM_NAME,
        "model_name": "Linear Support Vector Machine",
        "training_date": training_date,
        "dataset_size": stats["examples"],
        "dataset_statistics": stats,
        "intent_order": labels,
        "selected_threshold": threshold,
        "random_state": 42,
        "preprocessing": {
            "function": "smart_reply_preprocess",
            "keeps_negations": True,
            "word_ngrams": [1, 2],
            "char_ngrams": [3, 5],
            "fit_on": "train_only",
        },
        "calibration": {
            "method": "sigmoid",
            "cv": "GroupKFold(n_splits=3) on training groups only",
        },
        "note": (
            "This model recommends a response intent and a reviewed template. "
            "It is not a generative AI system and it does not send replies."
        ),
    }
    evaluation = {
        "model_version": MODEL_VERSION,
        "algorithm": ALGORITHM_NAME,
        "training_date": training_date,
        "dataset_size": stats["examples"],
        "dataset_statistics": stats,
        "selected_threshold": threshold,
        "threshold_curves": curves,
        "training": training_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "english_test": language_metrics.get("english"),
        "roman_urdu_test": language_metrics.get("roman"),
        "mixed_test": language_metrics.get("mixed"),
        "algorithm_comparison": comparison,
        "cross_validation": cv_results,
        "average_inference_time": average_inference,
        "limitations": [
            "The dataset is synthetic and is not a live campus sample.",
            "The model predicts a response intent, not a free-form generated reply.",
            "Confidence is a calibrated estimate and can still be wrong.",
            "Roman Urdu and mixed-language rows are fewer than a full campus sample.",
            "Feedback is stored for review and is not used to retrain automatically.",
        ],
        "note": "Training metrics are not test metrics. The threshold was selected on validation only.",
    }

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_svm, Config.MODELS_DIR / "smart_reply_svm.pkl")
    joblib.dump(vectorizer, Config.MODELS_DIR / "smart_reply_vectorizer.pkl")
    joblib.dump(encoder, Config.MODELS_DIR / "smart_reply_label_encoder.pkl")
    (Config.MODELS_DIR / "smart_reply_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (Config.MODELS_DIR / "smart_reply_evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )
    reset_smart_reply_cache()
    return evaluation


def main():
    evaluation = train_and_evaluate()
    summary = {
        "selected_threshold": evaluation["selected_threshold"],
        "validation_macro_f1": evaluation["validation"]["macro_f1"],
        "test_accuracy": evaluation["test"]["accuracy"],
        "test_macro_f1": evaluation["test"]["macro_f1"],
        "test_micro_f1": evaluation["test"]["micro_f1"],
        "english_macro_f1": evaluation["english_test"].get("macro_f1"),
        "roman_urdu_macro_f1": evaluation["roman_urdu_test"].get("macro_f1"),
        "mixed_macro_f1": evaluation["mixed_test"].get("macro_f1"),
        "naive_bayes_test_macro_f1": evaluation["algorithm_comparison"]["naive_bayes"]["test"]["macro_f1"],
        "logistic_regression_test_macro_f1": evaluation["algorithm_comparison"]["logistic_regression"]["test"]["macro_f1"],
        "linear_svm_test_macro_f1": evaluation["algorithm_comparison"]["linear_svm"]["test"]["macro_f1"],
        "average_inference_time": evaluation["average_inference_time"],
        "coverage": evaluation["test"]["coverage"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
