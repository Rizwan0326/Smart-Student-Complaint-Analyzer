"""Train the multi-label category model without touching earlier model files.

Thresholds are chosen on the validation split only. Held-out test metrics are
measured after those thresholds are frozen. Existing Naive Bayes files are read
for comparison and are never overwritten.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    hamming_loss,
    jaccard_score,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer

from config import Config
from ml.multilabel_detection import (
    ALGORITHM_NAME,
    MODEL_VERSION,
    multilabel_preprocess,
    official_categories,
    reset_multilabel_cache,
)
from ml.prediction import load_ml_assets, predict_category
from ml.preprocessing import ensure_nltk_resources

DATASET_PATH = Config.DATA_DIR / "multilabel_complaints.csv"
THRESHOLD_GRID = [round(value, 2) for value in np.arange(0.20, 0.81, 0.05)]


def _split_labels(value: str) -> list:
    return [item for item in str(value or "").split("|") if item]


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"id", "group_id", "text", "categories", "language", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    frame["label_list"] = frame["categories"].map(_split_labels)
    return frame


def assert_group_separation(frame: pd.DataFrame) -> None:
    grouped = frame.groupby("group_id")["split"].nunique()
    leaked = grouped[grouped > 1]
    if not leaked.empty:
        raise ValueError(f"Group leakage across splits: {list(leaked.index[:8])}")


def build_vectorizer() -> FeatureUnion:
    word = TfidfVectorizer(
        preprocessor=None,
        tokenizer=None,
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


def _predict_scores(model, vectorizer, texts):
    processed = [multilabel_preprocess(text) for text in texts]
    features = vectorizer.transform(processed)
    return np.asarray(model.predict_proba(features), dtype=float)


def _apply_thresholds(scores, categories, thresholds):
    binary = np.zeros_like(scores, dtype=int)
    for index, category in enumerate(categories):
        binary[:, index] = (scores[:, index] >= float(thresholds[category])).astype(int)
    return binary


def _safe_div(num, den):
    return float(num) / float(den) if den else 0.0


def multilabel_metrics(y_true, y_pred, categories, scores=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    micro = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_label = {}
    confusion = {}
    for index, category in enumerate(categories):
        truth = y_true[:, index]
        pred = y_pred[:, index]
        tp = int(np.sum((truth == 1) & (pred == 1)))
        fp = int(np.sum((truth == 0) & (pred == 1)))
        fn = int(np.sum((truth == 1) & (pred == 0)))
        tn = int(np.sum((truth == 0) & (pred == 0)))
        per_label[category] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        confusion[category] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    coverage = float(np.mean(np.sum(y_pred, axis=1) > 0)) if len(y_pred) else 0.0
    cardinality_true = float(np.mean(np.sum(y_true, axis=1))) if len(y_true) else 0.0
    cardinality_pred = float(np.mean(np.sum(y_pred, axis=1))) if len(y_pred) else 0.0
    return {
        "examples": int(len(y_true)),
        "micro_precision": round(float(micro[0]), 4),
        "micro_recall": round(float(micro[1]), 4),
        "micro_f1": round(float(micro[2]), 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 4),
        "exact_match": round(float(accuracy_score(y_true, y_pred)), 4),
        "jaccard": round(float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)), 4),
        "label_cardinality_true": round(cardinality_true, 4),
        "label_cardinality_pred": round(cardinality_pred, 4),
        "prediction_coverage": round(coverage, 4),
        "per_label": per_label,
        "confusion_matrices": confusion,
    }


def select_thresholds(y_true, scores, categories) -> dict:
    selected = {}
    curves = {}
    for index, category in enumerate(categories):
        truth = y_true[:, index]
        best = {"threshold": 0.50, "f1": -1.0, "precision": 0.0, "recall": 0.0}
        rows = []
        for threshold in THRESHOLD_GRID:
            pred = (scores[:, index] >= threshold).astype(int)
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth, pred, average="binary", zero_division=0
            )
            row = {
                "threshold": threshold,
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
            }
            rows.append(row)
            better = f1 > best["f1"] + 1e-9
            tied = abs(f1 - best["f1"]) <= 1e-9 and precision > best["precision"]
            if better or tied:
                best = {
                    "threshold": threshold,
                    "f1": float(f1),
                    "precision": float(precision),
                    "recall": float(recall),
                }
        selected[category] = float(best["threshold"])
        curves[category] = rows
    return selected, curves


def _subset_metrics(frame, y_true, y_pred, categories, mask) -> dict:
    if not np.any(mask):
        return {"examples": 0}
    return multilabel_metrics(y_true[mask], y_pred[mask], categories)


def _naive_bayes_predictions(texts, categories):
    model, vectorizer = load_ml_assets()
    rows = []
    primary = []
    for text in texts:
        category, _confidence = predict_category(text)
        primary.append(category)
        rows.append([1 if category == name else 0 for name in categories])
    return np.asarray(rows, dtype=int), primary, bool(model and vectorizer)


def _dataset_stats(frame: pd.DataFrame) -> dict:
    labels = Counter()
    combos = Counter()
    languages = Counter(frame["language"])
    splits = Counter(frame["split"])
    cardinality = Counter()
    for value in frame["categories"]:
        parts = _split_labels(value)
        cardinality[len(parts)] += 1
        combos["|".join(parts)] += 1
        for label in parts:
            labels[label] += 1
    return {
        "examples": int(len(frame)),
        "unique_texts": int(frame["text"].nunique()),
        "groups": int(frame["group_id"].nunique()),
        "splits": dict(splits),
        "languages": dict(languages),
        "category_distribution": dict(labels),
        "cardinality": {str(key): int(value) for key, value in sorted(cardinality.items())},
        "top_combinations": combos.most_common(20),
    }


def train_and_evaluate():
    ensure_nltk_resources()
    frame = load_dataset()
    assert_group_separation(frame)
    categories = official_categories()
    binarizer = MultiLabelBinarizer(classes=categories)
    binarizer.fit([categories])

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if train.empty or validation.empty or test.empty:
        raise RuntimeError("Train, validation, and test splits must all contain rows.")

    y_train = binarizer.transform(train["label_list"])
    y_val = binarizer.transform(validation["label_list"])
    y_test = binarizer.transform(test["label_list"])

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform([multilabel_preprocess(text) for text in train["text"]])
    # ML MODEL START: train a Logistic Regression classifier for each category.
    model = OneVsRestClassifier(
        LogisticRegression(
            max_iter=400,
            solver="liblinear",
            random_state=42,
        )
    )
    model.fit(x_train, y_train)

    val_scores = _predict_scores(model, vectorizer, validation["text"].tolist())
    thresholds, curves = select_thresholds(y_val, val_scores, categories)
    val_pred = _apply_thresholds(val_scores, categories, thresholds)
    validation_metrics = multilabel_metrics(y_val, val_pred, categories)

    started = time.perf_counter()
    test_scores = _predict_scores(model, vectorizer, test["text"].tolist())
    elapsed = time.perf_counter() - started
    average_inference = round(elapsed / max(len(test), 1), 4)
    test_pred = _apply_thresholds(test_scores, categories, thresholds)
    test_metrics = multilabel_metrics(y_test, test_pred, categories)

    language_metrics = {}
    for language in ("english", "roman_urdu", "mixed"):
        mask = test["language"].to_numpy() == language
        language_metrics[language] = _subset_metrics(test, y_test, test_pred, categories, mask)

    single_mask = np.sum(y_test, axis=1) == 1
    multi_mask = np.sum(y_test, axis=1) > 1
    issue_metrics = {
        "single_issue": _subset_metrics(test, y_test, test_pred, categories, single_mask),
        "multi_issue": _subset_metrics(test, y_test, test_pred, categories, multi_mask),
    }

    nb_pred, nb_primary, nb_available = _naive_bayes_predictions(test["text"].tolist(), categories)
    comparison = {
        "naive_bayes_available": nb_available,
        "note": (
            "Naive Bayes predicts one primary category. Multi-label metrics treat that "
            "single prediction as a one-hot label set on the same held-out examples."
        ),
    }
    if nb_available:
        comparison["naive_bayes"] = multilabel_metrics(y_test, nb_pred, categories)
        comparison["multilabel"] = test_metrics
        single_correct = 0
        single_total = int(np.sum(single_mask))
        for index, flag in enumerate(single_mask):
            if not flag:
                continue
            truth = categories[int(np.argmax(y_test[index]))]
            if nb_primary[index] == truth:
                single_correct += 1
        comparison["naive_bayes_single_issue_accuracy"] = round(
            _safe_div(single_correct, single_total), 4
        )
        ml_single_exact = 0
        for index, flag in enumerate(single_mask):
            if flag and np.array_equal(y_test[index], test_pred[index]):
                ml_single_exact += 1
        comparison["multilabel_single_issue_exact_match"] = round(
            _safe_div(ml_single_exact, single_total), 4
        )

    train_scores = _predict_scores(model, vectorizer, train["text"].tolist())
    train_pred = _apply_thresholds(train_scores, categories, thresholds)
    training_metrics = multilabel_metrics(y_train, train_pred, categories)

    stats = _dataset_stats(frame)
    training_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = {
        "model_version": MODEL_VERSION,
        "algorithm": ALGORITHM_NAME,
        "training_date": training_date,
        "category_order": categories,
        "dataset_size": stats["examples"],
        "dataset_statistics": stats,
        "preprocessing": {
            "function": "multilabel_preprocess",
            "keeps_negations": True,
            "word_ngrams": [1, 2],
            "char_ngrams": [3, 5],
            "fit_on": "train_only",
        },
        "thresholds": thresholds,
        "random_state": 42,
    }
    evaluation = {
        "model_version": MODEL_VERSION,
        "algorithm": ALGORITHM_NAME,
        "training_date": training_date,
        "dataset_size": stats["examples"],
        "dataset_statistics": stats,
        "selected_thresholds": thresholds,
        "threshold_curves": curves,
        "training": training_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "english_test": language_metrics.get("english"),
        "roman_urdu_test": language_metrics.get("roman_urdu"),
        "mixed_test": language_metrics.get("mixed"),
        "single_issue_test": issue_metrics["single_issue"],
        "multi_issue_test": issue_metrics["multi_issue"],
        "naive_bayes_comparison": comparison,
        "average_inference_time": average_inference,
        "limitations": [
            "The dataset is synthetic and is not a live campus sample.",
            "Independent category scores are not calibrated probabilities of a confirmed issue.",
            "Roman Urdu and mixed-language rows are fewer than English rows.",
            "The Naive Bayes model remains the stored primary category.",
            "A category is reported only when its score meets the validation threshold.",
        ],
        "note": "Training metrics are not test metrics. Thresholds were selected on validation only.",
    }

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, Config.MULTILABEL_MODEL_PATH)
    joblib.dump(vectorizer, Config.MULTILABEL_VECTORIZER_PATH)
    joblib.dump(binarizer, Config.MULTILABEL_BINARIZER_PATH)
    Config.MULTILABEL_THRESHOLDS_PATH.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    Config.MULTILABEL_EVALUATION_PATH.write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )
    reset_multilabel_cache()
    return evaluation


def main():
    evaluation = train_and_evaluate()
    summary = {
        "selected_thresholds": evaluation["selected_thresholds"],
        "validation_micro_f1": evaluation["validation"]["micro_f1"],
        "test_micro_f1": evaluation["test"]["micro_f1"],
        "test_macro_f1": evaluation["test"]["macro_f1"],
        "english_micro_f1": evaluation["english_test"].get("micro_f1"),
        "roman_urdu_micro_f1": evaluation["roman_urdu_test"].get("micro_f1"),
        "mixed_micro_f1": evaluation["mixed_test"].get("micro_f1"),
        "average_inference_time": evaluation["average_inference_time"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
