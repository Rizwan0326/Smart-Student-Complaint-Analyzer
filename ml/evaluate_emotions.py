"""Evaluate the local emotion model on the independent campus dataset."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

from ml.emotion_detection import (
    analyze_emotions_batch,
    _select_emotions,
    load_emotion_model,
    model_info,
    reset_emotion_cache,
    supported_labels,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "emotion_evaluation.csv"
OUTPUT_PATH = ROOT / "models" / "emotion_evaluation.json"


def load_rows(path: Path = DATA_PATH) -> list:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _label_list(value: str) -> list:
    return [item.strip() for item in (value or "").split("|") if item.strip()]


def _binarize(rows, labels, predictions):
    y_true = []
    y_pred = []
    for row, predicted in zip(rows, predictions):
        truth = set(_label_list(row["labels"]))
        y_true.append([1 if label in truth else 0 for label in labels])
        y_pred.append([1 if label in predicted else 0 for label in labels])
    return y_true, y_pred


def _predicted_labels(result, threshold):
    # Never reuse a decision made with the previously saved threshold.
    if result.get("analysis_status") == "model_unavailable":
        raise RuntimeError("Emotion inference failed. Keeping the previous evaluation.")
    primary, _, secondary, _ = _select_emotions(result.get("all_scores") or {}, threshold)
    return [primary] + [item["label"] for item in secondary] if primary else []


def _metrics(rows, labels, predictions):
    if not rows:
        return {}
    y_true, y_pred = _binarize(rows, labels, predictions)
    per_label = {}
    support = {}
    for index, label in enumerate(labels):
        true_col = [row[index] for row in y_true]
        pred_col = [row[index] for row in y_pred]
        support[label] = int(sum(true_col))
        per_label[label] = {
            "precision": round(float(precision_score(true_col, pred_col, zero_division=0)), 4),
            "recall": round(float(recall_score(true_col, pred_col, zero_division=0)), 4),
            "f1": round(float(f1_score(true_col, pred_col, zero_division=0)), 4),
            "support": support[label],
        }
    exact = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred) / len(y_true)
    coverage = sum(1 for pred in predictions if pred) / len(predictions)
    return {
        "examples": len(rows),
        "micro_precision": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 4),
        "exact_match": round(float(exact), 4),
        "prediction_coverage": round(float(coverage), 4),
        "per_label": per_label,
        "support": support,
    }


def select_threshold(rows, labels):
    candidates = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    best = None
    scored = []
    raw_results = analyze_emotions_batch([row["text"] for row in rows])
    for threshold in candidates:
        predictions = [_predicted_labels(result, threshold) for result in raw_results]
        metrics = _metrics(rows, labels, predictions)
        scored.append({"threshold": threshold, "micro_f1": metrics.get("micro_f1", 0.0)})
        if best is None or metrics.get("micro_f1", 0.0) > best["micro_f1"]:
            best = {"threshold": threshold, "micro_f1": metrics.get("micro_f1", 0.0)}
    return best, scored, raw_results


def evaluate(save=True) -> dict:
    reset_emotion_cache()
    rows = load_rows()
    model = load_emotion_model()
    if model is None:
        raise RuntimeError("Local emotion model unavailable. Keeping the previous evaluation.")
    labels = supported_labels()
    validation = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    if not validation or not test or {r["group_id"] for r in validation} & {r["group_id"] for r in test}:
        raise ValueError("Use nonempty, disjoint validation and test groups.")
    selected, threshold_scores, validation_raw = select_threshold(validation, labels)
    threshold = selected["threshold"]
    val_pred = [_predicted_labels(result, threshold) for result in validation_raw]
    started = time.perf_counter()
    test_raw = analyze_emotions_batch([row["text"] for row in test])
    latency = (time.perf_counter() - started) / len(test)
    test_pred = [_predicted_labels(result, threshold) for result in test_raw]
    english = [row for row in test if row["language"] == "english"]
    roman = [row for row in test if row["language"] == "roman_urdu"]
    mixed = [row for row in test if row["language"] == "mixed"]
    english_pred = [pred for row, pred in zip(test, test_pred) if row["language"] == "english"]
    roman_pred = [pred for row, pred in zip(test, test_pred) if row["language"] == "roman_urdu"]
    mixed_pred = [pred for row, pred in zip(test, test_pred) if row["language"] == "mixed"]
    info = model_info()
    report = {
        "model_name": info["model_name"],
        "model_version": info["model_version"],
        "architecture": info["architecture"],
        "available": info["available"],
        "labels": labels,
        "selected_threshold": threshold,
        "threshold_search": threshold_scores,
        "validation": _metrics(validation, labels, val_pred),
        "test": _metrics(test, labels, test_pred),
        "english_test": _metrics(english, labels, english_pred),
        "roman_urdu_test": _metrics(roman, labels, roman_pred),
        "mixed_test": _metrics(mixed, labels, mixed_pred),
        "average_inference_time": round(latency, 4),
        "validation_examples": len(validation),
        "test_examples": len(test),
        "dataset_examples": len(rows),
        "notes": (
            "Synthetic campus examples. Threshold chosen on the validation split only. "
            "Aggregate scores include abstentions. Roman Urdu and mixed text are unsupported. "
            "Time is the batch average per held-out example, including language filtering."
        ),
    }
    if save:
        OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps({key: result[key] for key in ("selected_threshold", "test", "english_test", "roman_urdu_test", "average_inference_time")}, indent=2))
