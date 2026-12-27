"""Compare TF-IDF and Sentence-BERT on the labelled similarity pairs.

Thresholds are chosen on the validation split only. The held-out test split
is scored after that choice. Existing category and spam models are not changed.
"""

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import Config
from ml.similarity import (
    SBERT_MODEL_VERSION,
    TFIDF_MODEL_VERSION,
    encode_texts,
    load_sentence_model,
    pairwise_score,
    reset_similarity_cache,
    sentence_model_error,
    sentence_model_name,
)

DATASET_PATH = Config.DATA_DIR / "semantic_similarity_evaluation.csv"
REPORT_PATH = Config.MODELS_DIR / "semantic_similarity_evaluation.json"
PROTECTED = {
    Config.MODELS_DIR / "complaint_classifier.pkl",
    Config.MODELS_DIR / "tfidf_vectorizer.pkl",
    Config.MODELS_DIR / "priority_classifier.pkl",
    Config.MODELS_DIR / "spam_classifier.pkl",
    Config.MODELS_DIR / "evaluation.json",
    Config.MODELS_DIR / "spam_evaluation.json",
}


def _protected_snapshot():
    snapshot = {}
    for path in PROTECTED:
        if path.exists():
            snapshot[str(path)] = (path.stat().st_mtime, path.stat().st_size)
    return snapshot


def _metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "labels": ["not_duplicate", "duplicate"],
            "matrix": matrix.tolist(),
        },
    }


def _score_pairs(frame, backend):
    scores = []
    started = time.perf_counter()
    for row in frame.itertuples(index=False):
        scores.append(pairwise_score(row.text_a, row.text_b, backend=backend) / 100.0)
    elapsed = time.perf_counter() - started
    average = elapsed / max(len(scores), 1)
    return scores, round(average, 4)


def _best_threshold(scores, labels):
    best = {"threshold": 0.5, "f1": -1.0}
    for step in range(10, 91):
        threshold = step / 100.0
        predicted = [1 if score >= threshold else 0 for score in scores]
        f1 = float(f1_score(labels, predicted, zero_division=0))
        if f1 > best["f1"] or (
            f1 == best["f1"] and threshold > best["threshold"]
        ):
            best = {"threshold": threshold, "f1": round(f1, 4)}
    return best


def evaluate():
    if not DATASET_PATH.exists():
        raise SystemExit(f"Dataset missing: {DATASET_PATH}")
    before = _protected_snapshot()
    frame = pd.read_csv(DATASET_PATH)
    validation = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()
    y_val = [1 if label == "duplicate" else 0 for label in validation["label"]]
    y_test = [1 if label == "duplicate" else 0 for label in test["label"]]

    reset_similarity_cache()
    tfidf_val, tfidf_val_time = _score_pairs(validation, "tfidf")
    tfidf_choice = _best_threshold(tfidf_val, y_val)
    tfidf_test, tfidf_test_time = _score_pairs(test, "tfidf")
    tfidf_pred = [
        1 if score >= tfidf_choice["threshold"] else 0 for score in tfidf_test
    ]

    sbert_available = load_sentence_model() is not None
    sbert_block = {
        "available": sbert_available,
        "error": sentence_model_error(),
        "model_name": sentence_model_name(),
        "model_version": SBERT_MODEL_VERSION,
    }
    selected = {"tfidf": tfidf_choice["threshold"], "sentence_bert": None}
    if sbert_available:
        sbert_val, sbert_val_time = _score_pairs(validation, "sentence-bert")
        sbert_choice = _best_threshold(sbert_val, y_val)
        sbert_test, sbert_test_time = _score_pairs(test, "sentence-bert")
        sbert_pred = [
            1 if score >= sbert_choice["threshold"] else 0 for score in sbert_test
        ]
        selected["sentence_bert"] = sbert_choice["threshold"]
        sbert_block.update(
            {
                "validation_threshold": sbert_choice["threshold"],
                "validation_f1": sbert_choice["f1"],
                "held_out": _metrics(y_test, sbert_pred),
                "average_inference_time_seconds": sbert_test_time,
                "validation_average_inference_time_seconds": sbert_val_time,
            }
        )
        encode_texts(["Campus WiFi is not working."], backend="sentence-bert")
    else:
        selected["sentence_bert"] = 0.70

    report = {
        "dataset": DATASET_PATH.name,
        "dataset_note": (
            "The evaluation file is synthetic. These scores describe that file "
            "and still need real-world validation."
        ),
        "rows": int(len(frame)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "split_note": "Thresholds were tuned on validation pairs only. Test sentences do not overlap validation sentences.",
        "score_note": "Similarity scores are cosine measurements, not calibrated probabilities.",
        "selected_thresholds": selected,
        "tfidf": {
            "model_version": TFIDF_MODEL_VERSION,
            "validation_threshold": tfidf_choice["threshold"],
            "validation_f1": tfidf_choice["f1"],
            "held_out": _metrics(y_test, tfidf_pred),
            "average_inference_time_seconds": tfidf_test_time,
            "validation_average_inference_time_seconds": tfidf_val_time,
        },
        "sentence_bert": sbert_block,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    after = _protected_snapshot()
    if after != before:
        raise SystemExit("A protected existing model file changed during evaluation.")
    print(json.dumps({
        "tfidf_threshold": selected["tfidf"],
        "sbert_threshold": selected["sentence_bert"],
        "tfidf_f1": report["tfidf"]["held_out"]["f1"],
        "sbert_f1": (sbert_block.get("held_out") or {}).get("f1"),
        "sbert_available": sbert_available,
    }, indent=2))
    return report


if __name__ == "__main__":
    evaluate()
