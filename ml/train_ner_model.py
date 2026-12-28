"""Train and evaluate the campus NER CRF model.

Hyperparameters are chosen on the validation split only.
The held-out test split is scored after that choice is frozen.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn_crfsuite

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.ner_detection import MODEL_VERSION, extract_entities, reset_ner_cache
from ml.ner_features import (
    ENTITY_LABELS,
    FEATURE_CONFIG,
    bio_to_entities,
    sentence_features,
    spans_to_bio,
    tokenize_with_offsets,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "ner_dataset.jsonl"
MODEL_PATH = ROOT / "models" / "ner_crf_model.pkl"
EVAL_PATH = ROOT / "models" / "ner_evaluation.json"
META_PATH = ROOT / "models" / "ner_metadata.json"

INITIAL_PARAMS = {
    "algorithm": "lbfgs",
    "c1": 0.1,
    "c2": 0.1,
    "max_iterations": 100,
    "all_possible_transitions": True,
}
SEARCH_GRID = [
    {"c1": 0.1, "c2": 0.1},
    {"c1": 0.05, "c2": 0.1},
    {"c1": 0.1, "c2": 0.05},
    {"c1": 0.2, "c2": 0.1},
]


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def assert_group_separation(rows: list[dict]) -> None:
    seen = {}
    for row in rows:
        previous = seen.get(row["group_id"])
        if previous and previous != row["split"]:
            raise ValueError(f"Group leakage: {row['group_id']}")
        seen[row["group_id"]] = row["split"]


def prepare_rows(rows: list[dict]) -> list[dict]:
    prepared = []
    for row in rows:
        tokens = tokenize_with_offsets(row["text"])
        prepared.append(
            {
                **row,
                "tokens": tokens,
                "features": sentence_features(tokens),
                "tags": spans_to_bio(tokens, row.get("entities") or []),
            }
        )
    return prepared


def _strict_key(entity):
    return (int(entity["start"]), int(entity["end"]), entity["label"])


def evaluate_entities(rows, predictor) -> dict:
    token_correct = 0
    token_total = 0
    exact_sentences = 0
    gold_total = 0
    pred_total = 0
    matched = 0
    per_label = {label: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for label in ENTITY_LABELS}
    missed = 0
    boundary = 0
    wrong_label = 0
    non_overlapping_fp = 0
    confusion = defaultdict(Counter)
    no_entity_total = 0
    no_entity_correct = 0
    started = time.perf_counter()
    predictions = 0

    for row in rows:
        gold = row.get("entities") or []
        predicted = predictor(row)
        predictions += 1
        gold_keys = {_strict_key(entity) for entity in gold}
        pred_keys = {_strict_key(entity) for entity in predicted}
        gold_total += len(gold_keys)
        pred_total += len(pred_keys)
        matched += len(gold_keys & pred_keys)
        if gold_keys == pred_keys:
            exact_sentences += 1
        if not gold:
            no_entity_total += 1
            if not pred_keys:
                no_entity_correct += 1
        for label in ENTITY_LABELS:
            gold_label = {key for key in gold_keys if key[2] == label}
            pred_label = {key for key in pred_keys if key[2] == label}
            per_label[label]["support"] += len(gold_label)
            per_label[label]["tp"] += len(gold_label & pred_label)
            per_label[label]["fp"] += len(pred_label - gold_label)
            per_label[label]["fn"] += len(gold_label - pred_label)
        unmatched_gold = [entity for entity in gold if _strict_key(entity) not in pred_keys]
        unmatched_pred = [entity for entity in predicted if _strict_key(entity) not in gold_keys]
        for entity in unmatched_gold:
            overlap = [
                other
                for other in unmatched_pred
                if other["start"] < entity["end"] and entity["start"] < other["end"]
            ]
            if not overlap:
                missed += 1
            elif any(other["label"] == entity["label"] for other in overlap):
                boundary += 1
            else:
                wrong_label += 1
        for entity in unmatched_pred:
            overlap = [
                other
                for other in unmatched_gold
                if other["start"] < entity["end"] and entity["start"] < other["end"]
            ]
            if not overlap:
                non_overlapping_fp += 1
        tokens = row.get("tokens") or tokenize_with_offsets(row["text"])
        gold_tags = row.get("tags") or spans_to_bio(tokens, gold)
        pred_tags = spans_to_bio(tokens, predicted)
        for gold_tag, pred_tag in zip(gold_tags, pred_tags):
            token_total += 1
            if gold_tag == pred_tag:
                token_correct += 1
            confusion[gold_tag][pred_tag] += 1

    precision = matched / pred_total if pred_total else 0.0
    recall = matched / gold_total if gold_total else 0.0
    micro = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    per_entity = {}
    f1_values = []
    for label, counts in per_label.items():
        p = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        r = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        f1 = (2 * p * r / (p + r)) if p + r else 0.0
        f1_values.append(f1)
        per_entity[label] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": counts["support"],
        }
    elapsed = time.perf_counter() - started
    labels = sorted({tag for row in confusion for tag in list(confusion[row]) + [row]})
    return {
        "examples": len(rows),
        "token_accuracy": round(token_correct / token_total, 4) if token_total else 0.0,
        "entity_precision": round(precision, 4),
        "entity_recall": round(recall, 4),
        "entity_micro_f1": round(micro, 4),
        "entity_macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else 0.0,
        "exact_sentence_match": round(exact_sentences / len(rows), 4) if rows else 0.0,
        "per_entity": per_entity,
        "missed_entities": missed,
        "incorrect_boundaries": boundary,
        "incorrect_classifications": wrong_label,
        "gold_entities": gold_total,
        "predicted_entities": pred_total,
        "true_positive_entities": matched,
        "false_positive_entities": pred_total - matched,
        "false_negative_entities": gold_total - matched,
        "non_overlapping_false_positives": non_overlapping_fp,
        "no_entity_examples": no_entity_total,
        "no_entity_exact": no_entity_correct,
        "average_inference_time": round(elapsed / predictions, 6) if predictions else 0.0,
        "confusion_matrix": {
            "labels": labels,
            "matrix": [[confusion[gold][pred] for pred in labels] for gold in labels],
        },
    }


# ML TRAINING START: fit the CRF sequence tagger on token features and BIO labels.
def train_crf(rows, params):
    model = sklearn_crfsuite.CRF(
        algorithm=params["algorithm"],
        c1=params["c1"],
        c2=params["c2"],
        max_iterations=params["max_iterations"],
        all_possible_transitions=params["all_possible_transitions"],
    )
    model.fit([row["features"] for row in rows], [row["tags"] for row in rows])
    return model


def crf_predictor(model):
    def predict(row):
        tags = model.predict_single(row["features"])
        return bio_to_entities(row["text"], row["tokens"], tags)

    return predict


class BaselineDetector:
    """Training-only gazetteer and pattern baseline used for comparison."""

    def __init__(self):
        self.phrases = {label: set() for label in ENTITY_LABELS}

    def fit(self, rows):
        for row in rows:
            for entity in row.get("entities") or []:
                self.phrases[entity["label"]].add(entity["text"])
        return self

    def predict_text(self, text):
        found = []
        occupied = []
        candidates = []
        for label, phrases in self.phrases.items():
            for phrase in phrases:
                start = 0
                while True:
                    index = text.find(phrase, start)
                    if index < 0:
                        break
                    candidates.append((index, index + len(phrase), label, phrase))
                    start = index + 1
        candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
        for start, end, label, phrase in candidates:
            if any(start < other_end and other_start < end for other_start, other_end in occupied):
                continue
            found.append({"start": start, "end": end, "label": label, "text": phrase})
            occupied.append((start, end))
        found.sort(key=lambda item: item["start"])
        return found


def _subset(rows, **filters):
    selected = rows
    for key, value in filters.items():
        selected = [row for row in selected if row.get(key) == value]
    return selected


def main():
    rows = load_dataset()
    assert_group_separation(rows)
    prepared = prepare_rows(rows)
    train_rows = [row for row in prepared if row["split"] == "train"]
    val_rows = [row for row in prepared if row["split"] == "validation"]
    test_rows = [row for row in prepared if row["split"] == "test"]

    best = None
    search_results = []
    for update in SEARCH_GRID:
        params = {**INITIAL_PARAMS, **update}
        model = train_crf(train_rows, params)
        metrics = evaluate_entities(val_rows, crf_predictor(model))
        search_results.append({"params": params, "validation_micro_f1": metrics["entity_micro_f1"]})
        if best is None or metrics["entity_micro_f1"] > best["score"]:
            best = {"params": params, "model": model, "score": metrics["entity_micro_f1"]}

    model = best["model"]
    baseline = BaselineDetector().fit(train_rows)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    reset_ner_cache()

    def live_predict(row):
        result = extract_entities(row["text"])
        if not result["model_available"]:
            raise RuntimeError("NER inference failed during evaluation.")
        return result["entities"]

    evaluation = {
        "model_version": MODEL_VERSION,
        "training": evaluate_entities(train_rows, crf_predictor(model)),
        "validation": evaluate_entities(val_rows, crf_predictor(model)),
        "test": evaluate_entities(test_rows, live_predict),
        "english_test": evaluate_entities(_subset(test_rows, language="english"), live_predict),
        "roman_urdu_test": evaluate_entities(_subset(test_rows, language="roman"), live_predict),
        "mixed_test": evaluate_entities(_subset(test_rows, language="mixed"), live_predict),
        "unseen_test": evaluate_entities(
            [row for row in test_rows if row.get("unseen_values")], live_predict
        ),
        "no_entity_test": evaluate_entities(
            [row for row in test_rows if not row.get("entities")], live_predict
        ),
        "baseline_test": evaluate_entities(test_rows, lambda row: baseline.predict_text(row["text"])),
        "hyperparameter_search": search_results,
        "selected_hyperparameters": best["params"],
        "note": "Hyperparameters were selected on validation only. Token accuracy is not the main metric.",
    }
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    metadata = {
        "model_version": MODEL_VERSION,
        "algorithm": "sklearn_crfsuite.CRF",
        "model_name": "Conditional Random Fields",
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_size": len(rows),
        "entity_labels": ENTITY_LABELS,
        "feature_configuration": FEATURE_CONFIG,
        "hyperparameters": best["params"],
        "splits": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        },
        "evaluation_metrics": {
            "test_micro_f1": evaluation["test"]["entity_micro_f1"],
            "test_macro_f1": evaluation["test"]["entity_macro_f1"],
            "baseline_micro_f1": evaluation["baseline_test"]["entity_micro_f1"],
        },
        "confidence": (
            "Entity confidence is the geometric mean of CRF token marginal scores. "
            "These scores are uncalibrated."
        ),
        "note": "This model extracts entities. It does not change complaint routing.",
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected": best["params"],
        "validation_micro_f1": evaluation["validation"]["entity_micro_f1"],
        "test_micro_f1": evaluation["test"]["entity_micro_f1"],
        "test_macro_f1": evaluation["test"]["entity_macro_f1"],
        "baseline_micro_f1": evaluation["baseline_test"]["entity_micro_f1"],
        "model_bytes": MODEL_PATH.stat().st_size,
    }, indent=2))


if __name__ == "__main__":
    main()
