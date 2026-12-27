"""Train the Random Forest spam detector. Existing category models are not touched."""

import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedShuffleSplit

from config import Config
from ml.spam_features import SPAM_LABELS, SPAM_MODEL_VERSION, fit_feature_bundle, transform_texts

DATASET_PATH = Config.DATA_DIR / "spam_detection_dataset.csv"
MODEL_PATH = Config.MODELS_DIR / "spam_classifier.pkl"
VECTORIZER_PATH = Config.MODELS_DIR / "spam_vectorizer.pkl"
REPORT_PATH = Config.MODELS_DIR / "spam_evaluation.json"
PROTECTED = {
    Config.MODELS_DIR / "complaint_classifier.pkl",
    Config.MODELS_DIR / "tfidf_vectorizer.pkl",
    Config.MODELS_DIR / "priority_classifier.pkl",
    Config.MODELS_DIR / "priority_vectorizer.pkl",
    Config.MODELS_DIR / "evaluation.json",
}


def _tokens(text):
    return set(re.findall(r"[a-z0-9']+", (text or "").lower()))


def near_duplicate_groups(texts, labels, threshold=0.86):
    """Keep near-duplicate rows in one group so they cannot leak across the split."""
    parent = list(range(len(texts)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    token_sets = [_tokens(text) for text in texts]
    by_label = defaultdict(list)
    for index, label in enumerate(labels):
        by_label[label].append(index)

    for indexes in by_label.values():
        for offset, left in enumerate(indexes):
            left_tokens = token_sets[left]
            if not left_tokens:
                continue
            for right in indexes[offset + 1 :]:
                right_tokens = token_sets[right]
                if not right_tokens:
                    continue
                overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
                if overlap >= threshold:
                    union(left, right)
    groups = defaultdict(list)
    for index in range(len(texts)):
        groups[find(index)].append(index)
    return list(groups.values())


def grouped_split(texts, labels, test_size=0.2, random_state=42):
    groups = near_duplicate_groups(texts, labels)
    group_labels = []
    for group in groups:
        counts = defaultdict(int)
        for index in group:
            counts[labels[index]] += 1
        group_labels.append(max(counts, key=counts.get))

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    group_indexes = np.arange(len(groups))
    train_groups, test_groups = next(splitter.split(group_indexes, group_labels))
    train_idx = [index for group_id in train_groups for index in groups[group_id]]
    test_idx = [index for group_id in test_groups for index in groups[group_id]]
    return np.array(train_idx), np.array(test_idx), len(groups)


def _protected_snapshot():
    snapshot = {}
    for path in PROTECTED:
        if path.exists():
            snapshot[str(path)] = (path.stat().st_mtime, path.stat().st_size)
    return snapshot


def train():
    if not DATASET_PATH.exists():
        raise SystemExit(f"Dataset missing: {DATASET_PATH}")
    before = _protected_snapshot()
    frame = pd.read_csv(DATASET_PATH)
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(str)
    unknown = sorted(set(frame["label"]) - set(SPAM_LABELS))
    if unknown:
        raise SystemExit(f"Unexpected labels: {unknown}")

    texts = frame["text"].tolist()
    labels = frame["label"].tolist()
    train_idx, test_idx, group_count = grouped_split(texts, labels)
    train_texts = [texts[index] for index in train_idx]
    test_texts = [texts[index] for index in test_idx]
    y_train = [labels[index] for index in train_idx]
    y_test = [labels[index] for index in test_idx]

    bundle, x_train = fit_feature_bundle(train_texts)
    x_test = transform_texts(bundle, test_texts)
    # ML MODEL START: train the Random Forest spam/irrelevant-text classifier.
    classifier = RandomForestClassifier(
        n_estimators=220,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        min_samples_leaf=1,
    )
    classifier.fit(x_train, y_train)
    predicted = classifier.predict(x_test)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predicted, labels=list(SPAM_LABELS), zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test, predicted, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_test, predicted, labels=list(SPAM_LABELS))
    report = classification_report(
        y_test,
        predicted,
        labels=list(SPAM_LABELS),
        output_dict=True,
        zero_division=0,
    )
    genuine_as_spam = int(
        sum(
            1
            for truth, guess in zip(y_test, predicted)
            if truth == "genuine" and guess == "spam"
        )
    )
    genuine_as_other = int(
        sum(
            1
            for truth, guess in zip(y_test, predicted)
            if truth == "genuine" and guess != "genuine"
        )
    )

    evaluation = {
        "model": "Random Forest",
        "model_version": SPAM_MODEL_VERSION,
        "dataset": str(DATASET_PATH.name),
        "dataset_note": (
            "The training file is synthetic. These scores describe that file "
            "and still need real-world validation."
        ),
        "rows": int(len(frame)),
        "label_counts": frame["label"].value_counts().to_dict(),
        "split": (
            "stratified 80/20, random_state 42, near-duplicate groups kept "
            "in the same split, vectorizers fit on training rows only"
        ),
        "near_duplicate_groups": int(group_count),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "confusion_matrix": {
            "labels": list(SPAM_LABELS),
            "matrix": matrix.tolist(),
        },
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index, label in enumerate(SPAM_LABELS)
        },
        "classification_report": report,
        "genuine_misclassified_as_spam": genuine_as_spam,
        "genuine_misclassified_as_non_genuine": genuine_as_other,
        "features": [
            "TF-IDF word unigrams and bigrams",
            "TF-IDF character n-grams",
            "text length",
            "repeated character ratio",
            "unique word ratio",
            "numeric character ratio",
            "special character ratio",
        ],
    }

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, MODEL_PATH)
    joblib.dump(bundle, VECTORIZER_PATH)
    REPORT_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    after = _protected_snapshot()
    if after != before:
        raise SystemExit("A protected existing model file changed during spam training.")
    print(json.dumps({
        "train_size": evaluation["train_size"],
        "test_size": evaluation["test_size"],
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["macro_f1"],
        "genuine_misclassified_as_spam": genuine_as_spam,
    }, indent=2))
    return evaluation


if __name__ == "__main__":
    train()
