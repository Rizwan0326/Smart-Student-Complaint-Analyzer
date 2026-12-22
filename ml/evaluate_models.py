"""Compare Logistic Regression, Naive Bayes, and Linear SVM on a held-out split.

The vectorizer is fit on the training rows only. Metrics written to
models/evaluation.json come from this run. The saved classifier is replaced
only when another model beats logistic regression by at least 0.01 weighted F1.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import Config
from ml.preprocessing import ensure_nltk_resources, preprocess_pipeline


def evaluate():
    ensure_nltk_resources()
    df = pd.read_csv(Config.DATASET_PATH)
    df["clean_text"] = df["text"].astype(str).apply(preprocess_pipeline)
    df = df[df["clean_text"].str.strip() != ""]
    counts = df["category"].value_counts().to_dict()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["category"],
        test_size=0.20,
        random_state=42,
        stratify=df["category"],
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=4000, sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(
            C=2.5, max_iter=1000, solver="lbfgs", random_state=42
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Linear SVM": LinearSVC(C=1.0, max_iter=2000, random_state=42),
    }
    results = []
    fitted = {}
    for name, clf in candidates.items():
        clf.fit(X_train_vec, y_train)
        fitted[name] = clf
        predicted = clf.predict(X_test_vec)
        accuracy = accuracy_score(y_test, predicted)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predicted, average="weighted", zero_division=0
        )
        results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
            }
        )

    logistic_f1 = next(
        row["f1"] for row in results if row["model"] == "Logistic Regression"
    )
    best = max(results, key=lambda row: row["f1"])
    selected = "Logistic Regression"
    replaced = False
    if best["model"] != "Logistic Regression" and best["f1"] >= logistic_f1 + 0.01:
        selected = best["model"]
        Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted[selected], Config.MODEL_PATH)
        joblib.dump(vectorizer, Config.VECTORIZER_PATH)
        replaced = True

    winner = fitted[selected]
    labels = list(winner.classes_)
    matrix = confusion_matrix(
        y_test, winner.predict(X_test_vec), labels=labels
    ).tolist()
    report = {
        "rows": int(len(df)),
        "categories": counts,
        "test_size": int(len(y_test)),
        "split": "stratified 80/20, random_state 42, vectorizer fit on training rows only",
        "results": results,
        "selected": selected,
        "replaced_saved_model": replaced,
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix,
        "note": (
            "Scores are weighted averages on the held-out split. "
            "The dataset is a small hand-written campus set, so these scores describe that file only."
        ),
    }
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (Config.MODELS_DIR / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "rows",
                    "test_size",
                    "results",
                    "selected",
                    "replaced_saved_model",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    evaluate()
