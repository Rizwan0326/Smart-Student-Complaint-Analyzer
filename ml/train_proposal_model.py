"""Build the six-category dataset and save the proposal Naive Bayes model.

The previous CSV is copied aside once. Existing complaint rows in the database
are not read or changed. Metrics are computed, not assumed.
"""

import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import Config
from ml.compare_priority import compare_priorities, guideline_priority
from ml.preprocessing import ensure_nltk_resources, preprocess_pipeline

LABELS = ["Low", "Medium", "High"]
SUBJECTS = {
    "Technical Support": [
        "The campus Wi-Fi connection",
        "The student portal password reset",
        "The LMS login page",
        "The laboratory computer network",
        "The university email inbox",
        "The computer lab internet",
        "The online lecture bandwidth",
        "The campus router",
    ],
    "Fee & Payment": [
        "The semester tuition voucher",
        "The paid challan receipt",
        "The accounts refund request",
        "The late fee on my challan",
        "The duplicate tuition payment",
        "The scholarship amount on the fee portal",
        "The bank payment sent to the accounts office",
        "The fine waiver request",
    ],
    "Admissions & Registration": [
        "My course registration",
        "The section change request",
        "The admission document verification",
        "The enrolment form",
        "The clash between two registered sections",
        "The migration certificate submission",
        "The add and drop registration",
        "The new student enrolment file",
    ],
    "Attendance": [
        "My lecture attendance",
        "The shortage percentage",
        "The absent mark for Monday",
        "The eligibility attendance count",
        "The laboratory attendance sheet",
        "The attendance after medical leave",
        "The biometric attendance record",
        "The attendance shown by the department",
    ],
    "Classroom & Laboratory Facilities": [
        "The classroom projector",
        "The laboratory air conditioner",
        "The classroom ceiling fan",
        "The broken laboratory stool",
        "The whiteboard in the classroom",
        "The microscope in the biology laboratory",
        "The classroom benches",
        "The power socket beside the laboratory bench",
    ],
    "Academic & Examination": [
        "My midterm result",
        "The hall ticket download",
        "The exam timetable clash",
        "The re-evaluation application",
        "The transcript request",
        "The grade entered for Mathematics",
        "The final exam seating plan",
        "The marks compared with the answer script",
    ],
}
HIGH = [
    "has failed and many students cannot continue before the deadline tomorrow",
    "stopped, and many students cannot submit work before the deadline tomorrow",
    "is urgent because the deadline is tomorrow and many students are waiting",
    "is blocked tonight, so many students cannot finish before the deadline tomorrow",
]
MEDIUM = [
    "is not working for the second day",
    "is slow and people are waiting",
    "is broken and needs a repair visit",
    "is unavailable during the working day",
    "has a delay since yesterday",
]
LOW = [
    "Who should I ask about {subject}?",
    "I need the usual contact for {subject}.",
    "Please explain the normal process for {subject}.",
    "Where is the ordinary information about {subject} posted?",
]
SAFETY = [
    (
        "Classroom & Laboratory Facilities",
        "A live wire is exposed beside the laboratory bench and it is dangerous before the deadline tomorrow.",
    ),
    (
        "Classroom & Laboratory Facilities",
        "There is no electricity in the classroom and many students cannot continue before the exam tomorrow.",
    ),
    (
        "Technical Support",
        "The exam portal is down and many students cannot submit the form before the deadline tomorrow.",
    ),
    (
        "Academic & Examination",
        "The hall ticket link crashed and many students cannot download it before the exam tomorrow.",
    ),
    (
        "Fee & Payment",
        "The fee challan page failed and many students cannot pay before the deadline tomorrow.",
    ),
    (
        "Attendance",
        "Attendance was wiped before the eligibility deadline tomorrow and many students are blocked.",
    ),
    (
        "Admissions & Registration",
        "Registration closes tomorrow and many students cannot submit the section form.",
    ),
]


def build_frame() -> pd.DataFrame:
    rows = []
    for category, subjects in SUBJECTS.items():
        for subject in subjects:
            for clause in HIGH:
                text = f"{subject} {clause}."
                rows.append(
                    {
                        "text": text,
                        "category": category,
                        "priority": guideline_priority(text),
                    }
                )
            for clause in MEDIUM:
                text = f"{subject} {clause}."
                rows.append(
                    {
                        "text": text,
                        "category": category,
                        "priority": guideline_priority(text),
                    }
                )
            for template in LOW:
                text = template.format(subject=subject.lower())
                rows.append(
                    {
                        "text": text,
                        "category": category,
                        "priority": guideline_priority(text),
                    }
                )
    for category, text in SAFETY:
        rows.append(
            {"text": text, "category": category, "priority": guideline_priority(text)}
        )
    frame = pd.DataFrame(rows)
    counts = frame["category"].value_counts()
    if counts.min() < 100:
        raise SystemExit(f"A category has fewer than 100 rows: {counts.to_dict()}")
    mismatched = frame["priority"] != frame["text"].map(guideline_priority)
    if mismatched.any():
        raise SystemExit("A generated row does not match the labelling guideline.")
    return frame


def _metrics(truth, predicted, labels):
    accuracy = accuracy_score(truth, predicted)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        truth, predicted, average="macro", labels=labels, zero_division=0
    )
    per_class = classification_report(
        truth, predicted, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f), 4),
        "per_class": {
            label: {
                "precision": round(float(per_class[label]["precision"]), 4),
                "recall": round(float(per_class[label]["recall"]), 4),
                "f1": round(float(per_class[label]["f1-score"]), 4),
                "support": int(per_class[label]["support"]),
            }
            for label in labels
        },
    }


def train_category(frame: pd.DataFrame) -> dict:
    ensure_nltk_resources()
    cleaned = frame["text"].astype(str).map(preprocess_pipeline)
    labels = frame["category"].astype(str)
    label_names = sorted(labels.unique())
    train_text, test_text, train_y, test_y = train_test_split(
        cleaned, labels, test_size=0.20, random_state=42, stratify=labels
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=4000, sublinear_tf=True, min_df=1
    )
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    # ML MODEL START: train the Naive Bayes complaint-category classifier.
    classifier = MultinomialNB(alpha=0.5)
    classifier.fit(x_train, train_y)
    predicted = classifier.predict(x_test)
    held_out = _metrics(test_y, predicted, label_names)
    matrix = confusion_matrix(test_y, predicted, labels=label_names).tolist()

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), max_features=4000, sublinear_tf=True, min_df=1
                ),
            ),
            ("nb", MultinomialNB(alpha=0.5)),
        ]
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, cleaned, labels, cv=folds, scoring="f1_macro")

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, Config.MODEL_PATH)
    joblib.dump(vectorizer, Config.VECTORIZER_PATH)
    return {
        "model": "Multinomial Naive Bayes",
        "rows": int(len(frame)),
        "categories": frame["category"].value_counts().sort_index().to_dict(),
        "test_size": int(len(test_y)),
        "split": "stratified 80/20, random_state 42, vectorizer fit on training rows only",
        "held_out": held_out,
        "confusion_matrix_labels": label_names,
        "confusion_matrix": matrix,
        "cross_validation": {
            "folds": 5,
            "scoring": "f1_macro",
            "scores": [round(float(score), 4) for score in cv_scores],
            "mean_macro_f1": round(float(cv_scores.mean()), 4),
        },
    }


def _select_priority(report: dict) -> str:
    results = report["results"]
    rule_recall = results["A_rules"]["high_recall"]
    eligible = {
        name: scores
        for name, scores in results.items()
        if scores["high_recall"] + 1e-9 >= rule_recall
    }
    pool = eligible or results
    return max(
        pool, key=lambda name: (pool[name]["macro_f1"], pool[name]["high_recall"])
    )


def train_priority(frame: pd.DataFrame) -> dict:
    report = compare_priorities(frame)
    selected = _select_priority(report)
    report["selected"] = selected
    cleaned = frame["text"].astype(str).map(preprocess_pipeline)
    labels = frame["priority"].astype(str)
    train_text, _, train_y, _ = train_test_split(
        cleaned, labels, test_size=0.20, random_state=42, stratify=labels
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=4000, sublinear_tf=True, min_df=1
    )
    # ML MODEL START: train the Naive Bayes priority classifier.
    classifier = MultinomialNB(alpha=0.5)
    classifier.fit(vectorizer.fit_transform(train_text), train_y)
    joblib.dump(classifier, Config.MODELS_DIR / "priority_classifier.pkl")
    joblib.dump(vectorizer, Config.MODELS_DIR / "priority_vectorizer.pkl")
    choice = {
        "selected": selected,
        "results": report["results"],
        "rows": report["rows"],
        "test_size": report["test_size"],
    }
    (Config.MODELS_DIR / "priority_choice.json").write_text(
        json.dumps(choice, indent=2), encoding="utf-8"
    )
    (Config.MODELS_DIR / "priority_evaluation.json").write_text(
        json.dumps(choice, indent=2), encoding="utf-8"
    )
    return choice


def main():
    source = Config.DATASET_PATH
    backup = source.with_name("complaints_dataset_12cat.csv")
    if source.exists() and not backup.exists():
        shutil.copy2(source, backup)
    frame = build_frame()
    frame.to_csv(source, index=False)
    category_report = train_category(frame)
    priority_report = train_priority(frame)
    category_report["priority_method"] = priority_report["selected"]
    category_report["priority_results"] = priority_report["results"]
    (Config.MODELS_DIR / "evaluation.json").write_text(
        json.dumps(category_report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "rows": category_report["rows"],
                "macro_f1": category_report["held_out"]["macro_f1"],
                "cv_macro_f1": category_report["cross_validation"]["mean_macro_f1"],
                "priority": priority_report["selected"],
                "priority_results": priority_report["results"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
