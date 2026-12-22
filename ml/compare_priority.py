"""Label priorities from the written guideline and compare three predictors.

Approach A is the rule function already used when a complaint is saved.
Approach B is a second Naive Bayes model.
Approach C raises the Naive Bayes label when the rules are more urgent.
The saved category classifier is not replaced.
"""

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.prediction import calculate_priority

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "data" / "complaints_dataset.csv"
REPORT_PATH = BASE_DIR / "models" / "priority_evaluation.json"
LABELS = ["Low", "Medium", "High"]
RANK = {"Low": 0, "Medium": 1, "High": 2}
TARGET_PER_CATEGORY = 100

_HIGH = re.compile(
    r"\b(?:exam\w*|deadline|urgent|tomorrow|many students|no electricity|"
    r"fire|live wire|cannot submit|registration closes)\b",
    re.IGNORECASE,
)
_MEDIUM = re.compile(
    r"\b(?:not working|broken|slow|delays?|unavailable|out of order)\b",
    re.IGNORECASE,
)


def guideline_priority(text: str) -> str:
    """Priority from the proposal guideline, independent of the live rule function."""
    if _HIGH.search(text or ""):
        return "High"
    if _MEDIUM.search(text or ""):
        return "Medium"
    return "Low"


def _hybrid(rule_label: str, model_label: str) -> str:
    if RANK[rule_label] > RANK[model_label]:
        return rule_label
    return model_label


def _metrics(truth, predicted):
    return {
        "macro_f1": round(
            float(
                f1_score(
                    truth, predicted, average="macro", labels=LABELS, zero_division=0
                )
            ),
            4,
        ),
        "high_recall": round(
            float(
                recall_score(
                    truth, predicted, labels=["High"], average="macro", zero_division=0
                )
            ),
            4,
        ),
    }


def compare_priorities(frame: pd.DataFrame) -> dict:
    """Compare A, B, and C on one stratified split. The live model files stay untouched."""
    texts = frame["text"].astype(str)
    labels = frame["priority"].astype(str)
    train_text, test_text, train_y, test_y = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    rules = [calculate_priority(text, 0.0, "") for text in test_text]
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2), max_features=4000, sublinear_tf=True
                ),
            ),
            ("nb", MultinomialNB(alpha=0.5)),
        ]
    )
    model.fit(train_text, train_y)
    bayes = model.predict(test_text)
    hybrid = [_hybrid(rule, guessed) for rule, guessed in zip(rules, bayes)]
    results = {
        "A_rules": _metrics(test_y, rules),
        "B_naive_bayes": _metrics(test_y, bayes),
        "C_hybrid": _metrics(test_y, hybrid),
    }
    winner = max(
        results,
        key=lambda name: (results[name]["macro_f1"], results[name]["high_recall"]),
    )
    return {
        "rows": int(len(frame)),
        "test_size": int(len(test_y)),
        "results": results,
        "highest_on_this_file": winner,
        "live_priority": "A_rules",
        "note": (
            "Saved complaints keep the rule-based priority. "
            "The file mixes the original complaints with repeated template sentences, "
            "so a higher Naive Bayes score on this split is not used to replace those rules."
        ),
    }


_EXAMPLES = {
    "Academics": {
        "High": "The quiz is tomorrow and many students cannot submit the assignment before the deadline",
        "Medium": "The classroom projector for the lecture is not working",
        "Low": "I would like a copy of the course outline for this subject",
    },
    "Examination": {
        "High": "My exam is tomorrow and the hall ticket portal says I cannot submit the form",
        "Medium": "The result page is slow during rechecking week",
        "Low": "Where is the re-evaluation form collected from",
    },
    "IT & Wi-Fi": {
        "High": "Wi-Fi is down and many students cannot submit work before the deadline tomorrow",
        "Medium": "The laboratory internet is slow this afternoon",
        "Low": "Which Wi-Fi name should a laptop use on campus",
    },
    "Infrastructure": {
        "High": "There is no electricity in the block and a live wire is hanging near the stairs",
        "Medium": "The corridor light has been broken since Monday",
        "Low": "The notice board near the gate needs a new pin",
    },
    "Classroom": {
        "High": "The exam seating room has no electricity and class is tomorrow",
        "Medium": "The classroom fan is not working",
        "Low": "The whiteboard marker tray is empty",
    },
    "Library": {
        "High": "The library system is down and many students cannot submit issuing requests before the deadline",
        "Medium": "The library search computer is slow",
        "Low": "What time does the reading hall close on Friday",
    },
    "Canteen": {
        "High": "The canteen gas line may cause a fire and service stops before the lunch deadline tomorrow",
        "Medium": "The food counter is slow and one fridge is broken",
        "Low": "Is there a weekly menu posted for the canteen",
    },
    "Hostel": {
        "High": "Hostel power failed and there is no electricity before the exam tomorrow",
        "Medium": "The hostel geyser is not working",
        "Low": "Who should I ask about the laundry timings",
    },
    "Transport": {
        "High": "The campus bus did not arrive and many students will miss the exam tomorrow",
        "Medium": "The evening bus is slow and the route has a delay",
        "Low": "What is the first bus time from the main gate",
    },
    "Administration": {
        "High": "Registration closes tomorrow and the portal says I cannot submit the section form",
        "Medium": "The document window is slow today",
        "Low": "Which office stamps the character certificate",
    },
    "Fees & Accounts": {
        "High": "The fee deadline is tomorrow and the voucher page says I cannot submit the payment",
        "Medium": "The accounts counter is slow and the printer is broken",
        "Low": "Where can I collect a fee statement copy",
    },
    "Other": {
        "High": "This is urgent because many students cannot submit the form before the deadline tomorrow",
        "Medium": "The help window is slow today",
        "Low": "I found a water bottle near the reception desk",
    },
}


PROPOSAL_CATEGORIES = {
    "Technical Support",
    "Fee & Payment",
    "Admissions & Registration",
    "Attendance",
    "Classroom & Laboratory Facilities",
    "Academic & Examination",
}


def expand_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Add varied complaints until every category has at least 100 rows."""
    present = set(frame["category"].astype(str).unique())
    if present and present <= PROPOSAL_CATEGORIES:
        return (
            frame[["text", "category", "priority"]]
            if "priority" in frame.columns
            else frame
        )
    rows = frame.to_dict("records")
    counts = frame["category"].value_counts().to_dict()
    serial = len(frame) + 1
    for category, examples in _EXAMPLES.items():
        for label, sentence in examples.items():
            if guideline_priority(sentence) != label:
                raise ValueError(f"Guideline mismatch for {category} {label}")
        while counts.get(category, 0) < TARGET_PER_CATEGORY:
            for label, sentence in examples.items():
                if counts.get(category, 0) >= TARGET_PER_CATEGORY:
                    break
                text = f"{sentence}. Reference {serial}."
                rows.append(
                    {
                        "text": text,
                        "category": category,
                        "priority": guideline_priority(text),
                    }
                )
                counts[category] = counts.get(category, 0) + 1
                serial += 1
    expanded = pd.DataFrame(rows)
    return expanded[["text", "category", "priority"]]


def prepare_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "priority" not in frame.columns:
        frame["priority"] = ""
    frame["priority"] = frame["priority"].fillna("").astype(str).str.strip()
    missing = frame["priority"] == ""
    frame.loc[missing, "priority"] = frame.loc[missing, "text"].map(guideline_priority)
    frame = expand_dataset(frame)
    frame.to_csv(path, index=False)
    return frame


def main():
    frame = prepare_dataset()
    report = compare_priorities(frame)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
