"""Complaint classification, priority calculation, department mapping, and full pipeline inference."""

import json
import os
import re
import joblib
import numpy as np
from pathlib import Path
from config import Config
from ml.preprocessing import preprocess_pipeline, extract_keywords
from ml.sentiment import analyze_sentiment
from ml.spam_detection import detect_spam

# Configurable Department Mapping
# The six categories and offices named in the project proposal.
CATEGORY_DEPARTMENT_MAP = {
    "Technical Support": "IT Department",
    "Fee & Payment": "Finance / Accounts Office",
    "Admissions & Registration": "Admissions & Registration Office",
    "Attendance": "Academic Affairs / Department Office",
    "Classroom & Laboratory Facilities": "Facilities & Maintenance",
    "Academic & Examination": "Examination Section",
}

# Whole words and phrases. A category name or a negative sentiment score is not enough.
_SAFETY_PATTERNS = [
    r"\blive\s+wires?\b",
    r"\bexposed\s+(?:live\s+)?wires?\b",
    r"\bwires?\b.{0,20}\bexposed\b",
    r"\belectric(?:al)?\s+shocks?\b",
    r"\bsparking\b",
    r"\bsparks?\b",
    r"\bfire\b",
    r"\bsmoke\b",
    r"\bgas\s+leaks?\b",
    r"\bcollaps(?:e|ed|ing)\b",
    r"\b(ceiling|roof|building|wall|structure)\b.{0,30}\b(falling|fell)\b",
    r"\b(falling|fell)\b.{0,30}\b(ceiling|roof|building|wall|structure)\b",
    r"\btrapped\b",
    r"\binjured\b",
    r"\bbleeding\b",
    r"\bhazards?\b",
    r"\bdangerous\b",
    r"\bunsafe\b",
]

_OUTAGE_PATTERNS = [
    r"\bno\s+drinking\s+water\b",
    r"\bdrinking\s+water\b.{0,30}\b(unavailable|not\s+available|finished|gone)\b",
    r"\bwater\s+supply\b.{0,30}\b(unavailable|not\s+working|stopped|none)\b",
    r"\bno\s+water\s+supply\b",
    r"\belectricity\s+outage\b",
    r"\bno\s+electricity\b",
    r"\belectricity\b.{0,25}\b(unavailable|not\s+working|gone)\b",
    r"\bpower\s+(outage|cut|failure)\b",
    r"\b(wi-?fi|internet|connectivity)\b.{0,40}\b(not\s+working|unavailable|down|disconnected)\b",
    r"\bno\s+(?:internet|wi-?fi|wifi)\s+connection\b",
    r"\b(examination|exam)\s+portal\b.{0,30}\b(down|unavailable|not\s+working|crashed)\b",
    r"\b(cannot|can't|unable\s+to)\s+download\s+hall\s+tickets?\b",
    r"\bhall\s+tickets?\b.{0,40}\b(inaccessible|unavailable)\b",
    r"\b(cannot|can't|unable\s+to)\b.{0,40}\bdeadline\b",
]

_MEDIUM_PATTERNS = [
    r"\bbroken\b",
    r"\bdamaged\b",
    r"\bslow\b",
    r"\bdelays?\b",
    r"\bdelayed\b",
    r"\bnot\s+working\b",
    r"\bnot\s+functioning\b",
    r"\bstopped\s+working\b",
    r"\bleak(?:ing|age)\b",
    r"\bunhygienic\b",
    r"\bout\s+of\s+order\b",
]

_RESOLUTION_PATTERNS = [
    r"\bfixed\b",
    r"\brestored\b",
    r"\bworking\s+properly(?:\s+now)?\b",
    r"\b(?:issue|problem|outage)\s+(?:has\s+been\s+|was\s+|is\s+)?resolved\b",
    r"\b(?:has\s+been|was|is)\s+resolved\b",
]

_NEGATION_RE = re.compile(
    r"\b(no|not|never|without|isn'?t|aren'?t|wasn'?t|weren'?t)\b",
    re.IGNORECASE,
)
_HISTORICAL_RE = re.compile(
    r"\b(yesterday|last\s+night|last\s+week|last\s+month|last\s+year|ago)\b",
    re.IGNORECASE,
)

# Cached model & vectorizer
_MODEL = None
_VECTORIZER = None


# ML MODEL START: load the saved complaint-category classifier and TF-IDF vectorizer.
def load_ml_assets():
    """Load and cache the trained ML model and TF-IDF vectorizer."""
    global _MODEL, _VECTORIZER
    if _MODEL is None and Config.MODEL_PATH.exists():
        try:
            _MODEL = joblib.load(Config.MODEL_PATH)
        except Exception:
            _MODEL = None

    if _VECTORIZER is None and Config.VECTORIZER_PATH.exists():
        try:
            _VECTORIZER = joblib.load(Config.VECTORIZER_PATH)
        except Exception:
            _VECTORIZER = None

    return _MODEL, _VECTORIZER


def _clauses(text: str) -> list:
    parts = re.split(r"[.!?]+|\s+\bbut\b\s+", text, flags=re.IGNORECASE)
    return [part.strip() for part in parts if part.strip()]


def _is_negated(clause: str, start: int) -> bool:
    window = clause[max(0, start - 40) : start]
    return _NEGATION_RE.search(window) is not None


def _is_historical(clause: str) -> bool:
    """A past incident that the text does not describe as still happening."""
    if re.search(
        r"\b(still|currently|right\s+now|ongoing)\b", clause, flags=re.IGNORECASE
    ):
        return False
    return bool(
        re.search(r"\bwas\b", clause, flags=re.IGNORECASE)
        and _HISTORICAL_RE.search(clause)
    )


def _matching_phrases(clause: str, patterns: list) -> list:
    found = []
    for pattern in patterns:
        for match in re.finditer(pattern, clause, flags=re.IGNORECASE):
            if _is_negated(clause, match.start()):
                continue
            found.append(match.group(0).lower())
    return found


def _phrase_list(phrases: list) -> str:
    unique = sorted(set(phrases))
    return ", ".join(unique[:5])


def has_present_safety_risk(text: str, extra_patterns=()) -> bool:
    """Check hazard wording separately from non-safety reasons for High priority."""
    patterns = [*_SAFETY_PATTERNS, *extra_patterns]
    return any(
        _matching_phrases(clause, patterns)
        for clause in _clauses(text or "")
        if not _is_historical(clause) and not _matching_phrases(clause, _RESOLUTION_PATTERNS)
    )


def assess_priority(text: str, sentiment_score: float, category: str) -> tuple:
    """Return (priority, reason) from present, unresolved complaint wording.

    `category` is accepted so existing callers stay compatible. Infrastructure,
    Hostel, Examination, and IT & Wi-Fi do not raise priority by themselves.
    Sentiment is mentioned only when an unresolved fault was already found.
    """
    safety = []
    outages = []
    faults = []
    resolutions = []
    for clause in _clauses(text or ""):
        clause_resolutions = _matching_phrases(clause, _RESOLUTION_PATTERNS)
        if clause_resolutions:
            resolutions.extend(clause_resolutions)
            continue
        if _is_historical(clause):
            continue
        safety.extend(_matching_phrases(clause, _SAFETY_PATTERNS))
        outages.extend(_matching_phrases(clause, _OUTAGE_PATTERNS))
        faults.extend(_matching_phrases(clause, _MEDIUM_PATTERNS))

    if resolutions:
        outages = []
        faults = []

    if safety or outages:
        shown = _phrase_list(safety + outages)
        return (
            "High",
            f"High because of a present safety risk, essential outage, or exam disruption: {shown}.",
        )

    if faults:
        shown = _phrase_list(faults)
        reason = f"Medium because of an unresolved operational fault: {shown}."
        if sentiment_score < -0.10:
            reason += f" The sentiment score {sentiment_score} supports the fault and does not raise it to High."
        return "Medium", reason

    if resolutions:
        shown = _phrase_list(resolutions)
        return (
            "Low",
            f"Low because the complaint describes a resolved problem: {shown}.",
        )

    return (
        "Low",
        "Low because no present safety risk, essential outage, exam disruption, or unresolved operational fault was found.",
    )


def calculate_priority(text: str, sentiment_score: float, category: str) -> str:
    """Determine priority (High, Medium, Low) using the rule checks in assess_priority."""
    return assess_priority(text, sentiment_score, category)[0]


# Classroom complaints about the room or its equipment, not about teaching.
_CLASSROOM_MAINTENANCE_PATTERNS = [
    r"\bprojectors?\b",
    r"\bacs?\b",
    r"\bair\s*condition(?:er|ers|ing)?\b",
    r"\bfans?\b",
    r"\bwiring\b",
    r"\bwires?\b",
    r"\belectrical\b",
    r"\belectricity\b",
    r"\bequipment\b",
]


def _classroom_needs_maintenance(text: str) -> bool:
    return any(
        re.search(pattern, text or "", flags=re.IGNORECASE)
        for pattern in _CLASSROOM_MAINTENANCE_PATTERNS
    )


def assign_department(category: str, text: str) -> str:
    """Map a category through the built-in table when no database is available.

    Live requests use the renamed office stored in the database. This function
    remains the fallback for training scripts and other standalone calls.
    """
    del text
    return CATEGORY_DEPARTMENT_MAP.get(category, "Admissions & Registration Office")


def routed_department(category: str, text: str) -> str:
    """Prefer the administrator's current office name for this category."""
    try:
        from flask import has_app_context

        if has_app_context():
            from app.offices import department_for_category

            return department_for_category(category)
    except Exception:
        pass
    return assign_department(category, text)


_PRIORITY_RANK = {"Low": 0, "Medium": 1, "High": 2}
_PRIORITY_MODEL = None
_PRIORITY_VECTORIZER = None
_PRIORITY_LOADED = False


# ML MODEL START: load and run the saved Naive Bayes priority classifier.
def _predict_priority_model(text: str):
    """Return the saved priority Naive Bayes label, or None when it is absent."""
    global _PRIORITY_MODEL, _PRIORITY_VECTORIZER, _PRIORITY_LOADED
    if not _PRIORITY_LOADED:
        _PRIORITY_LOADED = True
        model_path = Config.MODELS_DIR / "priority_classifier.pkl"
        vectorizer_path = Config.MODELS_DIR / "priority_vectorizer.pkl"
        if model_path.exists() and vectorizer_path.exists():
            try:
                _PRIORITY_MODEL = joblib.load(model_path)
                _PRIORITY_VECTORIZER = joblib.load(vectorizer_path)
            except Exception:
                _PRIORITY_MODEL = None
                _PRIORITY_VECTORIZER = None
    if _PRIORITY_MODEL is None or _PRIORITY_VECTORIZER is None:
        return None
    processed = preprocess_pipeline(text)
    if not processed:
        return None
    try:
        return str(
            _PRIORITY_MODEL.predict(_PRIORITY_VECTORIZER.transform([processed]))[0]
        )
    except Exception:
        return None


def chosen_priority(text: str, sentiment_score: float, category: str) -> tuple:
    """Use the priority method selected after comparing rules, Naive Bayes, and the hybrid."""
    rule, reason = assess_priority(text, sentiment_score, category)
    choice_path = Config.MODELS_DIR / "priority_choice.json"
    if not choice_path.exists():
        return rule, reason
    try:
        choice = json.loads(choice_path.read_text(encoding="utf-8")).get(
            "selected", "A_rules"
        )
    except Exception:
        return rule, reason
    if choice == "A_rules":
        return rule, reason
    guessed = _predict_priority_model(text)
    if guessed not in _PRIORITY_RANK:
        return rule, reason
    if choice == "C_hybrid":
        if _PRIORITY_RANK[rule] > _PRIORITY_RANK[guessed]:
            return rule, reason
        if guessed == rule:
            return rule, reason
        return (
            guessed,
            f"{guessed} because the priority model raised the urgency above the rule result.",
        )
    return (
        guessed,
        f"{guessed} because the priority Naive Bayes model selected it on the labelled complaints.",
    )


def predict_category(text: str) -> tuple:
    """
    Predict the complaint category and, when the model exposes class
    probabilities, the largest probability as a percentage.

    The saved classifier is Multinomial Naive Bayes. Confidence is
    max(predict_proba) * 100, rounded to one decimal. It is not lifted
    to 40 or capped at 99.9.
    A model that only has decision scores does not receive a confidence
    percentage. Those scores are not calibrated probabilities.
    Returns: (category: str, confidence: float or None)
    """
    # MODEL INFERENCE START: preprocess and classify with the saved category model.
    model, vectorizer = load_ml_assets()
    processed_text = preprocess_pipeline(text)

    if not model or not vectorizer or not processed_text:
        return "Other", None

    try:
        vec = vectorizer.transform([processed_text])
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vec)[0]
            max_idx = int(np.argmax(probabilities))
            category = model.classes_[max_idx]
            confidence = round(float(probabilities[max_idx]) * 100, 1)
            return category, confidence
        if hasattr(model, "predict"):
            predicted = model.predict(vec)[0]
            return predicted, None
        return "Other", None
    except Exception as e:
        print(f"Prediction error: {e}")
        return "Other", None


# NLP PIPELINE START: combine category, sentiment, priority, routing, spam,
# emotion, and multi-label inference into one complaint analysis result.
def analyze_complaint(text: str, *, include_emotion=True) -> dict:
    """
    Full End-to-End NLP Pipeline:
    1. Preprocessing & Lemmatization
    2. Category Classification
    3. Model Confidence Score
    4. Sentiment Analysis & Polarity
    5. Priority Calculation
    6. Department Recommendation
    7. Keyword Extraction
    """
    if not text or not text.strip():
        return {
            "category": "Other",
            "confidence": 0.0,
            "sentiment": "Neutral",
            "sentiment_score": 0.0,
            "priority": "Low",
            "department": "General Administration",
            "keywords": [],
            "summary": "",
            "priority_reason": "Low because the complaint text is empty.",
            "explanation": {
                "category": "Other",
                "confidence": 0.0,
                "important_words": [],
                "method": "empty_text",
                "priority_reason": "Low because the complaint text is empty.",
                "department_reason": "General Administration is used when there is no complaint text.",
            },
            "spam": detect_spam(text),
            "emotion": _emotion_result(text) if include_emotion else None,
            "multilabel": _multilabel_result(text, existing_primary="Other"),
        }

    # Core pipeline: run primary category classification, then sentiment and priority.
    category, confidence = predict_category(text)
    sentiment_result = analyze_sentiment(text)
    sentiment_label = sentiment_result["sentiment"]
    sentiment_score = sentiment_result["score"]
    priority, priority_reason = chosen_priority(text, sentiment_score, category)
    department = routed_department(category, text)
    keywords = extract_keywords(text, top_n=5)

    explanation = {}
    summary = ""
    try:
        from ml.explain import explain_prediction

        explanation = explain_prediction(
            text,
            category,
            confidence,
            sentiment_label,
            sentiment_score,
            priority,
            priority_reason,
            department,
            keywords,
        )
    except Exception as exc:
        print(f"Explanation skipped: {exc}")
        explanation = {
            "category": category,
            "confidence": confidence,
            "important_words": [],
            "sentiment": sentiment_label,
            "priority": priority,
            "priority_reason": priority_reason,
            "department": department,
            "method": "unavailable",
            "note": "The explanation could not be built. The complaint classification was still saved.",
        }
    try:
        from ml.summarize import summarize_complaint

        summary = summarize_complaint(text)
    except Exception as exc:
        print(f"Summary skipped: {exc}")
        summary = ""

    # Specialist model stage: add spam, emotion, and multi-label outputs independently.
    try:
        spam = detect_spam(text)
    except Exception as exc:
        print(f"Spam detection skipped: {exc}")
        spam = {
            "label": "not_analyzed",
            "confidence": 0.0,
            "needs_review": True,
            "reason": "The spam detection model is unavailable.",
            "model_available": False,
        }

    return {
        "category": category,
        "confidence": confidence,
        "sentiment": sentiment_label,
        "sentiment_score": sentiment_score,
        "priority": priority,
        "priority_reason": priority_reason,
        "department": department,
        "keywords": keywords,
        "summary": summary,
        "explanation": explanation,
        "spam": spam,
        "emotion": _emotion_result(text) if include_emotion else None,
        "multilabel": _multilabel_result(text, existing_primary=category),
    }


# SPECIALIST MODEL PIPELINE: add independent category labels without replacing the primary label.
def _multilabel_result(text: str, existing_primary: str = None) -> dict:
    """Multi-label categories stay separate from the stored primary category."""
    try:
        from ml.multilabel_detection import detect_multiple_categories

        return detect_multiple_categories(text, existing_primary=existing_primary)
    except Exception as exc:
        print(f"Multi-label detection skipped: {exc}")
        return {
            "detected_categories": [],
            "primary_predicted_category": None,
            "additional_categories": [],
            "category_scores": {},
            "category_thresholds": {},
            "suggested_departments": {},
            "detected_count": 0,
            "multi_category": False,
            "needs_manual_review": True,
            "model_available": False,
            "model_version": None,
            "inference_time": 0.0,
            "analysis_status": "model_unavailable",
            "reason": "Multi-label category detection is unavailable.",
            "primary_disagreement": False,
            "existing_primary_category": existing_primary,
        }


# SPECIALIST MODEL PIPELINE: analyze emotion separately from category and priority.
def _emotion_result(text: str) -> dict:
    """Emotion detection stays separate from category, priority, and status."""
    try:
        from ml.emotion_detection import analyze_emotions

        return analyze_emotions(text)
    except Exception as exc:
        print(f"Emotion detection skipped: {exc}")
        return {
            "primary_emotion": None,
            "primary_score": None,
            "secondary_emotions": [],
            "all_scores": {},
            "model_name": None,
            "model_version": None,
            "model_available": False,
            "analysis_status": "model_unavailable",
            "language_status": "unknown",
            "uncertainty": "high",
            "inference_time": 0.0,
            "needs_review": True,
            "reason": "Emotion detection is unavailable.",
        }
