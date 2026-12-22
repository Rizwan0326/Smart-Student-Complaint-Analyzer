"""Sentiment analysis using NLTK VADER plus campus-complaint context.

`score` is the final polarity used by the app and may be adjusted when a
current service problem, or a clearly resolved problem, is detected.
`pos`, `neu`, and `neg` stay the original VADER proportions. They are not
rewritten to match the adjusted score.
"""

import re

from nltk.sentiment.vader import SentimentIntensityAnalyzer

from ml.preprocessing import ensure_nltk_resources

ensure_nltk_resources()

_VADER_ANALYZER = None

# A match counts only when this window before it does not cancel the phrase.
_NEGATION_RE = re.compile(
    r"\b(not|no|never|without|nothing|isn'?t|aren'?t|wasn'?t|weren'?t|"
    r"don'?t|doesn'?t|didn'?t|cannot|can'?t)\b"
)

# Current facility or service problems. Bare words such as "down" or "slow"
# are omitted because they also appear in ordinary sentences.
GRIEVANCE_DEFICIENCY_PATTERNS = [
    r"\bunavailable\b",
    r"\bnot\s+available\b",
    r"\bcannot\s+access\b",
    r"\bcan'?t\s+access\b",
    r"\bunable\s+to\s+access\b",
    r"\bstopped\s+working\b",
    r"\bnot\s+functioning\b",
    r"\bnot\s+working\b",
    r"\bno\s+connection\b",
    r"\bdisconnected\b",
    r"\bout\s+of\s+order\b",
    r"\bservice\s+down\b",
    r"\bwater\s+shortage\b",
    r"\belectricity\s+outage\b",
    r"\bbroken\b",
    r"\bdamaged\b",
    r"\bleaking\b",
    r"\bleakage\b",
    r"\bunhygienic\b",
    r"\bunfair\b",
    r"\bovercharged\b",
    r"\bdelayed\b",
    r"\bterrible\b",
    r"\bno\s+(ac|fan|fans|water|electricity|light|lights|wifi|internet|"
    r"chair|chairs|bench|benches|audio|mic|projector)\b",
]

# The problem is described as already fixed, or the service is working.
_RESOLUTION_PATTERNS = [
    r"\bworking\s+properly\b",
    r"\bworking\s+(fine|well)\b",
    r"\bworks\s+(properly|fine|well)\b",
    r"\bnow\s+working\b",
    r"\bthank\s+you\s+for\s+fixing\b",
    r"\bthanks\s+for\s+fixing\b",
    r"\b(has\s+been|was|is|were|got)\s+fixed\b",
    r"\bfixed\s+the\s+(issue|problem)\b",
    r"\b(issue|problem)\s+(is|was|has\s+been)\s+resolved\b",
    r"\bresolved\s+the\s+(issue|problem)\b",
]

_PRAISE_RE = re.compile(r"\b(excellent|great|wonderful|helpful)\b")


def get_vader_analyzer():
    """Lazy initialize and cache the VADER SentimentIntensityAnalyzer."""
    global _VADER_ANALYZER
    if _VADER_ANALYZER is None:
        try:
            _VADER_ANALYZER = SentimentIntensityAnalyzer()
        except Exception:
            _VADER_ANALYZER = None
    return _VADER_ANALYZER


def _is_negated(text: str, start: int) -> bool:
    window = text[max(0, start - 48) : start]
    return _NEGATION_RE.search(window) is not None


def _active_deficiency_count(text: str) -> int:
    """Count distinct deficiency phrases that are not negated."""
    count = 0
    for pattern in GRIEVANCE_DEFICIENCY_PATTERNS:
        matched = False
        for match in re.finditer(pattern, text):
            if not _is_negated(text, match.start()):
                matched = True
                break
        if matched:
            count += 1
    return count


def _has_resolution(text: str) -> bool:
    return any(re.search(pattern, text) for pattern in _RESOLUTION_PATTERNS)


def _label(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, round(float(value), 2)))


def _adjusted_score(compound: float, text: str) -> float:
    """Move only the final score. Leave VADER's pos, neu, and neg untouched."""
    deficiencies = _active_deficiency_count(text)
    resolved = _has_resolution(text)
    if resolved:
        # A fixed problem may still mention the old fault. Do not keep that negative.
        if deficiencies and compound < 0.05:
            return 0.2
        return compound
    if deficiencies and compound > -0.05:
        # Polite words such as please, kindly, and thank you can hide a real complaint.
        adjusted = -0.25 - (0.1 * (deficiencies - 1))
        return max(-0.8, adjusted)
    return compound


def _fallback_sentiment(text: str) -> dict:
    """Used when VADER cannot be loaded. Same phrases, no invented VADER parts."""
    deficiencies = _active_deficiency_count(text)
    resolved = _has_resolution(text)
    if deficiencies and not resolved:
        score = round(max(-0.8, -0.25 - (0.1 * (deficiencies - 1))), 2)
        neg = _clamp_unit(0.2 + (0.1 * (deficiencies - 1)))
        neu = _clamp_unit(1.0 - neg)
        return {
            "sentiment": "Negative",
            "score": score,
            "pos": 0.0,
            "neu": neu,
            "neg": neg,
        }
    if resolved or _PRAISE_RE.search(text):
        return {
            "sentiment": "Positive",
            "score": 0.4,
            "pos": 0.5,
            "neu": 0.5,
            "neg": 0.0,
        }
    return {
        "sentiment": "Neutral",
        "score": 0.0,
        "pos": 0.0,
        "neu": 1.0,
        "neg": 0.0,
    }


def analyze_sentiment(text: str) -> dict:
    """
    Analyze complaint text with VADER and domain context.

    Returns:
        dict: {
            'sentiment': 'Positive' | 'Neutral' | 'Negative',
            'score': float (-1.0 to 1.0), adjusted final polarity,
            'pos': float, original VADER proportion when VADER ran,
            'neu': float,
            'neg': float
        }
    """
    if not text or not text.strip():
        return {
            "sentiment": "Neutral",
            "score": 0.0,
            "pos": 0.0,
            "neu": 1.0,
            "neg": 0.0,
        }

    lower_text = text.lower()
    analyzer = get_vader_analyzer()
    if analyzer is None:
        return _fallback_sentiment(lower_text)

    try:
        scores = analyzer.polarity_scores(text)
    except Exception:
        return _fallback_sentiment(lower_text)

    compound = _adjusted_score(float(scores["compound"]), lower_text)
    compound = max(-1.0, min(1.0, round(compound, 2)))
    return {
        "sentiment": _label(compound),
        "score": compound,
        "pos": _clamp_unit(scores["pos"]),
        "neu": _clamp_unit(scores["neu"]),
        "neg": _clamp_unit(scores["neg"]),
    }
