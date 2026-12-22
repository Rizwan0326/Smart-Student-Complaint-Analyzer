"""Unit tests for NLP preprocessing, sentiment analysis, priority heuristics, and classification."""

import pytest
from ml.preprocessing import (
    clean_text,
    tokenize_text,
    remove_stopwords,
    lemmatize_tokens,
    preprocess_pipeline,
    extract_keywords,
)
from ml.sentiment import analyze_sentiment, get_vader_analyzer
from ml.prediction import calculate_priority, analyze_complaint


def test_clean_text():
    raw = "The Wi-Fi in http://college.edu Library is NOT working!! 123"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "123" not in cleaned
    assert cleaned.islower()
    assert "library" in cleaned


def test_preprocessing_pipeline():
    text = "The professors are canceling classes without notices"
    processed = preprocess_pipeline(text)
    assert isinstance(processed, str)
    assert len(processed) > 0
    # Stopword 'are' should be removed
    assert "are" not in processed.split()


def _assert_components(result):
    assert -1.0 <= result["score"] <= 1.0
    assert 0.0 <= result["pos"] <= 1.0
    assert 0.0 <= result["neu"] <= 1.0
    assert 0.0 <= result["neg"] <= 1.0


def test_sentiment_analysis():
    # Negative test
    neg_res = analyze_sentiment(
        "The food served in the mess was terrible and unhygienic."
    )
    assert neg_res["sentiment"] == "Negative"
    assert neg_res["score"] < 0
    _assert_components(neg_res)

    # Positive test
    pos_res = analyze_sentiment("The new library facilities are excellent and helpful.")
    assert pos_res["sentiment"] == "Positive"
    assert pos_res["score"] > 0
    _assert_components(pos_res)

    # Neutral test
    neu_res = analyze_sentiment("Library is on the second floor.")
    assert neu_res["sentiment"] == "Neutral"
    _assert_components(neu_res)


def test_domain_complaints_stay_negative_when_worded_politely():
    samples = [
        "The library Wi-Fi has been unavailable since this morning. Students cannot access online study materials. Please resolve this issue urgently.",
        "The classroom fans are not working.",
        "The water supply is unavailable.",
        "Please kindly look into the hostel water shortage. Thank you.",
    ]
    for text in samples:
        result = analyze_sentiment(text)
        assert result["sentiment"] == "Negative", text
        assert result["score"] <= -0.05
        _assert_components(result)


def test_adjusted_score_does_not_rewrite_vader_components():
    text = (
        "The library Wi-Fi has been unavailable since this morning. "
        "Students cannot access online study materials. Please resolve this issue urgently."
    )
    result = analyze_sentiment(text)
    raw = get_vader_analyzer().polarity_scores(text)
    assert result["sentiment"] == "Negative"
    assert result["score"] < 0
    assert raw["compound"] > 0
    assert result["pos"] == round(raw["pos"], 2)
    assert result["neu"] == round(raw["neu"], 2)
    assert result["neg"] == round(raw["neg"], 2)
    assert result["neg"] < 0.4


def test_resolved_and_positive_feedback_stay_positive():
    samples = [
        "The library Wi-Fi is working properly. Thank you for fixing the issue.",
        "The new library facilities are excellent.",
        "The Wi-Fi was unavailable yesterday, but it is working properly now. Thank you for fixing the issue.",
        "Nothing is broken. The fans are working properly.",
    ]
    for text in samples:
        result = analyze_sentiment(text)
        assert result["sentiment"] == "Positive", text
        assert result["score"] >= 0.05
        _assert_components(result)


def test_neutral_schedule_notice():
    result = analyze_sentiment("The library will open at 8 AM tomorrow.")
    assert result["sentiment"] == "Neutral"
    assert result["score"] == 0.0
    _assert_components(result)


def test_empty_sentiment_input():
    for text in ("", "   "):
        result = analyze_sentiment(text)
        assert result == {
            "sentiment": "Neutral",
            "score": 0.0,
            "pos": 0.0,
            "neu": 1.0,
            "neg": 0.0,
        }


def test_vader_unavailable_uses_the_same_phrases(monkeypatch):
    monkeypatch.setattr("ml.sentiment.get_vader_analyzer", lambda: None)

    negative = analyze_sentiment("The water supply is unavailable.")
    assert negative["sentiment"] == "Negative"
    assert negative["score"] <= -0.05
    _assert_components(negative)

    polite_complaint = analyze_sentiment(
        "The classroom fans are not working. Please kindly resolve this. Thank you."
    )
    assert polite_complaint["sentiment"] == "Negative"

    positive = analyze_sentiment(
        "The library Wi-Fi is working properly. Thank you for fixing the issue."
    )
    assert positive["sentiment"] == "Positive"

    praise = analyze_sentiment("The new library facilities are excellent.")
    assert praise["sentiment"] == "Positive"

    neutral = analyze_sentiment("The library will open at 8 AM tomorrow.")
    assert neutral["sentiment"] == "Neutral"

    assert analyze_sentiment("   ")["sentiment"] == "Neutral"


def test_priority_calculation():
    # Emergency keyword -> High
    high_prio = calculate_priority(
        "Emergency fire hazard in chemistry lab!", -0.7, "Infrastructure"
    )
    assert high_prio == "High"

    # Urgent electricity spark -> High
    spark_prio = calculate_priority(
        "Electrical wires are sparking near room 102", -0.5, "Classroom"
    )
    assert spark_prio == "High"

    # Mild/Neutral issue -> Low
    low_prio = calculate_priority(
        "General suggestion to add a suggestion box in corridor", 0.1, "Other"
    )
    assert low_prio == "Low"


def test_priority_uses_context_not_category_or_sentiment_alone():
    cases = [
        (
            "The exam timetable is only an example for new students.",
            -0.8,
            "Examination",
            "Low",
        ),
        ("When is the next exam scheduled?", -0.8, "Examination", "Low"),
        (
            "There is no fire. This is only a question about library hours.",
            -0.8,
            "Library",
            "Low",
        ),
        (
            "The Wi-Fi was not working yesterday, but it is working properly now.",
            -0.8,
            "IT & Wi-Fi",
            "Low",
        ),
        ("The hostel water supply was restored this morning.", -0.8, "Hostel", "Low"),
        ("A live wire is exposed in classroom 12.", 0.2, "Classroom", "High"),
        ("There is a gas leak near the canteen kitchen.", 0.2, "Canteen", "High"),
        ("No drinking water in the hostel since last night.", 0.2, "Hostel", "High"),
        (
            "The final examination portal is down and students cannot download hall tickets before the deadline.",
            0.0,
            "Examination",
            "High",
        ),
        (
            "The hostel notice board font is too small and disappointing.",
            -0.9,
            "Hostel",
            "Low",
        ),
        ("The library fan is a bit slow.", 0.4, "Library", "Medium"),
        (
            "Please add one more suggestion box near the library entrance.",
            -0.9,
            "Library",
            "Low",
        ),
        ("I do not like the canteen menu this week.", -0.9, "Canteen", "Low"),
    ]
    for text, score, category, expected in cases:
        assert calculate_priority(text, score, category) == expected, text


def test_extract_keywords():
    text = "The library air conditioning system has broken down during exams"
    keywords = extract_keywords(text, top_n=3)
    assert isinstance(keywords, list)
    assert len(keywords) > 0
    # Check that keywords are non-empty strings
    for kw in keywords:
        assert len(kw) >= 2


def test_full_nlp_analysis():
    text = "Campus Wi-Fi in the hostel is extremely slow and disconnects frequently."
    result = analyze_complaint(text)

    assert "category" in result
    assert "confidence" in result
    assert "sentiment" in result
    assert "sentiment_score" in result
    assert "priority" in result
    assert "department" in result
    assert "keywords" in result
    assert isinstance(result["keywords"], list)
    assert result["confidence"] > 0
