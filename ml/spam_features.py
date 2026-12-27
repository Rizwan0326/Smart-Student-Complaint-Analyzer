"""Feature helpers for spam, irrelevant, and meaningless complaint detection.

The category classifier keeps its own cleaner. This module preserves digits,
punctuation, and repeated characters because those signals matter for spam.
"""

import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

SPAM_LABELS = ("genuine", "spam", "meaningless", "irrelevant")
SPAM_MODEL_VERSION = "tfidf-random-forest-spam-4class"
HANDCRAFTED_NAMES = (
    "text_length",
    "repeated_char_ratio",
    "unique_word_ratio",
    "numeric_char_ratio",
    "special_char_ratio",
)


def light_clean(text: str) -> str:
    """Lowercase and collapse whitespace. Digits and punctuation stay."""
    cleaned = (text or "").replace("\u00a0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def handcrafted_vector(text: str) -> list:
    raw = text or ""
    length = len(raw)
    if length == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    repeats = 0
    run = 1
    for index in range(1, length):
        if raw[index] == raw[index - 1]:
            run += 1
        else:
            if run >= 3:
                repeats += run
            run = 1
    if run >= 3:
        repeats += run

    words = re.findall(r"[A-Za-z0-9']+", raw.lower())
    unique_ratio = (len(set(words)) / len(words)) if words else 0.0
    numeric_ratio = sum(char.isdigit() for char in raw) / length
    special_ratio = sum(not char.isalnum() and not char.isspace() for char in raw) / length
    return [
        float(length),
        repeats / length,
        unique_ratio,
        numeric_ratio,
        special_ratio,
    ]


def build_vectorizers():
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=3500,
        sublinear_tf=True,
        lowercase=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=2500,
        sublinear_tf=True,
        lowercase=True,
    )
    return word, char


def fit_feature_bundle(texts):
    cleaned = [light_clean(text) for text in texts]
    word, char = build_vectorizers()
    word_matrix = word.fit_transform(cleaned)
    char_matrix = char.fit_transform(cleaned)
    handcrafted = csr_matrix(np.asarray([handcrafted_vector(text) for text in texts]))
    matrix = hstack([word_matrix, char_matrix, handcrafted], format="csr")
    bundle = {
        "word": word,
        "char": char,
        "handcrafted": list(HANDCRAFTED_NAMES),
        "version": SPAM_MODEL_VERSION,
    }
    return bundle, matrix


def transform_texts(bundle, texts):
    cleaned = [light_clean(text) for text in texts]
    word_matrix = bundle["word"].transform(cleaned)
    char_matrix = bundle["char"].transform(cleaned)
    handcrafted = csr_matrix(np.asarray([handcrafted_vector(text) for text in texts]))
    return hstack([word_matrix, char_matrix, handcrafted], format="csr")
