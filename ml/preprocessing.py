"""Text preprocessing, acronym normalization, and keyword extraction utilities for the NLP pipeline."""

import logging
import os
from pathlib import Path
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

_NLTK_READY = False
_RESOURCE_PATHS = {
    "punkt": ("tokenizers/punkt",),
    "punkt_tab": ("tokenizers/punkt_tab",),
    "stopwords": ("corpora/stopwords",),
    "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
    "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    "vader_lexicon": ("sentiment/vader_lexicon.zip", "sentiment/vader_lexicon"),
}


def nltk_data_dir():
    """Stable project directory. Existing NLTK paths are still searched."""
    configured = os.environ.get("NLTK_DATA")
    path = (
        Path(configured)
        if configured
        else Path(__file__).resolve().parents[1] / "instance" / "nltk_data"
    )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning("Could not create the NLTK data directory %s: %s", path, exc)
    location = str(path)
    if location not in nltk.data.path:
        nltk.data.path.append(location)
    return location


def _resource_present(name):
    for candidate in _RESOURCE_PATHS[name]:
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources():
    """Use installed NLTK data. Download a resource only when it is missing."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    download_dir = nltk_data_dir()
    allow_download = os.environ.get("NLTK_DOWNLOAD", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    missing = []
    for name in _RESOURCE_PATHS:
        if _resource_present(name):
            continue
        missing.append(name)
        if not allow_download:
            logger.warning(
                "NLTK resource %s is missing and NLTK_DOWNLOAD is disabled.", name
            )
            continue
        try:
            downloaded = nltk.download(name, download_dir=download_dir, quiet=True)
            if not downloaded:
                logger.warning(
                    "NLTK download did not install %s. The analyzer will use its local fallback.",
                    name,
                )
        except Exception as exc:
            logger.warning("NLTK download failed for %s: %s", name, exc)
    if all(_resource_present(name) for name in _RESOURCE_PATHS):
        _NLTK_READY = True
    elif missing:
        logger.warning("NLTK resources still missing: %s", ", ".join(missing))


# Standard stop words with comprehensive static fallback (Zero network dependency)
STOP_WORDS = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "you're",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "it",
    "its",
    "they",
    "them",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "don't",
    "should",
    "should've",
    "now",
}

# Negations stay in the complaint text. They change the meaning of "working".
NEGATION_WORDS = {"no", "nor", "not"}

try:
    STOP_WORDS = STOP_WORDS.union(set(stopwords.words("english")))
except Exception:
    pass
STOP_WORDS = STOP_WORDS.difference(NEGATION_WORDS)

# Expanded conversational, domain, and filler stop words
DOMAIN_STOPWORDS = {
    "please",
    "kindly",
    "sir",
    "madam",
    "college",
    "student",
    "students",
    "issue",
    "problem",
    "need",
    "needs",
    "put",
    "fast",
    "there",
    "theres",
    "want",
    "wants",
    "also",
    "get",
    "give",
    "tell",
    "make",
    "take",
    "come",
    "go",
    "see",
    "let",
    "us",
    "done",
    "like",
    "really",
    "much",
    "many",
    "look",
    "even",
    "still",
    "know",
    "say",
    "said",
    "one",
    "two",
    "due",
    "out",
    "in",
    "be",
}
COMBINED_STOPWORDS = STOP_WORDS.union(DOMAIN_STOPWORDS).difference(NEGATION_WORDS)

# Meaningful 2-letter campus acronyms that should NOT be filtered out
IMPORTANT_SHORT_TOKENS = {"ac", "ip", "os", "ai", "ml", "id", "ro", "it", "tv", "ui"}

_LEMMATIZER = None


def get_lemmatizer():
    """Lazy initialize and cache the WordNetLemmatizer."""
    global _LEMMATIZER
    if _LEMMATIZER is None:
        try:
            _LEMMATIZER = WordNetLemmatizer()
        except Exception:
            _LEMMATIZER = None
    return _LEMMATIZER


def normalize_acronyms_and_slang(text: str) -> str:
    """Normalize campus slang, contractions, and acronyms (e.g., 'AC' -> 'ac air conditioning')."""
    if not text:
        return ""

    t = f" {text} "

    # Contractions
    t = re.sub(r"\bthere['’]?s\b", "there is", t, flags=re.IGNORECASE)
    t = re.sub(r"\bit['’]?s\b", "it is", t, flags=re.IGNORECASE)
    t = re.sub(r"\bdon['’]?t\b", "do not", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcan['’]?t\b", "cannot", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwon['’]?t\b", "will not", t, flags=re.IGNORECASE)
    t = re.sub(r"\bisn['’]?t\b", "is not", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhasn['’]?t\b", "has not", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhaven['’]?t\b", "have not", t, flags=re.IGNORECASE)
    t = re.sub(r"\bdidn['’]?t\b", "did not", t, flags=re.IGNORECASE)

    # Common campus acronyms & abbreviations
    t = re.sub(r"\ba[/.]?c\b", "ac air conditioning", t, flags=re.IGNORECASE)
    t = re.sub(r"\bwi[- ]?fi\b", "wifi internet", t, flags=re.IGNORECASE)
    t = re.sub(r"\bprof(s)?\b", "professor", t, flags=re.IGNORECASE)
    t = re.sub(r"\blab(s)?\b", "laboratory practical", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexam(s)?\b", "examination", t, flags=re.IGNORECASE)
    t = re.sub(
        r"\bwashroom(s)?|toilet(s)?|restroom(s)?\b",
        "restroom washroom",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\bproj\b", "projector", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfee(s)?\b", "fees tuition accounts", t, flags=re.IGNORECASE)

    return t.strip()


def clean_text(text: str) -> str:
    """Perform initial cleaning and normalization on raw text input."""
    if not text or not isinstance(text, str):
        return ""

    # 1. Normalize contractions & acronyms
    normalized = normalize_acronyms_and_slang(text)

    # 2. Lowercase conversion
    cleaned = normalized.lower().strip()

    # 3. Remove URLs & emails
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)

    # 4. Remove unwanted punctuation & symbols (preserve alphanumeric and spaces)
    cleaned = re.sub(r"[^a-zA-Z\s-]", " ", cleaned)

    # 5. Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def tokenize_text(text: str) -> list:
    """Tokenize cleaned text into individual word tokens."""
    if not text:
        return []
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", text)
    return tokens


def remove_stopwords(tokens: list) -> list:
    """Filter out stop words while preserving crucial 2-letter campus acronyms."""
    filtered = []
    for t in tokens:
        lower_t = t.lower()
        if lower_t in IMPORTANT_SHORT_TOKENS:
            filtered.append(lower_t)
        elif lower_t not in COMBINED_STOPWORDS and len(lower_t) > 1:
            filtered.append(lower_t)
    return filtered


def lemmatize_tokens(tokens: list) -> list:
    """Lemmatize tokens to their base morphological forms."""
    lemmatizer = get_lemmatizer()
    if not lemmatizer:
        return tokens
    lemmatized = []
    for token in tokens:
        if token.lower() in IMPORTANT_SHORT_TOKENS:
            lemmatized.append(token.lower())
            continue
        try:
            lemmatized.append(lemmatizer.lemmatize(token))
        except Exception:
            lemmatized.append(token)
    return lemmatized


def preprocess_pipeline(text: str) -> str:
    """
    Execute full text preprocessing pipeline:
    Normalize -> Clean -> Tokenize -> Remove Stopwords -> Lemmatize -> Rejoin.
    """
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned)
    filtered = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(filtered)
    return " ".join(lemmatized)


def extract_keywords(text: str, top_n: int = 5) -> list:
    """
    Extract key representative keywords from the raw complaint text.
    Preserves meaningful campus terms (like 'AC', 'Wi-Fi') and filters noise.
    """
    normalized = normalize_acronyms_and_slang(text)
    cleaned = clean_text(normalized)
    tokens = tokenize_text(cleaned)
    filtered = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(filtered)

    if not lemmatized:
        return []

    # Calculate token frequencies
    freq_dist = {}
    for word in lemmatized:
        w_lower = word.lower()
        if w_lower in COMBINED_STOPWORDS:
            continue
        if len(w_lower) >= 3 or w_lower in IMPORTANT_SHORT_TOKENS:
            freq_dist[w_lower] = freq_dist.get(w_lower, 0) + 1

    # Sort primarily by frequency, secondarily by length
    sorted_keywords = sorted(
        freq_dist.keys(), key=lambda w: (freq_dist[w], len(w)), reverse=True
    )

    formatted = []
    for w in sorted_keywords[:top_n]:
        if w in {"ac", "ip", "os", "ai", "ml", "id", "ro", "it", "tv", "ui", "wifi"}:
            formatted.append(w.upper() if w != "wifi" else "Wi-Fi")
        else:
            formatted.append(w.capitalize())

    return formatted
