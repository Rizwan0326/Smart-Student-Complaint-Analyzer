"""Semantic comparison of complaint text.

The default embedding is the project's trained TF-IDF vectorizer, with a small
domain expansion so related campus wording (wifi / internet) can overlap.
If USE_SENTENCE_TRANSFORMERS=1 and the optional package is installed, that
model is used instead. Similarity is cosine distance on those vectors.
"""

import logging
import os
import re

from sklearn.metrics.pairwise import cosine_similarity

from ml.prediction import load_ml_assets
from ml.preprocessing import preprocess_pipeline

logger = logging.getLogger(__name__)

# Domain expansion applied to both sides before embedding. This is not a
# hardcoded pair of complaints; it only adds related campus terms.
TOKEN_EXPANSION = {
    "wifi": "wifi internet network connectivity",
    "wi-fi": "wifi internet network connectivity",
    "internet": "internet wifi network connectivity",
    "network": "network wifi internet connectivity",
    "hostel": "hostel dormitory residence",
    "dorm": "hostel dormitory residence",
    "dormitory": "hostel dormitory residence",
    "exam": "exam examination hallticket",
    "examination": "examination exam hallticket",
    "canteen": "canteen mess food dining",
    "mess": "mess canteen food dining",
    "library": "library reading",
}

QUERY_STATUS = {
    "unresolved": ["Pending", "In Progress"],
    "open": ["Pending", "In Progress"],
    "pending": ["Pending"],
    "resolved": ["Resolved"],
    "rejected": ["Rejected"],
    "progress": ["In Progress"],
}

QUERY_CATEGORY = {
    "hostel": "Hostel",
    "dorm": "Hostel",
    "wifi": "IT & Wi-Fi",
    "wi-fi": "IT & Wi-Fi",
    "internet": "IT & Wi-Fi",
    "library": "Library",
    "exam": "Examination",
    "examination": "Examination",
    "canteen": "Canteen",
    "mess": "Canteen",
    "fee": "Fees & Accounts",
    "fees": "Fees & Accounts",
    "classroom": "Classroom",
    "transport": "Transport",
    "academic": "Academics",
    "academics": "Academics",
}


def similarity_threshold() -> float:
    raw = os.environ.get("DUPLICATE_SIMILARITY_THRESHOLD", "0.34")
    try:
        value = float(raw)
    except ValueError:
        value = 0.34
    return min(0.95, max(0.05, value))


def expand_text(text: str) -> str:
    processed = preprocess_pipeline(text or "")
    if not processed:
        return ""
    extras = []
    for token in processed.split():
        extra = TOKEN_EXPANSION.get(token)
        if extra:
            extras.append(extra)
    return (processed + " " + " ".join(extras)).strip()


def _embed(texts: list):
    """Return a matrix of embeddings, or None when nothing can be embedded."""
    usable = [expand_text(text) for text in texts]
    if not any(usable):
        return None
    if os.environ.get("USE_SENTENCE_TRANSFORMERS") == "1":
        matrix = _sentence_matrix(usable)
        if matrix is not None:
            return matrix
        logger.warning("Sentence transformer unavailable. Using TF-IDF embeddings.")
    model, vectorizer = load_ml_assets()
    if vectorizer is not None:
        try:
            return vectorizer.transform(usable)
        except Exception:
            logger.exception("Saved TF-IDF vectorizer could not embed text")
    return None


def _sentence_matrix(texts: list):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None
    model_name = os.environ.get("SENTENCE_MODEL", "all-MiniLM-L6-v2")
    try:
        model = SentenceTransformer(model_name)
        return model.encode(texts, normalize_embeddings=True)
    except Exception:
        logger.exception("Sentence transformer failed to encode text")
        return None


def embedding_backend() -> str:
    if os.environ.get("USE_SENTENCE_TRANSFORMERS") == "1":
        try:
            import sentence_transformers  # noqa: F401

            return "sentence-transformers"
        except Exception:
            return "tfidf"
    return "tfidf"


def _as_rows(matrix, start: int, end: int = None):
    """Keep sparse rows and numpy rows in the 2-D shape cosine_similarity expects."""
    chunk = matrix[start:] if end is None else matrix[start:end]
    if hasattr(chunk, "ndim") and chunk.ndim == 1:
        return chunk.reshape(1, -1)
    return chunk


def pairwise_score(left: str, right: str) -> float:
    matrix = _embed([left, right])
    if matrix is None:
        return 0.0
    score = cosine_similarity(_as_rows(matrix, 0, 1), _as_rows(matrix, 1, 2))[0][0]
    return round(float(score) * 100, 1)


def find_similar(text: str, candidates: list, threshold: float = None) -> list:
    """candidates: dicts with id, text, title, status, category. Does not merge anything."""
    if threshold is None:
        threshold = similarity_threshold() * 100
    if not text or not candidates:
        return []
    corpus = [text] + [item["text"] for item in candidates]
    matrix = _embed(corpus)
    if matrix is None:
        return []
    scores = cosine_similarity(_as_rows(matrix, 0, 1), _as_rows(matrix, 1)).ravel()
    matches = []
    for item, score in zip(candidates, scores):
        percent = round(float(score) * 100, 1)
        if percent >= threshold:
            matches.append(
                {
                    "id": item["id"],
                    "title": item.get("title") or "",
                    "status": item.get("status") or "",
                    "category": item.get("category") or "",
                    "similarity": percent,
                }
            )
    matches.sort(key=lambda row: row["similarity"], reverse=True)
    return matches


def parse_semantic_query(query: str) -> dict:
    """Pull status and category hints out of a natural-language admin query."""
    lowered = (query or "").lower()
    statuses = []
    for phrase, values in QUERY_STATUS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", lowered):
            statuses.extend(values)
    category = None
    for phrase, value in QUERY_CATEGORY.items():
        if re.search(rf"\b{re.escape(phrase)}\b", lowered):
            category = value
            break
    return {
        "statuses": sorted(set(statuses)),
        "category": category,
    }


def rank_complaints(query: str, complaints: list) -> list:
    """Rank complaint objects by embedding similarity after applying parsed filters."""
    hints = parse_semantic_query(query)
    pool = []
    for complaint in complaints:
        if hints["statuses"] and complaint.status not in hints["statuses"]:
            continue
        if hints["category"] and complaint.category != hints["category"]:
            continue
        pool.append(complaint)
    if not pool:
        return []
    corpus = [query] + [f"{item.title}. {item.description}" for item in pool]
    matrix = _embed(corpus)
    if matrix is None:
        return [{"complaint": item, "similarity": None} for item in pool]
    scores = cosine_similarity(_as_rows(matrix, 0, 1), _as_rows(matrix, 1)).ravel()
    ranked = []
    for complaint, score in zip(pool, scores):
        ranked.append(
            {"complaint": complaint, "similarity": round(float(score) * 100, 1)}
        )
    ranked.sort(key=lambda row: row["similarity"], reverse=True)
    return ranked
