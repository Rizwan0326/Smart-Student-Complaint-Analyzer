"""Semantic comparison of complaint text.

The existing TF-IDF path stays available. When the local Sentence-BERT model
loads, that backend is preferred. Similarity scores are cosine measurements,
not calibrated probabilities. Complaint text is encoded locally and is not
sent to an external API.
"""

import hashlib
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from ml.prediction import load_ml_assets
from ml.preprocessing import preprocess_pipeline

logger = logging.getLogger(__name__)

DEFAULT_SENTENCE_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
SBERT_MODEL_VERSION = "sbert-paraphrase-multilingual-minilm-l12-v2"
TFIDF_MODEL_VERSION = "tfidf-category-vectorizer"
SBERT_DIMENSIONS = 384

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

_SBERT_MODEL = None
_SBERT_ERROR = None
_SBERT_LOAD_ATTEMPTED = False
_MEMORY_EMBEDDINGS = {}


def _config_value(name, default=None):
    try:
        from flask import current_app, has_app_context

        if has_app_context() and name in current_app.config:
            return current_app.config.get(name)
    except Exception:
        pass
    try:
        from config import Config

        if hasattr(Config, name):
            return getattr(Config, name)
    except Exception:
        pass
    return default


def sentence_model_name() -> str:
    return (
        os.environ.get("SENTENCE_MODEL")
        or _config_value("SENTENCE_MODEL", DEFAULT_SENTENCE_MODEL)
        or DEFAULT_SENTENCE_MODEL
    )


def model_cache_dir() -> Path:
    configured = _config_value("SENTENCE_MODEL_DIR")
    if configured:
        return Path(configured)
    from config import Config

    return Config.MODELS_DIR / "hf_cache"


def preferred_backend() -> str:
    env = (os.environ.get("SEMANTIC_BACKEND") or "").strip().lower()
    if env in {"tfidf", "sentence-bert", "sentence-transformers"}:
        return "tfidf" if env == "tfidf" else "sentence-bert"
    try:
        from flask import has_app_context

        in_app = has_app_context()
    except Exception:
        in_app = False
    if not in_app:
        return "tfidf"
    configured = str(_config_value("SEMANTIC_BACKEND", "sentence-bert") or "").lower()
    if configured == "tfidf":
        return "tfidf"
    return "sentence-bert"


def _saved_thresholds() -> dict:
    path = _config_value("SEMANTIC_EVALUATION_PATH")
    if path is None:
        try:
            from config import Config

            path = Config.MODELS_DIR / "semantic_similarity_evaluation.json"
        except Exception:
            return {}
    path = Path(path)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload.get("selected_thresholds") or {}


def tfidf_threshold() -> float:
    raw = os.environ.get("DUPLICATE_SIMILARITY_THRESHOLD")
    if raw is None:
        saved = _saved_thresholds().get("tfidf")
        raw = saved if saved is not None else _config_value(
            "TFIDF_SIMILARITY_THRESHOLD", 0.34
        )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.34
    return min(0.95, max(0.05, value))


def sbert_threshold() -> float:
    raw = os.environ.get("SBERT_SIMILARITY_THRESHOLD")
    if raw is None:
        saved = _saved_thresholds().get("sentence_bert")
        raw = saved if saved is not None else _config_value(
            "SBERT_SIMILARITY_THRESHOLD", 0.70
        )
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.70
    return min(0.95, max(0.05, value))


def similarity_threshold() -> float:
    """Active threshold for the backend currently in use."""
    if embedding_backend() == "sentence-bert":
        return sbert_threshold()
    return tfidf_threshold()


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


def sbert_clean(text: str) -> str:
    """Keep original wording, including negations. Only collapse whitespace."""
    cleaned = (text or "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(sbert_clean(text).encode("utf-8")).hexdigest()


# ML MODEL START: load Sentence-BERT for semantic similarity; encoding can fall back to TF-IDF.
def load_sentence_model(force=False):
    """Lazy-load and cache the local Sentence-BERT model on CPU."""
    global _SBERT_MODEL, _SBERT_ERROR, _SBERT_LOAD_ATTEMPTED
    if _SBERT_MODEL is not None and not force:
        return _SBERT_MODEL
    if _SBERT_LOAD_ATTEMPTED and not force and _SBERT_MODEL is None:
        return None
    _SBERT_LOAD_ATTEMPTED = True
    _SBERT_ERROR = None
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        _SBERT_ERROR = f"sentence-transformers is not installed: {exc}"
        logger.warning(_SBERT_ERROR)
        return None
    cache_dir = model_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _SBERT_MODEL = SentenceTransformer(
            sentence_model_name(),
            device="cpu",
            cache_folder=str(cache_dir),
        )
        return _SBERT_MODEL
    except Exception as exc:
        _SBERT_MODEL = None
        _SBERT_ERROR = f"Sentence-BERT could not be loaded: {exc}"
        logger.exception(_SBERT_ERROR)
        return None


def sentence_model_error() -> str:
    return _SBERT_ERROR or ""


def reset_similarity_cache():
    """Used by tests that switch backends or hide the model."""
    global _SBERT_MODEL, _SBERT_ERROR, _SBERT_LOAD_ATTEMPTED
    _SBERT_MODEL = None
    _SBERT_ERROR = None
    _SBERT_LOAD_ATTEMPTED = False
    _MEMORY_EMBEDDINGS.clear()


def embedding_backend() -> str:
    if preferred_backend() == "sentence-bert" and load_sentence_model() is not None:
        return "sentence-bert"
    return "tfidf"


def active_model_info() -> dict:
    backend = embedding_backend()
    if backend == "sentence-bert":
        return {
            "backend": backend,
            "model_name": sentence_model_name(),
            "model_version": SBERT_MODEL_VERSION,
            "available": True,
            "dimensions": SBERT_DIMENSIONS,
            "threshold": sbert_threshold(),
            "error": "",
        }
    return {
        "backend": "tfidf",
        "model_name": "saved-tfidf-vectorizer",
        "model_version": TFIDF_MODEL_VERSION,
        "available": load_ml_assets()[1] is not None,
        "dimensions": None,
        "threshold": tfidf_threshold(),
        "error": sentence_model_error(),
    }


def encode_texts(texts: list, backend: str = None):
    """Return L2-normalized embeddings for the chosen backend."""
    chosen = backend or embedding_backend()
    if chosen == "sentence-bert":
        model = load_sentence_model()
        if model is None:
            chosen = "tfidf"
        else:
            cleaned = [sbert_clean(text) for text in texts]
            if not any(cleaned):
                return None, "sentence-bert"
            vectors = model.encode(
                cleaned,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32), "sentence-bert"
    usable = [expand_text(text) for text in texts]
    if not any(usable):
        return None, "tfidf"
    _model, vectorizer = load_ml_assets()
    if vectorizer is None:
        return None, "tfidf"
    try:
        matrix = vectorizer.transform(usable)
        return matrix, "tfidf"
    except Exception:
        logger.exception("Saved TF-IDF vectorizer could not embed text")
        return None, "tfidf"


def _embed(texts: list):
    matrix, _backend = encode_texts(texts)
    return matrix


def _as_rows(matrix, start: int, end: int = None):
    chunk = matrix[start:] if end is None else matrix[start:end]
    if hasattr(chunk, "ndim") and chunk.ndim == 1:
        return chunk.reshape(1, -1)
    if hasattr(chunk, "shape") and len(chunk.shape) == 1:
        return chunk.reshape(1, -1)
    return chunk


def _cosine_percent(left, right) -> float:
    score = cosine_similarity(_dense_vector(left), _dense_vector(right))[0][0]
    return round(float(score) * 100, 1)


def pairwise_score(left: str, right: str, backend: str = None) -> float:
    if not sbert_clean(left) or not sbert_clean(right):
        return 0.0
    matrix, _used = encode_texts([left, right], backend=backend)
    if matrix is None:
        return 0.0
    return _cosine_percent(_as_rows(matrix, 0, 1), _as_rows(matrix, 1, 2))


def _memory_key(complaint_id, fingerprint, model_version):
    return (complaint_id, fingerprint, model_version)


def _dense_vector(vector):
    if vector is None:
        return None
    dense = vector.toarray() if hasattr(vector, "toarray") else np.asarray(vector)
    return np.asarray(dense, dtype=np.float32).reshape(1, -1)


def cache_embedding(complaint_id, text, vector, model_name, model_version):
    fingerprint = text_fingerprint(text)
    dense = _dense_vector(vector)
    _MEMORY_EMBEDDINGS[_memory_key(complaint_id, fingerprint, model_version)] = {
        "vector": dense,
        "model_name": model_name,
        "model_version": model_version,
        "fingerprint": fingerprint,
    }
    try:
        from flask import has_app_context

        if not has_app_context() or complaint_id is None:
            return
        from app.models import ComplaintEmbedding, db
        from datetime import datetime, timezone

        row = ComplaintEmbedding.query.filter_by(
            complaint_id=complaint_id, model_version=model_version
        ).first()
        payload = json.dumps(dense.ravel().tolist())
        if row is None:
            row = ComplaintEmbedding(
                complaint_id=complaint_id,
                model_name=model_name,
                model_version=model_version,
            )
            db.session.add(row)
        row.embedding = payload
        row.text_fingerprint = fingerprint
        row.updated_at = datetime.now(timezone.utc)
        db.session.commit()
    except Exception:
        logger.exception("Could not store the embedding for complaint %s", complaint_id)
        try:
            from app.models import db

            db.session.rollback()
        except Exception:
            pass


def load_cached_embedding(complaint_id, text, model_version):
    fingerprint = text_fingerprint(text)
    cached = _MEMORY_EMBEDDINGS.get(_memory_key(complaint_id, fingerprint, model_version))
    if cached is not None:
        return _dense_vector(cached["vector"])
    try:
        from flask import has_app_context

        if not has_app_context() or complaint_id is None:
            return None
        from app.models import ComplaintEmbedding

        row = ComplaintEmbedding.query.filter_by(
            complaint_id=complaint_id, model_version=model_version
        ).first()
        if row is None or row.text_fingerprint != fingerprint or not row.embedding:
            return None
        vector = _dense_vector(json.loads(row.embedding))
        _MEMORY_EMBEDDINGS[_memory_key(complaint_id, fingerprint, model_version)] = {
            "vector": vector,
            "model_name": row.model_name,
            "model_version": model_version,
            "fingerprint": fingerprint,
        }
        return vector
    except Exception:
        logger.exception("Could not read the embedding for complaint %s", complaint_id)
        return None


def embedding_for_text(text, complaint_id=None, backend=None):
    info = active_model_info() if backend is None else None
    chosen = backend or (info["backend"] if info else embedding_backend())
    version = SBERT_MODEL_VERSION if chosen == "sentence-bert" else TFIDF_MODEL_VERSION
    name = sentence_model_name() if chosen == "sentence-bert" else "saved-tfidf-vectorizer"
    if complaint_id is not None:
        cached = load_cached_embedding(complaint_id, text, version)
        if cached is not None:
            return cached, chosen, name, version
    matrix, used = encode_texts([text], backend=chosen)
    if matrix is None:
        return None, used, name, version
    vector = _dense_vector(_as_rows(matrix, 0, 1))
    if complaint_id is not None:
        cache_embedding(complaint_id, text, vector, name, version)
    return vector, used, name, version


def find_similar(text: str, candidates: list, threshold: float = None, limit: int = 5) -> list:
    """Return the top matches above the active threshold. Does not merge anything."""
    if not sbert_clean(text) or not candidates:
        return []
    info = active_model_info()
    if threshold is None:
        threshold = info["threshold"] * 100
    query_vector, backend, model_name, model_version = embedding_for_text(text)
    if query_vector is None:
        return []
    matches = []
    seen_ids = set()
    for item in candidates:
        item_id = item.get("id")
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        candidate_text = item.get("text") or ""
        if not sbert_clean(candidate_text):
            continue
        candidate_vector, _used, _name, _version = embedding_for_text(
            candidate_text, complaint_id=item_id, backend=backend
        )
        if candidate_vector is None:
            continue
        percent = _cosine_percent(query_vector, candidate_vector)
        if percent >= threshold:
            matches.append(
                {
                    "id": item_id,
                    "title": item.get("title") or "",
                    "status": item.get("status") or "",
                    "category": item.get("category") or "",
                    "department": item.get("department") or "",
                    "similarity": percent,
                    "detection_method": backend,
                    "model_version": model_version,
                    "model_name": model_name,
                }
            )
    matches.sort(key=lambda row: row["similarity"], reverse=True)
    if limit is None:
        return matches
    return matches[: max(0, int(limit))]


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
    if not sbert_clean(query):
        return [{"complaint": item, "similarity": None} for item in pool]
    query_vector, backend, _name, _version = embedding_for_text(query)
    if query_vector is None:
        return [{"complaint": item, "similarity": None} for item in pool]
    ranked = []
    for complaint in pool:
        text = f"{complaint.title}. {complaint.description}"
        vector, _used, _n, _v = embedding_for_text(
            text, complaint_id=complaint.id, backend=backend
        )
        if vector is None:
            ranked.append({"complaint": complaint, "similarity": None})
            continue
        ranked.append(
            {
                "complaint": complaint,
                "similarity": _cosine_percent(query_vector, vector),
            }
        )
    ranked.sort(
        key=lambda row: row["similarity"] if row["similarity"] is not None else -1,
        reverse=True,
    )
    return ranked
