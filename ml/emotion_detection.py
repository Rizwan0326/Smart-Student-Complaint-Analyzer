"""Local DistilBERT emotion detection for complaint wording.

Scores are independent multi-label sigmoid outputs. They are not
probabilities that a student feels a given emotion, and they are not
normalized to sum to 100 percent. Predictions describe submitted text only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "BruceIC/emoticare"
DEFAULT_MODEL_VERSION = "emoticare-distilbert-goemotions-v2"
DEFAULT_THRESHOLD = 0.45
MAX_LENGTH = 512
CHUNK_OVERLAP = 32

# Neutral policy:
# 1. If no label meets the threshold, the result is Uncertain.
# 2. If Neutral meets the threshold and no other label does, the result is Neutral.
# 3. If Neutral and one or more other labels meet the threshold, Neutral is
#    kept in the score list but is not used as the primary emotion.
NEUTRAL_POLICY = (
    "Neutral is the primary label only when it meets the threshold and no "
    "other emotion does. If another emotion also meets the threshold, that "
    "emotion is primary and Neutral is not treated as the main result. If "
    "no label meets the threshold, the result is Uncertain."
)

# Shared words such as "the", "please", "fees" and "main" are ambiguous.
# Count distinct markers, so repeated English articles never imply Urdu.
ROMAN_URDU_MARKERS = {
    "hai", "hain", "ho", "hun", "tha", "thi", "hoon", "nahi", "nahin", "nhi",
    "kya", "kyun", "kyu", "mera", "meri", "mere", "apka", "apki", "hum",
    "aap", "yeh", "ye", "woh", "wo", "ka", "ki", "ke", "ko", "se", "mein",
    "bhi", "bohat", "bahut", "bohot", "theek", "thik",
    "masla", "maslay", "shikayat", "kharab", "mujhe", "mujhay", "mujhy", "karo",
    "karain", "karein", "bhai", "jaldi", "shukriya", "gussa", "mayoos",
    "galat", "ghalat", "chahiye", "raha", "rahi", "rahe", "gaya", "gayi", "dobara",
    "abhi", "kal", "aaj", "subah", "raat", "pani", "bijli", "kamra",
    "imtehan", "parcha", "natija", "hazri", "lagi", "hui", "hua",
}

ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "not", "and", "for", "with", "this",
    "that", "have", "has", "please", "because", "about", "from", "my", "i",
    "am", "you", "thank", "cannot", "fix", "check", "working",
}

_TOKENIZER = None
_MODEL = None
_LABELS = []
_LOAD_ATTEMPTED = False
_LOAD_ERROR = ""
_ARCHITECTURE = ""
_INFERENCE_TIMES = []
_LOAD_LOCK = threading.Lock()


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


def emotion_model_name() -> str:
    return (
        os.environ.get("EMOTION_MODEL")
        or _config_value("EMOTION_MODEL", DEFAULT_MODEL_NAME)
        or DEFAULT_MODEL_NAME
    )


def emotion_model_version() -> str:
    return (
        os.environ.get("EMOTION_MODEL_VERSION")
        or _config_value("EMOTION_MODEL_VERSION", DEFAULT_MODEL_VERSION)
        or DEFAULT_MODEL_VERSION
    )


def emotion_cache_dir() -> Path:
    configured = _config_value("EMOTION_MODEL_DIR") or _config_value("SENTENCE_MODEL_DIR")
    if configured:
        return Path(configured)
    from config import Config

    return Config.MODELS_DIR / "hf_cache"


def evaluation_path() -> Path:
    configured = _config_value("EMOTION_EVALUATION_PATH")
    if configured:
        return Path(configured)
    from config import Config

    return Config.MODELS_DIR / "emotion_evaluation.json"


def load_evaluation() -> dict:
    path = evaluation_path()
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    if (loaded.get("model_name") != emotion_model_name()
            or loaded.get("model_version") != emotion_model_version()):
        return {}
    return loaded


def current_threshold() -> float:
    env = os.environ.get("EMOTION_THRESHOLD")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    saved = load_evaluation().get("selected_threshold")
    if saved is not None:
        try:
            return float(saved)
        except (TypeError, ValueError):
            pass
    configured = _config_value("EMOTION_THRESHOLD", DEFAULT_THRESHOLD)
    try:
        return float(configured)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD


def reset_emotion_cache():
    """Used by tests that hide the model or reload it."""
    global _TOKENIZER, _MODEL, _LABELS, _LOAD_ATTEMPTED, _LOAD_ERROR, _ARCHITECTURE
    _TOKENIZER = None
    _MODEL = None
    _LABELS = []
    _LOAD_ATTEMPTED = False
    _LOAD_ERROR = ""
    _ARCHITECTURE = ""
    _INFERENCE_TIMES.clear()


def _allow_download() -> bool:
    if _config_value("TESTING", False):
        return False
    return str(_config_value("EMOTION_ALLOW_DOWNLOAD", False)).lower() in {"1", "true", "yes"}


def _model_source(name: str, cache_dir: Path) -> str:
    """Prefer an installed snapshot. Offline requests never resolve a Hub ID."""
    if Path(name).is_dir():
        return name
    folder = cache_dir / ("models--" + name.replace("/", "--"))
    ref = folder / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            snapshot = folder / "snapshots" / revision
            if (snapshot / "model.safetensors").is_file():
                return str(snapshot)
    if _allow_download():
        return name
    raise FileNotFoundError("The local emotion model is missing. Install its snapshot before scoring.")


# ML MODEL START: load the pretrained DistilBERT emotion classifier.
def load_emotion_model(force=False):
    """Lazy-load the local DistilBERT emotion model on CPU."""
    with _LOAD_LOCK:
        return _load_emotion_model(force)


def _load_emotion_model(force):
    global _TOKENIZER, _MODEL, _LABELS, _LOAD_ATTEMPTED, _LOAD_ERROR, _ARCHITECTURE
    if _MODEL is not None and _TOKENIZER is not None and not force:
        return _MODEL
    if _LOAD_ATTEMPTED and not force and _MODEL is None:
        return None
    _LOAD_ATTEMPTED = True
    _LOAD_ERROR = ""
    cache_dir = emotion_cache_dir()
    try:
        source = _model_source(emotion_model_name(), cache_dir)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:
        _LOAD_ERROR = f"Emotion model unavailable: {exc}"
        logger.warning(_LOAD_ERROR)
        return None

    local_only = not _allow_download()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        _TOKENIZER = AutoTokenizer.from_pretrained(
            source,
            cache_dir=str(cache_dir),
            local_files_only=local_only,
        )
        _MODEL = AutoModelForSequenceClassification.from_pretrained(
            source,
            cache_dir=str(cache_dir),
            local_files_only=local_only,
            use_safetensors=True,
        )
        _MODEL.to("cpu")
        _MODEL.eval()
        config = _MODEL.config
        id2label = getattr(config, "id2label", None) or {}
        labels = []
        for index in range(int(getattr(config, "num_labels", 0) or len(id2label))):
            label = id2label.get(index) or id2label.get(str(index))
            if not label:
                raise ValueError("The emotion model configuration is missing labels.")
            labels.append(str(label))
        if not labels:
            raise ValueError("The emotion model configuration has no labels.")
        problem = str(getattr(config, "problem_type", "") or "")
        if problem and problem != "multi_label_classification":
            logger.warning("Emotion model problem_type is %s", problem)
        _LABELS = labels
        _ARCHITECTURE = ",".join(getattr(config, "architectures", None) or []) or type(_MODEL).__name__
        return _MODEL
    except Exception as exc:
        _TOKENIZER = None
        _MODEL = None
        _LABELS = []
        _ARCHITECTURE = ""
        _LOAD_ERROR = f"Emotion model could not be loaded: {exc}"
        logger.exception(_LOAD_ERROR)
        return None


def emotion_model_error() -> str:
    return _LOAD_ERROR


def supported_labels() -> list:
    if _LABELS:
        return list(_LABELS)
    if load_emotion_model() is None:
        return []
    return list(_LABELS)


def model_info() -> dict:
    available = load_emotion_model() is not None
    evaluation = load_evaluation()
    times = list(_INFERENCE_TIMES)
    return {
        "model_name": emotion_model_name(),
        "model_version": emotion_model_version(),
        "architecture": _ARCHITECTURE or "DistilBertForSequenceClassification",
        "available": available,
        "labels": supported_labels() if available else [],
        "label_count": len(_LABELS) if available else 0,
        "threshold": current_threshold(),
        "local_inference": True,
        "device": "cpu",
        "error": "" if available else (_LOAD_ERROR or "The emotion model is unavailable."),
        "average_inference_time": round(sum(times) / len(times), 4) if times else evaluation.get("average_inference_time"),
        "evaluation": evaluation,
        "neutral_policy": NEUTRAL_POLICY,
    }


def _clean_text(text: str) -> str:
    cleaned = (text or "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_language_status(text: str) -> str:
    """Return english, roman_urdu, mixed, or unknown without translating."""
    text = (text or "").lower()
    tokens = set(re.findall(r"[a-z]+", text))
    if not tokens:
        return "unknown"
    if re.search(r"[\u0600-\u06ff]", text):
        return "mixed"
    if tokens & ROMAN_URDU_MARKERS:
        return "mixed" if tokens & ENGLISH_MARKERS else "roman_urdu"
    return "english"


def _empty_result(status: str, reason: str, language: str = "unknown") -> dict:
    info = {
        "model_name": emotion_model_name(),
        "model_version": emotion_model_version(),
        "available": _MODEL is not None,
    }
    return {
        "primary_emotion": None,
        "primary_score": None,
        "secondary_emotions": [],
        "all_scores": {},
        "model_name": info["model_name"],
        "model_version": info["model_version"],
        "model_available": info["available"],
        "analysis_status": status,
        "language_status": language,
        "uncertainty": "high",
        "inference_time": 0.0,
        "needs_review": status in {"uncertain", "unsupported_language", "model_unavailable"},
        "reason": reason,
        "threshold": current_threshold(),
        "neutral_policy": NEUTRAL_POLICY,
    }


def _chunks(text: str) -> list:
    tokenizer = _TOKENIZER
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
    )
    token_ids = encoded.get("input_ids") or []
    if len(token_ids) <= MAX_LENGTH:
        return [text]
    body = token_ids[1:-1] if len(token_ids) > 2 else token_ids
    window = MAX_LENGTH - 2
    step = max(1, window - CHUNK_OVERLAP)
    pieces = []
    for start in range(0, len(body), step):
        piece_ids = body[start : start + window]
        pieces.append(tokenizer.decode(piece_ids, skip_special_tokens=True))
        if start + window >= len(body):
            break
    return [piece for piece in pieces if piece.strip()] or [text]


def _scores_for_texts(texts: list) -> list:
    import torch

    encoded = _TOKENIZER(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
    )
    encoded = {key: value.to("cpu") for key, value in encoded.items()}
    with torch.inference_mode():
        logits = _MODEL(**encoded).logits
        probabilities = torch.sigmoid(logits).cpu().tolist()
    if probabilities and isinstance(probabilities[0], float):
        probabilities = [probabilities]
    return probabilities


def _combine_chunk_scores(chunk_scores: list) -> dict:
    combined = {label: 0.0 for label in _LABELS}
    for scores in chunk_scores:
        for index, label in enumerate(_LABELS):
            combined[label] = max(combined[label], float(scores[index]))
    return {label: round(score, 6) for label, score in combined.items()}


def _select_emotions(scores: dict, threshold: float) -> tuple:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    active = [(label, score) for label, score in ranked if score >= threshold]
    non_neutral = [(label, score) for label, score in active if label.lower() != "neutral"]
    if not active:
        return None, None, [], "uncertain"
    if non_neutral:
        primary, primary_score = non_neutral[0]
        secondary = [
            {"label": label, "score": score}
            for label, score in non_neutral[1:]
        ]
        return primary, primary_score, secondary, "analyzed"
    primary, primary_score = active[0]
    return primary, primary_score, [], "neutral"


def _scored_result(scores, threshold):
    primary, score, secondary, status = _select_emotions(scores, threshold)
    uncertainty = "high" if score is None else ("medium" if score < threshold + 0.10 else "low")
    return {
        "primary_emotion": primary,
        "primary_score": score,
        "secondary_emotions": secondary,
        "all_scores": scores,
        "model_name": emotion_model_name(),
        "model_version": emotion_model_version(),
        "model_available": True,
        "analysis_status": status,
        "language_status": "english",
        "uncertainty": uncertainty,
        "needs_review": uncertainty != "low",
        "reason": NEUTRAL_POLICY if status == "neutral" else "",
        "threshold": threshold,
        "neutral_policy": NEUTRAL_POLICY,
    }


def analyze_emotions(text: str) -> dict:
    """Use the same decision rules for single submissions and batch jobs."""
    return analyze_emotions_batch([text])[0]


def analyze_emotions_batch(texts: list) -> list:
    """Score eligible chunks together, preserving input order and complaint boundaries."""
    if not texts:
        return []
    started = time.perf_counter()
    results = [None] * len(texts)
    pending = {}
    for index, text in enumerate(texts):
        cleaned = _clean_text(text)
        language = detect_language_status(cleaned)
        if not cleaned:
            results[index] = _empty_result("not_analyzed", "Emotion analysis needs complaint text.", language)
        elif language != "english":
            results[index] = _empty_result(
                "unsupported_language",
                "This English model does not score mixed, Roman Urdu or unidentified text.",
                language,
            )
        else:
            pending[index] = cleaned

    if pending:
        try:
            if load_emotion_model() is None or _TOKENIZER is None or not _LABELS:
                raise RuntimeError(emotion_model_error() or "Emotion model is unavailable.")
            threshold = current_threshold()
            chunks = [(index, part) for index, text in pending.items() for part in _chunks(text)]
            scores = {index: [] for index in pending}
            for start in range(0, len(chunks), 8):
                batch = chunks[start : start + 8]
                output = _scores_for_texts([text for _, text in batch])
                for (index, _), values in zip(batch, output, strict=True):
                    scores[index].append(values)
            for index, parts in scores.items():
                results[index] = _scored_result(_combine_chunk_scores(parts), threshold)
        except Exception as exc:
            logger.warning("Emotion scoring unavailable: %s", type(exc).__name__)
            for index in pending:
                results[index] = _empty_result("model_unavailable", "Emotion scoring unavailable.", "english")

    elapsed = round((time.perf_counter() - started) / len(texts), 4)
    for result in results:
        result["inference_time"] = elapsed
    if pending and _MODEL is not None:
        _INFERENCE_TIMES.append(elapsed)
        del _INFERENCE_TIMES[:-200]
    return results
