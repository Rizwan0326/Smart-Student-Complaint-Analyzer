import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


DEV_SECRET_KEY = "smartcampus-dev-key-college-mini-project-2026"


class Config:
    """Base application configuration."""

    SECRET_KEY = os.environ.get("SECRET_KEY") or DEV_SECRET_KEY
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    CSRF_ENABLED = True
    CORS_ORIGINS = os.environ.get(
        "CORS_ORIGINS",
        "http://127.0.0.1:5000,http://localhost:5000",
    )

    # SQLAlchemy database configuration
    db_url = os.environ.get("DATABASE_URL")
    # Heroku/Render may give postgres:// — upgrade to postgresql+psycopg2://
    if db_url and db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
    # Force psycopg2 dialect explicitly (prevents SQLAlchemy from trying psycopg3)
    elif db_url and db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    # Ensure sslmode=require is present for cloud PostgreSQL (Supabase / Render)
    if db_url and "postgresql" in db_url and "sslmode" not in db_url:
        separator = "&" if "?" in db_url else "?"
        db_url = f"{db_url}{separator}sslmode=require"

    if db_url:
        SQLALCHEMY_DATABASE_URI = db_url
    else:
        # Check if running in a serverless/read-only environment (e.g., Vercel / AWS Lambda)
        is_serverless = bool(
            os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
        )
        if is_serverless:
            sqlite_path = Path(tempfile.gettempdir()) / "database.db"
        else:
            sqlite_path = BASE_DIR / "instance" / "database.db"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{sqlite_path}"

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Enable connection health check / pool pre-ping for cloud databases like Supabase
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
        "pool_recycle": 300,
    }

    # ML & Model Paths
    MODELS_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data"
    MODEL_PATH = MODELS_DIR / "complaint_classifier.pkl"
    VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
    DATASET_PATH = DATA_DIR / "complaints_dataset.csv"
    SPAM_MODEL_PATH = MODELS_DIR / "spam_classifier.pkl"
    SPAM_VECTORIZER_PATH = MODELS_DIR / "spam_vectorizer.pkl"
    SPAM_EVALUATION_PATH = MODELS_DIR / "spam_evaluation.json"
    SPAM_REVIEW_THRESHOLD = float(os.environ.get("SPAM_REVIEW_THRESHOLD", "0.55"))
    SPAM_LOW_CONFIDENCE = float(os.environ.get("SPAM_LOW_CONFIDENCE", "0.45"))
    SEMANTIC_BACKEND = os.environ.get("SEMANTIC_BACKEND", "sentence-bert")
    SENTENCE_MODEL = os.environ.get(
        "SENTENCE_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    SENTENCE_MODEL_DIR = MODELS_DIR / "hf_cache"
    SEMANTIC_EVALUATION_PATH = MODELS_DIR / "semantic_similarity_evaluation.json"
    TFIDF_SIMILARITY_THRESHOLD = float(
        os.environ.get("DUPLICATE_SIMILARITY_THRESHOLD", "0.34")
    )
    SBERT_SIMILARITY_THRESHOLD = float(
        os.environ.get("SBERT_SIMILARITY_THRESHOLD", "0.70")
    )
    EMOTION_MODEL = os.environ.get("EMOTION_MODEL", "BruceIC/emoticare")
    EMOTION_MODEL_VERSION = os.environ.get(
        "EMOTION_MODEL_VERSION", "emoticare-distilbert-goemotions-v2"
    )
    EMOTION_MODEL_DIR = MODELS_DIR / "hf_cache"
    EMOTION_EVALUATION_PATH = MODELS_DIR / "emotion_evaluation.json"
    EMOTION_ALLOW_DOWNLOAD = os.environ.get("EMOTION_ALLOW_DOWNLOAD", "0")
    EMOTION_THRESHOLD = float(os.environ.get("EMOTION_THRESHOLD", "0.45"))
    MULTILABEL_MODEL_PATH = MODELS_DIR / "multilabel_classifier.pkl"
    MULTILABEL_VECTORIZER_PATH = MODELS_DIR / "multilabel_vectorizer.pkl"
    MULTILABEL_BINARIZER_PATH = MODELS_DIR / "multilabel_binarizer.pkl"
    MULTILABEL_THRESHOLDS_PATH = MODELS_DIR / "multilabel_thresholds.json"
    MULTILABEL_EVALUATION_PATH = MODELS_DIR / "multilabel_evaluation.json"
    MULTILABEL_MODEL_VERSION = os.environ.get(
        "MULTILABEL_MODEL_VERSION", "ovr-logreg-tfidf-v1"
    )
    SMART_REPLY_MODEL_PATH = MODELS_DIR / "smart_reply_svm.pkl"
    SMART_REPLY_VECTORIZER_PATH = MODELS_DIR / "smart_reply_vectorizer.pkl"
    SMART_REPLY_ENCODER_PATH = MODELS_DIR / "smart_reply_label_encoder.pkl"
    SMART_REPLY_EVALUATION_PATH = MODELS_DIR / "smart_reply_evaluation.json"
    SMART_REPLY_METADATA_PATH = MODELS_DIR / "smart_reply_metadata.json"
    SMART_REPLY_MODEL_VERSION = os.environ.get(
        "SMART_REPLY_MODEL_VERSION", "svm-tfidf-smart-reply-v1"
    )
    NER_MODEL_PATH = MODELS_DIR / "ner_crf_model.pkl"
    NER_EVALUATION_PATH = MODELS_DIR / "ner_evaluation.json"
    NER_METADATA_PATH = MODELS_DIR / "ner_metadata.json"
    NER_MODEL_VERSION = os.environ.get("NER_MODEL_VERSION", "crf-campus-ner-v1")

    # Safely ensure required runtime directories exist
    try:
        os.makedirs(BASE_DIR / "instance", exist_ok=True)
        os.makedirs(MODELS_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
    except Exception:
        # Ignore on read-only serverless filesystems (e.g., Vercel)
        pass


class DevelopmentConfig(Config):
    """Development environment configuration."""

    DEBUG = True


class TestingConfig(Config):
    """Testing environment configuration."""

    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    SQLALCHEMY_ENGINE_OPTIONS = {}
    WTF_CSRF_ENABLED = False
    CSRF_ENABLED = False
    SECRET_KEY = "test-secret-key"
    SEMANTIC_BACKEND = "tfidf"
    EMOTION_ALLOW_DOWNLOAD = False


class ProductionConfig(Config):
    """Production environment configuration."""

    DEBUG = False
    SESSION_COOKIE_SECURE = True


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
