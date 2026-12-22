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
