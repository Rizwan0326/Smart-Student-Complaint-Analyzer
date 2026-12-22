"""Safe email migration and startup-seeding checks. Uses temporary databases only."""

import importlib.util
import sqlite3
from pathlib import Path

from app import create_app
from app.models import User
from config import DevelopmentConfig

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "migrate_au_emails.py"


def load_migration():
    spec = importlib.util.spec_from_file_location("migrate_au_emails", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_legacy_database(path):
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT
        )
        """)
    conn.execute("""
        CREATE TABLE complaints (
            id INTEGER PRIMARY KEY,
            student_id INTEGER NOT NULL,
            title TEXT NOT NULL
        )
        """)
    conn.executemany(
        "INSERT INTO users (id, name, email, password_hash, role) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Campus Administrator", "admin@smartcampus.com", "hash-admin", "admin"),
            (2, "Aarav Sharma", "student@smartcampus.com", "hash-student", "student"),
            (3, "Priya Patel", "priya@smartcampus.com", "hash-priya", "student"),
            (4, "Rohan Verma", "rohan@smartcampus.com", "hash-rohan", "student"),
        ],
    )
    conn.execute(
        "INSERT INTO complaints (id, student_id, title) VALUES (10, 2, 'Library Wi-Fi')"
    )
    conn.commit()
    conn.close()


def test_migration_renames_in_place_and_is_idempotent(tmp_path):
    db_path = tmp_path / "database.db"
    create_legacy_database(db_path)
    migrate = load_migration().migrate

    assert migrate(db_path) == 0
    assert migrate(db_path) == 0

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT id, email, password_hash, role FROM users ORDER BY id"
    ).fetchall()
    complaint = conn.execute("SELECT id, student_id, title FROM complaints").fetchone()
    conn.close()

    assert rows == [
        (1, "100001@students.au.edu.pk", "hash-admin", "admin"),
        (2, "242715@students.au.edu.pk", "hash-student", "student"),
        (3, "242716@students.au.edu.pk", "hash-priya", "student"),
        (4, "242717@students.au.edu.pk", "hash-rohan", "student"),
    ]
    assert complaint == (10, 2, "Library Wi-Fi")


def test_migration_leaves_conflicting_rows_unchanged(tmp_path):
    db_path = tmp_path / "database.db"
    create_legacy_database(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO users (id, name, email, password_hash, role) VALUES (?, ?, ?, ?, ?)",
        (5, "Other Admin", "100001@students.au.edu.pk", "hash-other", "admin"),
    )
    conn.commit()
    conn.close()

    assert load_migration().migrate(db_path) == 0

    conn = sqlite3.connect(db_path)
    admin_old = conn.execute(
        "SELECT email, password_hash FROM users WHERE id = 1"
    ).fetchone()
    admin_new = conn.execute(
        "SELECT email, password_hash FROM users WHERE id = 5"
    ).fetchone()
    student = conn.execute("SELECT email FROM users WHERE id = 2").fetchone()
    complaint_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    conn.close()

    assert admin_old == ("admin@smartcampus.com", "hash-admin")
    assert admin_new == ("100001@students.au.edu.pk", "hash-other")
    assert student == ("242715@students.au.edu.pk",)
    assert complaint_count == 1


def test_migration_missing_database_does_not_create_one(tmp_path):
    missing = tmp_path / "missing.db"
    assert load_migration().migrate(missing) == 0
    assert missing.exists() is False


def test_startup_seeding_skips_existing_legacy_and_new_accounts(tmp_path, monkeypatch):
    legacy_db = tmp_path / "legacy.db"
    create_legacy_database(legacy_db)
    fresh_db = tmp_path / "fresh.db"
    legacy_uri = "sqlite:///" + legacy_db.as_posix()
    fresh_uri = "sqlite:///" + fresh_db.as_posix()

    monkeypatch.delenv("SEED_DEMO_ACCOUNTS", raising=False)
    monkeypatch.setattr(
        DevelopmentConfig, "SQLALCHEMY_DATABASE_URI", legacy_uri, raising=False
    )
    monkeypatch.setattr(
        DevelopmentConfig, "SQLALCHEMY_ENGINE_OPTIONS", {}, raising=False
    )
    create_app("development")
    legacy_again = create_app("development")
    with legacy_again.app_context():
        emails = sorted(user.email for user in User.query.all())
        assert User.query.count() == 5
        assert all(user.approval_status == "approved" for user in User.query.all())
        assert "100001@students.au.edu.pk" not in emails
        assert "242715@students.au.edu.pk" not in emails
        assert "admin@smartcampus.com" in emails
        assert "student@smartcampus.com" in emails
        staff = User.query.filter_by(email="100002@students.au.edu.pk").one()
        assert staff.role == "staff"
        assert staff.check_password("Staff@123") is True
        assert emails.count("100002@students.au.edu.pk") == 1

    monkeypatch.setattr(
        DevelopmentConfig, "SQLALCHEMY_DATABASE_URI", fresh_uri, raising=False
    )
    first = create_app("development")
    second = create_app("development")
    with second.app_context():
        emails = sorted(user.email for user in User.query.all())
        assert emails == [
            "100001@students.au.edu.pk",
            "100002@students.au.edu.pk",
            "242715@students.au.edu.pk",
        ]
        admin = User.query.filter_by(email="100001@students.au.edu.pk").one()
        student = User.query.filter_by(email="242715@students.au.edu.pk").one()
        staff = User.query.filter_by(email="100002@students.au.edu.pk").one()
        assert admin.role == "admin"
        assert student.role == "student"
        assert staff.role == "staff"
        assert admin.check_password("Admin@123") is True
        assert student.check_password("Student@123") is True
        assert staff.check_password("Staff@123") is True
        assert student.approval_status == "approved"
        assert admin.approval_status == "approved"
        assert User.query.count() == 3
        assert first is not None
