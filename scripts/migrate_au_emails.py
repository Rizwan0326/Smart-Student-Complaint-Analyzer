"""Rename legacy demo emails in place.

Safe to run more than once. Updates only the four known @smartcampus.com
addresses. Does not delete users, complaints, or tables, and does not seed data.

Usage (from the project root, the folder that contains app/ and instance/):

    python scripts/migrate_au_emails.py
"""

import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.utils import LEGACY_EMAIL_MAP

DEFAULT_DB_PATH = BASE_DIR / 'instance' / 'database.db'


def migrate(db_path=None):
    """Update legacy emails on an existing SQLite database.

    Returns 0 when the database is missing, already current, or updated.
    Conflicting rows are left unchanged and reported. User ids, password
    hashes, and complaint rows are not modified except for the email column
    on a renamed user.
    """
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    if not path.exists():
        print(f"No SQLite database at {path}. Nothing to migrate.")
        return 0

    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'users'"
        )
        if cursor.fetchone() is None:
            print("No users table found. Nothing to migrate.")
            return 0

        updated = 0
        for old_email, new_email in LEGACY_EMAIL_MAP.items():
            cursor.execute(
                "SELECT id, email, password_hash FROM users WHERE email = ?",
                (old_email,),
            )
            source = cursor.fetchone()
            cursor.execute(
                "SELECT id, email FROM users WHERE email = ?",
                (new_email,),
            )
            target = cursor.fetchone()

            if source is None:
                if target is None:
                    print(f"[skip] {old_email} is not present.")
                else:
                    print(f"[ok]   {new_email} already present (id={target['id']}).")
                continue

            if target is not None and target['id'] != source['id']:
                print(
                    f"[conflict] {old_email} (id={source['id']}) and "
                    f"{new_email} (id={target['id']}) both exist. Left unchanged."
                )
                continue

            cursor.execute(
                "UPDATE users SET email = ? WHERE id = ?",
                (new_email, source['id']),
            )
            updated += cursor.rowcount
            print(f"[updated] id={source['id']}: {old_email} -> {new_email}")

        conn.commit()
        print(
            f"Done. Updated {updated} account(s). "
            "User ids, password hashes, and complaints were not deleted."
        )
        return 0
    finally:
        conn.close()


if __name__ == '__main__':
    raise SystemExit(migrate())
