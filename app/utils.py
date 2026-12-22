"""Utility functions, decorators, and Jinja helper filters."""

import re
from functools import wraps
from urllib.parse import urlparse
from flask import flash, redirect, url_for, request, jsonify
from flask_login import current_user, logout_user

# Air University account email. Digits only, same rule for every role.
INSTITUTIONAL_EMAIL_RE = re.compile(r"^[0-9]+@students\.au\.edu\.pk$")
INSTITUTIONAL_EMAIL_MESSAGE = (
    "Use an Air University email in the form numbers@students.au.edu.pk "
    "(for example, 242715@students.au.edu.pk)."
)

DEMO_ADMIN_EMAIL = "100001@students.au.edu.pk"
DEMO_STUDENT_EMAIL = "242715@students.au.edu.pk"
DEMO_STUDENT_2_EMAIL = "242716@students.au.edu.pk"
DEMO_STUDENT_3_EMAIL = "242717@students.au.edu.pk"

# Informational only. It does not change department, status, or routing.
CONFIDENCE_REVIEW_NOTE = (
    "Needs Admin Review. This confidence score is below 30%. "
    "It is shown for review and does not change the department or status."
)

# Legacy demo addresses renamed in place by scripts/migrate_au_emails.py.
LEGACY_EMAIL_MAP = {
    "admin@smartcampus.com": DEMO_ADMIN_EMAIL,
    "student@smartcampus.com": DEMO_STUDENT_EMAIL,
    "priya@smartcampus.com": DEMO_STUDENT_2_EMAIL,
    "rohan@smartcampus.com": DEMO_STUDENT_3_EMAIL,
}


def normalize_email(email: str) -> str:
    """Trim surrounding whitespace and lowercase an email address."""
    return (email or "").strip().lower()


def is_valid_institutional_email(email: str) -> bool:
    """Return True when email matches numbers@students.au.edu.pk.

    The rule is applied after trimming and lowercasing, and it is the same
    for every account role, including students, administrators, and
    department staff.
    """
    return INSTITUTIONAL_EMAIL_RE.match(normalize_email(email)) is not None


def safe_next_url(target):
    """Allow only a same-site relative path. Reject protocol-relative URLs."""
    if not target or not isinstance(target, str):
        return None
    target = target.strip()
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc:
        return None
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        return None
    return target


def home_for(user):
    """Return the page a signed-in user is allowed to open."""
    if user.is_admin:
        return url_for("admin.dashboard")
    if user.is_staff:
        return url_for("staff.dashboard")
    if not user.is_approved:
        return url_for("student.account_status")
    return url_for("student.dashboard")


def admin_required(f):
    """Decorator to enforce that the logged-in user has the admin role."""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            flash(
                "Please log in with an administrator account to access this page.",
                "warning",
            )
            return redirect(url_for("auth.login", next=request.url))
        if not current_user.is_admin:
            if request.path.startswith("/api/"):
                return (
                    jsonify({"error": "Forbidden: Administrator privileges required"}),
                    403,
                )
            flash("Access denied. Administrator privileges required.", "danger")
            return redirect(home_for(current_user))
        return f(*args, **kwargs)

    return decorated_function


def staff_required(f):
    """Decorator to enforce that the logged-in user is department staff."""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash(
                "Please log in with a department staff account to access this page.",
                "warning",
            )
            return redirect(url_for("auth.login", next=request.url))
        if not current_user.is_staff:
            flash("Access denied. Department staff privileges required.", "danger")
            return redirect(home_for(current_user))
        if not current_user.account_active:
            flash("This staff account is deactivated.", "danger")
            return redirect(url_for("auth.logout"))
        return f(*args, **kwargs)

    return decorated_function


def student_required(f):
    """Allow an approved, active student and nobody else."""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        if not current_user.account_active:
            logout_user()
            if request.path.startswith("/api/"):
                return jsonify({"error": "This account is deactivated."}), 403
            flash("This account is deactivated.", "danger")
            return redirect(url_for("auth.login"))
        if getattr(current_user, "role", None) != "student":
            if request.path.startswith("/api/"):
                return jsonify({"error": "Forbidden: Student access required"}), 403
            flash("Access denied. Student access required.", "danger")
            return redirect(home_for(current_user))
        if not current_user.is_approved:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Account approval is required."}), 403
            return redirect(url_for("student.account_status"))
        return f(*args, **kwargs)

    return decorated_function


def format_priority_badge(priority: str) -> str:
    """Return Bootstrap badge class for priority levels."""
    mapping = {
        "High": "badge-priority-high",
        "Medium": "badge-priority-medium",
        "Low": "badge-priority-low",
    }
    return mapping.get(priority, "bg-secondary")


def format_status_badge(status: str) -> str:
    """Return Bootstrap badge class for complaint status."""
    mapping = {
        "Pending": "badge-status-pending",
        "In Progress": "badge-status-progress",
        "Resolved": "badge-status-resolved",
        "Rejected": "badge-status-rejected",
    }
    return mapping.get(status, "bg-secondary")


def format_sentiment_badge(sentiment: str) -> str:
    """Return badge class for sentiment levels."""
    mapping = {
        "Positive": "badge-sentiment-pos",
        "Neutral": "badge-sentiment-neu",
        "Negative": "badge-sentiment-neg",
    }
    return mapping.get(sentiment, "bg-secondary")
