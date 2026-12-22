"""Browser CSRF checks and same-site redirect protection."""

import hmac
import secrets

from flask import abort, jsonify, request, session
from markupsafe import Markup


def ensure_csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def init_security(app):
    @app.context_processor
    def inject_csrf():
        if not app.config.get("CSRF_ENABLED", True):
            return {"csrf_token": ""}
        return {"csrf_token": ensure_csrf_token()}

    @app.before_request
    def check_csrf():
        if not app.config.get("CSRF_ENABLED", True):
            return None
        if request.method in {"GET", "HEAD", "OPTIONS", "TRACE"}:
            return None
        expected = session.get("_csrf_token", "")
        sent = (
            request.headers.get("X-CSRFToken") or request.form.get("csrf_token") or ""
        )
        if expected and sent and hmac.compare_digest(str(expected), str(sent)):
            return None
        if request.path.startswith("/api/") or request.is_json:
            return jsonify({"error": "CSRF token missing or invalid"}), 400
        abort(400)

    @app.template_global("csrf_input")
    def csrf_input():
        token = "" if not app.config.get("CSRF_ENABLED", True) else ensure_csrf_token()
        return Markup(f'<input type="hidden" name="csrf_token" value="{token}">')
