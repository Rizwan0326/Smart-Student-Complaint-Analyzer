"""Authentication controller: Registration, Login, and Session Termination."""

from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user
from app.models import db, User, StudentInvite
from app.utils import (
    INSTITUTIONAL_EMAIL_MESSAGE,
    home_for,
    is_valid_institutional_email,
    normalize_email,
    safe_next_url,
)

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Handle user authentication for students and administrators."""
    if current_user.is_authenticated:
        return redirect(home_for(current_user))

    if request.method == "POST":
        email = normalize_email(request.form.get("email", ""))
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        if not email or not password:
            flash("Please enter both email address and password.", "warning")
            return render_template("login.html", email=email)

        if not is_valid_institutional_email(email):
            flash(INSTITUTIONAL_EMAIL_MESSAGE, "warning")
            return render_template("login.html", email=email)

        try:
            user = User.query.filter_by(email=email).first()
        except Exception as e:
            flash(
                f"Database connection error: Unable to authenticate. Please check database settings or try again.",
                "danger",
            )
            return render_template("login.html", email=email)

        if not user or not user.check_password(password):
            flash(
                "Invalid email or password. Please verify your credentials.", "danger"
            )
            return render_template("login.html", email=email)

        if not user.account_active:
            flash(
                "This account is deactivated. An administrator can turn it back on.",
                "danger",
            )
            return render_template("login.html", email=email)

        login_user(user, remember=remember)

        if not user.is_approved:
            if user.approval_status == "rejected":
                flash(
                    "This account was not approved, so the dashboard and complaint form stay closed.",
                    "danger",
                )
            else:
                flash("This account is waiting for administrator approval.", "warning")
            return redirect(url_for("student.account_status"))

        flash(f"Welcome back, {user.name}!", "success")

        # Redirect to intended next url or role dashboard
        next_page = safe_next_url(request.args.get("next"))
        if next_page:
            return redirect(next_page)

        return redirect(home_for(user))

    return render_template("login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Handle new student account registration."""
    if current_user.is_authenticated:
        return redirect(home_for(current_user))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = normalize_email(request.form.get("email", ""))
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validations
        if not name or not email or not password:
            flash("All required fields must be filled.", "warning")
            return render_template("register.html", name=name, email=email)

        if not is_valid_institutional_email(email):
            flash(INSTITUTIONAL_EMAIL_MESSAGE, "warning")
            return render_template("register.html", name=name, email=email)

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "warning")
            return render_template("register.html", name=name, email=email)

        if password != confirm_password:
            flash("Passwords do not match. Please try again.", "danger")
            return render_template("register.html", name=name, email=email)

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash(
                "An account with this email address already exists. Please log in.",
                "info",
            )
            return redirect(url_for("auth.login"))

        invite = StudentInvite.query.filter_by(email=email).first()
        if invite:
            new_student = User(
                name=invite.name or name,
                email=email,
                role="student",
                approval_status="approved",
            )
            new_student.set_password(password)
            db.session.add(new_student)
            db.session.delete(invite)
            db.session.commit()
            login_user(new_student)
            flash(
                "Your account was already approved. You can use the dashboard and submit complaints.",
                "success",
            )
            return redirect(url_for("student.dashboard"))

        # Create new student account
        new_student = User(
            name=name,
            email=email,
            role="student",
            approval_status="pending",
        )
        new_student.set_password(password)

        db.session.add(new_student)
        db.session.commit()

        login_user(new_student)
        flash(
            "Account created. An administrator must approve it before you can open the dashboard or submit a complaint.",
            "info",
        )
        return redirect(url_for("student.account_status"))

    return render_template("register.html")


@auth_bp.route("/logout")
@login_required
def logout():
    """Terminate current user session."""
    logout_user()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("routes.index"))
