"""Database models for Users and Student Complaints."""

from datetime import datetime, timezone
import json
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from sqlalchemy import event
from sqlalchemy.engine import Engine
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
    """Enforce foreign keys on SQLite. Other databases ignore this command."""
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
    except Exception:
        return


event.listen(Engine, "connect", _enable_sqlite_foreign_keys)


def utc_now():
    """Return current UTC time."""
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    """User model representing students and administrative staff."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(
        db.String(120), unique=True, nullable=False, index=True
    )  # numbers@students.au.edu.pk
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(
        db.String(20), default="student", nullable=False
    )  # 'student' | 'admin' | 'staff'
    # Existing accounts stay approved. New self-registrations are set to pending.
    approval_status = db.Column(db.String(20), default="approved", nullable=False)
    # Staff are linked to one department office. Null on student and admin rows.
    department = db.Column(db.String(100), nullable=True)
    # Null on older rows means the account can sign in. False means deactivated.
    # This is not named is_active, because Flask-Login uses that name.
    login_enabled = db.Column(db.Boolean, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    # Relationship to complaints submitted by this user
    complaints = db.relationship(
        "Complaint",
        backref="student",
        lazy=True,
        cascade="all, delete-orphan",
        order_by="desc(Complaint.created_at)",
    )

    def set_password(self, password: str):
        """Hash and set user password."""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        """Verify password against stored hash."""
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self) -> bool:
        """Check if user has administrative privileges."""
        return self.role == "admin"

    @property
    def is_staff(self) -> bool:
        """Department staff see only the office they are linked to."""
        return self.role == "staff"

    @property
    def account_active(self) -> bool:
        """Older rows have no flag and stay active."""
        return self.login_enabled is not False

    @property
    def is_approved(self) -> bool:
        """Administrators and staff are approved by creation. Students need an explicit approval."""
        if self.role in ("admin", "staff"):
            return True
        return self.approval_status == "approved"

    def to_dict(self) -> dict:
        """Convert user instance to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "role": self.role,
            "approval_status": (
                "approved" if self.role == "admin" else self.approval_status
            ),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<User {self.email} ({self.role})>"


class StudentInvite(db.Model):
    """A student the admin added before they sign up. They are already approved."""

    __tablename__ = "student_invites"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    def __repr__(self):
        return f"<StudentInvite {self.email}>"


class Complaint(db.Model):
    """Complaint model containing student grievances and ML/NLP analytical attributes."""

    __tablename__ = "complaints"

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    title = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, nullable=False)

    # NLP & Machine Learning Derived Fields
    category = db.Column(db.String(80), nullable=False, default="Other")
    sentiment = db.Column(
        db.String(30), nullable=False, default="Neutral"
    )  # 'Positive' | 'Neutral' | 'Negative'
    sentiment_score = db.Column(db.Float, nullable=False, default=0.0)
    priority = db.Column(
        db.String(20), nullable=False, default="Low"
    )  # 'High' | 'Medium' | 'Low'
    department = db.Column(
        db.String(100), nullable=False, default="Administrative Office"
    )
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    # Null on older rows means the stored confidence number is a real score.
    # True means the model did not return a score. The number is not shown.
    confidence_missing = db.Column(db.Boolean, nullable=True)
    keywords = db.Column(
        db.Text, nullable=True, default="[]"
    )  # JSON-encoded list of keywords

    # Lifecycle & Resolution Fields
    status = db.Column(
        db.String(30), nullable=False, default="Pending"
    )  # 'Pending' | 'In Progress' | 'Resolved' | 'Rejected'
    admin_response = db.Column(db.Text, nullable=True)

    # Timestamps
    created_at = db.Column(db.DateTime, default=utc_now, index=True)
    updated_at = db.Column(db.DateTime, default=utc_now, onupdate=utc_now)

    # Optional AI fields. Older rows stay valid when these are empty.
    ai_summary = db.Column(db.Text, nullable=True)
    ai_explanation = db.Column(db.Text, nullable=True)
    ai_model_version = db.Column(db.String(80), nullable=True)
    predicted_at = db.Column(db.DateTime, nullable=True)

    @property
    def keywords_list(self) -> list:
        """Retrieve keywords as Python list."""
        if not self.keywords:
            return []
        try:
            return json.loads(self.keywords)
        except Exception:
            return [k.strip() for k in self.keywords.split(",") if k.strip()]

    @property
    def explanation_data(self) -> dict:
        if not self.ai_explanation:
            return {}
        try:
            loaded = json.loads(self.ai_explanation)
        except Exception:
            return {}
        return loaded if isinstance(loaded, dict) else {}

    def set_keywords(self, kw_list: list):
        """Serialize keywords list to JSON string."""
        if isinstance(kw_list, list):
            self.keywords = json.dumps(kw_list)
        else:
            self.keywords = json.dumps([])

    def to_dict(self) -> dict:
        """Serialize complaint model to dictionary for REST API."""
        return {
            "id": self.id,
            "student_id": self.student_id,
            "student_name": self.student.name if self.student else None,
            "student_email": self.student.email if self.student else None,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "sentiment": self.sentiment,
            "sentiment_score": round(self.sentiment_score, 2),
            "priority": self.priority,
            "department": self.department,
            "confidence": (
                None
                if self.confidence_missing
                else (
                    None
                    if self.confidence is None
                    else round(float(self.confidence), 1)
                )
            ),
            "keywords": self.keywords_list,
            "status": self.status,
            "admin_response": self.admin_response,
            "ai_summary": self.ai_summary,
            "ai_explanation": self.explanation_data,
            "ai_model_version": self.ai_model_version,
            "predicted_at": (
                self.predicted_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.predicted_at
                else None
            ),
            "created_at": (
                self.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.created_at
                else None
            ),
            "updated_at": (
                self.updated_at.strftime("%Y-%m-%d %H:%M:%S")
                if self.updated_at
                else None
            ),
        }

    def __repr__(self):
        return f"<Complaint #{self.id}: {self.title[:30]} ({self.status})>"

    @property
    def confidence_text(self) -> str:
        """Shown score. A missing prediction is not displayed as 0%."""
        if self.confidence_missing or self.confidence is None:
            return "Not available"
        return f"{round(float(self.confidence), 1)}%"

    @property
    def confidence_is_low(self) -> bool:
        """Informational only. It does not change department or status."""
        if self.confidence_missing or self.confidence is None:
            return False
        return float(self.confidence) < 30.0

    @property
    def needs_admin_review(self) -> bool:
        """Low confidence is flagged for an administrator. Routing stays as saved."""
        return self.confidence_is_low

    responses = db.relationship(
        "ComplaintResponse",
        backref="complaint",
        lazy=True,
    )
    status_events = db.relationship(
        "ComplaintStatusEvent",
        backref="complaint",
        lazy=True,
    )


class ComplaintDuplicate(db.Model):
    """A suggested related complaint. Nothing is merged or deleted."""

    __tablename__ = "complaint_duplicates"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    related_complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    similarity = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now)

    complaint = db.relationship("Complaint", foreign_keys=[complaint_id])
    related = db.relationship("Complaint", foreign_keys=[related_complaint_id])


class ComplaintResponse(db.Model):
    """One reply from an administrator or department staff member."""

    __tablename__ = "complaint_responses"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    author_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    body = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now)

    author = db.relationship("User")


class ComplaintStatusEvent(db.Model):
    """One recorded status change, with the time it happened."""

    __tablename__ = "complaint_status_events"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    old_status = db.Column(db.String(30), nullable=True)
    new_status = db.Column(db.String(30), nullable=False)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")


class ComplaintCorrection(db.Model):
    """An admin category correction kept for a later retraining pass."""

    __tablename__ = "complaint_corrections"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    original_category = db.Column(db.String(80), nullable=False)
    corrected_category = db.Column(db.String(80), nullable=False)
    complaint_text = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now)


class DepartmentOffice(db.Model):
    """A department name an administrator can rename. Complaints keep their text."""

    __tablename__ = "department_offices"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False)
    category = db.Column(db.String(80), nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now)


def delete_complaint_record(complaint):
    """Delete one complaint and only the rows that belong to it.

    Duplicate suggestions are removed in both directions. Other complaints,
    users, and unrelated suggestions stay in the database.
    """
    complaint_id = complaint.id
    ComplaintDuplicate.query.filter(
        db.or_(
            ComplaintDuplicate.complaint_id == complaint_id,
            ComplaintDuplicate.related_complaint_id == complaint_id,
        )
    ).delete(synchronize_session=False)
    ComplaintResponse.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintStatusEvent.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintCorrection.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    db.session.delete(complaint)
