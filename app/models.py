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

    # Spam detection. Older rows stay not_analyzed until they are scored.
    spam_label = db.Column(db.String(30), nullable=True, default="not_analyzed")
    spam_confidence = db.Column(db.Float, nullable=True)
    spam_reason = db.Column(db.Text, nullable=True)
    needs_spam_review = db.Column(db.Boolean, nullable=True, default=False)
    spam_model_version = db.Column(db.String(80), nullable=True)
    spam_original_label = db.Column(db.String(30), nullable=True)
    spam_original_confidence = db.Column(db.Float, nullable=True)

    # Emotion detection. Older rows stay not_analyzed until they are scored.
    primary_emotion = db.Column(db.String(40), nullable=True)
    emotion_score = db.Column(db.Float, nullable=True)
    emotion_scores_json = db.Column(db.Text, nullable=True)
    emotion_analysis_status = db.Column(db.String(40), nullable=True, default="not_analyzed")
    emotion_model_name = db.Column(db.String(160), nullable=True)
    emotion_model_version = db.Column(db.String(80), nullable=True)
    emotion_analyzed_at = db.Column(db.DateTime, nullable=True)
    emotion_needs_review = db.Column(db.Boolean, nullable=True, default=False)
    emotion_original_primary = db.Column(db.String(40), nullable=True)
    emotion_original_score = db.Column(db.Float, nullable=True)
    emotion_original_scores_json = db.Column(db.Text, nullable=True)
    emotion_original_status = db.Column(db.String(40), nullable=True)

    # Multi-label category detection. Older rows stay not_analyzed until scored.
    multilabel_analysis_status = db.Column(
        db.String(40), nullable=True, default="not_analyzed"
    )
    multilabel_model_version = db.Column(db.String(80), nullable=True)
    multilabel_analyzed_at = db.Column(db.DateTime, nullable=True)
    multilabel_needs_review = db.Column(db.Boolean, nullable=True, default=False)
    multilabel_original_json = db.Column(db.Text, nullable=True)
    multilabel_detected_count = db.Column(db.Integer, nullable=True)

    # Named entity recognition. Older rows stay not_analyzed until scored.
    ner_analysis_status = db.Column(db.String(40), nullable=True, default="not_analyzed")
    ner_model_version = db.Column(db.String(80), nullable=True)
    ner_analyzed_at = db.Column(db.DateTime, nullable=True)
    ner_needs_review = db.Column(db.Boolean, nullable=True, default=False)
    ner_entity_count = db.Column(db.Integer, nullable=True)
    ner_source_json = db.Column(db.Text, nullable=True)

    @property
    def emotion_data(self) -> dict:
        from app.emotion_records import emotion_payload

        return emotion_payload(self)

    @property
    def multilabel_data(self) -> dict:
        from app.multilabel_records import student_multilabel_payload

        return student_multilabel_payload(self)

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
        multilabel = self.multilabel_data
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
            "spam_label": self.spam_label or "not_analyzed",
            "spam_confidence": self.spam_confidence,
            "spam_reason": self.spam_reason,
            "needs_spam_review": bool(self.needs_spam_review),
            "spam_model_version": self.spam_model_version,
            "spam_original_label": self.spam_original_label,
            "spam_original_confidence": self.spam_original_confidence,
            "applicable_categories": multilabel["applicable_categories"],
            "additional_categories": multilabel["additional_categories"],
            "suggested_departments": multilabel["suggested_departments"],
            "multilabel_analysis_status": self.multilabel_analysis_status or "not_analyzed",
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
    spam_reviews = db.relationship(
        "SpamReviewEvent",
        backref="complaint",
        lazy=True,
        order_by="SpamReviewEvent.created_at",
    )
    category_predictions = db.relationship(
        "ComplaintCategoryPrediction",
        backref="complaint",
        lazy=True,
        cascade="all, delete-orphan",
    )
    category_review_events = db.relationship(
        "ComplaintCategoryReviewEvent",
        backref="complaint",
        lazy=True,
        order_by="ComplaintCategoryReviewEvent.created_at",
    )
    smart_reply_predictions = db.relationship(
        "SmartReplyPrediction",
        backref="complaint",
        lazy=True,
    )
    smart_reply_feedback = db.relationship(
        "SmartReplyFeedback",
        backref="complaint",
        lazy=True,
    )
    entities = db.relationship(
        "ComplaintEntity",
        backref="complaint",
        lazy=True,
    )
    ner_review_events = db.relationship(
        "NerReviewEvent",
        backref="complaint",
        lazy=True,
    )


# DATABASE MODEL START: records for similarity, spam, multi-label, and clustering features.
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
    detection_method = db.Column(db.String(40), nullable=True)
    model_version = db.Column(db.String(80), nullable=True)
    review_status = db.Column(db.String(30), nullable=True, default="pending")
    created_at = db.Column(db.DateTime, default=utc_now)

    complaint = db.relationship("Complaint", foreign_keys=[complaint_id])
    related = db.relationship("Complaint", foreign_keys=[related_complaint_id])


class ComplaintEmbedding(db.Model):
    """Cached complaint embedding. Regenerated when the text or model changes."""

    __tablename__ = "complaint_embeddings"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    embedding = db.Column(db.Text, nullable=False)
    model_name = db.Column(db.String(160), nullable=False)
    model_version = db.Column(db.String(80), nullable=False, index=True)
    text_fingerprint = db.Column(db.String(64), nullable=False)
    updated_at = db.Column(db.DateTime, default=utc_now, onupdate=utc_now)


class DuplicateReviewEvent(db.Model):
    """Administrator decision on a duplicate suggestion. Complaints are not merged."""

    __tablename__ = "duplicate_review_events"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    related_complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(40), nullable=False)
    previous_status = db.Column(db.String(30), nullable=True)
    new_status = db.Column(db.String(30), nullable=True)
    note = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")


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


class SpamReviewEvent(db.Model):
    """One administrator correction of a spam prediction. The model is not retrained."""

    __tablename__ = "spam_review_events"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(40), nullable=False)
    previous_label = db.Column(db.String(30), nullable=True)
    new_label = db.Column(db.String(30), nullable=True)
    note = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")


class ComplaintCategoryPrediction(db.Model):
    """One detected or administrator-added category for a complaint."""

    __tablename__ = "complaint_category_predictions"
    __table_args__ = (
        db.UniqueConstraint(
            "complaint_id",
            "category",
            "model_version",
            name="uq_complaint_category_model",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    category = db.Column(db.String(80), nullable=False)
    prediction_score = db.Column(db.Float, nullable=True)
    selected_threshold = db.Column(db.Float, nullable=True)
    suggested_department = db.Column(db.String(100), nullable=True)
    model_version = db.Column(db.String(80), nullable=False, default="ovr-logreg-tfidf-v1")
    review_status = db.Column(db.String(30), nullable=True, default="pending")
    is_primary_prediction = db.Column(db.Boolean, nullable=True, default=False)
    source = db.Column(db.String(20), nullable=True, default="model")
    created_at = db.Column(db.DateTime, default=utc_now)
    updated_at = db.Column(db.DateTime, default=utc_now, onupdate=utc_now)


class ComplaintCategoryReviewEvent(db.Model):
    """Administrator decision on a multi-label category suggestion."""

    __tablename__ = "complaint_category_review_events"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(40), nullable=False)
    category = db.Column(db.String(80), nullable=True)
    previous_status = db.Column(db.String(30), nullable=True)
    new_status = db.Column(db.String(30), nullable=True)
    previous_primary = db.Column(db.String(80), nullable=True)
    new_primary = db.Column(db.String(80), nullable=True)
    note = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")


class SmartReplyPrediction(db.Model):
    """One staff or administrator smart-reply recommendation. Nothing is sent."""

    __tablename__ = "smart_reply_predictions"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    predicted_intent = db.Column(db.String(80), nullable=True)
    confidence = db.Column(db.Float, nullable=True)
    suggested_reply = db.Column(db.Text, nullable=True)
    alternative_replies_json = db.Column(db.Text, nullable=True)
    model_name = db.Column(db.String(120), nullable=True)
    model_version = db.Column(db.String(80), nullable=True)
    needs_manual_review = db.Column(db.Boolean, nullable=True, default=False)
    urgent_human_review = db.Column(db.Boolean, nullable=True, default=False)
    inference_time = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")


class SmartReplyFeedback(db.Model):
    """Whether a recommendation was accepted, edited, or rejected. No retraining."""

    __tablename__ = "smart_reply_feedback"

    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(
        db.Integer, db.ForeignKey("smart_reply_predictions.id"), nullable=False, index=True
    )
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(20), nullable=False)
    submitted_text = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now)

    actor = db.relationship("User")
    prediction = db.relationship("SmartReplyPrediction")


class ComplaintEntity(db.Model):
    """One extracted entity. Offsets refer to the stored source field text."""

    __tablename__ = "complaint_entities"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    entity_text = db.Column(db.String(200), nullable=False)
    entity_label = db.Column(db.String(40), nullable=False, index=True)
    start_pos = db.Column(db.Integer, nullable=False)
    end_pos = db.Column(db.Integer, nullable=False)
    source_field = db.Column(db.String(40), nullable=False, default="description")
    confidence = db.Column(db.Float, nullable=True)
    model_version = db.Column(db.String(80), nullable=True)
    review_status = db.Column(db.String(30), nullable=False, default="pending")
    original_text = db.Column(db.String(200), nullable=True)
    original_label = db.Column(db.String(40), nullable=True)
    original_start = db.Column(db.Integer, nullable=True)
    original_end = db.Column(db.Integer, nullable=True)
    predicted_at = db.Column(db.DateTime, default=utc_now)
    is_active = db.Column(db.Boolean, nullable=False, default=True)


class NerReviewEvent(db.Model):
    """Administrator correction history for extracted entities."""

    __tablename__ = "ner_review_events"

    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    entity_id = db.Column(db.Integer, db.ForeignKey("complaint_entities.id"), nullable=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    action = db.Column(db.String(40), nullable=False)
    previous_label = db.Column(db.String(40), nullable=True)
    new_label = db.Column(db.String(40), nullable=True)
    previous_text = db.Column(db.String(200), nullable=True)
    new_text = db.Column(db.String(200), nullable=True)
    note = db.Column(db.Text, nullable=True)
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


class ClusteringRun(db.Model):
    """One completed or failed clustering attempt. Previous runs stay stored."""

    __tablename__ = "clustering_runs"

    id = db.Column(db.Integer, primary_key=True)
    status = db.Column(db.String(20), nullable=False, default="running")
    selected_k = db.Column(db.Integer, nullable=True)
    selection_method = db.Column(db.String(30), nullable=True)
    embedding_backend = db.Column(db.String(40), nullable=True)
    embedding_model = db.Column(db.String(160), nullable=True)
    model_version = db.Column(db.String(80), nullable=True)
    complaint_count = db.Column(db.Integer, nullable=True)
    excluded_count = db.Column(db.Integer, nullable=True)
    silhouette = db.Column(db.Float, nullable=True)
    davies_bouldin = db.Column(db.Float, nullable=True)
    calinski_harabasz = db.Column(db.Float, nullable=True)
    inertia = db.Column(db.Float, nullable=True)
    iterations = db.Column(db.Integer, nullable=True)
    execution_time = db.Column(db.Float, nullable=True)
    elbow_k = db.Column(db.Integer, nullable=True)
    warning = db.Column(db.Text, nullable=True)
    explanation = db.Column(db.Text, nullable=True)
    metrics_json = db.Column(db.Text, nullable=True)
    error_message = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utc_now, index=True)
    completed_at = db.Column(db.DateTime, nullable=True)

    clusters = db.relationship("ComplaintCluster", backref="run", lazy=True)
    assignments = db.relationship("ComplaintClusterAssignment", backref="run", lazy=True)

    @property
    def metrics(self) -> dict:
        if not self.metrics_json:
            return {}
        try:
            loaded = json.loads(self.metrics_json)
        except Exception:
            return {}
        return loaded if isinstance(loaded, dict) else {}


class ComplaintCluster(db.Model):
    """One generated cluster inside a clustering run."""

    __tablename__ = "complaint_clusters"

    id = db.Column(db.Integer, primary_key=True)
    run_id = db.Column(
        db.Integer, db.ForeignKey("clustering_runs.id"), nullable=False, index=True
    )
    cluster_index = db.Column(db.Integer, nullable=False)
    generated_name = db.Column(db.String(120), nullable=False)
    custom_name = db.Column(db.String(120), nullable=True)
    keywords = db.Column(db.Text, nullable=True)
    centroid = db.Column(db.Text, nullable=True)
    size = db.Column(db.Integer, nullable=False, default=0)
    average_distance = db.Column(db.Float, nullable=True)
    silhouette = db.Column(db.Float, nullable=True)
    representative_ids = db.Column(db.Text, nullable=True)

    @property
    def display_name(self) -> str:
        return (self.custom_name or self.generated_name or f"Cluster {self.cluster_index + 1}")

    @property
    def keyword_list(self) -> list:
        if not self.keywords:
            return []
        try:
            loaded = json.loads(self.keywords)
        except Exception:
            return []
        return loaded if isinstance(loaded, list) else []


class ComplaintClusterAssignment(db.Model):
    """Assignment of one complaint to one cluster in a run."""

    __tablename__ = "complaint_cluster_assignments"

    id = db.Column(db.Integer, primary_key=True)
    run_id = db.Column(
        db.Integer, db.ForeignKey("clustering_runs.id"), nullable=False, index=True
    )
    cluster_id = db.Column(
        db.Integer, db.ForeignKey("complaint_clusters.id"), nullable=False, index=True
    )
    complaint_id = db.Column(
        db.Integer, db.ForeignKey("complaints.id"), nullable=False, index=True
    )
    distance = db.Column(db.Float, nullable=True)
    silhouette = db.Column(db.Float, nullable=True)
    pca_x = db.Column(db.Float, nullable=True)
    pca_y = db.Column(db.Float, nullable=True)

    complaint = db.relationship("Complaint")
    cluster = db.relationship("ComplaintCluster")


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
    ComplaintEmbedding.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    DuplicateReviewEvent.query.filter(
        db.or_(
            DuplicateReviewEvent.complaint_id == complaint_id,
            DuplicateReviewEvent.related_complaint_id == complaint_id,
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
    SpamReviewEvent.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintCategoryReviewEvent.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintCategoryPrediction.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    SmartReplyFeedback.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    SmartReplyPrediction.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    NerReviewEvent.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintEntity.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    ComplaintClusterAssignment.query.filter_by(complaint_id=complaint_id).delete(
        synchronize_session=False
    )
    db.session.delete(complaint)
