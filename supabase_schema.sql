-- Smart Student Complaint Analyzer
-- Safe schema for a NEW or EXISTING PostgreSQL database.
-- This file does not DROP tables and does not delete users or complaints.
-- Do not replace the saved model files while applying this schema.

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(120) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'student',
    approval_status VARCHAR(20) NOT NULL DEFAULT 'approved',
    department VARCHAR(100),
    login_enabled BOOLEAN,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE users ADD COLUMN IF NOT EXISTS approval_status VARCHAR(20) DEFAULT 'approved';
ALTER TABLE users ADD COLUMN IF NOT EXISTS department VARCHAR(100);
ALTER TABLE users ADD COLUMN IF NOT EXISTS login_enabled BOOLEAN;

CREATE TABLE IF NOT EXISTS complaints (
    id SERIAL PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,
    category VARCHAR(80) NOT NULL DEFAULT 'Other',
    sentiment VARCHAR(30) NOT NULL DEFAULT 'Neutral',
    sentiment_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    priority VARCHAR(20) NOT NULL DEFAULT 'Low',
    department VARCHAR(100) NOT NULL DEFAULT 'Admissions & Registration Office',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    confidence_missing BOOLEAN,
    keywords TEXT DEFAULT '[]',
    status VARCHAR(30) NOT NULL DEFAULT 'Pending',
    admin_response TEXT,
    ai_summary TEXT,
    ai_explanation TEXT,
    ai_model_version VARCHAR(80),
    predicted_at TIMESTAMP,
    spam_label VARCHAR(30) DEFAULT 'not_analyzed',
    spam_confidence DOUBLE PRECISION,
    spam_reason TEXT,
    needs_spam_review BOOLEAN DEFAULT FALSE,
    spam_model_version VARCHAR(80),
    spam_original_label VARCHAR(30),
    spam_original_confidence DOUBLE PRECISION,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE complaints ADD COLUMN IF NOT EXISTS confidence_missing BOOLEAN;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_summary TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_explanation TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS predicted_at TIMESTAMP;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_label VARCHAR(30) DEFAULT 'not_analyzed';
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_confidence DOUBLE PRECISION;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_reason TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS needs_spam_review BOOLEAN DEFAULT FALSE;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_original_label VARCHAR(30);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS spam_original_confidence DOUBLE PRECISION;
UPDATE complaints SET spam_label = 'not_analyzed' WHERE spam_label IS NULL OR spam_label = '';
UPDATE complaints SET needs_spam_review = FALSE WHERE needs_spam_review IS NULL;

ALTER TABLE complaints ADD COLUMN IF NOT EXISTS primary_emotion VARCHAR(40);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_score DOUBLE PRECISION;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_scores_json TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_analysis_status VARCHAR(40) DEFAULT 'not_analyzed';
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_model_name VARCHAR(160);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_analyzed_at TIMESTAMP;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_needs_review BOOLEAN DEFAULT FALSE;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_original_primary VARCHAR(40);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_original_score DOUBLE PRECISION;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_original_scores_json TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS emotion_original_status VARCHAR(40);
UPDATE complaints SET emotion_analysis_status = 'not_analyzed' WHERE emotion_analysis_status IS NULL OR emotion_analysis_status = '';
UPDATE complaints SET emotion_needs_review = FALSE WHERE emotion_needs_review IS NULL;

ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_analysis_status VARCHAR(40) DEFAULT 'not_analyzed';
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_analyzed_at TIMESTAMP;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_needs_review BOOLEAN DEFAULT FALSE;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_original_json TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS multilabel_detected_count INTEGER;
UPDATE complaints SET multilabel_analysis_status = 'not_analyzed' WHERE multilabel_analysis_status IS NULL OR multilabel_analysis_status = '';
UPDATE complaints SET multilabel_needs_review = FALSE WHERE multilabel_needs_review IS NULL;

CREATE TABLE IF NOT EXISTS student_invites (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(120) NOT NULL UNIQUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS department_offices (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE,
    category VARCHAR(80) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS complaint_responses (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    author_id INTEGER REFERENCES users(id),
    body TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS complaint_status_events (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    old_status VARCHAR(30),
    new_status VARCHAR(30) NOT NULL,
    actor_id INTEGER REFERENCES users(id),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS complaint_corrections (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    original_category VARCHAR(80) NOT NULL,
    corrected_category VARCHAR(80) NOT NULL,
    complaint_text TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS spam_review_events (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    actor_id INTEGER REFERENCES users(id),
    action VARCHAR(40) NOT NULL,
    previous_label VARCHAR(30),
    new_label VARCHAR(30),
    note TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS complaint_duplicates (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    related_complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    similarity DOUBLE PRECISION NOT NULL,
    detection_method VARCHAR(40),
    model_version VARCHAR(80),
    review_status VARCHAR(30) DEFAULT 'pending',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE complaint_duplicates ADD COLUMN IF NOT EXISTS detection_method VARCHAR(40);
ALTER TABLE complaint_duplicates ADD COLUMN IF NOT EXISTS model_version VARCHAR(80);
ALTER TABLE complaint_duplicates ADD COLUMN IF NOT EXISTS review_status VARCHAR(30) DEFAULT 'pending';
UPDATE complaint_duplicates SET review_status = 'pending' WHERE review_status IS NULL OR review_status = '';

CREATE TABLE IF NOT EXISTS complaint_embeddings (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    embedding TEXT NOT NULL,
    model_name VARCHAR(160) NOT NULL,
    model_version VARCHAR(80) NOT NULL,
    text_fingerprint VARCHAR(64) NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS duplicate_review_events (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    related_complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    actor_id INTEGER REFERENCES users(id),
    action VARCHAR(40) NOT NULL,
    previous_status VARCHAR(30),
    new_status VARCHAR(30),
    note TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS clustering_runs (
    id SERIAL PRIMARY KEY,
    status VARCHAR(20) NOT NULL DEFAULT 'running',
    selected_k INTEGER,
    selection_method VARCHAR(30),
    embedding_backend VARCHAR(40),
    embedding_model VARCHAR(160),
    model_version VARCHAR(80),
    complaint_count INTEGER,
    excluded_count INTEGER,
    silhouette DOUBLE PRECISION,
    davies_bouldin DOUBLE PRECISION,
    calinski_harabasz DOUBLE PRECISION,
    inertia DOUBLE PRECISION,
    iterations INTEGER,
    execution_time DOUBLE PRECISION,
    elbow_k INTEGER,
    warning TEXT,
    explanation TEXT,
    metrics_json TEXT,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITH TIME ZONE
);

CREATE TABLE IF NOT EXISTS complaint_clusters (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES clustering_runs(id) ON DELETE CASCADE,
    cluster_index INTEGER NOT NULL,
    generated_name VARCHAR(120) NOT NULL,
    custom_name VARCHAR(120),
    keywords TEXT,
    centroid TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    average_distance DOUBLE PRECISION,
    silhouette DOUBLE PRECISION,
    representative_ids TEXT
);

CREATE TABLE IF NOT EXISTS complaint_cluster_assignments (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES clustering_runs(id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL REFERENCES complaint_clusters(id) ON DELETE CASCADE,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    distance DOUBLE PRECISION,
    silhouette DOUBLE PRECISION,
    pca_x DOUBLE PRECISION,
    pca_y DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS complaint_category_predictions (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    category VARCHAR(80) NOT NULL,
    prediction_score DOUBLE PRECISION,
    selected_threshold DOUBLE PRECISION,
    suggested_department VARCHAR(100),
    model_version VARCHAR(80) NOT NULL DEFAULT 'ovr-logreg-tfidf-v1',
    review_status VARCHAR(30) DEFAULT 'pending',
    is_primary_prediction BOOLEAN DEFAULT FALSE,
    source VARCHAR(20) DEFAULT 'model',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (complaint_id, category, model_version)
);

CREATE TABLE IF NOT EXISTS complaint_category_review_events (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    actor_id INTEGER REFERENCES users(id),
    action VARCHAR(40) NOT NULL,
    category VARCHAR(80),
    previous_status VARCHAR(30),
    new_status VARCHAR(30),
    previous_primary VARCHAR(80),
    new_primary VARCHAR(80),
    note TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS smart_reply_predictions (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    actor_id INTEGER REFERENCES users(id),
    predicted_intent VARCHAR(80),
    confidence DOUBLE PRECISION,
    suggested_reply TEXT,
    alternative_replies_json TEXT,
    model_name VARCHAR(120),
    model_version VARCHAR(80),
    needs_manual_review BOOLEAN DEFAULT FALSE,
    urgent_human_review BOOLEAN DEFAULT FALSE,
    inference_time DOUBLE PRECISION,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS smart_reply_feedback (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER NOT NULL REFERENCES smart_reply_predictions(id) ON DELETE CASCADE,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    actor_id INTEGER REFERENCES users(id),
    action VARCHAR(20) NOT NULL,
    submitted_text TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_analysis_status VARCHAR(40) DEFAULT 'not_analyzed';
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_analyzed_at TIMESTAMP;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_needs_review BOOLEAN DEFAULT FALSE;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_entity_count INTEGER;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ner_source_json TEXT;

CREATE TABLE IF NOT EXISTS complaint_entities (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    entity_text VARCHAR(200) NOT NULL,
    entity_label VARCHAR(40) NOT NULL,
    start_pos INTEGER NOT NULL,
    end_pos INTEGER NOT NULL,
    source_field VARCHAR(40) NOT NULL DEFAULT 'description',
    confidence DOUBLE PRECISION,
    model_version VARCHAR(80),
    review_status VARCHAR(30) NOT NULL DEFAULT 'pending',
    original_text VARCHAR(200),
    original_label VARCHAR(40),
    original_start INTEGER,
    original_end INTEGER,
    predicted_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS ner_review_events (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    entity_id INTEGER REFERENCES complaint_entities(id) ON DELETE SET NULL,
    actor_id INTEGER REFERENCES users(id),
    action VARCHAR(40) NOT NULL,
    previous_label VARCHAR(40),
    new_label VARCHAR(40),
    previous_text VARCHAR(200),
    new_text VARCHAR(200),
    note TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_complaints_student_id ON complaints(student_id);
CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);
CREATE INDEX IF NOT EXISTS idx_complaints_created_at ON complaints(created_at DESC);
