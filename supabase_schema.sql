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
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE complaints ADD COLUMN IF NOT EXISTS confidence_missing BOOLEAN;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_summary TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_explanation TEXT;
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS ai_model_version VARCHAR(80);
ALTER TABLE complaints ADD COLUMN IF NOT EXISTS predicted_at TIMESTAMP;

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

CREATE TABLE IF NOT EXISTS complaint_duplicates (
    id SERIAL PRIMARY KEY,
    complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    related_complaint_id INTEGER NOT NULL REFERENCES complaints(id) ON DELETE CASCADE,
    similarity DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_complaints_student_id ON complaints(student_id);
CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status);
CREATE INDEX IF NOT EXISTS idx_complaints_created_at ON complaints(created_at DESC);
