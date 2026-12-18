# Database structure

Development uses SQLite at `instance/database.db` unless `DATABASE_URL` is set. SQLAlchemy creates missing tables. Existing tables are not dropped.

`app/__init__.py` adds missing columns with `ALTER TABLE` and does not rewrite existing complaint text.

## users

Existing accounts stay. `approval_status` is `pending`, `approved`, or `rejected`. Admins are treated as approved. New self-registrations are pending until an admin approves them. `student_invites` holds a name and email an admin added before signup. When that student registers, the account is created already approved and the invite row is removed.

## complaints

Existing columns: title, description, category, sentiment, sentiment_score, priority, department, confidence, keywords, status, admin_response, timestamps, and the student foreign key.

Added nullable columns:

| Column | Purpose |
|---|---|
| `ai_summary` | Extractive summary |
| `ai_explanation` | JSON from the classifier weights and priority rules |
| `ai_model_version` | Version string stored with the prediction |
| `predicted_at` | Time the pipeline ran |

## complaint_duplicates

| Column | Purpose |
|---|---|
| `complaint_id` | The newly saved complaint |
| `related_complaint_id` | An older complaint above the similarity threshold |
| `similarity` | Cosine similarity as a percentage |
| `created_at` | When the suggestion was stored |

Nothing in this table merges or deletes complaints. Students see only how many similar complaints exist, not the other complaint text.

`supabase_schema.sql` adds missing tables and columns. It does not drop users, complaints, or trained model files.

Roles are `student`, `admin`, and `staff`. Staff rows store `department`. `login_enabled` set to false deactivates an account without deleting it. Related complaint rows live in `complaint_responses`, `complaint_status_events`, `complaint_corrections`, and `complaint_duplicates`. Deleting a complaint removes only those related rows.
