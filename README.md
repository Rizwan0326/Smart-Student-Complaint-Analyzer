# Smart Student Complaint Analyzer

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask%203.0-green.svg)](https://flask.palletsprojects.com/)
[![NLP](https://img.shields.io/badge/NLP-NLTK%20%7C%20Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> A full-stack, production-ready college mini-project that utilizes **Natural Language Processing (NLP)** and **Machine Learning (ML)** to automate student grievance classification, sentiment polarity analysis, urgency prioritization, keyphrase extraction, and institutional department routing.

---

## 1. Problem Statement & Objective
In modern colleges and universities, students submit complaints across diverse campus departments—including IT, examinations, hostel facilities, academics, and canteen operations. Manually triaging hundreds of tickets is slow, error-prone, and causes delays in addressing critical safety or examination issues.

**Smart Student Complaint Analyzer** addresses this challenge by applying an automated NLP and Machine Learning pipeline directly to the student's text. In sub-second time, the system:
1. **Classifies** the grievance into one of six campus categories.
2. **Analyzes Sentiment & Polarity** using NLTK VADER.
3. **Calculates Priority** (`High`, `Medium`, `Low`) based on hazard keywords and emotional intensity.
4. **Routes** the issue to the responsible campus department.
5. **Extracts Key Phrases** to provide quick executive context for administrators.
6. **Explains** the category using the classifier's own feature weights.
7. **Summarizes** long complaints with sentences taken from the original text.
8. **Suggests duplicates** by cosine similarity. Suggestions are never merged or deleted.

---

## 2. Technology Stack

- **Backend**: Python 3.11+, Flask, Flask-SQLAlchemy, Flask-Login, Flask-CORS, Gunicorn
- **Frontend**: HTML5, CSS3, Bootstrap 5.3, Bootstrap Icons, Vanilla JavaScript, Chart.js
- **Database**: **Supabase PostgreSQL** (Cloud DB) / PostgreSQL / SQLite fallback via SQLAlchemy ORM & Psycopg2
- **NLP & Machine Learning**: NLTK (Tokenization, Stopwords, WordNet Lemmatization, VADER Sentiment), Scikit-Learn (TF-IDF Vectorizer, Multinomial Naive Bayes), Joblib
- **Testing**: Pytest

---

## 3. NLP Pipeline Architecture

```
User Complaint Text
        ↓
Text Preprocessing (Lowercasing, Regex Cleaning)
        ↓
Tokenization (NLTK)
        ↓
Stop Word Removal (English + Academic domain words)
        ↓
Lemmatization (WordNet Lemmatizer)
        ↓
TF-IDF Vectorization (Unigrams + Bigrams)
        ↓
Machine Learning Classifier (Multinomial Naive Bayes)
        ↓
Category Prediction & Confidence Score (%)
        ↓
Sentiment Analysis (VADER Polarity: Positive / Neutral / Negative)
        ↓
Priority Calculation (Urgency Lexicon + Severity Rules)
        ↓
Department Recommendation
        ↓
Explanation from classifier weights, extractive summary, duplicate suggestions
        ↓
Database Persistence (a failed optional step does not drop the complaint)
```

---

## 4. Complaint Categories & Department Mapping

| # | Complaint Category | Responsible Department |
|---|---|---|
| 1 | **Technical Support** | IT Department |
| 2 | **Fee & Payment** | Finance / Accounts Office |
| 3 | **Admissions & Registration** | Admissions & Registration Office |
| 4 | **Attendance** | Academic Affairs / Department Office |
| 5 | **Classroom & Laboratory Facilities** | Facilities & Maintenance |
| 6 | **Academic & Examination** | Examination Section |

An administrator can rename an office. New complaints then use the renamed name. The names above are the defaults.

---

## 5. Demo Credentials

The database seeder automatically configures the following demo accounts:

| Role | Email | Password | Permissions |
|---|---|---|---|
| **Administrator** | `100001@students.au.edu.pk` | `Admin@123` | Full Access: Dashboard, Triage, Status Mutation, Analytics |
| **Student** | `242715@students.au.edu.pk` | `Student@123` | Student Portal: Submit Complaint, Live NLP, My Complaints |
| **Student 2** | `242716@students.au.edu.pk` | `Student@123` | Student Portal Access |
| **Student 3** | `242717@students.au.edu.pk` | `Student@123` | Student Portal Access |
| **Department staff** | `100002@students.au.edu.pk` | `Staff@123` | One department queue |

Every account, including students, administrators, and department staff, must use `numbers@students.au.edu.pk`.

*(Note: The login screen includes a 1-click **"Fill Demo Admin"** and **"Fill Demo Student"** button for quick presentations during viva!)*

An existing SQLite database can be renamed in place without deleting users or complaints:

```powershell
python scripts/migrate_au_emails.py
```

`supabase_schema.sql` only adds missing tables and columns. It does not drop existing data. Do not run `scripts/seed_database.py` or `python -m ml.train_proposal_model` unless you intend to replace demo rows or the saved classifier.

---

## 6. How to Run (Step-by-Step Instructions)

### Windows (Command Prompt / PowerShell)

```powershell
cd C:\Users\hp\Downloads\studentComplaintAnalyzer-main\studentComplaintAnalyzer-main
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000/.

Use Python 3.12. The tested pins are SQLAlchemy 2.0.45 and scikit-learn 1.9.1. The classifier and vectorizer are already in `models/`. Do not run `python ml/train_model.py` or `python -m ml.train_proposal_model` unless you intend to replace the saved classifier. Do not run `scripts/seed_database.py` on a database that already has users or complaints. Set `SEED_DEMO_ACCOUNTS=0` when demo accounts should not be created.

More detail: `docs/ai_architecture.md`, `docs/dataset.md`, `docs/model_evaluation.md`, `docs/database.md`.

### Linux / macOS (Terminal)

```bash
# 1. Navigate to the project directory
cd StudentComplaintAnalyzer

# 2. Create a virtual environment
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. The saved classifier is already in models/. Do not retrain it here.

# 6. Run the Flask application
python3 app.py
```

Now open your web browser and navigate to: **`http://127.0.0.1:5000/`**

---

## 7. Project Structure

```
smart-student-complaint-analyzer/
├── app.py                     # Application entry point
├── config.py                  # Environment & App configuration
├── requirements.txt           # Python dependencies
├── Procfile                   # Process file for Render/Heroku
├── .env.example               # Environment variables template
├── .gitignore
├── README.md                  # Project manual & viva guide
│
├── data/
│   └── complaints_dataset.csv # 300+ balanced college complaints dataset
│
├── models/
│   ├── complaint_classifier.pkl # Serialized ML classifier
│   └── tfidf_vectorizer.pkl     # Fitted TF-IDF vectorizer
│
├── ml/
│   ├── __init__.py
│   ├── preprocessing.py       # Cleaning, lemmatization & keywords
│   ├── sentiment.py           # VADER sentiment intensity analyzer
│   ├── prediction.py          # Category classifier & priority logic
│   ├── train_model.py         # Older trainer. It is not the saved six-class model.
│   └── compare_models.py      # Benchmark comparison (NB, LR, SVM, RF)
│
├── scripts/
│   └── seed_database.py       # Seed script (Admin, Students, Complaints)
│
├── app/
│   ├── __init__.py            # Flask factory, error handlers, extensions
│   ├── models.py              # User & Complaint SQLAlchemy models
│   ├── routes.py              # Landing page controller
│   ├── auth.py                # Login, Register, Logout
│   ├── student.py             # Student portal & submission
│   ├── admin.py               # Admin dashboard, triage, analytics
│   ├── api.py                 # REST API endpoints (/api/analyze, etc.)
│   └── utils.py               # RBAC decorators & Jinja filters
│
├── templates/
│   ├── base.html              # Core layout with Bootstrap 5
│   ├── index.html             # Landing page with live NLP tester
│   ├── login.html             # Login with 1-click demo filler
│   ├── register.html          # Student registration
│   ├── 404.html & 500.html    # Error pages
│   ├── student/               # Student views
│   └── admin/                 # Admin management & analytics
│
├── static/
│   ├── css/style.css          # Design system stylesheet
│   └── js/
│       ├── main.js            # Alerts & character counters
│       ├── complaint.js       # Live NLP preview & badge rendering
│       └── charts.js          # Dynamic Chart.js dashboard graphs
│
├── docs/
│   ├── architecture.md        # Technical architecture
│   ├── nlp_pipeline.md        # Mathematical NLP breakdown
│   ├── api.md                 # REST API specifications
│   └── deployment.md          # Cloud deployment guide
│
└── tests/
    ├── test_nlp.py            # Unit tests for NLP pipeline
    ├── test_auth.py           # Unit tests for authentication & RBAC
    └── test_routes.py         # Integration tests for routes & API
```

---

## 8. Automated Testing

Run the test suite with `pytest`:

```bash
pytest -v
```

This verifies:
- Text preprocessing, tokenization, lemmatization, and keyword extraction.
- Category classification confidence scores and priority heuristics.
- Student registration, password hashing, and authentication guards.
- Admin status updates, department reassignments, and REST API integrity.

---

## 9. Saved model

The saved category classifier is Multinomial Naive Bayes with a TF-IDF vectorizer (`models/complaint_classifier.pkl` and `models/tfidf_vectorizer.pkl`). `models/evaluation.json` records the held-out split of the 631-row, six-category file: accuracy 0.9921, macro precision 0.9924, macro recall 0.9921, macro F1 0.9921. Five-fold macro F1 averaged 0.9984. These scores describe that labelled file, not live campus complaints.

Priority comparison on the same file selected the hybrid method (`C_hybrid`): rules macro F1 0.7559, Naive Bayes 0.9518, hybrid 0.9523. The hybrid keeps the rule result when the rule is more urgent. Details are in `docs/model_evaluation.md`.

Duplicate search uses the saved TF-IDF vectors and cosine similarity. Set `USE_SENTENCE_TRANSFORMERS=1` only after installing `sentence-transformers`. The default install does not include that package.

---

## 10. Future Scope
- **Multilingual Support**: Extending NLP vectorization to regional languages (e.g., Hindi, Spanish, Tamil) using IndicBERT / mBERT.
- **Automated Email & SMS Alerts**: Integrating Twilio/SendGrid for automated SMS notifications when a complaint status changes.
- **Image/Attachment Analysis**: Computer Vision integration for automatic OCR inspection of broken equipment photos.

---

## 11. Author & Acknowledgements
- **Project**: College Mini-Project / Final Year Academic Submission
- **Domain**: Natural Language Processing & Machine Learning
- **Built with**: Flask, NLTK, Scikit-Learn, and Bootstrap 5
