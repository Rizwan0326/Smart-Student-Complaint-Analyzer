"""K-Means clustering, selection, persistence, and access checks."""

import numpy as np
import pytest

from app import create_app
from app.cluster_records import execute_clustering_run, latest_completed_run
from app.models import (
    ClusteringRun,
    Complaint,
    ComplaintCluster,
    ComplaintClusterAssignment,
    ComplaintEmbedding,
    User,
    db,
)
from ml.clustering import (
    cluster_complaints,
    detect_elbow_k,
    elbow_curve,
    generate_cluster_name,
    prepare_complaint_rows,
    run_kmeans,
    select_optimal_k,
    silhouette_curve,
    validate_manual_k,
)
from ml.prediction import analyze_complaint
from ml.similarity import reset_similarity_cache


TEXTS = [
    ("Campus WiFi down", "The university wireless network is not working in the library."),
    ("Internet unavailable", "Students cannot access campus internet this morning."),
    ("Attendance wrong", "My attendance is marked absent even though I attended class."),
    ("Hazri ghalat", "Meri attendance galat lagi hui hai aur portal absent dikhata hai."),
    ("Classroom AC broken", "The air conditioner in the lecture room is not cooling."),
    ("Hot classroom", "The classroom is too hot because the AC has stopped."),
    ("Fee portal unpaid", "I paid the semester fee but the portal still shows unpaid."),
    ("Fee payment error", "The fee challan was paid and the accounts page is not updated."),
    ("Exam room wrong", "The exam timetable lists the wrong room for my paper."),
    ("Hall ticket missing", "I cannot download the examination hall ticket."),
]


@pytest.fixture
def app():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        admin = User(name="Admin User", email="100001@students.au.edu.pk", role="admin")
        admin.set_password("Admin@123")
        student = User(
            name="Student User", email="242715@students.au.edu.pk", role="student"
        )
        student.set_password("Student@123")
        staff = User(
            name="IT Staff",
            email="100002@students.au.edu.pk",
            role="staff",
            department="IT Department",
        )
        staff.set_password("Staff@123")
        db.session.add_all([admin, student, staff])
        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()
        reset_similarity_cache()


@pytest.fixture
def client(app):
    return app.test_client()


def _login(client, email, password):
    client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def _seed_complaints(app, extra=None):
    with app.app_context():
        student = User.query.filter_by(email="242715@students.au.edu.pk").first()
        rows = []
        for title, description in TEXTS:
            rows.append(
                Complaint(
                    student_id=student.id,
                    title=title,
                    description=description,
                    category="Other",
                    department="IT Department",
                    status="Pending",
                    priority="Medium",
                    spam_label="not_analyzed",
                )
            )
        if extra:
            rows.extend(extra(student.id))
        db.session.add_all(rows)
        db.session.commit()


def _matrix():
    rng = np.random.RandomState(42)
    group_a = rng.normal(0.0, 0.05, size=(6, 4)) + np.array([1.0, 0.0, 0.0, 0.0])
    group_b = rng.normal(0.0, 0.05, size=(6, 4)) + np.array([0.0, 1.0, 0.0, 0.0])
    return np.vstack([group_a, group_b])


def test_kmeans_and_centroids_are_real():
    matrix = _matrix()
    model = run_kmeans(matrix, 2)
    assert model.cluster_centers_.shape == (2, 4)
    assert set(model.labels_.tolist()) == {0, 1}
    assert model.inertia_ > 0


def test_elbow_and_silhouette_use_actual_scores():
    matrix = _matrix()
    elbow = elbow_curve(matrix)
    assert elbow[0]["k"] == 1
    assert all(row["inertia"] >= 0 for row in elbow)
    assert elbow[1]["change"] is not None
    silhouette = silhouette_curve(matrix)
    assert silhouette
    assert all(row["k"] >= 2 for row in silhouette)
    chosen = select_optimal_k(matrix)
    assert chosen["k"] >= 2
    assert chosen["best_silhouette"] is not None


def test_elbow_is_not_forced_on_a_flat_curve():
    curve = [
        {"k": 1, "inertia": 10.0},
        {"k": 2, "inertia": 9.9},
        {"k": 3, "inertia": 9.8},
    ]
    assert detect_elbow_k(curve) is None


def test_cluster_assignments_and_names_come_from_data():
    matrix = _matrix()
    rows = [
        {"id": index + 1, "text": f"wifi internet complaint {index}"}
        if index < 6
        else {"id": index + 1, "text": f"attendance absent complaint {index}"}
        for index in range(12)
    ]
    result = cluster_complaints(matrix, rows, manual_k=2)
    assert result["ok"] is True
    assert len(result["assignments"]) == 12
    assert result["metrics"]["silhouette"] is not None
    assert result["clusters"][0]["centroid"]
    assert generate_cluster_name(["wifi", "internet"], 1) != ""
    assert generate_cluster_name([], 3) == "Cluster 3"


def test_empty_identical_and_manual_k_validation():
    empty = cluster_complaints(np.zeros((0, 4)), [])
    assert empty["ok"] is False
    identical = np.ones((5, 4))
    same = cluster_complaints(identical, [{"id": i, "text": "same"} for i in range(5)])
    assert same["ok"] is False
    value, message = validate_manual_k("nope", _matrix())
    assert value is None
    assert message
    value, message = validate_manual_k(2, _matrix())
    assert value == 2


def test_spam_exclusion_keeps_not_analyzed_and_unconfirmed():
    class Row:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    rows = [
        Row(id=1, title="WiFi", description="Campus wifi is down.", spam_label="not_analyzed", needs_spam_review=False, category="Other", department="IT Department", status="Pending", priority="Medium"),
        Row(id=2, title="Spam", description="Buy now discount.", spam_label="spam", needs_spam_review=True, category="Other", department="IT Department", status="Pending", priority="Medium"),
        Row(id=3, title="Confirmed", description="Buy now discount again.", spam_label="spam", needs_spam_review=False, category="Other", department="IT Department", status="Pending", priority="Medium"),
        Row(id=4, title="", description="", spam_label="genuine", needs_spam_review=False, category="Other", department="IT Department", status="Pending", priority="Medium"),
    ]
    prepared = prepare_complaint_rows(rows)
    ids = {row["id"] for row in prepared["included"]}
    assert 1 in ids
    assert 2 in ids
    assert 3 not in ids
    assert prepared["excluded_count"] == 2


def test_missing_sentence_bert_uses_tfidf(app, monkeypatch):
    _seed_complaints(app)
    monkeypatch.setenv("SEMANTIC_BACKEND", "sentence-bert")
    reset_similarity_cache()
    monkeypatch.setattr("ml.similarity.load_sentence_model", lambda force=False: None)
    with app.app_context():
        result = execute_clustering_run(persist=True)
        assert result["ok"] is True
        run = latest_completed_run()
        assert run.embedding_backend == "tfidf"


def test_clustering_persists_history_and_cache(app):
    _seed_complaints(app)
    with app.app_context():
        first = execute_clustering_run(persist=True)
        second = execute_clustering_run(manual_k=2, persist=True)
        assert first["ok"] is True
        assert second["ok"] is True
        assert ClusteringRun.query.filter_by(status="completed").count() == 2
        assert ComplaintCluster.query.count() >= 2
        assert ComplaintClusterAssignment.query.count() >= 10
        assert ComplaintEmbedding.query.count() >= 1
        assert Complaint.query.count() == 10


def test_admin_pages_and_manual_k(client, app):
    _seed_complaints(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    empty = client.get("/admin/clustering")
    assert empty.status_code == 200
    assert b"AI Clustering" in empty.data
    bad = client.post(
        "/admin/clustering/run",
        data={"mode": "manual", "manual_k": "99"},
        follow_redirects=True,
    )
    assert bad.status_code == 200
    run = client.post(
        "/admin/clustering/run",
        data={"mode": "auto"},
        follow_redirects=True,
    )
    assert run.status_code == 200
    page = client.get("/admin/clustering")
    assert b"Elbow Method" in page.data
    assert b"Silhouette Score" in page.data
    dashboard = client.get("/admin/dashboard")
    insights = client.get("/admin/insights")
    assert b"AI Clustering" in dashboard.data
    assert b"AI Clustering" in insights.data
    with app.app_context():
        cluster = ComplaintCluster.query.first()
        cluster_id = cluster.id
    detail = client.get(f"/admin/clustering/{cluster_id}")
    assert detail.status_code == 200
    rename = client.post(
        f"/admin/clustering/{cluster_id}/rename",
        data={"custom_name": "Campus Network Group"},
        follow_redirects=True,
    )
    assert rename.status_code == 200
    with app.app_context():
        saved = db.session.get(ComplaintCluster, cluster_id)
        assert saved.custom_name == "Campus Network Group"
        assert saved.generated_name


def test_student_and_staff_cannot_open_clustering(client, app):
    _login(client, "242715@students.au.edu.pk", "Student@123")
    student = client.get("/admin/clustering", follow_redirects=False)
    assert student.status_code in {302, 401, 403}
    client.get("/logout", follow_redirects=True)
    _login(client, "100002@students.au.edu.pk", "Staff@123")
    staff = client.get("/admin/clustering", follow_redirects=False)
    assert staff.status_code in {302, 401, 403}


def test_csrf_protects_clustering_run():
    app = create_app("testing")
    app.config["CSRF_ENABLED"] = True
    with app.app_context():
        db.create_all()
        admin = User(name="Admin User", email="100001@students.au.edu.pk", role="admin")
        admin.set_password("Admin@123")
        db.session.add(admin)
        db.session.commit()
    client = app.test_client()
    login_page = client.get("/login").get_data(as_text=True)
    token = ""
    marker = 'name="csrf_token" value="'
    if marker in login_page:
        token = login_page.split(marker, 1)[1].split('"', 1)[0]
    client.post(
        "/login",
        data={
            "email": "100001@students.au.edu.pk",
            "password": "Admin@123",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    blocked = client.post("/admin/clustering/run", data={"mode": "auto"})
    assert blocked.status_code == 400
    with app.app_context():
        db.session.remove()
        db.drop_all()


def test_missing_embeddings_are_not_counted_as_analyzed(app):
    _seed_complaints(app)
    with app.app_context():
        first = execute_clustering_run(persist=True)
        assert first["ok"] is True
        from app.models import ComplaintEmbedding
        from ml.similarity import TFIDF_MODEL_VERSION

        victim = Complaint.query.order_by(Complaint.id).first()
        ComplaintEmbedding.query.filter_by(
            complaint_id=victim.id, model_version=TFIDF_MODEL_VERSION
        ).delete()
        db.session.commit()
        reset_similarity_cache()
        result = execute_clustering_run(persist=True, generate_missing=False)
        assert result["ok"] is True
        run = latest_completed_run()
        assigned = ComplaintClusterAssignment.query.filter_by(run_id=run.id).count()
        assert assigned == 9
        assert run.complaint_count == assigned
        assert run.complaint_count != 10
        assert (run.metrics or {}).get("missing_embedding_count") == 1
        assert Complaint.query.count() == 10


def test_empty_manual_k_is_rejected_before_run(client, app):
    _seed_complaints(app)
    _login(client, "100001@students.au.edu.pk", "Admin@123")
    response = client.post(
        "/admin/clustering/run",
        data={"mode": "manual", "manual_k": ""},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Enter a whole number for Manual K." in response.data
    with app.app_context():
        assert ClusteringRun.query.count() == 0


def test_existing_ai_pipeline_still_works():
    result = analyze_complaint("The library Wi-Fi is not working for two days.")
    assert result["category"]
    assert "spam" in result
