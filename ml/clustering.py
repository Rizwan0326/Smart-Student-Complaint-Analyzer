"""Unsupervised complaint clustering with K-Means, elbow, and silhouette checks.

Clustering stays separate from category classification. Cluster IDs are not
taken from existing labels. Embeddings come from the existing Sentence-BERT
or TF-IDF backend, and one run never mixes the two vector types.
"""

import json
import re
import time
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import normalize

from ml.similarity import (
    SBERT_DIMENSIONS,
    SBERT_MODEL_VERSION,
    TFIDF_MODEL_VERSION,
    active_model_info,
    embedding_backend,
    encode_texts,
    load_cached_embedding,
    sbert_clean,
    sentence_model_name,
    text_fingerprint,
)

EXCLUDED_SPAM_LABELS = {"spam", "meaningless", "irrelevant"}
KMEANS_INIT = "k-means++"
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 20
KMEANS_MAX_ITER = 300
MAX_K = 10
POOR_SILHOUETTE = 0.25


def complaint_text(complaint) -> str:
    """Build clustering text from the original title and description."""
    title = getattr(complaint, "title", "") or ""
    description = getattr(complaint, "description", "") or ""
    if not str(title).strip() and not str(description).strip():
        return ""
    return sbert_clean(f"{title}. {description}")


def is_admin_confirmed_noise(complaint) -> bool:
    """Exclude only administrator-confirmed spam, meaningless, or irrelevant rows."""
    label = (getattr(complaint, "spam_label", None) or "").strip().lower()
    if label not in EXCLUDED_SPAM_LABELS:
        return False
    if getattr(complaint, "needs_spam_review", None) is True:
        return False
    return True


def prepare_complaint_rows(complaints: list) -> dict:
    """Split complaints into included and excluded groups without changing text."""
    included = []
    excluded = []
    for complaint in complaints:
        text = complaint_text(complaint)
        if not text:
            excluded.append({"id": complaint.id, "reason": "empty_text"})
            continue
        if is_admin_confirmed_noise(complaint):
            excluded.append({"id": complaint.id, "reason": "confirmed_noise"})
            continue
        included.append(
            {
                "id": complaint.id,
                "title": complaint.title,
                "text": text,
                "category": complaint.category,
                "department": complaint.department,
                "status": complaint.status,
                "priority": complaint.priority,
            }
        )
    return {
        "included": included,
        "excluded": excluded,
        "included_count": len(included),
        "excluded_count": len(excluded),
    }


def _dense(vector):
    if vector is None:
        return None
    array = vector.toarray() if hasattr(vector, "toarray") else np.asarray(vector)
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        return None
    return array


def _expected_backend():
    info = active_model_info()
    return info


def _cached_model_name_matches(complaint_id, model_name, model_version) -> bool:
    """Reject a cached row when the stored model name does not match."""
    try:
        from flask import has_app_context

        if not has_app_context() or complaint_id is None:
            return True
        from app.models import ComplaintEmbedding

        row = ComplaintEmbedding.query.filter_by(
            complaint_id=complaint_id, model_version=model_version
        ).first()
        if row is None:
            return True
        return (row.model_name or "") == (model_name or "")
    except Exception:
        return True


def load_or_create_embeddings(
    rows: list, generate_missing: bool = True, persist_cache: bool = True
) -> dict:
    """Load cached vectors or generate missing ones for one backend only."""
    info = _expected_backend()
    backend = info["backend"]
    model_name = info["model_name"]
    model_version = info["model_version"]
    expected_dims = info.get("dimensions")
    vectors = []
    kept = []
    missing = []
    pending_texts = []
    pending_rows = []

    for row in rows:
        cached = None
        try:
            cached = load_cached_embedding(row["id"], row["text"], model_version)
        except Exception:
            cached = None
        vector = _dense(cached)
        if vector is not None and not _cached_model_name_matches(
            row["id"], model_name, model_version
        ):
            vector = None
        if vector is not None:
            if expected_dims and vector.size != expected_dims:
                vector = None
            elif backend == "sentence-bert" and vector.size != SBERT_DIMENSIONS:
                vector = None
        if vector is None:
            missing.append(row["id"])
            if generate_missing:
                pending_texts.append(row["text"])
                pending_rows.append(row)
            continue
        kept.append(row)
        vectors.append(vector)

    if pending_texts:
        matrix, used = encode_texts(pending_texts, backend=backend)
        if matrix is None or used != backend:
            return {
                "ok": False,
                "error": "Embeddings could not be generated for the active backend.",
                "backend": backend,
                "model_name": model_name,
                "model_version": model_version,
                "rows": [],
                "matrix": None,
                "missing_ids": missing,
            }
        dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        dense = normalize(np.asarray(dense, dtype=np.float64), norm="l2")
        from ml.similarity import cache_embedding

        for row, vector in zip(pending_rows, dense):
            if persist_cache:
                cache_embedding(row["id"], row["text"], vector, model_name, model_version)
            kept.append(row)
            vectors.append(_dense(vector))

    if not vectors:
        return {
            "ok": False,
            "error": "No usable embeddings were available.",
            "backend": backend,
            "model_name": model_name,
            "model_version": model_version,
            "rows": [],
            "matrix": None,
            "missing_ids": missing,
        }

    matrix = normalize(np.vstack(vectors), norm="l2")
    dims = {vector.size for vector in matrix}
    if len(dims) != 1:
        return {
            "ok": False,
            "error": "Embedding dimensions were mixed and cannot be clustered together.",
            "backend": backend,
            "model_name": model_name,
            "model_version": model_version,
            "rows": [],
            "matrix": None,
            "missing_ids": missing,
        }
    return {
        "ok": True,
        "error": "",
        "backend": backend,
        "model_name": model_name,
        "model_version": model_version,
        "dimensions": int(matrix.shape[1]),
        "rows": kept,
        "matrix": matrix,
        "missing_ids": missing,
    }


def distinct_vector_count(matrix) -> int:
    rounded = np.round(np.asarray(matrix, dtype=np.float64), 6)
    return int(np.unique(rounded, axis=0).shape[0])


def max_evaluable_k(matrix) -> int:
    n_samples = int(matrix.shape[0])
    distinct = distinct_vector_count(matrix)
    return max(0, min(MAX_K, n_samples, distinct))


def run_kmeans(matrix, k: int) -> KMeans:
    # ML MODEL START: fit K-Means to group complaint embeddings.
    model = KMeans(
        n_clusters=int(k),
        init=KMEANS_INIT,
        random_state=KMEANS_RANDOM_STATE,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
    )
    model.fit(matrix)
    return model


def elbow_curve(matrix) -> list:
    """Return actual inertia values for K from 1 to the evaluable maximum."""
    limit = max_evaluable_k(matrix)
    rows = []
    previous = None
    for k in range(1, limit + 1):
        model = run_kmeans(matrix, k)
        inertia = float(model.inertia_)
        change = None if previous is None else round(previous - inertia, 6)
        rows.append(
            {
                "k": k,
                "inertia": round(inertia, 6),
                "wcss": round(inertia, 6),
                "change": change,
            }
        )
        previous = inertia
    return rows


def detect_elbow_k(curve: list):
    """Return an elbow K only when the inertia curve bends clearly."""
    if len(curve) < 3:
        return None
    ks = np.array([row["k"] for row in curve], dtype=float)
    values = np.array([row["inertia"] for row in curve], dtype=float)
    if values[0] <= 0:
        return None
    start = np.array([ks[0], values[0]])
    end = np.array([ks[-1], values[-1]])
    line = end - start
    norm = np.linalg.norm(line)
    if norm == 0:
        return None
    distances = []
    for k, inertia in zip(ks, values):
        point = np.array([k, inertia])
        offset = start - point
        cross = abs(line[0] * offset[1] - line[1] * offset[0])
        distances.append(cross / norm)
    best_index = int(np.argmax(distances))
    if best_index in {0, len(curve) - 1}:
        return None
    span = float(values[0] - values[-1])
    if span <= 0 or distances[best_index] < 0.08 * span:
        return None
    return int(curve[best_index]["k"])


def silhouette_curve(matrix) -> list:
    rows = []
    n_samples = int(matrix.shape[0])
    limit = max_evaluable_k(matrix)
    for k in range(2, limit + 1):
        model = run_kmeans(matrix, k)
        labels = model.labels_
        n_labels = len(set(labels.tolist()))
        if n_labels < 2 or n_labels > n_samples - 1:
            continue
        score = float(silhouette_score(matrix, labels, metric="euclidean"))
        rows.append({"k": k, "score": round(score, 6), "clusters": n_labels})
    return rows


def select_optimal_k(matrix, manual_k=None) -> dict:
    elbow = elbow_curve(matrix)
    silhouette = silhouette_curve(matrix)
    elbow_k = detect_elbow_k(elbow)
    if manual_k is not None:
        chosen = int(manual_k)
        explanation = f"Manual K={chosen} was requested by an administrator."
        best = next((row for row in silhouette if row["k"] == chosen), None)
        return {
            "k": chosen,
            "method": "manual",
            "elbow": elbow,
            "silhouette": silhouette,
            "elbow_k": elbow_k,
            "best_silhouette": best["score"] if best else None,
            "explanation": explanation,
        }
    if not silhouette:
        return {
            "k": None,
            "method": "unavailable",
            "elbow": elbow,
            "silhouette": silhouette,
            "elbow_k": elbow_k,
            "best_silhouette": None,
            "explanation": "There are not enough distinct complaints to choose K automatically.",
        }
    best = max(silhouette, key=lambda row: (row["score"], -row["k"]))
    explanation = (
        f"K={best['k']} had the highest valid silhouette score ({best['score']})."
    )
    if elbow_k:
        explanation += f" The elbow curve bends near K={elbow_k}."
    else:
        explanation += " The elbow curve did not show a clear bend."
    return {
        "k": best["k"],
        "method": "silhouette",
        "elbow": elbow,
        "silhouette": silhouette,
        "elbow_k": elbow_k,
        "best_silhouette": best["score"],
        "explanation": explanation,
    }


def validate_manual_k_basic(manual_k) -> tuple:
    """Check Manual K before any embedding work starts."""
    if manual_k is None or str(manual_k).strip() == "":
        return None, "Enter a whole number for Manual K."
    try:
        value = int(str(manual_k).strip())
    except (TypeError, ValueError):
        return None, "Manual K must be a whole number."
    if value < 2:
        return None, "Manual K must be at least 2."
    return value, ""


def validate_manual_k(manual_k, matrix) -> tuple:
    value, message = validate_manual_k_basic(manual_k)
    if value is None:
        return None, message
    limit = max_evaluable_k(matrix)
    if value > limit:
        return None, f"Manual K cannot be larger than {limit} for this dataset."
    return value, ""


def _keywords_for_cluster(texts: list, corpus: list = None, top_n: int = 6) -> list:
    usable = [text for text in texts if sbert_clean(text)]
    background = [text for text in (corpus or usable) if sbert_clean(text)]
    if not usable:
        return []
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=80,
            min_df=1,
        )
        vectorizer.fit(background or usable)
        cluster_matrix = vectorizer.transform(usable)
        corpus_matrix = vectorizer.transform(background or usable)
        cluster_scores = np.asarray(cluster_matrix.mean(axis=0)).ravel()
        corpus_scores = np.asarray(corpus_matrix.mean(axis=0)).ravel()
        scores = cluster_scores - corpus_scores
        names = vectorizer.get_feature_names_out()
        ranked = sorted(zip(names, scores, cluster_scores), key=lambda item: (item[1], item[2]), reverse=True)
        words = []
        seen = set()
        for name, distinctive, raw in ranked:
            cleaned = re.sub(r"\s+", " ", name).strip()
            tokens = [token for token in cleaned.split() if token not in seen]
            if raw <= 0 or len(cleaned) < 3 or not tokens:
                continue
            phrase = " ".join(tokens)
            words.append(phrase)
            seen.update(tokens)
            if len(words) >= top_n:
                break
        return words
    except Exception:
        counts = Counter()
        for text in usable:
            counts.update(re.findall(r"[A-Za-z]{4,}", text.lower()))
        return [word for word, _count in counts.most_common(top_n)]


def generate_cluster_name(keywords: list, cluster_number: int) -> str:
    parts = []
    seen = set()
    for word in keywords:
        tokens = [token for token in str(word).split() if token and not token.isdigit()]
        fresh = [token for token in tokens if token.lower() not in seen]
        if not fresh:
            continue
        parts.append(" ".join(token.capitalize() for token in fresh))
        seen.update(token.lower() for token in fresh)
        if len(seen) >= 3:
            break
    if len(seen) < 2:
        return f"Cluster {cluster_number}"
    return " ".join(parts)[:80]


def representative_indexes(matrix, labels, centroid, cluster_id, limit=3) -> list:
    indexes = np.where(labels == cluster_id)[0]
    if len(indexes) == 0:
        return []
    distances = np.linalg.norm(matrix[indexes] - centroid, axis=1)
    order = np.argsort(distances)
    return [int(indexes[i]) for i in order[:limit]]


def pca_projection(matrix, centroids):
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return None
    reducer = PCA(n_components=2, random_state=KMEANS_RANDOM_STATE)
    points = reducer.fit_transform(matrix)
    centers = reducer.transform(centroids)
    return {
        "points": np.round(points, 4).tolist(),
        "centroids": np.round(centers, 4).tolist(),
    }


def clustering_metrics(matrix, labels, model) -> dict:
    n_labels = len(set(labels.tolist()))
    n_samples = int(matrix.shape[0])
    silhouette = None
    davies = None
    calinski = None
    sample_scores = None
    if 2 <= n_labels <= n_samples - 1:
        silhouette = round(float(silhouette_score(matrix, labels, metric="euclidean")), 6)
        sample_scores = silhouette_samples(matrix, labels, metric="euclidean")
        davies = round(float(davies_bouldin_score(matrix, labels)), 6)
        calinski = round(float(calinski_harabasz_score(matrix, labels)), 6)
    sizes = Counter(int(label) for label in labels.tolist())
    return {
        "silhouette": silhouette,
        "davies_bouldin": davies,
        "calinski_harabasz": calinski,
        "inertia": round(float(model.inertia_), 6),
        "iterations": int(model.n_iter_),
        "cluster_sizes": {str(key): int(value) for key, value in sorted(sizes.items())},
        "sample_scores": None if sample_scores is None else sample_scores.tolist(),
    }


def cluster_complaints(matrix, rows, manual_k=None) -> dict:
    """Run K-Means on the original embedding dimensions."""
    started = time.perf_counter()
    if matrix is None or len(rows) < 2:
        return {
            "ok": False,
            "error": "At least two included complaints are required for clustering.",
        }
    if distinct_vector_count(matrix) < 2:
        return {
            "ok": False,
            "error": "The included complaints have identical embeddings, so clusters cannot be separated.",
        }
    selection = select_optimal_k(matrix, manual_k=manual_k)
    if selection["k"] is None:
        return {"ok": False, "error": selection["explanation"], "selection": selection}
    model = run_kmeans(matrix, selection["k"])
    labels = model.labels_
    metrics = clustering_metrics(matrix, labels, model)
    distances = np.linalg.norm(matrix - model.cluster_centers_[labels], axis=1)
    projection = pca_projection(matrix, model.cluster_centers_)
    clusters = []
    assignments = []
    sample_scores = metrics.get("sample_scores") or [None] * len(rows)
    corpus = [row["text"] for row in rows]
    for cluster_id in range(selection["k"]):
        member_indexes = np.where(labels == cluster_id)[0]
        texts = [rows[index]["text"] for index in member_indexes]
        keywords = _keywords_for_cluster(texts, corpus=corpus)
        name = generate_cluster_name(keywords, cluster_id + 1)
        reps = representative_indexes(
            matrix, labels, model.cluster_centers_[cluster_id], cluster_id
        )
        cluster_scores = [
            sample_scores[index]
            for index in member_indexes
            if sample_scores[index] is not None
        ]
        clusters.append(
            {
                "cluster_index": cluster_id,
                "generated_name": name,
                "keywords": keywords,
                "centroid": np.round(model.cluster_centers_[cluster_id], 6).tolist(),
                "size": int(len(member_indexes)),
                "average_distance": round(float(distances[member_indexes].mean()), 6)
                if len(member_indexes)
                else None,
                "silhouette": round(float(np.mean(cluster_scores)), 6)
                if cluster_scores
                else None,
                "representative_ids": [rows[index]["id"] for index in reps],
            }
        )
    for index, row in enumerate(rows):
        assignments.append(
            {
                "complaint_id": row["id"],
                "cluster_index": int(labels[index]),
                "distance": round(float(distances[index]), 6),
                "silhouette": None
                if sample_scores[index] is None
                else round(float(sample_scores[index]), 6),
                "pca_x": None if projection is None else projection["points"][index][0],
                "pca_y": None if projection is None else projection["points"][index][1],
            }
        )
    warning = ""
    if metrics["silhouette"] is not None and metrics["silhouette"] < POOR_SILHOUETTE:
        warning = (
            "The silhouette score is low, so these clusters are weakly separated "
            "and should be reviewed before they are treated as stable groups."
        )
    elapsed = round(time.perf_counter() - started, 4)
    return {
        "ok": True,
        "error": "",
        "selection": selection,
        "clusters": clusters,
        "assignments": assignments,
        "metrics": {
            "silhouette": metrics["silhouette"],
            "davies_bouldin": metrics["davies_bouldin"],
            "calinski_harabasz": metrics["calinski_harabasz"],
            "inertia": metrics["inertia"],
            "iterations": metrics["iterations"],
            "cluster_sizes": metrics["cluster_sizes"],
            "execution_time": elapsed,
        },
        "projection": projection,
        "warning": warning,
        "kmeans": {
            "init": KMEANS_INIT,
            "random_state": KMEANS_RANDOM_STATE,
            "n_init": KMEANS_N_INIT,
            "max_iter": KMEANS_MAX_ITER,
        },
    }


def run_clustering_analysis(
    complaints, manual_k=None, generate_missing=True, persist_cache=True
) -> dict:
    # CLUSTERING PIPELINE START: prepare complaints, create embeddings, select k, fit K-Means, and evaluate.
    prepared = prepare_complaint_rows(complaints)
    prepared["missing_embedding_count"] = 0
    prepared["assigned_count"] = 0
    if manual_k is not None:
        valid_k, message = validate_manual_k_basic(manual_k)
        if valid_k is None:
            return {"ok": False, "error": message, "prepared": prepared}
        manual_k = valid_k
    if prepared["included_count"] < 2:
        return {
            "ok": False,
            "error": "At least two meaningful complaints are required for clustering.",
            "prepared": prepared,
        }
    embedded = load_or_create_embeddings(
        prepared["included"],
        generate_missing=generate_missing,
        persist_cache=persist_cache,
    )
    missing_ids = embedded.get("missing_ids") or []
    assigned_count = len(embedded.get("rows") or [])
    prepared["missing_embedding_count"] = len(missing_ids) if not generate_missing else 0
    prepared["assigned_count"] = assigned_count
    if not embedded["ok"]:
        return {
            "ok": False,
            "error": embedded["error"],
            "prepared": prepared,
            "embedded": embedded,
        }
    if assigned_count < 2:
        return {
            "ok": False,
            "error": "At least two complaints with usable embeddings are required for clustering.",
            "prepared": prepared,
            "embedded": embedded,
        }
    if manual_k is not None:
        valid_k, message = validate_manual_k(manual_k, embedded["matrix"])
        if valid_k is None:
            return {
                "ok": False,
                "error": message,
                "prepared": prepared,
                "embedded": embedded,
            }
        manual_k = valid_k
    result = cluster_complaints(embedded["matrix"], embedded["rows"], manual_k=manual_k)
    result["prepared"] = prepared
    result["embedded"] = {
        "backend": embedded["backend"],
        "model_name": embedded["model_name"],
        "model_version": embedded["model_version"],
        "dimensions": embedded.get("dimensions"),
        "missing_ids": missing_ids,
        "assigned_count": assigned_count,
    }
    return result


def dumps(value) -> str:
    return json.dumps(value)
