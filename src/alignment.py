"""
[SHARED MODULE] Tahap 2 (Embedding Model) & Tahap 3 (Alignment Model)
Referensi: Monteil et al. (2024), Section 3.2 & Section 3.3 (Persamaan 4, 5, dan 6).

Modul ini dipakai BERSAMA oleh:
1. Modul Cold-Start (Backbone EASE Closed-Form - Eq. 8 & 9)
2. Modul Warm-Start (Backbone Modified SLIM / VAE - Eq. 7, 10 & 11)
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer


def extract_item_embeddings(movies: pd.DataFrame, max_tfidf_features: int = 1000):
    """
    Tahap 1 & 2: Preprocessing Fitur Metadata F^(k) -> Embedding Model f^E = I (Identity Function).
    Karena f^E = I (Section 4.3), vektor hasil encoding z^(k) = I(F^(k)) = F^(k).
    """
    # Atribut 1: Genre (Multi-Hot Encoding)
    mlb_genre = MultiLabelBinarizer(sparse_output=False)
    z_genres = mlb_genre.fit_transform(movies["GenreList"]).astype(np.float32)

    # Atribut 2: Judul Bersih (TF-IDF)
    tfidf = TfidfVectorizer(
        max_features=max_tfidf_features,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
    )
    z_title = tfidf.fit_transform(movies["CleanTitle"]).toarray().astype(np.float32)

    # Atribut 3: Tahun & Dekade Rilis (One-Hot / Multi-Hot Encoding)
    year_dummies = pd.get_dummies(movies["Year"], dtype=np.float32)
    decade_dummies = pd.get_dummies(movies["Decade"], dtype=np.float32)
    z_year = np.hstack([year_dummies.values, decade_dummies.values]).astype(np.float32)

    return {
        "genres": z_genres,
        "title": z_title,
        "year": z_year,
        "genre_names": list(mlb_genre.classes_),
    }


def smoothed_cosine_similarity(z_k: np.ndarray, delta: float = 5.0) -> np.ndarray:
    """
    Persamaan (4): Smoothed Cosine Similarity per atribut metadata ke-k.
    G_ij^(k) = (z_i^(k) . z_j^(k)) / (||z_i^(k)||_2 * ||z_j^(k)||_2 + delta)
    """
    dots = z_k @ z_k.T
    norms = np.linalg.norm(z_k, axis=1, keepdims=True)
    denom = (norms @ norms.T) + delta
    return (dots / denom).astype(np.float32)


def compute_blended_similarity(
    embeddings: dict,
    delta: float = 5.0,
    mu_1: tuple = (1.0, 0.25, 0.10),
    mu_2: tuple = (2.0, 1.5, 0.5),
) -> np.ndarray:
    """
    Persamaan (5): Metadata Blending Orde-1 & Orde-2 (Hadamard Product).
    G = sum_k mu_k G^(k) + sum_{k<l} mu_kl (G^(k) * G^(l))
    """
    G_genres = smoothed_cosine_similarity(embeddings["genres"], delta=delta)
    G_title = smoothed_cosine_similarity(embeddings["title"], delta=delta)
    G_year = smoothed_cosine_similarity(embeddings["year"], delta=delta)

    G_list = [G_genres, G_title, G_year]
    G_total = np.zeros_like(G_genres, dtype=np.float32)

    for k, w in enumerate(mu_1):
        if w != 0:
            G_total += w * G_list[k]

    pair_idx = 0
    for k in range(len(G_list)):
        for l in range(k + 1, len(G_list)):
            w = mu_2[pair_idx]
            if w != 0:
                G_total += w * (G_list[k] * G_list[l])
            pair_idx += 1

    return G_total


def compute_popularity_penalty_dr(
    X_train,
    beta: float = 100.0,
    percentile: float = 10.0,
    warm_mask: np.ndarray = None,
):
    """
    Persamaan (6) & Section 4.3: Diagonal Regularization Matrix D^R = diag(d_j).
    d_j = h(r_j) = max(0, (beta / p) * (p - r_j))
    Item populer (r_j > p) -> d_j = 0. Item cold-start (r_j = 0) -> d_j = beta.
    """
    item_clicks = np.asarray(X_train.sum(axis=0)).flatten()
    if warm_mask is not None:
        ref_clicks = item_clicks[warm_mask]
    else:
        ref_clicks = item_clicks[item_clicks > 0]

    p = float(np.percentile(ref_clicks, percentile)) if len(ref_clicks) > 0 else 1.0
    p = max(p, 1.0)
    d_vec = np.where(item_clicks <= p, (beta / p) * (p - item_clicks), 0.0).astype(np.float32)
    return d_vec, p, item_clicks
