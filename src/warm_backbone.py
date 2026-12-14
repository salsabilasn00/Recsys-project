"""
[MODUL WARM-START] Backbone Model untuk Warm-Start Recommendation
PIC: Ase (Warm-Start Item Recommendation)

Referensi Paper MARec (Monteil et al., 2024):
- Section 3.4 & Section 4.5 (Tabel 8 - MovieLens 1M Warm Split):
  Modified SLIM / Weighted Least Squares Closed-Form (Persamaan 10 & 11)
  Hyperparameter resmi paper untuk MovieLens 1M:
  w0 = 1.0, w1 = 0.25, lambda1 = 300.0, gamma1 = 800.0, beta = 0 (B = 0).
"""

import os
import time
import numpy as np
import pandas as pd

WARM_EQ11_CACHE = os.path.join("models", "warm_marec_eq11_ml1m.npy")


class MARecWarmEngine:
    """Engine rekomendasi Warm-Start berbasis MARec Modified SLIM Closed-Form (Eq. 10 & 11)."""

    def __init__(
        self,
        w0: float = 1.0,
        w1: float = 0.25,
        lambda1: float = 300.0,
        gamma1: float = 800.0,
    ):
        self.w0 = w0
        self.w1 = w1
        self.lambda1 = lambda1
        self.gamma1 = gamma1
        self.Theta_warm = None
        self.train_time_ = 0.0
        self.is_placeholder = False

    def fit(self, X_train_warm, G: np.ndarray = None, d_vec: np.ndarray = None, cache_path: str = WARM_EQ11_CACHE):
        """
        Melatih matriks bobot item-ke-item Theta secara analitik (Closed-Form Eq. 11):
        Theta_.i = (X^T W_i X + lambda1 * I + Gamma^(i))^(-1) (X^T W_i X_.i)
        dengan beta = 0 (B = 0) untuk kondisi Warm-Start murni.
        """
        t0 = time.time()
        num_items = X_train_warm.shape[1]

        if cache_path and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape == (num_items, num_items):
                self.Theta_warm = cached.astype(np.float32)
                self.train_time_ = time.time() - t0
                return self

        XtX = (X_train_warm.T @ X_train_warm).toarray().astype(np.float32)

        # Basis kernel A0 = w1 * (X^T X) + lambda1 * I dan sisi kanan RHS = w0 * (X^T X)
        A0 = self.w1 * XtX + self.lambda1 * np.eye(num_items, dtype=np.float32)
        inv_A0 = np.linalg.inv(A0)
        RHS = self.w0 * XtX

        # Solusi awal sebelum penalti diagonal Gamma^(i)
        Theta0 = inv_A0 @ RHS

        # Terapkan penalti diagonal Gamma^(i) (gamma1 pada posisi i, i) via Sherman-Morrison Rank-1
        inv_A0_diag = np.diag(inv_A0)
        denom = 1.0 + self.gamma1 * inv_A0_diag
        numer = self.gamma1 * np.sum(inv_A0 * RHS.T, axis=1)
        Theta = Theta0 - inv_A0 * (numer / denom)[np.newaxis, :]

        self.Theta_warm = Theta.astype(np.float32)
        self.train_time_ = time.time() - t0

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.save(cache_path, self.Theta_warm)

        return self

    def predict_for_user_vector(self, x_u: np.ndarray) -> np.ndarray:
        """Menghitung skor rekomendasi item Warm untuk vektor histori klik user `x_u` (1D)."""
        if self.Theta_warm is None:
            raise RuntimeError("Model Warm belum dilatih. Panggil .fit() terlebih dahulu.")
        return (x_u.astype(np.float32) @ self.Theta_warm).flatten()

    def predict_scores_matrix(self, X_train_warm) -> np.ndarray:
        """Menghitung matriks skor prediksi untuk seluruh user sekaligus (X @ Theta)."""
        if self.Theta_warm is None:
            raise RuntimeError("Model Warm belum dilatih. Panggil .fit() terlebih dahulu.")
        return (X_train_warm @ self.Theta_warm).astype(np.float32)

    def recommend_warm_items(
        self,
        x_u: np.ndarray,
        movies: pd.DataFrame,
        warm_item_clicks: np.ndarray,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Mengembalikan Top-K rekomendasi film Warm beserta film pemicu kolaboratif terkuat."""
        scores = self.predict_for_user_vector(x_u).copy()
        watched_mask = x_u > 0
        watched_indices = np.where(watched_mask)[0]
        scores[watched_mask] = -np.inf

        top_indices = np.argsort(-scores)[:top_k]
        rows = []
        for rank, idx in enumerate(top_indices, start=1):
            m = movies.iloc[idx]
            reason = "Pola tontonan bersama di katalog"
            if len(watched_indices) > 0:
                contribs = self.Theta_warm[watched_indices, idx]
                best_src = watched_indices[int(np.argmax(contribs))]
                src_movie = movies.iloc[best_src]
                reason = f"Sering ditonton bersama '{src_movie['CleanTitle']} ({src_movie['Year']})'"

            rows.append({
                "Rank": rank,
                "MovieID": int(m["MovieID"]),
                "Judul Film": m["TitleRaw"],
                "Genre": m["Genres"],
                "Tahun": m["Year"],
                "Jumlah Klik Historis": int(warm_item_clicks[idx]),
                "Skor Prediksi": round(float(scores[idx]), 4),
                "Alasan Kolaboratif": reason,
            })
        return pd.DataFrame(rows)

    def rank_user_loo_candidates(
        self,
        x_u: np.ndarray,
        pos_item_idx: int,
        neg_item_indices: np.ndarray,
        movies: pd.DataFrame,
        top_k: int = 10,
    ):
        """
        Merangking 1 item target positif bersama 100 sampel negatif untuk 1 user
        sesuai protokol Leave-One-Out (Section 4.1 & Tabel 8 Paper MARec).
        """
        scores = self.predict_for_user_vector(x_u)
        candidates = np.concatenate([[int(pos_item_idx)], neg_item_indices.astype(np.int32)])
        cand_scores = scores[candidates]
        order = np.argsort(-cand_scores)

        target_rank = int(np.where(order == 0)[0][0]) + 1
        hr_k = 1.0 if target_rank <= top_k else 0.0
        ndcg_k = float(1.0 / np.log2(1.0 + target_rank)) if target_rank <= top_k else 0.0

        rows = []
        for rank, pos_in_cand in enumerate(order[:top_k], start=1):
            item_idx = int(candidates[pos_in_cand])
            m = movies.iloc[item_idx]
            is_target = item_idx == int(pos_item_idx)
            rows.append({
                "Rank": rank,
                "MovieID": int(m["MovieID"]),
                "Judul Film": m["TitleRaw"],
                "Genre": m["Genres"],
                "Skor Prediksi": round(float(cand_scores[pos_in_cand]), 4),
                "Status": "TARGET (Ground Truth)" if is_target else "Negatif",
            })

        return pd.DataFrame(rows), target_rank, hr_k, ndcg_k


def evaluate_warm_leave_one_out(
    scores_matrix: np.ndarray,
    test_df: pd.DataFrame,
    neg_samples: np.ndarray,
    ks=(5, 10),
):
    """
    Helper Evaluasi Leave-One-Out (Section 4.1 & Tabel 8 Paper MARec):
    Merangking 1 item ground-truth positif bersama 100 random negative samples untuk tiap user.
    """
    results = {}
    num_users = len(test_df)
    pos_items = test_df.sort_values("u_idx")["i_idx"].values

    ranks = np.zeros(num_users, dtype=np.int32)
    for u in range(num_users):
        candidates = np.concatenate([[pos_items[u]], neg_samples[u]])
        cand_scores = scores_matrix[u, candidates]
        order = np.argsort(-cand_scores)
        ranks[u] = int(np.where(order == 0)[0][0]) + 1

    for k in ks:
        hits = (ranks <= k).astype(np.float32)
        ndcgs = np.where(ranks <= k, 1.0 / np.log2(1.0 + ranks), 0.0)
        results[f"HR@{k}"] = float(np.mean(hits))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs))
    return results
