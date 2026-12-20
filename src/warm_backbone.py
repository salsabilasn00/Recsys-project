"""
[MODUL WARM-START & UNIFIED] Backbone Model MARec Modified SLIM (Eq. 10 & 11)
PIC: Ase (Warm-Start Item Recommendation + Novelty Time-Aware MARec)

Referensi Paper MARec (Monteil et al., 2024):
- Section 3.4 & Section 4.5 (Tabel 8 - MovieLens 1M Warm Split):
  Modified SLIM / Weighted Least Squares Closed-Form (Persamaan 10 & 11)
  Hyperparameter resmi paper untuk MovieLens 1M:
  w0 = 1.0, w1 = 0.25, lambda1 = 300.0, gamma1 = 800.0, beta = 0 (B = 0).

Peningkatan:
1. Exact Per-Item Weighting W_i (Eq. 11 eksak via Woodbury Matrix Identity):
   X^T W_i X = w1 * (X^T X) + (w0 - w1) * (X_{U_i}^T X_{U_i})
2. Novelty — Time-Aware Recency Weighting pada matriks interaksi X berbasis timestamp.
"""

import os
import time
import numpy as np
import pandas as pd
from scipy import sparse
from joblib import Parallel, delayed

WARM_EXACT_CACHE = os.path.join("models", "warm_marec_exact_eq11_ml1m.npy")
WARM_TIME_CACHE = os.path.join("models", "warm_marec_time_eq11_ml1m.npy")
WARM_RATING_TIME_CACHE = os.path.join("models", "warm_marec_rating_time_eq11_ml1m.npy")


def build_time_aware_interaction_matrix(
    train_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    decay_lambda: float = 1.5,
    rating_power: float = 0.0,
) -> sparse.csr_matrix:
    """
    Rating + Time-Aware Recency Weighting:
        w_{u,i} = (rating_{u,i} / 5)^rating_power * exp(-decay_lambda * age_{u,i})
    """
    if decay_lambda <= 0.0:
        vals = np.ones(len(train_df), dtype=np.float32)
    else:
        df = train_df[["u_idx", "i_idx", "Timestamp"]].copy()
        t_min = df.groupby("u_idx")["Timestamp"].transform("min")
        t_max = df.groupby("u_idx")["Timestamp"].transform("max")
        span = (t_max - t_min).replace(0, 1)
        age = (t_max - df["Timestamp"]) / span
        vals = np.exp(-decay_lambda * age.values).astype(np.float32)

    if rating_power > 0.0 and "Rating" in train_df.columns:
        r_vals = np.clip(train_df["Rating"].values.astype(np.float32), 1.0, 5.0)
        vals = (vals * np.power(r_vals / 5.0, rating_power)).astype(np.float32)

    return sparse.csr_matrix(
        (vals, (train_df["u_idx"].values, train_df["i_idx"].values)),
        shape=(num_users, num_items),
        dtype=np.float32,
    )


def _solve_exact_eq11_chunk(
    item_indices: np.ndarray,
    X_csc_indices: np.ndarray,
    X_csc_indptr: np.ndarray,
    X_csr_data: np.ndarray,
    X_csr_indices: np.ndarray,
    X_csr_indptr: np.ndarray,
    num_users: int,
    num_items: int,
    W_all: np.ndarray,
    inv_A0: np.ndarray,
    RHS: np.ndarray,
    Theta0: np.ndarray,
    w0: float,
    w1: float,
    gamma1: float,
) -> np.ndarray:
    """
    Menyelesaikan kolom Theta_{., i} secara EKSAK sesuai Persamaan (11) paper MARec
    menggunakan Sherman-Morrison (Gamma^(i)) + Woodbury (per-item W_i) dengan
    prekomputasi W_all = X @ inv_A0 agar sangat cepat tanpa perkalian ulang.
    """
    X_csr = sparse.csr_matrix((X_csr_data, X_csr_indices, X_csr_indptr), shape=(num_users, num_items))
    delta_w = w0 - w1
    inv_delta_w = 1.0 / delta_w if delta_w > 0 else 0.0
    inv_A0_diag = np.diag(inv_A0)

    out = np.zeros((num_items, len(item_indices)), dtype=np.float32)
    for local_pos, i in enumerate(item_indices):
        b_i = RHS[:, i]
        a_col = inv_A0[:, i]
        denom_g = 1.0 + gamma1 * inv_A0_diag[i]
        coeff_g = gamma1 / denom_g
        y_i = Theta0[:, i] - (coeff_g * np.dot(a_col, b_i)) * a_col

        start, end = X_csc_indptr[i], X_csc_indptr[i + 1]
        u_pos = X_csc_indices[start:end]
        r_i = len(u_pos)

        if r_i == 0 or delta_w <= 0:
            out[:, local_pos] = y_i
            continue

        # W_all[u_pos] == U @ inv_A0 (tanpa perkalian matriks ulang!)
        # W_all[u_pos, i] == U @ a_col (karena inv_A0 simetris!)
        U = X_csr[u_pos]
        U_a = W_all[u_pos, i]
        V = W_all[u_pos] - (coeff_g * U_a)[:, None] * a_col[None, :]

        S = np.asarray(U @ V.T, dtype=np.float32)
        S.flat[:: r_i + 1] += inv_delta_w

        Uy = np.asarray(U @ y_i).ravel()
        z = np.linalg.solve(S, Uy)
        out[:, local_pos] = (y_i - V.T @ z).astype(np.float32)

    return out


class MARecWarmEngine:
    """Engine rekomendasi Warm-Start berbasis MARec Modified SLIM Closed-Form (Eq. 10 & 11)."""

    def __init__(
        self,
        w0: float = 1.0,
        w1: float = 0.25,
        lambda1: float = 300.0,
        gamma1: float = 800.0,
        exact_wi: bool = True,
        time_decay: float = 0.0,
    ):
        self.w0 = w0
        self.w1 = w1
        self.lambda1 = lambda1
        self.gamma1 = gamma1
        self.exact_wi = exact_wi
        self.time_decay = time_decay
        self.Theta_warm = None
        self.train_time_ = 0.0
        self.is_placeholder = False

    def fit(
        self,
        X_train_warm,
        G: np.ndarray = None,
        d_vec: np.ndarray = None,
        cache_path: str = None,
        n_jobs: int = -1,
    ):
        """
        Melatih matriks bobot item-ke-item Theta secara analitik (Closed-Form Eq. 11):
        Theta_.i = (X^T W_i X + lambda1 * I + Gamma^(i))^(-1) (X^T W_i X_.i)
        dengan beta = 0 (B = 0) untuk kondisi Warm-Start murni.
        """
        t0 = time.time()
        X_csr = X_train_warm.tocsr().astype(np.float32)
        num_users, num_items = X_csr.shape

        if cache_path is None:
            cache_path = WARM_TIME_CACHE if self.time_decay > 0 else WARM_EXACT_CACHE

        if cache_path and os.path.exists(cache_path):
            cached = np.load(cache_path)
            if cached.shape == (num_items, num_items):
                self.Theta_warm = cached.astype(np.float32)
                self.train_time_ = time.time() - t0
                return self

        XtX = (X_csr.T @ X_csr).toarray().astype(np.float32)
        A0 = self.w1 * XtX + self.lambda1 * np.eye(num_items, dtype=np.float32)
        inv_A0 = np.linalg.inv(A0).astype(np.float32)
        RHS = (self.w0 * XtX).astype(np.float32)
        Theta0 = (inv_A0 @ RHS).astype(np.float32)

        if not self.exact_wi:
            # Versi cepat aproksimasi (Sherman-Morrison saja)
            inv_A0_diag = np.diag(inv_A0)
            denom = 1.0 + self.gamma1 * inv_A0_diag
            numer = self.gamma1 * np.sum(inv_A0 * RHS.T, axis=1)
            Theta = Theta0 - inv_A0 * (numer / denom)[np.newaxis, :]
        else:
            # Versi EKSAK Eq. 11 paper: precompute W_all = X @ inv_A0 sekali saja!
            W_all = (X_csr @ inv_A0).astype(np.float32)
            X_csc = X_csr.tocsc()
            n_workers = min(8, os.cpu_count() or 4) if n_jobs == -1 else max(1, n_jobs)
            n_chunks = min(n_workers * 2, num_items)
            chunks = np.array_split(np.arange(num_items), n_chunks)

            results = Parallel(n_jobs=n_workers, prefer="threads")(
                delayed(_solve_exact_eq11_chunk)(
                    chunk,
                    X_csc.indices,
                    X_csc.indptr,
                    X_csr.data,
                    X_csr.indices,
                    X_csr.indptr,
                    num_users,
                    num_items,
                    W_all,
                    inv_A0,
                    RHS,
                    Theta0,
                    self.w0,
                    self.w1,
                    self.gamma1,
                )
                for chunk in chunks
            )
            Theta = np.hstack(results)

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
