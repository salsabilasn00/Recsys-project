"""
[MODUL COLD-START] Backbone Model EASE Closed-Form (Persamaan 8 & 9)
PIC: Cold-Start Item Recommendation

Fitur Utama Modul Cold-Start:
1. Solusi Analitik MARec Full Closed-Form (Eq. 9) & Baseline Pure EASE (alpha=0).
2. Auto-Caching matriks model ke `models/cold_marec_cache.npz` agar aplikasi UI terbuka instan (<1 detik).
3. Injeksi Film Baru Real-Time (0 klik) secara eksak tanpa perlu invers matriks ulang!
4. Perhitungan metrik evaluasi lengkap HR@K (Eq. 12) dan NDCG@K (Eq. 13) global maupun per-user.
"""

import os
import numpy as np
import pandas as pd


class MARecColdEngine:
    """Engine rekomendasi Cold-Start berbasis MARec EASE Closed-Form (Persamaan 8 & 9)."""

    def __init__(self, alpha: float = 1.0, lambda1: float = 500.0, beta: float = 100.0):
        self.alpha = alpha
        self.lambda1 = lambda1
        self.beta = beta
        self.Theta = None
        self.Theta_pure_ease = None
        self.P = None
        self.XtX = None

    def fit(self, X_train, G: np.ndarray, d_vec: np.ndarray, cache_path: str = None):
        """
        Melatih matriks bobot item-ke-item Theta secara analitik (Closed-Form Eq. 9),
        sekaligus menyimpan/memuat cache dari disk agar startup UI sangat cepat.
        """
        if cache_path and os.path.exists(cache_path):
            data = np.load(cache_path)
            self.Theta = data["Theta"]
            self.Theta_pure_ease = data["Theta_pure_ease"]
            self.P = data["P"]
            self.XtX = data["XtX"]
            return self

        num_items = X_train.shape[1]
        eye = np.eye(num_items, dtype=np.float32)
        XtX = (X_train.T @ X_train).toarray().astype(np.float32)

        # 1. Baseline Pure EASE (CF Murni, alpha = 0 -> tanpa Metadata Alignment)
        P_ease = np.linalg.inv(XtX + self.lambda1 * eye)
        Theta_ease = P_ease / (-np.diag(P_ease))[np.newaxis, :]
        np.fill_diagonal(Theta_ease, 0.0)

        # 2. MARec Full Closed-Form (Persamaan 9, alpha > 0)
        Xt_fA = self.alpha * (XtX @ G) * d_vec[np.newaxis, :]
        A = XtX + Xt_fA
        P = np.linalg.inv(A + self.lambda1 * eye)
        Theta_tilde = eye - self.lambda1 * P

        diag_ratio = np.diag(Theta_tilde) / np.diag(P)
        Theta = Theta_tilde - P * diag_ratio[np.newaxis, :]
        np.fill_diagonal(Theta, 0.0)

        self.Theta = Theta.astype(np.float32)
        self.Theta_pure_ease = Theta_ease.astype(np.float32)
        self.P = P.astype(np.float32)
        self.XtX = XtX

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(
                cache_path,
                Theta=self.Theta,
                Theta_pure_ease=self.Theta_pure_ease,
                P=self.P,
                XtX=self.XtX,
            )
        return self

    def predict_for_user_vector(self, x_u: np.ndarray, use_alignment: bool = True) -> np.ndarray:
        """Menghitung skor prediksi s_hat_u = x_u @ Theta (MARec atau Pure EASE alpha=0)."""
        if self.Theta is None:
            raise RuntimeError("Model belum dilatih. Panggil .fit() terlebih dahulu.")
        mat = self.Theta if use_alignment else self.Theta_pure_ease
        return (x_u.astype(np.float32) @ mat).flatten()

    def score_injected_cold_movie(self, x_u: np.ndarray, g_new: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Menghitung bobot kolom Theta_{., new} dan skor prediksi user untuk film baru (0 klik)
        secara EKSAK sesuai Persamaan (9) melalui sifat invers blok tanpa re-training:
            theta_new = alpha * beta * P @ (X^T X @ g_new)
            s_hat_{u, new} = x_u @ theta_new
        """
        a_new = self.alpha * self.beta * (self.XtX @ g_new.astype(np.float32))
        theta_col_new = self.P @ a_new
        score_u = float(x_u.astype(np.float32) @ theta_col_new)
        return score_u, theta_col_new

    def recommend_cold_items(
        self,
        x_u: np.ndarray,
        movies: pd.DataFrame,
        cold_item_indices: np.ndarray,
        G: np.ndarray = None,
        top_k: int = 10,
        use_alignment: bool = True,
    ) -> pd.DataFrame:
        """Mengembalikan Top-K rekomendasi khusus item Cold-Start beserta penjelasan kemiripan."""
        scores = self.predict_for_user_vector(x_u, use_alignment=use_alignment)
        cold_scores = scores[cold_item_indices]
        top_local = np.argsort(-cold_scores)[:top_k]
        top_global = cold_item_indices[top_local]

        watched_indices = np.where(x_u > 0)[0]
        rows = []
        for rank, item_idx in enumerate(top_global, start=1):
            m = movies.iloc[item_idx]
            reason = "Tidak ada sinyal kolaboratif (0 klik)"
            if use_alignment and G is not None and len(watched_indices) > 0:
                sims = G[watched_indices, item_idx]
                best_src = watched_indices[int(np.argmax(sims))]
                src_movie = movies.iloc[best_src]
                reason = f"Mirip dgn '{src_movie['CleanTitle']} ({src_movie['Year']})' [{src_movie['Genres']}]"

            rows.append({
                "Rank": rank,
                "MovieID": int(m["MovieID"]),
                "Judul Film": m["TitleRaw"],
                "Genre": m["Genres"],
                "Tahun": m["Year"],
                "Skor Prediksi": round(float(scores[item_idx]), 4),
                "Alasan Metadata Alignment": reason,
            })
        return pd.DataFrame(rows)


def compute_single_user_metrics(
    ranked_cold_indices: np.ndarray,
    gt_global_indices: set,
    k: int = 10,
) -> dict:
    """Menghitung rincian DCG@K, IDCG@K, NDCG@K, dan HR@K untuk 1 user terpilih (Persamaan 12 & 13)."""
    num_gt = len(gt_global_indices)
    if num_gt == 0:
        return {"num_gt": 0, "hits": 0, "hit_ranks": [], "dcg": 0.0, "idcg": 0.0, "hr": 0.0, "ndcg": 0.0}

    top_k = ranked_cold_indices[:k]
    hit_ranks = [r for r, idx in enumerate(top_k, start=1) if idx in gt_global_indices]
    hits = len(hit_ranks)

    denom = min(k, num_gt)
    hr = hits / denom
    dcg = float(sum(1.0 / np.log2(1.0 + r) for r in hit_ranks))
    idcg = float(sum(1.0 / np.log2(1.0 + j) for j in range(1, denom + 1)))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "num_gt": num_gt,
        "hits": hits,
        "denom": denom,
        "hit_ranks": hit_ranks,
        "dcg": dcg,
        "idcg": idcg,
        "hr": hr,
        "ndcg": ndcg,
    }


def evaluate_cold_metrics(scores_matrix: np.ndarray, X_eval_cold, eval_item_indices: np.ndarray, ks=(5, 10, 25)):
    """Menghitung HR@K (Eq. 12) dan NDCG@K (Eq. 13) rata-rata seluruh user pada Cold-Start Item Set."""
    cold_scores = scores_matrix[:, eval_item_indices]
    X_eval_sub = X_eval_cold[:, eval_item_indices].tocsr()
    ranked_order = np.argsort(-cold_scores, axis=1)

    results = {}
    for k in ks:
        hr_list, ndcg_list = [], []
        discounts = 1.0 / np.log2(1.0 + np.arange(1, k + 1))

        for u in range(X_eval_sub.shape[0]):
            gt_items = X_eval_sub[u].indices
            num_gt = len(gt_items)
            if num_gt == 0:
                continue

            top_k = ranked_order[u, :k]
            hits_mask = np.isin(top_k, gt_items)
            hr_list.append(np.sum(hits_mask) / min(k, num_gt))

            dcg = np.sum(discounts[hits_mask])
            idcg = np.sum(discounts[: min(k, num_gt)])
            ndcg_list.append(dcg / idcg if idcg > 0 else 0.0)

        results[f"HR@{k}"] = float(np.mean(hr_list))
        results[f"NDCG@{k}"] = float(np.mean(ndcg_list))
    return results
