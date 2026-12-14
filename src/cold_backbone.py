"""
[MODUL COLD-START] Backbone Model EASE Closed-Form (Persamaan 8 & 9)
PIC: Cold-Start Item Recommendation

Mengimplementasikan solusi analitik MARec Full Closed-Form (Eq. 9) untuk merekomendasikan
item baru (Cold-Start, 0 interaksi pada data training) beserta metrik evaluasi HR@K & NDCG@K.
"""

import numpy as np
import pandas as pd


class MARecColdEngine:
    """Engine rekomendasi Cold-Start berbasis MARec EASE Closed-Form (Persamaan 8 & 9)."""

    def __init__(self, alpha: float = 1.0, lambda1: float = 500.0):
        self.alpha = alpha
        self.lambda1 = lambda1
        self.Theta = None

    def fit(self, X_train, G: np.ndarray, d_vec: np.ndarray):
        """
        Melatih matriks bobot item-ke-item Theta secara analitik (Closed-Form Eq. 9):
        A = X^T X + alpha * (X^T X) G D^R
        P = (A + lambda1 * I)^(-1)
        Theta_tilde = I - lambda1 * P
        Theta = Theta_tilde - P * diag(diag(Theta_tilde) / diag(P)), dengan diag(Theta) = 0
        """
        num_items = X_train.shape[1]
        XtX = (X_train.T @ X_train).toarray().astype(np.float32)
        Xt_fA = self.alpha * (XtX @ G) * d_vec[np.newaxis, :]

        A = XtX + Xt_fA
        P = np.linalg.inv(A + self.lambda1 * np.eye(num_items, dtype=np.float32))
        Theta_tilde = np.eye(num_items, dtype=np.float32) - self.lambda1 * P

        diag_ratio = np.diag(Theta_tilde) / np.diag(P)
        Theta = Theta_tilde - P * diag_ratio[np.newaxis, :]
        np.fill_diagonal(Theta, 0.0)

        self.Theta = Theta
        return self

    def predict_for_user_vector(self, x_u: np.ndarray) -> np.ndarray:
        """Menghitung skor prediksi s_hat_u = x_u @ Theta untuk vektor histori klik user (1D)."""
        if self.Theta is None:
            raise RuntimeError("Model belum dilatih. Panggil .fit() terlebih dahulu.")
        return (x_u.astype(np.float32) @ self.Theta).flatten()

    def recommend_cold_items(
        self,
        x_u: np.ndarray,
        movies: pd.DataFrame,
        cold_item_indices: np.ndarray,
        G: np.ndarray = None,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Mengembalikan Top-K rekomendasi khusus item Cold-Start beserta penjelasan kemiripan."""
        scores = self.predict_for_user_vector(x_u)
        cold_scores = scores[cold_item_indices]
        top_local = np.argsort(-cold_scores)[:top_k]
        top_global = cold_item_indices[top_local]

        watched_indices = np.where(x_u > 0)[0]
        rows = []
        for rank, item_idx in enumerate(top_global, start=1):
            m = movies.iloc[item_idx]
            reason = "-"
            if G is not None and len(watched_indices) > 0:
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


def evaluate_cold_metrics(scores_matrix: np.ndarray, X_eval_cold, eval_item_indices: np.ndarray, ks=(5, 10, 25)):
    """Menghitung HR@K (Eq. 12) dan NDCG@K (Eq. 13) pada Cold-Start Item Set."""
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
