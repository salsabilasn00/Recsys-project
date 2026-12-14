"""
[MODUL WARM-START] Backbone Model untuk Warm-Start Recommendation
PIC: Ase (Warm-Start Item Recommendation)

Referensi Paper MARec:
- Section 3.4 & Section 4.5 (Tabel 8 - MovieLens 1M Warm Split):
  1) Opsi Backbone 1 (Utama di Tabel 8 untuk MovieLens 1M):
     Modified SLIM / Weighted Least Squares Closed-Form (Persamaan 10 & 11)
     dengan hyperparameter paper pada MovieLens 1M: w0 = 1.0, w1 = 0.25, lambda1 = 300, gamma1 = 800.
  2) Opsi Backbone 2:
     Multi-VAE + Alignment Regularization (Persamaan 7) atau EASE Warm Baseline.

Data yang digunakan oleh modul ini sudah disiapkan di:
`dataset/ml-1m/warm_split/`:
- `train_warm_loo.csv`     : Interaksi training (988.129 interaksi, semua 3.706 item aktif)
- `val_warm_loo.csv`       : 1 interaksi validasi terakhir-kedua per user (6.040 baris)
- `test_warm_loo.csv`      : 1 interaksi test paling terakhir per user (6.040 baris)
- `warm_negatives_100.csv` : 100 sampel negatif per user untuk evaluasi Leave-One-Out (HR@10, NDCG@10)
"""

import numpy as np
import pandas as pd


class MARecWarmEngine:
    """
    Kerangka Engine Warm-Start untuk diisi oleh Ase.
    Saat ini menyediakan baseline fallback ringan agar aplikasi UI tetap dapat dijalankan end-to-end
    sebelum model final Ase selesai diintegrasikan.
    """

    def __init__(self, w1: float = 0.25, lambda1: float = 300.0, gamma1: float = 800.0):
        self.w1 = w1
        self.lambda1 = lambda1
        self.gamma1 = gamma1
        self.Theta_warm = None
        self.is_placeholder = True

    def fit(self, X_train_warm, G: np.ndarray = None, d_vec: np.ndarray = None):
        """
        TODO (Ase): Implementasikan Backbone Warm-Start di sini (misal Persamaan 10 & 11 Modified SLIM
        atau Multi-VAE Persamaan 7 pada matriks `X_train_warm`).
        Simpan matriks bobot atau fungsi prediksi sehingga `predict_for_user_vector` bisa dipanggil UI.
        """
        # Placeholder awal (Populer / Co-occurrence ringan) supaya UI tidak error saat ditest:
        num_items = X_train_warm.shape[1]
        XtX = (X_train_warm.T @ X_train_warm).toarray().astype(np.float32)
        P = np.linalg.inv(XtX + self.lambda1 * np.eye(num_items, dtype=np.float32))
        B = P / (-np.diag(P))[np.newaxis, :]
        np.fill_diagonal(B, 0.0)
        self.Theta_warm = B.astype(np.float32)
        return self

    def predict_for_user_vector(self, x_u: np.ndarray) -> np.ndarray:
        """Menghitung skor rekomendasi item Warm untuk vektor histori klik user `x_u` (1D)."""
        if self.Theta_warm is None:
            raise RuntimeError("Model Warm belum dilatih. Panggil .fit() terlebih dahulu.")
        return (x_u.astype(np.float32) @ self.Theta_warm).flatten()

    def recommend_warm_items(
        self,
        x_u: np.ndarray,
        movies: pd.DataFrame,
        warm_item_clicks: np.ndarray,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Mengembalikan Top-K rekomendasi film Warm (mengecualikan film yang sudah ditonton user)."""
        scores = self.predict_for_user_vector(x_u).copy()
        watched_mask = x_u > 0
        scores[watched_mask] = -np.inf

        top_indices = np.argsort(-scores)[:top_k]
        rows = []
        for rank, idx in enumerate(top_indices, start=1):
            m = movies.iloc[idx]
            rows.append({
                "Rank": rank,
                "MovieID": int(m["MovieID"]),
                "Judul Film": m["TitleRaw"],
                "Genre": m["Genres"],
                "Tahun": m["Year"],
                "Jumlah Klik Historis": int(warm_item_clicks[idx]),
                "Skor Prediksi": round(float(scores[idx]), 4),
            })
        return pd.DataFrame(rows)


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
        # Posisi item positif (index 0 pada candidates), 1-indexed
        order = np.argsort(-cand_scores)
        ranks[u] = int(np.where(order == 0)[0][0]) + 1

    for k in ks:
        hits = (ranks <= k).astype(np.float32)
        ndcgs = np.where(ranks <= k, 1.0 / np.log2(1.0 + ranks), 0.0)
        results[f"HR@{k}"] = float(np.mean(hits))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs))
    return results
