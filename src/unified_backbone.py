"""
[UNIFIED SINGLE-MODEL MAREC] Satu Model Tunggal untuk Warm-Start + Cold-Start (Tabel 7 Paper MARec)
Referensi: Monteil et al. (2024), Section 3.1, Eq. (8)-(9), & Section 4.4 (Table 7 - Mixed Split).

Berbeda dengan pendekatan 2 model terpisah yang membutuhkan kalibrasi skor di UI,
engine ini melatih SATU matriks bobot tunggal Theta_unified menggunakan:
    A = X^T X + alpha * (X^T X) G D^R
    P = (A + lambda1 * I)^(-1)
    Theta_tilde = I - lambda1 * P
    Theta_unified = Theta_tilde - P * diag(diag(Theta_tilde) / diag(P)),  diag(Theta) = 0

Item populer (r_j >= p) otomatis memiliki d_j = 0 -> belajar murni dari klik X.
Item baru (0 klik, r_j = 0) otomatis memiliki d_j = beta -> disejajarkan ke ruang skor
yang sama melalui metadata G (Sentence-BERT + Genre + Tahun + opsional CLIP Poster).
"""

import os
import time
import numpy as np

UNIFIED_CACHE_PATH = os.path.join("models", "unified_marec_st_xclip_b003_ml1m.npz")


class MARecUnifiedEngine:
    """Satu model tunggal MARec untuk skenario Mixed (Warm + Cold) dalam satu ruang skor."""

    def __init__(self, alpha: float = 1.0, lambda1: float = 500.0, beta: float = 1.5):
        self.alpha = alpha
        self.lambda1 = lambda1
        self.beta = beta
        self.Theta = None
        self.P = None
        self.XtX = None
        self.train_time_ = 0.0

    def fit(self, X_train, G: np.ndarray, d_vec: np.ndarray, cache_path: str = UNIFIED_CACHE_PATH):
        """Melatih satu matriks bobot tunggal Theta_unified secara analitik (Closed-Form Eq. 9)."""
        t0 = time.time()
        num_items = X_train.shape[1]

        if cache_path and os.path.exists(cache_path):
            data = np.load(cache_path)
            if data["Theta"].shape == (num_items, num_items):
                self.Theta = data["Theta"].astype(np.float32)
                self.P = data["P"].astype(np.float32)
                self.XtX = data["XtX"].astype(np.float32)
                self.train_time_ = time.time() - t0
                return self

        eye = np.eye(num_items, dtype=np.float32)
        XtX = (X_train.T @ X_train).toarray().astype(np.float32)
        Xt_fA = self.alpha * (XtX @ G) * d_vec[np.newaxis, :]

        A = XtX + Xt_fA
        P = np.linalg.inv(A + self.lambda1 * eye).astype(np.float32)
        Theta_tilde = eye - self.lambda1 * P

        diag_ratio = np.diag(Theta_tilde) / np.diag(P)
        Theta = Theta_tilde - P * diag_ratio[np.newaxis, :]
        np.fill_diagonal(Theta, 0.0)

        self.Theta = Theta.astype(np.float32)
        self.P = P
        self.XtX = XtX
        self.train_time_ = time.time() - t0

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(cache_path, Theta=self.Theta, P=self.P, XtX=self.XtX)

        return self

    def predict_for_user_vector(self, x_u: np.ndarray) -> np.ndarray:
        """Satu perkalian matriks tunggal s_hat_u = x_u @ Theta_unified untuk semua item (Warm & Cold)."""
        if self.Theta is None:
            raise RuntimeError("Model Unified belum dilatih. Panggil .fit() terlebih dahulu.")
        return (x_u.astype(np.float32) @ self.Theta).flatten()

    def score_injected_cold_movie(self, x_u: np.ndarray, g_new: np.ndarray) -> tuple[float, np.ndarray]:
        """Menghitung skor eksak film baru rilis (0 klik) pada ruang skor yang sama tanpa re-training."""
        a_new = self.alpha * self.beta * (self.XtX @ g_new.astype(np.float32))
        theta_col_new = self.P @ a_new
        score_u = float(x_u.astype(np.float32) @ theta_col_new)
        return score_u, theta_col_new
