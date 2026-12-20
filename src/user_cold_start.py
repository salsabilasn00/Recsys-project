"""
[NOVELTY — DUAL COLD-START] User-Side Cold-Start Alignment via Demografi (users.dat)
Memperluas framework MARec agar tidak hanya menangani Item Cold-Start (film baru 0 klik),
tetapi juga User Cold-Start (penonton baru 0 riwayat tontonan) menggunakan atribut
Gender, Kelompok Usia (Age), dan Pekerjaan (Occupation) dari MovieLens 1M.
"""

import numpy as np
import pandas as pd

AGE_MAP = {
    1: "Di bawah 18 tahun",
    18: "18 - 24 tahun",
    25: "25 - 34 tahun",
    35: "35 - 44 tahun",
    45: "45 - 49 tahun",
    50: "50 - 55 tahun",
    56: "56 tahun ke atas",
}

OCCUPATION_MAP = {
    0: "Lainnya",
    1: "Akademisi / Pendidik",
    2: "Seniman",
    3: "Administrasi / Staf Kantor",
    4: "Mahasiswa / Pelajar",
    5: "Layanan Pelanggan",
    6: "Dokter / Kesehatan",
    7: "Eksekutif / Manajer",
    8: "Petani",
    9: "Ibu / Bapak Rumah Tangga",
    10: "Pelajar SMA/SMP",
    11: "Pengacara",
    12: "Programmer",
    13: "Pensiunan",
    14: "Penjualan / Pemasaran",
    15: "Ilmuwan / Peneliti",
    16: "Wiraswasta",
    17: "Teknisi / Insinyur",
    18: "Pengrajin / Pekerja Terampil",
    19: "Belum Bekerja",
    20: "Penulis",
}

GENDER_MAP = {"M": "Laki-laki", "F": "Perempuan"}


class UserDemographicAligner:
    """
    Memproyeksikan profil demografi user baru (0 klik) ke ruang interaksi kolaboratif MARec:
        x_hat_new = normalize(g_user(u_meta)) @ X_train
    sehingga vektor profil awal ini dapat langsung masuk ke matriks bobot Theta MARec
    untuk merekomendasikan film Warm maupun Cold sekaligus!
    """

    def __init__(self, delta: float = 0.5, top_neighbors: int = 120):
        self.delta = delta
        self.top_neighbors = top_neighbors
        self.U_feat = None
        self.U_norms = None
        self.X_ref = None
        self.gender_cols = ["M", "F"]
        self.age_cols = sorted(AGE_MAP.keys())
        self.occ_cols = sorted(OCCUPATION_MAP.keys())

    def _encode_df(self, users_df: pd.DataFrame) -> np.ndarray:
        g_mat = np.column_stack([(users_df["Gender"].values == g).astype(np.float32) for g in self.gender_cols])
        a_mat = np.column_stack([(users_df["Age"].values == a).astype(np.float32) for a in self.age_cols])
        o_mat = np.column_stack([(users_df["Occupation"].values == o).astype(np.float32) for o in self.occ_cols])
        # Bobot fitur: Usia & Pekerjaan paling informatif untuk selera film, Gender melengkapi
        return np.hstack([g_mat * 0.8, a_mat * 1.4, o_mat * 1.2]).astype(np.float32)

    def fit(self, users_df: pd.DataFrame, user2idx: dict, X_train):
        ordered = users_df.copy()
        ordered["u_idx"] = ordered["UserID"].map(user2idx)
        ordered = ordered.dropna(subset=["u_idx"]).sort_values("u_idx").reset_index(drop=True)
        self.U_feat = self._encode_df(ordered)
        self.U_norms = np.linalg.norm(self.U_feat, axis=1)
        self.X_ref = X_train.tocsr().astype(np.float32)
        return self

    def infer_initial_user_vector(self, gender: str, age_code: int, occ_code: int, top_seed_items: int = 15) -> np.ndarray:
        """
        Menghasilkan vektor interaksi awal x_u_init (1D, ukuran |I|) untuk user baru (0 klik)
        berdasarkan kesamaan demografi terhadap penonton MovieLens 1M.
        """
        q_df = pd.DataFrame([{"Gender": gender, "Age": int(age_code), "Occupation": int(occ_code)}])
        q_vec = self._encode_df(q_df)[0]
        q_norm = float(np.linalg.norm(q_vec))

        sims = (self.U_feat @ q_vec) / (self.U_norms * q_norm + self.delta)
        top_u = np.argsort(-sims)[: self.top_neighbors]
        weights = np.clip(sims[top_u], 0.0, None)
        w_sum = float(weights.sum())
        if w_sum <= 0:
            weights = np.ones_like(weights) / len(weights)
        else:
            weights = weights / w_sum

        # Agregasi preferensi segmen demografi serupa
        soft_profile = np.asarray(weights @ self.X_ref[top_u]).ravel().astype(np.float32)

        # Normalisasi ringan agar skalanya setara dengan riwayat klik nyata (~top_seed_items film)
        if top_seed_items is not None and top_seed_items > 0:
            top_items = np.argsort(-soft_profile)[:top_seed_items]
            sparse_seed = np.zeros_like(soft_profile, dtype=np.float32)
            max_v = float(soft_profile[top_items[0]]) if soft_profile[top_items[0]] > 0 else 1.0
            sparse_seed[top_items] = soft_profile[top_items] / max_v
            return sparse_seed

        return soft_profile

    def evaluate_user_cold_start(self, users_df: pd.DataFrame, user2idx: dict, X_full, Theta: np.ndarray, test_ratio: float = 0.2, seed: int = 42, k: int = 10):
        """
        Evaluasi User Cold-Start: tahan 20% user (dianggap 0 klik), prediksi hanya dari
        Gender + Age + Occupation -> proyeksikan ke MARec Theta -> ukur HR@10 & NDCG@10
        dibandingkan baseline Popularity.
        """
        num_users = X_full.shape[0]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(num_users)
        n_test = int(num_users * test_ratio)
        test_u = np.sort(perm[:n_test])
        train_u = np.sort(perm[n_test:])

        X_tr = X_full[train_u].tocsr().astype(np.float32)
        U_tr = self.U_feat[train_u]
        U_tr_norms = self.U_norms[train_u]

        U_te = self.U_feat[test_u]
        U_te_norms = self.U_norms[test_u]

        # Smoothed cosine similarity antara test user (cold) dan train user
        sims = (U_te @ U_tr.T) / (U_te_norms[:, None] * U_tr_norms[None, :] + self.delta)
        # Ambil top-120 tetangga demografi per test user
        part_idx = np.argpartition(-sims, self.top_neighbors, axis=1)[:, : self.top_neighbors]
        row_idx = np.arange(n_test)[:, None]
        w_top = np.clip(sims[row_idx, part_idx], 0.0, None)
        w_top = w_top / np.maximum(w_top.sum(axis=1, keepdims=True), 1e-8)

        # Bangun profil awal lalu teruskan ke MARec Theta
        X_tr_dense = X_tr.toarray()
        X_init_te = np.einsum("ij,ijk->ik", w_top, X_tr_dense[part_idx]).astype(np.float32)
        scores_demo_marec = X_init_te @ Theta

        # Baseline Popularity (sama untuk semua user baru)
        pop_scores = np.asarray(X_tr.sum(axis=0)).ravel().astype(np.float32)
        pop_top_k = np.argsort(-pop_scores)[:k]

        discounts = 1.0 / np.log2(1.0 + np.arange(1, k + 1))
        hr_marec, ndcg_marec, hr_pop, ndcg_pop = [], [], [], []
        ranked_marec = np.argsort(-scores_demo_marec, axis=1)[:, :k]

        for idx_local, u in enumerate(test_u):
            gt = X_full[u].indices
            if len(gt) == 0:
                continue
            denom = min(k, len(gt))
            idcg = float(np.sum(discounts[:denom]))

            m_hits = np.isin(ranked_marec[idx_local], gt)
            hr_marec.append(float(np.sum(m_hits)) / denom)
            ndcg_marec.append(float(np.sum(discounts[m_hits])) / idcg)

            p_hits = np.isin(pop_top_k, gt)
            hr_pop.append(float(np.sum(p_hits)) / denom)
            ndcg_pop.append(float(np.sum(discounts[p_hits])) / idcg)

        return {
            "Popularity": {"HR@10": float(np.mean(hr_pop)), "NDCG@10": float(np.mean(ndcg_pop))},
            "Dual-MARec (User Demo + Theta)": {"HR@10": float(np.mean(hr_marec)), "NDCG@10": float(np.mean(ndcg_marec))},
        }
