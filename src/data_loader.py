"""
[SHARED MODULE] Data Loader & Official Split Generator (Cold Split & Warm Split)
Referensi: Monteil et al. (2024), "MARec: Metadata Alignment for cold-start Recommendation", Section 4.1.

- Cold Split (Bagian Cold-Start):
  Membagi 3.706 item aktif secara acak (seed=42) menjadi:
  * 60% Train Warm Items (2.224 item)
  * 20% Cold Validation Items (741 item, 0 klik di training)
  * 20% Cold Test Items (741 item, 0 klik di training)

- Warm Split (Bagian Warm-Start - Ase):
  Menggunakan protokol Leave-One-Out (LOO) pada MovieLens 1M (Tabel 2, Section 4.1):
  * Seluruh user memiliki >= 20 interaksi.
  * Diurutkan berdasarkan Timestamp per user:
    - Klik terakhir -> test_warm_loo.csv (6.040 interaksi)
    - Klik kedua terakhir -> val_warm_loo.csv (6.040 interaksi)
    - Seluruh klik sebelumnya -> train_warm_loo.csv (988.129 interaksi)
  * Disertai 100 random negative samples per user (warm_negatives_100.csv) untuk evaluasi HR@10 & NDCG@10.
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = os.path.join("dataset", "ml-1m")
COLD_SPLIT_DIR = os.path.join(DATA_DIR, "cold_split")
WARM_SPLIT_DIR = os.path.join(DATA_DIR, "warm_split")


def load_movielens_1m(data_dir: str = DATA_DIR):
    """Membaca dataset mentah MovieLens 1M (6.040 user, 3.706 item aktif, 1.000.209 interaksi)."""
    movies_path = os.path.join(data_dir, "movies.dat")
    ratings_path = os.path.join(data_dir, "ratings.dat")
    users_path = os.path.join(data_dir, "users.dat")

    movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        names=["MovieID", "TitleRaw", "Genres"],
        encoding="latin-1",
    )
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        users_path,
        sep="::",
        engine="python",
        names=["UserID", "Gender", "Age", "Occupation", "ZipCode"],
        encoding="latin-1",
    )

    # Filter hanya item aktif yang memiliki interaksi (3.706 item, sesuai Tabel 2 Paper MARec)
    active_movie_ids = np.sort(ratings["MovieID"].unique())
    movies = movies[movies["MovieID"].isin(active_movie_ids)].copy()
    movies = movies.sort_values("MovieID").reset_index(drop=True)

    def parse_title_year(raw):
        match = re.search(r"^(.*?)\s*\((\d{4})\)\s*$", str(raw))
        if match:
            return match.group(1).strip(), int(match.group(2))
        return str(raw).strip(), 1990

    parsed = movies["TitleRaw"].apply(parse_title_year)
    movies["CleanTitle"] = [p[0] for p in parsed]
    movies["Year"] = [str(p[1]) for p in parsed]
    movies["Decade"] = [f"{(p[1] // 10) * 10}s" for p in parsed]
    movies["GenreList"] = movies["Genres"].apply(lambda g: str(g).split("|"))

    user_ids = np.sort(ratings["UserID"].unique())
    user2idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
    movie2idx = {int(mid): idx for idx, mid in enumerate(movies["MovieID"].values)}

    ratings["u_idx"] = ratings["UserID"].map(user2idx)
    ratings["i_idx"] = ratings["MovieID"].map(movie2idx)
    ratings["Click"] = 1
    movies["i_idx"] = movies["MovieID"].map(movie2idx)

    return movies, ratings, users, user2idx, movie2idx


def build_cold_split(movies: pd.DataFrame, ratings: pd.DataFrame, seed: int = 42, save_csv: bool = False):
    """Membangun matriks Cold-Start Item Split (60% Train Warm / 20% Val Cold / 20% Test Cold)."""
    num_users = ratings["u_idx"].nunique()
    num_items = len(movies)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_items)

    n_val = int(0.20 * num_items)
    n_test = int(0.20 * num_items)
    n_train = num_items - n_val - n_test

    warm_train_items = np.sort(perm[:n_train])
    val_cold_items = np.sort(perm[n_train : n_train + n_val])
    test_cold_items = np.sort(perm[n_train + n_val :])

    split_labels = np.empty(num_items, dtype=object)
    split_labels[warm_train_items] = "train_warm"
    split_labels[val_cold_items] = "val_cold"
    split_labels[test_cold_items] = "test_cold"

    movies_out = movies.copy()
    movies_out["ColdSplitRole"] = split_labels

    rows = ratings["u_idx"].values
    cols = ratings["i_idx"].values
    vals = np.ones(len(ratings), dtype=np.float32)
    X_full = sparse.csr_matrix((vals, (rows, cols)), shape=(num_users, num_items), dtype=np.float32)

    warm_mask = split_labels == "train_warm"
    val_mask = split_labels == "val_cold"
    test_mask = split_labels == "test_cold"

    X_train_lil = X_full.tolil()
    X_train_lil[:, ~warm_mask] = 0
    X_train = X_train_lil.tocsr()

    X_val_lil = X_full.tolil()
    X_val_lil[:, ~val_mask] = 0
    X_val_cold = X_val_lil.tocsr()

    X_test_lil = X_full.tolil()
    X_test_lil[:, ~test_mask] = 0
    X_test_cold = X_test_lil.tocsr()

    if save_csv:
        os.makedirs(COLD_SPLIT_DIR, exist_ok=True)
        item_split_map = dict(zip(movies_out["i_idx"], movies_out["ColdSplitRole"]))
        r_split = ratings.copy()
        r_split["Split"] = r_split["i_idx"].map(item_split_map)
        r_split[r_split["Split"] == "train_warm"].drop(columns=["Split"]).to_csv(
            os.path.join(COLD_SPLIT_DIR, "train_warm_interactions.csv"), index=False
        )
        r_split[r_split["Split"] == "val_cold"].drop(columns=["Split"]).to_csv(
            os.path.join(COLD_SPLIT_DIR, "val_cold_interactions.csv"), index=False
        )
        r_split[r_split["Split"] == "test_cold"].drop(columns=["Split"]).to_csv(
            os.path.join(COLD_SPLIT_DIR, "test_cold_interactions.csv"), index=False
        )

    return {
        "movies": movies_out,
        "X_full": X_full,
        "X_train": X_train,
        "X_val_cold": X_val_cold,
        "X_test_cold": X_test_cold,
        "warm_train_items": warm_train_items,
        "val_cold_items": val_cold_items,
        "test_cold_items": test_cold_items,
        "warm_mask": warm_mask,
    }


def build_warm_split(movies: pd.DataFrame, ratings: pd.DataFrame, seed: int = 42, save_csv: bool = False):
    """
    Membangun matriks Warm-Start Leave-One-Out (LOO) Split sesuai Section 4.1 Paper MARec:
    - Mengurutkan interaksi tiap user berdasarkan (Timestamp, MovieID).
    - Klik terakhir -> Test Set (1 item positif per user)
    - Klik kedua terakhir -> Validation Set (1 item positif per user)
    - Sisanya -> Training Set (seluruh item aktif berstatus Warm)
    - Menarik 100 sampel negatif acak per user untuk protokol evaluasi Leave-One-Out.
    """
    num_users = ratings["u_idx"].nunique()
    num_items = len(movies)

    sorted_r = ratings.sort_values(["u_idx", "Timestamp", "i_idx"]).reset_index(drop=True)
    sorted_r["rev_order"] = sorted_r.groupby("u_idx").cumcount(ascending=False)

    test_df = sorted_r[sorted_r["rev_order"] == 0].drop(columns=["rev_order"]).reset_index(drop=True)
    val_df = sorted_r[sorted_r["rev_order"] == 1].drop(columns=["rev_order"]).reset_index(drop=True)
    train_df = sorted_r[sorted_r["rev_order"] >= 2].drop(columns=["rev_order"]).reset_index(drop=True)

    X_train_warm = sparse.csr_matrix(
        (np.ones(len(train_df), dtype=np.float32), (train_df["u_idx"].values, train_df["i_idx"].values)),
        shape=(num_users, num_items),
        dtype=np.float32,
    )
    X_full = sparse.csr_matrix(
        (np.ones(len(ratings), dtype=np.float32), (ratings["u_idx"].values, ratings["i_idx"].values)),
        shape=(num_users, num_items),
        dtype=np.float32,
    )

    rng = np.random.default_rng(seed)
    all_items = np.arange(num_items)
    neg_samples = np.zeros((num_users, 100), dtype=np.int32)

    for u in range(num_users):
        seen = X_full[u].indices
        unseen = np.setdiff1d(all_items, seen, assume_unique=True)
        neg_samples[u] = rng.choice(unseen, size=100, replace=False)

    if save_csv:
        os.makedirs(WARM_SPLIT_DIR, exist_ok=True)
        train_df.to_csv(os.path.join(WARM_SPLIT_DIR, "train_warm_loo.csv"), index=False)
        val_df.to_csv(os.path.join(WARM_SPLIT_DIR, "val_warm_loo.csv"), index=False)
        test_df.to_csv(os.path.join(WARM_SPLIT_DIR, "test_warm_loo.csv"), index=False)

        neg_rows = []
        idx2user = {v: k for k, v in zip(test_df["UserID"], test_df["u_idx"])}
        for u in range(num_users):
            neg_rows.append({
                "UserID": idx2user.get(u, u + 1),
                "u_idx": u,
                "Negative_i_idx_100": "|".join(map(str, neg_samples[u])),
            })
        pd.DataFrame(neg_rows).to_csv(os.path.join(WARM_SPLIT_DIR, "warm_negatives_100.csv"), index=False)

    return {
        "X_train_warm": X_train_warm,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "neg_samples": neg_samples,
    }


if __name__ == "__main__":
    print("Memuat MovieLens 1M dan menyiapkan kedua split (Cold Split & Warm Split)...")
    movies_df, ratings_df, _, _, _ = load_movielens_1m()
    cold_data = build_cold_split(movies_df, ratings_df, seed=42, save_csv=True)
    warm_data = build_warm_split(movies_df, ratings_df, seed=42, save_csv=True)

    print(f"[COLD SPLIT] Train klik: {int(cold_data['X_train'].sum()):,} | "
          f"Warm items: {len(cold_data['warm_train_items'])} | "
          f"Val Cold items: {len(cold_data['val_cold_items'])} | "
          f"Test Cold items: {len(cold_data['test_cold_items'])}")
    print(f"[WARM SPLIT] Train klik: {len(warm_data['train_df']):,} | "
          f"Val LOO klik: {len(warm_data['val_df']):,} | "
          f"Test LOO klik: {len(warm_data['test_df']):,} | "
          f"Active items di Train: {int((warm_data['X_train_warm'].sum(axis=0) > 0).sum())}/{len(movies_df)}")
    print("Selesai! File CSV tersimpan di dataset/ml-1m/cold_split/ dan dataset/ml-1m/warm_split/")
