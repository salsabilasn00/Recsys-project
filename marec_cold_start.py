import os
import re
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

DATA_DIR = os.path.join("dataset", "ml-1m")
SPLIT_DIR = os.path.join("dataset", "ml-1m", "cold_split")


def load_movielens_1m(data_dir=DATA_DIR):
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
    user2idx = {uid: idx for idx, uid in enumerate(user_ids)}
    movie2idx = {mid: idx for idx, mid in enumerate(movies["MovieID"].values)}

    ratings["u_idx"] = ratings["UserID"].map(user2idx)
    ratings["i_idx"] = ratings["MovieID"].map(movie2idx)
    ratings["Click"] = 1
    movies["i_idx"] = movies["MovieID"].map(movie2idx)

    return movies, ratings, users, user2idx, movie2idx


def create_and_save_paper_cold_split(movies, ratings, num_users, num_items, seed=42, save_csv=True):
    """
    Protokol Cold-Start Item Split sesuai Section 4.1 Paper MARec
    (60% Train Warm Items, 20% Cold Validation Items, 20% Cold Test Items).
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_items)

    n_val = int(0.20 * num_items)    # 741 items (20%)
    n_test = int(0.20 * num_items)   # 741 items (20%)
    n_train = num_items - n_val - n_test  # 2224 items (60%)

    warm_train_items = np.sort(perm[:n_train])
    val_cold_items = np.sort(perm[n_train : n_train + n_val])
    test_cold_items = np.sort(perm[n_train + n_val :])

    split_labels = np.empty(num_items, dtype=object)
    split_labels[warm_train_items] = "train_warm"
    split_labels[val_cold_items] = "val_cold"
    split_labels[test_cold_items] = "test_cold"
    movies["Split"] = split_labels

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
        os.makedirs(SPLIT_DIR, exist_ok=True)
        item_split_map = dict(zip(movies["i_idx"], movies["Split"]))
        ratings_with_split = ratings.copy()
        ratings_with_split["Split"] = ratings_with_split["i_idx"].map(item_split_map)

        train_df = ratings_with_split[ratings_with_split["Split"] == "train_warm"].drop(columns=["Split"])
        val_df = ratings_with_split[ratings_with_split["Split"] == "val_cold"].drop(columns=["Split"])
        test_df = ratings_with_split[ratings_with_split["Split"] == "test_cold"].drop(columns=["Split"])

        train_df.to_csv(os.path.join(SPLIT_DIR, "train_warm_interactions.csv"), index=False)
        val_df.to_csv(os.path.join(SPLIT_DIR, "val_cold_interactions.csv"), index=False)
        test_df.to_csv(os.path.join(SPLIT_DIR, "test_cold_interactions.csv"), index=False)

    return X_full, X_train, X_val_cold, X_test_cold, warm_train_items, val_cold_items, test_cold_items, warm_mask


def extract_metadata_features(movies, max_tfidf_features=1000):
    mlb_genre = MultiLabelBinarizer(sparse_output=False)
    F_genres = mlb_genre.fit_transform(movies["GenreList"]).astype(np.float32)

    tfidf = TfidfVectorizer(
        max_features=max_tfidf_features,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
    )
    F_title = tfidf.fit_transform(movies["CleanTitle"]).toarray().astype(np.float32)

    year_dummies = pd.get_dummies(movies["Year"], dtype=np.float32)
    decade_dummies = pd.get_dummies(movies["Decade"], dtype=np.float32)
    F_year = np.hstack([year_dummies.values, decade_dummies.values]).astype(np.float32)

    return {
        "genres": (F_genres, list(mlb_genre.classes_)),
        "title_tfidf": (F_title, list(tfidf.get_feature_names_out())),
        "year": (F_year, list(year_dummies.columns) + list(decade_dummies.columns)),
    }


def smoothed_cosine_similarity(F_k, delta=5.0):
    """Persamaan (4): G_ij^(k) = (z_i^(k) . z_j^(k)) / (||z_i^(k)|| * ||z_j^(k)|| + delta)"""
    dots = F_k @ F_k.T
    norms = np.linalg.norm(F_k, axis=1, keepdims=True)
    denom = (norms @ norms.T) + delta
    return (dots / denom).astype(np.float32)


def compute_combined_similarity(G_list, mu_1=None, mu_2=None):
    """Persamaan (5): g(f^E(F)) = sum_k mu_k G^(k) + sum_{k<l} mu_kl (G^(k) * G^(l))"""
    N = len(G_list)
    if mu_1 is None:
        mu_1 = [1.0] * N
    G_total = np.zeros_like(G_list[0], dtype=np.float32)
    for k in range(N):
        if mu_1[k] != 0:
            G_total += mu_1[k] * G_list[k]

    if mu_2 is not None:
        pair_idx = 0
        for k in range(N):
            for l in range(k + 1, N):
                w = mu_2[pair_idx]
                if w != 0:
                    G_total += w * (G_list[k] * G_list[l])
                pair_idx += 1
    return G_total


def compute_dr_diagonal(X_train, beta=100.0, percentile=10.0, warm_mask=None):
    """Persamaan (6) & Section 4.3: Matriks diagonal regularisasi popularitas D^R = diag(d_j)"""
    item_clicks = np.asarray(X_train.sum(axis=0)).flatten()
    if warm_mask is not None:
        ref_clicks = item_clicks[warm_mask]
    else:
        ref_clicks = item_clicks[item_clicks > 0]

    p = float(np.percentile(ref_clicks, percentile)) if len(ref_clicks) > 0 else 1.0
    p = max(p, 1.0)
    k = beta / p
    d = np.where(item_clicks <= p, k * (p - item_clicks), 0.0).astype(np.float32)
    return d, p, item_clicks


def train_marec_closed_form(X_train, G, d_vec, alpha=1.0, lambda1=500.0, lambda0=0.0, F_concat=None):
    """
    Persamaan (6), (8), dan (9) — MARec Full Closed-Form Solution:
    f^A(X, f^E(F)) = alpha * X * G * D^R
    P = (X^T X + lambda1 * I + X^T f^A)^{-1}
    Theta_tilde = P (X^T X + X^T f^A)
    Theta = Theta_tilde - P * diag(diag(Theta_tilde) / diag(P))
    """
    num_items = X_train.shape[1]
    XtX = (X_train.T @ X_train).toarray().astype(np.float32)
    Xt_fA = alpha * (XtX @ G) * d_vec[np.newaxis, :]

    A = XtX + Xt_fA
    if lambda0 > 0 and F_concat is not None:
        A = A + lambda0 * (F_concat @ F_concat.T)

    P = np.linalg.inv(A + lambda1 * np.eye(num_items, dtype=np.float32))
    Theta_tilde = np.eye(num_items, dtype=np.float32) - lambda1 * P

    diag_ratio = np.diag(Theta_tilde) / np.diag(P)
    Theta = Theta_tilde - P * diag_ratio[np.newaxis, :]
    np.fill_diagonal(Theta, 0.0)

    return Theta, XtX, Xt_fA, P, Theta_tilde


def evaluate_cold_start(scores_matrix, X_eval_cold, eval_item_indices, ks=(10, 25)):
    """Persamaan (12) hr@k dan Persamaan (13) ndcg@k"""
    cold_scores = scores_matrix[:, eval_item_indices]
    X_eval_sub = X_eval_cold[:, eval_item_indices].tocsr()
    ranked_item_order = np.argsort(-cold_scores, axis=1)

    results = {}
    for k in ks:
        hr_list = []
        ndcg_list = []
        discounts = 1.0 / np.log2(1.0 + np.arange(1, k + 1))

        for u in range(X_eval_sub.shape[0]):
            gt_items = X_eval_sub[u].indices
            num_gt = len(gt_items)
            if num_gt == 0:
                continue

            top_k_items = ranked_item_order[u, :k]
            hits_mask = np.isin(top_k_items, gt_items)
            num_hits = np.sum(hits_mask)

            hr_u = num_hits / min(k, num_gt)
            hr_list.append(hr_u)

            dcg_u = np.sum(discounts[hits_mask])
            idcg_u = np.sum(discounts[: min(k, num_gt)])
            ndcg_u = dcg_u / idcg_u if idcg_u > 0 else 0.0
            ndcg_list.append(ndcg_u)

        results[f"hr@{k}"] = float(np.mean(hr_list))
        results[f"ndcg@{k}"] = float(np.mean(ndcg_list))
        results["num_eval_users"] = len(hr_list)
    return results


if __name__ == "__main__":
    t0 = time.time()
    movies, ratings, users, user2idx, movie2idx = load_movielens_1m()
    num_users, num_items = len(user2idx), len(movie2idx)

    (
        X_full,
        X_train,
        X_val_cold,
        X_test_cold,
        warm_items,
        val_cold_items,
        test_cold_items,
        warm_mask,
    ) = create_and_save_paper_cold_split(movies, ratings, num_users, num_items, seed=42, save_csv=True)

    d_vec, p_10, item_clicks = compute_dr_diagonal(X_train, beta=100.0, percentile=10.0, warm_mask=warm_mask)

    movies_export = movies[["MovieID", "i_idx", "TitleRaw", "CleanTitle", "Year", "Decade", "Genres", "Split"]].copy()
    movies_export["TotalClicks_Original"] = np.asarray(X_full.sum(axis=0)).flatten().astype(int)
    movies_export["TrainClicks_r_j"] = item_clicks.astype(int)
    movies_export["DR_Weight_d_j"] = np.round(d_vec, 4)
    movies_export.to_csv(os.path.join(SPLIT_DIR, "items_split_info.csv"), index=False)

    print("=== COLD-START SPLIT (60% TRAIN WARM / 20% VAL COLD / 20% TEST COLD) ===")
    print(f"Total Users            : {num_users}")
    print(f"Total Active Items     : {num_items}")
    print(f"1. Train Warm Items    : {len(warm_items)} items (60.0%) | Train Clicks = {int(X_train.sum()):,}")
    print(f"2. Val Cold Items      : {len(val_cold_items)} items (20.0%) | Val Clicks   = {int(X_val_cold.sum()):,} (Train Clicks = {int(X_train[:, val_cold_items].sum())})")
    print(f"3. Test Cold Items     : {len(test_cold_items)} items (20.0%) | Test Clicks  = {int(X_test_cold.sum()):,} (Train Clicks = {int(X_train[:, test_cold_items].sum())})")
    print(f"10th Percentile (p)    : {p_10:.1f} clicks | Cold Item D^R weight d_j = {d_vec[test_cold_items[0]]:.1f}")
    print(f"Saved CSV files to     : {os.path.abspath(SPLIT_DIR)}")

    # Ekstraksi Fitur Metadata Item F^(1), F^(2), F^(3)
    feat_dict = extract_metadata_features(movies, max_tfidf_features=1000)
    F_genres, _ = feat_dict["genres"]
    F_title, _ = feat_dict["title_tfidf"]
    F_year, _ = feat_dict["year"]

    # Persamaan (4): Smoothed Cosine Similarity per atribut
    G_genres = smoothed_cosine_similarity(F_genres, delta=5.0)
    G_title = smoothed_cosine_similarity(F_title, delta=5.0)
    G_year = smoothed_cosine_similarity(F_year, delta=5.0)

    # Persamaan (5): Kombinasi Kemiripan Metadata G = g(f^E(F))
    mu_1 = [1.0, 0.25, 0.10]
    mu_2 = [2.0, 1.5, 0.5]
    G_marec = compute_combined_similarity([G_genres, G_title, G_year], mu_1=mu_1, mu_2=mu_2)

    # Persamaan (9): Training MARec Full Closed-Form
    Theta_marec, XtX, Xt_fA, P, Theta_tilde = train_marec_closed_form(
        X_train, G_marec, d_vec, alpha=1.0, lambda1=500.0
    )
    scores_marec = X_train @ Theta_marec

    # Evaluasi Persamaan (12) & (13) pada Validation Cold Set dan Test Cold Set
    val_res = evaluate_cold_start(scores_marec, X_val_cold, val_cold_items)
    test_res = evaluate_cold_start(scores_marec, X_test_cold, test_cold_items)

    eval_df = pd.DataFrame([
        {"Evaluation_Split": "Cold Validation Set (20% = 741 Items)", "Method": "MARec Full Closed-Form (Eq. 9)", **val_res},
        {"Evaluation_Split": "Cold Test Set (20% = 741 Items)",       "Method": "MARec Full Closed-Form (Eq. 9)", **test_res},
    ])
    print("\n=== HASIL EVALUASI MARec FULL CLOSED-FORM (EQ. 9) PADA MOVIELENS 1M ===")
    print(eval_df[["Evaluation_Split", "Method", "hr@10", "ndcg@10", "hr@25", "ndcg@25"]].to_string(index=False))

    eval_df.to_csv(os.path.join(SPLIT_DIR, "evaluation_results_cold_test.csv"), index=False)

    rec_rows = []
    for uid in range(1, 101):
        u_idx = user2idx[uid]
        gt_cold_global = X_test_cold[u_idx].indices
        cold_scores_u = scores_marec[u_idx, test_cold_items]
        top10_local = np.argsort(-cold_scores_u)[:10]
        top10_global = test_cold_items[top10_local]
        for rank_idx, c_idx in enumerate(top10_global, 1):
            m = movies.iloc[c_idx]
            rec_rows.append({
                "UserID": uid,
                "Rank": rank_idx,
                "MovieID": int(m["MovieID"]),
                "Title": m["TitleRaw"],
                "Genres": m["Genres"],
                "PredictedScore": round(float(scores_marec[u_idx, c_idx]), 4),
                "IsGroundTruthHit": int(c_idx in gt_cold_global),
            })
    pd.DataFrame(rec_rows).to_csv(os.path.join(SPLIT_DIR, "sample_top10_recommendations_cold_test.csv"), index=False)
    print(f"Total runtime: {time.time() - t0:.2f}s")
