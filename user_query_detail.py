import numpy as np
import pandas as pd
from marec_cold_start import (
    load_movielens_1m,
    create_and_save_paper_cold_split,
    extract_metadata_features,
    smoothed_cosine_similarity,
    compute_combined_similarity,
    compute_dr_diagonal,
    train_marec_closed_form,
)

def trace_single_user_query():
    movies, ratings, users, user2idx, movie2idx = load_movielens_1m()
    num_users = len(user2idx)
    num_items = len(movie2idx)

    (
        X_full,
        X_train,
        X_val_cold,
        X_test_cold,
        warm_items,
        val_cold_items,
        test_cold_items,
        warm_mask,
    ) = create_and_save_paper_cold_split(movies, ratings, num_users, num_items, seed=42, save_csv=False)

    feat_dict = extract_metadata_features(movies, max_tfidf_features=1000)
    F_genres, _ = feat_dict["genres"]
    F_title, _ = feat_dict["title_tfidf"]
    F_year, _ = feat_dict["year"]

    G_genres = smoothed_cosine_similarity(F_genres, delta=5.0)
    G_title = smoothed_cosine_similarity(F_title, delta=5.0)
    G_year = smoothed_cosine_similarity(F_year, delta=5.0)

    mu_1 = [1.0, 0.25, 0.10]
    mu_2 = [2.0, 1.5, 0.5]
    G_2nd = compute_combined_similarity([G_genres, G_title, G_year], mu_1=mu_1, mu_2=mu_2)

    d_vec, p_10, _ = compute_dr_diagonal(X_train, beta=100.0, percentile=10.0, warm_mask=warm_mask)
    Theta_2nd, _, _, _, _ = train_marec_closed_form(X_train, G_2nd, d_vec, alpha=1.0, lambda1=500.0)

    for uid in [1, 10, 25]:
        u_idx = user2idx[uid]
        u_info = users[users["UserID"] == uid].iloc[0]
        warm_clicked_indices = X_train[u_idx].indices
        gt_cold_indices = X_test_cold[u_idx].indices

        print(f"\n==================================================================")
        print(f"TRACE USER QUERY: UserID = {uid} (Gender={u_info['Gender']}, Age={u_info['Age']}, Occ={u_info['Occupation']})")
        print(f"Jumlah histori klik Warm Item (60% Train) = {len(warm_clicked_indices)} film")
        print(f"Jumlah Ground-Truth Cold-Start Test Item (20% Test) = {len(gt_cold_indices)} film")

        print("\nContoh 8 Film Warm yang pernah ditonton User ini (Input Query x_u):")
        for idx in warm_clicked_indices[:8]:
            m = movies.iloc[idx]
            print(f"  - [Warm] MovieID={m['MovieID']:4d} | {m['TitleRaw']:<35} | {m['Genres']}")

        print("\nDaftar Ground-Truth Cold-Start Test Item milik User ini (Disembunyikan saat Training):")
        for idx in gt_cold_indices[:10]:
            m = movies.iloc[idx]
            print(f"  - [GT Cold Test] MovieID={m['MovieID']:4d} | {m['TitleRaw']:<35} | {m['Genres']}")

        scores_u = np.asarray(X_train[u_idx] @ Theta_2nd).flatten()
        cold_scores_u = scores_u[test_cold_items]
        top10_local = np.argsort(-cold_scores_u)[:10]
        top10_global = test_cold_items[top10_local]

        print("\nTop-10 Rekomendasi Cold-Start Test Item dari MARec:")
        discounts = 1.0 / np.log2(1.0 + np.arange(1, 11))
        dcg = 0.0
        hits = 0
        for rank, c_idx in enumerate(top10_global, 1):
            m = movies.iloc[c_idx]
            is_hit = c_idx in gt_cold_indices
            disc = 1.0 / np.log2(1.0 + rank) if is_hit else 0.0
            dcg += disc
            if is_hit:
                hits += 1
            hit_str = f"HIT! (1/log2(1+{rank}) = {disc:.4f})" if is_hit else "Miss"
            contribs = Theta_2nd[warm_clicked_indices, c_idx]
            top_c_order = np.argsort(-contribs)[:2]
            top_warm_str = ", ".join([
                f"{movies.iloc[warm_clicked_indices[tc]]['CleanTitle']} (Theta={contribs[tc]:.2f})"
                for tc in top_c_order
            ])
            print(f"  Rank {rank:2d}: MovieID={m['MovieID']:4d} | {m['TitleRaw']:<35} | {m['Genres']:<28} | Score={scores_u[c_idx]:7.3f} | {hit_str}")
            print(f"           Kontributor Warm Terbesar: {top_warm_str}")

        denom_k = min(10, len(gt_cold_indices))
        hr10 = hits / denom_k if denom_k > 0 else 0.0
        idcg = np.sum(discounts[:denom_k]) if denom_k > 0 else 1.0
        ndcg10 = dcg / idcg
        print(f"\nPerhitungan Evaluasi UserID={uid} (@K=10 pada Cold Test Set):")
        print(f"  - Jumlah Hit = {hits}, min(10, |I_u|) = min(10, {len(gt_cold_indices)}) = {denom_k}")
        print(f"  - HR@10   = {hits} / {denom_k} = {hr10:.4f}")
        print(f"  - DCG@10  = {dcg:.4f}")
        print(f"  - IDCG@10 = {idcg:.4f}")
        print(f"  - NDCG@10 = {dcg:.4f} / {idcg:.4f} = {ndcg10:.4f}")

if __name__ == "__main__":
    trace_single_user_query()
