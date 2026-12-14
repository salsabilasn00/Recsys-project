"""
Komponen Baris Rekomendasi "Baru Rilis Untuk Kamu" (Cold-Start Movies)
Menampilkan kartu poster film bergaya platform streaming (MARECFLIX).
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.alignment import compute_new_item_blended_similarity
from src.cold_backbone import compute_single_user_metrics
from src.poster_generator import render_movie_poster_bytes


@st.dialog("Detail film baru", width="medium")
def show_cold_movie_dialog(movie_row: dict):
    c1, c2 = st.columns([1, 1.4])
    with c1:
        poster = render_movie_poster_bytes(
            title=movie_row["Judul Film"],
            genres_str=movie_row["Genre"],
            year=movie_row["Tahun"],
            badge_text="BARU RILIS",
            badge_kind="new",
        )
        st.image(poster, width="stretch", alt=f"Poster film {movie_row['Judul Film']}")
    with c2:
        st.subheader(movie_row["Judul Film"])
        st.markdown(":red-badge[Baru rilis di katalog • 0 penonton sebelumnya]")
        st.markdown(f"**Tahun rilis:** {movie_row['Tahun']}")
        st.markdown(f"**Genre:** {movie_row['Genre'].replace('|', ' • ')}")
        st.markdown(f"**Skor kecocokan MARec:** `{movie_row['Skor Prediksi']:.2f}`")
        st.caption(movie_row["Alasan Metadata Alignment"])


def render_cold_row(
    x_u: np.ndarray,
    selected_mode: str,
    selected_uid: int,
    cold_engine,
    cold_split: dict,
    embeddings: dict,
    G_blended: np.ndarray,
    top_k: int = 10,
    injected_movie: dict = None,
):
    st.subheader(":material/auto_awesome: Baru rilis untuk kamu")
    st.caption(
        "Film-film yang baru masuk ke katalog (belum pernah ditonton siapa pun), "
        "dipilihkan khusus dari kesamaan genre, tema judul, dan era film yang kamu sukai."
    )

    movies = cold_split["movies"]
    test_cold_items = cold_split["test_cold_items"]

    # Jika pengguna baru saja merilis film custom lewat tombol Studio, tampilkan highlight kartu rilis barunya
    if injected_movie is not None:
        g_new = compute_new_item_blended_similarity(
            clean_title=injected_movie["title"],
            genre_list=injected_movie["genres"],
            year_int=injected_movie["year"],
            embeddings=embeddings,
            delta=5.0,
        )
        new_score, theta_col_new = cold_engine.score_injected_cold_movie(x_u, g_new)
        existing_cold_scores = cold_engine.predict_for_user_vector(x_u, use_alignment=True)[test_cold_items]
        new_rank = int(np.sum(existing_cold_scores > new_score)) + 1
        total_pool = len(test_cold_items) + 1

        watched_idx = np.where(x_u > 0)[0]
        best_match_title = "-"
        if len(watched_idx) > 0:
            best_w = watched_idx[int(np.argmax(theta_col_new[watched_idx]))]
            best_match_title = movies.iloc[best_w]["TitleRaw"]

        with st.container(border=True):
            ic1, ic2 = st.columns([1, 4])
            with ic1:
                p_bytes = render_movie_poster_bytes(
                    title=injected_movie["title"],
                    genres_str="|".join(injected_movie["genres"]),
                    year=str(injected_movie["year"]),
                    badge_text="RILIS BARU LIVE",
                    badge_kind="new",
                )
                st.image(p_bytes, width="stretch", alt=f"Poster film rilis baru {injected_movie['title']}")
            with ic2:
                st.markdown(":red-badge[Baru ditambahkan ke katalog • 0 penonton]")
                st.subheader(f"{injected_movie['title']} ({injected_movie['year']})")
                st.markdown(f"**Genre:** {' • '.join(injected_movie['genres'])}")
                st.markdown(
                    f"Langsung menempati **Peringkat #{new_rank}** dari **{total_pool} film baru** untuk seleramu "
                    f"(skor kecocokan: `{new_score:.2f}`), terutama karena kamu menyukai **{best_match_title}**."
                )

    rec_df = cold_engine.recommend_cold_items(
        x_u=x_u,
        movies=movies,
        cold_item_indices=test_cold_items,
        G=G_blended,
        top_k=top_k,
        use_alignment=True,
    )

    # Render deretan kartu poster ala Netflix dalam grid 5 kolom
    rows_list = list(rec_df.iterrows())
    for row_start in range(0, len(rows_list), 5):
        cols = st.columns(5)
        for col, (_, row) in zip(cols, rows_list[row_start : row_start + 5]):
            row_dict = row.to_dict()
            mid = int(row_dict["MovieID"])
            clean_title = str(row_dict["Judul Film"]).split("(")[0].strip()
            short_title = clean_title if len(clean_title) <= 26 else clean_title[:24] + "…"
            short_genre = " • ".join(str(row_dict["Genre"]).split("|")[:2])

            with col:
                with st.container(border=True, height="stretch"):
                    poster_bytes = render_movie_poster_bytes(
                        title=row_dict["Judul Film"],
                        genres_str=row_dict["Genre"],
                        year=row_dict["Tahun"],
                        badge_text=f"TOP #{row_dict['Rank']} BARU",
                        badge_kind="new",
                    )
                    st.image(
                        poster_bytes,
                        width="stretch",
                        alt=f"Poster film baru {row_dict['Judul Film']}",
                    )
                    st.markdown(f"**{short_title}** ({row_dict['Tahun']})")
                    st.caption(f":red-badge[Baru rilis] {short_genre}")
                    st.caption(row_dict["Alasan Metadata Alignment"])
                    st.space("stretch")
                    if st.button(
                        "Detail film",
                        key=f"cold_detail_{mid}_{row_dict['Rank']}",
                        icon=":material/info:",
                        width="stretch",
                    ):
                        show_cold_movie_dialog(row_dict)

    # Drawer evaluasi teknis tersembunyi di bawah agar tampilan utama tetap murni seperti Netflix
    with st.expander(":material/query_stats: Detail teknis model & metrik evaluasi Cold-Start (untuk presentasi)"):
        if selected_mode == "Profil penonton MovieLens" and selected_uid is not None:
            u_idx = selected_uid - 1
            gt_indices = set(cold_split["X_test_cold"][u_idx].indices)
            scores_all = cold_engine.predict_for_user_vector(x_u, use_alignment=True)
            ranked_cold_global = test_cold_items[np.argsort(-scores_all[test_cold_items])]
            u_metrics = compute_single_user_metrics(ranked_cold_global, gt_indices, k=top_k)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Kandidat film baru", f"{len(test_cold_items)} film")
            m2.metric(f"Ground truth hits (@{top_k})", f"{u_metrics['hits']} / {u_metrics['num_gt']}")
            m3.metric(f"HR@{top_k}", f"{u_metrics['hr']:.4f}")
            m4.metric(f"NDCG@{top_k}", f"{u_metrics['ndcg']:.4f}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Tanpa Metadata Alignment (CF murni / Pure EASE $\\alpha=0$)**")
            ease_df = cold_engine.recommend_cold_items(
                x_u=x_u,
                movies=movies,
                cold_item_indices=test_cold_items,
                G=G_blended,
                top_k=5,
                use_alignment=False,
            )[["Rank", "Judul Film", "Skor Prediksi"]]
            st.dataframe(
                ease_df,
                hide_index=True,
                alt="Tabel perbandingan Pure EASE tanpa alignment di mana seluruh film baru memiliki skor nol",
            )
        with c_right:
            st.markdown("**Benchmark evaluasi global MovieLens 1M (741 film Cold-Start)**")
            bench_df = pd.DataFrame([
                {"Metode": "Pure EASE (CF Murni)", "HR@10": 0.0663, "NDCG@10": 0.0746},
                {"Metode": "ItemKNN (Content-Based)", "HR@10": 0.1425, "NDCG@10": 0.1400},
                {"Metode": "MARec Closed-Form (Eq. 9)", "HR@10": 0.2401, "NDCG@10": 0.2571},
            ])
            st.dataframe(
                bench_df,
                hide_index=True,
                alt="Tabel perbandingan metrik HR@10 dan NDCG@10 pada Cold Test Set MovieLens 1M",
            )
