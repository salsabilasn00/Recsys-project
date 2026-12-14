"""
Komponen Baris Rekomendasi "Populer & Cocok Untukmu" (Warm Catalog Movies)
PIC: Ase (Warm-Start Item Recommendation — MARec Modified SLIM, Eq. 10 & 11)
Menampilkan kartu poster film katalog aktif bergaya platform streaming (MARECFLIX)
beserta drawer detail teknis & evaluasi Leave-One-Out untuk presentasi.
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.poster_generator import render_movie_poster_bytes
from src.warm_backbone import evaluate_warm_leave_one_out


@st.dialog("Detail film populer", width="medium")
def show_warm_movie_dialog(movie_row: dict):
    c1, c2 = st.columns([1, 1.4])
    with c1:
        poster = render_movie_poster_bytes(
            title=movie_row["Judul Film"],
            genres_str=movie_row["Genre"],
            year=movie_row["Tahun"],
            badge_text="POPULER",
            badge_kind="warm",
        )
        st.image(poster, width="stretch", alt=f"Poster film {movie_row['Judul Film']}")
    with c2:
        st.subheader(movie_row["Judul Film"])
        st.markdown(f":orange-badge[Populer • {movie_row['Jumlah Klik Historis']:,} penonton]")
        st.markdown(f"**Tahun rilis:** {movie_row['Tahun']}")
        st.markdown(f"**Genre:** {movie_row['Genre'].replace('|', ' • ')}")
        st.markdown(f"**Skor relevansi MARec (Eq. 10–11):** `{movie_row['Skor Prediksi']:.4f}`")
        st.caption(movie_row.get("Alasan Kolaboratif", "Direkomendasikan dari pola tontonan bersama."))


def render_warm_row(
    x_u: np.ndarray,
    warm_engine,
    movies,
    warm_data: dict,
    top_k: int = 10,
    on_add_watch_callback=None,
):
    st.subheader(":material/local_fire_department: Populer & cocok untukmu")
    st.caption(
        "Film-film favorit di katalog aktif (Warm-Start) yang direkomendasikan menggunakan "
        "**MARec Modified SLIM Closed-Form (Eq. 10 & 11)** dari pola tontonan bersama."
    )

    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()
    rec_df = warm_engine.recommend_warm_items(
        x_u=x_u,
        movies=movies,
        warm_item_clicks=warm_clicks,
        top_k=top_k,
    )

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
                        badge_text=f"TOP #{row_dict['Rank']} POPULER",
                        badge_kind="warm",
                    )
                    st.image(
                        poster_bytes,
                        width="stretch",
                        alt=f"Poster film populer {row_dict['Judul Film']}",
                    )
                    st.markdown(f"**{short_title}** ({row_dict['Tahun']})")
                    st.caption(f":orange-badge[{row_dict['Jumlah Klik Historis']:,} penonton] {short_genre}")
                    st.caption(row_dict["Alasan Kolaboratif"])
                    st.space("stretch")

                    if on_add_watch_callback is not None:
                        if st.button(
                            "Tandai ditonton",
                            key=f"warm_add_{mid}_{row_dict['Rank']}",
                            icon=":material/playlist_add_check:",
                            width="stretch",
                        ):
                            on_add_watch_callback(row_dict["Judul Film"])
                            st.rerun()
                    else:
                        if st.button(
                            "Detail film",
                            key=f"warm_detail_{mid}_{row_dict['Rank']}",
                            icon=":material/info:",
                            width="stretch",
                        ):
                            show_warm_movie_dialog(row_dict)

    # Drawer evaluasi teknis tersembunyi di bawah agar tampilan utama tetap bersih seperti Netflix
    with st.expander(":material/query_stats: Detail teknis model & metrik evaluasi Warm-Start (untuk presentasi)"):
        st.caption(
            f"Backbone: **MARec Modified SLIM Closed-Form (Eq. 10 & 11)** | "
            f"Parameter resmi MovieLens 1M: `w0={warm_engine.w0}`, `w1={warm_engine.w1}`, "
            f"`lambda1={warm_engine.lambda1}`, `gamma1={warm_engine.gamma1}`, `beta=0` (`B=0`)."
        )

        c_left, c_right = st.columns([1.15, 1])

        with c_left:
            st.markdown("**Simulasi Evaluasi Leave-One-Out per Penonton (1 Target + 100 Negatif)**")
            eval_uid = int(
                st.number_input(
                    "Pilih ID Penonton MovieLens untuk inspeksi LOO (1 - 6040)",
                    min_value=1,
                    max_value=6040,
                    value=25,
                    key="warm_loo_eval_uid",
                )
            )
            test_df = warm_data["test_df"]
            u_row = test_df[test_df["UserID"] == eval_uid].iloc[0]
            u_idx = int(u_row["u_idx"])
            gt_i_idx = int(u_row["i_idx"])
            gt_title = movies.iloc[gt_i_idx]["TitleRaw"]
            x_u_warm = warm_data["X_train_warm"][u_idx].toarray().flatten()

            loo_df, target_rank, user_hr, user_ndcg = warm_engine.rank_user_loo_candidates(
                x_u=x_u_warm,
                pos_item_idx=gt_i_idx,
                neg_item_indices=warm_data["neg_samples"][u_idx],
                movies=movies,
                top_k=max(top_k, 10),
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Histori Warm", f"{int(x_u_warm.sum())} film")
            m2.metric("Rank Target", f"#{target_rank} / 101")
            m3.metric(f"HR@{max(top_k, 10)}", f"{user_hr:.4f}")
            m4.metric(f"NDCG@{max(top_k, 10)}", f"{user_ndcg:.4f}")

            st.caption(f"Target klik terakhir (Ground Truth): **{gt_title}**")
            st.dataframe(
                loo_df[["Rank", "Judul Film", "Skor Prediksi", "Status"]],
                hide_index=True,
                width="stretch",
            )

        with c_right:
            st.markdown("**Benchmark Evaluasi Global Warm-Start (MovieLens 1M — 6.040 User)**")
            bench_df = pd.DataFrame([
                {
                    "Metode": "EASE Baseline (Warm Split Repo)",
                    "HR@5": 0.5116,
                    "NDCG@5": 0.3568,
                    "HR@10": 0.6656,
                    "NDCG@10": 0.4067,
                },
                {
                    "Metode": "MARec Modified SLIM Eq. 10–11 (Repo)",
                    "HR@5": 0.5258,
                    "NDCG@5": 0.3645,
                    "HR@10": 0.6959,
                    "NDCG@10": 0.4195,
                },
                {
                    "Metode": "MARec Eq. 10–11 (Paper Tabel 8)",
                    "HR@5": None,
                    "NDCG@5": None,
                    "HR@10": 0.7301,
                    "NDCG@10": 0.4560,
                },
            ])
            st.dataframe(bench_df, hide_index=True, width="stretch")

            if st.button(
                "Jalankan Evaluasi Live Seluruh 6.040 User",
                key="warm_live_eval_btn",
                icon=":material/play_arrow:",
                width="stretch",
            ):
                with st.spinner("Menghitung evaluasi Leave-One-Out untuk seluruh 6.040 user..."):
                    scores_mat = warm_engine.predict_scores_matrix(warm_data["X_train_warm"])
                    live_res = evaluate_warm_leave_one_out(
                        scores_mat,
                        warm_data["test_df"],
                        warm_data["neg_samples"],
                        ks=(5, 10),
                    )
                l1, l2, l3, l4 = st.columns(4)
                l1.metric("Live HR@5", f"{live_res['HR@5']:.4f}")
                l2.metric("Live NDCG@5", f"{live_res['NDCG@5']:.4f}")
                l3.metric("Live HR@10", f"{live_res['HR@10']:.4f}")
                l4.metric("Live NDCG@10", f"{live_res['NDCG@10']:.4f}")
