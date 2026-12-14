"""
Komponen Feed Utama Terpadu MARECFLIX ("Pilihan untuk kamu")
Menggabungkan MARec Modified SLIM (Eq. 10 & 11) untuk film katalog aktif
dan MARec Metadata Alignment (Eq. 9) untuk film baru rilis (0 penonton)
dengan tata letak editorial sinema: Spotlight #1 + Grid 4 Kolom.
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.alignment import compute_new_item_blended_similarity
from src.poster_generator import (
    _normalize_movielens_title,
    fetch_movie_synopsis,
    render_movie_poster_bytes,
)
from src.warm_backbone import evaluate_warm_leave_one_out


@st.dialog("Detail film", width="large")
def show_movie_detail_dialog(movie_row: dict, on_add_watch_callback=None):
    is_warm = movie_row["Tipe"] == "Warm-Start"
    is_live = "Live" in movie_row["Tipe"]
    norm_title = _normalize_movielens_title(movie_row["Judul Film"])
    year = str(movie_row["Tahun"])
    decade = f"{(int(year) // 10) * 10}s" if year.isdigit() else "-"
    genres_clean = " / ".join(str(movie_row["Genre"]).split("|"))
    poster_tag = "Tayang perdana" if is_live else ("" if is_warm else "Baru rilis")

    c1, c2 = st.columns([0.85, 1.85], gap="medium")
    with c1:
        poster = render_movie_poster_bytes(
            title=movie_row["Judul Film"],
            genres_str=movie_row["Genre"],
            year=year,
            badge_text=poster_tag,
            badge_kind="new" if not is_warm else "warm",
        )
        st.image(poster, width="stretch", alt=f"Poster film {norm_title}")

    with c2:
        if is_warm:
            header_meta = f"<div class='mf-kicker'>{movie_row['MatchPct']}% cocok · {movie_row['Jumlah Klik Historis']:,} penonton</div>"
        elif is_live:
            header_meta = f"<div><span class='mf-new-flag'>TAYANG PERDANA</span><span class='mf-kicker'>{movie_row['MatchPct']}% cocok · 0 penonton</span></div>"
        else:
            header_meta = f"<div><span class='mf-new-flag'>BARU RILIS</span><span class='mf-kicker'>{movie_row['MatchPct']}% cocok · 0 penonton</span></div>"

        synopsis = "" if is_live else fetch_movie_synopsis(movie_row["Judul Film"], year)
        if not synopsis:
            synopsis = f"Film bergenre {genres_clean.lower()} rilisan tahun {year}."

        katalog_val = "Rilis baru" if is_live else f"#{movie_row['MovieID']}"
        related = movie_row.get("RelatedWatched", [])
        chips_html = (
            "<div class='mf-watched-chips'>"
            + "".join(f"<span class='mf-chip'>{t}</span>" for t in related)
            + "</div>"
            if related
            else ""
        )

        st.markdown(
            f"{header_meta}"
            f"<h2 class='mf-spotlight-title' style='margin-top:0.25rem'>{norm_title} <span class='mf-year'>({year})</span></h2>"
            f"<p class='mf-meta-line'>{genres_clean}</p>"
            f"<p class='mf-detail-synopsis'>{synopsis}</p>"
            f"<div class='mf-detail-grid'>"
            f"<div class='mf-detail-cell'><div class='mf-detail-label'>Tahun / Era</div><div class='mf-detail-value'>{year} ({decade})</div></div>"
            f"<div class='mf-detail-cell'><div class='mf-detail-label'>Penonton</div><div class='mf-detail-value'>{movie_row['Jumlah Klik Historis']:,}</div></div>"
            f"<div class='mf-detail-cell'><div class='mf-detail-label'>Skor / Rank</div><div class='mf-detail-value'>{movie_row['Skor Prediksi']:.2f} (#{movie_row['Rank']})</div></div>"
            f"<div class='mf-detail-cell'><div class='mf-detail-label'>Katalog</div><div class='mf-detail-value'>{katalog_val}</div></div>"
            f"</div>"
            f"<div class='mf-detail-reason-box'>"
            f"<div class='mf-detail-label'>Alasan rekomendasi</div>"
            f"<div style='color:#F2EFE9;font-size:0.86rem;font-weight:500'>{movie_row['Alasan']}</div>"
            f"{chips_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if is_warm and on_add_watch_callback is not None:
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            if st.button(
                "Tandai sudah ditonton",
                key=f"dlg_add_{movie_row['MovieID']}",
                type="primary",
                width="stretch",
            ):
                on_add_watch_callback(movie_row["Judul Film"])
                st.rerun()


def _rank_calibrated_scores(raw_scores: np.ndarray, valid_mask: np.ndarray, top_n: int) -> list[tuple[int, float, float]]:
    """Kalibrasi skor tiap pool ke skala kecocokan [0.76, 0.99] agar film populer & baru rilis bersaing seimbang."""
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return []
    vals = raw_scores[valid_idx]
    order = np.argsort(-vals)[:top_n]
    top_idx = valid_idx[order]
    top_vals = vals[order]

    v_max = float(top_vals[0])
    v_min = float(top_vals[-1])
    results = []
    for pos, (idx, val) in enumerate(zip(top_idx, top_vals)):
        rel = (float(val) - v_min) / (v_max - v_min) if v_max > v_min else 1.0 - pos * 0.04
        rank_part = 1.0 - (pos / max(top_n, 1))
        cal = 0.76 + 0.23 * (0.65 * rank_part + 0.35 * rel)
        results.append((int(idx), float(val), float(cal)))
    return results


def build_unified_recommendations(
    x_u: np.ndarray,
    warm_engine,
    cold_engine,
    cold_split: dict,
    warm_data: dict,
    embeddings: dict,
    G_blended: np.ndarray,
    top_k: int = 9,
    injected_movie: dict = None,
) -> pd.DataFrame:
    """Menggabungkan rekomendasi katalog aktif (Eq. 10-11) dan film baru rilis (Eq. 9) dalam satu urutan."""
    movies = cold_split["movies"]
    warm_mask = cold_split["warm_mask"].copy()
    test_cold_items = cold_split["test_cold_items"]
    cold_mask = np.zeros(len(movies), dtype=bool)
    cold_mask[test_cold_items] = True

    watched_mask = x_u > 0
    watched_indices = np.where(watched_mask)[0]
    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()

    n_each = max(top_k // 2 + 1, 5)

    warm_raw = warm_engine.predict_for_user_vector(x_u)
    warm_valid = warm_mask & (~watched_mask)
    warm_top = _rank_calibrated_scores(warm_raw, warm_valid, top_n=n_each)

    cold_raw = cold_engine.predict_for_user_vector(x_u, use_alignment=True)
    cold_top = _rank_calibrated_scores(cold_raw, cold_mask, top_n=n_each)

    candidates = []

    for idx, raw_val, cal in warm_top:
        m = movies.iloc[idx]
        reason = "Banyak ditonton bersama riwayatmu"
        related_watched = []
        if len(watched_indices) > 0:
            contribs = warm_engine.Theta_warm[watched_indices, idx]
            top_src_order = np.argsort(-contribs)[:3]
            for pos in top_src_order:
                src_m = movies.iloc[watched_indices[int(pos)]]
                related_watched.append(f"{_normalize_movielens_title(src_m['TitleRaw'])} ({src_m['Year']})")
            reason = f"Karena kamu menonton {related_watched[0]}"
        candidates.append({
            "Tipe": "Warm-Start",
            "Model": "MARec Modified SLIM (Eq. 10-11)",
            "MovieID": int(m["MovieID"]),
            "Judul Film": m["TitleRaw"],
            "Genre": m["Genres"],
            "Tahun": m["Year"],
            "Jumlah Klik Historis": int(warm_clicks[idx]),
            "Skor Prediksi": round(raw_val, 4),
            "MatchPct": int(round(cal * 100)),
            "UnifiedScore": cal + 0.005,
            "Alasan": reason,
            "Alasan Kolaboratif": reason,
            "RelatedWatched": related_watched,
        })

    for idx, raw_val, cal in cold_top:
        m = movies.iloc[idx]
        reason = "Selaras dengan genre pilihanmu"
        related_watched = []
        if len(watched_indices) > 0:
            sims = G_blended[watched_indices, idx]
            top_src_order = np.argsort(-sims)[:3]
            for pos in top_src_order:
                src_m = movies.iloc[watched_indices[int(pos)]]
                related_watched.append(f"{_normalize_movielens_title(src_m['TitleRaw'])} ({src_m['Year']})")
            reason = f"Mirip dengan {related_watched[0]}"
        candidates.append({
            "Tipe": "Cold-Start",
            "Model": "MARec Metadata Alignment (Eq. 9)",
            "MovieID": int(m["MovieID"]),
            "Judul Film": m["TitleRaw"],
            "Genre": m["Genres"],
            "Tahun": m["Year"],
            "Jumlah Klik Historis": 0,
            "Skor Prediksi": round(raw_val, 4),
            "MatchPct": int(round(cal * 100)),
            "UnifiedScore": cal,
            "Alasan": reason,
            "Alasan Metadata Alignment": reason,
            "RelatedWatched": related_watched,
        })

    if injected_movie is not None:
        g_new = compute_new_item_blended_similarity(
            clean_title=injected_movie["title"],
            genre_list=injected_movie["genres"],
            year_int=injected_movie["year"],
            embeddings=embeddings,
            delta=5.0,
        )
        new_score, theta_col_new = cold_engine.score_injected_cold_movie(x_u, g_new)
        cold_vals = cold_raw[cold_mask]
        pct_better = float(np.mean(cold_vals < new_score))
        new_cal = float(np.clip(0.80 + 0.19 * pct_better, 0.80, 0.995))

        best_match = "selera tontonanmu"
        if len(watched_indices) > 0:
            best_w = watched_indices[int(np.argmax(theta_col_new[watched_indices]))]
            best_match = f"{movies.iloc[best_w]['CleanTitle']} ({movies.iloc[best_w]['Year']})"

        candidates.append({
            "Tipe": "Cold-Start (Live)",
            "Model": "MARec Metadata Alignment (Eq. 9)",
            "MovieID": 99999,
            "Judul Film": f"{injected_movie['title']} ({injected_movie['year']})",
            "Genre": "|".join(injected_movie["genres"]),
            "Tahun": str(injected_movie["year"]),
            "Jumlah Klik Historis": 0,
            "Skor Prediksi": round(float(new_score), 4),
            "MatchPct": min(99, int(round(new_cal * 100))),
            "UnifiedScore": new_cal + 0.01,
            "Alasan": f"Tayang perdana, mirip dengan {best_match}",
            "Alasan Metadata Alignment": f"Tayang perdana, mirip dengan {best_match}",
        })

    df = pd.DataFrame(candidates).sort_values("UnifiedScore", ascending=False).head(top_k).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df


def render_unified_row(
    x_u: np.ndarray,
    warm_engine,
    cold_engine,
    cold_split: dict,
    warm_data: dict,
    embeddings: dict,
    G_blended: np.ndarray,
    top_k: int = 9,
    selected_mode: str = "Pilih tontonan sendiri",
    selected_uid: int = None,
    injected_movie: dict = None,
    on_add_watch_callback=None,
):
    movies = cold_split["movies"]
    unified_df = build_unified_recommendations(
        x_u=x_u,
        warm_engine=warm_engine,
        cold_engine=cold_engine,
        cold_split=cold_split,
        warm_data=warm_data,
        embeddings=embeddings,
        G_blended=G_blended,
        top_k=top_k,
        injected_movie=injected_movie,
    )

    if unified_df.empty:
        st.info("Belum ada film yang bisa direkomendasikan dari riwayat saat ini. Tambahkan film lain untuk memulai.")
        return

    # Bagian 1: Spotlight #1 (komposisi editorial asimetris agar ritme halaman tidak monoton)
    lead = unified_df.iloc[0].to_dict()
    lead_is_warm = lead["Tipe"] == "Warm-Start"
    lead_is_live = "Live" in lead["Tipe"]
    lead_title = str(lead["Judul Film"]).split("(")[0].strip()
    lead_genres = " / ".join(str(lead["Genre"]).split("|"))
    lead_badge = "Tayang perdana" if lead_is_live else ("" if lead_is_warm else "Baru rilis")

    with st.container(border=True):
        s_poster, s_body = st.columns([0.75, 2.75], gap="large", vertical_alignment="center")
        with s_poster:
            poster_bytes = render_movie_poster_bytes(
                title=lead["Judul Film"],
                genres_str=lead["Genre"],
                year=lead["Tahun"],
                badge_text=lead_badge,
                badge_kind="new" if not lead_is_warm else "warm",
            )
            st.image(poster_bytes, width=210, alt=f"Poster pilihan utama {lead['Judul Film']}")
        with s_body:
            if lead_is_warm:
                lead_kicker = f"<div class='mf-kicker'>Pilihan utama · {lead['MatchPct']}% cocok · {lead['Jumlah Klik Historis']:,} penonton</div>"
            elif lead_is_live:
                lead_kicker = f"<div class='mf-kicker'><span class='mf-new-flag'>TAYANG PERDANA</span>Pilihan utama · {lead['MatchPct']}% cocok</div>"
            else:
                lead_kicker = f"<div class='mf-kicker'><span class='mf-new-flag'>BARU RILIS</span>Pilihan utama · {lead['MatchPct']}% cocok</div>"
            st.markdown(lead_kicker, unsafe_allow_html=True)
            st.markdown(
                f"<h2 class='mf-spotlight-title'>{lead_title} <span class='mf-year'>({lead['Tahun']})</span></h2>",
                unsafe_allow_html=True,
            )
            st.markdown(f"<p class='mf-meta-line'>{lead_genres}</p>", unsafe_allow_html=True)
            st.markdown(f"<p class='mf-reason-lead'>{lead['Alasan']}.</p>", unsafe_allow_html=True)

            b1, b2, _ = st.columns([1.0, 1.0, 1.8])
            with b1:
                if lead_is_warm and on_add_watch_callback is not None:
                    if st.button(
                        "Tandai sudah ditonton",
                        key=f"lead_add_{lead['MovieID']}",
                        type="primary",
                        width="stretch",
                    ):
                        on_add_watch_callback(lead["Judul Film"])
                        st.rerun()
                else:
                    if st.button(
                        "Lihat detail film",
                        key=f"lead_detail_{lead['MovieID']}",
                        type="primary",
                        width="stretch",
                    ):
                        show_movie_detail_dialog(lead, on_add_watch_callback=on_add_watch_callback)
            with b2:
                if lead_is_warm and on_add_watch_callback is not None:
                    if st.button(
                        "Lihat detail film",
                        key=f"lead_detail_sec_{lead['MovieID']}",
                        width="stretch",
                    ):
                        show_movie_detail_dialog(lead, on_add_watch_callback=on_add_watch_callback)

    # Bagian 2: Katalog lanjutan (#2 sampai #K) dalam grid 4 kolom yang rapi dan sejajar
    rest_df = unified_df.iloc[1:]
    if not rest_df.empty:
        st.markdown("<h3 class='mf-section-heading'>Rekomendasi lainnya untuk kamu</h3>", unsafe_allow_html=True)
        rows_list = list(rest_df.iterrows())
        for row_start in range(0, len(rows_list), 4):
            cols = st.columns(4, gap="medium")
            for col, (_, row) in zip(cols, rows_list[row_start : row_start + 4]):
                row_dict = row.to_dict()
                is_warm = row_dict["Tipe"] == "Warm-Start"
                is_live = "Live" in row_dict["Tipe"]
                mid = int(row_dict["MovieID"])
                clean_title = str(row_dict["Judul Film"]).split("(")[0].strip()
                short_title = clean_title if len(clean_title) <= 28 else clean_title[:26] + "..."
                short_genre = " / ".join(str(row_dict["Genre"]).split("|")[:2])
                poster_tag = "Tayang perdana" if is_live else ("" if is_warm else "Baru rilis")

                if is_warm:
                    meta_line_html = f"<div class='mf-card-meta'>{row_dict['MatchPct']}% cocok · {row_dict['Jumlah Klik Historis']:,} penonton</div>"
                elif is_live:
                    meta_line_html = f"<div class='mf-card-meta'><span class='mf-new-flag'>TAYANG PERDANA</span>{row_dict['MatchPct']}% cocok</div>"
                else:
                    meta_line_html = f"<div class='mf-card-meta'><span class='mf-new-flag'>BARU RILIS</span>{row_dict['MatchPct']}% cocok</div>"

                with col:
                    with st.container(border=True, height="stretch"):
                        poster_bytes = render_movie_poster_bytes(
                            title=row_dict["Judul Film"],
                            genres_str=row_dict["Genre"],
                            year=row_dict["Tahun"],
                            badge_text=poster_tag,
                            badge_kind="new" if not is_warm else "warm",
                        )
                        st.image(
                            poster_bytes,
                            width="stretch",
                            alt=f"Poster film {row_dict['Judul Film']}",
                        )
                        st.markdown(
                            f"<div class='mf-card-title'>{short_title} ({row_dict['Tahun']})</div>"
                            f"{meta_line_html}"
                            f"<div class='mf-card-meta'>{short_genre}</div>"
                            f"<div class='mf-card-reason'>{row_dict['Alasan']}</div>",
                            unsafe_allow_html=True,
                        )
                        st.space("stretch")

                        if is_warm and on_add_watch_callback is not None:
                            btn_l, btn_r = st.columns(2, gap="small")
                            with btn_l:
                                if st.button(
                                    "Detail",
                                    key=f"uni_detail_{mid}_{row_dict['Rank']}",
                                    width="stretch",
                                ):
                                    show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)
                            with btn_r:
                                if st.button(
                                    "Ditonton",
                                    key=f"uni_add_{mid}_{row_dict['Rank']}",
                                    type="primary",
                                    width="stretch",
                                ):
                                    on_add_watch_callback(row_dict["Judul Film"])
                                    st.rerun()
                        else:
                            if st.button(
                                "Detail film",
                                key=f"uni_detail_{mid}_{row_dict['Rank']}",
                                width="stretch",
                            ):
                                show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)

    st.space("small")
    with st.expander("Detail model dan evaluasi"):
        tab_flow, tab_loo, tab_bench = st.tabs([
            "Alur rekomendasi saat ini",
            "Inspeksi evaluasi LOO (Warm-Start)",
            "Benchmark global MovieLens 1M",
        ])

        with tab_flow:
            n_warm = int((unified_df["Tipe"] == "Warm-Start").sum())
            n_cold = int((unified_df["Tipe"] != "Warm-Start").sum())
            f1, f2, f3 = st.columns(3)
            f1.metric("Input riwayat user", f"{int(x_u.sum())} film")
            f2.metric("Dari jalur Warm-Start (Eq. 10-11)", f"{n_warm} film")
            f3.metric("Dari jalur Cold-Start (Eq. 9)", f"{n_cold} film")

            st.caption(
                "Film katalog aktif diprediksi menggunakan Modified SLIM Closed-Form (w0=1.0, w1=0.25, lambda1=300, gamma1=800, beta=0). "
                "Film baru dengan 0 penonton diprediksi menggunakan Metadata Alignment EASE Closed-Form (Eq. 9)."
            )
            st.dataframe(
                unified_df[["Rank", "Tipe", "Model", "Judul Film", "Jumlah Klik Historis", "Skor Prediksi", "MatchPct"]],
                hide_index=True,
                width="stretch",
            )

        with tab_loo:
            default_uid = selected_uid if (selected_mode == "Profil penonton MovieLens" and selected_uid is not None) else 25
            eval_uid = int(
                st.number_input(
                    "ID Penonton MovieLens (1 - 6040)",
                    min_value=1,
                    max_value=6040,
                    value=default_uid,
                    key="unified_loo_uid",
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
                top_k=10,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Histori Warm Train", f"{int(x_u_warm.sum())} film")
            m2.metric("Rank Target (101 kandidat)", f"#{target_rank}")
            m3.metric("HR@10", f"{user_hr:.4f}")
            m4.metric("NDCG@10", f"{user_ndcg:.4f}")
            st.caption(f"Target klik terakhir (Ground Truth): {gt_title}")
            st.dataframe(
                loo_df[["Rank", "Judul Film", "Skor Prediksi", "Status"]],
                hide_index=True,
                width="stretch",
            )

        with tab_bench:
            bench_df = pd.DataFrame([
                {"Skenario": "Cold-Start (741 film, 0 klik)", "Metode": "Pure EASE (CF Murni)", "HR@10": 0.0663, "NDCG@10": 0.0746},
                {"Skenario": "Cold-Start (741 film, 0 klik)", "Metode": "MARec Alignment (Eq. 9)", "HR@10": 0.2401, "NDCG@10": 0.2571},
                {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "EASE Baseline (Repo)", "HR@10": 0.6656, "NDCG@10": 0.4067},
                {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "MARec Modified SLIM (Eq. 10-11)", "HR@10": 0.6959, "NDCG@10": 0.4195},
                {"Skenario": "Warm-Start (Paper Tabel 8, He NCF)", "Metode": "MARec Eq. 10-11 (Referensi Paper)", "HR@10": 0.7301, "NDCG@10": 0.4560},
            ])
            st.dataframe(bench_df, hide_index=True, width="stretch")

            if st.button("Jalankan evaluasi live 6.040 user (Warm Split)", key="unified_live_eval_btn"):
                with st.spinner("Menghitung evaluasi Leave-One-Out untuk 6.040 penonton..."):
                    scores_mat = warm_engine.predict_scores_matrix(warm_data["X_train_warm"])
                    live_res = evaluate_warm_leave_one_out(scores_mat, warm_data["test_df"], warm_data["neg_samples"], ks=(5, 10))
                l1, l2, l3, l4 = st.columns(4)
                l1.metric("Live HR@5", f"{live_res['HR@5']:.4f}")
                l2.metric("Live NDCG@5", f"{live_res['NDCG@5']:.4f}")
                l3.metric("Live HR@10", f"{live_res['HR@10']:.4f}")
                l4.metric("Live NDCG@10", f"{live_res['NDCG@10']:.4f}")
