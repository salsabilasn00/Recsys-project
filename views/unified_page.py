"""
3 Halaman Tab Terpisah MARECFLIX (Pemisahan Peran Penonton vs Studio Admin):
1. render_home_tab       : Sisi Penonton (pencarian katalog, Hero, Baru Masuk Katalog, Pilihan Terbaik)
2. render_studio_tab     : Sisi Studio Admin / Pengelola Katalog (Rilis Film Baru + Inventaris 741 Film Baru)
3. render_evaluation_tab : Evaluasi perbandingan Warm-Start vs Cold-Start & contoh perhitungan nyata per user
"""

import base64
import numpy as np
import pandas as pd
import streamlit as st

from src.alignment import compute_new_item_blended_similarity
from src.poster_generator import (
    _normalize_movielens_title,
    fetch_movie_synopsis,
    render_movie_poster_bytes,
)
from src.user_cold_start import AGE_MAP, GENDER_MAP, OCCUPATION_MAP

STUDIO_EXAMPLES = [
    {
        "label": "Galaxy Toy Odyssey (Animasi)",
        "title": "Galaxy Toy Odyssey",
        "genres": ["Animation", "Adventure", "Children's"],
        "year": 1999,
        "synopsis": "A brave toy spaceman and a wooden cowboy doll embark on a rescue mission across a magical playroom galaxy.",
    },
    {
        "label": "Neon Blade 2099 (Sci-Fi)",
        "title": "Neon Blade 2099",
        "genres": ["Action", "Sci-Fi", "Thriller"],
        "year": 1999,
        "synopsis": "A hacker discovers reality is a simulated cyber world controlled by rogue machines and joins an underground rebellion.",
    },
    {
        "label": "Letters Across the Ocean (Drama)",
        "title": "Letters Across the Ocean",
        "genres": ["Drama", "Romance"],
        "year": 1997,
        "synopsis": "Two strangers fall in love aboard a transatlantic voyage while facing class divides and an unforgettable tragedy.",
    },
]


def _bytes_to_b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("ascii")


def _render_related_posters_html(related_meta: list[dict], fallback_titles: list[str] = None) -> str:
    if related_meta:
        items_html = []
        for rm in related_meta[:4]:
            p_bytes = render_movie_poster_bytes(
                title=rm["title_raw"],
                genres_str=rm["genres"],
                year=str(rm["year"]),
                badge_text="",
                badge_kind="warm",
            )
            b64 = _bytes_to_b64(p_bytes)
            items_html.append(
                "<div class='mf-rel-item'>"
                f"<div class='mf-rel-poster'><img src='data:image/jpeg;base64,{b64}' alt='Poster {rm['title_clean']}' /></div>"
                f"<div class='mf-rel-title'>{rm['title_clean']}</div>"
                f"<div class='mf-rel-year'>{rm['year']}</div>"
                "</div>"
            )
        return "<div class='mf-rel-strip'>" + "".join(items_html) + "</div>"
    if fallback_titles:
        return (
            "<div class='mf-watched-chips'>"
            + "".join(f"<span class='mf-chip'>{t}</span>" for t in fallback_titles)
            + "</div>"
        )
    return ""


@st.dialog("Detail film", width="large")
def show_movie_detail_dialog(movie_row: dict, on_add_watch_callback=None):
    is_warm = movie_row["Tipe"] == "Warm-Start"
    is_live = "Live" in movie_row["Tipe"]
    norm_title = _normalize_movielens_title(movie_row["Judul Film"])
    year = str(movie_row["Tahun"])
    decade = f"{(int(year) // 10) * 10}s" if year.isdigit() else "-"
    genre_list = [g.strip() for g in str(movie_row["Genre"]).split("|") if g.strip()]
    poster_tag = "Tayang perdana" if is_live else ("" if is_warm else "Baru rilis")

    c1, c2 = st.columns([0.85, 1.85], gap="large")
    with c1:
        poster = render_movie_poster_bytes(
            title=movie_row["Judul Film"],
            genres_str=movie_row["Genre"],
            year=year,
            badge_text=poster_tag,
            badge_kind="new" if not is_warm else "warm",
            custom_image_bytes=movie_row.get("CustomPosterBytes") if is_live else None,
        )
        st.image(poster, width="stretch", alt=f"Poster film {norm_title}")

    with c2:
        genre_pills = "".join(f"<span class='mf-genre-pill'>{g}</span>" for g in genre_list)
        status_text = (
            "Katalog Populer"
            if is_warm
            else ("Tayang Perdana" if is_live else "Rilis Baru")
        )

        synopsis = movie_row.get("CustomSynopsis", "") if is_live else fetch_movie_synopsis(movie_row["Judul Film"], year)
        if not synopsis:
            synopsis = f"Film bergenre {', '.join(genre_list).lower()} rilisan tahun {year}."

        katalog_val = "Rilis Live" if is_live else f"MovieID #{movie_row['MovieID']}"
        related_html = _render_related_posters_html(
            movie_row.get("RelatedMeta", []),
            movie_row.get("RelatedWatched", []),
        )

        match_prefix = f"{movie_row['MatchPct']}% cocok · " if movie_row.get("MatchPct") else ""
        reason_heading = movie_row.get("ReasonHeading", "ALASAN REKOMENDASI")
        score_val = (
            f"{movie_row['Skor Prediksi']:.4f} (Rank #{movie_row['Rank']})"
            if movie_row.get("Skor Prediksi", 0.0) > 0
            else "Menunggu interaksi pertama"
        )

        st.markdown(
            f"<div class='mf-genre-row'>{genre_pills}</div>"
            f"<h2 class='mf-detail-title'>{norm_title} <span class='mf-year'>({year})</span></h2>"
            f"<div class='mf-detail-sub'>{match_prefix}{status_text}</div>"
            f"<p class='mf-detail-synopsis'>{synopsis}</p>"
            f"<div class='mf-spec-grid'>"
            f"<div><div class='mf-spec-label'>TAHUN RILIS</div><div class='mf-spec-val'>{year} ({decade})</div></div>"
            f"<div><div class='mf-spec-label'>GENRE</div><div class='mf-spec-val'>{', '.join(genre_list)}</div></div>"
            f"<div><div class='mf-spec-label'>STATUS</div><div class='mf-spec-val'>{status_text}</div></div>"
            f"<div><div class='mf-spec-label'>PENONTON HISTORIS</div><div class='mf-spec-val'>{movie_row['Jumlah Klik Historis']:,} penonton</div></div>"
            f"<div><div class='mf-spec-label'>SKOR RELEVANSI</div><div class='mf-spec-val'>{score_val}</div></div>"
            f"<div><div class='mf-spec-label'>KATALOG</div><div class='mf-spec-val'>{katalog_val}</div></div>"
            f"</div>"
            f"<div class='mf-detail-reason-box'>"
            f"<div class='mf-spec-label'>{reason_heading}</div>"
            f"<div style='color:#F4F4F6;font-size:0.88rem;margin-top:0.15rem'>{movie_row['Alasan']}</div>"
            f"{related_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if not is_live and on_add_watch_callback is not None:
            st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
            if st.button(
                "Tonton",
                key=f"dlg_add_{movie_row['MovieID']}",
                type="primary",
                width="stretch",
            ):
                on_add_watch_callback(movie_row["Judul Film"])
                st.rerun()


def _format_candidate_row(
    idx: int,
    raw_score: float,
    movies: pd.DataFrame,
    roles: np.ndarray,
    warm_clicks: np.ndarray,
    watched_indices: np.ndarray,
    unified_engine,
    G_norm: np.ndarray,
    is_user_cold_start: bool,
    demo_label: str,
) -> dict:
    m = movies.iloc[idx]
    is_warm = roles[idx] == "train_warm"
    related_watched = []
    related_meta = []

    if is_user_cold_start:
        reason = f"Cocok untuk profil {demo_label}" if demo_label else "Populer di segmen profilmu"
    elif is_warm:
        reason = "Banyak ditonton bersama riwayatmu"
        if len(watched_indices) > 0:
            contribs = unified_engine.Theta[watched_indices, idx]
            if float(np.max(contribs)) > 1e-6:
                top_src = np.argsort(-contribs)[:3]
                prefix = "Karena kamu menonton"
            else:
                sims = G_norm[watched_indices, idx]
                top_src = np.argsort(-sims)[:3]
                prefix = "Mirip dengan"
            for pos in top_src:
                src_m = movies.iloc[watched_indices[int(pos)]]
                clean_src = _normalize_movielens_title(src_m["TitleRaw"])
                related_watched.append(f"{clean_src} ({src_m['Year']})")
                related_meta.append({
                    "title_raw": src_m["TitleRaw"],
                    "title_clean": clean_src,
                    "genres": src_m["Genres"],
                    "year": src_m["Year"],
                })
            reason = f"{prefix} {related_watched[0]}"
    else:
        reason = "Selaras dengan genre dan tema pilihanmu"
        if len(watched_indices) > 0:
            sims = G_norm[watched_indices, idx]
            top_src = np.argsort(-sims)[:3]
            for pos in top_src:
                src_m = movies.iloc[watched_indices[int(pos)]]
                clean_src = _normalize_movielens_title(src_m["TitleRaw"])
                related_watched.append(f"{clean_src} ({src_m['Year']})")
                related_meta.append({
                    "title_raw": src_m["TitleRaw"],
                    "title_clean": clean_src,
                    "genres": src_m["Genres"],
                    "year": src_m["Year"],
                })
            reason = f"Mirip dengan {related_watched[0]}"

    return {
        "Tipe": "Warm-Start" if is_warm else "Cold-Start",
        "Model": "MARec Unified Single-Model (ST)",
        "MovieID": int(m["MovieID"]),
        "Judul Film": m["TitleRaw"],
        "Genre": m["Genres"],
        "Tahun": m["Year"],
        "Jumlah Klik Historis": int(warm_clicks[idx]) if is_warm else 0,
        "Skor Prediksi": round(float(raw_score), 4),
        "RawScore": float(raw_score),
        "Alasan": reason,
        "RelatedWatched": related_watched,
        "RelatedMeta": related_meta,
    }


def _finalize_df(rows_data: list[dict], limit: int) -> pd.DataFrame:
    if not rows_data:
        return pd.DataFrame()
    df = pd.DataFrame(rows_data).sort_values("RawScore", ascending=False).head(limit).reset_index(drop=True)
    s_max = float(df["RawScore"].max())
    s_min = float(df["RawScore"].min())
    if s_max > s_min:
        df["MatchPct"] = (80 + 18 * (df["RawScore"] - s_min) / (s_max - s_min)).round().astype(int)
    else:
        df["MatchPct"] = 95
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df


def build_unified_recommendations(
    x_u: np.ndarray,
    unified_engine,
    cold_split: dict,
    warm_data: dict,
    embeddings: dict,
    G_norm: np.ndarray,
    G_scale: float,
    top_k: int = 10,
    injected_movie: dict = None,
    is_user_cold_start: bool = False,
    demo_label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = cold_split["movies"]
    roles = movies["ColdSplitRole"].values
    watched_mask = (x_u > 0) if not is_user_cold_start else np.zeros(len(movies), dtype=bool)
    watched_indices = np.where(x_u > 0)[0]
    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()

    raw_scores = unified_engine.predict_for_user_vector(x_u).copy()
    watched_cold_idx = np.where((x_u > 0) & (roles != "train_warm"))[0]
    if len(watched_cold_idx) > 0:
        # Jika pengguna menonton film rilis baru (Cold-Start), gunakan kemiripan metadata G_norm
        raw_scores += G_norm[watched_cold_idx].sum(axis=0)
    allowed_mask = (roles != "val_cold") & (~watched_mask)
    raw_scores[~allowed_mask] = -np.inf

    top_indices = np.argsort(-raw_scores)[:top_k]
    candidates = [
        _format_candidate_row(
            int(idx), float(raw_scores[idx]), movies, roles, warm_clicks,
            watched_indices, unified_engine, G_norm, is_user_cold_start, demo_label
        )
        for idx in top_indices
        if np.isfinite(raw_scores[idx])
    ]

    cold_scores = np.where(roles == "test_cold", raw_scores, -np.inf)
    top_cold_idx = np.argsort(-cold_scores)[:top_k]
    new_candidates = [
        _format_candidate_row(
            int(idx), float(cold_scores[idx]), movies, roles, warm_clicks,
            watched_indices, unified_engine, G_norm, is_user_cold_start, demo_label
        )
        for idx in top_cold_idx
        if np.isfinite(cold_scores[idx])
    ]

    if injected_movie is not None:
        g_new_raw = compute_new_item_blended_similarity(
            clean_title=injected_movie["title"],
            genre_list=injected_movie["genres"],
            year_int=injected_movie["year"],
            embeddings=embeddings,
            delta=5.0,
            synopsis=injected_movie.get("synopsis", ""),
            poster_bytes=injected_movie.get("poster_bytes"),
        )
        g_new = g_new_raw / G_scale
        new_score, theta_col_new = unified_engine.score_injected_cold_movie(x_u, g_new)

        related_watched = []
        related_meta = []
        if len(watched_indices) > 0:
            top_src = np.argsort(-theta_col_new[watched_indices])[:3]
            for pos in top_src:
                src_m = movies.iloc[watched_indices[int(pos)]]
                clean_src = _normalize_movielens_title(src_m["TitleRaw"])
                related_watched.append(f"{clean_src} ({src_m['Year']})")
                related_meta.append({
                    "title_raw": src_m["TitleRaw"],
                    "title_clean": clean_src,
                    "genres": src_m["Genres"],
                    "year": src_m["Year"],
                })

        best_match = related_watched[0] if related_watched else "selera tontonanmu"
        live_row = {
            "Tipe": "Cold-Start (Live)",
            "Model": "MARec Unified Single-Model (ST)",
            "MovieID": 99999,
            "Judul Film": f"{injected_movie['title']} ({injected_movie['year']})",
            "Genre": "|".join(injected_movie["genres"]),
            "Tahun": str(injected_movie["year"]),
            "Jumlah Klik Historis": 0,
            "Skor Prediksi": round(float(new_score), 4),
            "RawScore": float(new_score),
            "Alasan": f"Tayang perdana, mirip dengan {best_match}",
            "RelatedWatched": related_watched,
            "RelatedMeta": related_meta,
            "CustomSynopsis": injected_movie.get("synopsis", ""),
            "CustomPosterBytes": injected_movie.get("poster_bytes"),
        }
        candidates.append(live_row)
        new_candidates.append(live_row)

    return _finalize_df(candidates, top_k), _finalize_df(new_candidates, top_k)


def _render_poster_grid(
    df: pd.DataFrame,
    key_prefix: str,
    cols_per_row: int = 5,
    on_add_watch_callback=None,
    compact: bool = False,
):
    rows_list = list(df.iterrows())
    grid_gap = "small" if compact else "medium"
    max_title_len = 18 if compact else 23
    for row_start in range(0, len(rows_list), cols_per_row):
        cols = st.columns(cols_per_row, gap=grid_gap)
        for col, (_, row) in zip(cols, rows_list[row_start : row_start + cols_per_row]):
            row_dict = row.to_dict()
            is_warm = row_dict["Tipe"] == "Warm-Start"
            is_live = "Live" in row_dict["Tipe"]
            mid = int(row_dict["MovieID"])
            clean_title = _normalize_movielens_title(row_dict["Judul Film"])
            short_title = clean_title if len(clean_title) <= max_title_len else clean_title[: max_title_len - 2] + "..."
            poster_tag = "Tayang perdana" if is_live else ("" if is_warm else "Baru rilis")

            with col:
                poster_bytes = render_movie_poster_bytes(
                    title=row_dict["Judul Film"],
                    genres_str=row_dict["Genre"],
                    year=row_dict["Tahun"],
                    badge_text=poster_tag,
                    badge_kind="new" if not is_warm else "warm",
                    custom_image_bytes=row_dict.get("CustomPosterBytes") if is_live else None,
                )
                b64 = _bytes_to_b64(poster_bytes)
                if is_warm:
                    sub_html = f"{row_dict['Tahun']} · <span class='mf-match-pill'>{row_dict['MatchPct']}%</span>"
                elif is_live:
                    sub_html = f"<span class='mf-orange-dot'>●</span> {row_dict['Tahun']} · Perdana"
                else:
                    sub_html = f"<span class='mf-orange-dot'>●</span> {row_dict['Tahun']} · Baru"

                title_style = " style='font-size:0.8rem;line-height:1.25;'" if compact else ""
                sub_style = " style='font-size:0.71rem;margin-bottom:0.25rem;'" if compact else ""

                st.markdown(
                    "<div class='mf-poster-card'>"
                    f"<div class='mf-poster-frame'><img src='data:image/jpeg;base64,{b64}' alt='Poster {clean_title}' /></div>"
                    f"<div class='mf-poster-title'{title_style}>{short_title}</div>"
                    f"<div class='mf-poster-sub'{sub_style}>{sub_html}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )

                if not is_live and on_add_watch_callback is not None:
                    b_l, b_r = st.columns(2, gap="small")
                    with b_l:
                        if st.button("Detail", key=f"{key_prefix}_det_{mid}_{row_dict['Rank']}", width="stretch"):
                            show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)
                    with b_r:
                        if st.button("Tonton", key=f"{key_prefix}_add_{mid}_{row_dict['Rank']}", type="primary", width="stretch"):
                            on_add_watch_callback(row_dict["Judul Film"])
                            st.rerun()
                else:
                    if st.button("Detail film", key=f"{key_prefix}_det_{mid}_{row_dict['Rank']}", width="stretch"):
                        show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)


def _render_new_releases_panel(df: pd.DataFrame, key_prefix: str, on_add_watch_callback=None):
    """Panel vertikal khusus rilis baru di sisi kanan (kartu menyatu dengan tombol bernuansa amber/emas)."""
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        is_live = "Live" in row_dict["Tipe"]
        mid = int(row_dict["MovieID"])
        clean_title = _normalize_movielens_title(row_dict["Judul Film"])
        short_genre = " · ".join(str(row_dict["Genre"]).split("|")[:2])
        tag_label = "Tayang perdana" if is_live else "Rilis baru"

        poster_bytes = render_movie_poster_bytes(
            title=row_dict["Judul Film"],
            genres_str=row_dict["Genre"],
            year=row_dict["Tahun"],
            badge_text="",
            badge_kind="new",
            custom_image_bytes=row_dict.get("CustomPosterBytes") if is_live else None,
        )
        b64 = _bytes_to_b64(poster_bytes)

        with st.container(border=True):
            st.markdown(
                "<div class='mf-new-item-row'>"
                f"<div class='mf-new-thumb'><img src='data:image/jpeg;base64,{b64}' alt='Poster {clean_title}' /></div>"
                "<div class='mf-new-meta'>"
                f"<div class='mf-new-title'>{clean_title} <span style='color:#8E95A5;font-weight:500'>({row_dict['Tahun']})</span></div>"
                f"<div class='mf-new-sub'>● {tag_label} · {short_genre}</div>"
                f"<div class='mf-new-reason'>{row_dict['Alasan']}</div>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            if not is_live and on_add_watch_callback is not None:
                b_l, b_r = st.columns(2, gap="small")
                with b_l:
                    if st.button("Detail", key=f"{key_prefix}_det_{mid}_{row_dict['Rank']}", width="stretch"):
                        show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)
                with b_r:
                    if st.button("Tonton", key=f"{key_prefix}_add_{mid}_{row_dict['Rank']}", type="primary", width="stretch"):
                        on_add_watch_callback(row_dict["Judul Film"])
                        st.rerun()
            else:
                if st.button("Detail film", key=f"{key_prefix}_det_{mid}_{row_dict['Rank']}", width="stretch"):
                    show_movie_detail_dialog(row_dict, on_add_watch_callback=on_add_watch_callback)


# ==============================================================================
# TAB 1: BERANDA PENONTON + PENCARIAN KATALOG
# ==============================================================================
def render_home_tab(
    x_u: np.ndarray,
    unified_engine,
    cold_split: dict,
    warm_data: dict,
    embeddings: dict,
    G_norm: np.ndarray,
    G_scale: float,
    top_k: int = 10,
    injected_movie: dict = None,
    is_user_cold_start: bool = False,
    demo_label: str = "",
    on_add_watch_callback=None,
    search_query: str = "",
):
    movies = cold_split["movies"]
    roles = movies["ColdSplitRole"].values
    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()
    watched_indices = np.where(x_u > 0)[0]

    query = search_query.strip()
    if query:
        mask = (
            movies["TitleRaw"].str.contains(query, case=False, na=False)
            | movies["Genres"].str.contains(query, case=False, na=False)
        )
        matched_idx = np.where(mask.values & (roles != "val_cold"))[0]
        raw_scores = unified_engine.predict_for_user_vector(x_u) if x_u.sum() > 0 else np.zeros(len(movies))

        st.markdown(
            "<div class='mf-section-bar' style='margin-top:0.35rem'>"
            f"<div><span class='mf-bar-accent-orange'></span><h3 class='mf-section-heading'>Hasil pencarian: \"{query}\"</h3></div>"
            f"<p class='mf-section-sub'>Ditemukan {len(matched_idx)} film di katalog, diurutkan sesuai kecocokanmu</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        if len(matched_idx) == 0:
            st.info("Tidak ada judul atau genre yang cocok. Coba kata kunci lain seperti 'Toy', 'Star', 'Action', atau 'Animation'.")
        else:
            search_rows = [
                _format_candidate_row(
                    int(idx), float(raw_scores[idx]), movies, roles, warm_clicks,
                    watched_indices, unified_engine, G_norm, is_user_cold_start, demo_label
                )
                for idx in matched_idx
            ]
            search_df = _finalize_df(search_rows, limit=15)
            _render_poster_grid(search_df, key_prefix="search", cols_per_row=5, on_add_watch_callback=on_add_watch_callback)
        return

    unified_df, new_releases_df = build_unified_recommendations(
        x_u=x_u,
        unified_engine=unified_engine,
        cold_split=cold_split,
        warm_data=warm_data,
        embeddings=embeddings,
        G_norm=G_norm,
        G_scale=G_scale,
        top_k=top_k,
        injected_movie=injected_movie,
        is_user_cold_start=is_user_cold_start,
        demo_label=demo_label,
    )

    if unified_df.empty:
        st.info("Belum ada film yang bisa direkomendasikan dari riwayat saat ini.")
        return

    # 1. Full-Bleed Blurred Poster Cinema Hero
    lead = unified_df.iloc[0].to_dict()
    lead_is_warm = lead["Tipe"] == "Warm-Start"
    lead_is_live = "Live" in lead["Tipe"]
    lead_title = _normalize_movielens_title(lead["Judul Film"])
    lead_genres = [g.strip() for g in str(lead["Genre"]).split("|") if g.strip()]
    lead_badge = "Tayang perdana" if lead_is_live else ("" if lead_is_warm else "Baru rilis")
    lead_poster_bytes = render_movie_poster_bytes(
        title=lead["Judul Film"],
        genres_str=lead["Genre"],
        year=lead["Tahun"],
        badge_text=lead_badge,
        badge_kind="new" if not lead_is_warm else "warm",
        custom_image_bytes=lead.get("CustomPosterBytes") if lead_is_live else None,
    )
    lead_b64 = _bytes_to_b64(lead_poster_bytes)
    lead_syn = lead.get("CustomSynopsis", "") if lead_is_live else fetch_movie_synopsis(lead["Judul Film"], str(lead["Tahun"]))
    if lead_syn and len(lead_syn) > 220:
        lead_syn = lead_syn[:217].rsplit(" ", 1)[0] + "..."
    if not lead_syn:
        lead_syn = f"{lead['Alasan']}."

    genre_pills = "".join(f"<span class='mf-genre-pill'>{g}</span>" for g in lead_genres)
    status_pill = (
        f"<span class='mf-pop-flag'>POPULER · {lead['Jumlah Klik Historis']:,} PENONTON</span>"
        if lead_is_warm
        else f"<span class='mf-new-flag'>{'TAYANG PERDANA' if lead_is_live else 'RILIS BARU'}</span>"
    )

    st.markdown(
        f"""
        <div class="mf-hero-stage">
            <div class="mf-hero-bg" style="background-image: url('data:image/jpeg;base64,{lead_b64}');"></div>
            <div class="mf-hero-content">
                <div class="mf-hero-poster">
                    <img src="data:image/jpeg;base64,{lead_b64}" alt="Poster pilihan utama {lead_title}" />
                </div>
                <div class="mf-hero-info">
                    <div class="mf-genre-row">{status_pill}{genre_pills}</div>
                    <h2 class="mf-hero-title">{lead_title} <span class="mf-year">({lead['Tahun']})</span></h2>
                    <div class="mf-hero-meta"><span class="mf-hot-score">{lead['MatchPct']}% cocok</span> · {lead['Alasan']}</div>
                    <p class="mf-hero-syn">{lead_syn}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hb1, hb2, _ = st.columns([1.05, 1.05, 3.1], gap="small")
    with hb1:
        if not lead_is_live and on_add_watch_callback is not None:
            if st.button("Tonton", key=f"hero_add_{lead['MovieID']}", type="primary", width="stretch"):
                on_add_watch_callback(lead["Judul Film"])
                st.rerun()
        else:
            if st.button("Lihat detail film", key=f"hero_det_{lead['MovieID']}", type="primary", width="stretch"):
                show_movie_detail_dialog(lead, on_add_watch_callback=on_add_watch_callback)
    with hb2:
        if not lead_is_live and on_add_watch_callback is not None:
            if st.button("Lihat detail film", key=f"hero_det_sec_{lead['MovieID']}", width="stretch"):
                show_movie_detail_dialog(lead, on_add_watch_callback=on_add_watch_callback)

    # 2. Layout Bersebelahan (Rasio ~70% Kiri : ~30% Kanan) dengan gaya visual kontras
    #    Kiri = Grid Poster 4 kolom (utuh 2:3) | Kanan = Panel Feed Vertikal Rilis Baru
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([2.35, 1.0], gap="medium")

    new_show_df = new_releases_df.head(5)

    with col_left:
        st.markdown(
            "<div class='mf-section-bar' style='margin-top:0.1rem;margin-bottom:0.55rem'>"
            "<div><span class='mf-bar-accent-red'></span><h3 class='mf-section-heading'>Pilihan terbaik untuk kamu</h3></div>"
            f"<p class='mf-section-sub'>Top {len(unified_df)} rekomendasi</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        _render_poster_grid(
            unified_df,
            key_prefix="main",
            cols_per_row=4,
            on_add_watch_callback=on_add_watch_callback,
            compact=True,
        )

        if top_k < 20:
            _, mid_btn, _ = st.columns([1.4, 1.2, 1.4])
            with mid_btn:
                if st.button("Muat 4 film lainnya", key="home_load_more", width="stretch"):
                    st.session_state["cards_per_row"] = min(20, int(top_k) + 4)
                    st.rerun()

    with col_right:
        with st.container(key="new_releases_panel"):
            st.markdown(
                "<div class='mf-new-panel-head'>"
                "<div class='mf-new-panel-title'>Baru masuk katalog</div>"
                f"<span class='mf-new-panel-badge'>{len(new_show_df)} Rilis Baru</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            if not new_show_df.empty:
                _render_new_releases_panel(
                    new_show_df,
                    key_prefix="newstrip",
                    on_add_watch_callback=on_add_watch_callback,
                )
            else:
                st.info("Belum ada film rilis baru yang tersedia.")


# ==============================================================================
# TAB 2: STUDIO ADMIN (PENGELOLA KATALOG & RILIS FILM BARU)
# ==============================================================================
def render_studio_tab(
    unified_engine,
    cold_split: dict,
    embeddings: dict,
    G_norm: np.ndarray,
    G_scale: float,
    audience_segments: dict,
):
    movies = cold_split["movies"]
    roles = movies["ColdSplitRole"].values
    warm_mask = roles == "train_warm"
    warm_indices = np.where(warm_mask)[0]
    genre_names = embeddings["genre_names"]

    mode_studio = st.segmented_control(
        "Mode Studio",
        options=["Rilis Film Baru ke Katalog", "Inventaris 741 Rilis Baru"],
        default="Rilis Film Baru ke Katalog",
        label_visibility="collapsed",
        key="studio_submode",
    )
    if mode_studio is None:
        mode_studio = "Rilis Film Baru ke Katalog"

    if mode_studio == "Inventaris 741 Rilis Baru":
        st.markdown(
            "<div class='mf-section-bar' style='margin-top:0.45rem'>"
            "<div><span class='mf-bar-accent-orange'></span><h3 class='mf-section-heading'>Inventaris rilis baru di katalog</h3></div>"
            "<p class='mf-section-sub'>Daftar film baru yang siap didistribusikan ke penonton melalui alignment metadata MARec</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns([1.4, 1.2, 0.9], gap="medium")
        with f1:
            cold_search = st.text_input("Cari judul film baru", placeholder="Contoh: Beauty, Toy, Space, Star...", key="cold_catalog_search")
        with f2:
            cold_genre = st.selectbox("Filter genre", options=["Semua genre"] + genre_names, key="cold_catalog_genre")
        with f3:
            cold_limit = st.selectbox("Tampilkan", options=[10, 15, 25], index=0, key="cold_catalog_limit")

        cold_mask = roles == "test_cold"
        if cold_search.strip():
            cold_mask = cold_mask & movies["TitleRaw"].str.contains(cold_search.strip(), case=False, na=False).values
        if cold_genre != "Semua genre":
            cold_mask = cold_mask & movies["Genres"].str.contains(cold_genre, case=False, na=False).values

        cold_indices = np.where(cold_mask)[0]
        if len(cold_indices) == 0:
            st.info("Tidak ada film baru yang cocok dengan filter saat ini.")
            return

        # Urutkan berdasarkan kekuatan alignment tertinggi ke katalog warm
        inv_rows = []
        for idx in cold_indices[: int(cold_limit)]:
            m = movies.iloc[int(idx)]
            sims_to_warm = G_norm[warm_indices, int(idx)]
            top_w_pos = np.argsort(-sims_to_warm)[:3]
            nearest_warm = []
            nearest_meta = []
            for p in top_w_pos:
                wm = movies.iloc[warm_indices[int(p)]]
                clean_w = _normalize_movielens_title(wm["TitleRaw"])
                nearest_warm.append(f"{clean_w} ({wm['Year']})")
                nearest_meta.append({
                    "title_raw": wm["TitleRaw"],
                    "title_clean": clean_w,
                    "genres": wm["Genres"],
                    "year": wm["Year"],
                })
            max_sim = float(sims_to_warm[top_w_pos[0]])
            inv_rows.append({
                "Tipe": "Cold-Start",
                "MovieID": int(m["MovieID"]),
                "Judul Film": m["TitleRaw"],
                "Genre": m["Genres"],
                "Tahun": m["Year"],
                "Jumlah Klik Historis": 0,
                "Skor Prediksi": round(max_sim, 4),
                "RawScore": max_sim,
                "MatchPct": None,
                "ReasonHeading": "FILM KATALOG TERDEKAT (ALIGNMENT METADATA)",
                "Alasan": f"Paling selaras dengan {nearest_warm[0]}",
                "RelatedWatched": nearest_warm,
                "RelatedMeta": nearest_meta,
            })

        inv_df = pd.DataFrame(inv_rows).sort_values("RawScore", ascending=False).reset_index(drop=True)
        inv_df.insert(0, "Rank", np.arange(1, len(inv_df) + 1))
        st.caption(f"Menampilkan {len(inv_df)} dari {len(cold_indices)} film baru di inventaris.")
        _render_poster_grid(inv_df, key_prefix="coldinv", cols_per_row=5, on_add_watch_callback=None)
        return

    # Mode 1 (Default): Rilis Film Baru ke Katalog (Perspektif Studio)
    st.markdown(
        "<div class='mf-section-bar' style='margin-top:0.45rem'>"
        "<div><span class='mf-bar-accent-red'></span><h3 class='mf-section-heading'>Studio: Rilis film baru ke katalog</h3></div>"
        "<p class='mf-section-sub'>Unggah film baru lalu cek otomatis film katalog terdekat dan target segmen audiensnya</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Template rilis cepat:")
        for ex in STUDIO_EXAMPLES:
            if st.button(ex["label"], key=f"studio_ex_{ex['title']}"):
                st.session_state["injected_movie"] = {
                    "title": ex["title"],
                    "genres": [g for g in ex["genres"] if g in genre_names],
                    "year": ex["year"],
                    "synopsis": ex["synopsis"],
                }
                st.rerun()

    col_form, col_result = st.columns([1.0, 1.4], gap="large")

    current_inj = st.session_state.get("injected_movie")
    def_title = current_inj["title"] if current_inj else "Galaxy Toy Odyssey"
    def_genres = current_inj["genres"] if current_inj else [g for g in ["Animation", "Adventure", "Children's"] if g in genre_names]
    def_year = int(current_inj["year"]) if current_inj else 1999
    def_syn = current_inj.get("synopsis", "") if current_inj else "A brave toy spaceman and a wooden cowboy doll embark on a rescue mission across a magical playroom galaxy."

    with col_form:
        with st.form("tab_release_form"):
            st.markdown("**Data rilis film baru**")
            new_title = st.text_input("Judul film", value=def_title)
            new_genres = st.multiselect("Genre", options=genre_names, default=def_genres)
            new_year = int(st.number_input("Tahun rilis", min_value=1920, max_value=2026, value=def_year))
            new_syn = st.text_area("Sinopsis singkat (dibaca Sentence-BERT)", value=def_syn, height=100)
            uploaded_poster = st.file_uploader(
                "Poster film (opsional, dibaca CLIP Image Encoder)",
                type=["jpg", "jpeg", "png", "webp"],
                key="studio_poster_uploader",
            )

            fb1, fb2 = st.columns(2, gap="small")
            with fb1:
                submitted = st.form_submit_button("Publikasikan ke katalog", type="primary", width="stretch")
            with fb2:
                cleared = st.form_submit_button("Tarik dari katalog", width="stretch")

        if cleared:
            st.session_state["injected_movie"] = None
            st.rerun()
        if submitted:
            if not new_title.strip() or len(new_genres) == 0:
                st.warning("Isi judul film dan pilih minimal satu genre.")
            else:
                poster_data = (
                    uploaded_poster.getvalue()
                    if uploaded_poster is not None
                    else (current_inj.get("poster_bytes") if current_inj else None)
                )
                st.session_state["injected_movie"] = {
                    "title": new_title.strip(),
                    "genres": new_genres,
                    "year": new_year,
                    "synopsis": new_syn.strip(),
                    "poster_bytes": poster_data,
                }
                st.rerun()

    with col_result:
        active_movie = st.session_state.get("injected_movie")
        if active_movie is None:
            st.info("Pilih salah satu Template rilis cepat di atas atau isi form di kiri lalu klik 'Publikasikan ke katalog'.")
            return

        g_new_raw = compute_new_item_blended_similarity(
            clean_title=active_movie["title"],
            genre_list=active_movie["genres"],
            year_int=active_movie["year"],
            embeddings=embeddings,
            delta=5.0,
            synopsis=active_movie.get("synopsis", ""),
            poster_bytes=active_movie.get("poster_bytes"),
        )
        g_new = g_new_raw / G_scale

        # 1. Film katalog terdekat secara murni berdasarkan metadata alignment (poster + judul)
        top_warm_pos = np.argsort(-g_new[warm_indices])[:4]
        aligned_meta = []
        for p in top_warm_pos:
            wm = movies.iloc[warm_indices[int(p)]]
            aligned_meta.append({
                "title_raw": wm["TitleRaw"],
                "title_clean": _normalize_movielens_title(wm["TitleRaw"]),
                "genres": wm["Genres"],
                "year": wm["Year"],
            })

        # 2. Prediksi jangkauan ke 4 segmen audiens penonton
        seg_rows = []
        warm_catalog_df = movies[warm_mask]
        for seg_name, seg_titles in audience_segments.items():
            x_seg = np.zeros(len(movies), dtype=np.float32)
            seg_idx = warm_catalog_df[warm_catalog_df["TitleRaw"].isin(seg_titles)]["i_idx"].values
            x_seg[seg_idx] = 1.0
            seg_score, _ = unified_engine.score_injected_cold_movie(x_seg, g_new)
            all_seg_scores = unified_engine.predict_for_user_vector(x_seg)
            cold_pool = all_seg_scores[roles == "test_cold"]
            full_pool = all_seg_scores[(roles != "val_cold") & (x_seg == 0)]
            rank_cold = int(np.sum(cold_pool > seg_score)) + 1
            rank_full = int(np.sum(full_pool > seg_score)) + 1
            seg_rows.append({
                "Segmen Audiens": seg_name,
                "Skor MARec": round(float(seg_score), 4),
                "Rank di Film Baru": f"#{rank_cold} / {len(cold_pool)+1}",
                "Rank di Seluruh Katalog": f"#{rank_full} / {len(full_pool)+1}",
                "_raw": float(seg_score),
                "_rank_cold": rank_cold,
                "_rank_full": rank_full,
            })

        seg_df = pd.DataFrame(seg_rows).sort_values("_raw", ascending=False).reset_index(drop=True)
        best_seg = seg_df.iloc[0]

        p_col, d_col = st.columns([0.62, 1.5], gap="medium")
        with p_col:
            p_bytes = render_movie_poster_bytes(
                title=f"{active_movie['title']} ({active_movie['year']})",
                genres_str="|".join(active_movie["genres"]),
                year=str(active_movie["year"]),
                badge_text="Tayang perdana",
                badge_kind="new",
                custom_image_bytes=active_movie.get("poster_bytes"),
            )
            st.image(p_bytes, width="stretch", alt=f"Poster {active_movie['title']}")

        with d_col:
            genre_pills = "".join(f"<span class='mf-genre-pill'>{g}</span>" for g in active_movie["genres"])
            aligned_posters_html = _render_related_posters_html(aligned_meta)
            clip_mode_label = (
                "SENTENCE-BERT + CLIP IMAGE (POSTER DIUNGGAH)"
                if active_movie.get("poster_bytes")
                else "SENTENCE-BERT + CROSS-MODAL CLIP (TEKS KE POSTER)"
            )
            st.markdown(
                f"<div class='mf-genre-row'><span class='mf-new-flag'>RILIS BARU</span>{genre_pills}</div>"
                f"<h3 class='mf-detail-title' style='font-size:1.45rem'>{active_movie['title']} <span class='mf-year'>({active_movie['year']})</span></h3>"
                f"<p class='mf-detail-synopsis' style='margin-bottom:0.55rem'>{active_movie.get('synopsis', '')}</p>"
                f"<div class='mf-spec-label'>FILM KATALOG TERDEKAT ({clip_mode_label})</div>"
                f"{aligned_posters_html}",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        cmp1, cmp2 = st.columns(2, gap="medium")
        with cmp1:
            st.markdown(
                "<div class='mf-compare-card-orange'>"
                "<div class='mf-spec-label' style='color:#FDBA74'>STATUS ROUTING MAREC</div>"
                "<div style='font-size:1.25rem;font-weight:800;color:#FFFFFF;margin:0.2rem 0'>Jalur Cold-Start Aktif</div>"
                "<div style='font-size:0.8rem;color:#D5D9E2'>Belum ada histori klik, sehingga MARec otomatis memakai Metadata Alignment (Sentence-BERT). Saat interaksi penonton mulai terkumpul, bobot otomatis bergeser ke jalur Warm-Start.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with cmp2:
            st.markdown(
                "<div class='mf-compare-card-accent'>"
                "<div class='mf-spec-label' style='color:#FCA5A5'>TARGET AUDIENS UTAMA (MAREC)</div>"
                f"<div style='font-size:1.25rem;font-weight:800;color:#FFFFFF;margin:0.2rem 0'>{best_seg['Segmen Audiens']} · Skor {best_seg['Skor MARec']:.4f}</div>"
                f"<div style='font-size:0.8rem;color:#E2E5EC'>Langsung masuk <strong>Peringkat #{best_seg['_rank_cold']}</strong> di film baru & <strong>#{best_seg['_rank_full']}</strong> di katalog penuh (tanpa MARec/CF murni: 0.0000). Sudah tayang di Beranda.</div>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        st.caption("Prediksi distribusi otomatis ke seluruh segmen audiens penonton:")
        st.dataframe(
            seg_df[["Segmen Audiens", "Skor MARec", "Rank di Film Baru", "Rank di Seluruh Katalog"]],
            hide_index=True,
            width="stretch",
        )


# ==============================================================================
# TAB 3: EVALUASI (PERBANDINGAN WARM vs COLD + CONTOH PERHITUNGAN NYATA)
# ==============================================================================
def render_evaluation_tab(
    warm_engine_exact,
    warm_engine_time,
    X_train_warm_time,
    cold_split: dict,
    warm_data: dict,
    users: pd.DataFrame = None,
):
    movies = cold_split["movies"]

    st.markdown(
        "<div class='mf-section-bar' style='margin-top:0.35rem'>"
        "<div><span class='mf-bar-accent-red'></span><h3 class='mf-section-heading'>Perbandingan performa Warm-Start vs Cold-Start</h3></div>"
        "<p class='mf-section-sub'>Ringkasan hasil evaluasi penuh pada MovieLens 1M (6.040 user, 3.706 film)</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            "<div class='mf-compare-card-accent'>"
            "<div class='mf-spec-label' style='color:#FCA5A5'>WARM-START (6.040 USER · LOO)</div>"
            "<div style='font-size:1.6rem;font-weight:800;color:#FFFFFF;margin:0.15rem 0'>HR@10: 0.7381</div>"
            "<div style='font-size:0.84rem;color:#FDBA74;font-weight:600'>NDCG@10: 0.4732 (+12.4% vs Exact Eq. 11)</div>"
            "<div style='font-size:0.78rem;color:#A7AEBC;margin-top:0.25rem'>Exact Eq. 11: 0.6993 | Time: 0.7298 | Rating+Time: 0.7381</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            "<div class='mf-compare-card-orange'>"
            "<div class='mf-spec-label' style='color:#FDBA74'>ITEM COLD-START (741 FILM · 0 KLIK)</div>"
            "<div style='font-size:1.6rem;font-weight:800;color:#FFFFFF;margin:0.15rem 0'>HR@10: 0.2622</div>"
            "<div style='font-size:0.84rem;color:#FCA5A5;font-weight:600'>NDCG@10: 0.2718 (3.95x lipat vs Pure EASE)</div>"
            "<div style='font-size:0.78rem;color:#A7AEBC;margin-top:0.25rem'>BoW: 0.2399 | +SBERT: 0.2533 | +Cross-Modal CLIP: 0.2622</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            "<div class='mf-compare-card'>"
            "<div class='mf-spec-label' style='color:#D1D5DF'>USER COLD-START (1.208 USER · 0 KLIK)</div>"
            "<div style='font-size:1.6rem;font-weight:800;color:#FFFFFF;margin:0.15rem 0'>HR@10: 0.4934</div>"
            "<div style='font-size:0.84rem;color:#FDBA74;font-weight:600'>NDCG@10: 0.5117 (+2.1% vs Popularity)</div>"
            "<div style='font-size:0.78rem;color:#A7AEBC;margin-top:0.25rem'>Popularity Baseline: 0.4833 | Dual-MARec Demografi: 0.4934</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    # Helper grafik batang progresif dengan gradasi warna dari terendah -> tertinggi
    def _render_gradient_bars(title_str: str, rows_list: list[tuple[str, float, float]], max_scale: float):
        # Palet warna progresif (terendah: slate redup -> amber -> oranye -> tertinggi: gradasi merah-oranye)
        step_palettes = [
            ("#4B5563", "#374151"),
            ("#64748B", "#475569"),
            ("#B45309", "#92400E"),
            ("#D97706", "#B45309"),
            ("linear-gradient(90deg, #D9162A 0%, #EA580C 100%)", "linear-gradient(90deg, #EA580C 0%, #F59E0B 100%)"),
        ]
        n = len(rows_list)
        bars_html = []
        for idx_r, (m_name, hr_val, ndcg_val) in enumerate(rows_list):
            is_best = idx_r == n - 1
            pal_idx = min(len(step_palettes) - 1, int(round(idx_r * (len(step_palettes) - 1) / max(1, n - 1))))
            hr_bg, ndcg_bg = step_palettes[pal_idx]
            hr_w = max(4.0, min(100.0, (hr_val / max_scale) * 100.0))
            ndcg_w = max(4.0, min(100.0, (ndcg_val / max_scale) * 100.0))
            name_cls = "mf-rank-name mf-rank-name-best" if is_best else "mf-rank-name"
            best_badge = "<span class='mf-best-tag'>TERTINGGI</span>" if is_best else ""
            bars_html.append(
                "<div class='mf-rank-row'>"
                "<div class='mf-rank-head'>"
                f"<div class='{name_cls}'>{m_name}{best_badge}</div>"
                f"<div class='mf-rank-nums'>HR@10 <strong>{hr_val:.4f}</strong> · NDCG@10 <strong>{ndcg_val:.4f}</strong></div>"
                "</div>"
                f"<div class='mf-rank-track'><div class='mf-rank-fill' style='width:{hr_w:.1f}%;background:{hr_bg}'></div></div>"
                f"<div class='mf-rank-track mf-rank-track-sm'><div class='mf-rank-fill' style='width:{ndcg_w:.1f}%;background:{ndcg_bg}'></div></div>"
                "</div>"
            )
        st.markdown(f"**{title_str}**")
        st.markdown(
            "<div class='mf-rank-card'>"
            + "".join(bars_html)
            + "<div style='font-size:0.72rem;color:#8E95A5;margin-top:0.55rem'>Bar atas: HR@10 · Bar bawah: NDCG@10 · Warna menebal dari metode terendah ke tertinggi</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        _render_gradient_bars(
            "Warm-Start Leave-One-Out (6.040 User, 100 Negatif)",
            [
                ("1. EASE Baseline", 0.6656, 0.4067),
                ("2. Approx Eq. 11", 0.6959, 0.4195),
                ("3. Exact Eq. 11", 0.6993, 0.4211),
                ("4. Time-Aware Exact Eq. 11", 0.7298, 0.4585),
                ("5. Rating + Time-Aware Eq. 11", 0.7381, 0.4732),
            ],
            max_scale=0.80,
        )
    with ch2:
        _render_gradient_bars(
            "Item Cold-Start (741 Film Baru, 0 Klik Training)",
            [
                ("1. Pure EASE (CF Murni)", 0.0663, 0.0746),
                ("2. ItemKNN (Content-Based)", 0.1425, 0.1400),
                ("3. MARec Eq. 9 (BoW)", 0.2399, 0.2570),
                ("4. MARec + Sentence-BERT", 0.2533, 0.2699),
                ("5. MARec + SBERT + Cross-Modal CLIP", 0.2622, 0.2718),
            ],
            max_scale=0.30,
        )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    bench_df = pd.DataFrame([
        {"Skenario": "Item Cold-Start (741 film, 0 klik)", "Metode": "Pure EASE (CF Murni)", "HR@10": 0.0663, "NDCG@10": 0.0746},
        {"Skenario": "Item Cold-Start (741 film, 0 klik)", "Metode": "ItemKNN (Content-Based)", "HR@10": 0.1425, "NDCG@10": 0.1400},
        {"Skenario": "Item Cold-Start (741 film, 0 klik)", "Metode": "MARec Eq. 9 (BoW / TF-IDF)", "HR@10": 0.2399, "NDCG@10": 0.2570},
        {"Skenario": "Item Cold-Start (741 film, 0 klik)", "Metode": "MARec Eq. 9 + Sentence-BERT", "HR@10": 0.2533, "NDCG@10": 0.2699},
        {"Skenario": "Item Cold-Start (741 film, 0 klik)", "Metode": "MARec Eq. 9 + Sentence-BERT + Cross-Modal CLIP", "HR@10": 0.2622, "NDCG@10": 0.2718},
        {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "EASE Baseline", "HR@10": 0.6656, "NDCG@10": 0.4067},
        {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "MARec Modified SLIM Eq. 11 (Approx)", "HR@10": 0.6959, "NDCG@10": 0.4195},
        {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "MARec Modified SLIM Eq. 11 (Exact)", "HR@10": 0.6993, "NDCG@10": 0.4211},
        {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "Time-Aware Exact Eq. 11", "HR@10": 0.7298, "NDCG@10": 0.4585},
        {"Skenario": "Warm-Start (6.040 user, LOO 100 neg)", "Metode": "Rating + Time-Aware Exact Eq. 11", "HR@10": 0.7381, "NDCG@10": 0.4732},
        {"Skenario": "User Cold-Start (1.208 user baru, 0 klik)", "Metode": "Popularity Baseline", "HR@10": 0.4833, "NDCG@10": 0.5025},
        {"Skenario": "User Cold-Start (1.208 user baru, 0 klik)", "Metode": "Dual-MARec User Demografi", "HR@10": 0.4934, "NDCG@10": 0.5117},
    ])

    # Highlight heatmap gradasi per skenario (terendah = slate gelap -> amber -> oranye -> tertinggi = merah solid menyala)
    def _style_bench_table(df_in: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=df_in.index, columns=df_in.columns)
        for scen, grp in df_in.groupby("Skenario"):
            for col in ("HR@10", "NDCG@10"):
                vals = grp[col]
                vmin, vmax = float(vals.min()), float(vals.max())
                span = max(vmax - vmin, 1e-6)
                for idx_v, v in vals.items():
                    t = (float(v) - vmin) / span
                    if t >= 0.99:
                        styles.loc[idx_v, col] = "background-color: #C81427; color: #FFFFFF; font-weight: 800;"
                    elif t >= 0.65:
                        styles.loc[idx_v, col] = "background-color: #B8430C; color: #FFFFFF; font-weight: 700;"
                    elif t >= 0.30:
                        styles.loc[idx_v, col] = "background-color: #7C3A0B; color: #FEF3C7; font-weight: 600;"
                    else:
                        styles.loc[idx_v, col] = "background-color: #262C3A; color: #B6BCCB;"
            best_idx = grp["HR@10"].idxmax()
            styles.loc[best_idx, "Metode"] = "background-color: rgba(200, 20, 39, 0.22); color: #FFFFFF; font-weight: 700;"
        return styles

    st.dataframe(
        bench_df.style.apply(_style_bench_table, axis=None).format({"HR@10": "{:.4f}", "NDCG@10": "{:.4f}"}),
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        "<div class='mf-section-bar'>"
        "<div><span class='mf-bar-accent-orange'></span><h3 class='mf-section-heading'>Use-Case Example</h3></div>"
        "<p class='mf-section-sub'>Perbandingan peringkat target Ground Truth antara Exact Eq. 11 (Binary) dan Rating + Time-Aware Exact Eq. 11</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        u_sel_col, u_info_col = st.columns([0.95, 2.65], gap="large", vertical_alignment="center")
        with u_sel_col:
            eval_uid = int(
                st.number_input(
                    "Pilih ID Penonton MovieLens (1 - 6040)",
                    min_value=1,
                    max_value=6040,
                    value=25,
                    key="eval_tab_uid",
                )
            )

        test_df = warm_data["test_df"]
        u_row = test_df[test_df["UserID"] == eval_uid].iloc[0]
        u_idx = int(u_row["u_idx"])
        gt_i_idx = int(u_row["i_idx"])
        x_u_bin = warm_data["X_train_warm"][u_idx].toarray().flatten()
        x_u_time = X_train_warm_time[u_idx].toarray().flatten()
        negs_u = warm_data["neg_samples"][u_idx]

        watched_idx_u = np.where(x_u_bin > 0)[0]
        watched_movies_u = movies.iloc[watched_idx_u]
        genre_counts: dict[str, int] = {}
        for g_str in watched_movies_u["Genres"].dropna():
            for g in str(g_str).split("|"):
                g = g.strip()
                if g:
                    genre_counts[g] = genre_counts.get(g, 0) + 1
        top_genres = [g for g, _ in sorted(genre_counts.items(), key=lambda kv: -kv[1])[:3]]

        meta_parts = []
        if users is not None:
            u_meta_df = users[users["UserID"] == eval_uid]
            if not u_meta_df.empty:
                um = u_meta_df.iloc[0]
                meta_parts.append(GENDER_MAP.get(um["Gender"], str(um["Gender"])))
                meta_parts.append(AGE_MAP.get(int(um["Age"]), str(um["Age"])))
                meta_parts.append(OCCUPATION_MAP.get(int(um["Occupation"]), str(um["Occupation"])))
        meta_str = " · ".join(meta_parts) if meta_parts else f"User #{eval_uid}"
        genre_str = ", ".join(top_genres) if top_genres else "-"

        recent_titles = [
            f"{_normalize_movielens_title(r['TitleRaw'])} ({r['Year']})"
            for _, r in watched_movies_u.head(5).iterrows()
        ]
        recent_chips = "".join(f"<span class='mf-chip'>{t}</span>" for t in recent_titles)

        with u_info_col:
            st.markdown(
                "<div style='padding: 0.45rem 0 0.55rem 0'>"
                f"<div style='font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-bottom:0.48rem'>"
                f"Profil Penonton #{eval_uid} <span style='color:#9DA4B4;font-weight:500'>· {meta_str} ({len(watched_idx_u)} film ditonton)</span>"
                f"</div>"
                f"<div style='font-size:0.86rem;color:#D5D9E2;margin-bottom:0.68rem'>"
                f"Genre favorit: <strong style='color:#FDBA74'>{genre_str}</strong>"
                f"</div>"
                f"<div class='mf-watched-chips' style='margin-top:0;gap:0.45rem'>{recent_chips}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    loo_exact_df, rank_exact, hr_exact, ndcg_exact = warm_engine_exact.rank_user_loo_candidates(
        x_u=x_u_bin, pos_item_idx=gt_i_idx, neg_item_indices=negs_u, movies=movies, top_k=10
    )
    loo_time_df, rank_time, hr_time, ndcg_time = warm_engine_time.rank_user_loo_candidates(
        x_u=x_u_time, pos_item_idx=gt_i_idx, neg_item_indices=negs_u, movies=movies, top_k=10
    )

    rank_delta = rank_exact - rank_time
    delta_rank_html = (
        f"<div class='mf-eval-delta'>+{rank_delta} posisi lebih baik</div>"
        if rank_delta > 0
        else (f"<div class='mf-eval-delta-muted'>{rank_delta} posisi</div>" if rank_delta < 0 else "<div class='mf-eval-delta-muted'>Posisi sama</div>")
    )
    delta_hr_val = hr_time - hr_exact
    delta_hr_html = (
        f"<div class='mf-eval-delta'>{delta_hr_val:+.4f}</div>"
        if delta_hr_val > 0
        else "<div class='mf-eval-delta-muted'>Sama</div>"
    )
    delta_ndcg_val = ndcg_time - ndcg_exact
    delta_ndcg_html = (
        f"<div class='mf-eval-delta'>{delta_ndcg_val:+.4f}</div>"
        if delta_ndcg_val > 1e-4
        else (f"<div class='mf-eval-delta-muted'>{delta_ndcg_val:+.4f}</div>" if delta_ndcg_val < -1e-4 else "<div class='mf-eval-delta-muted'>Sama</div>")
    )

    c_before, c_after = st.columns(2, gap="large")
    with c_before:
        st.markdown("**Exact Eq. 11 (Binary)**")
        st.markdown(
            "<div class='mf-eval-mini-row'>"
            f"<div><div class='mf-spec-label'>RANK TARGET</div><div class='mf-eval-mini-val'>#{rank_exact}</div><div class='mf-eval-delta-muted'>dari 101 kandidat</div></div>"
            f"<div><div class='mf-spec-label'>HR@10</div><div class='mf-eval-mini-val'>{hr_exact:.4f}</div><div class='mf-eval-delta-muted'>baseline exact</div></div>"
            f"<div><div class='mf-spec-label'>NDCG@10</div><div class='mf-eval-mini-val'>{ndcg_exact:.4f}</div><div class='mf-eval-delta-muted'>baseline exact</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(loo_exact_df[["Rank", "Judul Film", "Skor Prediksi", "Status"]], hide_index=True, width="stretch")
    with c_after:
        st.markdown("**Rating + Time-Aware Exact Eq. 11**")
        st.markdown(
            "<div class='mf-eval-mini-row mf-eval-mini-row-accent'>"
            f"<div><div class='mf-spec-label' style='color:#FCA5A5'>RANK TARGET</div><div class='mf-eval-mini-val'>#{rank_time}</div>{delta_rank_html}</div>"
            f"<div><div class='mf-spec-label' style='color:#FCA5A5'>HR@10</div><div class='mf-eval-mini-val'>{hr_time:.4f}</div>{delta_hr_html}</div>"
            f"<div><div class='mf-spec-label' style='color:#FCA5A5'>NDCG@10</div><div class='mf-eval-mini-val'>{ndcg_time:.4f}</div>{delta_ndcg_html}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(loo_time_df[["Rank", "Judul Film", "Skor Prediksi", "Status"]], hide_index=True, width="stretch")
