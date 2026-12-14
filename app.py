"""
MARECFLIX: Platform Katalog Film Berbasis MARec (MovieLens 1M)

Jalankan dengan:
    streamlit run app.py
"""

import os
import pickle
import numpy as np
import streamlit as st

from src.data_loader import load_movielens_1m, build_cold_split, build_warm_split
from src.alignment import (
    extract_item_embeddings,
    compute_blended_similarity,
    compute_popularity_penalty_dr,
)
from src.cold_backbone import MARecColdEngine
from src.warm_backbone import MARecWarmEngine
from views.unified_page import render_unified_row

CACHE_DIR = "models"
DATA_BUNDLE_CACHE = os.path.join(CACHE_DIR, "ml1m_data_bundle.pkl")
G_CACHE_PATH = os.path.join(CACHE_DIR, "g_blended_ml1m.npy")
COLD_CACHE_PATH = os.path.join(CACHE_DIR, "cold_marec_ml1m.npz")
WARM_THETA_CACHE = os.path.join(CACHE_DIR, "warm_theta_ml1m.npy")

PRESET_WATCHLISTS = {
    "Animasi & Keluarga": [
        "Toy Story (1995)",
        "Bug's Life, A (1998)",
        "Aladdin (1992)",
        "Lion King, The (1994)",
    ],
    "Sci-Fi & Action": [
        "Matrix, The (1999)",
        "Terminator 2: Judgment Day (1991)",
        "Jurassic Park (1993)",
        "Star Wars: Episode IV - A New Hope (1977)",
    ],
    "Drama & Romantis": [
        "Titanic (1997)",
        "Forrest Gump (1994)",
        "Good Will Hunting (1997)",
        "Sleepless in Seattle (1993)",
    ],
    "Thriller & Kejahatan": [
        "Silence of the Lambs, The (1991)",
        "Pulp Fiction (1994)",
        "Seven (Se7en) (1995)",
        "Usual Suspects, The (1995)",
    ],
}

st.set_page_config(
    page_title="MARECFLIX: Katalog Film",
    layout="wide",
    initial_sidebar_state="collapsed",
)

EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.mf-masthead {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 0.65rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid #2B2824;
    flex-wrap: wrap;
}
.mf-brand {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.35rem;
    line-height: 1;
    letter-spacing: 0.01em;
    color: #F2EFE9;
    margin: 0;
}
.mf-brand-dot {
    color: #D95D39;
}
.mf-tagline {
    color: #A8A298;
    font-size: 0.9rem;
    margin: 0;
}
.mf-kicker {
    font-size: 0.8rem;
    font-weight: 600;
    color: #D95D39;
    margin-bottom: 0.3rem;
}
.mf-spotlight-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.15rem;
    line-height: 1.1;
    font-weight: 400;
    color: #F2EFE9;
    margin: 0 0 0.4rem 0;
}
.mf-year {
    color: #A8A298;
    font-size: 1.4rem;
}
.mf-meta-line {
    color: #C7C0B4;
    font-size: 0.88rem;
    margin: 0 0 0.45rem 0;
}
.mf-reason-lead {
    color: #E2DDD4;
    font-size: 0.96rem;
    line-height: 1.5;
    margin: 0 0 0.95rem 0;
}
.mf-section-heading {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 1.65rem;
    font-weight: 400;
    color: #F2EFE9;
    margin: 1.25rem 0 0.55rem 0;
}
.mf-card-title {
    font-weight: 600;
    font-size: 0.94rem;
    line-height: 1.3;
    color: #F2EFE9;
    margin: 0.35rem 0 0.2rem 0;
    min-height: 2.45rem;
}
.mf-card-meta {
    color: #C7C0B4;
    font-size: 0.78rem;
    margin: 0 0 0.2rem 0;
}
.mf-card-reason {
    color: #9E988E;
    font-size: 0.78rem;
    line-height: 1.35;
    margin: 0 0 0.5rem 0;
}
.mf-new-flag {
    display: inline-block;
    background: #D94426;
    color: #FFFBF7;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.14rem 0.45rem;
    border-radius: 3px;
    margin-right: 0.35rem;
    vertical-align: middle;
}
.mf-detail-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.65rem 0 0.75rem 0;
}
.mf-detail-cell {
    background: #1B1916;
    border: 1px solid #2B2824;
    border-radius: 5px;
    padding: 0.45rem 0.6rem;
}
.mf-detail-label {
    color: #9E988E;
    font-size: 0.7rem;
    margin-bottom: 0.15rem;
}
.mf-detail-value {
    color: #F2EFE9;
    font-size: 0.88rem;
    font-weight: 600;
}
.mf-detail-synopsis {
    color: #DDD7CD;
    font-size: 0.9rem;
    line-height: 1.5;
    margin: 0.45rem 0 0.6rem 0;
}
.mf-detail-reason-box {
    background: #1B1916;
    border: 1px solid #2B2824;
    border-radius: 5px;
    padding: 0.6rem 0.75rem;
    margin-top: 0.35rem;
}
.mf-watched-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.4rem;
}
.mf-chip {
    background: #23201C;
    border: 1px solid #332F2A;
    color: #DDD7CD;
    padding: 0.22rem 0.6rem;
    border-radius: 4px;
    font-size: 0.8rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    transition: border-color 150ms ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #46403A;
}

button:focus-visible, input:focus-visible, select:focus-visible {
    outline: 2px solid #D95D39 !important;
    outline-offset: 2px !important;
}

@media (prefers-reduced-motion: reduce) {
    div[data-testid="stVerticalBlockBorderWrapper"] {
        transition: none;
    }
}
</style>
"""


@st.cache_resource(show_spinner="Menyiapkan katalog film MARECFLIX...")
def initialize_system():
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(DATA_BUNDLE_CACHE):
        with open(DATA_BUNDLE_CACHE, "rb") as f:
            bundle = pickle.load(f)
        user2idx = bundle["user2idx"]
        movie2idx = bundle["movie2idx"]
        cold_split = bundle["cold_split"]
        warm_split = bundle["warm_split"]
    else:
        movies, ratings, _, user2idx, movie2idx = load_movielens_1m()
        cold_split = build_cold_split(movies, ratings, seed=42, save_csv=False)
        warm_split = build_warm_split(movies, ratings, seed=42, save_csv=False)
        with open(DATA_BUNDLE_CACHE, "wb") as f:
            pickle.dump(
                {
                    "user2idx": user2idx,
                    "movie2idx": movie2idx,
                    "cold_split": cold_split,
                    "warm_split": warm_split,
                },
                f,
            )

    embeddings = extract_item_embeddings(cold_split["movies"], max_tfidf_features=1000)

    if os.path.exists(G_CACHE_PATH):
        G_blended = np.load(G_CACHE_PATH)
    else:
        G_blended = compute_blended_similarity(embeddings, delta=5.0)
        np.save(G_CACHE_PATH, G_blended)

    d_vec_cold, _, _ = compute_popularity_penalty_dr(
        cold_split["X_train"], beta=100.0, percentile=10.0, warm_mask=cold_split["warm_mask"]
    )

    cold_engine = MARecColdEngine(alpha=1.0, lambda1=500.0, beta=100.0).fit(
        cold_split["X_train"], G_blended, d_vec_cold, cache_path=COLD_CACHE_PATH
    )

    warm_engine = MARecWarmEngine()
    if os.path.exists(WARM_THETA_CACHE) and getattr(warm_engine, "is_placeholder", False):
        warm_engine.Theta_warm = np.load(WARM_THETA_CACHE)
    else:
        warm_engine.fit(warm_split["X_train_warm"], G_blended)
        if getattr(warm_engine, "Theta_warm", None) is not None and getattr(warm_engine, "is_placeholder", False):
            np.save(WARM_THETA_CACHE, warm_engine.Theta_warm)

    return {
        "movies": cold_split["movies"],
        "user2idx": user2idx,
        "movie2idx": movie2idx,
        "cold_split": cold_split,
        "warm_split": warm_split,
        "embeddings": embeddings,
        "G_blended": G_blended,
        "cold_engine": cold_engine,
        "warm_engine": warm_engine,
    }


@st.dialog("Rilis film baru ke katalog", width="medium")
def open_release_studio_dialog(genre_names: list[str]):
    st.caption(
        "Tambahkan film baru yang belum memiliki penonton, lalu lihat apakah sistem langsung menampilkannya di beranda."
    )
    with st.form("studio_new_movie_form"):
        new_title = st.text_input("Judul film", placeholder="Misalnya: Galaxy Toy Odyssey")
        default_g = [g for g in ["Animation", "Adventure", "Sci-Fi"] if g in genre_names]
        new_genres = st.multiselect("Genre", options=genre_names, default=default_g)
        new_year = int(st.number_input("Tahun rilis", min_value=1920, max_value=2026, value=1999))
        submitted = st.form_submit_button("Tambahkan ke katalog", type="primary", width="stretch")

    if submitted:
        if not new_title.strip():
            st.warning("Isi judul film terlebih dahulu.")
        elif len(new_genres) == 0:
            st.warning("Pilih minimal satu genre.")
        else:
            st.session_state["injected_movie"] = {
                "title": new_title.strip(),
                "genres": new_genres,
                "year": new_year,
            }
            st.rerun()


def main():
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)

    state = initialize_system()
    movies = state["movies"]
    num_items = len(movies)
    warm_catalog_df = movies[movies["ColdSplitRole"] == "train_warm"]
    selectable_titles = warm_catalog_df["TitleRaw"].tolist()
    selectable_set = set(selectable_titles)

    if "watchlist_titles" not in st.session_state:
        st.session_state["watchlist_titles"] = [
            t for t in PRESET_WATCHLISTS["Animasi & Keluarga"] if t in selectable_set
        ]
    if "injected_movie" not in st.session_state:
        st.session_state["injected_movie"] = None

    # Terapkan penambahan film dari tombol "Tandai ditonton" SEBELUM multiselect dibuat
    pending_movie = st.session_state.pop("pending_add_movie", None)
    if pending_movie and pending_movie in selectable_set and pending_movie not in st.session_state["watchlist_titles"]:
        st.session_state["watchlist_titles"] = [*st.session_state["watchlist_titles"], pending_movie]

    with st.sidebar:
        st.markdown("### Pengaturan")
        input_mode = st.segmented_control(
            "Sumber riwayat",
            options=["Pilih tontonan sendiri", "Profil penonton MovieLens"],
            default="Pilih tontonan sendiri",
        )
        if input_mode is None:
            input_mode = "Pilih tontonan sendiri"

        selected_uid = None
        if input_mode == "Profil penonton MovieLens":
            selected_uid = int(
                st.number_input("ID Penonton (1 - 6040)", min_value=1, max_value=6040, value=25)
            )

        cards_per_row = st.segmented_control(
            "Jumlah rekomendasi",
            options=[5, 9, 13],
            default=9,
        )
        if cards_per_row is None:
            cards_per_row = 9

        st.space("small")
        if st.button("Rilis film baru", type="primary", width="stretch"):
            open_release_studio_dialog(state["embeddings"]["genre_names"])

        if st.session_state["injected_movie"] is not None:
            inj = st.session_state["injected_movie"]
            st.caption(f"Tayang perdana aktif: {inj['title']} ({inj['year']})")
            if st.button("Hapus film rilis baru", width="stretch"):
                st.session_state["injected_movie"] = None
                st.rerun()

    # Masthead editorial
    st.markdown(
        "<div class='mf-masthead'>"
        "<h1 class='mf-brand'>MARECFLIX<span class='mf-brand-dot'>.</span></h1>"
        "<p class='mf-tagline'>Katalog film personal dari 3.706 judul MovieLens 1M</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Panel riwayat tontonan ringkas (tidak memakan ruang poster di atas layar)
    x_u = np.zeros(num_items, dtype=np.float32)

    with st.container(border=True):
        if input_mode == "Pilih tontonan sendiri":
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Paket selera:")
                for preset_name, preset_list in PRESET_WATCHLISTS.items():
                    if st.button(preset_name, key=f"preset_{preset_name}"):
                        st.session_state["watchlist_titles"] = [
                            t for t in preset_list if t in selectable_set
                        ]
                        st.rerun()

            chosen_titles = st.multiselect(
                "Film yang pernah kamu tonton",
                options=selectable_titles,
                key="watchlist_titles",
                placeholder="Ketik judul film seperti Toy Story, Matrix, atau Titanic",
            )
            chosen_rows = warm_catalog_df[warm_catalog_df["TitleRaw"].isin(chosen_titles)]
            x_u[chosen_rows["i_idx"].values] = 1.0
        else:
            u_idx = state["user2idx"][selected_uid]
            x_u = state["cold_split"]["X_train"][u_idx].toarray().flatten()
            watched_preview_df = movies.iloc[np.where(x_u > 0)[0]]
            st.markdown(f"**Riwayat Penonton #{selected_uid}** ({len(watched_preview_df)} film ditonton)")
            chips_html = "".join(
                f"<span class='mf-chip'>{t}</span>" for t in watched_preview_df["TitleRaw"].head(8).tolist()
            )
            extra = len(watched_preview_df) - 8
            if extra > 0:
                chips_html += f"<span class='mf-chip'>+{extra} lainnya</span>"
            st.markdown(f"<div class='mf-watched-chips'>{chips_html}</div>", unsafe_allow_html=True)

    if x_u.sum() == 0:
        st.info("Pilih minimal satu film di atas agar katalog dapat menyusun rekomendasi untukmu.")
        return

    st.space("small")

    def add_movie_to_watchlist(movie_title: str):
        if movie_title in selectable_set and movie_title not in st.session_state["watchlist_titles"]:
            st.session_state["pending_add_movie"] = movie_title

    render_unified_row(
        x_u=x_u,
        warm_engine=state["warm_engine"],
        cold_engine=state["cold_engine"],
        cold_split=state["cold_split"],
        warm_data=state["warm_split"],
        embeddings=state["embeddings"],
        G_blended=state["G_blended"],
        top_k=int(cards_per_row),
        selected_mode=input_mode,
        selected_uid=selected_uid,
        injected_movie=st.session_state["injected_movie"],
        on_add_watch_callback=add_movie_to_watchlist if input_mode == "Pilih tontonan sendiri" else None,
    )


if __name__ == "__main__":
    main()
