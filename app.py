"""
MARECFLIX — Demo Platform Streaming Rekomendasi Film Berbasis MARec (MovieLens 1M)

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
from src.poster_generator import render_movie_poster_bytes
from views.cold_page import render_cold_row
from views.warm_page import render_warm_row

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
    page_title="MARECFLIX — Smart Movie Streaming",
    page_icon=":material/smart_display:",
    layout="wide",
)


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


@st.dialog("Rilis film baru ke katalog MARECFLIX", width="medium")
def open_release_studio_dialog(genre_names: list[str]):
    st.caption(
        "Simulasikan film yang baru saja rilis hari ini (0 penonton) dan lihat apakah sistem langsung "
        "merekomendasikannya ke beranda pengguna."
    )
    with st.form("studio_new_movie_form"):
        new_title = st.text_input("Judul film baru", value="Galaxy Toy Odyssey")
        default_g = [g for g in ["Animation", "Adventure", "Sci-Fi"] if g in genre_names]
        new_genres = st.multiselect("Genre film", options=genre_names, default=default_g)
        new_year = int(st.number_input("Tahun rilis", min_value=1920, max_value=2026, value=1999))
        submitted = st.form_submit_button(
            "Rilis film sekarang",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
        )

    if submitted:
        if new_title.strip() and len(new_genres) > 0:
            st.session_state["injected_movie"] = {
                "title": new_title.strip(),
                "genres": new_genres,
                "year": new_year,
            }
            st.rerun()


def main():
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

    # ================= SIDEBAR PENGATURAN DEMO =================
    with st.sidebar:
        st.header(":material/tune: Pengaturan profil")
        input_mode = st.segmented_control(
            "Sumber riwayat tontonan",
            options=["Pilih tontonan sendiri", "Profil penonton MovieLens"],
            default="Pilih tontonan sendiri",
        )
        if input_mode is None:
            input_mode = "Pilih tontonan sendiri"

        selected_uid = None
        if input_mode == "Profil penonton MovieLens":
            selected_uid = int(
                st.number_input("ID Penonton MovieLens (1 - 6040)", min_value=1, max_value=6040, value=25)
            )

        cards_per_row = st.segmented_control(
            "Jumlah rekomendasi ditampilkan",
            options=[5, 10, 15],
            default=5,
        )
        if cards_per_row is None:
            cards_per_row = 5

        st.space("small")
        if st.button(
            "Rilis film baru (0 penonton)",
            icon=":material/add_to_queue:",
            type="primary",
            width="stretch",
        ):
            open_release_studio_dialog(state["embeddings"]["genre_names"])

        if st.session_state["injected_movie"] is not None:
            if st.button("Hapus simulasi film baru", icon=":material/close:", width="stretch"):
                st.session_state["injected_movie"] = None
                st.rerun()

    # ================= HEADER BERANDA ALA NETFLIX =================
    h_left, h_right = st.columns([3, 1.3], vertical_alignment="center")
    with h_left:
        st.title(":material/smart_display: MARECFLIX")
        st.caption(
            "Masukkan film yang pernah kamu tonton, dan dapatkan rekomendasi film baru maupun film populer yang selaras dengan seleramu."
        )
    with h_right:
        category_filter = st.segmented_control(
            "Kategori beranda",
            options=["Semua", "Baru rilis", "Populer"],
            default="Semua",
            label_visibility="collapsed",
        )
        if category_filter is None:
            category_filter = "Semua"

    # ================= PANEL INPUT RIWAYAT TONTONAN USER =================
    x_u = np.zeros(num_items, dtype=np.float32)

    with st.container(border=True):
        if input_mode == "Pilih tontonan sendiri":
            st.markdown("#### :material/history: Film apa saja yang pernah kamu tonton?")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Coba paket selera cepat:")
                for preset_name, preset_list in PRESET_WATCHLISTS.items():
                    if st.button(preset_name, key=f"preset_{preset_name}"):
                        st.session_state["watchlist_titles"] = [
                            t for t in preset_list if t in selectable_set
                        ]
                        st.rerun()

            chosen_titles = st.multiselect(
                "Cari dan pilih film dari katalog yang pernah kamu tonton",
                options=selectable_titles,
                key="watchlist_titles",
                placeholder="Ketik judul film, misalnya Toy Story, Matrix, Titanic...",
            )
            chosen_rows = warm_catalog_df[warm_catalog_df["TitleRaw"].isin(chosen_titles)]
            x_u[chosen_rows["i_idx"].values] = 1.0
            watched_preview_df = chosen_rows
        else:
            u_idx = state["user2idx"][selected_uid]
            x_u = state["cold_split"]["X_train"][u_idx].toarray().flatten()
            watched_preview_df = movies.iloc[np.where(x_u > 0)[0]]
            st.markdown(
                f"#### :material/person: Riwayat tontonan Penonton #{selected_uid} "
                f"(:green-badge[{len(watched_preview_df)} film pernah ditonton])"
            )

        # Tampilkan strip poster mini dari film yang pernah ditonton user
        if len(watched_preview_df) > 0:
            preview_items = watched_preview_df.head(6)
            cols = st.columns(6)
            for col, (_, w_row) in zip(cols, preview_items.iterrows()):
                with col:
                    w_poster = render_movie_poster_bytes(
                        title=w_row["TitleRaw"],
                        genres_str=w_row["Genres"],
                        year=w_row["Year"],
                        badge_text="DITONTON",
                        badge_kind="watched",
                    )
                    st.image(
                        w_poster,
                        width="stretch",
                        alt=f"Poster riwayat tontonan {w_row['TitleRaw']}",
                    )
            if len(watched_preview_df) > 6:
                st.caption(f"Menampilkan 6 dari total {len(watched_preview_df)} film dalam riwayat tontonan.")

    if x_u.sum() == 0:
        st.info(
            "Pilih minimal 1 film yang pernah kamu tonton di atas agar MARECFLIX dapat menyusun rekomendasi untukmu.",
            title="Mulai pilih tontonanmu",
            icon=":material/movie:",
        )
        return

    st.space("small")

    def add_movie_to_watchlist(movie_title: str):
        if movie_title in selectable_set and movie_title not in st.session_state["watchlist_titles"]:
            st.session_state["watchlist_titles"] = [*st.session_state["watchlist_titles"], movie_title]

    # ================= BARIS REKOMENDASI POSTER =================
    if category_filter in ("Semua", "Baru rilis"):
        render_cold_row(
            x_u=x_u,
            selected_mode=input_mode,
            selected_uid=selected_uid,
            cold_engine=state["cold_engine"],
            cold_split=state["cold_split"],
            embeddings=state["embeddings"],
            G_blended=state["G_blended"],
            top_k=int(cards_per_row),
            injected_movie=st.session_state["injected_movie"],
        )

    if category_filter == "Semua":
        st.space("small")

    if category_filter in ("Semua", "Populer"):
        render_warm_row(
            x_u=x_u,
            warm_engine=state["warm_engine"],
            movies=movies,
            warm_data=state["warm_split"],
            top_k=int(cards_per_row),
            on_add_watch_callback=add_movie_to_watchlist if input_mode == "Pilih tontonan sendiri" else None,
        )


if __name__ == "__main__":
    main()
