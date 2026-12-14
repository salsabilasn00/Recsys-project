"""
Aplikasi Demo Utama — MARec (Metadata Alignment for Cold-Start & Warm-Start Recommendation)
Dataset: MovieLens 1M

Jalankan dengan:
    streamlit run app.py
"""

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
from views.cold_page import render_cold_tab
from views.warm_page import render_warm_tab

st.set_page_config(
    page_title="MARec MovieLens 1M Demo",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat MovieLens 1M, menghitung Alignment Matrix & melatih Backbone MARec...")
def initialize_system():
    movies, ratings, users, user2idx, movie2idx = load_movielens_1m()
    cold_split = build_cold_split(movies, ratings, seed=42, save_csv=False)
    warm_split = build_warm_split(movies, ratings, seed=42, save_csv=False)

    # Shared Pipeline: Tahap 2 (Embedding f^E = I) & Tahap 3 (Metadata Alignment G & D^R)
    embeddings = extract_item_embeddings(cold_split["movies"], max_tfidf_features=1000)
    G_blended = compute_blended_similarity(embeddings, delta=5.0)
    d_vec_cold, p_thresh, _ = compute_popularity_penalty_dr(
        cold_split["X_train"], beta=100.0, percentile=10.0, warm_mask=cold_split["warm_mask"]
    )

    # Branch 1: Cold-Start Engine (Eq. 9)
    cold_engine = MARecColdEngine(alpha=1.0, lambda1=500.0).fit(
        cold_split["X_train"], G_blended, d_vec_cold
    )

    # Branch 2: Warm-Start Engine (PIC: Ase)
    warm_engine = MARecWarmEngine().fit(warm_split["X_train_warm"], G_blended)

    return {
        "movies": cold_split["movies"],
        "user2idx": user2idx,
        "movie2idx": movie2idx,
        "cold_split": cold_split,
        "warm_split": warm_split,
        "G_blended": G_blended,
        "p_thresh": p_thresh,
        "cold_engine": cold_engine,
        "warm_engine": warm_engine,
    }


def main():
    st.title("🎬 MARec: Metadata Alignment Recommender System")
    st.markdown(
        "**Implementasi Terpadu Skenario Cold-Start & Warm-Start pada Dataset MovieLens 1M**  \n"
        "*Referensi: Monteil et al. (Amazon Machine Learning, 2024)*"
    )

    state = initialize_system()
    movies = state["movies"]
    num_items = len(movies)

    # ================= SIDEBAR: INPUT QUERY USER =================
    with st.sidebar:
        st.header("👤 Input Profil / Query User")
        mode = st.radio(
            "Pilih Mode Input:",
            ["Simulasi Pilih Film Sendiri", "User Asli MovieLens"],
        )
        top_k = st.slider("Jumlah Rekomendasi (Top-K)", min_value=5, max_value=25, value=10, step=5)

        x_u = np.zeros(num_items, dtype=np.float32)
        selected_uid = None

        if mode == "Simulasi Pilih Film Sendiri":
            warm_movies_df = movies[movies["ColdSplitRole"] == "train_warm"]
            options = warm_movies_df["TitleRaw"].tolist()
            default_picks = [t for t in ["Toy Story (1995)", "Bug's Life, A (1998)"] if t in options]
            chosen_titles = st.multiselect(
                "Pilih film yang pernah ditonton:",
                options=options,
                default=default_picks,
            )
            chosen_idx = warm_movies_df[warm_movies_df["TitleRaw"].isin(chosen_titles)]["i_idx"].values
            x_u[chosen_idx] = 1.0
        else:
            selected_uid = st.number_input("Masukkan UserID (1 - 6040):", min_value=1, max_value=6040, value=25)
            u_idx = state["user2idx"][int(selected_uid)]
            x_u = state["cold_split"]["X_train"][u_idx].toarray().flatten()
            watched_df = movies.iloc[np.where(x_u > 0)[0]][["TitleRaw", "Genres"]]
            st.caption(f"Total histori tontonan Warm User #{selected_uid}: **{len(watched_df)} film**")
            st.dataframe(watched_df.head(15), use_container_width=True, hide_index=True)

    # ================= TABS UTAMA =================
    tab_cold, tab_warm, tab_arch = st.tabs([
        "❄️ Cold-Start Recommendation",
        "🔥 Warm-Start Recommendation (Ase)",
        "🧩 Arsitektur & Pembagian Data",
    ])

    with tab_cold:
        render_cold_tab(
            x_u=x_u,
            selected_mode=mode,
            selected_uid=selected_uid,
            cold_engine=state["cold_engine"],
            cold_split=state["cold_split"],
            G_blended=state["G_blended"],
            top_k=top_k,
        )

    with tab_warm:
        render_warm_tab(
            x_u=x_u,
            selected_mode=mode,
            selected_uid=selected_uid,
            warm_engine=state["warm_engine"],
            movies=movies,
            warm_data=state["warm_split"],
            top_k=top_k,
        )

    with tab_arch:
        st.subheader("Arsitektur Shared Pipeline MARec (1 Pipeline Alignment, 2 Backbone)")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                "#### ❄️ Skenario Cold-Start\n"
                "- **Folder Data:** `dataset/ml-1m/cold_split/`\n"
                "- **Protokol Split (Sec. 4.1):** Item-based split — **60% Warm Train** (2.224 film), "
                "**20% Cold Val** (741 film, 0 klik), **20% Cold Test** (741 film, 0 klik).\n"
                "- **Backbone:** MARec EASE Full Closed-Form (**Persamaan 8 & 9**)."
            )
        with col2:
            st.markdown(
                "#### 🔥 Skenario Warm-Start (PIC: Ase)\n"
                "- **Folder Data:** `dataset/ml-1m/warm_split/`\n"
                "- **Protokol Split (Sec. 4.1 & Tabel 2):** Temporal Leave-One-Out — klik terakhir jadi `test`, "
                "klik kedua terakhir jadi `val`, sisanya `train` + `100 negative samples` per user.\n"
                "- **Backbone:** MARec Modified SLIM (**Persamaan 10 & 11**) / Multi-VAE (**Persamaan 7**)."
            )


if __name__ == "__main__":
    main()
