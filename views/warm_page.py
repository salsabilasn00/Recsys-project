"""
Komponen Baris Rekomendasi "Populer & Cocok Untukmu" (Warm Catalog Movies)
Menampilkan kartu poster film katalog aktif bergaya platform streaming (MARECFLIX).
"""

import numpy as np
import streamlit as st

from src.poster_generator import render_movie_poster_bytes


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
        st.markdown(f"**Skor relevansi:** `{movie_row['Skor Prediksi']:.4f}`")
        st.caption("Direkomendasikan dari pola penonton lain yang menyukai film-film di riwayat tontonanmu.")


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
        "Film-film favorit di katalog yang paling sering ditonton bersama dengan riwayat tontonan pilihanmu."
    )

    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()
    rec_df = warm_engine.recommend_warm_items(
        x_u=x_u,
        movies=movies,
        warm_item_clicks=warm_clicks,
        top_k=top_k,
    )

    with st.grid(5):
        for _, row in rec_df.iterrows():
            row_dict = row.to_dict()
            mid = int(row_dict["MovieID"])
            clean_title = str(row_dict["Judul Film"]).split("(")[0].strip()
            short_title = clean_title if len(clean_title) <= 26 else clean_title[:24] + "…"
            short_genre = " • ".join(str(row_dict["Genre"]).split("|")[:2])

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
                st.caption(f":orange-badge[{row_dict['Jumlah Klik Historis']:,} penonton]")
                st.caption(short_genre)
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
