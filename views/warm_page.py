"""
[UI TAB WARM-START] Halaman Rekomendasi Katalog Film Aktif (Warm-Start)
PIC: Ase (Warm-Start Item Recommendation)
"""

import numpy as np
import streamlit as st


def render_warm_tab(
    x_u: np.ndarray,
    selected_mode: str,
    selected_uid: int,
    warm_engine,
    movies,
    warm_data: dict,
    top_k: int = 10,
):
    st.subheader("🔥 Rekomendasi Film Populer / Katalog Aktif — Warm-Start")
    st.caption(
        "Tab ini dikelola oleh **Ase** menggunakan **Warm Leave-One-Out Split (`dataset/ml-1m/warm_split/`)**, "
        "di mana seluruh item katalog sudah memiliki histori klik pengguna."
    )

    if getattr(warm_engine, "is_placeholder", False):
        st.info(
            "🚧 **Mode Kerangka (Placeholder Warm Engine):** Saat ini menampilkan baseline awal. "
            "Ase tinggal mengimplementasikan model final Warm-Start (misal MARec Modified SLIM Eq. 10–11 "
            "atau Multi-VAE Eq. 7) di `src/warm_backbone.py` dan memperkaya tampilan di `views/warm_page.py`."
        )

    if x_u.sum() == 0:
        st.warning("Pilih minimal 1 film yang pernah ditonton pengguna di Sidebar kiri untuk melihat rekomendasi.")
        return

    warm_clicks = np.asarray(warm_data["X_train_warm"].sum(axis=0)).flatten()
    rec_df = warm_engine.recommend_warm_items(
        x_u=x_u,
        movies=movies,
        warm_item_clicks=warm_clicks,
        top_k=top_k,
    )

    if selected_mode == "User Asli MovieLens" and selected_uid is not None:
        test_df = warm_data["test_df"]
        user_test_row = test_df[test_df["UserID"] == selected_uid]
        if not user_test_row.empty:
            gt_mid = int(user_test_row.iloc[0]["MovieID"])
            gt_title = movies.loc[movies["MovieID"] == gt_mid, "TitleRaw"].values[0]
            st.markdown(f"**🎯 Target Klik Terakhir User (Leave-One-Out Test Ground Truth):** `{gt_title}` (`MovieID={gt_mid}`)")

    st.dataframe(rec_df, use_container_width=True, hide_index=True)
