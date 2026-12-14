"""
[UI TAB COLD-START] Halaman Rekomendasi Item Baru (Cold-Start)
PIC: Cold-Start Item Recommendation
"""

import numpy as np
import pandas as pd
import streamlit as st


def render_cold_tab(
    x_u: np.ndarray,
    selected_mode: str,
    selected_uid: int,
    cold_engine,
    cold_split: dict,
    G_blended: np.ndarray,
    top_k: int = 10,
):
    st.subheader("❄️ Rekomendasi Film Baru — Cold-Start (MARec EASE Closed-Form, Eq. 9)")
    st.caption(
        "Seluruh film yang direkomendasikan di tab ini adalah **Item Cold-Start (Test Split: 741 film)** "
        "yang memiliki **0 klik / 0 penonton** pada saat pelatihan model."
    )

    movies = cold_split["movies"]
    test_cold_items = cold_split["test_cold_items"]

    if x_u.sum() == 0:
        st.warning("Pilih minimal 1 film yang pernah ditonton pengguna di Sidebar kiri untuk melihat rekomendasi.")
        return

    rec_df = cold_engine.recommend_cold_items(
        x_u=x_u,
        movies=movies,
        cold_item_indices=test_cold_items,
        G=G_blended,
        top_k=top_k,
    )

    # Jika mode User Asli MovieLens, tandai apakah film cold-start tsb benar-benar ditonton di Ground Truth Test
    if selected_mode == "User Asli MovieLens" and selected_uid is not None:
        u_idx = selected_uid - 1
        gt_indices = set(cold_split["X_test_cold"][u_idx].indices)
        movie2idx = dict(zip(movies["MovieID"], movies["i_idx"]))
        rec_df["Ground Truth Test"] = [
            "✅ HIT!" if movie2idx[mid] in gt_indices else "—"
            for mid in rec_df["MovieID"]
        ]

        hits = sum(1 for v in rec_df["Ground Truth Test"] if "HIT" in v)
        num_gt = len(gt_indices)
        hr_k = hits / min(top_k, num_gt) if num_gt > 0 else 0.0

        c1, c2, c3 = st.columns(3)
        c1.metric("Kandidat Film Cold-Start", f"{len(test_cold_items)} Film (0 Klik Train)")
        c2.metric(f"Ground Truth Hits (@{top_k})", f"{hits} / {num_gt} Film")
        c3.metric(f"User HR@{top_k}", f"{hr_k:.4f}")

    st.dataframe(rec_df, use_container_width=True, hide_index=True)

    with st.expander("📐 Ringkasan Hasil Benchmark Evaluasi Cold-Start (MovieLens 1M)"):
        bench_df = pd.DataFrame([
            {"Metode": "Pure EASE (CF Murni, alpha=0)", "HR@10": 0.0663, "NDCG@10": 0.0746},
            {"Metode": "ItemKNN (Content-Based)", "HR@10": 0.1425, "NDCG@10": 0.1400},
            {"Metode": "MARec Full Closed-Form (Eq. 9 - Proposed)", "HR@10": 0.2401, "NDCG@10": 0.2571},
        ])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
