"""
MARECFLIX: Platform Katalog Film Berbasis MARec (MovieLens 1M)
Navigasi top-bar 3 halaman:
1. Beranda  : Sisi Penonton (Hero langsung di atas, pencarian film, Baru Masuk Katalog, Pilihan Terbaik)
2. Studio   : Sisi Pengelola Katalog (rilis film baru ke katalog & inventaris 741 film baru)
3. Evaluasi : Perbandingan performa Warm-Start vs Cold-Start & contoh perhitungan nyata per user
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
from src.unified_backbone import MARecUnifiedEngine, UNIFIED_CACHE_PATH
from src.warm_backbone import (
    MARecWarmEngine,
    WARM_EXACT_CACHE,
    build_time_aware_interaction_matrix,
)
from src.user_cold_start import (
    AGE_MAP,
    GENDER_MAP,
    OCCUPATION_MAP,
    UserDemographicAligner,
)
from views.unified_page import (
    render_home_tab,
    render_studio_tab,
    render_evaluation_tab,
)

CACHE_DIR = "models"
DATA_BUNDLE_CACHE = os.path.join(CACHE_DIR, "ml1m_data_bundle_v2.pkl")
G_ST_CACHE_PATH = os.path.join(CACHE_DIR, "g_blended_st_xclip_ml1m.npy")

NAV_TABS = ["Beranda", "Studio", "Evaluasi"]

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

CINEMA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 100%;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
    padding-left: 2.4rem;
    padding-right: 2.4rem;
}

header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
section[data-testid="stSidebar"] {
    display: none !important;
}

/* Brand Logo & Top Navbar */
.mf-brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.58rem;
    height: 2.35rem;
    margin: -0.35rem 0 0 0;
    padding: 0;
}
.mf-brand-dot {
    width: 13px;
    height: 13px;
    border-radius: 50%;
    background: linear-gradient(135deg, #E5192E 0%, #FF6B2C 100%);
    box-shadow: 0 0 10px rgba(255, 107, 44, 0.65);
    display: inline-block;
    flex-shrink: 0;
}
.mf-brand {
    font-weight: 800;
    font-size: 2.15rem;
    line-height: 1;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0;
}
.mf-brand-accent {
    background: linear-gradient(90deg, #E5192E 0%, #FF7A2F 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.mf-nav-divider {
    height: 1px;
    background: linear-gradient(90deg, rgba(229,25,46,0.45) 0%, rgba(255,122,47,0.35) 35%, #20232C 100%);
    margin: 0.6rem 0 0.9rem 0;
}
.mf-active-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    background: #14161D;
    border: 1px solid #242836;
    border-radius: 8px;
    padding: 0.45rem 0.9rem;
    margin-bottom: 0.7rem;
    font-size: 0.8rem;
    color: #B6BCCB;
    flex-wrap: wrap;
}
.mf-active-strip strong {
    color: #FFFFFF;
}
.mf-active-pill {
    display: inline-block;
    background: rgba(255, 107, 44, 0.16);
    border: 1px solid rgba(255, 107, 44, 0.45);
    color: #FDBA74;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
}

/* Vibrant Crimson-Orange Buttons (WCAG AA >= 4.5:1 & Non-Text >= 3:1) */
button:not(:disabled),
select:not(:disabled),
summary,
[role="button"]:not([aria-disabled="true"]) {
    cursor: pointer;
}
button:disabled,
[aria-disabled="true"] {
    cursor: not-allowed;
}
div.stButton > button {
    border-radius: 7px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    min-height: 2.25rem !important;
    padding: 0.32rem 0.78rem !important;
    transition: transform 120ms ease, background-color 140ms ease, border-color 140ms ease, box-shadow 140ms ease !important;
}
div.stButton > button:active {
    transform: scale(0.98) !important;
}
div.stButton > button[kind="secondary"] {
    background-color: #161820 !important;
    border: 1px solid #5B6478 !important;
    color: #E2E5EC !important;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #202430 !important;
    border-color: #FF8A3D !important;
    color: #FFFFFF !important;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #D9162A 0%, #C9460E 100%) !important;
    border: 1px solid #FF8A3D !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(217, 22, 42, 0.28) !important;
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #BD1223 0%, #AE390A 100%) !important;
    border-color: #FDBA74 !important;
    box-shadow: 0 6px 18px rgba(201, 70, 14, 0.35) !important;
}

/* Full-Bleed Blurred Poster Hero */
.mf-hero-stage {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    border: 1px solid #2A2E3D;
    margin: 0.45rem 0 0.75rem 0;
    background: #12141A;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
}
.mf-hero-bg {
    position: absolute;
    inset: -24px;
    background-size: cover;
    background-position: center;
    filter: blur(24px) brightness(0.30) saturate(1.25);
    transform: scale(1.08);
    z-index: 0;
}
.mf-hero-content {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    gap: 1.8rem;
    padding: 1.6rem 2rem;
    background: linear-gradient(95deg, rgba(14,15,18,0.93) 0%, rgba(28,14,18,0.72) 52%, rgba(14,15,18,0.86) 100%);
    flex-wrap: wrap;
}
.mf-hero-poster {
    flex: 0 0 172px;
}
.mf-hero-poster img {
    width: 172px;
    height: 248px;
    object-fit: cover;
    border-radius: 9px;
    border: 1px solid rgba(255, 122, 47, 0.35);
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.65);
    display: block;
}
.mf-hero-info {
    flex: 1 1 320px;
    min-width: 0;
}
.mf-hero-title {
    font-size: clamp(1.35rem, 2.4vw, 2.15rem);
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 0.45rem 0 0.35rem 0;
}
.mf-year {
    color: #9DA4B4;
    font-weight: 500;
    font-size: 1.3rem;
}
.mf-hero-meta {
    color: #D5D9E2;
    font-size: 0.88rem;
    font-weight: 500;
    margin-bottom: 0.6rem;
}
.mf-hot-score {
    color: #FF8A3D;
    font-weight: 700;
}
.mf-hero-syn {
    color: #DCE0E8;
    font-size: 0.9rem;
    line-height: 1.55;
    max-width: 66ch;
    margin: 0;
}

/* Badges & Genre Pills */
.mf-genre-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.mf-genre-pill {
    display: inline-block;
    background: rgba(255, 107, 44, 0.14);
    border: 1px solid rgba(255, 122, 47, 0.38);
    color: #FDBA74;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
}
.mf-new-flag {
    display: inline-block;
    background: linear-gradient(90deg, #D9162A 0%, #C9460E 100%);
    color: #FFFFFF;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.18rem 0.56rem;
    border-radius: 999px;
}
.mf-pop-flag {
    display: inline-block;
    background: rgba(229, 25, 46, 0.18);
    border: 1px solid rgba(229, 25, 46, 0.45);
    color: #FCA5A5;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
}

/* Section Headers with Crimson / Orange Accent Bars */
.mf-section-bar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin: 1.5rem 0 0.75rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid #202430;
    flex-wrap: wrap;
}
.mf-section-bar > div {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.mf-bar-accent-red {
    width: 4px;
    height: 1.15rem;
    border-radius: 3px;
    background: #E5192E;
    display: inline-block;
}
.mf-bar-accent-orange {
    width: 4px;
    height: 1.15rem;
    border-radius: 3px;
    background: linear-gradient(180deg, #FF6B2C 0%, #E5192E 100%);
    display: inline-block;
}
.mf-section-heading {
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #F4F4F6;
    margin: 0;
}
.mf-section-sub {
    color: #8E95A5;
    font-size: 0.8rem;
    margin: 0;
}

/* Borderless Cinema Poster Cards */
.mf-poster-card {
    margin-bottom: 0.35rem;
}
.mf-poster-frame {
    width: 100%;
    aspect-ratio: 2 / 3;
    overflow: hidden;
    border-radius: 9px;
    background: #16181D;
    border: 1px solid #232734;
    transition: transform 170ms ease, border-color 170ms ease, box-shadow 170ms ease;
}
.mf-poster-frame:hover {
    transform: translateY(-4px);
    border-color: #FF6B2C;
    box-shadow: 0 12px 26px rgba(229, 25, 46, 0.25);
}
.mf-poster-frame img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.mf-poster-title {
    font-weight: 600;
    font-size: 0.86rem;
    line-height: 1.28;
    color: #F4F4F6;
    margin-top: 0.45rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.mf-poster-sub {
    font-size: 0.74rem;
    color: #939AA9;
    margin-top: 0.12rem;
    margin-bottom: 0.3rem;
}
.mf-match-pill {
    color: #FF8A3D;
    font-weight: 600;
}
.mf-orange-dot {
    color: #FF6B2C;
    font-size: 0.72rem;
}

/* Right-Side Compact New Releases Panel (Distinct Warm Amber/Gold Accent) */
.st-key-new_releases_panel {
    background: #13161F;
    border: 1px solid #262C3C;
    border-radius: 12px;
    padding: 0.75rem 0.75rem 0.45rem 0.75rem;
}
.st-key-new_releases_panel div.stButton > button {
    min-height: 1.85rem !important;
    padding: 0.2rem 0.55rem !important;
    font-size: 0.75rem !important;
    border-radius: 6px !important;
}
.st-key-new_releases_panel div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #D97706 0%, #B45309 100%) !important;
    border: 1px solid #F59E0B !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(217, 119, 6, 0.22) !important;
}
.st-key-new_releases_panel div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #B45309 0%, #92400E 100%) !important;
    border-color: #FCD34D !important;
}
.st-key-new_releases_panel div.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid #3A4154 !important;
    color: #CBD2E1 !important;
}
.st-key-new_releases_panel div.stButton > button[kind="secondary"]:hover {
    background-color: #1F2433 !important;
    border-color: #F59E0B !important;
    color: #FFFFFF !important;
}
.mf-new-panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.55rem;
    margin-bottom: 0.55rem;
    border-bottom: 1px solid #242A3A;
}
.mf-new-panel-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}
.mf-new-panel-badge {
    font-size: 0.68rem;
    font-weight: 700;
    color: #FCD34D;
    background: rgba(217, 119, 6, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.4);
    border-radius: 999px;
    padding: 0.14rem 0.5rem;
}
.mf-new-item-row {
    display: flex;
    gap: 0.68rem;
    align-items: center;
    margin-bottom: 0.35rem;
}
.mf-new-thumb {
    flex: 0 0 58px;
    width: 58px;
    aspect-ratio: 2 / 3;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #2C3244;
    background: #111319;
}
.mf-new-thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.mf-new-meta {
    flex: 1 1 auto;
    min-width: 0;
}
.mf-new-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #F4F4F6;
    line-height: 1.22;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.mf-new-sub {
    font-size: 0.7rem;
    color: #FCD34D;
    margin-top: 0.12rem;
}
.mf-new-reason {
    font-size: 0.7rem;
    color: #9DA4B4;
    margin-top: 0.14rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Detail Dialog 2-Column Specs */
.mf-detail-title {
    font-size: clamp(1.25rem, 2vw, 1.8rem);
    font-weight: 800;
    line-height: 1.12;
    color: #FFFFFF;
    margin: 0.4rem 0 0.2rem 0;
}
.mf-detail-sub {
    color: #FDBA74;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.6rem;
}
.mf-detail-synopsis {
    color: #D5D9E2;
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 0 0 0.85rem 0;
}
.mf-spec-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.65rem 1.2rem;
    padding: 0.7rem 0;
    border-top: 1px solid #232631;
    border-bottom: 1px solid #232631;
    margin-bottom: 0.7rem;
}
.mf-spec-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #858C9E;
    margin-bottom: 0.1rem;
}
.mf-spec-val {
    font-size: 0.85rem;
    font-weight: 600;
    color: #F4F4F6;
}
.mf-watched-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.4rem;
}
.mf-chip {
    background: #1C1F29;
    border: 1px solid #2F3444;
    color: #D5D9E2;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
}
.mf-rel-strip {
    display: flex;
    gap: 0.7rem;
    margin-top: 0.55rem;
    flex-wrap: wrap;
}
.mf-rel-item {
    width: 92px;
    flex: 0 0 92px;
}
.mf-rel-poster {
    width: 92px;
    height: 132px;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #2A2F3E;
    background: #16181F;
}
.mf-rel-poster img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.mf-rel-title {
    font-size: 0.73rem;
    font-weight: 600;
    color: #F4F4F6;
    line-height: 1.25;
    margin-top: 0.32rem;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.mf-rel-year {
    font-size: 0.67rem;
    color: #8E95A5;
    margin-top: 0.08rem;
}
.mf-compare-card {
    background: #14161D;
    border: 1px solid #262B38;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.mf-compare-card-accent {
    background: linear-gradient(145deg, #241319 0%, #151720 100%);
    border: 1px solid #6E2231;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.mf-compare-card-orange {
    background: linear-gradient(145deg, #241812 0%, #151720 100%);
    border: 1px solid #75391E;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.mf-eval-mini-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.6rem;
    background: #14161D;
    border: 1px solid #262B38;
    border-radius: 9px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.65rem;
}
.mf-eval-mini-row-accent {
    background: linear-gradient(145deg, #231318 0%, #151720 100%);
    border-color: #6E2231;
}
.mf-eval-mini-val {
    font-size: 1.35rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
    margin-top: 0.15rem;
}
.mf-eval-delta {
    font-size: 0.72rem;
    font-weight: 600;
    color: #4ADE80;
    margin-top: 0.12rem;
}
.mf-eval-delta-muted {
    font-size: 0.72rem;
    color: #7E8596;
    margin-top: 0.12rem;
}
.mf-rank-card {
    background: #14161D;
    border: 1px solid #262B38;
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
}
.mf-rank-row {
    margin-bottom: 0.72rem;
}
.mf-rank-row:last-child {
    margin-bottom: 0;
}
.mf-rank-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    margin-bottom: 0.28rem;
}
.mf-rank-name {
    font-size: 0.83rem;
    font-weight: 600;
    color: #D5D9E2;
}
.mf-rank-name-best {
    color: #FFFFFF;
    font-weight: 700;
}
.mf-rank-nums {
    font-size: 0.78rem;
    color: #B6BCCB;
    font-variant-numeric: tabular-nums;
}
.mf-rank-nums strong {
    color: #FFFFFF;
}
.mf-rank-track {
    width: 100%;
    height: 9px;
    background: #1E222D;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 0.22rem;
}
.mf-rank-track-sm {
    height: 6px;
    margin-bottom: 0;
}
.mf-rank-fill {
    height: 100%;
    border-radius: 999px;
}
.mf-best-tag {
    display: inline-block;
    background: linear-gradient(90deg, #D9162A 0%, #C9460E 100%);
    color: #FFFFFF;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.08rem 0.42rem;
    border-radius: 999px;
    margin-left: 0.4rem;
    vertical-align: middle;
}

button:focus-visible, input:focus-visible, select:focus-visible {
    outline: 2px solid #FF8A3D !important;
    outline-offset: 2px !important;
}

@media (max-width: 900px) {
    .block-container {
        padding-left: 1.25rem;
        padding-right: 1.25rem;
    }
    .mf-hero-content {
        padding: 1.2rem 1.35rem;
        gap: 1.2rem;
    }
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    div.stButton > button {
        min-height: 44px !important;
    }
    .mf-hero-poster {
        flex: 0 0 132px;
    }
    .mf-hero-poster img {
        width: 132px;
        height: 192px;
    }
    .mf-spec-grid,
    .mf-eval-mini-row {
        grid-template-columns: 1fr;
    }
}

@media (prefers-reduced-motion: reduce) {
    .mf-poster-frame,
    div.stButton > button { transition: none !important; }
    .mf-poster-frame:hover,
    div.stButton > button:active { transform: none !important; }
}
</style>
"""


@st.cache_resource(show_spinner="Menyiapkan katalog film MARECFLIX...")
def initialize_system():
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(DATA_BUNDLE_CACHE):
        with open(DATA_BUNDLE_CACHE, "rb") as f:
            bundle = pickle.load(f)
        users = bundle["users"]
        user2idx = bundle["user2idx"]
        movie2idx = bundle["movie2idx"]
        cold_split = bundle["cold_split"]
        warm_split = bundle["warm_split"]
    else:
        movies, ratings, users, user2idx, movie2idx = load_movielens_1m()
        cold_split = build_cold_split(movies, ratings, seed=42, save_csv=False)
        warm_split = build_warm_split(movies, ratings, seed=42, save_csv=False)
        with open(DATA_BUNDLE_CACHE, "wb") as f:
            pickle.dump(
                {
                    "users": users,
                    "user2idx": user2idx,
                    "movie2idx": movie2idx,
                    "cold_split": cold_split,
                    "warm_split": warm_split,
                },
                f,
            )

    embeddings = extract_item_embeddings(cold_split["movies"], max_tfidf_features=1000, use_semantic=True)

    if os.path.exists(G_ST_CACHE_PATH):
        G_blended = np.load(G_ST_CACHE_PATH)
    else:
        G_blended = compute_blended_similarity(embeddings, delta=5.0, use_semantic=True, use_tags=False)
        np.save(G_ST_CACHE_PATH, G_blended)

    G_scale = float(np.percentile(G_blended, 99))
    G_norm = (G_blended / G_scale).astype(np.float32)

    d_vec_unified, _, _ = compute_popularity_penalty_dr(
        cold_split["X_train"], beta=0.03, percentile=10.0, warm_mask=cold_split["warm_mask"]
    )
    unified_engine = MARecUnifiedEngine(alpha=1.0, lambda1=500.0, beta=0.03).fit(
        cold_split["X_train"], G_norm, d_vec_unified, cache_path=UNIFIED_CACHE_PATH
    )

    warm_engine_exact = MARecWarmEngine(
        w0=1.0, w1=0.25, lambda1=300.0, gamma1=800.0, exact_wi=True, time_decay=0.0
    ).fit(warm_split["X_train_warm"], cache_path=WARM_EXACT_CACHE)

    X_train_warm_time = build_time_aware_interaction_matrix(
        warm_split["train_df"],
        warm_split["X_train_warm"].shape[0],
        warm_split["X_train_warm"].shape[1],
        decay_lambda=1.5,
        rating_power=0.5,
    )
    # Inference-time Rating + Time-Aware Query Weighting pada Theta_exact (HR@10=0.7381, NDCG@10=0.4732)
    warm_engine_time = warm_engine_exact

    user_aligner = UserDemographicAligner(delta=0.3, top_neighbors=250).fit(
        users, user2idx, cold_split["X_train"]
    )

    return {
        "movies": cold_split["movies"],
        "users": users,
        "user2idx": user2idx,
        "movie2idx": movie2idx,
        "cold_split": cold_split,
        "warm_split": warm_split,
        "embeddings": embeddings,
        "G_norm": G_norm,
        "G_scale": G_scale,
        "unified_engine": unified_engine,
        "warm_engine_exact": warm_engine_exact,
        "warm_engine_time": warm_engine_time,
        "X_train_warm_time": X_train_warm_time,
        "user_aligner": user_aligner,
    }


def _build_active_user_vector(state: dict, all_movies_df, num_items: int):
    account_mode = st.session_state["account_mode"]
    x_u = np.zeros(num_items, dtype=np.float32)
    is_user_cold_start = False
    demo_label = ""

    if account_mode == "Akun Saya":
        chosen_titles = st.session_state["watchlist_titles"]
        chosen_rows = all_movies_df[all_movies_df["TitleRaw"].isin(chosen_titles)]
        x_u[chosen_rows["i_idx"].values] = 1.0
        profile_desc = f"Akun Saya ({len(chosen_rows)} film ditonton)"
    else:
        g_c = st.session_state["demo_gender"]
        a_c = st.session_state["demo_age"]
        o_c = st.session_state["demo_occ"]
        demo_label = f"{GENDER_MAP[g_c]}, {AGE_MAP[a_c]}, {OCCUPATION_MAP[o_c]}"
        new_watched = st.session_state.get("new_user_watchlist", [])

        if len(new_watched) == 0:
            is_user_cold_start = True
            x_u = state["user_aligner"].infer_initial_user_vector(g_c, a_c, o_c, top_seed_items=15)
            profile_desc = f"Akun Baru (0 film) · {demo_label}"
        else:
            is_user_cold_start = False
            chosen_rows = all_movies_df[all_movies_df["TitleRaw"].isin(new_watched)]
            x_u[chosen_rows["i_idx"].values] = 1.0
            profile_desc = f"Akun Baru ({len(chosen_rows)} film ditonton)"

    return x_u, is_user_cold_start, demo_label, profile_desc


def main():
    st.markdown(CINEMA_CSS, unsafe_allow_html=True)

    state = initialize_system()
    movies = state["movies"]
    num_items = len(movies)
    warm_catalog_df = movies[movies["ColdSplitRole"] == "train_warm"]
    selectable_titles = warm_catalog_df["TitleRaw"].tolist()
    selectable_set = set(selectable_titles)
    all_watchable_titles = movies[movies["ColdSplitRole"] != "val_cold"]["TitleRaw"].tolist()
    all_watchable_set = set(all_watchable_titles)

    # Inisialisasi session state agar konsisten lintas tab top-bar
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "Beranda"
    if "account_mode" not in st.session_state:
        st.session_state["account_mode"] = "Akun Saya"
    if "demo_gender" not in st.session_state:
        st.session_state["demo_gender"] = "F"
    if "demo_age" not in st.session_state:
        st.session_state["demo_age"] = 18
    if "demo_occ" not in st.session_state:
        st.session_state["demo_occ"] = 4
    if "watchlist_titles" not in st.session_state:
        st.session_state["watchlist_titles"] = [
            t for t in PRESET_WATCHLISTS["Animasi & Keluarga"] if t in selectable_set
        ]
    if "new_user_watchlist" not in st.session_state:
        st.session_state["new_user_watchlist"] = []
    if "injected_movie" not in st.session_state:
        st.session_state["injected_movie"] = None
    if "prev_search" not in st.session_state:
        st.session_state["prev_search"] = ""

    if st.session_state.pop("pending_reset_new_user", False):
        st.session_state["new_user_watchlist"] = []

    pending_movie = st.session_state.pop("pending_add_movie", None)
    if pending_movie and pending_movie in all_watchable_set:
        if st.session_state["account_mode"] == "Akun Saya":
            if pending_movie not in st.session_state["watchlist_titles"]:
                st.session_state["watchlist_titles"] = [*st.session_state["watchlist_titles"], pending_movie]
                st.toast(f"Menonton '{pending_movie}'. Rekomendasi diperbarui!")
        else:
            was_zero = len(st.session_state["new_user_watchlist"]) == 0
            if pending_movie not in st.session_state["new_user_watchlist"]:
                st.session_state["new_user_watchlist"] = [*st.session_state["new_user_watchlist"], pending_movie]
                if was_zero:
                    st.toast(f"Menonton '{pending_movie}'! Rekomendasi kini beralih berdasarkan film yang ditonton.")
                else:
                    st.toast(f"Menonton '{pending_movie}'. Rekomendasi diperbarui!")

    if "cards_per_row" not in st.session_state:
        st.session_state["cards_per_row"] = 8

    # ==========================================================================
    # TOP NAVIGATION BAR (Logo + 3 Tab + Search + Popover Akun)
    # ==========================================================================
    nav_logo, nav_b1, nav_b2, nav_b3, nav_search, nav_acct = st.columns(
        [1.8, 0.78, 0.78, 0.82, 1.72, 1.02], gap="small", vertical_alignment="center"
    )
    with nav_logo:
        st.markdown(
            "<div class='mf-brand-wrap'>"
            "<span class='mf-brand-dot'></span>"
            "<div class='mf-brand'>MAREC<span class='mf-brand-accent'>FLIX</span></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    nav_cols = [nav_b1, nav_b2, nav_b3]
    for col, tab_name in zip(nav_cols, NAV_TABS):
        with col:
            is_active = st.session_state["active_tab"] == tab_name
            if st.button(
                tab_name,
                key=f"topnav_{tab_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_tab"] = tab_name
                st.rerun()

    with nav_search:
        search_query = st.text_input(
            "Cari film",
            placeholder="Cari judul atau genre film...",
            label_visibility="collapsed",
            key="global_movie_search",
        )
        if search_query.strip() and search_query != st.session_state["prev_search"]:
            st.session_state["prev_search"] = search_query
            if st.session_state["active_tab"] != "Beranda":
                st.session_state["active_tab"] = "Beranda"
                st.rerun()
        elif not search_query.strip():
            st.session_state["prev_search"] = ""

    with nav_acct:
        new_w_count = len(st.session_state["new_user_watchlist"])
        acct_label = (
            f"Akun ({len(st.session_state['watchlist_titles'])})"
            if st.session_state["account_mode"] == "Akun Saya"
            else (f"Akun Baru ({new_w_count})" if new_w_count > 0 else "Akun Baru")
        )
        with st.popover(acct_label, width="stretch"):
            chosen_acct = st.segmented_control(
                "Tipe akun",
                options=["Akun Saya", "Akun Baru (0 film)"],
                default=st.session_state["account_mode"],
                label_visibility="collapsed",
                key="acct_mode_ctrl",
            )
            if chosen_acct is not None and chosen_acct != st.session_state["account_mode"]:
                st.session_state["account_mode"] = chosen_acct
                st.rerun()

            if st.session_state["account_mode"] == "Akun Saya":
                st.caption("Pilih paket selera cepat atau ubah riwayat tontonanmu:")
                p_cols = st.columns(2, gap="small")
                for idx_p, (preset_name, preset_list) in enumerate(PRESET_WATCHLISTS.items()):
                    with p_cols[idx_p % 2]:
                        if st.button(preset_name, key=f"preset_{preset_name}", width="stretch"):
                            st.session_state["watchlist_titles"] = [
                                t for t in preset_list if t in selectable_set
                            ]
                            st.rerun()
                st.multiselect(
                    "Riwayat tontonan saya",
                    options=all_watchable_titles,
                    key="watchlist_titles",
                    placeholder="Tambah film yang pernah ditonton...",
                )
            else:
                if new_w_count == 0:
                    st.caption("Profil pengguna baru (0 film) — rekomendasi saat ini berbasis metadata demografi:")
                else:
                    st.caption(
                        f"Akun baru telah menonton {new_w_count} film — rekomendasi kini berbasis tontonan "
                        "(bukan metadata demografi lagi):"
                    )
                    st.multiselect(
                        "Film yang baru ditonton",
                        options=all_watchable_titles,
                        key="new_user_watchlist",
                    )
                    if st.button("Reset ke 0 film (mode demografi)", key="reset_new_user_btn", width="stretch"):
                        st.session_state["pending_reset_new_user"] = True
                        st.rerun()

                g_keys = list(GENDER_MAP.keys())
                a_keys = sorted(AGE_MAP.keys())
                o_keys = sorted(OCCUPATION_MAP.keys())
                st.session_state["demo_gender"] = st.selectbox(
                    "Gender", options=g_keys, format_func=lambda k: GENDER_MAP[k],
                    index=g_keys.index(st.session_state["demo_gender"]),
                    disabled=new_w_count > 0,
                )
                st.session_state["demo_age"] = st.selectbox(
                    "Kelompok usia", options=a_keys, format_func=lambda k: AGE_MAP[k],
                    index=a_keys.index(st.session_state["demo_age"]),
                    disabled=new_w_count > 0,
                )
                st.session_state["demo_occ"] = st.selectbox(
                    "Pekerjaan", options=o_keys, format_func=lambda k: OCCUPATION_MAP[k],
                    index=o_keys.index(st.session_state["demo_occ"]),
                    disabled=new_w_count > 0,
                )

    st.markdown("<div class='mf-nav-divider'></div>", unsafe_allow_html=True)

    def add_movie_to_watchlist(movie_title: str):
        if movie_title in all_watchable_set:
            st.session_state["pending_add_movie"] = movie_title

    active_tab = st.session_state["active_tab"]

    # ==========================================================================
    # RENDER HALAMAN SESUAI TAB AKTIF
    # ==========================================================================
    if active_tab == "Beranda":
        x_u, is_user_cold_start, demo_label, _ = _build_active_user_vector(
            state, movies, num_items
        )
        if st.session_state["account_mode"] == "Akun Baru (0 film)":
            if is_user_cold_start:
                st.markdown(
                    f"<div class='mf-active-strip'>"
                    f"<div><strong>Mode Akun Baru (0 film)</strong> · Rekomendasi awal berdasarkan metadata demografi ({demo_label}). "
                    f"Klik tombol <strong>Tonton</strong> pada film mana pun untuk beralih ke rekomendasi berbasis tontonan.</div>"
                    f"<span class='mf-active-pill'>Berbasis Metadata User</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                watched_n = len(st.session_state["new_user_watchlist"])
                st_c1, st_c2 = st.columns([5.2, 1.0], gap="small", vertical_alignment="center")
                with st_c1:
                    st.markdown(
                        f"<div class='mf-active-strip' style='margin-bottom:0'>"
                        f"<div><strong>Akun Baru ({watched_n} film ditonton)</strong> · Rekomendasi sekarang dihitung dari film yang kamu tonton "
                        f"(bukan metadata demografi lagi).</div>"
                        f"<span class='mf-active-pill'>Berbasis Film Ditonton</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with st_c2:
                    if st.button("Reset 0 film", key="strip_reset_new_user", width="stretch"):
                        st.session_state["pending_reset_new_user"] = True
                        st.rerun()
                st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

        if x_u.sum() == 0 and not search_query.strip():
            st.info("Buka menu Akun di kanan atas untuk memilih film yang pernah ditonton.")
        else:
            render_home_tab(
                x_u=x_u,
                unified_engine=state["unified_engine"],
                cold_split=state["cold_split"],
                warm_data=state["warm_split"],
                embeddings=state["embeddings"],
                G_norm=state["G_norm"],
                G_scale=state["G_scale"],
                top_k=int(st.session_state["cards_per_row"]),
                injected_movie=st.session_state["injected_movie"],
                is_user_cold_start=is_user_cold_start,
                demo_label=demo_label,
                on_add_watch_callback=add_movie_to_watchlist,
                search_query=search_query,
            )

    elif active_tab == "Studio":
        inj_badge = (
            f"<span class='mf-active-pill'>Sedang tayang perdana: {st.session_state['injected_movie']['title']}</span>"
            if st.session_state["injected_movie"]
            else "<span class='mf-active-pill'>Katalog Aktif: 3.706 Film · 741 Baru Rilis</span>"
        )
        st.markdown(
            f"<div class='mf-active-strip'>"
            f"<div><strong>Studio Pengelola Katalog</strong> · publikasikan film baru atau kelola inventaris rilis baru</div>"
            f"{inj_badge}"
            f"</div>",
            unsafe_allow_html=True,
        )
        render_studio_tab(
            unified_engine=state["unified_engine"],
            cold_split=state["cold_split"],
            embeddings=state["embeddings"],
            G_norm=state["G_norm"],
            G_scale=state["G_scale"],
            audience_segments=PRESET_WATCHLISTS,
        )

    else:
        render_evaluation_tab(
            warm_engine_exact=state["warm_engine_exact"],
            warm_engine_time=state["warm_engine_time"],
            X_train_warm_time=state["X_train_warm_time"],
            cold_split=state["cold_split"],
            warm_data=state["warm_split"],
            users=state["users"],
        )


if __name__ == "__main__":
    main()
