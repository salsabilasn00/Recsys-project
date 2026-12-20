"""
[SHARED MODULE] Tahap 2 (Embedding Model) & Tahap 3 (Alignment Model)
Referensi: Monteil et al. (2024), Section 3.2, 3.3, & 4.4 (Persamaan 4, 5, dan 6).

Upgrade Paper-Faithful + Novelty:
1. Pretrained Sentence-BERT (all-MiniLM-L6-v2) untuk representasi semantik teks (Tabel 4-5 paper).
2. Auto-Generated Semantic Vibe Tags via zero-shot semantic matching (menjawab Future Work hal. 8).
3. Multi-hot Genre + Tahun/Dekade tetap terpisah dari teks (sesuai temuan Tabel 4 paper).
4. Dukungan otomatis metadata kaya & CLIP poster embedding jika dataset Kaggle
   (movielens-1m-with-posters-and-metadata) tersedia di dataset/ml-1m/.
"""

import io
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ST_CACHE_PATH = os.path.join("models", "st_embeddings_ml1m.npy")
CLIP_CACHE_PATH = os.path.join("models", "clip_poster_embeddings_ml1m.npy")

# Kosakata 48 vibe / tema sinema untuk Auto-Generated Semantic Tags (Future Work Paper Hal. 8)
CINEMA_VIBE_TAGS = [
    "family friendly animation",
    "fairy tale magic",
    "talking animals adventure",
    "coming of age youth",
    "high school teen comedy",
    "slapstick hilarious comedy",
    "romantic comedy love story",
    "heartbreaking emotional drama",
    "epic historical war",
    "courtroom legal thriller",
    "psychological suspense twist",
    "serial killer dark crime",
    "mafia gangster underworld",
    "heist robbery caper",
    "espionage spy action",
    "martial arts combat",
    "explosive blockbuster action",
    "superhero comic adventure",
    "cyberpunk futuristic sci-fi",
    "space opera alien galaxy",
    "time travel paradox",
    "dystopian post apocalyptic",
    "monster creature survival",
    "supernatural ghost horror",
    "slasher scary horror",
    "classic film noir detective",
    "whodunit murder mystery",
    "wild west cowboy frontier",
    "broadway musical singing",
    "sports underdog triumph",
    "biographical true story",
    "documentary real life",
    "buddy cop partnership",
    "road trip journey",
    "treasure hunt expedition",
    "medieval sword fantasy",
    "vampire gothic dark",
    "satire political parody",
    "independent art house",
    "classic golden age cinema",
    "disaster survival rescue",
    "military submarine combat",
    "christmas holiday warmth",
    "music band rock concert",
    "zombie outbreak thriller",
    "robot artificial intelligence",
    "courtship period costume drama",
    "nostalgic childhood classic",
]

_ST_MODEL_INSTANCE = None
_CLIP_MODEL_INSTANCE = None


def _get_st_model():
    global _ST_MODEL_INSTANCE
    if _ST_MODEL_INSTANCE is None:
        from sentence_transformers import SentenceTransformer

        _ST_MODEL_INSTANCE = SentenceTransformer(ST_MODEL_NAME, device="cpu")
    return _ST_MODEL_INSTANCE


def _get_clip_model():
    global _CLIP_MODEL_INSTANCE
    if _CLIP_MODEL_INSTANCE is None:
        from sentence_transformers import SentenceTransformer

        _CLIP_MODEL_INSTANCE = SentenceTransformer("clip-ViT-B-32", device="cpu")
    return _CLIP_MODEL_INSTANCE


def _normalize_title_text(raw_title: str) -> str:
    clean = re.sub(r"\s*\(\d{4}\)\s*$", "", str(raw_title)).strip()
    match = re.match(r"^(.*),\s*(The|A|An)$", clean, flags=re.IGNORECASE)
    if match:
        return f"{match.group(2)} {match.group(1)}".strip()
    return clean


def _load_optional_kaggle_metadata(movies: pd.DataFrame, data_dir: str = os.path.join("dataset", "ml-1m")):
    """
    Jika user menaruh CSV metadata kaya dari Kaggle (movielens-1m-with-posters-and-metadata)
    di dataset/ml-1m/, gabungkan overview/cast/director secara otomatis.
    """
    candidates = [
        "movies_metadata.csv",
        "ml1m_metadata.csv",
        "movies_with_posters.csv",
        "movielens_1m_metadata.csv",
    ]
    for fname in candidates:
        fpath = os.path.join(data_dir, fname)
        if os.path.exists(fpath):
            try:
                meta = pd.read_csv(fpath)
                id_col = next((c for c in meta.columns if c.lower() in ("movieid", "movie_id", "id")), None)
                if id_col is None:
                    continue
                meta = meta.rename(columns={id_col: "MovieID"}).drop_duplicates(subset=["MovieID"])
                merged = movies[["MovieID"]].merge(meta, on="MovieID", how="left")
                extra_cols = [
                    c for c in merged.columns
                    if c.lower() in ("overview", "description", "plot", "cast", "actors", "director", "directors", "tagline", "keywords")
                ]
                if extra_cols:
                    texts = merged[extra_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
                    return texts
            except Exception:
                continue
    return None


def _build_rich_text_descriptions(movies: pd.DataFrame) -> list[str]:
    """Menyusun teks deskriptif film untuk di-encode oleh Sentence-BERT."""
    extra_texts = _load_optional_kaggle_metadata(movies)
    descriptions = []
    for idx, row in movies.iterrows():
        title = _normalize_title_text(row["TitleRaw"])
        genres = str(row["Genres"]).replace("|", ", ")
        year = str(row["Year"])
        decade = str(row["Decade"])
        base = f"{title}. A {decade} ({year}) {genres} movie."
        if extra_texts is not None and extra_texts[idx].strip():
            base = f"{base} {extra_texts[idx].strip()[:400]}"
        descriptions.append(base)
    return descriptions


def _compute_or_load_st_embeddings(movies: pd.DataFrame, cache_path: str = ST_CACHE_PATH):
    """Menghitung atau memuat embedding Sentence-BERT untuk seluruh katalog + tag vibe."""
    num_items = len(movies)
    tag_cache_path = cache_path.replace(".npy", "_vibe_tags.npy")

    if os.path.exists(cache_path) and os.path.exists(tag_cache_path):
        z_st = np.load(cache_path)
        z_tags = np.load(tag_cache_path)
        if z_st.shape[0] == num_items and z_tags.shape == (num_items, len(CINEMA_VIBE_TAGS)):
            return z_st.astype(np.float32), z_tags.astype(np.float32)

    model = _get_st_model()
    descriptions = _build_rich_text_descriptions(movies)
    z_st = model.encode(
        descriptions,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float32)

    # Zero-shot semantic tagging: proyeksikan setiap film ke top-5 cinema vibe tags
    vibe_embs = model.encode(
        CINEMA_VIBE_TAGS,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float32)

    sim_matrix = z_st @ vibe_embs.T
    top_k_tags = 5
    z_tags = np.zeros_like(sim_matrix, dtype=np.float32)
    top_idx = np.argsort(-sim_matrix, axis=1)[:, :top_k_tags]
    row_idx = np.arange(num_items)[:, None]
    # Simpan bobot positif hanya untuk top-5 vibe tags yang paling relevan
    z_tags[row_idx, top_idx] = np.clip(sim_matrix[row_idx, top_idx], 0.0, 1.0)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, z_st)
    np.save(tag_cache_path, z_tags)
    return z_st, z_tags


def _load_optional_clip_embeddings(num_items: int, cache_path: str = CLIP_CACHE_PATH):
    """Memuat CLIP poster embeddings jika sudah diekstrak dari dataset poster Kaggle."""
    if os.path.exists(cache_path):
        z_clip = np.load(cache_path)
        if z_clip.shape[0] == num_items:
            return z_clip.astype(np.float32)
    return None


def get_movie_semantic_tags(item_idx: int, embeddings: dict, top_n: int = 4) -> list[str]:
    """Mengembalikan daftar label semantic vibe tags teratas untuk 1 film (untuk UI & penjelasan)."""
    z_tags = embeddings.get("semantic_tags")
    if z_tags is None or item_idx < 0 or item_idx >= len(z_tags):
        return []
    row = z_tags[item_idx]
    top_idx = np.argsort(-row)[:top_n]
    return [CINEMA_VIBE_TAGS[i] for i in top_idx if row[i] > 0.15]


def extract_item_embeddings(
    movies: pd.DataFrame,
    max_tfidf_features: int = 1000,
    use_semantic: bool = True,
):
    """
    Tahap 1 & 2: Ekstraksi Fitur Metadata F^(k) -> Embedding Model f^E.
    - Atribut 1: Genre (Multi-Hot Encoding)
    - Atribut 2: Judul (TF-IDF, tetap disimpan untuk perbandingan ablasi BoW)
    - Atribut 3: Tahun & Dekade Rilis (One-Hot / Multi-Hot)
    - Atribut 4 (Paper Tabel 4-5): Sentence-BERT (all-MiniLM-L6-v2)
    - Atribut 5 (Novelty Future Work Hal. 8): Auto-Generated Semantic Vibe Tags
    - Atribut 6 (Opsional Paper Tabel 6): CLIP Poster Embeddings (jika tersedia)
    """
    mlb_genre = MultiLabelBinarizer(sparse_output=False)
    z_genres = mlb_genre.fit_transform(movies["GenreList"]).astype(np.float32)

    tfidf = TfidfVectorizer(
        max_features=max_tfidf_features,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
    )
    z_title = tfidf.fit_transform(movies["CleanTitle"]).toarray().astype(np.float32)

    year_dummies = pd.get_dummies(movies["Year"], dtype=np.float32)
    decade_dummies = pd.get_dummies(movies["Decade"], dtype=np.float32)
    z_year = np.hstack([year_dummies.values, decade_dummies.values]).astype(np.float32)

    z_st = None
    z_tags = None
    if use_semantic:
        try:
            z_st, z_tags = _compute_or_load_st_embeddings(movies)
        except Exception:
            z_st, z_tags = None, None

    z_clip = _load_optional_clip_embeddings(len(movies))

    return {
        "genres": z_genres,
        "title": z_title,
        "year": z_year,
        "semantic_text": z_st,
        "semantic_tags": z_tags,
        "clip_poster": z_clip,
        "genre_names": list(mlb_genre.classes_),
        "vibe_tag_names": list(CINEMA_VIBE_TAGS),
        "encoders": {
            "mlb_genre": mlb_genre,
            "tfidf": tfidf,
            "year_cols": list(year_dummies.columns),
            "decade_cols": list(decade_dummies.columns),
        },
    }


def smoothed_cosine_similarity(z_k: np.ndarray, delta: float = 5.0) -> np.ndarray:
    """
    Persamaan (4): Smoothed Cosine Similarity per atribut metadata ke-k.
    G_ij^(k) = (z_i^(k) . z_j^(k)) / (||z_i^(k)||_2 * ||z_j^(k)||_2 + delta)
    """
    dots = z_k @ z_k.T
    norms = np.linalg.norm(z_k, axis=1, keepdims=True)
    denom = (norms @ norms.T) + delta
    return (dots / denom).astype(np.float32)


def compute_blended_similarity(
    embeddings: dict,
    delta: float = 5.0,
    mu_1: tuple = None,
    mu_2: tuple = None,
    use_semantic: bool = True,
    use_tags: bool = False,
) -> np.ndarray:
    """
    Persamaan (5): Metadata Blending Orde-1 & Orde-2 (Hadamard Product).
    G = sum_k mu_k G^(k) + sum_{k<l} mu_kl (G^(k) * G^(l))
    Otomatis menyertakan Sentence-BERT, Semantic Vibe Tags, dan CLIP Poster jika tersedia.
    """
    G_genres = smoothed_cosine_similarity(embeddings["genres"], delta=delta)
    G_title = smoothed_cosine_similarity(embeddings["title"], delta=delta)
    G_year = smoothed_cosine_similarity(embeddings["year"], delta=delta)

    G_list = [G_genres, G_title, G_year]
    # Untuk vektor dense ter-normalisasi (Sentence-BERT / CLIP), gunakan smoothing lebih kecil
    dense_delta = max(0.5, delta * 0.2)

    has_st = use_semantic and embeddings.get("semantic_text") is not None
    has_tags = use_tags and embeddings.get("semantic_tags") is not None
    has_clip = embeddings.get("clip_poster") is not None

    if has_st:
        G_list.append(smoothed_cosine_similarity(embeddings["semantic_text"], delta=dense_delta))
    if has_tags:
        G_list.append(smoothed_cosine_similarity(embeddings["semantic_tags"], delta=dense_delta))
    if has_clip:
        G_list.append(smoothed_cosine_similarity(embeddings["clip_poster"], delta=dense_delta))

    n_mod = len(G_list)
    if mu_1 is None:
        if n_mod == 3:
            mu_1 = (1.0, 0.25, 0.10)
        elif n_mod == 4:
            mu_1 = (1.0, 0.15, 0.10, 1.40)
        elif n_mod == 5:
            mu_1 = (1.0, 0.15, 0.10, 1.40, 0.90)
        else:
            mu_1 = (1.0, 0.15, 0.10, 1.40, 0.90, 0.60)[:n_mod]

    num_pairs = n_mod * (n_mod - 1) // 2
    if mu_2 is None:
        if n_mod == 3:
            mu_2 = (2.0, 1.5, 0.5)
        else:
            # Bobot interaksi orde-2 default yang menekankan pasangan (genre, text), (genre, year), (text, tags)
            mu_2_list = []
            for k in range(n_mod):
                for l in range(k + 1, n_mod):
                    if (k == 0 and l == 3) or (k == 3 and l == 4):
                        mu_2_list.append(2.0)
                    elif k == 0 and l in (1, 2, 4):
                        mu_2_list.append(1.2)
                    else:
                        mu_2_list.append(0.5)
            mu_2 = tuple(mu_2_list)

    G_total = np.zeros_like(G_genres, dtype=np.float32)
    for k in range(min(n_mod, len(mu_1))):
        if mu_1[k] != 0:
            G_total += float(mu_1[k]) * G_list[k]

    pair_idx = 0
    for k in range(n_mod):
        for l in range(k + 1, n_mod):
            if pair_idx < len(mu_2) and mu_2[pair_idx] != 0:
                G_total += float(mu_2[pair_idx]) * (G_list[k] * G_list[l])
            pair_idx += 1

    return G_total.astype(np.float32)


def compute_new_item_blended_similarity(
    clean_title: str,
    genre_list: list,
    year_int: int,
    embeddings: dict,
    delta: float = 5.0,
    mu_1: tuple = None,
    mu_2: tuple = None,
    synopsis: str = "",
    poster_bytes: bytes = None,
) -> np.ndarray:
    """
    Menghitung vektor kemiripan metadata gabungan g_{., new} berukuran (|I|,) antara sebuah
    film baru (0 klik) dengan seluruh film katalog menggunakan Persamaan (4) & (5),
    termasuk Sentence-BERT & Auto-Semantic Vibe Tags secara real-time.
    """
    enc = embeddings["encoders"]
    dense_delta = max(0.5, delta * 0.2)

    z1_new = enc["mlb_genre"].transform([genre_list]).astype(np.float32).flatten()
    Z1 = embeddings["genres"]
    g1 = (Z1 @ z1_new) / (np.linalg.norm(Z1, axis=1) * np.linalg.norm(z1_new) + delta)

    z2_new = enc["tfidf"].transform([clean_title]).toarray().astype(np.float32).flatten()
    Z2 = embeddings["title"]
    g2 = (Z2 @ z2_new) / (np.linalg.norm(Z2, axis=1) * np.linalg.norm(z2_new) + delta)

    year_str = str(year_int)
    decade_str = f"{(int(year_int) // 10) * 10}s"
    y_vec = np.array([1.0 if c == year_str else 0.0 for c in enc["year_cols"]], dtype=np.float32)
    d_vec = np.array([1.0 if c == decade_str else 0.0 for c in enc["decade_cols"]], dtype=np.float32)
    z3_new = np.concatenate([y_vec, d_vec])
    Z3 = embeddings["year"]
    g3 = (Z3 @ z3_new) / (np.linalg.norm(Z3, axis=1) * np.linalg.norm(z3_new) + delta)

    g_list = [g1, g2, g3]

    if embeddings.get("semantic_text") is not None:
        model = _get_st_model()
        desc = f"{clean_title}. A {decade_str} ({year_str}) {', '.join(genre_list)} movie."
        if synopsis and synopsis.strip():
            desc = f"{desc} {synopsis.strip()}"
        z_st_new = model.encode([desc], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        Z_st = embeddings["semantic_text"]
        g_st = (Z_st @ z_st_new) / (np.linalg.norm(Z_st, axis=1) * np.linalg.norm(z_st_new) + dense_delta)
        g_list.append(g_st)

    if embeddings.get("clip_poster") is not None:
        clip_model = _get_clip_model()
        z_clip_new = None
        if poster_bytes:
            try:
                from PIL import Image

                pil_img = Image.open(io.BytesIO(poster_bytes)).convert("RGB")
                z_clip_new = clip_model.encode([pil_img], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
            except Exception:
                z_clip_new = None
        if z_clip_new is None:
            # Fallback Cross-Modal CLIP Text-to-Poster Alignment saat poster belum diunggah
            clip_prompt = f"{clean_title}, a {year_str} {', '.join(genre_list)} movie poster"
            if synopsis and synopsis.strip():
                clip_prompt = f"{clip_prompt}: {synopsis.strip()[:160]}"
            z_clip_new = clip_model.encode([clip_prompt], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
        Z_clip = embeddings["clip_poster"]
        g_clip = (Z_clip @ z_clip_new) / (np.linalg.norm(Z_clip, axis=1) * np.linalg.norm(z_clip_new) + dense_delta)
        g_list.append(g_clip)

    n_mod = len(g_list)
    if mu_1 is None:
        if n_mod == 3:
            mu_1 = (1.0, 0.25, 0.10)
        elif n_mod == 4:
            mu_1 = (1.0, 0.15, 0.10, 1.40)
        else:
            mu_1 = (1.0, 0.15, 0.10, 1.40, 0.90)[:n_mod]

    if mu_2 is None:
        if n_mod == 3:
            mu_2 = (2.0, 1.5, 0.5)
        else:
            mu_2_list = []
            for k in range(n_mod):
                for l in range(k + 1, n_mod):
                    if (k == 0 and l == 3) or (k == 3 and l == 4):
                        mu_2_list.append(2.0)
                    elif k == 0 and l in (1, 2, 4):
                        mu_2_list.append(1.2)
                    else:
                        mu_2_list.append(0.5)
            mu_2 = tuple(mu_2_list)

    g_total = np.zeros_like(g1, dtype=np.float32)
    for k in range(min(n_mod, len(mu_1))):
        if mu_1[k] != 0:
            g_total += float(mu_1[k]) * g_list[k]

    pair_idx = 0
    for k in range(n_mod):
        for l in range(k + 1, n_mod):
            if pair_idx < len(mu_2) and mu_2[pair_idx] != 0:
                g_total += float(mu_2[pair_idx]) * (g_list[k] * g_list[l])
            pair_idx += 1

    return g_total.astype(np.float32)


def compute_popularity_penalty_dr(
    X_train,
    beta: float = 100.0,
    percentile: float = 10.0,
    warm_mask: np.ndarray = None,
):
    """
    Persamaan (6) & Section 4.3: Diagonal Regularization Matrix D^R = diag(d_j).
    d_j = h(r_j) = max(0, (beta / p) * (p - r_j))
    Item populer (r_j > p) -> d_j = 0. Item cold-start (r_j = 0) -> d_j = beta.
    """
    item_clicks = np.asarray(X_train.sum(axis=0)).flatten()
    if warm_mask is not None:
        ref_clicks = item_clicks[warm_mask]
    else:
        ref_clicks = item_clicks[item_clicks > 0]

    p = float(np.percentile(ref_clicks, percentile)) if len(ref_clicks) > 0 else 1.0
    p = max(p, 1.0)
    d_vec = np.where(item_clicks <= p, (beta / p) * (p - item_clicks), 0.0).astype(np.float32)
    return d_vec, p, item_clicks
