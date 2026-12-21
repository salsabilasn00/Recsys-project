"""
Generator & Pengambil Poster Film Asli (Wikipedia API + Disk Cache)
dengan Fallback Poster Editorial Arsip Sinema (Offline & Rasio 2:3 Seragam).
"""

import hashlib
import io
import json
import os
import re
import textwrap
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st

POSTER_CACHE_DIR = os.path.join("models", "posters")
TMDB_CSV_PATH = os.path.join("dataset", "ml-1m", "movies_posters.csv")
_TMDB_URL_MAP = None
WIKI_HEADERS = {
    "User-Agent": "MARECFLIX-AcademicDemo/1.0 (https://github.com/salsabilasn00/Recsys-project)"
}

# Palet arsip sinema untuk fallback (film rilis custom / offline)
GENRE_PALETTES = {
    "Animation": ((42, 48, 62), (24, 27, 36), (218, 165, 88)),
    "Children's": ((35, 56, 66), (20, 32, 39), (224, 179, 98)),
    "Sci-Fi": ((24, 38, 46), (15, 22, 27), (152, 189, 196)),
    "Action": ((62, 26, 24), (28, 15, 14), (217, 93, 57)),
    "Adventure": ((32, 52, 40), (19, 30, 24), (205, 168, 102)),
    "Comedy": ((68, 46, 26), (33, 24, 16), (224, 172, 92)),
    "Romance": ((66, 30, 42), (32, 17, 22), (222, 152, 158)),
    "Drama": ((40, 38, 36), (22, 20, 19), (204, 194, 178)),
    "Horror": ((28, 18, 18), (15, 11, 11), (186, 68, 58)),
    "Thriller": ((29, 34, 42), (17, 19, 24), (196, 110, 74)),
    "Crime": ((44, 34, 26), (22, 18, 15), (204, 146, 74)),
    "Fantasy": ((44, 36, 56), (24, 20, 31), (196, 168, 134)),
    "Mystery": ((26, 46, 44), (16, 27, 26), (172, 198, 186)),
    "Musical": ((58, 34, 46), (28, 18, 24), (216, 164, 120)),
    "War": ((44, 42, 36), (24, 23, 20), (192, 182, 158)),
    "Western": ((68, 42, 24), (34, 22, 14), (216, 158, 92)),
    "Documentary": ((34, 46, 52), (20, 27, 31), (184, 198, 204)),
    "Film-Noir": ((26, 26, 25), (14, 14, 13), (206, 200, 188)),
}

_FONT_CACHE = {}


def _load_font(size: int, serif: bool = False, bold: bool = False):
    key = (size, serif, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    if serif:
        candidates = (
            ["georgiab.ttf", "timesbd.ttf", "cambriab.ttf"]
            if bold
            else ["georgia.ttf", "times.ttf", "cambria.ttf"]
        )
    else:
        candidates = (
            ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
            if bold
            else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
        )
    for name in candidates:
        try:
            f = ImageFont.truetype(name, size)
            _FONT_CACHE[key] = f
            return f
        except OSError:
            continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _normalize_movielens_title(raw_title: str) -> str:
    """Ubah format MovieLens 'Matrix, The (1999)' menjadi 'The Matrix' untuk pencarian poster."""
    clean = re.sub(r"\s*\(\d{4}\)\s*$", "", str(raw_title)).strip()
    clean = re.sub(r"\s*\([^)]*\)\s*", " ", clean).strip()
    match = re.match(r"^(.*),\s*(The|A|An)$", clean, flags=re.IGNORECASE)
    if match:
        return f"{match.group(2)} {match.group(1)}".strip()
    return clean


@st.cache_data(show_spinner=False, max_entries=512)
def fetch_movie_synopsis(title: str, year: str) -> str:
    """Mengambil ringkasan sinopsis film asli dari Wikipedia API (cached di disk)."""
    norm_title = _normalize_movielens_title(title)
    cache_key = hashlib.md5(f"{norm_title}|{year}".encode("utf-8", errors="ignore")).hexdigest()
    os.makedirs(POSTER_CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(POSTER_CACHE_DIR, f"{cache_key}.txt")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            pass

    try:
        candidates = [f"{norm_title} ({year} film)", f"{norm_title} (film)", norm_title]
        q = urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(candidates),
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 3,
            "format": "json",
            "redirects": 1,
        })
        req = urllib.request.Request(f"https://en.wikipedia.org/w/api.php?{q}", headers=WIKI_HEADERS)
        with urllib.request.urlopen(req, timeout=1.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        by_title = {
            p.get("title", "").lower(): p.get("extract", "").strip()
            for p in pages.values()
            if p.get("extract", "").strip()
        }

        summary = ""
        for cand in candidates:
            if cand.lower() in by_title:
                summary = by_title[cand.lower()]
                break
        if not summary and by_title:
            summary = next(iter(by_title.values()))

        summary = summary.replace("\u2014", ", ").replace("\u2013", "-")
        if len(summary) > 360:
            summary = summary[:357].rsplit(" ", 1)[0] + "..."

        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(summary)
        return summary
    except Exception:
        return ""


def _get_tmdb_url(title: str, norm_title: str) -> str:
    """Mencari URL poster resmi TMDB dari dataset Kaggle movies_posters.csv."""
    global _TMDB_URL_MAP
    if _TMDB_URL_MAP is None:
        _TMDB_URL_MAP = {}
        if os.path.exists(TMDB_CSV_PATH):
            try:
                df = pd.read_csv(TMDB_CSV_PATH, usecols=["movie_title", "poster_url"]).dropna(subset=["poster_url"])
                for row in df.itertuples(index=False):
                    raw_t = str(row.movie_title).strip()
                    url = str(row.poster_url).strip()
                    if url.startswith("http"):
                        _TMDB_URL_MAP[raw_t.lower()] = url
                        _TMDB_URL_MAP[_normalize_movielens_title(raw_t).lower()] = url
            except Exception:
                pass
    return _TMDB_URL_MAP.get(str(title).strip().lower()) or _TMDB_URL_MAP.get(norm_title.lower()) or ""


def _fetch_real_poster_image(title: str, year: str, width: int = 360, height: int = 520):
    """Mengambil poster asli (prioritas TMDB Kaggle, fallback Wikipedia API) dan menyimpannya ke cache lokal."""
    norm_title = _normalize_movielens_title(title)
    cache_key = hashlib.md5(f"{norm_title}|{year}".encode("utf-8", errors="ignore")).hexdigest()
    os.makedirs(POSTER_CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(POSTER_CACHE_DIR, f"{cache_key}.jpg")
    miss_file = os.path.join(POSTER_CACHE_DIR, f"{cache_key}.miss")

    if os.path.exists(cache_file):
        try:
            return Image.open(cache_file).convert("RGB")
        except OSError:
            pass

    # Prioritas 1: Official TMDB poster URL dari dataset Kaggle ml-1m-with-metadata
    tmdb_url = _get_tmdb_url(title, norm_title)
    if tmdb_url:
        try:
            req = urllib.request.Request(tmdb_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=1.8) as resp:
                raw_bytes = resp.read()
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)
            img.save(cache_file, format="JPEG", quality=90)
            if os.path.exists(miss_file):
                os.remove(miss_file)
            return img
        except Exception:
            pass

    if os.path.exists(miss_file):
        return None

    try:
        candidates = [f"{norm_title} ({year} film)", f"{norm_title} (film)", norm_title]
        q = urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(candidates),
            "prop": "pageimages",
            "pilicense": "any",
            "format": "json",
            "pithumbsize": 500,
            "redirects": 1,
        })
        req = urllib.request.Request(f"https://en.wikipedia.org/w/api.php?{q}", headers=WIKI_HEADERS)
        with urllib.request.urlopen(req, timeout=1.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        by_title = {
            p.get("title", "").lower(): p["thumbnail"]["source"]
            for p in pages.values()
            if "thumbnail" in p
        }

        img_url = None
        for cand in candidates:
            if cand.lower() in by_title:
                img_url = by_title[cand.lower()]
                break
        if not img_url and by_title:
            img_url = next(iter(by_title.values()))

        if not img_url:
            with open(miss_file, "w", encoding="utf-8") as f:
                f.write("0")
            return None

        img_req = urllib.request.Request(img_url, headers=WIKI_HEADERS)
        with urllib.request.urlopen(img_req, timeout=1.8) as img_resp:
            raw_bytes = img_resp.read()

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)
        img.save(cache_file, format="JPEG", quality=90)
        return img
    except Exception:
        return None


def _render_editorial_fallback(title: str, genres_str: str, year: str, width: int = 360, height: int = 520) -> Image.Image:
    """Poster editorial arsip sinema sebagai fallback saat film baru rilis custom atau offline."""
    primary_genre = str(genres_str).split("|")[0].strip() if genres_str else "Drama"
    c_top, c_bot, c_accent = GENRE_PALETTES.get(
        primary_genre, ((36, 34, 32), (18, 17, 16), (204, 194, 178))
    )

    digest = hashlib.md5(title.encode("utf-8", errors="ignore")).digest()
    variant = digest[0] % 3
    shift = (digest[1] % 14) - 7
    c_top_arr = np.clip(np.array(c_top, dtype=np.float32) + shift, 10, 240)
    c_bot_arr = np.clip(np.array(c_bot, dtype=np.float32), 8, 220)

    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    grad = c_top_arr[None, :] * (1.0 - t) + c_bot_arr[None, :] * t
    canvas = np.broadcast_to(grad[:, None, :], (height, width, 3)).copy()

    rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
    grain = rng.normal(0.0, 3.2, size=(height, width, 1)).astype(np.float32)
    canvas = np.clip(canvas + grain, 0, 255).astype(np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    accent_muted = tuple(int(c * 0.55) for c in c_accent)
    if variant == 0:
        draw.rectangle([20, 20, width - 21, height - 21], outline=accent_muted, width=1)
        draw.line([20, 248, width - 21, 248], fill=accent_muted, width=1)
        draw.rectangle([34, 72, width - 35, 226], fill=tuple(int(c * 0.72) for c in c_top_arr))
        draw.line([34, 72, width - 35, 72], fill=c_accent, width=2)
    elif variant == 1:
        draw.rectangle([24, 24, width - 25, 232], outline=accent_muted, width=1)
        draw.rectangle([24, 24, 128, 232], fill=tuple(int(c * 0.65) for c in c_top_arr))
        draw.line([24, 232, width - 25, 232], fill=c_accent, width=2)
    else:
        draw.rectangle([18, 18, width - 19, height - 19], outline=(62, 58, 54), width=1)
        draw.line([42, 18, 42, 240], fill=accent_muted, width=1)
        draw.line([18, 240, width - 19, 240], fill=c_accent, width=2)

    font_tag = _load_font(12, serif=False, bold=True)
    font_title = _load_font(28, serif=True, bold=True)
    font_meta = _load_font(13, serif=False, bold=False)
    font_year = _load_font(15, serif=False, bold=True)

    cat_num = f"NO. {int.from_bytes(digest[4:6], 'little') % 900 + 100}"
    draw.text((width - 84, 34), cat_num, fill=(175, 168, 156), font=font_tag)

    genre_display = " / ".join(str(genres_str).split("|")[:2]).upper()
    draw.text((28, 266), genre_display, fill=c_accent, font=font_meta)

    clean_t = _normalize_movielens_title(title)
    wrapped = textwrap.wrap(clean_t, width=16)[:3]
    y_text = 294
    for line in wrapped:
        draw.text((28, y_text), line, fill=(244, 241, 235), font=font_title)
        y_text += 36

    draw.line([28, height - 58, width - 29, height - 58], fill=(64, 59, 54), width=1)
    draw.text((28, height - 44), str(year), fill=(214, 208, 198), font=font_year)
    draw.text((width - 108, height - 42), "MARECFLIX", fill=(158, 150, 138), font=font_tag)
    return img


@st.cache_data(show_spinner=False, max_entries=512)
def render_movie_poster_bytes(
    title: str,
    genres_str: str,
    year: str,
    badge_text: str = "",
    badge_kind: str = "new",
    font_theme: str = "real_poster_v5",
    custom_image_bytes: bytes = None,
) -> bytes:
    """Mengambil poster asli film (prioritas upload kustom, TMDB Kaggle, fallback editorial rasio 2:3)."""
    _ = font_theme
    width, height = 360, 520

    img = None
    if custom_image_bytes:
        try:
            raw_img = Image.open(io.BytesIO(custom_image_bytes)).convert("RGB")
            img = ImageOps.fit(raw_img, (width, height), method=Image.Resampling.LANCZOS)
        except Exception:
            img = None
    if img is None:
        img = _fetch_real_poster_image(title, year, width=width, height=height)
    if img is None:
        img = _render_editorial_fallback(title, genres_str, year, width=width, height=height)
    else:
        img = img.copy()

    # Penanda tegas untuk film baru (Baru Rilis / Tayang Perdana) agar terbaca di atas poster terang maupun gelap
    if badge_text and badge_kind == "new":
        draw = ImageDraw.Draw(img)
        font_tag = _load_font(15, serif=False, bold=True)
        tag_text = badge_text.upper()
        bbox = draw.textbbox((0, 0), tag_text, font=font_tag)
        tw = (bbox[2] - bbox[0]) + 24
        th = (bbox[3] - bbox[1]) + 14
        draw.rectangle([16, 16, 16 + tw + 2, 16 + th + 2], fill=(12, 13, 16))
        draw.rectangle([14, 14, 14 + tw, 14 + th], fill=(225, 29, 46), outline=(255, 224, 228), width=1)
        draw.text((26, 20), tag_text, fill=(255, 255, 255), font=font_tag)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
