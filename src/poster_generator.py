"""
Generator Poster Film Dummy Bergaya Sinematik / Streaming Platform (Offline & Ultra-Cepat)
Menghasilkan gambar poster rasio 2:3 (360x520) otomatis menggunakan NumPy + Pillow.
"""

import hashlib
import io
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

GENRE_PALETTES = {
    "Animation": ((88, 28, 135), (236, 72, 153), (253, 224, 71)),
    "Children's": ((30, 64, 175), (56, 189, 248), (253, 224, 71)),
    "Sci-Fi": ((15, 23, 42), (6, 182, 212), (167, 243, 208)),
    "Action": ((69, 10, 10), (229, 9, 20), (251, 191, 36)),
    "Adventure": ((20, 83, 45), (16, 185, 129), (253, 230, 138)),
    "Comedy": ((124, 45, 18), (245, 158, 11), (254, 243, 199)),
    "Romance": ((131, 24, 67), (244, 63, 94), (255, 228, 230)),
    "Drama": ((30, 41, 59), (100, 116, 139), (226, 232, 240)),
    "Horror": ((9, 9, 11), (127, 29, 29), (248, 113, 113)),
    "Thriller": ((17, 24, 39), (55, 65, 81), (229, 9, 20)),
    "Crime": ((24, 24, 27), (180, 83, 9), (253, 230, 138)),
    "Fantasy": ((49, 46, 129), (139, 92, 246), (233, 213, 255)),
    "Mystery": ((19, 78, 74), (20, 184, 166), (204, 251, 241)),
    "Musical": ((112, 26, 117), (217, 70, 239), (250, 232, 255)),
    "War": ((41, 37, 36), (120, 113, 108), (231, 229, 228)),
    "Western": ((120, 53, 15), (217, 119, 6), (254, 243, 199)),
    "Documentary": ((22, 78, 99), (14, 165, 233), (224, 242, 254)),
    "Film-Noir": ((18, 18, 18), (64, 64, 64), (212, 212, 212)),
}

_FONT_CACHE = {}


def _load_font(size: int, bold: bool = False):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "calibri.ttf"]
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


@st.cache_data(show_spinner=False, max_entries=512)
def render_movie_poster_bytes(
    title: str,
    genres_str: str,
    year: str,
    badge_text: str = "",
    badge_kind: str = "new",
    font_theme: str = "classic_v1",
) -> bytes:
    """Merender poster film dummy 360x520 (JPEG bytes) ultra-cepat dengan vektorisasi NumPy."""
    _ = font_theme
    width, height = 360, 520
    primary_genre = str(genres_str).split("|")[0].strip() if genres_str else "Drama"
    c_top, c_bot, c_accent = GENRE_PALETTES.get(
        primary_genre, ((20, 20, 20), (60, 60, 60), (229, 9, 20))
    )

    digest = hashlib.md5(title.encode("utf-8", errors="ignore")).digest()
    shift = (digest[0] % 28) - 14
    c_bot_arr = np.clip(np.array(c_bot, dtype=np.float32) + shift, 0, 255)
    c_top_arr = np.array(c_top, dtype=np.float32)

    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    grad = c_top_arr[None, :] * (1.0 - t) + c_bot_arr[None, :] * t

    vignette = np.clip((np.arange(height, dtype=np.float32) - 230.0) / (height - 230.0), 0.0, 1.0)[:, None]
    dark_base = np.array([[14.0, 14.0, 16.0]], dtype=np.float32)
    grad = grad * (1.0 - vignette) + dark_base * vignette

    canvas = np.broadcast_to(grad[:, None, :].astype(np.uint8), (height, width, 3)).copy()
    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    cx = 70 + (digest[1] % 220)
    cy = 125 + (digest[2] % 130)
    for radius in (145, 100, 58):
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=c_accent, width=2)

    draw.rectangle([14, 14, width - 15, height - 15], outline=(220, 220, 220), width=1)

    font_badge = _load_font(15, bold=True)
    font_title = _load_font(26, bold=True)
    font_meta = _load_font(16, bold=False)
    font_year = _load_font(18, bold=True)

    if badge_text:
        bg_color = (229, 9, 20) if badge_kind == "new" else ((22, 163, 74) if badge_kind == "watched" else (217, 119, 6))
        bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        bw = (bbox[2] - bbox[0]) + 24
        bh = (bbox[3] - bbox[1]) + 14
        draw.rounded_rectangle([24, 24, 24 + bw, 24 + bh], radius=6, fill=bg_color)
        draw.text((36, 30), badge_text, fill=(255, 255, 255), font=font_badge)

    genre_display = " • ".join(str(genres_str).split("|")[:2]).upper()
    draw.text((26, 285), genre_display, fill=c_accent, font=font_meta)

    clean_t = str(title).split("(")[0].strip()
    wrapped = textwrap.wrap(clean_t, width=18)[:3]
    y_text = 315
    for line in wrapped:
        draw.text((26, y_text), line, fill=(255, 255, 255), font=font_title)
        y_text += 34

    draw.text((26, height - 48), str(year), fill=(210, 210, 210), font=font_year)
    draw.text((width - 122, height - 46), "MARECFLIX", fill=(229, 9, 20), font=font_badge)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()
