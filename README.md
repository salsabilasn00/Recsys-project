# MARECFLIX — Implementasi MARec (Cold-Start & Warm-Start Recommender System)

Implementasi paper **"MARec: Metadata Alignment for cold-start Recommendation"** (*Monteil et al., Amazon Machine Learning, 2024*) pada dataset **MovieLens 1M** (`6.040 user`, `3.706 film aktif`, `1.000.209 interaksi`).

Proyek ini menyajikan implementasi terpadu untuk skenario **Item Cold-Start**, **Warm-Start**, dan **User Cold-Start** yang dapat dijalankan langsung melalui aplikasi demo web interaktif berbasis **Streamlit** (**MARECFLIX**).

---

## Fitur Utama Aplikasi Web (`MARECFLIX`)

Aplikasi memiliki navigasi 3 halaman utama:
1. **Beranda (Sisi Penonton):**
   * Pencarian judul/genre film & tampilan *Hero* pilihan utama.
   * Tata letak bersebelahan: **Pilihan terbaik untuk kamu** (grid 4 kolom) dan panel **Baru masuk katalog** (film *Cold-Start* dengan 0 klik training).
   * **Mode Akun Saya:** Pilih paket selera cepat atau susun riwayat tontonan sendiri.
   * **Mode Akun Baru (0 film):** Rekomendasi awal menggunakan metadata demografi pengguna (*Gender, Usia, Pekerjaan*). Begitu pengguna mengklik tombol **Tonton** pada film mana pun, sistem otomatis beralih memberikan rekomendasi berdasarkan film yang ditonton tersebut.
2. **Studio (Sisi Pengelola Katalog):**
   * Simulasi **Rilis Film Baru (0 penonton)** secara *real-time* (mendukung judul, genre, tahun, sinopsis, dan unggah poster) dengan perhitungan skor eksak tanpa *re-training* penuh.
   * Inventaris **741 film rilis baru** (*Cold Test Set*) beserta relasi kemiripan metadatanya.
3. **Evaluasi:**
   * Ringkasan grafik & tabel *benchmark* **Warm-Start**, **Item Cold-Start**, dan **User Cold-Start**.
   * *Use-Case Example* perbandingan peringkat *Leave-One-Out* per pengguna (`UserID 1–6040`).

---

## Struktur Repositori

```text
├── app.py                        # Entry point utama aplikasi web Streamlit (MARECFLIX)
├── requirements.txt              # Daftar pustaka Python
├── MARec_ColdStart_Notebook.ipynb# Notebook simulasi perhitungan tahap demi tahap MARec
├── marec_cold_start.py           # Skrip training & evaluasi standalone Item Cold-Start
├── dataset/
│   └── ml-1m/
│       ├── movies.dat, ratings.dat, users.dat, movies_posters.csv
│       ├── cold_split/           # Split Item Cold-Start (60% Warm / 20% Val Cold / 20% Test Cold)
│       └── warm_split/           # Split Warm-Start Temporal Leave-One-Out + 100 Negatif
├── src/
│   ├── data_loader.py            # Loader MovieLens 1M & generator cold_split + warm_split
│   ├── alignment.py              # Embedding (Identity / Sentence-BERT / CLIP) & Alignment (Eq. 4–6)
│   ├── cold_backbone.py          # Backbone EASE Full Closed-Form (Eq. 8 & 9)
│   ├── warm_backbone.py          # Backbone Modified SLIM Closed-Form (Eq. 10 & 11) & Time-Aware
│   ├── unified_backbone.py       # Single-Model MARec Unified (Mixed Warm + Cold, Tabel 7)
│   ├── user_cold_start.py        # Dual-MARec User Demographic Aligner (User Cold-Start)
│   └── poster_generator.py       # Pengambil poster TMDB/Wikipedia + fallback poster lokal
└── views/
    └── unified_page.py           # Antarmuka halaman Beranda, Studio, dan Evaluasi
```

---

## Pembagian Dataset (Sesuai Section 4.1 Paper MARec)

Seluruh file dataset dan hasil split sudah tersedia di folder `dataset/ml-1m/`:

1. **Item Cold-Start Split (`dataset/ml-1m/cold_split/`):**
   * `train_warm_interactions.csv`: `2.224` film Warm (60%) — `617.281` klik training.
   * `val_cold_interactions.csv`: `741` film Cold Validation (20%) — `0` klik saat training.
   * `test_cold_interactions.csv`: `741` film Cold Test (20%) — `0` klik saat training.
2. **Warm-Start Split (`dataset/ml-1m/warm_split/`):**
   * Protokol *Temporal Leave-One-Out* pada MovieLens 1M (Tabel 2 & 8 paper):
     * `train_warm_loo.csv`: `988.129` histori klik awal.
     * `val_warm_loo.csv`: `6.040` klik validasi (klik kedua terakhir per user).
     * `test_warm_loo.csv`: `6.040` klik uji (klik paling terakhir per user).
     * `warm_negatives_100.csv`: `100` sampel item negatif per user untuk evaluasi `HR@10` & `NDCG@10`.

---

## Cara Menjalankan Kode & Aplikasi Web

### Prasyarat
* Python **3.10+** dan `pip`
* Dataset MovieLens 1M sudah termasuk di dalam repositori ini (tidak perlu unduh terpisah).

### 1. Clone Repositori
```bash
git clone https://github.com/salsabilasn00/Recsys-project.git
cd Recsys-project
```

### 2. Install Dependencies
*(Disarankan menggunakan virtual environment, atau langsung jalankan `pip install`)*
```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi Web Interaktif (Streamlit)
```bash
streamlit run app.py
```
Setelah perintah dijalankan, buka alamat lokal yang muncul di terminal (biasanya **`http://localhost:8501`**).  
> **Catatan:** Pada pembukaan pertama kali, sistem akan membangun *cache* matriks model ke folder lokal `models/` secara otomatis (~15–30 detik). Pembukaan berikutnya akan berjalan jauh lebih cepat.

### 4. Menjalankan Skrip / Notebook Evaluasi (Opsional)
* **Regenerasi split CSV Warm & Cold:**
  ```bash
  python -m src.data_loader
  ```
* **Jalankan benchmark standalone Item Cold-Start (Eq. 9):**
  ```bash
  python marec_cold_start.py
  ```
* **Buka notebook perhitungan langkah demi langkah:**
  Buka file `MARec_ColdStart_Notebook.ipynb` menggunakan Jupyter Notebook atau VS Code.

---

## Ringkasan Hasil Evaluasi (MovieLens 1M)

| Skenario | Metode Terbaik | `HR@10` | `NDCG@10` |
| :--- | :--- | :---: | :---: |
| **Item Cold-Start** (`741` film, `0` klik) | MARec Eq. 9 + SBERT + Cross-Modal CLIP | **`0.2622`** | **`0.2718`** |
| **Warm-Start** (`6.040` user, LOO `100` neg) | Rating + Time-Aware Exact Eq. 11 | **`0.7381`** | **`0.4732`** |
| **User Cold-Start** (`1.208` user, `0` klik) | Dual-MARec User Demografi | **`0.4934`** | **`0.5117`** |
