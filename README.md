# MARECFLIX: Implementasi MARec (Cold-Start & Warm-Start Recommender System)

Implementasi paper **"MARec: Metadata Alignment for cold-start Recommendation"** (*Monteil et al., Amazon Machine Learning, 2024*) pada dataset **MovieLens 1M** (`6.040` pengguna, `3.706` film aktif, `1.000.209` interaksi, dan `3.648` poster resmi TMDB).

Aplikasi demo web **MARECFLIX** berbasis **Streamlit** menyatukan skenario **Item Cold-Start**, **Warm-Start**, dan **User Cold-Start** dalam satu alur terpadu.

---

## Daftar Isi

1. [Alur Kerja Sistem (End-to-End Flow)](#1-alur-kerja-sistem-end-to-end-flow)
2. [Struktur Repositori](#2-struktur-repositori)
3. [Prasyarat Sistem](#3-prasyarat-sistem)
4. [Manual Instalasi Langkah demi Langkah](#4-manual-instalasi-langkah-demi-langkah)
5. [Cara Menjalankan Aplikasi & Skrip](#5-cara-menjalankan-aplikasi--skrip)
6. [Panduan Penggunaan Aplikasi (3 Halaman Utama)](#6-panduan-penggunaan-aplikasi-3-halaman-utama)
7. [Ringkasan Hasil Evaluasi](#7-ringkasan-hasil-evaluasi)
8. [Pemecahan Masalah (Troubleshooting)](#8-pemecahan-masalah-troubleshooting)

---

## 1. Alur Kerja Sistem (End-to-End Flow)

```text
[1. Dataset MovieLens 1M + Poster TMDB]
        │  dataset/ml-1m/ (movies.dat, ratings.dat, users.dat, movies_posters.csv)
        ▼
[2. Preprocessing & Split Protokol (src/data_loader.py)]
        ├── Cold Split (60/20/20 item-based): 2.224 Warm Train | 741 Cold Val | 741 Cold Test (0 klik)
        └── Warm Split (Temporal Leave-One-Out): 988.129 Train | 6.040 Val | 6.040 Test + 100 Negatif
        │
        ▼
[3. Ekstraksi Fitur Multimodal & Alignment (src/alignment.py)]
        ├── 5 Modalitas: Multi-Hot Genre, TF-IDF Judul, Tahun/Dekade, Sentence-BERT, CLIP Poster
        ├── Eq. (4) Smoothed Cosine Similarity per modalitas G^(k)
        ├── Eq. (5) Blending Orde-1 & Orde-2 (Hadamard Product) -> matriks G
        └── Eq. (6) Penalti Popularitas D_R (populer -> d_j = 0, film baru -> d_j = beta)
        │
        ▼
[4. Pelatihan Backbone Closed-Form (Tanpa Epoch)]
        ├── Item Cold-Start (src/cold_backbone.py): EASE Alignment Eq. (8)-(9)
        ├── Warm-Start (src/warm_backbone.py): Modified SLIM Exact Eq. (10)-(11) + Rating & Time-Aware
        ├── Unified Single-Model (src/unified_backbone.py): 1 matriks bobot tunggal Theta_unified
        └── User Cold-Start (src/user_cold_start.py): Dual-MARec User Demographic Aligner (users.dat)
        │
        ▼
[5. Aplikasi Web Interaktif MARECFLIX (app.py & views/unified_page.py)]
        ├── Beranda  : Sisi Penonton (Hero, pencarian, rekomendasi terpadu, panel Rilis Baru, Akun Baru)
        ├── Studio   : Sisi Pengelola Katalog (rilis film baru live tanpa re-training + inventaris 741 film)
        └── Evaluasi : Grafik & tabel benchmark Warm vs Cold + Use-Case Example per UserID
```

---

## 2. Struktur Repositori

```text
Recsys-project/
├── app.py                          # Entry point utama aplikasi web Streamlit (MARECFLIX)
├── requirements.txt                # Daftar pustaka Python yang diperlukan
├── README.md                       # Dokumentasi proyek & manual instalasi
├── Marec.pdf                       # Paper referensi utama (Monteil et al., 2024)
├── marec_cold_start.py             # Skrip benchmark standalone Item Cold-Start (Eq. 9)
├── MARec_ColdStart_Notebook.ipynb  # Notebook simulasi perhitungan langkah demi tahap
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema gelap cinema Streamlit
├── dataset/
│   └── ml-1m/
│       ├── movies.dat              # Metadata film asli MovieLens 1M
│       ├── ratings.dat             # 1.000.209 interaksi (UserID, MovieID, Rating, Timestamp)
│       ├── users.dat               # Demografi 6.040 pengguna (Gender, Age, Occupation)
│       ├── movies_posters.csv      # 3.648 URL poster resmi TMDB
│       ├── cold_split/             # Hasil split CSV Item Cold-Start (60/20/20)
│       └── warm_split/             # Hasil split CSV Warm-Start Leave-One-Out + 100 negatif
├── src/
│   ├── data_loader.py              # Loader MovieLens 1M & generator cold_split / warm_split
│   ├── alignment.py                # Ekstraksi fitur (Genre, TF-IDF, Tahun, SBERT, CLIP) & Eq. 4-6
│   ├── cold_backbone.py            # Backbone Item Cold-Start Closed-Form (Eq. 8-9)
│   ├── warm_backbone.py            # Backbone Warm-Start Exact Eq. 10-11 (Woodbury) + Rating & Time-Aware
│   ├── unified_backbone.py         # Single-Model Unified MARec (Warm + Cold dalam satu ruang skor)
│   ├── user_cold_start.py          # Dual-MARec User Cold-Start berbasis demografi users.dat
│   └── poster_generator.py         # Pengambil poster TMDB/Wikipedia + dukungan upload poster kustom
└── views/
    └── unified_page.py             # Antarmuka halaman Beranda, Studio, dan Evaluasi
```

---

## 3. Prasyarat Sistem

Pastikan perangkat sudah memenuhi syarat berikut sebelum instalasi:

- **Sistem Operasi:** Windows 10/11, macOS, atau Linux
- **Python:** versi **3.10 hingga 3.12** (disarankan 3.11 atau 3.12)
- **RAM:** minimal **8 GB** (disarankan 16 GB untuk komputasi matriks `3706 x 3706` dan model Sentence-BERT)
- **Ruang Disk Kosong:** minimal **2 GB** (untuk pustaka PyTorch/Sentence-Transformers dan cache lokal `models/`)
- **Koneksi Internet:** diperlukan pada run pertama untuk mengunduh bobot pretrained `all-MiniLM-L6-v2` (~90 MB) dan poster TMDB/Wikipedia (setelah itu tersimpan di cache lokal).
- **Dataset:** seluruh file dataset MovieLens 1M dan split CSV **sudah tersedia di dalam repositori** (`dataset/ml-1m/`), tidak perlu mengunduh terpisah.

Cek versi Python terlebih dahulu melalui terminal / CMD:

```bash
python --version
```

---

## 4. Manual Instalasi Langkah demi Langkah

### Langkah 1: Clone Repositori

Buka **Command Prompt (CMD)**, **PowerShell**, atau **Terminal**, lalu jalankan:

```bash
git clone https://github.com/salsabilasn00/Recsys-project.git
cd Recsys-project
```

### Langkah 2: Buat & Aktifkan Virtual Environment (Disarankan)

Membuat *virtual environment* mencegah bentrok versi pustaka dengan proyek Python lain.

- **Windows (CMD):**
  ```bat
  python -m venv .venv
  .venv\Scripts\activate
  ```
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

*(Jika berhasil, awalan `(.venv)` akan muncul di baris perintah terminal.)*

### Langkah 3: Perbarui `pip` & Install Dependensi

Jalankan perintah berikut untuk memasang seluruh pustaka di `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `streamlit`, `Pillow`, `sentence-transformers`):

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Tunggu hingga proses selesai. Paket `sentence-transformers` akan otomatis memasang PyTorch versi CPU.

### Langkah 4: Verifikasi Instalasi

Pastikan pustaka inti terbaca tanpa error:

```bash
python -c "import streamlit, numpy, pandas, scipy, sklearn, PIL, sentence_transformers; print('Instalasi berhasil')"
```

Jika muncul teks `Instalasi berhasil`, sistem siap dijalankan.

---

## 5. Cara Menjalankan Aplikasi & Skrip

### A. Menjalankan Aplikasi Web Interaktif (`MARECFLIX`)

Dari direktori utama `Recsys-project`, jalankan:

```bash
streamlit run app.py
```

*(Alternatif jika perintah `streamlit` tidak dikenali di PATH: `python -m streamlit run app.py`)*

Setelah terminal menampilkan alamat lokal, buka di browser:
- **URL Lokal:** `http://localhost:8501`

> **Catatan Run Pertama:** Saat pertama kali dibuka, aplikasi akan membangun cache matriks model (`models/*.npy`, `models/*.npz`, `models/*.pkl`) secara otomatis selama sekitar 15 hingga 60 detik. Pada pembukaan berikutnya, aplikasi langsung memuat cache dalam hitungan detik.

Untuk menghentikan server, tekan **`Ctrl + C`** di terminal.

### B. Menjalankan Skrip & Notebook Evaluasi (Opsional)

1. **Regenerasi file split CSV Warm & Cold** (jika ingin membangun ulang dari `.dat` asli):
   ```bash
   python -m src.data_loader
   ```
2. **Menjalankan benchmark standalone Item Cold-Start (Eq. 9):**
   ```bash
   python marec_cold_start.py
   ```
3. **Membuka notebook perhitungan bertahap:**
   Buka file `MARec_ColdStart_Notebook.ipynb` menggunakan VS Code atau Jupyter Notebook.

---

## 6. Panduan Penggunaan Aplikasi (3 Halaman Utama)

### 1. Tab `Beranda` (Sisi Penonton)
- **Pencarian Katalog:** Ketik judul atau genre film di kotak pencarian navbar atas untuk mencari langsung di seluruh 3.706 film.
- **Hero & Layout 70/30:** Menampilkan rekomendasi utama di Hero banner, diikuti grid **Pilihan terbaik untuk kamu** (kiri) dan panel **Baru masuk katalog** berisi film rilis baru (kanan).
- **Menu `Akun` (Pojok Kanan Atas):**
  - **Mode `Akun Saya`:** Pilih paket selera cepat (*Animasi & Keluarga*, *Sci-Fi & Action*, *Drama & Romantis*, *Thriller & Kejahatan*) atau tambah/hapus film tontonan sendiri.
  - **Mode `Akun Baru (0 film)`:** Pilih profil demografi (*Gender, Kelompok Usia, Pekerjaan*) untuk melihat rekomendasi awal berbasis metadata pengguna. Klik tombol **Tonton** pada film mana pun untuk melihat transisi otomatis ke rekomendasi berbasis riwayat tontonan (tersedia tombol **Reset 0 film** untuk kembali ke mode demografi).

### 2. Tab `Studio` (Sisi Pengelola Katalog)
- **Rilis Film Baru ke Katalog:** Pilih salah satu template cepat atau isi judul, genre, tahun rilis, sinopsis, dan unggah poster (opsional). Klik **Publikasikan ke katalog** untuk melihat:
  - Film katalog terdekat hasil alignment **Sentence-BERT + CLIP** (lengkap dengan mini poster).
  - Status routing otomatis jalur Cold-Start MARec.
  - Prediksi skor & peringkat langsung ke 4 segmen audiens tanpa *re-training* model. Film yang dipublikasikan langsung tayang di tab **Beranda**.
- **Inventaris 741 Rilis Baru:** Filter dan telusuri seluruh 741 film Cold-Start beserta relasi katalog terdekatnya.

### 3. Tab `Evaluasi`
- **Ringkasan & Grafik Progresif:** Perbandingan performa **Warm-Start**, **Item Cold-Start**, dan **User Cold-Start** dengan highlight gradasi dari baseline terendah hingga metode terbaik.
- **Tabel Benchmark Heatmap:** Seluruh metrik `HR@10` dan `NDCG@10` dalam satu tabel berwarna.
- **Use-Case Example:** Masukkan ID Penonton MovieLens (`1` hingga `6040`, misal `25`, `402`, atau `439`) untuk melihat profil pengguna, genre favorit, dan perbandingan langsung peringkat target *Ground Truth* antara **Exact Eq. 11 (Binary)** dan **Rating + Time-Aware Exact Eq. 11**.

---

## 7. Ringkasan Hasil Evaluasi

Evaluasi dilakukan penuh pada dataset **MovieLens 1M** (`6.040` pengguna, `3.706` film aktif):

| Skenario Evaluasi | Metode | `HR@10` | `NDCG@10` |
| :--- | :--- | :---: | :---: |
| **Item Cold-Start** (`741` film, `0` klik) | Pure EASE (CF Murni) | `0.0663` | `0.0746` |
| **Item Cold-Start** (`741` film, `0` klik) | ItemKNN (Content-Based) | `0.1425` | `0.1400` |
| **Item Cold-Start** (`741` film, `0` klik) | MARec Eq. 9 (BoW / TF-IDF) | `0.2399` | `0.2570` |
| **Item Cold-Start** (`741` film, `0` klik) | MARec Eq. 9 + Sentence-BERT | `0.2533` | `0.2699` |
| **Item Cold-Start** (`741` film, `0` klik) | **MARec Eq. 9 + SBERT + Cross-Modal CLIP** | **`0.2622`** | **`0.2718`** |
| **Warm-Start** (`6.040` user, LOO `100` neg) | EASE Baseline | `0.6656` | `0.4067` |
| **Warm-Start** (`6.040` user, LOO `100` neg) | MARec Modified SLIM Eq. 11 (Approx) | `0.6959` | `0.4195` |
| **Warm-Start** (`6.040` user, LOO `100` neg) | MARec Modified SLIM Eq. 11 (Exact) | `0.6993` | `0.4211` |
| **Warm-Start** (`6.040` user, LOO `100` neg) | Time-Aware Exact Eq. 11 | `0.7298` | `0.4585` |
| **Warm-Start** (`6.040` user, LOO `100` neg) | **Rating + Time-Aware Exact Eq. 11** | **`0.7381`** | **`0.4732`** |
| **User Cold-Start** (`1.208` user, `0` klik) | Popularity Baseline | `0.4833` | `0.5025` |
| **User Cold-Start** (`1.208` user, `0` klik) | **Dual-MARec User Demografi** | **`0.4934`** | **`0.5117`** |

---

## 8. Pemecahan Masalah (Troubleshooting)

- **Perintah `streamlit` tidak dikenali (`'streamlit' is not recognized`):**
  Pastikan virtual environment `.venv` sudah aktif, atau jalankan lewat `python -m streamlit run app.py`.
- **Error PowerShell `running scripts is disabled on this system` saat aktivasi `.venv`:**
  Jalankan sekali di PowerShell: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, lalu ulangi `.\.venv\Scripts\Activate.ps1`, atau gunakan Command Prompt (CMD) biasa.
- **Port `8501` sudah dipakai aplikasi lain:**
  Jalankan di port lain: `streamlit run app.py --server.port 8502`.
- **Error modul lama setelah melakukan `git pull` atau edit kode `src/`:**
  Hentikan server dengan `Ctrl + C`, lalu jalankan ulang `streamlit run app.py`. Jika ingin membangun ulang seluruh cache model dari nol, hapus isi folder lokal `models/` lalu jalankan kembali `streamlit run app.py`.
- **Poster film tidak muncul saat offline:**
  Aplikasi secara otomatis menampilkan poster editorial arsip sinema sebagai *fallback* tanpa error apabila tidak ada koneksi internet dan cache poster belum tersedia.
