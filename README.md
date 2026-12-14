# MARec MovieLens 1M — Cold-Start & Warm-Start Recommender Demo

Implementasi paper **"MARec: Metadata Alignment for cold-start Recommendation"** (*Monteil et al., Amazon Machine Learning, 2024*) pada dataset **MovieLens 1M** (`6.040 user`, `3.706 item aktif`, `1.000.209 interaksi`).

Repositori ini menggabungkan skenario **Cold-Start Item Recommendation** dan **Warm-Start Recommendation** dalam **satu arsitektur terpadu** dengan aplikasi demo berbasis **Streamlit**.

---

## Arsitektur & Struktur Folder

Tahap **Preprocessing**, **Embedding ($f^E = I$)**, dan **Metadata Alignment ($f^A = \alpha X G D^R$)** dibangun sebagai *shared module* yang digunakan bersama, lalu bercabang pada tahap **Backbone Model ($f^B$)**:

```text
├── app.py                        # Entry point utama aplikasi UI Streamlit
├── requirements.txt              # Daftar pustaka Python
├── dataset/
│   └── ml-1m/
│       ├── movies.dat, ratings.dat, users.dat
│       ├── cold_split/           # [COLD-START] 60% Warm Items / 20% Val Cold / 20% Test Cold
│       └── warm_split/           # [WARM-START] Temporal Leave-One-Out + 100 Negative Samples
├── src/
│   ├── data_loader.py            # [SHARED] Loader MovieLens 1M & generator cold_split + warm_split
│   ├── alignment.py              # [SHARED] Embedding (f^E=I) & Metadata Alignment (Eq. 4, 5, 6)
│   ├── cold_backbone.py          # [COLD] Backbone EASE Full Closed-Form (Eq. 8 & 9)
│   └── warm_backbone.py          # [WARM - ASE] Backbone Warm-Start (Eq. 10 & 11 / Eq. 7)
└── views/
    ├── cold_page.py              # [COLD] Halaman UI Tab Cold-Start
    └── warm_page.py              # [WARM - ASE] Halaman UI Tab Warm-Start
```

---

## Pembagian Data (Sesuai Section 4.1 Paper MARec)

### 1. Cold-Start Split (`dataset/ml-1m/cold_split/`)
Membagi `3.706` film aktif secara acak (`seed=42`) berdasarkan **item**:
* **`train_warm_interactions.csv`**: `2.224` film Warm (60%) — `617.281` klik training.
* **`val_cold_interactions.csv`**: `741` film Cold Validation (20%) — di-nol-kan saat training (`0` klik).
* **`test_cold_interactions.csv`**: `741` film Cold Test (20%) — di-nol-kan saat training (`0` klik).

### 2. Warm-Start Split (`dataset/ml-1m/warm_split/` — Bagian Ase)
Mengikuti protokol **Warm Splits MovieLens 1M** pada **Section 4.1 & Tabel 2 Paper MARec** (*Leave-One-Out Evaluation*):
* Seluruh `6.040` user diurutkan interaksinya berdasarkan `Timestamp`:
  * **`train_warm_loo.csv`**: Seluruh histori klik awal user (`988.129` klik; item katalog sudah berstatus *Warm*).
  * **`val_warm_loo.csv`**: Klik kedua terakhir dari setiap user (`6.040` klik, 1 per user).
  * **`test_warm_loo.csv`**: Klik paling terakhir dari setiap user (`6.040` klik, 1 per user).
  * **`warm_negatives_100.csv`**: `100` sampel item negatif acak (belum pernah ditonton user) untuk setiap user guna menghitung `HR@10` dan `NDCG@10` sesuai Tabel 8 paper.

---

## Cara Menjalankan Proyek

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **(Opsional) Regenerasi file CSV split data:**
   ```bash
   python -m src.data_loader
   ```
3. **Jalankan aplikasi UI Streamlit:**
   ```bash
   streamlit run app.py
   ```
