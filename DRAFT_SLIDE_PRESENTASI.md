# DRAFT SLIDE PRESENTASI (PPT)
## Implementasi Proposed Method MARec Full Closed-Form untuk Cold-Start Item Recommendation
**Mata Kuliah:** Sistem Rekomendasi (Semester 7)  
**Referensi Paper:** *MARec: Metadata Alignment for cold-start Recommendation* (Monteil et al., Amazon ML & University of Adelaide, 2024)  
**Dataset:** MovieLens 1M (`ml-1m`) — Cold Split 60% Train Warm / 20% Cold Val / 20% Cold Test  
**File PPTX Siap Pakai:** [`MARec_ColdStart_Presentation.pptx`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/MARec_ColdStart_Presentation.pptx)

---

### SLIDE 1: JUDUL & IDENTITAS
* **Header:** TUGAS SISTEM REKOMENDASI (SEMESTER 7)
* **Judul Utama:** Implementasi Proposed Method MARec Full Closed-Form untuk Cold-Start Item Recommendation
* **Sub-Judul:** Penyelarasan Kemiripan Metadata Item ke dalam Ruang Collaborative Filtering dengan Solusi Analitik Closed-Form
* **Paper Referensi:** *MARec: Metadata Alignment for cold-start Recommendation* (arXiv:2404.13298v3, Amazon ML, 2024)
* **Dataset:** MovieLens 1M (6.040 Pengguna, 3.706 Film Aktif, 1.000.209 Interaksi)
* **Disusun oleh:** [Nama Mahasiswa / NIM]

---

### SLIDE 2: LATAR BELAKANG & PERMASALAHAN COLD-START ITEM
* **Kategori Header:** 1. Problem Formulation
* **Judul Slide:** Mengapa Cold-Start Item Begitu Menantang pada Recommender System?
* **Kolom Kiri — Dilema Collaborative Filtering (CF):**
  * **Ketergantungan Historis:** Algoritma CF murni (EASE, SLIM, MF) belajar dari pola ko-okurensi interaksi klik $X$.
  * **Kondisi Item Baru:** Item yang baru dirilis belum memiliki riwayat klik/rating dari pengguna mana pun ($X_{\cdot j} = \mathbf{0}$).
  * **Dampak Matematis:** Kolom ke-$j$ pada matriks kovarians $X^T X$ bernilai 0 mutlak, menyebabkan bobot rekomendasi model $\Theta_{\cdot j} = \mathbf{0}$.
  * **Akibat Fatal:** Item baru tidak akan pernah direkomendasikan, menurunkan retensi produk baru dan pengalaman pengguna.
* **Kolom Kanan — Solusi Proposed Method MARec:**
  * **Metadata Alignment:** Menyelaraskan (*align*) kemiripan metadata konten item ke dalam ruang kemiripan *Collaborative Filtering*.
  * **Popularity-Aware Regularization ($D^R$):** Secara selektif memberi bobot metadata maksimum ($d_j = \beta$) khusus pada item *cold-start*, dan menonaktifkan metadata ($d_j = 0$) pada item populer yang sudah banyak klik.
  * **Solusi Analitik (*Closed-Form*):** Dilatih dalam satu langkah inversi matriks tanpa proses *gradient descent* berulang-ulang (*epoch*).
  * **Hasil:** Menghasilkan rekomendasi berkualitas tinggi pada item baru tanpa merusak akurasi pada item lama.

---

### SLIDE 3: ARSITEKTUR METODE MAREC (3 KOMPONEN UTAMA)
* **Kategori Header:** 2. Framework & Proposed Method
* **Judul Slide:** Arsitektur 3 Komponen Proposed Method MARec (Section 3.1 – 3.4)
* **Kotak 1 — Embedding Model ($f_\phi^E$):**
  * Mengubah $N$ atribut metadata item $F^{(k)}$ menjadi representasi fitur numerik padat.
  * Sesuai *Section 4.3*, menggunakan fungsi identitas $f_\phi^E = I$:
    * Atribut 1: Genre (Multi-Hot Encoding 18 genre).
    * Atribut 2: Judul Film (TF-IDF Vectorizer, 1.000 fitur).
    * Atribut 3: Tahun & Dekade Rilis (Multi-Hot Encoding 91 fitur).
* **Kotak 2 — Alignment Model ($f_\zeta^A$):**
  * **Smoothed Cosine Similarity (Persamaan 4):**  
    $G_{ij}^{(k)} = \frac{z_i^{(k)} \cdot z_j^{(k)}}{\|z_i^{(k)}\|_2 \|z_j^{(k)}\|_2 + \delta}$ (meredam kemiripan palsu pada vektor jarang).
  * **Kombinasi Orde 1 & Orde 2 (Persamaan 5):**  
    $G = \sum_k \mu_k G^{(k)} + \sum_{k<l} \mu_{kl} (G^{(k)} \odot G^{(l)})$ (menangkap interaksi non-linear antar-atribut).
  * **Fungsi Alignment (Persamaan 6):**  
    $f^A(X, f^E(F)) = \alpha \cdot X \, G \, D^R$ dengan $D^R = \text{diag}(d_j)$.
* **Kotak 3 — Backbone Closed-Form ($f_\theta^B$):**
  * **Fungsi Objektif (Persamaan 8):**  
    $\min_\Theta \|X - X\Theta\|_F^2 + \lambda_1 \|\Theta\|_F^2 + \|X\Theta D^R - f^A\|_F^2 \quad \text{s.t. } \text{diag}(\Theta) = 0$.
  * **Solusi Analitik Closed-Form (Persamaan 9):**  
    $P = (X^T X + \lambda_1 I + X^T f^A)^{-1}$  
    $\tilde{\Theta} = P (X^T X + X^T f^A)$  
    $\Theta = \tilde{\Theta} - P \cdot \text{diag}(\tilde{\Theta})/\text{diag}(P)$.
  * **Inferensi Rekomendasi:** Skor $\hat{s}_u = x_u \Theta$.

---

### SLIDE 4: DETAIL MATEMATIS D^R & KEUNGGULAN CLOSED-FORM
* **Kategori Header:** 2. Theoretical Foundation
* **Judul Slide:** Mengapa Regularisasi $D^R$ & Solusi Closed-Form Menjadi Kunci Sukses?
* **Kolom Kiri — Fungsi Regularisasi Popularitas $D^R$ (Eq. 6 & Sec 4.3):**
  * Didefinisikan sebagai fungsi *step linear decreasing* terhadap jumlah klik training $r^{(j)}$:
    $$d_j = h(r^{(j)}) = \begin{cases} \frac{\beta}{p}(p - r^{(j)}) & \text{jika } r^{(j)} \le p \\ 0 & \text{jika } r^{(j)} > p \end{cases}$$
  * $p$ adalah persentil ke-10 jumlah klik item *warm* training (pada MovieLens 1M, $p = 7.0$ klik, $\beta = 100.0$).
  * **Kondisi Item Cold-Start ($r^{(j)} = 0$):** $d_j = \beta = 100.0$ (Maksimum! Metadata mendapat prioritas penuh).
  * **Kondisi Item Populer ($r^{(j)} > p$):** $d_j = 0.0$ (Metadata dinonaktifkan agar tidak menimbulkan bias konten yang mengganggu data kolaboratif).
* **Kolom Kanan — Keunggulan Solusi Analitik Closed-Form (Eq. 9):**
  * **Tanpa Iterasi/Epoch:** Model langsung selesai dalam 1 tahap inversi matriks pasti tanpa butuh berminggu-minggu *tuning learning rate*.
  * **Deterministik & Cembung (Convex):** Menjamin tercapainya titik optimal global tanpa resiko terjebak *local minima*.
  * **Proyeksi Sinyal Kolaboratif:** Suku $X^T f^A = \alpha (X^T X) G D^R$ memproyeksikan pola interaksi pengguna pada item *warm* ke kolom item *cold-start*.
  * **Sangat Cepat:** Melatih 3.706 item pada MovieLens 1M tuntas dalam waktu ~35 detik.

---

### SLIDE 5: DATASET MOVIELENS 1M & PROTOKOL COLD SPLIT (CSV)
* **Kategori Header:** 3. Dataset & Preprocessing
* **Judul Slide:** Dataset MovieLens 1M & Protokol Cold Split Sesuai Paper (60/20/20)
* **Kolom Kiri — Karakteristik Data & Prosedur Split:**
  * **Dataset Utama:** MovieLens 1M (6.040 user, 3.706 film aktif, 1.000.209 interaksi biner, densitas 4,47%).
  * **Protokol Split (Section 4.1):** Mengikuti protokol standar paper untuk eksperimen *cold split*:
    * **1. Train Warm Set (60%):** 2.224 item film (617.281 klik interaksi training).
    * **2. Cold Validation Set (20%):** 741 item film (208.544 klik interaksi, $r^{(j)} = 0$ di training).
    * **3. Cold Test Set (20%):** 741 item film (174.384 klik interaksi ground-truth, $r^{(j)} = 0$ di training).
* **Kolom Kanan — Struktur File Output (.csv) di Folder Proyek:**
  * `dataset/ml-1m/cold_split/items_split_info.csv`: Status split 3.706 film, total klik asli, klik training ($r_j$), dan bobot $d_j$.
  * `dataset/ml-1m/cold_split/train_warm_interactions.csv`: Log interaksi training warm ($617.281$ baris).
  * `dataset/ml-1m/cold_split/val_cold_interactions.csv`: Log interaksi validasi cold-start ($208.544$ baris).
  * `dataset/ml-1m/cold_split/test_cold_interactions.csv`: Log interaksi pengujian akhir cold-start ($174.384$ baris).
  * `dataset/ml-1m/cold_split/sample_top10_recommendations_cold_test.csv`: Sampel output rekomendasi cold-start untuk 100 user.
  * `dataset/ml-1m/cold_split/evaluation_results_cold_test.csv`: Rekapitulasi metrik evaluasi.

---

### SLIDE 6: SIMULASI KONKRET PERHITUNGAN MATRIKS (4 USER x 5 FILM)
* **Kategori Header:** 4. Step-by-Step Matrix Calculation
* **Judul Slide:** Simulasi Perhitungan Matriks Langkah demi Langkah (4 User x 5 Film Nyata)
* **Kolom Kiri — Sub-Matriks Input & Kemiripan Metadata:**
  * **5 Film Nyata:**
    * Warm: $I_1$ (Toy Story 1995), $I_2$ (A Bug's Life 1998), $I_3$ (Sudden Death 1995).
    * Cold-Start ($0$ klik): $I_4$ (Balto 1995), $I_5$ (Heat 1995).
  * **Matriks Training $X$ (4x5):**  
    $U_1 = [1, 1, 0, 0, 0]$, $U_2 = [1, 1, 0, 0, 0]$, $U_3 = [1, 0, 0, 0, 0]$, $U_4 = [0, 0, 1, 0, 0]$.  
    *(Kolom $I_4$ dan $I_5$ bernilai 0 mutlak).*
  * **Kemiripan Metadata $G$ (Eq. 4 & 5):**  
    $G_{1,4}$ (Toy Story vs Balto) = $0.9697$; $G_{3,5}$ (Sudden Death vs Heat) = $0.6490$.
* **Kolom Kanan — Matriks Bobot $\Theta$ & Rekomendasi:**
  * **Solusi Closed-Form $\Theta$ (Eq. 9, $\lambda_1 = 2.0$):**  
    $\Theta_{1,4} = 2.5107$ (Toy Story $\to$ Balto); $\Theta_{2,4} = 1.8351$ (Bug's Life $\to$ Balto); $\Theta_{3,5} = 0.5524$ (Sudden Death $\to$ Heat).
  * **Skor Prediksi Rekomendasi ($\hat{s} = x \Theta$):**
    * **User $U_1$ (suka animasi $I_1, I_2$):**  
      $\hat{s}_{U_1, I_4} = 1(2.5107) + 1(1.8351) = \mathbf{4.3458}$ vs $\hat{s}_{U_1, I_5} = \mathbf{0.2171}$.  
      $\to$ **Rank 1 Rekomendasi Cold:** $I_4$ (Balto) (**HIT Sempurna!** $\text{HR@1} = 1.0, \text{NDCG@1} = 1.0$).
    * **User $U_4$ (suka aksi $I_3$):**  
      $\hat{s}_{U_4, I_5} = 1(0.5524) = \mathbf{0.5524}$ vs $\hat{s}_{U_4, I_4} = \mathbf{0.0851}$.  
      $\to$ **Rank 1 Rekomendasi Cold:** $I_5$ (Heat) (**HIT Sempurna!** $\text{HR@1} = 1.0, \text{NDCG@1} = 1.0$).

---

### SLIDE 7: TRACE USER QUERY NYATA (FULL DATASET MOVIELENS 1M)
* **Kategori Header:** 4. Concrete End-to-End Walkthrough
* **Judul Slide:** Pelacakan User Query Nyata: `UserID = 25` pada Model Penuh (3.706 Film)
* **Kolom Kiri — Profil User & Dekomposisi Bobot $\Theta_{ij}$:**
  * **Profil Pengguna:** `UserID = 25` (Pria, Mahasiswa, Usia 18–24).
  * **Histori Klik Training Warm:** Menonton 43 film Sci-Fi/Adventure/Action (*Star Trek III & IV, Jurassic Park, Star Wars VI, Deep Impact*).
  * **Ground-Truth Cold Test:** Menyimpan 16 film baru yang disukai user di data test.
  * **Bagaimana MARec Bekerja:**  
    Meskipun *Star Trek: The Wrath of Khan (1982)* berstatus cold ($0$ klik saat training), MARec mentransfer bobot $\Theta$ yang sangat tinggi dari film sejenis yang ditonton user:
    * $\Theta_{\text{StarTrekIII}, 1374} = 36.31$
    * $\Theta_{\text{StarTrekIV}, 1374} = 35.83$  
    Menghasilkan skor prediksi fantastis sebesar **$507.749$**!
* **Kolom Kanan — Hasil Top-10 Rekomendasi Cold Test untuk `UserID = 25`:**
  * **Rank 1:** *Star Trek: The Wrath of Khan (1982)* [Sci-Fi] Score=507.7 $\to$ **HIT!** (DCG = 1.0000)
  * **Rank 2:** *Superman III (1983)* [Action|Sci-Fi] Score=451.8 $\to$ Miss
  * **Rank 3:** *Judge Dredd (1995)* [Action|Sci-Fi] Score=435.9 $\to$ Miss
  * **Rank 4:** *Time Tracers (1995)* [Action|Sci-Fi] Score=427.7 $\to$ Miss
  * **Rank 5:** *Star Kid (1997)* [Adventure|Sci-Fi] Score=392.1 $\to$ Miss
  * **Rank 6:** *The Lost World: Jurassic Park (1997)* [Sci-Fi] Score=384.3 $\to$ **HIT!** (DCG = 0.3562)
  * **Rank 7:** *Armageddon (1998)* [Action|Sci-Fi] Score=379.4 $\to$ **HIT!** (DCG = 0.3333)
  * **Rank 8:** *The Abyss (1989)* [Action|Sci-Fi] Score=375.5 $\to$ Miss
  * **Rank 9:** *Galaxy Quest (1999)* [Adventure|Sci-Fi] Score=363.1 $\to$ **HIT!** (DCG = 0.3010)
  * **Rank 10:** *The Navigator (1988)* [Adventure|Sci-Fi] Score=337.7 $\to$ **HIT!** (DCG = 0.2891)
  * **Evaluasi Manual `@K=10`:**  
    $\text{HR@10} = 5 / \min(10, 16) = 5/10 = \mathbf{0.5000}$ (50%)  
    $\text{DCG@10} = 2.2796, \text{IDCG@10} = 4.5436 \implies \text{NDCG@10} = \mathbf{0.5017}$ (50,17%).

---

### SLIDE 8: HASIL EVALUASI MODEL & PEMBAHASAN
* **Kategori Header:** 5. Evaluation & Performance
* **Judul Slide:** Hasil Evaluasi Metrik & Pembahasan pada Data Test MovieLens 1M
* **Kolom Kiri — Hasil Metrik pada Data Test Cold-Start (741 Film, 6.030 User):**
  * **`HR@10` = 0.2401 (24,01%):**  
    Rata-rata 24,01% film *cold-start* yang disukai user berhasil ditebak tepat pada Top-10 rekomendasi.
  * **`NDCG@10` = 0.2571 (25,71%):**  
    Nilai NDCG lebih tinggi dari HR membuktikan bahwa rekomendasi relevan berada di posisi teratas (Rank 1 s/d 3).
  * **`HR@25` = 0.2600 (26,00%)** & **`NDCG@25` = 0.2494 (24,94%)**.
  * **Konsistensi Validasi:**  
    Cold Validation Set meraih $\text{HR@10} = 0.2472$ dan $\text{NDCG@10} = 0.2555$, menunjukkan model tidak mengalami *overfitting*.
* **Kolom Kanan — Pembahasan & Kesesuaian dengan Paper:**
  * **Sesuai Eksperimen Paper (Tabel 3):**  
    Pada dataset MovieLens Hetrec dengan split 60/20/20 yang sama, paper mencatat $\text{HR@10} = 0.2928$. Nilai implementasi kita pada MovieLens 1M ($0.2401$) berada pada rentang yang sangat konsisten dan valid.
  * **Efektivitas Penyelarasan Metadata:**  
    Mengatasi kegagalan total model CF murni (Pure EASE tanpa alignment hanya meraih $\text{HR@10} \approx 0.06$ / tebakan acak).
  * **Melampaui Content-Based Tradisional:**  
    Mengungguli ItemKNN murni ($\text{HR@10} \approx 0.14$) hingga $+68.4\%$ berkat proyeksi ko-okurensi kolaboratif.

---

### SLIDE 9: KESIMPULAN & TANYA JAWAB
* **Kategori Header:** 6. Conclusion & Summary
* **Judul Slide:** Kesimpulan Implementasi Proposed Method MARec Cold-Start
* **Kotak Kesimpulan Utama:**
  * **1. Solusi Efektif Masalah Cold-Start:** MARec membuktikan bahwa keterbatasan data interaksi pada item baru dapat diatasi secara elegan melalui penyelarasan representasi metadata ke ruang kemiripan kolaboratif.
  * **2. Keunggulan Closed-Form (Eq. 9):** Untuk skenario *cold-start*, Closed-Form EASE-MARec (Persamaan 9) merupakan pilihan terbaik karena paling akurat dan efisien (tidak membutuhkan *epoch* atau *gradient descent* berulang-ulang).
  * **3. Keberhasilan Popularity Regularization ($D^R$):** Penalti popularitas terbukti mencegah model terdistorsi oleh film populer saat merekomendasikan film baru.
  * **4. Kesiapan Artefak Proyek:** Seluruh script pemodelan, dataset split `.csv`, notebook demonstrasi, laporan tertulis, dan presentasi telah terintegrasi secara modular dan dapat direproduksi dengan mudah.
* **Penutup:** *Terima Kasih! Sesi Tanya Jawab (Q&A).*
