# Implementasi Proposed Method MARec Full Closed-Form (Metadata Alignment for Cold-Start Recommendation) pada Dataset MovieLens 1M

**Referensi Paper:** Julien Monteil, Volodymyr Vaskovych, Wentao Lu, Anirban Majumder, & Anton van den Hengel (2024). *MARec: Metadata Alignment for cold-start Recommendation*. arXiv:2404.13298v3 ([Marec.pdf](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/Marec.pdf)).  
**Dataset:** MovieLens 1M ([`dataset/ml-1m/`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m)).  
**Metode yang Diimplementasikan:** **Proposed Method MARec Full Closed-Form (Persamaan 4, 5, 6, 8, dan 9)** untuk **Cold-Start Item Recommendation**.

---

## 1. Metode / Framework yang Dipilih: MARec Full Closed-Form (Cold-Start)

### 1.1 Permasalahan Cold-Start pada Sistem Rekomendasi
Pada skenario **Cold-Start Item**, terdapat item baru $j \in \mathcal{I}_{\text{cold}}$ yang baru masuk ke dalam platform sehingga belum memiliki histori klik atau interaksi dari pengguna mana pun pada matriks interaksi training $X \in \{0, 1\}^{|\mathcal{U}| \times |\mathcal{I}|}$ (seluruh kolom ke-$j$ bernilai nol: $X_{\cdot j} = \mathbf{0}$). Akibatnya, matriks ko-okurensi kolaboratif $X^T X$ memiliki nilai nol pada seluruh baris dan kolom item *cold-start* tersebut, sehingga metode *Collaborative Filtering* murni tidak dapat merekomendasikan item baru.

### 1.2 Arsitektur 3 Komponen MARec Full Closed-Form (Section 3.1 – 3.4)
**MARec (*Metadata Alignment for cold-start Recommendation*)** menyelaraskan kemiripan berbasis metadata item ke dalam ruang kemiripan *Collaborative Filtering* melalui 3 komponen berurutan:

1. **Komponen 1 — Embedding Model ($f_\phi^E$)** *(Section 3.2 & 4.3)*  
   Mengubah setiap atribut metadata ke-$k$ dari item ($F^{(k)} \in \mathbb{R}^{|\mathcal{I}| \times n_k}$) menjadi vektor representasi fitur $z_j^{(k)} = f_\phi^E(F_{\cdot j}^{(k)})$. Sesuai *Section 4.3*, digunakan fungsi identitas $f_\phi^E = I$ di atas fitur teks yang diekstrak dengan **TF-IDF** (`max_features=1000`) dan fitur kategorikal yang diekstrak dengan **Multi-Hot Encoding**.

2. **Komponen 2 — Alignment Model ($f_\zeta^A$)** *(Section 3.3, Persamaan 4–6)*  
   - **Langkah A — Smoothed Cosine Similarity per Atribut (Persamaan 4):**  
     Untuk setiap atribut metadata ke-$k \in \{1, \dots, N\}$, dihitung kemiripan antar-item $i, j \in \mathcal{I}$:
     $$G_{ij}^{(k)} = \frac{z_i^{(k)} \cdot z_j^{(k)}}{\|z_i^{(k)}\|_2 \cdot \|z_j^{(k)}\|_2 + \delta}$$
     di mana $\delta > 0$ adalah *smoothing parameter* untuk meredam kemiripan palsu pada vektor fitur yang jarang (*sparse*).
   - **Langkah B — Penggabungan Matriks Kemiripan Lintas Atribut (Persamaan 5):**  
     Menggabungkan matriks kemiripan masing-masing atribut ($G^{(k)}$) beserta interaksi perkalian pasangan atribut ($G^{(k)} \odot G^{(l)}$):
     $$G = g\left(f^E(F)\right) = \sum_{k=1}^N \mu_k G^{(k)} + \sum_{k < l} \mu_{kl} \left(G^{(k)} \odot G^{(l)}\right)$$
   - **Langkah C — Fungsi Alignment dengan Regularisasi Penurun Popularitas $D^R$ (Persamaan 6 & Section 4.3):**  
     $$f^A\left(X, f^E(F)\right) = \alpha \cdot X \, g\left(f^E(F)\right) D^R = \alpha \cdot X \, G \, D^R$$
     di mana $\alpha > 0$ adalah faktor skala, dan $D^R = \text{diag}(d_1, \dots, d_{|\mathcal{I}|}) \in \mathbb{R}_+^{|\mathcal{I}| \times |\mathcal{I}|}$ adalah matriks diagonal regularisasi yang memberikan bobot metadata sebagai fungsi menurun terhadap jumlah klik historis item $r^{(j)} = \sum_{u \in \mathcal{U}} X_{uj}$ (*Section 4.3*):
     $$d_j = h\left(r^{(j)}\right) = \begin{cases} \frac{\beta}{p}\left(p - r^{(j)}\right) & \text{jika } r^{(j)} \le p \\ 0 & \text{jika } r^{(j)} > p \end{cases}$$
     di mana $p$ adalah persentil ke-10 dari distribusi jumlah klik item pada data training:
     - Untuk **item populer** ($r^{(j)} > p$): $d_j = 0$ (tidak membutuhkan regularisasi metadata karena sinyal klik kolaboratif sudah kuat).
     - Untuk **item cold-start** ($r^{(j)} = 0$): $d_j = \frac{\beta}{p}(p - 0) = \beta$ (mendapatkan bobot *alignment* metadata maksimum).

3. **Komponen 3 — Backbone Model ($f_\theta^B$ — EASE-MARec Closed-Form)** *(Section 3.4, Persamaan 8 & 9)*  
   MARec mengoptimalkan fungsi objektif gabungan (**Persamaan 8**):
   $$\min_{\Theta} \|X - X\Theta\|_F^2 + \lambda_1 \|\Theta\|_F^2 + \left\|X\Theta D^R - f^A\left(X, f^E(F)\right)\right\|_F^2 \quad \text{s.t. } \text{diag}(\Theta) = 0$$
   Optimisasi ini memiliki solusi analitik **Closed-Form (Persamaan 9)** untuk mendapatkan matriks bobot item-item $\Theta \in \mathbb{R}^{|\mathcal{I}| \times |\mathcal{I}|}$ secara langsung tanpa iterasi *epoch* (dengan $\lambda_0 = 0$):
   $$P = \left(X^T X + \lambda_1 I + X^T f^A\left(X, f^E(F)\right)\right)^{-1}$$
   $$\tilde{\Theta} = P \left(X^T X + X^T f^A\left(X, f^E(F)\right)\right) = I - \lambda_1 P$$
   $$\Theta = \tilde{\Theta} - P \cdot \text{diag}\left(\frac{\text{diag}(\tilde{\Theta})}{\text{diag}(P)}\right)$$
   Saat inferensi (pemberian rekomendasi), untuk pengguna $u$ dengan vektor histori klik $x_u = X_{u\cdot} \in \{0, 1\}^{1 \times |\mathcal{I}|}$, skor prediksi untuk setiap item $j \in \mathcal{I}$ adalah:
   $$\hat{s}_u = x_u \Theta \implies \hat{s}_{uj} = \sum_{i \in \mathcal{I}_{\text{warm}}} x_{ui} \, \Theta_{ij}$$

---

## 2. Contoh Input, Preprocessing, Perhitungan Metode, dan Hasil Output

### 2.1 Contoh Input Mentah dari Folder `dataset/ml-1m`
1. **File [`dataset/ml-1m/movies.dat`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/movies.dat)** (`MovieID::Title (Year)::Genres`):
   ```text
   1::Toy Story (1995)::Animation|Children's|Comedy
   2::Jumanji (1995)::Adventure|Children's|Fantasy
   6::Heat (1995)::Action|Crime|Thriller
   9::Sudden Death (1995)::Action
   13::Balto (1995)::Animation|Children's
   ```
2. **File [`dataset/ml-1m/ratings.dat`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/ratings.dat)** (`UserID::MovieID::Rating::Timestamp`):
   ```text
   1::1193::5::978300760
   1::661::3::978302109
   1::914::3::978301968
   1::2355::5::978824291
   1::595::5::978824268
   ```

### 2.2 Tahapan Preprocessing & Cold-Start Split (Sesuai Section 4.1 & 4.3 Paper MARec)
1. **Penyaringan Item Aktif & Binarisasi Matriks Klik ($X$):**  
   Disaring item film yang memiliki interaksi di `ratings.dat`, menghasilkan **$|\mathcal{U}| = 6.040$ pengguna**, **$|\mathcal{I}| = 3.706$ item film aktif**, dan **$1.000.209$ interaksi** (densitas **$4,47\%$**, persis sesuai **Tabel 2** paper MARec). Seluruh interaksi rating dikonversi menjadi matriks klik biner $X \in \{0, 1\}^{6040 \times 3706}$ ($X_{uj} = 1$ jika user $u$ pernah merating film $j$, dan $0$ jika belum).
2. **Pembagian Cold-Start Item Split (60% Train Warm / 20% Cold Validation / 20% Cold Test) & Ekspor `.csv`:**  
   Sesuai protokol *Section 4.1* pada paper MARec, seluruh $3.706$ item dibagi secara acak (`seed=42`) menjadi 3 kelompok item yang saling lepas dan disimpan ke dalam folder [`dataset/ml-1m/cold_split/`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split):
   - **60% Warm Training Items ($2.224$ film):** Disimpan di [`train_warm_interactions.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/train_warm_interactions.csv) ($617.281$ interaksi klik).
   - **20% Cold-Start Validation Items ($741$ film):** Disimpan di [`val_cold_interactions.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/val_cold_interactions.csv) ($208.544$ interaksi klik; di-nol-kan pada $X_{\text{train}}$ sehingga $r^{(j)} = 0$).
   - **20% Cold-Start Test Items ($741$ film):** Disimpan di [`test_cold_interactions.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/test_cold_interactions.csv) ($174.384$ interaksi klik; di-nol-kan pada $X_{\text{train}}$ sehingga $r^{(j)} = 0$).
   - Informasi pembagian setiap film beserta jumlah klik training $r^{(j)}$ dan bobot diagonal $d_j$ disimpan pada [`items_split_info.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/items_split_info.csv).
3. **Ekstraksi Fitur Metadata Item ($F^{(1)}, F^{(2)}, F^{(3)}$):**
   - **Atribut 1 — Genres ($F^{(1)} \in \{0, 1\}^{3706 \times 18}$):** Multi-hot encoding terhadap 18 kategori genre film.
   - **Atribut 2 — Title TF-IDF ($F^{(2)} \in \mathbb{R}^{3706 \times 1000}$):** Vektorisasi TF-IDF pada kata-kata judul film bersih (`max_features=1000`).
   - **Atribut 3 — Release Year & Decade ($F^{(3)} \in \{0, 1\}^{3706 \times 91}$):** Multi-hot encoding tahun rilis (81 tahun) dan dekade rilis (10 dekade).

### 2.3 Contoh Hasil Output Rekomendasi Cold-Start Test Set (`UserID = 25`)
Berikut adalah hasil output Top-10 rekomendasi film **Cold-Start Test Set** ($741$ film yang memiliki $0$ klik saat training) dari **MARec Full Closed-Form (Eq. 9)** untuk **`UserID = 25`** (lengkapnya tersimpan di [`sample_top10_recommendations_cold_test.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/sample_top10_recommendations_cold_test.csv)):

| Rank | MovieID | Judul Film Cold-Start (`test_cold`) | Genre | Skor Prediksi ($\hat{s}_{uj}$) | Status Ground-Truth |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **1** | 1374 | *Star Trek: The Wrath of Khan (1982)* | Action\|Adventure\|Sci-Fi | `507.749` | **HIT (Ground Truth)** |
| **2** | 2642 | *Superman III (1983)* | Action\|Adventure\|Sci-Fi | `451.759` | Miss |
| **3** | 173 | *Judge Dredd (1995)* | Action\|Adventure\|Sci-Fi | `435.931` | Miss |
| **4** | 1720 | *Time Tracers (1995)* | Action\|Adventure\|Sci-Fi | `427.669` | Miss |
| **5** | 1750 | *Star Kid (1997)* | Adventure\|Children's\|Fantasy\|Sci-Fi | `392.137` | Miss |
| **6** | 1544 | *The Lost World: Jurassic Park (1997)* | Action\|Adventure\|Sci-Fi\|Thriller | `384.339` | **HIT (Ground Truth)** |
| **7** | 1917 | *Armageddon (1998)* | Action\|Adventure\|Sci-Fi\|Thriller | `379.414` | **HIT (Ground Truth)** |
| **8** | 1127 | *The Abyss (1989)* | Action\|Adventure\|Sci-Fi\|Thriller | `375.476` | Miss |
| **9** | 3175 | *Galaxy Quest (1999)* | Adventure\|Comedy\|Sci-Fi | `363.100` | **HIT (Ground Truth)** |
| **10** | 2173 | *The Navigator: A Mediaeval Odyssey (1988)* | Adventure\|Fantasy\|Sci-Fi | `337.693` | **HIT (Ground Truth)** |

---

## 3. Evaluasi terhadap Hasil Rekomendasi dan Contoh Perhitungannya

### 3.1 Formulasi Metrik Evaluasi (Section 4.2, Persamaan 12 & 13)
Pada himpunan pengguna uji $\mathcal{U}' \subseteq \mathcal{U}$, misalkan $\mathcal{I}_u \subseteq \mathcal{I}_{\text{test\_cold}}$ adalah himpunan item *cold-start* yang benar-benar diklik oleh pengguna $u$ pada data uji, dan $r_{ui} \in \{1, 2, \dots, |\mathcal{I}_{\text{test\_cold}}|\}$ adalah peringkat (*rank*) prediksi item $i$ untuk pengguna $u$:

1. **Hit Rate at $K$ (`hr@k` — Persamaan 12):**
   $$\text{hr@k} = \frac{1}{|\mathcal{U}'|} \sum_{u \in \mathcal{U}'} \frac{\sum_{i \in \mathcal{I}_u} \mathbb{I}(r_{ui} \le k)}{\min(k, |\mathcal{I}_u|)}$$
2. **Normalized Discounted Cumulative Gain at $K$ (`ndcg@k` — Persamaan 13):**
   $$\text{ndcg@k} = \frac{1}{|\mathcal{U}'|} \sum_{u \in \mathcal{U}'} \left( \frac{\text{DCG}_u\text{@}k}{\text{IDCG}_u\text{@}k} \right) = \frac{1}{|\mathcal{U}'|} \sum_{u \in \mathcal{U}'} \left( \sum_{i \in \mathcal{I}_u} \frac{\mathbb{I}(r_{ui} \le k)}{\log_2(1 + r_{ui})} \Bigg/ \sum_{j=1}^{\min(k, |\mathcal{I}_u|)} \frac{1}{\log_2(1 + j)} \right)$$

### 3.2 Hasil Evaluasi MARec Full Closed-Form (Eq. 9) pada Dataset MovieLens 1M
Hasil evaluasi rata-rata di seluruh pengguna pada **Cold Validation Set (20% = 741 item)** dan **Cold Test Set (20% = 741 item)** (tersimpan di [`evaluation_results_cold_test.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/evaluation_results_cold_test.csv)):

| Split Evaluasi Cold-Start | Metode | Jumlah User Uji ($|\mathcal{U}'|$) | `hr@10` | `ndcg@10` | `hr@25` | `ndcg@25` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Validation Set** (20% = 741 Item) | **MARec Full Closed-Form (Eq. 9)** | `6.035` | `0.2472` | `0.2555` | `0.2634` | `0.2535` |
| **Cold Test Set** (20% = 741 Item) | **MARec Full Closed-Form (Eq. 9)** | `6.030` | **`0.2401`** | **`0.2571`** | **`0.2600`** | **`0.2494`** |

### 3.3 Contoh Perhitungan Manual Evaluasi (`hr@10` dan `ndcg@10` pada `UserID = 25`)
Mari kita hitung secara manual nilai `hr@10` dan `ndcg@10` untuk **`UserID = 25`** berdasarkan tabel Top-10 rekomendasi di Bagian 2.3:
- **Diketahui:**
  - $k = 10$.
  - Jumlah item *Cold-Start Test* pada ground-truth `UserID = 25` adalah $|\mathcal{I}_{25}| = 16$ film.
  - Maka penyebut normalisasi adalah $\min(k, |\mathcal{I}_{25}|) = \min(10, 16) = 10$.
  - Dari Top-10 rekomendasi MARec untuk `UserID = 25`, terdapat **5 item yang HIT** ($\mathbb{I}(r_{25, i} \le 10) = 1$), yaitu pada peringkat:
    - **Rank $r = 1$:** *Star Trek: The Wrath of Khan (1982)* $\to \frac{1}{\log_2(1+1)} = \frac{1}{1.0000} = 1.0000$
    - **Rank $r = 6$:** *The Lost World: Jurassic Park (1997)* $\to \frac{1}{\log_2(1+6)} = \frac{1}{2.8074} = 0.3562$
    - **Rank $r = 7$:** *Armageddon (1998)* $\to \frac{1}{\log_2(1+7)} = \frac{1}{3.0000} = 0.3333$
    - **Rank $r = 9$:** *Galaxy Quest (1999)* $\to \frac{1}{\log_2(1+9)} = \frac{1}{3.3219} = 0.3010$
    - **Rank $r = 10$:** *The Navigator: A Mediaeval Odyssey (1988)* $\to \frac{1}{\log_2(1+10)} = \frac{1}{3.4594} = 0.2891$

1. **Perhitungan `hr@10` (Persamaan 12):**
   $$\text{hr@10}_{u=25} = \frac{\sum_{i \in \mathcal{I}_{25}} \mathbb{I}(r_{25, i} \le 10)}{\min(10, |\mathcal{I}_{25}|)} = \frac{5}{10} = \mathbf{0.5000}$$

2. **Perhitungan `DCG@10`:**
   $$\text{DCG@10}_{u=25} = 1.0000 + 0.3562 + 0.3333 + 0.3010 + 0.2891 = \mathbf{2.2796}$$

3. **Perhitungan `IDCG@10` (Kondisi Ideal jika 10 item teratas semuanya HIT di Rank 1 s/d 10):**
   $$\text{IDCG@10}_{u=25} = \sum_{j=1}^{10} \frac{1}{\log_2(1 + j)} = 1.0000 + 0.6309 + 0.5000 + 0.4307 + 0.3869 + 0.3562 + 0.3333 + 0.3155 + 0.3010 + 0.2891 = \mathbf{4.5436}$$

4. **Perhitungan `ndcg@10` (Persamaan 13):**
   $$\text{ndcg@10}_{u=25} = \frac{\text{DCG@10}_{u=25}}{\text{IDCG@10}_{u=25}} = \frac{2.2796}{4.5436} = \mathbf{0.5017}$$

---

## 4. Contoh Konkret Perhitungan End-to-End (Dari Sejak User Query sampai Hasil Rekomendasi)

Berikut adalah dua penjabaran perhitungan konkret dari awal sampai akhir:
1. **Bagian 4.1:** Perhitungan matriks lengkap langkah demi langkah pada **Sub-Matriks Konkret 4 User $\times$ 5 Film Asli MovieLens 1M** (3 *Warm Items* dan 2 *Cold-Start Items*).
2. **Bagian 4.2:** Trace perhitungan konkret saat **User Query** (`UserID = 25`) masuk pada **Full Dataset MovieLens 1M** ($3.706$ item).

---

### 4.1 Perhitungan Matriks Langkah demi Langkah (4 User $\times$ 5 Film Asli MovieLens 1M)

#### Langkah 0: Definisi 5 Film dari [`items_split_info.csv`](file:///d:/kuliah/semester%207/sistem%20rekomendasi/project/dataset/ml-1m/cold_split/items_split_info.csv) (3 Warm Items & 2 Cold-Start Items)
| Kode | MovieID | Judul Film | Genre | Tahun | Status di `items_split_info.csv` |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **$I_1$** | `1` | *Toy Story (1995)* | `Animation\|Children's\|Comedy` | `1995` | **Warm Item** (`train_warm`) |
| **$I_2$** | `2355` | *A Bug's Life (1998)* | `Animation\|Children's\|Comedy` | `1998` | **Warm Item** (`train_warm`) |
| **$I_3$** | `9` | *Sudden Death (1995)* | `Action` | `1995` | **Warm Item** (`train_warm`) |
| **$I_4$** | `13` | *Balto (1995)* | `Animation\|Children's` | `1995` | **Cold-Start Item** ($0$ klik di training) |
| **$I_5$** | `6` | *Heat (1995)* | `Action\|Crime\|Thriller` | `1995` | **Cold-Start Item** ($0$ klik di training) |

#### Langkah 1: Matriks Interaksi Klik Training $X \in \{0, 1\}^{4 \times 5}$
Misalkan terdapat 4 pengguna ($U_1, U_2, U_3$ menyukai film animasi; $U_4$ menyukai film *Action*). Karena $I_4$ (*Balto*) dan $I_5$ (*Heat*) adalah **Cold-Start Items**, kolom $I_4$ dan $I_5$ pada matriks training $X$ bernilai $0$:
$$X = \begin{pmatrix}
 & I_1 & I_2 & I_3 & I_4\text{(Cold)} & I_5\text{(Cold)} \\
U_1 & 1 & 1 & 0 & 0 & 0 \\
U_2 & 1 & 1 & 0 & 0 & 0 \\
U_3 & 1 & 0 & 0 & 0 & 0 \\
U_4 & 0 & 0 & 1 & 0 & 0
\end{pmatrix}$$

#### Langkah 2: Preprocessing & Representasi Fitur Metadata $F^{(1)}$ dan $F^{(2)}$ ($f_\phi^E = I$)
- **Atribut 1 — Multi-Hot Genre $F^{(1)} \in \{0, 1\}^{5 \times 6}$** dengan kolom `[Animation, Children's, Comedy, Action, Crime, Thriller]`:
  $$F^{(1)} = \begin{pmatrix}
  1 & 1 & 1 & 0 & 0 & 0 \\
  1 & 1 & 1 & 0 & 0 & 0 \\
  0 & 0 & 0 & 1 & 0 & 0 \\
  1 & 1 & 0 & 0 & 0 & 0 \\
  0 & 0 & 0 & 1 & 1 & 1
  \end{pmatrix}, \quad \text{Norma } \|z_i^{(1)}\|_2 = \begin{pmatrix} \sqrt{3} \\ \sqrt{3} \\ \sqrt{1} \\ \sqrt{2} \\ \sqrt{3} \end{pmatrix} \approx \begin{pmatrix} 1.7321 \\ 1.7321 \\ 1.0000 \\ 1.4142 \\ 1.7321 \end{pmatrix}$$
- **Atribut 2 — One-Hot Tahun Rilis $F^{(2)} \in \{0, 1\}^{5 \times 2}$** dengan kolom `[1995, 1998]`:
  $$F^{(2)} = \begin{pmatrix}
  1 & 0 \\
  0 & 1 \\
  1 & 0 \\
  1 & 0 \\
  1 & 0
  \end{pmatrix}, \quad \text{Norma } \|z_i^{(2)}\|_2 = \begin{pmatrix} 1 \\ 1 \\ 1 \\ 1 \\ 1 \end{pmatrix}$$

#### Langkah 3: Perhitungan Smoothed Cosine Similarity $G^{(1)}, G^{(2)}$ (Persamaan 4) & Kombinasi $G$ (Persamaan 5)
Dengan parameter $\delta = 1.0$, rumus **Persamaan (4)** adalah $G_{ij}^{(k)} = \frac{z_i^{(k)} \cdot z_j^{(k)}}{\|z_i^{(k)}\|_2 \|z_j^{(k)}\|_2 + 1.0}$:
- Contoh perhitungan elemen $G^{(1)}$ (Genre):
  - Antara $I_1$ (*Toy Story*) dan $I_4$ (*Balto* - Cold): $z_1^{(1)} \cdot z_4^{(1)} = 1(1) + 1(1) + 1(0) = 2$.  
    $$G_{1,4}^{(1)} = \frac{2}{\sqrt{3}\sqrt{2} + 1.0} = \frac{2}{\sqrt{6} + 1.0} = \frac{2}{2.44949 + 1.0} = \mathbf{0.5798}$$
  - Antara $I_3$ (*Sudden Death*) dan $I_5$ (*Heat* - Cold): $z_3^{(1)} \cdot z_5^{(1)} = 1(\text{Action}) = 1$.  
    $$G_{3,5}^{(1)} = \frac{1}{\sqrt{1}\sqrt{3} + 1.0} = \frac{1}{1.73205 + 1.0} = \mathbf{0.3660}$$
- Sehingga diperoleh matriks $G^{(1)}$ dan $G^{(2)}$:
  $$G^{(1)} = \begin{pmatrix}
  0.7500 & 0.7500 & 0.0000 & 0.5798 & 0.0000 \\
  0.7500 & 0.7500 & 0.0000 & 0.5798 & 0.0000 \\
  0.0000 & 0.0000 & 0.5000 & 0.0000 & 0.3660 \\
  0.5798 & 0.5798 & 0.0000 & 0.6667 & 0.0000 \\
  0.0000 & 0.0000 & 0.3660 & 0.0000 & 0.7500
  \end{pmatrix}, \quad
  G^{(2)} = \begin{pmatrix}
  0.5 & 0.0 & 0.5 & 0.5 & 0.5 \\
  0.0 & 0.5 & 0.0 & 0.0 & 0.0 \\
  0.5 & 0.0 & 0.5 & 0.5 & 0.5 \\
  0.5 & 0.0 & 0.5 & 0.5 & 0.5 \\
  0.5 & 0.0 & 0.5 & 0.5 & 0.5
  \end{pmatrix}$$
- Selanjutnya, gabungkan dengan **Persamaan (5)** menggunakan $\mu_1 = 1.0, \mu_2 = 0.2, \mu_{12} = 1.0$:
  $$G = 1.0 \, G^{(1)} + 0.2 \, G^{(2)} + 1.0 \, \left(G^{(1)} \odot G^{(2)}\right)$$
  - Contoh untuk $(I_1, I_4)$: $G_{1,4} = 1.0(0.5798) + 0.2(0.5) + 1.0(0.5798 \times 0.5) = 0.5798 + 0.1000 + 0.2899 = \mathbf{0.9697}$
  - Contoh untuk $(I_2, I_4)$: $G_{2,4} = 1.0(0.5798) + 0.2(0.0) + 1.0(0.5798 \times 0.0) = \mathbf{0.5798}$
  - Contoh untuk $(I_3, I_5)$: $G_{3,5} = 1.0(0.3660) + 0.2(0.5) + 1.0(0.3660 \times 0.5) = 0.3660 + 0.1000 + 0.1830 = \mathbf{0.6490}$
  $$G = \begin{pmatrix}
  1.2250 & 0.7500 & 0.1000 & \mathbf{0.9697} & 0.1000 \\
  0.7500 & 1.2250 & 0.0000 & \mathbf{0.5798} & 0.0000 \\
  0.1000 & 0.0000 & 0.8500 & 0.1000 & \mathbf{0.6490} \\
  0.9697 & 0.5798 & 0.1000 & 1.1000 & 0.1000 \\
  0.1000 & 0.0000 & 0.6490 & 0.1000 & 1.2250
  \end{pmatrix}$$

#### Langkah 4: Perhitungan Matriks Regularisasi Popularitas $D^R$ dan Alignment $f^A$ (Persamaan 6)
- Jumlah klik historis tiap item pada matriks $X$: $r = [3, \; 2, \; 1, \; 0, \; 0]$.
- Dengan ambang popularitas $p = 2.0$ dan $\beta = 4.0$ ($k = \beta / p = 2.0$), fungsi $d_j = h(r^{(j)}) = \max(0, \; 2.0(2.0 - r^{(j)}))$ menghasilkan:
  $$D^R = \text{diag}(0, \; 0, \; 2, \; 4, \; 4)$$
- Maka matriks **Alignment $f^A(X, f^E(F)) = \alpha \cdot X \, G \, D^R$** (dengan $\alpha = 1.0$) adalah:
  $$f^A = X \, G \, D^R = \begin{pmatrix}
   & I_1 & I_2 & I_3 & I_4\text{(Cold)} & I_5\text{(Cold)} \\
  U_1 & 0.0 & 0.0 & 0.20 & \mathbf{6.1980} & 0.4000 \\
  U_2 & 0.0 & 0.0 & 0.20 & \mathbf{6.1980} & 0.4000 \\
  U_3 & 0.0 & 0.0 & 0.20 & \mathbf{3.8788} & 0.4000 \\
  U_4 & 0.0 & 0.0 & 1.70 & 0.4000 & \mathbf{2.5962}
  \end{pmatrix}$$

#### Langkah 5: Perhitungan Solusi Closed-Form MARec $\Theta$ (Persamaan 9)
1. **Matriks Co-Occurrence Kolaboratif $X^T X$ dan Proyeksi Alignment $X^T f^A$:**
   $$X^T X = \begin{pmatrix}
   3 & 2 & 0 & 0 & 0 \\
   2 & 2 & 0 & 0 & 0 \\
   0 & 0 & 1 & 0 & 0 \\
   0 & 0 & 0 & 0 & 0 \\
   0 & 0 & 0 & 0 & 0
   \end{pmatrix}, \quad
   X^T f^A = \begin{pmatrix}
   0.0 & 0.0 & 0.60 & \mathbf{16.2747} & 1.2000 \\
   0.0 & 0.0 & 0.40 & \mathbf{12.3959} & 0.8000 \\
   0.0 & 0.0 & 1.70 & 0.4000 & \mathbf{2.5962} \\
   0.0 & 0.0 & 0.00 & 0.0000 & 0.0000 \\
   0.0 & 0.0 & 0.00 & 0.0000 & 0.0000
   \end{pmatrix}$$

2. **Matriks Invers $P = (X^T X + \lambda_1 I + X^T f^A)^{-1}$ (dengan $\lambda_1 = 2.0$):**
   $$P = \begin{pmatrix}
   0.2500 & -0.1250 & -0.0213 & -1.2553 & -0.0724 \\
   -0.1250 & 0.3125 & -0.0106 & -0.9176 & -0.0362 \\
   0.0000 & 0.0000 & 0.2128 & -0.0426 & -0.2762 \\
   0.0000 & 0.0000 & 0.0000 & 0.5000 & 0.0000 \\
   0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.5000
   \end{pmatrix}$$

3. **Matriks $\tilde{\Theta} = P(X^T X + X^T f^A)$ dan Matriks Bobot Akhir $\Theta = \tilde{\Theta} - P \cdot \text{diag}(\tilde{\Theta}) / \text{diag}(P)$:**
   $$\tilde{\Theta} = \begin{pmatrix}
   0.5000 & 0.2500 & 0.0426 & 2.5107 & 0.1448 \\
   0.2500 & 0.3750 & 0.0213 & 1.8351 & 0.0724 \\
   0.0000 & 0.0000 & 0.5745 & 0.0851 & 0.5524 \\
   0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 \\
   0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000
   \end{pmatrix} \implies
   \Theta = \begin{pmatrix}
    & I_1 & I_2 & I_3 & I_4\text{(Cold: Balto)} & I_5\text{(Cold: Heat)} \\
   I_1 & 0.0000 & 0.4000 & 0.1000 & \mathbf{2.5107} & 0.1448 \\
   I_2 & 0.5000 & 0.0000 & 0.0500 & \mathbf{1.8351} & 0.0724 \\
   I_3 & 0.0000 & 0.0000 & 0.0000 & 0.0851 & \mathbf{0.5524} \\
   I_4 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 \\
   I_5 & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000
   \end{pmatrix}$$

#### Langkah 6: Proses Sejak User Query Masuk hingga Rekomendasi & Evaluasi
- **Kasus Query 1 — User Query $U_1$:**
  1. **Input Query:** Pengguna $U_1$ telah menonton *Toy Story (1995)* ($I_1$) dan *A Bug's Life (1998)* ($I_2$), sehingga vektor query-nya adalah:
     $$x_{U_1} = [1, \; 1, \; 0, \; 0, \; 0]$$
  2. **Perhitungan Skor Rekomendasi ($\hat{s}_{U_1} = x_{U_1} \Theta$):**
     - Skor untuk Cold-Start Item $I_4$ (*Balto 1995*):
       $$\hat{s}_{U_1, I_4} = (1 \times \Theta_{1,4}) + (1 \times \Theta_{2,4}) + (0 \times \Theta_{3,4}) = 2.5107 + 1.8351 = \mathbf{4.3458}$$
     - Skor untuk Cold-Start Item $I_5$ (*Heat 1995*):
       $$\hat{s}_{U_1, I_5} = (1 \times \Theta_{1,5}) + (1 \times \Theta_{2,5}) + (0 \times \Theta_{3,5}) = 0.1448 + 0.0724 = \mathbf{0.2171}$$
  3. **Hasil Ranking Cold-Start untuk $U_1$:**
     - **Rank 1:** **$I_4$ — *Balto (1995)*** ($\hat{s} = 4.3458$) $\to$ **HIT!** (Sesuai ground-truth $U_1$).
     - **Rank 2:** **$I_5$ — *Heat (1995)*** ($\hat{s} = 0.2171$).
  4. **Evaluasi (`HR@1` & `NDCG@1`):** Karena item ground-truth $I_4$ berada tepat di peringkat $r_{U_1, I_4} = 1$, maka $\text{HR@1} = 1.0000$ dan $\text{NDCG@1} = \frac{1/\log_2(1+1)}{1/\log_2(1+1)} = 1.0000$.

- **Kasus Query 2 — User Query $U_4$:**
  1. **Input Query:** Pengguna $U_4$ telah menonton film Action *Sudden Death (1995)* ($I_3$), sehingga vektor query-nya adalah:
     $$x_{U_4} = [0, \; 0, \; 1, \; 0, \; 0]$$
  2. **Perhitungan Skor Rekomendasi ($\hat{s}_{U_4} = x_{U_4} \Theta$):**
     - Skor untuk Cold-Start Item $I_5$ (*Heat 1995*): $\hat{s}_{U_4, I_5} = 1 \times \Theta_{3,5} = \mathbf{0.5524}$ (**Rank 1 — HIT!**)
     - Skor untuk Cold-Start Item $I_4$ (*Balto 1995*): $\hat{s}_{U_4, I_4} = 1 \times \Theta_{3,4} = \mathbf{0.0851}$ (**Rank 2**)

---

### 4.2 Trace Konkret User Query pada Full Dataset MovieLens 1M (`UserID = 25`)
Berikut adalah jejak perhitungan nyata pada model penuh ($3.706$ item) ketika **`UserID = 25`** melakukan *query* rekomendasi:

1. **User Query Input ($x_{25} \in \{0, 1\}^{1 \times 3706}$):**  
   Pada data training (`train_warm_interactions.csv`), `UserID = 25` memiliki **43 nilai `1`** pada indeks *Warm Items*, di antaranya:
   - `MovieID 1375`: *Star Trek III: The Search for Spock (1984)* (`Action|Adventure|Sci-Fi`)
   - `MovieID 1376`: *Star Trek IV: The Voyage Home (1986)* (`Action|Adventure|Sci-Fi`)
   - `MovieID 480`: *Jurassic Park (1993)* (`Action|Adventure|Sci-Fi`)
   - `MovieID 2628`: *Star Wars: Episode I - The Phantom Menace (1999)* (`Action|Adventure|Fantasy|Sci-Fi`)
   - `MovieID 1876`: *Deep Impact (1998)* (`Action|Drama|Sci-Fi|Thriller`)

2. **Dekomposisi Perhitungan Skor $\hat{s}_{25, j} = \sum_{i \in \text{Warm}(25)} \Theta_{ij}$ menuju Kandidat Cold-Start Test (`test_cold`):**
   - **Kandidat Cold-Start $j = \text{MovieID } 1374$ (*Star Trek: The Wrath of Khan (1982)*):**  
     Selama training, film ini memiliki $0$ klik ($r^{(j)} = 0$), namun melalui *Metadata Alignment* (Persamaan 5 & 6) dan solusi *Closed-Form* (Persamaan 9), film ini menerima bobot $\Theta_{ij}$ yang besar dari film-film *Star Trek* warm yang ditonton `UserID = 25`:
     $$\hat{s}_{25, 1374} = \underbrace{\Theta_{\text{StarTrekIII}, 1374}}_{36.31} + \underbrace{\Theta_{\text{StarTrekIV}, 1374}}_{35.83} + \dots \text{ (41 film warm lainnya)} = \mathbf{507.749} \quad (\text{\textbf{Rank 1 — HIT!}})$$
   - **Kandidat Cold-Start $j = \text{MovieID } 1544$ (*The Lost World: Jurassic Park (1997)*):**  
     Terhubung kuat dengan prekuelnya *Jurassic Park (1993)* yang berada di *warm training set*:
     $$\hat{s}_{25, 1544} = \underbrace{\Theta_{\text{JurassicPark}, 1544}}_{26.89} + \underbrace{\Theta_{\text{Face/Off}, 1544}}_{23.94} + \dots = \mathbf{384.339} \quad (\text{\textbf{Rank 6 — HIT!}})$$
   - **Kandidat Cold-Start $j = \text{MovieID } 1917$ (*Armageddon (1998)*):**
     $$\hat{s}_{25, 1917} = \underbrace{\Theta_{\text{DeepImpact}, 1917}}_{21.18} + \underbrace{\Theta_{\text{JurassicPark}, 1917}}_{19.07} + \dots = \mathbf{379.414} \quad (\text{\textbf{Rank 7 — HIT!}})$$
   - **Kandidat Cold-Start $j = \text{MovieID } 3175$ (*Galaxy Quest (1999)*):**
     $$\hat{s}_{25, 3175} = \underbrace{\Theta_{\text{StarWarsI}, 3175}}_{21.32} + \underbrace{\Theta_{\text{JurassicPark}, 3175}}_{19.34} + \dots = \mathbf{363.100} \quad (\text{\textbf{Rank 9 — HIT!}})$$
   - **Kandidat Cold-Start $j = \text{MovieID } 2173$ (*The Navigator: A Mediaeval Odyssey (1988)*):**
     $$\hat{s}_{25, 2173} = \underbrace{\Theta_{\text{StarWarsI}, 2173}}_{23.94} + \underbrace{\Theta_{\text{StarTrekIV}, 2173}}_{22.23} + \dots = \mathbf{337.693} \quad (\text{\textbf{Rank 10 — HIT!}})$$

3. **Output Akhir & Evaluasi Query `UserID = 25`:**  
   Dari Top-10 rekomendasi film *cold-start* yang dihasilkan, **5 film tepat berada pada ground-truth test `UserID = 25`** (di peringkat 1, 6, 7, 9, dan 10), menghasilkan **`HR@10 = 0.5000`** dan **`NDCG@10 = 0.5017`**.
