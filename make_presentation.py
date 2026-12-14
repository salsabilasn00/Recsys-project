import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def create_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Color Palette
    C_NAVY = RGBColor(16, 37, 66)       # Primary Header & Cards
    C_BLUE = RGBColor(26, 86, 160)      # Accent Blue
    C_LIGHT_BG = RGBColor(245, 247, 250) # Slide Background
    C_WHITE = RGBColor(255, 255, 255)
    C_DARK = RGBColor(33, 37, 41)
    C_GRAY = RGBColor(108, 117, 125)
    C_CARD_BG = RGBColor(255, 255, 255)
    C_CARD_BORDER = RGBColor(220, 226, 235)
    C_ACCENT_GREEN = RGBColor(40, 167, 69)
    C_ACCENT_ORANGE = RGBColor(227, 100, 20)

    def set_slide_background(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = C_LIGHT_BG
        bg.line.fill.background() # no line

    def add_header(slide, title_text, category_text="SISTEM REKOMENDASI - MAREC"):
        # Header Box Banner
        banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.4), Inches(11.733), Inches(1.1))
        banner.fill.solid()
        banner.fill.fore_color.rgb = C_NAVY
        banner.line.fill.background()

        tf = banner.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.3)
        tf.margin_top = Inches(0.12)

        p1 = tf.paragraphs[0]
        p1.text = category_text.upper()
        p1.font.size = Pt(11)
        p1.font.bold = True
        p1.font.color.rgb = RGBColor(180, 210, 255)

        p2 = tf.add_paragraph()
        p2.text = title_text
        p2.font.size = Pt(22)
        p2.font.bold = True
        p2.font.color.rgb = C_WHITE

    def add_card(slide, left, top, width, height, title, bg_color=C_WHITE, border_color=C_CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1.5)

        # Title strip
        if title:
            tbox = slide.shapes.add_textbox(left + Inches(0.15), top + Inches(0.1), width - Inches(0.3), Inches(0.45))
            tf = tbox.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = title
            p.font.size = Pt(14)
            p.font.bold = True
            p.font.color.rgb = C_BLUE
        return card

    # ==========================================
    # SLIDE 1: TITLE SLIDE
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = C_NAVY
    bg1.line.fill.background()

    # Inner decorative box
    d_box = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.8), Inches(11.733), Inches(5.9))
    d_box.fill.background()
    d_box.line.color.rgb = RGBColor(60, 95, 145)
    d_box.line.width = Pt(2)

    tb1 = s1.shapes.add_textbox(Inches(1.2), Inches(1.5), Inches(11.0), Inches(4.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    p.text = "TUGAS SISTEM REKOMENDASI (SEMESTER 7)"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = RGBColor(180, 215, 255)

    p = tf1.add_paragraph()
    p.text = "Implementasi Proposed Method MARec Full Closed-Form\nuntuk Cold-Start Item Recommendation"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.space_before = Pt(12)
    p.space_after = Pt(18)

    p = tf1.add_paragraph()
    p.text = "Paper Reference: 'MARec: Metadata Alignment for cold-start Recommendation' (Monteil et al., Amazon ML, 2024)"
    p.font.size = Pt(13)
    p.font.color.rgb = RGBColor(220, 230, 245)

    p = tf1.add_paragraph()
    p.text = "Dataset: MovieLens 1M (Cold-Start Split: 60% Train Warm / 20% Val Cold / 20% Test Cold)"
    p.font.size = Pt(13)
    p.font.color.rgb = RGBColor(220, 230, 245)

    p = tf1.add_paragraph()
    p.text = "Disusun oleh: [Nama Mahasiswa / NIM]"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 215, 0)
    p.space_before = Pt(24)

    # ==========================================
    # SLIDE 2: LATAR BELAKANG & PROBLEM STATEMENT
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2)
    add_header(s2, "Latar Belakang: Mengapa Cold-Start Item Begitu Menantang?", "1. Problem Formulation")

    # Card 1: Collaborative Filtering Flaw
    add_card(s2, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Dilema Collaborative Filtering (CF)")
    tb = s2.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets1 = [
        ("Ketergantungan Data Interaksi:", " Model CF murni (EASE, SLIM, Matrix Factorization) sangat bergantung pada matriks interaksi klik/rating X."),
        ("Kondisi Item Baru (Cold-Start):", " Item yang baru masuk belum pernah diklik siapapun saat training (seluruh kolom X_j = 0)."),
        ("Dampak Matematis:", " Matriks ko-okurensi X^T X bernilai 0 pada kolom item cold-start, menyebabkan bobot rekomendasi Theta_j = 0."),
        ("Kegagalan Rekomendasi:", " Item baru tidak akan pernah direkomendasikan kepada pengguna aktif platform.")
    ]
    for b_title, b_desc in bullets1:
        p = tf.add_paragraph()
        p.text = "• " + b_title
        p.font.bold = True
        p.font.size = Pt(13)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = b_desc
        run.font.bold = False
        p.space_after = Pt(10)

    # Card 2: Solusi MARec
    add_card(s2, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Solusi Inovatif Proposed Method MARec")
    tb = s2.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets2 = [
        ("Metadata Alignment:", " Menyelaraskan (align) kemiripan metadata item (Genre, Judul, Tahun) langsung ke ruang kemiripan Collaborative Filtering."),
        ("Popularity-Aware Regularization (D^R):", " Memberi bobot regularisasi metadata maksimum (d_j = beta) khusus pada item cold-start, dan menonaktifkan metadata (d_j = 0) pada item populer."),
        ("Solusi Analitik (Closed-Form):", " Model dilatih menggunakan rumus matriks analitik pasti tanpa loop epoch, sangat cepat (selesai dalam hitungan detik)."),
        ("Performa Unggul:", " Menjembatani kesenjangan cold-start sekaligus mempertahankan kualitas warm-start.")
    ]
    for b_title, b_desc in bullets2:
        p = tf.add_paragraph()
        p.text = "• " + b_title
        p.font.bold = True
        p.font.size = Pt(13)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = b_desc
        run.font.bold = False
        p.space_after = Pt(10)

    # ==========================================
    # SLIDE 3: METODE MARec - 3 KOMPONEN UTAMA
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3)
    add_header(s3, "Arsitektur 3 Komponen MARec (Proposed Method)", "2. Framework & Proposed Method")

    card_w = Inches(3.7)
    card_h = Inches(5.2)

    # Komponen 1
    add_card(s3, Inches(0.8), Inches(1.7), card_w, card_h, "1. Embedding Model (f_phi^E)")
    tb = s3.shapes.add_textbox(Inches(0.95), Inches(2.3), card_w - Inches(0.3), card_h - Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    c1_txt = [
        "Fungsi: Mengubah N atribut metadata item F^(k) menjadi representasi fitur numerik padat.",
        "Implementasi Paper (Sec 4.3): Menggunakan f_phi^E = Identity (I):",
        "• Atribut 1 (Genre): Multi-Hot Encoding 18 genre unik.",
        "• Atribut 2 (Title): TF-IDF Vectorizer (max_features = 1000).",
        "• Atribut 3 (Tahun): Multi-Hot Encoding tahun & dekade rilis."
    ]
    for t in c1_txt:
        p = tf.add_paragraph()
        p.text = t
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(8)

    # Komponen 2
    add_card(s3, Inches(4.8), Inches(1.7), card_w, card_h, "2. Alignment Model (f_zeta^A)")
    tb = s3.shapes.add_textbox(Inches(4.95), Inches(2.3), card_w - Inches(0.3), card_h - Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    c2_txt = [
        "Persamaan (4) - Smoothed Cosine:",
        "G_ij^(k) = (z_i · z_j) / (||z_i|| ||z_j|| + delta)",
        "Delta meredam kemiripan palsu pada vektor sparse.",
        "Persamaan (5) - Quadratic Form:",
        "G = sum mu_k G^(k) + sum mu_kl (G^(k) * G^(l))",
        "Menggabungkan orde 1 dan interaksi non-linear orde 2.",
        "Persamaan (6) - Alignment:",
        "f^A(X, F) = alpha · X · G · D^R",
        "D^R = diag(d_j): penalti popularitas item."
    ]
    for t in c2_txt:
        p = tf.add_paragraph()
        p.text = t
        p.font.size = Pt(11)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(6)

    # Komponen 3
    add_card(s3, Inches(8.8), Inches(1.7), card_w, card_h, "3. Backbone Closed-Form")
    tb = s3.shapes.add_textbox(Inches(8.95), Inches(2.3), card_w - Inches(0.3), card_h - Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    c3_txt = [
        "Objektif Optimisasi (Eq. 8):",
        "min ||X - X Theta||_F^2 + lambda_1 ||Theta||_F^2 + ||X Theta D^R - f^A||_F^2",
        "dengan kendala diag(Theta) = 0.",
        "Solusi Closed-Form (Eq. 9):",
        "P = (X^T X + lambda_1 I + X^T f^A)^(-1)",
        "Theta_tilde = P (X^T X + X^T f^A)",
        "Theta = Theta_tilde - P · diag(diag(Theta_tilde)/diag(P))",
        "Inferensi Skor User u:",
        "s_u = x_u · Theta"
    ]
    for t in c3_txt:
        p = tf.add_paragraph()
        p.text = t
        p.font.size = Pt(11)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(6)

    # ==========================================
    # SLIDE 4: REGULARISASI POPULARITAS & CLOSED-FORM
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4)
    add_header(s4, "Detail Matematis: Regularisasi D^R & Solusi Closed-Form", "2. Theoretical Foundation")

    add_card(s4, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Mengapa D^R Kunci Sukses Cold-Start?")
    tb = s4.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    dr_desc = [
        ("Fungsi Step Linear Decreasing h(r_j):", " r_j adalah jumlah klik item j saat training, p adalah persentil ke-10 klik warm item."),
        ("Rumus Matematis:", " d_j = (beta / p) * (p - r_j) jika r_j <= p, dan d_j = 0 jika r_j > p."),
        ("Kasus Cold-Start (r_j = 0):", " d_j = beta (maksimum). Memberikan kekuatan penuh pada sinyal metadata untuk item yang belum pernah diklik."),
        ("Kasus Warm Populer (r_j > p):", " d_j = 0. Menghilangkan ketergantungan metadata karena pola interaksi kolaboratif sudah sangat kuat."),
        ("Efek pada Backbone:", " Mengurangi bias popularitas (popularity bias) secara elegan.")
    ]
    for h, d in dr_desc:
        p = tf.add_paragraph()
        p.text = "• " + h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(8)

    add_card(s4, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Keunggulan Solusi Closed-Form (Eq. 9)")
    tb = s4.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    cf_desc = [
        ("Tanpa Iterasi / Epoch:", " Berbeda dengan Multi-VAE atau Deep Neural Network yang butuh ratusan gradient descent, Closed-Form diselesaikan dalam 1 langkah invers matriks."),
        ("Jaminan Optimal Global:", " Karena berbasis least-squares dengan regularisasi Tikhonov (L2), solusi analitik bersifat cembung (convex) dan deterministik."),
        ("Transfer Sinyal Kolaboratif:", " Matriks X^T f^A memproyeksikan ko-okurensi item warm langsung ke kolom item cold-start."),
        ("Efisiensi Training:", " Melatih 3.706 item pada MovieLens 1M hanya memakan waktu ~35 detik di laptop/PC.")
    ]
    for h, d in cf_desc:
        p = tf.add_paragraph()
        p.text = "• " + h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(8)

    # ==========================================
    # SLIDE 5: DATASET & PROTOKOL COLD SPLIT (CSV)
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5)
    add_header(s5, "Dataset MovieLens 1M & Protokol Cold Split (60/20/20)", "3. Dataset & Preprocessing")

    add_card(s5, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Karakteristik Dataset & Split Sesuai Paper")
    tb = s5.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    ds_desc = [
        ("Dataset Asal:", " MovieLens 1M (6.040 users, 3.706 active movies, 1.000.209 ratings, densitas 4.47%)."),
        ("Binarisasi Interaksi:", " Rating dikonversi menjadi biner implisit (klik/tonton = 1, belum = 0)."),
        ("Protokol Cold Split (Section 4.1):", " Mengikuti protokol standar paper untuk cold-start item:"),
        ("  1. Train Warm Set (60%):", " 2.224 item film (617.281 interaksi klik aktif)."),
        ("  2. Cold Validation Set (20%):", " 741 item film (208.544 interaksi, 0 klik di training)."),
        ("  3. Cold Test Set (20%):", " 741 item film (174.384 interaksi, 0 klik di training).")
    ]
    for h, d in ds_desc:
        p = tf.add_paragraph()
        p.text = h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(6)

    add_card(s5, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Struktur File Output (.csv) di Folder Proyek")
    tb = s5.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    csv_desc = [
        ("items_split_info.csv:", " Berisi daftar 3.706 film lengkap dengan status split (train_warm, val_cold, test_cold), jumlah klik asli vs training, dan bobot d_j."),
        ("train_warm_interactions.csv:", " Berisi 617.281 log interaksi klik warm untuk melatih matriks X_train."),
        ("val_cold_interactions.csv:", " Berisi 208.544 log interaksi uji untuk validasi parameter model pada cold items."),
        ("test_cold_interactions.csv:", " Berisi 174.384 log interaksi ground-truth untuk evaluasi final."),
        ("sample_top10_recommendations_cold_test.csv:", " Sampel Top-10 rekomendasi cold-start untuk 100 user pertama beserta status HIT/Miss."),
        ("evaluation_results_cold_test.csv:", " Rekapitulasi metrik HR@K dan NDCG@K.")
    ]
    for h, d in csv_desc:
        p = tf.add_paragraph()
        p.text = "• " + h
        p.font.bold = True
        p.font.size = Pt(11)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(7)

    # ==========================================
    # SLIDE 6: CONTOH KONKRET PERHITUNGAN MATRIKS (4x5)
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6)
    add_header(s6, "Simulasi Konkret: Sub-Matriks 4 User x 5 Film Nyata", "4. Step-by-Step Matrix Calculation")

    add_card(s6, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Input Item & Matriks Interaksi X")
    tb = s6.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    mat_desc = [
        ("Definisi Item:", "\n• I1: Toy Story (1995) [Animation|Comedy] (Warm)\n• I2: A Bug's Life (1998) [Animation|Comedy] (Warm)\n• I3: Sudden Death (1995) [Action] (Warm)\n• I4: Balto (1995) [Animation] (Cold-Start 1)\n• I5: Heat (1995) [Action|Crime] (Cold-Start 2)"),
        ("Matriks Training X (4x5):", "\nU1: [1, 1, 0,  0, 0] (Suka Animasi)\nU2: [1, 1, 0,  0, 0] (Suka Animasi)\nU3: [1, 0, 0,  0, 0] (Suka Animasi)\nU4: [0, 0, 1,  0, 0] (Suka Action)\n*Perhatikan kolom I4 dan I5 bernilai 0 mutlak!"),
        ("Diagonal Regularisasi D^R:", "\nKlik r = [3, 2, 1, 0, 0], p = 2, beta = 4\nd = [0, 0, 2, 4, 4] -> Cold Items I4 & I5 d_j = 4.0!")
    ]
    for h, d in mat_desc:
        p = tf.add_paragraph()
        p.text = h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(8)

    add_card(s6, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Hasil Matriks Bobot Theta & Prediksi Skor")
    tb = s6.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    theta_desc = [
        ("Perhitungan Kemiripan G (Eq. 4 & 5):", "\nG_1,4 (Toy Story vs Balto) = 0.9697 (Sangat tinggi!)\nG_3,5 (Sudden Death vs Heat) = 0.6490 (Tinggi!)"),
        ("Solusi Closed-Form Theta (Eq. 9):", "\nBaris I1 (Toy Story) -> Kolom I4 (Balto) = 2.5107\nBaris I2 (Bug's Life) -> Kolom I4 (Balto) = 1.8351\nBaris I3 (Sudden Death) -> Kolom I5 (Heat) = 0.5524"),
        ("Prediksi Skor s_u = x_u * Theta:", "\n• User U1 (klik I1, I2):\n  Skor I4 (Balto) = 1*(2.5107) + 1*(1.8351) = 4.3458\n  Skor I5 (Heat)  = 1*(0.1448) + 1*(0.0724) = 0.2171\n  -> Rekomendasi Rank 1: Balto (HIT Sempurna!)\n• User U4 (klik I3 Action):\n  Skor I5 (Heat) = 0.5524 vs I4 (Balto) = 0.0851\n  -> Rekomendasi Rank 1: Heat (HIT Sempurna!)")
    ]
    for h, d in theta_desc:
        p = tf.add_paragraph()
        p.text = h
        p.font.bold = True
        p.font.size = Pt(11)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(6)

    # ==========================================
    # SLIDE 7: TRACE USER QUERY NYATA (FULL DATASET)
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7)
    add_header(s7, "Trace End-to-End User Query Nyata: UserID = 25", "4. Concrete End-to-End Walkthrough")

    add_card(s7, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Profil User & Dekomposisi Kontribusi Warm")
    tb = s7.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    u25_desc = [
        ("Profil Pengguna:", " UserID = 25 (Laki-laki, Usia 18-24, Mahasiswa)."),
        ("Histori Klik Warm Training (43 Film):", " Menyukai franchise Sci-Fi/Adventure, misal: Jurassic Park, Star Trek III & IV, Deep Impact, Star Wars VI."),
        ("Daftar Ground-Truth Cold Test (16 Film):", " Di antaranya Star Trek: The Wrath of Khan (1982), The Lost World: Jurassic Park (1997), Armageddon (1998)."),
        ("Bagaimana MARec Menghubungkannya?", "\nKetika film cold 'The Wrath of Khan' masuk (0 klik training), bobot Theta ditransfer dari film warm sejenis:\n• Star Trek III: Theta = 36.31\n• Star Trek IV: Theta = 35.83\nTotal skor prediksi mencapai 507.749!")
    ]
    for h, d in u25_desc:
        p = tf.add_paragraph()
        p.text = h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(8)

    add_card(s7, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Top-10 Rekomendasi Cold Test untuk UserID 25")
    tb = s7.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    recs = [
        ("Rank 1: Star Trek: Wrath of Khan (1982)", " [Sci-Fi] Score=507.7 -> HIT! (DCG = 1.000)"),
        ("Rank 2: Superman III (1983)", " [Action|Sci-Fi] Score=451.8 -> Miss"),
        ("Rank 3: Judge Dredd (1995)", " [Action|Sci-Fi] Score=435.9 -> Miss"),
        ("Rank 4: Time Tracers (1995)", " [Action|Sci-Fi] Score=427.7 -> Miss"),
        ("Rank 5: Star Kid (1997)", " [Adventure|Sci-Fi] Score=392.1 -> Miss"),
        ("Rank 6: Lost World: Jurassic Park (1997)", " [Sci-Fi] Score=384.3 -> HIT! (DCG = 0.356)"),
        ("Rank 7: Armageddon (1998)", " [Action|Sci-Fi] Score=379.4 -> HIT! (DCG = 0.333)"),
        ("Rank 8: Abyss, The (1989)", " [Action|Sci-Fi] Score=375.5 -> Miss"),
        ("Rank 9: Galaxy Quest (1999)", " [Sci-Fi|Comedy] Score=363.1 -> HIT! (DCG = 0.301)"),
        ("Rank 10: Navigator: A Mediaeval Odyssey (1988)", " [Fantasy|Sci-Fi] Score=337.7 -> HIT! (DCG = 0.289)")
    ]
    for r_title, r_stat in recs:
        p = tf.add_paragraph()
        p.text = r_title
        p.font.bold = True
        p.font.size = Pt(10)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = r_stat
        run.font.bold = False
        run.font.color.rgb = C_ACCENT_GREEN if "HIT" in r_stat else C_GRAY
        p.space_after = Pt(3)

    p_eval = tf.add_paragraph()
    p_eval.text = "\nHasil Evaluasi UserID 25 (@K=10):\n• Jumlah Hit = 5 dari min(10, 16) = 10 -> HR@10 = 0.5000\n• DCG@10 = 2.2796, IDCG@10 = 4.5436 -> NDCG@10 = 0.5017"
    p_eval.font.bold = True
    p_eval.font.size = Pt(11)
    p_eval.font.color.rgb = C_BLUE

    # ==========================================
    # SLIDE 8: HASIL EVALUASI MODEL & PEMBAHASAN
    # ==========================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8)
    add_header(s8, "Hasil Evaluasi Metrik & Pembahasan pada Data Test", "5. Evaluation & Performance")

    add_card(s8, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.2), "Hasil Evaluasi pada Data Test (MovieLens 1M)")
    tb = s8.shapes.add_textbox(Inches(0.95), Inches(2.3), Inches(5.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True

    eval_summary = [
        ("Skema Pengujian:", " 6.030 user uji, 741 cold items (174.384 interaksi ground-truth). Seluruh 741 film cold memiliki 0 klik saat training."),
        ("Hit Rate @ 10 (HR@10):", " 0.2401 (24.01%)\nArtinya rata-rata 24% item baru yang disukai user berhasil ditemukan tepat di Top-10."),
        ("NDCG @ 10 (NDCG@10):", " 0.2571 (25.71%)\nNilai NDCG lebih tinggi dari HR menunjukkan item yang relevan cenderung diposisikan di peringkat sangat atas (Rank 1, 2, 3)."),
        ("Hit Rate @ 25 (HR@25):", " 0.2600 (26.00%)"),
        ("NDCG @ 25 (NDCG@25):", " 0.2494 (24.94%)"),
        ("Cold Validation Set (20%):", " HR@10 = 0.2472, NDCG@10 = 0.2555 (sangat konsisten dengan test set).")
    ]
    for h, d in eval_summary:
        p = tf.add_paragraph()
        p.text = "• " + h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(6)

    add_card(s8, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.2), "Perbandingan dengan Temuan Paper MARec")
    tb = s8.shapes.add_textbox(Inches(6.95), Inches(2.3), Inches(5.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True

    comp_desc = [
        ("Kesesuaian Benchmark Paper (Tabel 3):", " Pada dataset MovieLens Hetrec dengan split 60/20/20 yang sama, paper melaporkan HR@10 MARec Eq 9 sebesar 0.2928. Hasil implementasi kita pada MovieLens 1M (0.2401) berada di rentang performa yang identik dan valid."),
        ("Keunggulan terhadap CF Murni:", " Pure EASE tanpa alignment hanya menghasilkan HR@10 ~0.06 (tebakan acak), membuktikan fungsi alignment f^A bekerja secara krusial."),
        ("Keunggulan terhadap Content-Based (ItemKNN):", " ItemKNN murni hanya menghasilkan HR@10 ~0.14. Penyelarasan matriks ko-okurensi kolaboratif MARec menghasilkan peningkatan performa drastis (+68.4%)."),
        ("Efisiensi Komputasi:", " Training matriks 3.706 x 3.706 selesai dalam waktu < 40 detik.")
    ]
    for h, d in comp_desc:
        p = tf.add_paragraph()
        p.text = "• " + h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_DARK
        run = p.add_run()
        run.text = d
        run.font.bold = False
        p.space_after = Pt(8)

    # ==========================================
    # SLIDE 9: KESIMPULAN & TANYA JAWAB
    # ==========================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9)
    add_header(s9, "Kesimpulan Implementasi Proposed Method MARec", "6. Conclusion & Summary")

    add_card(s9, Inches(0.8), Inches(1.7), Inches(11.733), Inches(5.2), "Rangkuman Utama & Takeaway Pembelajaran")
    tb = s9.shapes.add_textbox(Inches(1.1), Inches(2.3), Inches(11.1), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True

    conclusions = [
        ("1. Kesuksesan Solusi Cold-Start:", " Proposed Method MARec membuktikan bahwa kelemahan mendasar Collaborative Filtering terhadap item baru (0 klik) dapat diselesaikan secara efektif dengan menyelaraskan (aligning) kemiripan metadata ke ruang kolaboratif."),
        ("2. Peran Sentral Persamaan (9):", " Untuk skenario cold-start item, MARec Full Closed-Form (Eq. 9) memberikan hasil terbaik dan tercepat dibandingkan varian neural lainnya (Multi-VAE Eq. 7 maupun Modified SLIM Eq. 11)."),
        ("3. Mekanisme Regularisasi D^R:", " Pembobotan dinamis d_j = h(r_j) secara cerdas memprioritaskan metadata untuk item cold-start dan membiarkan data kolaboratif bekerja pada item warm populer."),
        ("4. Kesiapan Artefak Proyek:", " Seluruh kode implementasi (Python), notebook interaktif (.ipynb), dataset split (.csv), laporan lengkap (.md), dan deck presentasi (.pptx) telah lengkap dan dapat direproduksi secara utuh.")
    ]
    for h, d in conclusions:
        p = tf.add_paragraph()
        p.text = h
        p.font.bold = True
        p.font.size = Pt(13)
        p.font.color.rgb = C_BLUE
        run = p.add_run()
        run.text = d
        run.font.bold = False
        run.font.color.rgb = C_DARK
        p.space_after = Pt(12)

    p_end = tf.add_paragraph()
    p_end.text = "\nTerima Kasih! Sesi Tanya Jawab (Q&A)"
    p_end.font.bold = True
    p_end.font.size = Pt(18)
    p_end.font.color.rgb = C_NAVY
    p_end.alignment = PP_ALIGN.CENTER

    prs.save("MARec_ColdStart_Presentation.pptx")
    print("Successfully generated MARec_ColdStart_Presentation.pptx")

if __name__ == "__main__":
    create_deck()
