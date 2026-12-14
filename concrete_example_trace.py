import numpy as np
import pandas as pd

np.set_printoptions(precision=4, suppress=True, linewidth=120)

def run_concrete_mini_walkthrough():
    """
    Contoh konkret perhitungan manual End-to-End Metode MARec Closed-Form
    (dari matriks input X dan F^(1), F^(2), preprocessing, perhitungan G^(1), G^(2), G (Eq. 4 & 5),
    D^R & f^A (Eq. 6), P, Theta_tilde, Theta (Eq. 9), hingga User Query dan Evaluasi HR@K & NDCG@K (Eq. 12 & 13))
    menggunakan sampel data nyata dari MovieLens 1M (movies.dat & ratings.dat).
    """
    # 5 Film nyata dari MovieLens 1M:
    # 3 Warm Items (60% item muncul di histori klik training):
    #   I1: MovieID 1    - Toy Story (1995)      | Animation|Children's|Comedy
    #   I2: MovieID 2355 - A Bug's Life (1998)   | Animation|Children's|Comedy
    #   I3: MovieID 9    - Sudden Death (1995)   | Action
    # 2 Cold-Start Items (item baru, 0 klik di training):
    #   I4: MovieID 13   - Balto (1995)          | Animation|Children's           (Cold-Start Item 1)
    #   I5: MovieID 6    - Heat (1995)           | Action|Crime|Thriller          (Cold-Start Item 2)

    items_df = pd.DataFrame([
        {"Idx": "I1 (Warm)", "MovieID": 1,    "Title": "Toy Story (1995)",    "Genres": "Animation|Children's|Comedy", "Year": 1995, "Status": "Warm (Train)"},
        {"Idx": "I2 (Warm)", "MovieID": 2355, "Title": "A Bug's Life (1998)", "Genres": "Animation|Children's|Comedy", "Year": 1998, "Status": "Warm (Train)"},
        {"Idx": "I3 (Warm)", "MovieID": 9,    "Title": "Sudden Death (1995)", "Genres": "Action",                      "Year": 1995, "Status": "Warm (Train)"},
        {"Idx": "I4 (Cold)", "MovieID": 13,   "Title": "Balto (1995)",        "Genres": "Animation|Children's",        "Year": 1995, "Status": "Cold-Start"},
        {"Idx": "I5 (Cold)", "MovieID": 6,    "Title": "Heat (1995)",         "Genres": "Action|Crime|Thriller",       "Year": 1995, "Status": "Cold-Start"},
    ])
    print("=== DAFTAR ITEMAMPEL MOVIELENS 1M (3 WARM ITEMS, 2 COLD-START ITEMS) ===")
    print(items_df.to_string(index=False))

    # 4 User dengan matriks interaksi training X (4 x 5)
    # Kolom I4 dan I5 bernilai 0 semua pada X_train karena I4 & I5 adalah Cold-Start Item
    X = np.array([
        # I1, I2, I3, I4(Cold), I5(Cold)
        [  1,  1,  0,    0,        0   ],  # U1 (klik I1 & I2; ground-truth test cold = I4 Balto)
        [  1,  1,  0,    0,        0   ],  # U2 (klik I1 & I2; ground-truth test cold = I4 Balto)
        [  1,  0,  0,    0,        0   ],  # U3 (hanya klik I1; ground-truth test cold = I4 Balto)
        [  0,  0,  1,    0,        0   ],  # U4 (klik I3 Sudden Death; ground-truth test cold = I5 Heat)
    ], dtype=np.float64)

    print("\n=== 1. MATRIKS INTERAKSI TRAINING X (4 User x 5 Item) ===")
    print(pd.DataFrame(X, index=["U1", "U2", "U3", "U4"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    # Atribut 1 (k=1): Multi-hot Genre [Animation, Children's, Comedy, Action, Crime, Thriller]
    genre_cols = ["Animation", "Children's", "Comedy", "Action", "Crime", "Thriller"]
    F1 = np.array([
        [1, 1, 1, 0, 0, 0],  # I1: Toy Story (1995)
        [1, 1, 1, 0, 0, 0],  # I2: A Bug's Life (1998)
        [0, 0, 0, 1, 0, 0],  # I3: Sudden Death (1995)
        [1, 1, 0, 0, 0, 0],  # I4: Balto (1995) (Cold)
        [0, 0, 0, 1, 1, 1],  # I5: Heat (1995) (Cold)
    ], dtype=np.float64)

    # Atribut 2 (k=2): One-hot Tahun Rilis [1995, 1998]
    year_cols = ["Year_1995", "Year_1998"]
    F2 = np.array([
        [1, 0],  # I1: 1995
        [0, 1],  # I2: 1998
        [1, 0],  # I3: 1995
        [1, 0],  # I4: 1995 (Cold)
        [1, 0],  # I5: 1995 (Cold)
    ], dtype=np.float64)

    print("\n=== 2A. MATRIKS FITUR METADATA GENRE F^(1) (5 Item x 6 Genre) ===")
    print(pd.DataFrame(F1, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=genre_cols))

    print("\n=== 2B. MATRIKS FITUR METADATA TAHUN F^(2) (5 Item x 2 Tahun) ===")
    print(pd.DataFrame(F2, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=year_cols))

    # Persamaan (4): Smoothed Cosine Similarity per atribut dengan delta = 1.0
    delta = 1.0
    norms1 = np.linalg.norm(F1, axis=1, keepdims=True)
    G1 = (F1 @ F1.T) / ((norms1 @ norms1.T) + delta)

    norms2 = np.linalg.norm(F2, axis=1, keepdims=True)
    G2 = (F2 @ F2.T) / ((norms2 @ norms2.T) + delta)

    print("\n=== 3A. MATRIKS KEMIRIPAN ATRIBUT GENRE G^(1) (Eq. 4, delta=1.0) ===")
    print(pd.DataFrame(G1, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 3B. MATRIKS KEMIRIPAN ATRIBUT TAHUN G^(2) (Eq. 4, delta=1.0) ===")
    print(pd.DataFrame(G2, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    # Persamaan (5): Kombinasi Quadratic Form G = mu_1 G^(1) + mu_2 G^(2) + mu_12 (G^(1) * G^(2))
    mu1, mu2, mu12 = 1.0, 0.2, 1.0
    G = mu1 * G1 + mu2 * G2 + mu12 * (G1 * G2)

    print("\n=== 3C. MATRIKS KEMIRIPAN GABUNGAN G = g(f^E(F)) = 1.0*G^(1) + 0.2*G^(2) + 1.0*(G^(1)*G^(2)) (Eq. 5) ===")
    print(pd.DataFrame(G, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    # Persamaan (6): Regularisasi Popularitas D^R
    r_clicks = X.sum(axis=0)
    p = 2.0
    beta = 4.0
    k_slope = beta / p
    d_vec = np.where(r_clicks <= p, k_slope * (p - r_clicks), 0.0)
    D_R = np.diag(d_vec)

    print("\n=== 4. VEKTOR KLIK r^(j) DAN MATRIKS DIAGONAL D^R (Eq. 6, p=2, beta=4) ===")
    print("Jumlah klik per item r^(j):", r_clicks)
    print("Diagonal d_j = h(r^(j))   :", d_vec)

    # Persamaan (6): Alignment Function f^A(X, f^E(F)) = alpha * X * G * D^R (alpha = 1.0)
    alpha = 1.0
    fA = alpha * (X @ G @ D_R)
    print("\n=== 5. MATRIKS ALIGNMENT f^A(X, f^E(F)) = alpha * X * G * D^R (Eq. 6) ===")
    print(pd.DataFrame(fA, index=["U1", "U2", "U3", "U4"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    # Persamaan (9): Closed-Form Solution MARec
    XtX = X.T @ X
    Xt_fA = X.T @ fA
    lambda1 = 2.0
    A = XtX + Xt_fA
    P = np.linalg.inv(A + lambda1 * np.eye(5))
    Theta_tilde = P @ A
    diag_ratio = np.diag(Theta_tilde) / np.diag(P)
    Theta = Theta_tilde - P * diag_ratio[np.newaxis, :]
    np.fill_diagonal(Theta, 0.0)

    print("\n=== 6. MATRIKS CO-OCCURRENCE X^T X ===")
    print(pd.DataFrame(XtX, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 7. MATRIKS PROYEKSI ALIGNMENT X^T f^A ===")
    print(pd.DataFrame(Xt_fA, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 8. MATRIKS INVERS P = (X^T X + lambda1*I + X^T f^A)^(-1) (Eq. 9, lambda1=2.0) ===")
    print(pd.DataFrame(P, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 9A. MATRIKS THETA_TILDE = P (X^T X + X^T f^A) (Eq. 9) ===")
    print(pd.DataFrame(Theta_tilde, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 9B. MATRIKS BOBOT AKHIR THETA (Eq. 9, diag(Theta)=0) ===")
    print(pd.DataFrame(Theta, index=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    # Prediksi Skor S_hat = X @ Theta
    S_hat = X @ Theta
    print("\n=== 10. SKOR PREDIKSI REKOMENDASI S_hat = X @ Theta ===")
    print(pd.DataFrame(S_hat, index=["U1", "U2", "U3", "U4"], columns=["I1", "I2", "I3", "I4(Cold)", "I5(Cold)"]))

    print("\n=== 11. TRACE USER QUERY & EVALUASI (HR@1, NDCG@1) ===")
    print(f"Query U1 (x_U1 = [1, 1, 0, 0, 0]):")
    print(f"  - Skor Cold Item I4 (Balto) = 1*{Theta[0,3]:.4f} + 1*{Theta[1,3]:.4f} = {S_hat[0,3]:.4f} -> Rank 1 (HIT! Ground-Truth U1 = I4)")
    print(f"  - Skor Cold Item I5 (Heat)  = 1*{Theta[0,4]:.4f} + 1*{Theta[1,4]:.4f} = {S_hat[0,4]:.4f} -> Rank 2")
    print(f"  - Evaluasi U1 (@K=1): HR@1 = 1/1 = 1.0000, NDCG@1 = (1/log2(1+1)) / (1/log2(1+1)) = 1.0000")
    print(f"Query U4 (x_U4 = [0, 0, 1, 0, 0]):")
    print(f"  - Skor Cold Item I5 (Heat)  = 1*{Theta[2,4]:.4f} = {S_hat[3,4]:.4f} -> Rank 1 (HIT! Ground-Truth U4 = I5)")
    print(f"  - Skor Cold Item I4 (Balto) = 1*{Theta[2,3]:.4f} = {S_hat[3,3]:.4f} -> Rank 2")
    print(f"  - Evaluasi U4 (@K=1): HR@1 = 1/1 = 1.0000, NDCG@1 = (1/log2(1+1)) / (1/log2(1+1)) = 1.0000")

if __name__ == "__main__":
    run_concrete_mini_walkthrough()
