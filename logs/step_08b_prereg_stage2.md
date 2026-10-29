# Prereg Step 08b — Eksperimen Tahap 2: Decoupled Open-Set Architecture (ditulis 2026-10-20 SEBELUM eksekusi)

## 1. Titik Acuan Saat Ini (Champion Tahap 1)
- Model Champion Tahap 1: `C1 (LightGBM)` pada fitur `v2 (384 dim)` dengan `q* = 0.10`.
- Metrik Champion Tahap 1:
  - Closed-Set Macro-F1 Pooled OOF = **0.8766** (Bondol=0.9588, Cendrawasih=0.7308, Kutilang=0.9402; Worst SG=0.3750).
  - Open-Set Simulasi LOSO Retrained: AUROC Mean = **0.8690** (Min = **0.8370**), Mean Sim-F1 @ `q*=0.10` = **0.7154** (share 10/20/30%: 0.6976 / 0.7241 / 0.7244).
  - Skor Public LB terverifikasi: **0.67251** (naik +0.02756 dari 0.64495).

## 2. Hipotesis Ilmiah & Konfigurasi yang Diuji (Tanpa Mengubah Fitur v2 & Fold Terkunci)
- Masalah pada `C1`: Probabilitas pohon keputusan (`LightGBM`) bersifat *overconfident* di luar sebaran data (`tau* = 0.9946` pada `q=0.10`), sehingga AUROC Unknown (`0.8690`) lebih rendah dibanding fusi dengan kernel RBF `SVC` (`0.9067`). Namun pada `C3`, pencampuran probabilitas untuk argmax kelas menurunkan Macro-F1 closed-set dari `0.8766` ke `0.8646`.
- Solusi (*Decoupled Open-Set Recognition*):
  - **D1 (`LGBM Label` + `Raw Mean Score 0.5*max(LGBM) + 0.5*max(SVC_RBF)`):**
    - Prediksi spesies dikenal (3 kelas): murni `argmax` dari `C1 (LightGBM)` -> menjamin Closed-Set Macro-F1 tetap **0.8766** dan Worst SG tetap **0.3750**.
    - Skor keyakinan *Known vs Unknown*: `S(x) = 0.5 * max_c P_LGBM(c|x) + 0.5 * max_c P_SVC(c|x)`.
  - **D2 (`LGBM Label` + `ECDF/Percentile Fused Score 0.5*ECDF(LGBM) + 0.5*ECDF(SVC_RBF)`):**
    - Prediksi spesies dikenal (3 kelas): murni `argmax` dari `C1 (LightGBM)`.
    - Skor keyakinan *Known vs Unknown*: rata-rata persentil `max_c P_LGBM` dan `max_c P_SVC` terhadap distribusi referensi OOF *known* (murni dihitung dari sampel known, zero test leakage), untuk menyamakan skala probabilitas `LGBM` (yang menumpuk di >0.99) dan `SVC`.

## 3. Kriteria Penerimaan vs Champion `C1`
- Closed-Set Macro-F1 Pooled OOF >= 0.8766 dan Worst SG >= 0.3750 (otomatis terpenuhi karena label kelas menggunakan `C1`).
- Open-Set AUROC Mean naik >= +0.02 dibanding `C1` (`0.8690` -> minimal `0.8890`), AUROC Min naik, dan Mean Sim-F1 pada grid terkunci `q in {0.05, 0.10, 0.15, 0.20, 0.25, 0.30}` naik signifikan di atas `0.7154`.
