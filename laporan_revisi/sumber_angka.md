# DOKUMENTASI SUMBER ANGKA LAPORAN
Catatan ini mendokumentasikan asal-usul setiap angka yang digunakan dalam teks dan tabel laporan revisi.
Sesuai batasan, seluruh angka hanya merujuk pada berkas di `outputs/*.csv` dan sel notebook final (`DatSci_NPC Masih Mikir_Notebook.ipynb`).

---

## Bagian V: Evaluasi, Validasi, dan Hasil Eksperimen

### Tabel IV: Perbandingan Kinerja Enam Konfigurasi Model
- **v2_current (LR_C1):**
  - Closed Macro-F1: `0,8508` (sumber: `outputs/step_06_08b_results.csv` baris 2, kolom `Macro_F1`: 0.85079289)
  - F1 Cendrawasih: `0,6552` (sumber: `outputs/step_06_08b_results.csv` baris 2, kolom `F1_Cendra`: 0.65517241)
  - Worst SG: `0,0000` (sumber: `outputs/step_06_08b_results.csv` baris 2, kolom `Worst_SG`: 0.0)
  - AUROC Mean: `0,8462` (sumber: `outputs/step_06_08b_results.csv` baris 2, kolom `AUROC_Mean`: 0.84620629)
  - AUROC Min: `0,8388` (sumber: `outputs/step_06_08b_results.csv` baris 2, kolom `AUROC_Min`: 0.83882518)
  - Public LB: `—` (tidak disubmit)
- **C1 (LGBM):**
  - Closed Macro-F1: `0,8766` (sumber: `outputs/step_06_08b_results.csv` baris 3, kolom `Macro_F1`: 0.87658169)
  - F1 Cendrawasih: `0,7308` (sumber: `outputs/step_06_08b_results.csv` baris 3, kolom `F1_Cendra`: 0.73076923)
  - Worst SG: `0,3750` (sumber: `outputs/step_06_08b_results.csv` baris 3, kolom `Worst_SG`: 0.375)
  - AUROC Mean: `0,8690` (sumber: `outputs/step_06_08b_results.csv` baris 3, kolom `AUROC_Mean`: 0.86904258)
  - AUROC Min: `0,8370` (sumber: `outputs/step_06_08b_results.csv` baris 3, kolom `AUROC_Min`: 0.83704871)
  - Public LB: `0,67251` (sumber: `logs/step_08.md` baris 8 dan nama berkas `outputs/submission_C1_0.67251.csv`)
- **C2 (SVC_RBF_C3):**
  - Closed Macro-F1: `0,8450` (sumber: `outputs/step_06_08b_results.csv` baris 4, kolom `Macro_F1`: 0.84497908)
  - F1 Cendrawasih: `0,6415` (sumber: `outputs/step_06_08b_results.csv` baris 4, kolom `F1_Cendra`: 0.64150943)
  - Worst SG: `0,3125` (sumber: `outputs/step_06_08b_results.csv` baris 4, kolom `Worst_SG`: 0.3125)
  - AUROC Mean: `0,8855` (sumber: `outputs/step_06_08b_results.csv` baris 4, kolom `AUROC_Mean`: 0.88550575)
  - AUROC Min: `0,8666` (sumber: `outputs/step_06_08b_results.csv` baris 4, kolom `AUROC_Min`: 0.86657402)
  - Public LB: `—` (tidak disubmit)
- **C3 (Fusi 0.5*C1 + 0.5*C2):**
  - Closed Macro-F1: `0,8646` (sumber: `outputs/step_06_08b_results.csv` baris 5, kolom `Macro_F1`: 0.86456809)
  - F1 Cendrawasih: `0,6968` (sumber: `outputs/step_06_08b_results.csv` baris 5, kolom `F1_Cendra`: 0.69677419)
  - Worst SG: `0,3125` (sumber: `outputs/step_06_08b_results.csv` baris 5, kolom `Worst_SG`: 0.3125)
  - AUROC Mean: `0,9067` (sumber: `outputs/step_06_08b_results.csv` baris 5, kolom `AUROC_Mean`: 0.90668370)
  - AUROC Min: `0,8878` (sumber: `outputs/step_06_08b_results.csv` baris 5, kolom `AUROC_Min`: 0.88777869)
  - Public LB: `—` (tidak disubmit)
- **D1 (Max Score):**
  - Closed Macro-F1: `0,8766` (sumber: `outputs/step_06_08b_results.csv` baris 6, kolom `Macro_F1`: 0.87658169)
  - F1 Cendrawasih: `0,7308` (sumber: `outputs/step_06_08b_results.csv` baris 6, kolom `F1_Cendra`: 0.73076923)
  - Worst SG: `0,3750` (sumber: `outputs/step_06_08b_results.csv` baris 6, kolom `Worst_SG`: 0.375)
  - AUROC Mean: `0,9077` (sumber: `outputs/step_06_08b_results.csv` baris 6, kolom `AUROC_Mean`: 0.90774844)
  - AUROC Min: `0,8938` (sumber: `outputs/step_06_08b_results.csv` baris 6, kolom `AUROC_Min`: 0.89380621)
  - Public LB: `0,67993` (sumber: `logs/step_08b.md` dan nama berkas `outputs/submission_D1_0.67993.csv`)
- **D1_Consensus:**
  - Closed Macro-F1: `0,8766` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `Macro_F1`: 0.87658169)
  - F1 Cendrawasih: `0,7308` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `F1_Cendra`: 0.73076923)
  - Worst SG: `0,3750` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `Worst_SG`: 0.375)
  - AUROC Mean: `0,9067` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `AUROC_Mean`: 0.90668370)
  - AUROC Min: `0,8878` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `AUROC_Min`: 0.88777869)
  - Public LB: `0,68053` (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 10–13 dan Permintaan Pengguna #4)
- **Metrik Tambahan Kelas Tertutup (C1, D1, D1_Consensus):**
  - F1 Bondol Jawa: `0,9588` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `F1_Bondol`: 0.95880489)
  - F1 Kutilang: `0,9402` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `F1_Kutilang`: 0.94017094)
  - Median SG: `0,9655` (sumber: `outputs/step_06_08b_results.csv` baris 7, kolom `Median_SG`: 0.96551724)

### Diagnostik OOF 3-Kelas D1_Consensus (Teks & Matriks Konfusi)
- Akurasi OOF keseluruhan: `94,25%` (1.721 / 1.826 klip) (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 stdout baris 4)
- Macro Precision: `0,8875` (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 stdout baris 6)
- Macro Recall: `0,8688` (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 stdout baris 7)
- Macro F1: `0,8766` (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 stdout baris 8)
- Per-spesies:
  - Bondol Jawa: Precision `0,9760`, Recall `0,9422` (1.059/1.124), F1 `0,9588` (sumber: Sel 11 stdout baris 2)
  - Cendrawasih: Precision `0,7808`, Recall `0,6867` (57/83), F1 `0,7308` (sumber: Sel 11 stdout baris 3)
  - Kutilang: Precision `0,9057`, Recall `0,9774` (605/619), F1 `0,9402` (sumber: Sel 11 stdout baris 4)
- Matriks Konfusi:
  - Bondol Jawa: 1059 benar, 14 salah Cendrawasih, 51 salah Kutilang (sumber: Sel 11 stdout baris 12)
  - Cendrawasih: 14 salah Bondol Jawa, 57 benar, 12 salah Kutilang (sumber: Sel 11 stdout baris 13)
  - Kutilang: 12 salah Bondol Jawa, 2 salah Cendrawasih, 605 benar (sumber: Sel 11 stdout baris 14)

### Evaluasi 15 Kelompok Sumber (Source Group)
- Median Akurasi Kelompok: `96,55%` (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 stdout baris 16)
- Akurasi Kelompok Terburuk: `37,50%` pada grup `660c17c0...` (sumber: Sel 11 stdout baris 31)
- Jumlah kelompok dengan akurasi $\ge 93,7\%$: `11 dari 15 kelompok` (sumber: Sel 11 stdout baris 17–27)
- Jumlah kelompok berakurasi rendah ($< 67\%$): `4 kelompok` (sumber: Sel 11 stdout baris 28–31)
  - `d7bc3d5b...` (Cendrawasih, 3 klip): `66,67%` (naik dari 0,00% pada LR baseline di Sel 8)
  - `8a3900e6...` (Cendrawasih, 35 klip): `60,00%`
  - `347254a6...` (Bondol Jawa, 82 klip): `43,90%` (naik dari 36,59% pada LR baseline di Sel 8)
  - `660c17c0...` (Cendrawasih, 16 klip): `37,50%` (naik dari 31,25% pada LR baseline di Sel 8)

### Tabel V: Kalibrasi Kuantil Open-Set LOSO 3-Kelas
(sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 12 stdout & `outputs/step_08b_stage2_results.csv`)
- Grid kuantil: $q \in \{0,05; 0,10; 0,15; 0,20; 0,25; 0,30\}$
- LR_C1 Mean: `0,6646` (q=0.05), `0,6796` (q=0.10), `0,6801` (q=0.15, puncak LR), `0,6598` (q=0.20), `0,6410` (q=0.25), `0,6181` (q=0.30)
- C1 (LGBM) Mean: `0,6772` (q=0.05), `0,7154` (q=0.10, puncak C1), `0,7023` (q=0.15), `0,6693` (q=0.20), `0,6432` (q=0.25), `0,6016` (q=0.30)
- D1_Consensus:
  - q=0.05: share 0.1=`0,7014`, 0.2=`0,7010`, 0.3=`0,6828`, Mean=`0,6951`
  - **q*=0.10**: share 0.1=`0,7213`, 0.2=`0,7494`, 0.3=`0,7528`, **Mean=`0,7412`** (puncak global)
  - q=0.15: share 0.1=`0,7022`, 0.2=`0,7478`, 0.3=`0,7652`, Mean=`0,7384`
  - q=0.20: share 0.1=`0,6737`, 0.2=`0,7274`, 0.3=`0,7525`, Mean=`0,7178`
  - q=0.25: share 0.1=`0,6447`, 0.2=`0,7027`, 0.3=`0,7335`, Mean=`0,6936`
  - q=0.30: share 0.1=`0,6099`, 0.2=`0,6702`, 0.3=`0,7048`, Mean=`0,6616`
- Ambang batas final: $\tau = 0,9076$ (sumber: Sel 13 stdout baris 1)

### Tabel VI: Rincian 5 Klip Uji yang Berubah antara D1 dan D1_Consensus
(sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 stdout)
- Ambang D1: $\tau_{D1} = 0,9089$; Ambang Konsensus: $\tau = 0,9076$; Selisih pergeseran: `0,0013`
- Klip identik: `809 dari 814 klip` (`99,39%`); Klip berubah: `5 dari 814 klip` (`0,61%`)
- Detail 5 klip:
  - Idx 14 (`698540dda3c0`): LGBM=Cendrawasih, SVC=Bondol Jawa, s_D1=`0,9157` (Cendrawasih) $\to$ s_Cons=`0,5636` (Unknown)
  - Idx 293 (`91645f626e7d`): LGBM=Kutilang, SVC=Bondol Jawa, s_D1=`0,9102` (Kutilang) $\to$ s_Cons=`0,5775` (Unknown)
  - Idx 332 (`cb437feb0c5f`): LGBM=Bondol Jawa, SVC=Bondol Jawa, s_D1=`0,9081` (Unknown) $\to$ s_Cons=`0,9081` (Bondol Jawa)
  - Idx 531 (`0e33ee0e52dc`): LGBM=Kutilang, SVC=Cendrawasih, s_D1=`0,9441` (Kutilang) $\to$ s_Cons=`0,5228` (Unknown)
  - Idx 794 (`a7ef7b80f470`): LGBM=Bondol Jawa, SVC=Bondol Jawa, s_D1=`0,9088` (Unknown) $\to$ s_Cons=`0,9088` (Bondol Jawa)

### Distribusi Prediksi Test & Stabilitas Numerik
- Unknown: `351 klip` (`43,12%`) (sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 stdout baris 4)
- Bondol Jawa: `230 klip` (`28,26%`) (sumber: Sel 13 stdout baris 5)
- Kutilang: `182 klip` (`22,36%`) (sumber: Sel 13 stdout baris 6)
- Cendrawasih: `51 klip` (`6,27%`) (sumber: Sel 13 stdout baris 7)
- Unknown per fold model: `[364, 359, 312, 360]` (sumber: Sel 13 stdout baris 2)
- Uji Perturbasi Numerik ($10^{-7} \times \mathcal{N}(0, 1)$): `809 dari 814 label identik` (`99,39%`), hanya `5 klip` yang bergeser tepat di sekitar ambang batas $\tau$ (sumber: Sel 14 stdout baris 2)
- SHA-256 berkas submission D1_Consensus: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249` (sumber: Sel 13 & 14 stdout, serta berkas `outputs/submission_D1_consensus.csv`)

---

## Bagian IV: Pemodelan dan Dekopling Konsensus

### Parameter Model dan Asal Hiperparameter
- **v2_current (Regresi Logistik):** `C=1.0, class_weight='balanced', max_iter=3000, random_state=42` (sumber: Sel 7 kode & `logs/step_06_07_prereg.md` Bab 1). Ditetapkan sebagai tolok ukur linier tanpa tuning.
- **C1 (LightGBM):** `n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=42` (sumber: `logs/step_06_07_prereg.md` Bab 3 baris 18 & Sel 10 kode). Ditetapkan secara apriori berdasarkan heuristik regularisasi dataset kecil tabular tanpa tuning otomatis/grid search.
- **C2 (SVC RBF):** `C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=42` (sumber: `logs/step_06_07_prereg.md` Bab 3 baris 19 & Sel 10 kode). Ditetapkan langsung dari praktik umum SVM kernel tanpa tuning.
- **C3 (Fusi Konvensional):** Pembobotan simetris tetap `0,5 * p_LGBM + 0,5 * p_SVC` tanpa pencarian bobot (sumber: `logs/step_06_07_prereg.md` Bab 3 baris 20).

### Kriteria Keputusan Preregistrasi Resmi (SEBELUM Eksperimen)
(sumber: `logs/step_06_07_prereg.md` Bab 4, ditulis 20 Oktober 2026 sebelum menjalankan eksperimen)
1. Macro-F1 pooled OOF (3 kelas) harus naik $\ge 0,02$ (+2 poin persentase vs baseline 0,8508).
2. Akurasi kelompok sumber terburuk (*Worst SG*) tidak boleh turun.
3. AUROC deteksi Unknown (simulasi LOSO) tidak boleh turun.

### Tabel Eksperimen yang Ditolak
- **W1 (Windowing 4s/2s + LR_C1):**
  - Dimensi: 384
  - Closed Macro-F1: `0,8150` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `Macro_F1`: 0.8149646)
  - F1 Bondol: `0,9506` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `F1_Bondol`: 0.9505947)
  - F1 Cendrawasih: `0,5529` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `F1_Cendra`: 0.5529412)
  - F1 Kutilang: `0,9414` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `F1_Kutilang`: 0.9413580)
  - Worst SG: `0,0000` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `Worst_SG_All15`: 0.0)
  - AUROC Mean: `0,7575` (sumber: `outputs/step_07_prereg_results.csv` baris 2, kolom `AUROC_Mean`: 0.7575204)
  - Status: Ditolak (gagal di seluruh 3 kriteria preregistrasi).
- **C2 (SVC_RBF_C3 saja):**
  - Dimensi: 384
  - Closed Macro-F1: `0,8450` (sumber: `outputs/step_06_08b_results.csv` baris 4: 0.8449791)
  - F1 Cendrawasih: `0,6415` (sumber: `outputs/step_06_08b_results.csv` baris 4: 0.6415094)
  - Worst SG: `0,3125` (sumber: `outputs/step_06_08b_results.csv` baris 4: 0.3125)
  - AUROC Mean: `0,8855` (sumber: `outputs/step_06_08b_results.csv` baris 4: 0.8855057)
  - Status: Ditolak (Macro-F1 turun dibanding baseline 0,8508).
- **C3 (Fusi Konvensional 0,5*C1 + 0,5*C2):**
  - Dimensi: 384
  - Closed Macro-F1: `0,8646` (sumber: `outputs/step_06_08b_results.csv` baris 5: 0.8645681)
  - F1 Cendrawasih: `0,6968` (sumber: `outputs/step_06_08b_results.csv` baris 5: 0.6967742)
  - Worst SG: `0,3125` (sumber: `outputs/step_06_08b_results.csv` baris 5: 0.3125)
  - AUROC Mean: `0,9067` (sumber: `outputs/step_06_08b_results.csv` baris 5: 0.9066837)
  - Status: Ditolak (kenaikan Macro-F1 hanya +0,0138, di bawah syarat ambang $\ge 0,02$).
- **v3_512 (Ekspansi 512 Dimensi + Ensemble):**
  - Dimensi: 512
  - Closed Macro-F1 OOF: `0,8907` (sumber: `outputs/step_06_08c_comparison.csv` baris 5: 0.8907)
  - F1 Bondol: `0,9636` (sumber: `outputs/step_06_08c_comparison.csv` baris 5: 0.9636)
  - F1 Cendrawasih: `0,7586` (sumber: `outputs/step_06_08c_comparison.csv` baris 5: 0.7586)
  - F1 Kutilang: `0,9499` (sumber: `outputs/step_06_08c_comparison.csv` baris 5: 0.9499)
  - Worst SG: `0,4268` (sumber: `outputs/step_06_08c_comparison.csv` baris 5: 0.4268)
  - AUROC Mean: `0,9073` (sumber: `logs/step_08c.md` baris 15: 0.9073)
  - Public LB: `0,64067` (sumber: `logs/step_08c_audit.md` baris 2: 0.64067)
  - Status: Ditolak (skor Public LB anjlok -0,0392 vs D1 v2 0,67993; alasan belum diuji secara terisolasi).

### Reprodusibilitas
- Seed: `42` (sumber: Sel 0 stdout & `AGENT_CONTEXT.md`).
- Signature MD5 folds: `4fbbbd8a8453a89f017384527e783b36` (sumber: Sel 9 stdout baris 10).
- Versi pustaka (Sel 9 stdout baris 1): numpy `2.1.3`, scikit-learn `1.6.1`, librosa `0.11.0`, lightgbm `4.5.0`.

---

## Bagian III: Preprocessing Audio dan Rekayasa Fitur

### Parameter Ekstraksi Fitur v2
- Laju sampel target ($sr$): `22.050 Hz` (sumber: Sel 5 baris 6).
- Frekuensi Nyquist ($f_{\max}$): `11.025 Hz` ($22050 / 2 = 11025$).
- Ukuran FFT ($n\_fft$): `2.048` (~92,9 ms: $2048 / 22050 = 0.09288\text{ s}$) (sumber: Sel 5 baris 8).
- Pergeseran jendela ($hop\_length$): `256` (~11,6 ms: $256 / 22050 = 0.01161\text{ s}$) (sumber: Sel 5 baris 9).
- Jumlah pita Mel ($n\_mels$): `64` (sumber: Sel 5 baris 10).
- Eksponen magnitudo ($power$): `1.0` (magnitudo linier) (sumber: Sel 5 baris 11).
- Bantalan nol (*zero-padding*): hingga `256` sampel jika panjang sinyal $< 256$ (sumber: Sel 5 kode).
- Dimensi total vektor fitur: `384` dimensi bertipe `float32` (sumber: Sel 5 & 6).
  - Blok statistik PCEN: `320` dimensi ($64 \times 5$, indeks 0–319).
  - Blok spektrum kejadian: `64` dimensi (indeks 320–383).
- Rentang frekuensi spektrum kejadian: `1.000–9.000 Hz` (pendekatan batas pita diskret via `librosa.mel_frequencies`, sumber: Sel 5 kode).
- Proporsi kerangka waktu terkuat: `15%` ($K = \max(1, \lceil 0,15 \times T \rceil)$, sumber: Sel 5 kode).

### Kinerja dan Verifikasi Determinisme Ekstraksi
- Waktu komputasi ekstraksi: `62,31 detik` untuk 1.826 latih + 814 uji (sumber: Sel 6 stdout baris 6).
- Matriks fitur train: `(1826, 384)`, NaN: `0`, Inf: `0` (sumber: Sel 6 stdout baris 7 & 9).
- Matriks fitur test: `(814, 384)`, NaN: `0`, Inf: `0` (sumber: Sel 6 stdout baris 8 & 10).
- Selisih maksimum uji deterministik (20 file acak, SEED=42): `1,19e-07` (sumber: Sel 6 stdout baris 13).
- Kolom spektrum kejadian dengan variansi nol: `0 dari 64` (sumber: Sel 9 stdout baris 5).
- Korelasi linear maksimum kolom kejadian terhadap mean-PCEN: `0,9231` (sumber: Sel 9 stdout baris 6).

### Tabel III: Studi Ablasi Blok Fitur (Sel 9 stdout)
- **PCEN Saja (320 dim):**
  - Closed Macro-F1: `0,8393`
  - F1 Bondol Jawa: `0,9537`
  - F1 Cendrawasih: `0,6215`
  - F1 Kutilang: `0,9426`
- **Kejadian Saja (64 dim):**
  - Closed Macro-F1: `0,6795`
  - F1 Bondol Jawa: `0,8716`
  - F1 Cendrawasih: `0,3082`
  - F1 Kutilang: `0,8588`
- **Gabungan v2 (384 dim):**
  - Closed Macro-F1: `0,8484` pada presisi float32 (Sel 9) / `0,8508` pada float64 (Sel 10–11)
  - F1 Bondol Jawa: `0,9586`
  - F1 Cendrawasih: `0,6474` (kenaikan `+0,0259` atau `+2,59 poin persentase` vs PCEN saja)
  - F1 Kutilang: `0,9391`

---

## Bagian II: Eksplorasi Data (EDA) dan Strategi Validasi

### Distribusi Kelas dan Karakteristik Data
- Total rekaman latih: `1.826` klip audio (sumber: Sel 1 stdout & Sel 3 baris 13).
- Total rekaman uji: `814` klip audio (sumber: Sel 1 stdout & Sel 6).
- Bondol Jawa: `1.124` klip (`61,56%`) (sumber: Sel 3 baris 3).
- Kutilang: `619` klip (`33,90%`) (sumber: Sel 3 baris 4).
- Cendrawasih: `83` klip (`4,55%`) (sumber: Sel 3 baris 5).
- Rasio ketimpangan mayoritas : minoritas: `13,5 : 1` (1.124 / 83 = 13,542).
- Format audio mentah: `48 kHz`, stereo, 24-bit PCM, durasi `5–15 detik` (sumber: `AGENT_CONTEXT.md` baris 19).
- Parameter resampling: `22.050 Hz` mono, Nyquist `11.025 Hz` (sumber: Sel 5 baris 6–7).

### Karakteristik Kelompok Sumber (Source Group)
- Jumlah `source_group` unik: `15` kelompok sumber (sumber: Sel 3 baris 8).
- Jumlah kelompok dengan >1 spesies: `0` kelompok (100% homogen satu spesies, sumber: Sel 3 baris 11).
- Distribusi spesies dalam source_group: Bondol Jawa `7` grup, Kutilang `4` grup, Cendrawasih `4` grup (sumber: `AGENT_CONTEXT.md` baris 20 & Sel 3 crosstab).
- Ukuran source_group terbesar: `336` klip pada grup `d20bbb9d...` (Bondol Jawa, sumber: Sel 8 & 11).
- Ukuran source_group terkecil: `3` klip pada grup `d7bc3d5b...` (Cendrawasih, sumber: Sel 8 & 11).
- Konsentrasi 5 grup terbesar: 336 + 232 + 178 + 176 + 166 = 1.088 klip atau `59,58%` dari total data latih.

### Tabel I: Distribusi 4-Fold Group-Balanced Split
(sumber: `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 crosstab & `outputs/folds.csv`)
- **Fold 0:** 336 Bondol (`d20bbb...`), 3 Cendrawasih (`d7bc3d...`), 132 Kutilang (`0d9c30...`), Total: `471` klip (3 grup).
- **Fold 1:** 290 Bondol (`6b8570...`, `feb851...`), 16 Cendrawasih (`660c17...`), 143 Kutilang (`81b28e...`), Total: `449` klip (4 grup).
- **Fold 2:** 258 Bondol (`c04cd5...`, `347254...`), 29 Cendrawasih (`6895fb...`), 166 Kutilang (`81213a...`), Total: `453` klip (4 grup).
- **Fold 3:** 240 Bondol (`90eace...`, `100f6c...`), 35 Cendrawasih (`8a3900...`), 178 Kutilang (`e6af04...`), Total: `453` klip (4 grup).
- Total sebaran: seimbang antara `449` hingga `471` klip per lipatan.
- Tanda tangan MD5 berkas `outputs/folds.csv`: `4fbbbd8a8453a89f017384527e783b36` (sumber: Sel 9 stdout baris 10).

### Gambar 1 (Eksplorasi Metadata Data Latih)
- Panel (a) Sebaran kelas, Panel (b) Ukuran 15 source_group, Panel (c) Kurva konsentrasi kumulatif, Panel (d) Distribusi per fold.
- Sumber data: `outputs/folds.csv` dan Sel 3 notebook.
- Berkas visualisasi: `report/images/fig1_eda_distribution.png`, dihasilkan melalui skrip utilitas `src/generate_report_figures.py` baris 40–103. [PERIKSA: Pembuatan Gambar Grafis di Luar Notebook].

---

## Bagian I: Pendahuluan

### Parameter dan Karakteristik Umum Masalah
- Jumlah sampel latih: `1.826` rekaman audio (sumber: Sel 1 & Sel 3 baris 13).
- Jumlah sampel uji: `814` rekaman audio (sumber: Sel 1 & Sel 6).
- Tiga kelas dikenal data latih: `Bondol Jawa` (1.124 klip, 61,56%), `Kutilang` (619 klip, 33,90%), `Cendrawasih` (83 klip, 4,55%) (sumber: Sel 3 baris 3–5).
- Kelas data uji: 3 kelas dikenal + `Unknown` (spesies asing / derau lingkungan di luar data latih) (sumber: `AGENT_CONTEXT.md` baris 5).
- Metrik kompetisi: `Macro-F1 4-kelas` berbobot setara (masing-masing 25% bagi keempat kelas) (sumber: `AGENT_CONTEXT.md` baris 6).
- Karakteristik `source_group`: `15` kelompok sumber rekaman, `0` kelompok campuran (>1 spesies) (sumber: Sel 3 baris 8 & 11).
- Cendrawasih: hanya berasal dari `4` kelompok sumber (sumber: Sel 3 crosstab).
- Representasi fitur: `384` dimensi (320 statistik PCEN + 64 spektrum kejadian) pada laju sampel `22.050 Hz` (sumber: Sel 5 & 6).
- Skema validasi: `4-Fold Group-Balanced Split` deterministik (sumber: Sel 3 & 4).
- Ambang batas penolakan LOSO: $\tau = 0,9076$ pada kuantil $q^* = 0,10$ (sumber: Sel 13 baris 1).
- Ringkasan performa: Macro-F1 OOF tertutup `0,8766` dan skor Public Leaderboard `0,68053` (sumber: `outputs/step_06_08b_results.csv` baris 7 & log leaderboard).

---

## Bagian VI: Kesimpulan dan Saran

### Metrik Evaluasi Final
- Closed-Set OOF Macro-F1 (3 kelas dikenal): `0,8766` (sumber: `outputs/step_06_08b_results.csv` baris 7).
- Skor Kaggle Public Leaderboard (Open-Set 4 kelas): `0,68053` (sumber: log leaderboard & Permintaan Pengguna #4).
- Peningkatan F1 Cendrawasih pada fitur gabungan: dari `0,6215` ke `0,6474` (`+0,0259` atau `+2,59 poin persentase` vs PCEN saja, sumber: Sel 9 stdout).
- Closed Macro-F1 Kejadian saja: `0,6795` (sumber: Sel 9 stdout).
- Kuantil optimal open-set LOSO: $q^* = 0,10$ dengan ambang batas $\tau = 0,9076$ (sumber: Sel 12 & 13 stdout).
- Batas atas skor analitis sampel kontradiktif: $s_{\text{Cons}} \le 0,75$ (sumber: penurunan teoretis pada Bagian IV).
- Keterbatasan sampel minoritas: `83` klip Cendrawasih dari `4` kelompok sumber (sumber: Sel 3 crosstab).
- Kelompok sumber berakurasi rendah: `4 dari 15 kelompok` di bawah 67% (sumber: Sel 11 stdout).





