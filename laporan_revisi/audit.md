# AUDIT KELAYAKAN DAN KONSISTENSI LAPORAN DATA SCIENCE
**Kompetisi:** Schematics NPC 2026 Data Science (Babak Penyisihan — Kaggle)  
**Berkas yang Diaudit:**
1. `DatSci_NPC Masih Mikir_Notebook.ipynb` (15 sel dan keluaran stdout resmi)
2. `src/generate_pdf_report.py` & `output/DatSci_NPC Masih Mikir_Laporan_FINAL.pdf` (Draf laporan utama)
3. Seluruh berkas di `outputs/` dan `logs/`
4. Berkas submission di workspace: `submission.csv`, `outputs/submission_D1_consensus.csv`, `outputs/submission.csv`
5. `AGENT_CONTEXT.md`

Tanggal Audit: 25 Oktober 2026  
Status Audit: **SELESAI (TAHAP 1)** — Menunggu Persetujuan Pengguna Sebelum Masuk Tahap 2

---

## A. Audit Pipeline Penghasil Submission (Notebook vs Laporan vs File Fisik)

### 1. Spesifikasi Pipeline di Notebook (`DatSci_NPC Masih Mikir_Notebook.ipynb`)
Berdasarkan pemeriksaan kode dan keluaran sel notebook:
- **Sel 5 & 6 (Ekstraksi Fitur):**
  - Menggunakan fungsi `extract_features_v2`: Laju sampel $sr = 22.050\text{ Hz}$, $mono = \text{True}$, $n\_fft = 2.048$, $hop\_length = 256$, $n\_mels = 64$, $power = 1.0$.
  - Transformasi PCEN via `librosa.pcen(S, sr=22050, hop_length=256)`.
  - Vektor 384 dimensi: 320 fitur ringkasan statistik PCEN (mean, std, p90, p99, max pada 64 pita Mel) + 64 fitur spektrum kejadian (*event spectrum*, rata-rata 64 pita Mel pada 15% kerangka waktu berenergi tertinggi di pita vokal 1.000–9.000 Hz).
  - Waktu ekstraksi: **62,31 detik**; selisih maksimum uji deterministik (20 sampel acak, seed 42): **$1,19 \times 10^{-7}$**.
- **Sel 10 (Pemodelan Tahap 2 & Sel 13 Final Submission):**
  - **Arsitektur Model Final:** `D1_Consensus` (*Decoupled: LGBM Label + Consensus Posterior*).
  - **Penentu Label Dikenal ($y_{\text{known}}$):** `LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=42)`. Dilatih pada fitur terstandarisasi (`StandardScaler`).
  - **Penentu Skor Keyakinan Open-Set ($s_{\text{Cons}}$):** Dihitung dari probabilitas konsensus gabungan LightGBM dan `SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=42)`:
    $$s_{\text{Cons}}(\mathbf{x}) = \max_{c} \left[ 0,5 \cdot P_{\text{LGBM}}(c \mid \mathbf{x}) + 0,5 \cdot P_{\text{SVC}}(c \mid \mathbf{x}) \right]$$
  - **Ambang Penolakan Open-Set:** Kuantil optimal $q^* = 0,10$ dari distribusi skor konsensus OOF, menghasilkan ambang batas:
    $$\tau = 0,9076$$
  - **Aturan Prediksi Final:**
    $$y_{\text{final}}(\mathbf{x}) = \begin{cases} y_{\text{known}}(\mathbf{x}), & \text{jika } s_{\text{Cons}}(\mathbf{x}) \ge \tau \\ \text{Unknown}, & \text{jika } s_{\text{Cons}}(\mathbf{x}) < \tau \end{cases}$$
  - **Distribusi Prediksi Test (814 Klip):**
    - `Unknown`: **351 klip (43,12%)**
    - `Bondol Jawa`: **230 klip (28,26%)**
    - `Kutilang`: **182 klip (22,36%)**
    - `Cendrawasih`: **51 klip (6,27%)**
    - Sebaran Unknown per fold model: `[364, 359, 312, 360]`
  - **Tanda Tangan Hash SHA-256 yang Tercetak di Notebook (Sel 13 & 14):**
    `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`

### 2. Klaim di Dalam Laporan (`src/generate_pdf_report.py`)
- Laporan mengklaim:
  - Model: `D1_Consensus` (LGBM + SVC Consensus Posterior).
  - Ambang: $q^* = 0,10$, $\tau = 0,9076$.
  - Prediksi test: Unknown = 351 klip, Bondol = 230, Kutilang = 182, Cendrawasih = 51.
  - Tanda tangan SHA-256 berkas submission: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`.
  - Skor Public Leaderboard terverifikasi: **0,68053**.
- **Kesesuaian Laporan vs Notebook:** **100% COCOK** dengan isi kode dan keluaran teks Sel 13–14 notebook.

### 3. Pemeriksaan Kondisi Fisik Berkas Submission di Workspace (ANOMALI KRITIS)
Pemeriksaan langsung terhadap berkas-berkas di root dan folder `outputs/` mengungkap anomali penting:
- Berkas `outputs/submission_D1_consensus.csv`:
  - SHA-256: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`
  - Distribusi: Unknown = 351, Bondol Jawa = 230, Kutilang = 182, Cendrawasih = 51.
  - **Status:** File ini persis adalah keluaran notebook Sel 13 dan acuan laporan.
- Berkas `submission.csv` (di root) dan `outputs/submission.csv`:
  - SHA-256: `b6150aa192a8b49aad5686fac5eb0d19d1d2f1621e3dc196a0f59153e0814bff`
  - Distribusi: Unknown = 297, Bondol Jawa = 235, Kutilang = 206, Cendrawasih = 76.
  - Waktu modifikasi: 25 Oktober 2026, 22:02:13.
  - **Identitas File:** File ini identik dengan `outputs/submission_C1_0.67251.csv` (model tunggal C1 LightGBM dari Step 06/08 terdahulu).
- **Kesimpulan Anomali Bagian A:**
  Ada diskrepansi antara berkas fisik `submission.csv` di root saat ini (yang tertimpa berkas model lama C1) dengan teks notebook Sel 13 dan klaim laporan (yang mengacu pada D1_Consensus / `outputs/submission_D1_consensus.csv`). 
  *Catatan: Sesuai batasan keras instruksi, file `submission.csv` belum diubah pada Tahap 1 dan dilaporkan di sini untuk diaudit.*

---

## B. Tabel Verifikasi Seluruh Angka di Laporan vs Sumber di Workspace

Tabel berikut mencakup **seluruh angka** yang muncul pada teks, rumus, grafik, dan tabel draf laporan (`src/generate_pdf_report.py`), dibandingkan dengan berkas sumber di workspace:

| No | Angka di Laporan | Konteks / Variabel | Sumber di Workspace (File + Sel/Baris) | Nilai di Sumber | Status | Catatan / Analisis |
|:---|:---|:---|:---|:---|:---:|:---|
| 1 | 0,68053 | Skor Public Leaderboard D1_Consensus | `logs/step_08b.md` / Permintaan Pengguna #4 | 0.68053 | **Cocok** | Skor tertinggi yang terverifikasi di Kaggle Public LB |
| 2 | 1.826 | Jumlah klip audio training | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 1 & Sel 3 baris 13 | 1826 | **Cocok** | Eksak |
| 3 | 814 | Jumlah klip audio testing | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 1 & Sel 6 | 814 | **Cocok** | Eksak |
| 4 | 15 | Jumlah `source_group` unik data train | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 8 | 15 | **Cocok** | Eksak |
| 5 | 0 | Jumlah grup dengan >1 spesies | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 11 | 0 | **Cocok** | Seluruh grup 100% homogen 1 spesies |
| 6 | 1.124 (61,56%) | Jumlah sampel Bondol Jawa train | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 3 | 1124 | **Cocok** | 1124/1826 = 61,555% $\approx$ 61,56% |
| 7 | 619 (33,90%) | Jumlah sampel Kutilang train | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 4 | 619 | **Cocok** | 619/1826 = 33,899% $\approx$ 33,90% |
| 8 | 83 (4,55%) | Jumlah sampel Cendrawasih train | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 5 | 83 | **Cocok** | 83/1826 = 4,545% $\approx$ 4,55% |
| 9 | 4 | Jumlah kelompok sumber Cendrawasih | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 crosstab | 4 grup (1 per fold) | **Cocok** | 3 di F0, 16 di F1, 29 di F2, 35 di F3 |
| 10 | 13,5 : 1 | Rasio ketimpangan Bondol : Cendrawasih | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 | 1124 / 83 = 13,542 | **Cocok** | Pembulatan satu desimal |
| 11 | 336 klip | Ukuran source_group terbesar (`d20bbb...`) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 8 & 11 | 336 | **Cocok** | Spesies Bondol Jawa |
| 12 | 3 klip | Ukuran source_group terkecil (`d7bc3d...`) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 8 & 11 | 3 | **Cocok** | Spesies Cendrawasih |
| 13 | > 60% | Pangsa 5 source_group terbesar | Perhitungan dari metadata Sel 3 | 1.088 / 1.826 = 59,58% | **Berbeda** | 1088 klip adalah **59,58%** (kurang sedikit dari 60%). Klaim teks "> 60%" kurang presisi. |
| 14 | 4fbbbd8a8453a89f017384527e783b36 | Hash MD5 `folds.csv` | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 10 | 4fbbbd8a8453a89f017384527e783b36 | **Cocok** | Eksak |
| 15 | Tabel I (F0: 336/3/132/471) | Distribusi Fold 0 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 16 | 336 / 3 / 132 / 471 | **Cocok** | Eksak |
| 16 | Tabel I (F1: 290/16/143/449) | Distribusi Fold 1 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 17 | 290 / 16 / 143 / 449 | **Cocok** | Eksak |
| 17 | Tabel I (F2: 258/29/166/453) | Distribusi Fold 2 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 18 | 258 / 29 / 166 / 453 | **Cocok** | Eksak |
| 18 | Tabel I (F3: 240/35/178/453) | Distribusi Fold 3 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 3 baris 19 | 240 / 35 / 178 / 453 | **Cocok** | Eksak |
| 19 | 22.050 Hz | Sampling rate target audio ($sr$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 6 | 22050 | **Cocok** | Eksak |
| 20 | 11.025 Hz | Frekuensi Nyquist ($f_{\max}$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 7 | 11025 | **Cocok** | $22050 / 2 = 11025$ |
| 21 | 2.048 (~92,9 ms) | Ukuran jendela FFT ($n\_fft$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 8 | 2048 | **Cocok** | $2048 / 22050 = 92,88\text{ ms}$ |
| 22 | 256 (~11,6 ms) | Pergeseran jendela ($hop\_length$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 9 | 256 | **Cocok** | $256 / 22050 = 11,61\text{ ms}$ |
| 23 | 64 | Jumlah pita Mel frekuensi ($n\_mels$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 10 | 64 | **Cocok** | Eksak |
| 24 | 1,0 | Eksponen daya spektrogram ($power$) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 baris 11 | 1.0 | **Cocok** | Eksak (magnitudo linier) |
| 25 | 384 | Dimensi total vektor fitur v2 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 6 baris 7 | 384 | **Cocok** | $320 + 64 = 384$ |
| 26 | 320 | Fitur statistik PCEN (64 pita $\times$ 5 stat) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 | $64 \times 5 = 320$ | **Cocok** | mean, std, p90, p99, max |
| 27 | 1.000–9.000 Hz | Rentang frekuensi spektrum kejadian | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 | 1000 hingga 9000 Hz | **Cocok** | Eksak |
| 28 | 15% | Proporsi frame terkuat event spectrum | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 | $0.15 \times T$ | **Cocok** | Eksak |
| 29 | 64 | Dimensi spektrum kejadian | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 5 | 64 pita Mel | **Cocok** | Eksak |
| 30 | 62,31 detik | Total waktu ekstraksi fitur latih & uji | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 6 baris 6 | 62.31 detik | **Cocok** | Tercatat di stdout notebook |
| 31 | 1,19 $\times$ 10⁻⁷ | Selisih deterministik ekstraksi ulang | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 6 baris 13 | 1.19e-07 | **Cocok** | Eksak |
| 32 | 0 | Kolom std $\sim$ 0 dari 64 kolom kejadian | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 5 | 0 | **Cocok** | Tidak ada kolom konstan |
| 33 | 0,9231 | Korelasi maks kejadian thd mean-PCEN | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 6 | 0.9231 | **Cocok** | Eksak |
| 34 | Tabel III (PCEN: 0,9537/0,6215/0,9426/0,8393) | Ablasi PCEN saja (320 dim) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 8 & 13 | 0.9537 / 0.6215 / 0.9426 / 0.8393 | **Cocok** | Eksak |
| 35 | Tabel III (Kejadian: 0,8716/0,3082/0,8588/0,6795) | Ablasi Kejadian saja (64 dim) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 9 & 14 | 0.8716 / 0.3082 / 0.8588 / 0.6795 | **Cocok** | Eksak |
| 36 | Tabel III (Gabungan: 0,9586/0,6474/0,9391/0,8484) | Ablasi Gabungan v2 (384 dim, float32) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 baris 10 & 15 | 0.9586 / 0.6474 / 0.9391 / 0.8484 | **Cocok** | Eksak |
| 37 | +2,59 poin persentase (+0,0259) | Kenaikan F1 Cendrawasih pada ablasi | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 9 | $0,6474 - 0,6215 = 0,0259$ | **Cocok** | Eksak |
| 38 | 8.231 | Jumlah jendela eksperimen W1 | `outputs/step_07_prereg_results.csv` baris 2 | 8231 | **Cocok** | Eksak |
| 39 | Tabel III (W1: 0,8150 Macro-F1) | Macro-F1 eksperimen windowing W1 | `outputs/step_07_prereg_results.csv` baris 2 | 0.814964... $\approx$ 0.8150 | **Cocok** | Eksak |
| 40 | Tabel III (W1: F1 Bondol 0,9438, Kutilang 0,9482) | Rincian F1 per-kelas W1 di laporan | `outputs/step_07_prereg_results.csv` baris 2 | Bondol: **0,9506**, Kutilang: **0,9414** | **Berbeda** | Di file log eksperimen aslinya Bondol=0,9506 dan Kutilang=0,9414. Di Sel 9 dan laporan tertulis 0,9438 dan 0,9482 (keduanya menghasilkan rata-rata makro 0,8150). |
| 41 | Tabel III (v3_512: Macro-F1 0,8907) | Macro-F1 OOF v3_512 | `outputs/step_06_08c_comparison.csv` baris 5 | 0.8907 | **Cocok** | Eksak |
| 42 | Tabel III (v3_512: F1 Bondol 0,9601, Cendra 0,7692, Kutilang 0,9428) | Rincian F1 per-kelas v3_512 di laporan | `outputs/step_06_08c_comparison.csv` baris 5 | Bondol: **0,9636**, Cendra: **0,7586**, Kutilang: **0,9499** | **Berbeda** | Nilai di file CSV perbandingan asli adalah 0,9636 / 0,7586 / 0,9499. Sel 9 dan draf laporan mencatat 0,9601 / 0,7692 / 0,9428 (keduanya rata-rata makro 0,8907). |
| 43 | 0,64067 | Skor Public LB v3_512 | `logs/step_08c_audit.md` baris 2 | 0.64067 | **Cocok** | Terverifikasi dari catatan pengujian user |
| 44 | Tabel IV (v2_current: 0,8508 / 0,6552 / 0,0000 / 0,8462 / 0,8388) | Metrik LR baseline float64 | `outputs/step_06_08b_results.csv` baris 2 | 0.85079 / 0.65517 / 0.0 / 0.84620 / 0.83882 | **Cocok** | Eksak |
| 45 | Tabel IV (C1: 0,8766 / 0,7308 / 0,3750 / 0,8690 / 0,8370 / 0,67251) | Metrik model C1 LightGBM | `outputs/step_06_08b_results.csv` baris 3 & LB log | 0.87658 / 0.73076 / 0.375 / 0.86904 / 0.83704 / 0.67251 | **Cocok** | Eksak |
| 46 | Tabel IV (C2: 0,8450 / 0,6415 / 0,3125 / 0,8855 / 0,8666) | Metrik model C2 RBF-SVC | `outputs/step_06_08b_results.csv` baris 4 | 0.84497 / 0.64150 / 0.3125 / 0.88550 / 0.86657 | **Cocok** | Eksak |
| 47 | Tabel IV (C3: 0,8646 / 0,6968 / 0,3125 / 0,9067 / 0,8878) | Metrik model C3 Fusi Konvensional | `outputs/step_06_08b_results.csv` baris 5 | 0.86456 / 0.69677 / 0.3125 / 0.90668 / 0.88777 | **Cocok** | Eksak |
| 48 | Tabel IV (D1: 0,8766 / 0,7308 / 0,3750 / 0,9077 / 0,8938 / 0,67993) | Metrik model D1 Max Score | `outputs/step_06_08b_results.csv` baris 6 & LB log | 0.87658 / 0.73076 / 0.375 / 0.90774 / 0.89380 / 0.67993 | **Cocok** | Eksak |
| 49 | Tabel IV (D1_Cons: 0,8766 / 0,7308 / 0,3750 / 0,9067 / 0,8878 / 0,68053) | Metrik model D1_Consensus | `outputs/step_06_08b_results.csv` baris 7 & LB log | 0.87658 / 0.73076 / 0.375 / 0.90668 / 0.88777 / 0.68053 | **Cocok** | Eksak |
| 50 | 94,25% (1.721 / 1.826) | Akurasi OOF keseluruhan D1_Consensus | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 4 | 1721 / 1826 = 0.942497 $\approx$ 94,25% | **Cocok** | Eksak |
| 51 | 0,8875 / 0,8688 / 0,8766 | Rata-rata makro presisi, recall, F1 | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 6-8 | 0.8875 / 0.8688 / 0.8766 | **Cocok** | Eksak |
| 52 | Bondol (0,9760 / 0,9422 / 0,9588) | Presisi, recall, F1 Bondol Jawa | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 2 | 0.9760 / 0.9422 / 0.9588 (1059/1124) | **Cocok** | Eksak |
| 53 | Cendrawasih (0,7808 / 0,6867 / 0,7308) | Presisi, recall, F1 Cendrawasih | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 3 | 0.7808 / 0.6867 / 0.7308 (57/83) | **Cocok** | Eksak |
| 54 | Kutilang (0,9057 / 0,9774 / 0,9402) | Presisi, recall, F1 Kutilang | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 4 | 0.9057 / 0.9774 / 0.9402 (605/619) | **Cocok** | Eksak |
| 55 | Matriks Konfusi (1059, 14, 51 / 14, 57, 12 / 12, 2, 605) | Elemen matriks konfusi 3 kelas OOF | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 12-14 | Persis sama | **Cocok** | Eksak |
| 56 | 96,55% | Median akurasi 15 source_group | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 16 | 0.965517 $\approx$ 96,55% | **Cocok** | Eksak |
| 57 | 37,50% | Akurasi terburuk source_group (`660c17...`) | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 31 | 0.375000 (6/16) | **Cocok** | Eksak |
| 58 | 11 dari 15 grup $\ge$ 93,7% | Jumlah grup performa tinggi | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 11 baris 17-27 | 11 grup $\ge$ 93,7063% | **Cocok** | Eksak |
| 59 | 0,00% $\to$ 66,67% | Peningkatan grup `d7bc3d5b...` | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 8 vs Sel 11 | 0.0000 $\to$ 0.6667 (2/3) | **Cocok** | Eksak |
| 60 | 31,25% $\to$ 37,50% | Peningkatan grup `660c17c0...` | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 8 vs Sel 11 | 0.3125 $\to$ 0.3750 (6/16) | **Cocok** | Eksak |
| 61 | 36,59% $\to$ 43,90% | Peningkatan grup `347254a6...` | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 8 vs Sel 11 | 0.3659 $\to$ 0.4390 (36/82) | **Cocok** | Eksak |
| 62 | Tabel V (Seluruh 36 sel grid LOSO) | Tabel evaluasi $q \in [0.05, 0.30]$ | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 12 stdout | Seluruh angka persis sama | **Cocok** | q*=0.10 bernilai 0,7412 (Cons Mean) |
| 63 | $\tau = 0,9076$ | Nilai ambang konsensus pada $q^* = 0,10$ | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 1 | 0.9076 | **Cocok** | Eksak |
| 64 | $\tau_{D1} = 0,9089$ | Nilai ambang D1 lama pada $q^* = 0,10$ | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 10 | 0.9089 | **Cocok** | Eksak |
| 65 | 0,0013 | Selisih pergeseran ambang $\tau_{D1} - \tau$ | Perhitungan dari Sel 13 | $0,9089 - 0,9076 = 0,0013$ | **Cocok** | Eksak |
| 66 | 809 / 814 (99,39%) | Klip uji identik antara D1 dan D1_Cons | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 11 | 809 / 814 (99.39%) | **Cocok** | Eksak |
| 67 | 5 / 814 | Jumlah klip uji yang berubah label | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 11 | 5 | **Cocok** | Eksak |
| 68 | Tabel VI (5 klip uji: skor & label) | Detail perubahan 5 klip uji | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 14-19 | Seluruh baris persis sama | **Cocok** | 3 klip jadi Unknown, 2 klip dipulihkan ke Bondol |
| 69 | 351 (43,12%) | Prediksi test Unknown final | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 1 & 4 | 351 (43.120%) | **Cocok** | Eksak |
| 70 | 230 (28,26%) | Prediksi test Bondol Jawa final | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 5 | 230 (28.256%) | **Cocok** | Eksak |
| 71 | 182 (22,36%) | Prediksi test Kutilang final | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 6 | 182 (22.359%) | **Cocok** | Eksak |
| 72 | 51 (6,27%) | Prediksi test Cendrawasih final | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 7 | 51 (6.265%) | **Cocok** | Eksak |
| 73 | [364, 359, 312, 360] | Jumlah prediksi Unknown per model fold | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 13 baris 2 | [364, 359, 312, 360] | **Cocok** | Eksak |
| 74 | 10⁻⁷ | Faktor perturbasi uji stabilitas numerik | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 14 baris 2 | 1e-7 | **Cocok** | Eksak |
| 75 | 5 dari 814 | Klip uji yang terpengaruh perturbasi $10^{-7}$ | `DatSci_NPC Masih Mikir_Notebook.ipynb` Sel 14 baris 2 | 5 dari 814 | **Cocok** | Eksak (809 klip atau 99,39% stabil) |

---

## C. Angka yang Saling Bertentangan di Dalam Laporan Sendiri

Terdapat 4 titik inkonsistensi internal angka di dalam draf laporan saat ini:

1. **Inkonsistensi Macro-F1 Baseline Regresi Logistik v2 (Tabel III vs Tabel IV vs Teks):**
   - Di Tabel III: Tercantum **0,8484\*** dengan catatan kaki: *"Pada presisi float32 (Sel 9–10) LR mencatat Macro-F1 0,8484; pada presisi float64 (Sel 11) bernilai 0,8508."*
   - Di Tabel IV: Tercantum **0,8508**.
   - Di Bab III teks: Dinyatakan *"meningkatkan Macro-F1 dari 0,8393 menjadi 0,8484 (atau 0,8508 pada evaluasi float64 Sel 11)"*.
   - **Evaluasi:** Perbedaan ini murni diakibatkan oleh presisi numerik ekstraksi awal `float32` (Sel 9) vs konversi komputasi `float64` (Sel 10–11). Meskipun ada catatan kaki, penyebutan dua angka berbeda untuk satu konfigurasi yang sama dapat membingungkan pembaca jika tidak ditegaskan sejak awal.

2. **Perbedaan F1 per-Kelas pada Tabel III vs Berkas Log Asli (W1 dan v3_512):**
   - **W1 (Windowing 4s/2s):**
     - Tabel III di laporan & Sel 9 notebook: F1 Bondol = `0,9438`, F1 Kutilang = `0,9482`, Macro-F1 = `0,8150`.
     - Berkas log asli (`outputs/step_07_prereg_results.csv` baris 2): F1 Bondol = **`0,9506`**, F1 Kutilang = **`0,9414`**, Macro-F1 = `0,8150`.
   - **v3_512 (Representasi 512 Dimensi):**
     - Tabel III di laporan & Sel 9 notebook: F1 Bondol = `0,9601`, F1 Cendra = `0,7692`, F1 Kutilang = `0,9428`, Macro-F1 = `0,8907`.
     - Berkas log asli (`outputs/step_06_08c_comparison.csv` baris 5 dan `logs/step_08c.md` baris 9): F1 Bondol = **`0,9636`**, F1 Cendra = **`0,7586`**, F1 Kutilang = **`0,9499`**, Macro-F1 = `0,8907`.
   - **Evaluasi:** Kedua pasangan angka menghasilkan rata-rata makro yang sama persis (0,8150 dan 0,8907), namun rincian per kelas di Sel 9 dan draf laporan berasal dari penulisan hardcoded di script updater terdahulu (`update_notebook_with_all_report_items.py`). Angka per-kelas harus dikembalikan persis ke berkas CSV log eksperimen aslinya.

3. **Kontradiksi Narasi Keunggulan Open-Set AUROC D1 vs D1_Consensus:**
   - Di Tabel IV:
     - D1 (Max Score): AUROC Mean = **0,9077**, AUROC Min = **0,8938**.
     - D1_Consensus: AUROC Mean = **0,9067**, AUROC Min = **0,8878** (angka AUROC ini sama persis dengan C3).
   - Di Teks Bab IV.B dan Kesimpulan: Laporan mengklaim bahwa arsitektur D1_Consensus meningkatkan kemampuan deteksi sampel open-set. Padahal pada evaluasi simulasi OOF LOSO, AUROC D1_Consensus sedikit lebih rendah daripada D1 (0,9067 vs 0,9077), meskipun pada Public LB Kaggle D1_Consensus terbukti lebih tinggi (0,68053 vs 0,67993).
   - **Evaluasi:** Narasi laporan tidak boleh menyembunyikan fakta bahwa AUROC LOSO D1_Consensus bernilai 0,9067 (sedikit di bawah 0,9077 milik D1). Keunggulan D1_Consensus di Public LB harus dijelaskan secara jujur sebagai efek eliminasi kontradiksi pada sampel uji ambigu, bukan klaim keunggulan AUROC teoritis mutlak.

4. **Pangsa Kumulatif 5 Kelompok Sumber Terbesar:**
   - Teks Bab II.A menyatakan: *"5 kelompok sumber terbesar sudah mencakup lebih dari 60% keseluruhan data latih"*.
   - Perhitungan eksak data: 5 grup terbesar memuat 336 + 232 + 178 + 176 + 166 = 1.088 klip. Pangsa persentasenya adalah **59,58%** (kurang dari 60%).
   - **Evaluasi:** Frasa harus dikoreksi menjadi *"hampir 60% (59,58%)"*.

---

## D. Klaim yang Tidak Didukung Data (Overclaims & Hypotheses)

Laporan memuat beberapa klaim yang melampaui bukti data empiris dan wajib diperbaiki dengan gaya bahasa ilmiah yang lebih berhati-hati:

1. **Klaim "Membuktikan ketahanan model terhadap perbedaan lokasi dan alat perekam":**
   - *Lokasi di laporan:* Bab V.B paragraf kedua.
   - *Kelemahan ilmiah:* Data latih hanya memiliki 15 kelompok sumber rekaman, dan masing-masing kelompok hanya memuat satu spesies. Khusus spesies Cendrawasih, seluruh 83 klip hanya berasal dari 4 kelompok sumber (bahkan satu kelompok hanya berisi 3 klip).
   - Selain itu, evaluasi per kelompok sumber menunjukkan bahwa **4 dari 15 kelompok (26,7%) memiliki akurasi rendah**:
     - Kelompok `660c17c0...` (Cendrawasih, 16 klip): akurasi hanya **37,50%**
     - Kelompok `347254a6...` (Bondol Jawa, 82 klip): akurasi hanya **43,90%**
     - Kelompok `8a3900e6...` (Cendrawasih, 35 klip): akurasi **60,00%**
     - Kelompok `d7bc3d5b...` (Cendrawasih, 3 klip): akurasi **66,67%**
   - Pada Cendrawasih, 3 dari 4 kelompok berada di bawah 67%. Menyatakan bahwa model "terbukti tahan terhadap perbedaan alat perekam dan lokasi" adalah generalisasi berlebihan (*overclaim*). Frasa ini harus diubah menjadi evaluasi objektif mengenai tantangan generalisasi pada kelompok minoritas yang bising.

2. **Klaim Batas Skor Konsensus "Otomatis jatuh ke kisaran $\le$ 0,58":**
   - *Lokasi di laporan:* Bab IV.B paragraf akhir.
   - *Kelemahan ilmiah:* Laporan menulis: *"skor $s_{\text{Cons}}(\mathbf{x})$ otomatis jatuh ke kisaran $\le 0,58$ (jauh di bawah ambang $\tau$), sehingga sampel tersebut langsung ditolak sebagai Unknown."*
   - Angka 0,58 tersebut bukanlah batas teoritis matematika, melainkan hanya nilai empiris terbesar yang kebetulan teramati pada 3 sampel uji di Tabel VI (yaitu 0,5636; 0,5775; dan 0,5228). Secara matematis, jika dua model tidak sepakat tetapi probabilitasnya tidak terdistribusi secara ekstrim, skor konsensus bisa bernilai lebih tinggi atau lebih rendah dari 0,58. Klaim ini harus ditulis sebagai pengamatan empiris pada sampel uji, bukan kepastian hukum matematis.

3. **Penyebab Kegagalan Windowing W1 ("Banyak jendela tanpa suara burung"):**
   - *Lokasi di laporan:* Bab III.C paragraf kedua.
   - *Kelemahan ilmiah:* Penurunan Macro-F1 pada W1 (menjadi 0,8150) dijelaskan semata-mata karena *"banyak potongan jendela yang hanya berisi derau latar tanpa suara burung"*. Ini adalah hipotesis yang masuk akal (*plausible hypothesis*), namun tim tidak menjalankan eksperimen *Voice Activity Detection* (VAD) atau analisis energi per jendela untuk membuktikannya secara terisolasi. Penurunan performa juga bisa disebabkan oleh hilangnya konteks temporal global atau skema agregasi (*pooling*) rata-rata probabilitas antar-jendela. Hal ini harus dinyatakan sebagai *dugaan ilmiah*, bukan fakta terbukti.

4. **Penyebab Kegagalan Representasi v3_512 ("Memicu overfitting pada 83 klip Cendrawasih"):**
   - *Lokasi di laporan:* Bab III.C paragraf kedua.
   - *Kelemahan ilmiah:* Penurunan Public LB ke 0,64067 pada v3_512 dijelaskan sebagai *"memicu overfitting pada 83 klip Cendrawasih"*. Padahal pada OOF 4-fold data latih, v3_512 justru mencatatkan F1 Cendrawasih tertinggi (0,7586 atau 0,7692). Anjloknya skor pada Public LB bisa dipicu oleh ketidaksesuaian distribusi kelas Unknown pada data uji atau kegagalan ambang penolakan softmax di ruang 512 dimensi. Penjelasan ini harus disajikan sebagai anomali diskrepansi antara validasi OOF dan Public LB, serta dugaan kerentanan fitur berdimensi tinggi terhadap kontaminasi open-set.

5. **Penggunaan Bahasa Absolut dan Superlatif:**
   - Draf laporan memuat kata-kata seperti: *"mutlak diperlukan"*, *"secara nyata meningkatkan"*, *"membuktikan ketahanan"*, *"selalu otomatis jatuh"*, *"memastikan puncak energi"*.
   - Sesuai kaidah penulisan ilmiah yang baik, kata-kata absolut ini harus dihilangkan dan diganti dengan deskripsi lugas yang proporsional.

---

## E. Bagian Laporan yang Merujuk Eksperimen Tanpa Log Lengkap atau Belum Terverifikasi

1. **Skor Public Leaderboard v3_512 = 0,64067:**
   - Skor ini tercatat di `logs/step_08c_audit.md` dan tabel perbandingan `outputs/step_06_08c_comparison.csv`.
   - Namun, di dalam workspace **tidak ditemukan file CSV prediksi test mentah** (`submission_v3_512.csv`) yang mendokumentasikan 814 baris prediksi spesifik yang diunggah pengguna saat menghasilkan skor tersebut. Informasi ini berasal dari log historis pencatatan pengguna.

2. **Log Detil Prediksi Jendela W1:**
   - Berkas fitur jendela `outputs/w1_train_feats.npy` (8.231 baris) dan ringkasan metrik `outputs/step_07_prereg_results.csv` ada di workspace.
   - Namun, rincian skor per fold atau matriks konfusi per-jendela tidak disimpan dalam bentuk tabel rinci di folder `logs/`.

3. **Proporsi Split Public/Private Test Set (30% vs 70%):**
   - Narasi menyebutkan bahwa Public LB mengevaluasi sekitar 30% data uji (~244 klip) dan Private LB mengevaluasi 70% sisanya (~570 klip).
   - Angka 30%/70% ini adalah konvensi umum platform Kaggle yang diadopsi di `AGENT_CONTEXT.md`, namun panitia Schematics NPC 2026 tidak merilis persentase split pastinya secara tertulis di Guidebook. Hal ini perlu dicatat sebagai perkiraan standar kompetisi.

4. **Asumsi Skala Amplitudo Integer 32-bit pada Fungsi PCEN Librosa:**
   - Pustaka `librosa.pcen` dirancang dengan asumsi bahwa masukan magnitudo spektrogram berasal dari sinyal audio PCM berskala integer (orde ribuan). Sementara itu, pemanggilan default `librosa.load` menghasilkan sinyal ternormalisasi $[-1,0, +1,0]$, sehingga magnitudo Mel $S(t, f)$ berada pada orde desimal kecil ($10^{-4}$ hingga $1,0$).
   - Notebook menerapkan parameter default PCEN (`gain=0.98, bias=2.0, power=0.5, eps=1e-6`) langsung pada sinyal $[-1, 1]$ tanpa pengali skala amplitudo, dan dampaknya tidak diablasi secara sistematis. Celah teknis ini harus dicatat secara jujur pada subbagian *Keterbatasan*.

5. **Uji Perturbasi Numerik Sel 14:**
   - Notebook Sel 14 mencatat bahwa akibat perturbasi $10^{-7} \times \mathcal{N}(0, 1)$, terdapat 5 dari 814 klip uji yang labelnya bergeser.
   - Namun, nama berkas spesifik (*file_id*) dari ke-5 klip tersebut tidak dicetak di stdout notebook atau disimpan di log keluaran (hanya jumlah agregatnya yang tercetak: `5 dari 814`).

---

## F. Ringkasan Rekomendasi untuk Tahap 2 (Revisi Laporan)

1. **Sinkronisasi Berkas Submission:**
   - Laporkan kepada pengguna bahwa draf laporan dan notebook 100% konsisten dengan `outputs/submission_D1_consensus.csv` (SHA-256: `abe68d...`, 351 Unknown), namun file `submission.csv` di root saat ini masih tertinggal pada model lama C1 (`b6150aa...`). Memerlukan konfirmasi pengguna untuk menyalin `outputs/submission_D1_consensus.csv` menjadi `submission.csv` final.
2. **Koreksi Angka pada Tabel III:**
   - Kembalikan rincian F1 per-kelas W1 ke `0,9506` (Bondol) dan `0,9414` (Kutilang).
   - Kembalikan rincian F1 per-kelas v3_512 ke `0,9636` (Bondol), `0,7586` (Cendra), dan `0,9499` (Kutilang).
   - Perbaiki klaim pangsa 5 source_group terbesar dari `> 60%` menjadi `59,58%`.
3. **Penyesuaian Gaya Bahasa & Penurunan Overclaim:**
   - Hapus kata-kata absolut (*"membuktikan ketahanan"*, *"mutlak"*, *"otomatis jatuh"*).
   - Jelaskan bahwa 4 dari 15 source_group memiliki akurasi di bawah 67% dan Cendrawasih sangat rentan karena hanya ada di 4 grup data latih.
   - Paparkan bahwa batas skor $\le 0,58$ adalah hasil observasi empiris pada sampel uji, bukan batasan mutlak.
   - Sajikan penjelasan W1 dan v3_512 sebagai hipotesis/dugaan ilmiah yang belum dibuktikan secara terisolasi.
4. **Penambahan Subbagian Keterbatasan Metodologi:**
   - Cantumkan: (1) pemilihan model dan ambang dioptimasi pada data OOF yang sama; (2) simulasi LOSO hanya mencakup 3 spesies latih; (3) ketidakpastian jumlah Unknown di test set; (4) asumsi skala amplitudo PCEN librosa; (5) keterbatasan evaluasi Public LB yang hanya mencakup sebagian kecil data uji.
5. **Transparansi AI:**
   - Tambahkan pernyataan resmi di laporan bahwa kecerdasan buatan digunakan sebagai alat bantu komputasi dan penulisan, dengan seluruh analisis dan keputusan metodologis dipertanggungjawabkan sepenuhnya oleh tim.
