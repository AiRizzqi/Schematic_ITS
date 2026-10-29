# Prereg Step 08c — Eksperimen Tahap 3: Optimasi Model di Atas v2 & Rekayasa Fitur Bioakustik v3 (ditulis 2026-10-21 SEBELUM eksekusi)

## 1. Kepatuhan pada Aturan Resmi Panitia (Guidebook & PPT TM Schematics NPC 2026)
- Berdasarkan `NPC Guidebook - Data Science REVISED.pdf` (Hal. 9-11) dan `PPT TM DatSci.pdf`:
  - Bobot penilaian babak penyisihan: **35% Skor Prediksi Kaggle + 65% Skor Laporan** (EDA 15%, Preprocessing & Feature Engineering 20%, Modeling 25%, Evaluasi & Validasi 30%, Penulisan 10%).
  - Tidak ada batasan panitia yang melarang eksplorasi fitur (`v3`) maupun komparasi model lanjutan selama: (1) murni memakai dataset resmi tanpa data eksternal, (2) bukan AutoML penuh, (3) menggunakan `SEED = 42` yang reprodusibel, (4) bebas *data leakage* dan *leaderboard probing*, serta (5) setiap langkah memiliki justifikasi ilmiah untuk juri.

## 2. Titik Acuan Saat Ini (Champion Tahap 2: `D1` pada Fitur `v2`)
- Closed-Set Macro-F1 Pooled OOF = **0.8766** (Bondol=0.9588, Cendrawasih=0.7308, Kutilang=0.9402; Worst SG=0.3750).
- Open-Set Simulasi LOSO Retrained: AUROC Mean = **0.9077** (Min = **0.8938**), Mean Sim-F1 (`q*=0.10`) = **0.7434**.
- Skor Public LB terverifikasi: **0.67993** (naik dari `0.64495` -> `0.67251` -> `0.67993`).

## 3. Hipotesis & Konfigurasi Tahap 3 yang Diuji (4-Fold `source_group` Terkunci, `SEED = 42`)
- **Jalur 1 (Optimasi Classifier & Detektor Open-Set di atas Fitur `v2` 384 dim):**
  - `M1_v2` (Ensemble Pohon & Kernel: `LGBM + XGBoost + SVC_RBF`): Menguji apakah penggabungan dua keluarga *gradient boosting* (`LGBM` + `XGBoost` dengan parameter ter-regularisasi tanpa tuning ke OOF) memperbaiki stabilitas batas keputusan kelas minoritas `Cendrawasih`.
  - `M2_v2` (Kalibrasi Skor Open-Set berbasis *Margin / Shannon Entropy* + `SVC_RBF` + `LGBM`): Menguji apakah informasi sebaran probabilitas penuh (bukan hanya `max_proba`, tetapi `max_proba - entropy_norm`) meningkatkan daya pisah *Unknown* (AUROC & Sim-F1).
- **Jalur 2 (Rekayasa Fitur Bioakustik `v3` — *Source-Invariant Foreground-Background Contrast & Temporal Modulation*):**
  - **Diagnosis Masalah pada `v2`:** Dua sumber rekaman (`660c17c0...` Cendrawasih, akurasi 37.5%; dan `347254a6...` Bondol Jawa, akurasi 43.9%) gagal karena statistik mentah PCEN (`mean`, `p90`, `p99`, `max`) masih terpengaruh oleh derau latar stasioner (*background noise floor*) spesifik lokasi dan tidak menangkap kecepatan modulasi kicauan (*trill/chirp rate*).
  - **Definisi Fitur `v3` (`v2` 384 dim + 192 dim Kontras & Modulasi Bioakustik = 576 dim):**
    1. `fg_bg_contrast` (64 dim): Selisih antara `event_spectrum` (top 15% frame aktif 1-9 kHz) dan `bg_spectrum` (rata-rata 50% frame paling tenang pada pita 1-9 kHz) -> menghilangkan derau latar stasioner perekam (*source-group invariant*).
    2. `quantile_contrast` (64 dim): `p95 - p50` per pita mel -> mengukur tinggi puncak vokal relatif terhadap lantai derau klip.
    3. `delta_modulation` (64 dim): Rata-rata nilai mutlak perubahan antar-frame $|\Delta \text{PCEN}|$ per pita -> menangkap kecepatan modulasi temporo-spektral kicauan burung.

## 4. Kriteria Penerimaan vs Champion `D1`
- Kandidat baru menggantikan `D1` hanya jika pada 4-fold CV terkunci (`SEED = 42`):
  1. Closed-Set Macro-F1 Pooled OOF >= **0.8766** dan Akurasi Sumber Terburuk >= **0.3750**,
  2. Open-Set Mean Simulasi F1 (LOSO Retrained) dan/atau AUROC meningkat secara bermakna dengan alasan fisik/matematis yang jelas.
- Semua hasil (termasuk yang kalah) dicatat di `logs/step_08c.md` untuk dimasukkan ke tabel eksperimen di Laporan Bab 3 & 4.
