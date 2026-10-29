# TABEL CEK KONSISTENSI ANGKA LINTAS BAGIAN
Pemeriksaan dilakukan terhadap seluruh angka kunci yang muncul di Bagian I sampai Bagian VI pada naskah laporan revisi.

| Variabel / Titik Data | Nilai Acuan (outputs / Notebook) | Bagian I (Pendahuluan) | Bagian II (EDA & Validasi) | Bagian III (Preprocessing) | Bagian IV (Modeling) | Bagian V (Evaluasi) | Bagian VI (Kesimpulan) | Status Konsistensi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Total Sampel Latih** | 1.826 | 1.826 | 1.826 | 1.826 | 1.826 | 1.826 | 1.826 | **Konsisten 100%** |
| **Total Sampel Uji** | 814 | 814 | 814 | 814 | 814 | 814 | 814 | **Konsisten 100%** |
| **Sampel Bondol Jawa** | 1.124 (61,56%) | 1.124 (61,56%) | 1.124 (61,56%) | — | — | 1.124 (61,56%) | — | **Konsisten 100%** |
| **Sampel Kutilang** | 619 (33,90%) | 619 (33,90%) | 619 (33,90%) | — | — | 619 (33,90%) | — | **Konsisten 100%** |
| **Sampel Cendrawasih** | 83 (4,55%) | 83 (4,55%) | 83 (4,55%) | — | — | 83 (4,55%) | 83 (4,55%) | **Konsisten 100%** |
| **Jumlah source_group** | 15 (0 campuran) | 15 (0 campuran) | 15 (0 campuran) | — | — | 15 (0 campuran) | 15 (0 campuran) | **Konsisten 100%** |
| **Grup Cendrawasih** | 4 kelompok | 4 kelompok | 4 kelompok | — | — | 4 kelompok | 4 kelompok | **Konsisten 100%** |
| **MD5 Hash folds.csv** | `4fbbbd8a...` | — | `4fbbbd8a...` | — | `4fbbbd8a...` | — | — | **Konsisten 100%** |
| **Laju Sampel ($sr$)** | 22.050 Hz | 22.050 Hz | 22.050 Hz | 22.050 Hz | — | — | 22.050 Hz | **Konsisten 100%** |
| **Dimensi Fitur Final** | 384 (320 + 64) | 384 | — | 384 (320 + 64) | 384 | 384 | 384 | **Konsisten 100%** |
| **Ablasi F1 Cendra** | 0,6215 $\to$ 0,6474 (+2,59%) | — | — | 0,6215 $\to$ 0,6474 (+2,59%) | — | — | 0,6215 $\to$ 0,6474 (+2,59%) | **Konsisten 100%** |
| **Ablasi Kejadian Saja** | 0,6795 Macro-F1 | — | — | 0,6795 | — | — | 0,6795 | **Konsisten 100%** |
| **OOF Macro-F1 Baseline** | 0,8508 (float64) / 0,8484 (float32) | — | — | 0,8484\* / 0,8508 | 0,8508 | 0,8508 | — | **Konsisten (tercatat)** |
| **Closed Macro-F1 D1_Cons** | 0,8766 | 0,8766 | — | — | 0,8766 | 0,8766 | 0,8766 | **Konsisten 100%** |
| **F1 Bondol D1_Cons** | 0,9588 | — | — | — | 0,9588 | 0,9588 | — | **Konsisten 100%** |
| **F1 Cendra D1_Cons** | 0,7308 | — | — | — | 0,7308 | 0,7308 | — | **Konsisten 100%** |
| **F1 Kutilang D1_Cons** | 0,9402 | — | — | — | 0,9402 | 0,9402 | — | **Konsisten 100%** |
| **Kuantil Optimal ($q^*$)** | 0,10 | 0,10 | — | — | 0,10 | 0,10 | 0,10 | **Konsisten 100%** |
| **Ambang Penolakan ($\tau$)** | 0,9076 | 0,9076 | — | — | 0,9076 | 0,9076 | 0,9076 | **Konsisten 100%** |
| **Batas Skor Analitis** | $\le 0,75$ | — | — | — | $\le 0,75$ | $\le 0,75$ | $\le 0,75$ | **Konsisten 100%** |
| **Jumlah Prediksi Unknown**| 351 (43,12%) | — | — | — | — | 351 (43,12%) | 351 (43,12%) | **Konsisten 100%** |
| **Unknown per Fold Model** | [364, 359, 312, 360] | — | — | — | — | [364, 359, 312, 360] | — | **Konsisten 100%** |
| **Prediksi Bondol Test** | 230 (28,26%) | — | — | — | — | 230 (28,26%) | — | **Konsisten 100%** |
| **Prediksi Kutilang Test** | 182 (22,36%) | — | — | — | — | 182 (22,36%) | — | **Konsisten 100%** |
| **Prediksi Cendra Test** | 51 (6,27%) | — | — | — | — | 51 (6,27%) | — | **Konsisten 100%** |
| **Klip Uji Berubah (D1 vs Cons)** | 5 dari 814 (99,39% identik) | — | — | — | — | 5 dari 814 (809 identik) | — | **Konsisten 100%** |
| **Uji Perturbasi $10^{-7}$** | 809 / 814 stabil (5 bergeser) | — | — | — | — | 809 / 814 stabil (5 bergeser) | — | **Konsisten 100%** |
| **Kaggle Public LB** | 0,68053 | 0,68053 | — | — | 0,68053 | 0,68053 | 0,68053 | **Konsisten 100%** |
| **SHA-256 Submission** | `abe68d04...` | — | — | — | — | `abe68d04...` | — | **Konsisten 100%** |

**Kesimpulan Evaluasi Konsistensi:**
Seluruh 29 titik data dan angka utama konsisten 100% di semua bagian laporan. Tidak ditemukan pertentangan angka antar-bagian.
