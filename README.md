# Schematics NPC 2026 - Data Science Competition
## Open-Set Bioacoustic Bird Song Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey.svg)]()
[![Competition](https://img.shields.io/badge/Kaggle-Schematics%202026-orange.svg)](https://www.kaggle.com/)
[![License](https://img.shields.io/badge/License-Academic%20%2F%20Competition-green.svg)]()

Repositori ini berisi kode sumber, pipeline machine learning, eksperimen bioakustik, dan dokumen laporan ilmiah untuk kompetisi **Schematics National Programming Contest (NPC) 2026 — Cabang Data Science**, yang diselenggarakan oleh Institut Teknologi Sepuluh Nopember (ITS) Surabaya.

---

## 📌 Ringkasan Masalah & Tujuan

Tujuan utama proyek ini adalah mengidentifikasi suara burung secara akurat pada skenario **Open-Set Recognition**:
1. **Closed-Set (Data Latih / Train)**:
   - Terdiri dari 3 spesies burung:
     - **Bondol Jawa** (*Lonchura leucogastroides*) — 1.124 klip
     - **Kutilang** (*Pycnonotus aurigaster*) — 619 klip
     - **Cendrawasih** (*Paradisaea*) — 83 klip (minoritas tajam)
   - Total data latih: **1.826 klip audio** `.flac` (48 kHz, stereo, durasi 5–15 detik).
   - Terdapat 15 kelompok rekaman (*source_group*), di mana setiap grup hanya berisi satu spesies tertentu (menghadirkan tantangan *domain shift* dan bias perekam).

2. **Open-Set (Data Uji / Test)**:
   - Terdiri dari **814 klip audio**.
   - Mengandung spesies yang dikenal (*Bondol Jawa, Cendrawasih, Kutilang*) serta **spesies asing / baru** yang tidak ada di data training, yang wajib diklasifikasikan sebagai label **`Unknown`**.

3. **Metrik Evaluasi**:
   - **Macro-F1 Score** atas 4 kelas (`Bondol Jawa`, `Cendrawasih`, `Kutilang`, `Unknown`).
   - Skema validasi lokal: **4-Fold Group-Balanced Cross-Validation** (deterministik per `source_group` untuk mencegah kebocoran data).

---

## 💡 Metodologi & Arsitektur Solusi

```mermaid
flowchart TD
    A["Raw Audio (.flac)\n48 kHz Stereo"] --> B["Resampling ke 22.05 kHz Mono\n& Silence Trimming"]
    B --> C["Mel-Spectrogram (64 Pita)\nHop Size 256"]
    C --> D["PCEN (Per-Channel Energy Normalization)\nRobust Dynamic Gain Control"]
    D --> E["Feature Engineering (384 Dimensi)\n- Statistik Pita: Mean, Std, P90, P99, Max\n- Spektrum Frame Top 15% Energi (1-9 kHz)"]
    E --> F["StandardScaler + Balanced Classifier\n(Logistic Regression / Calibrated Ensemble)"]
    F --> G["Max-Softmax Probability Output"]
    G --> H{"P(max) < Threshold q* (0.15)?"}
    H -- Ya --> I["Label: Unknown"]
    H -- Tidak --> J["Label: Argmax Spesies Dikenal"]
```

### Komponen Utama:
- **Bioacoustic Normalization (PCEN)**: Mengatasi noise latar belakang hutan dan variasi mikrofon lapangan secara signifikan lebih stabil dibanding log-mel standar.
- **High-Energy Spectral Framing**: Menangkap pola vokal burung pada rentang frekuensi 1–9 kHz dengan mengisolasi 15% frame berenergi tertinggi.
- **Open-Set Rejection**: Ambang batas penolakan adaptif ($q^* = 0.15$) yang ditera melalui simulasi *Leave-One-Species-Out* (LOSO).

---

## 📂 Struktur Direktori

```text
Schematic_ITS/
│
├── .gitignore                             # Konfigurasi pengecualian file Git (audio, cache, environment)
├── .env.example                           # Contoh konfigurasi environment variables lokal
├── requirements.txt                       # Daftar dependensi pustaka Python
├── README.md                              # Dokumentasi resmi proyek
│
├── AGENT_CONTEXT.md                       # Spesifikasi aturan, metrik acuan, dan batasan eksperimen
├── AGENT_PROMPTS.md                       # Log instruksi prompt pengembangan
│
├── DatSci_NPC Masih Mikir_Notebook.ipynb  # Jupyter Notebook utama eksperimen lengkap
├── DatSci_NPC Masih Mikir_Laporan.pdf     # Laporan akhir ilmiah tim
├── submission.csv                         # Hasil prediksi final untuk data test
├── sample_submission.csv                  # Template format submission resmi
│
├── kaggle/                                # Direktori data kompetisi
│   ├── train/
│   │   ├── metadata.csv                   # Metadata file_id, audio_path, label, source_group
│   │   └── audio/                         # [Lokal] 1.826 file audio train (.flac) (~3.4 GB)
│   ├── test/
│   │   └── audio/                         # [Lokal] 814 file audio test (.flac) (~1.5 GB)
│   └── sample_submission.csv
│
├── src/                                   # Modul kode sumber & skrip otomatisasi
│   ├── run_stage3_experiments.py          # Pipeline eksperimen model
│   ├── run_step06_07_calibration.py       # Kalibrasi probabilitas & validasi silang
│   ├── eval_v3_clean_openset.py           # Evaluasi metrik open-set & ambang batas
│   ├── generate_report_figures.py         # Skrip pembuatan grafik visualisasi laporan
│   └── generate_pdf_report_revised.py     # Otomatisasi kompilasi laporan PDF
│
├── report/
│   └── images/                            # Gambar, grafik EDA, matriks konfusi, dan spektral
│
├── outputs/                               # Log evaluasi metrik, ringkasan per sumber, dan file prediksi
├── logs/                                  # Catatan riwayat tahapan eksperimen (step_00 s.d. step_08)
├── laporan_revisi/                        # Naskah laporan ilmiah per bab dalam format Markdown
├── template/                              # Template dokumen laporan (Docx, LaTeX IEEE, Typst)
└── siap_submit/                           # Arsip berkas submission final
```

> **Catatan**: Direktori `kaggle/**/audio/` berisi file audio berukuran total ~5 GB dan dikecualikan dari Git melalui `.gitignore`. Untuk menjalankan ulang ekstraksi fitur, letakkan file audio kompetisi pada folder tersebut.

---

## 🛠️ Panduan Instalasi & Lingkungan

### 1. Prasyarat Sistem
- **Sistem Operasi**: Windows 10/11 atau Linux (Ubuntu 20.04+)
- **Python**: Versi `>= 3.10` (Disarankan Python 3.10 atau 3.11)
- **Audio Codec**: Pustaka `libsndfile` / `soundfile`

### 2. Membuat Virtual Environment

Gunakan PowerShell (Windows) atau Terminal:
```powershell
# Buat virtual environment lokal
python -m venv .venv

# Aktivasi di Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Aktivasi di Linux/macOS
# source .venv/bin/activate
```

### 3. Instalasi Dependensi

Instal seluruh pustaka utama:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Jika ingin menjalankan skrip generator laporan dan visualisasi lengkap (`src/generate_*`):
```bash
pip install reportlab pypdf python-docx seaborn scipy
```

---

## 🚀 Cara Menjalankan Proyek

### A. Menjalankan Notebook Utama
1. Buka Jupyter Lab atau VS Code:
   ```bash
   jupyter lab
   ```
2. Buka notebook: `DatSci_NPC Masih Mikir_Notebook.ipynb` (atau `DatSci_NamaTim_Notebook.ipynb`).
3. Jalankan sel secara berurutan mulai dari sel import, EDA, ekstraksi fitur PCEN, 4-fold CV, kalibrasi ambang open-set, hingga sel pembuatan file submission.

### B. Menjalankan Skrip Ekstraksi & Eksperimen Mandiri
Jalankan modul dari folder `src/`:
```powershell
# Menjalankan evaluasi open-set
python src/eval_v3_clean_openset.py

# Menjalankan kalibrasi dan validasi silang
python src/run_step06_07_calibration.py

# Menghasilkan gambar visualisasi laporan ke report/images/
python src/generate_report_figures.py
```

---

## 🔒 Konfigurasi Keamanan

- **Tidak ada kredensial hardcoded**: Repositori ini tidak menyimpan API key, token Kaggle, password, atau secret pribadi.
- Jika menggunakan Kaggle CLI untuk mengunduh dataset, salin file template:
  ```powershell
  Copy-Item .env.example .env
  ```
  Isi kredensial di dalam file `.env`. File `.env` sudah otomatis dikecualikan oleh `.gitignore` sehingga aman dari komit Git.

---

## 🖥️ Panduan Menggunakan GitHub Desktop

Proyek ini telah dikonfigurasi agar dapat langsung dibuka menggunakan **GitHub Desktop**:

1. Buka aplikasi **GitHub Desktop** pada Windows.
2. Pilih menu **File** -> **Add Local Repository...** (atau tekan shortcut `Ctrl + O`).
3. Klik tombol **Choose...** dan arahkan ke folder ini:
   ```text
   c:\Users\ACER\OneDrive\BahrurRizqi\Schematic_ITS
   ```
4. Klik **Add Repository**.
5. GitHub Desktop akan mendeteksi seluruh perubahan dan file yang siap di-commit. File audio besar (`.flac`), cache `__pycache__`, dan file sementara otomatis diabaikan berkat file `.gitignore`.
6. Tulis pesan ringkas pada kotak commit (misalnya: `feat: initial repository setup with docs and gitignore`) lalu klik **Commit to main**.
7. Hubungkan ke GitHub akun Anda dengan menekan tombol **Publish repository** jika ingin mengunggah ke GitHub pribadi/tim.

---

## 👥 Tim Pengembang

- **Nama Tim**: NPC Masih Mikir
- **Kompetisi**: Schematics NPC 2026 Data Science
- **Afiliasi**: Institut Teknologi Sepuluh Nopember (ITS)
- **Tahun**: 2026
