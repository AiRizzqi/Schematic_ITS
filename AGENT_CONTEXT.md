# AGENT_CONTEXT.md (baca dulu di setiap langkah, jangan diubah oleh agen)

## Lomba
- Schematics NPC 2026 Data Science, babak penyisihan di Kaggle (slug: `schematics-2026`).
- Tugas: klasifikasi suara burung **open-set**. Kelas di train: Bondol Jawa, Cendrawasih, Kutilang. Kelas `Unknown` hanya ada di test (spesies yang tidak ada di train).
- Metrik: **Macro F1 atas 4 kelas** (Bondol Jawa, Cendrawasih, Kutilang, Unknown). Public LB ≈30% test, private ≈70% test (private menentukan).
- Format submission: CSV `file_id,label`. Tiap `file_id` dari `sample_submission.csv` muncul tepat sekali; `label` harus persis salah satu dari 4 kelas (huruf besar-kecil dan spasi dijaga).
- `sample_submission.csv` berisi placeholder `NA` di kolom label: baca dengan `keep_default_na=False`.
- Maksimal 5 submission/hari. **Agen tidak pernah submit ke Kaggle. Manusia yang submit.**

## Lingkungan (ISI SEKALI SEBELUM MULAI)
- ENV: `lokal`
- ROOT_DATA: `kaggle`
- Python ≥3.10. Pustaka yang boleh: numpy, pandas, scikit-learn, librosa, soundfile, joblib, tqdm, lightgbm, matplotlib.

## Data
- `<ROOT>/train/audio/*.flac`, `<ROOT>/train/metadata.csv` (kolom: file_id, audio_path, label, source_group), `<ROOT>/test/audio/*.flac`, `<ROOT>/sample_submission.csv`.
- Train 1826 klip: Bondol Jawa 1124, Kutilang 619, Cendrawasih 83. Test 814 klip.
- Semua audio 48 kHz, stereo, PCM_24, durasi 5-15 detik (train dan test serupa).
- 15 `source_group` di train; **tiap grup hanya berisi satu spesies** (Bondol 7 grup, Cendrawasih 4, Kutilang 4). `source_group` tidak ada di test dan tidak boleh dipakai sebagai fitur.

## Aturan keras (melanggar = risiko diskualifikasi atau hasil tidak valid)
1. **Dilarang data eksternal.** Jangan mengunduh model pretrained, bobot, atau dataset apa pun (termasuk lewat pip, torch hub, Hugging Face, URL) tanpa izin tertulis dari manusia.
2. **Dilarang AutoML penuh** (AutoGluon, TPOT, PyCaret, auto-sklearn, FLAML, dsb.). Setiap keputusan harus bisa dijelaskan ke juri.
3. **Seed = 42** di semua tempat. Fold terkunci (lihat bawah). Notebook harus bisa jalan dari nol dengan hasil yang sama.
4. **Jangan menyetel apa pun berdasarkan public leaderboard.** Jangan pernah fit/latih apa pun (scaler, ambang, model) pada data test.
5. **Anti-leakage:** semua fit hanya pada data training tiap fold; augmentasi hanya di dalam fold training; semua potongan/jendela dari satu klip harus ikut fold klip itu.
6. Jangan mencetak tabel besar atau data mentah; cetak ringkasan saja (maks. 40 baris per sel). Jangan mengirim file audio atau data ke layanan luar.
7. Jangan menghapus atau menimpa file di luar folder kerja. Jangan mengubah `folds.csv`, notebook acuan, atau file ini kecuali diminta.
8. Jika hasil tidak cocok dengan angka acuan: **BERHENTI dan laporkan.** Jangan "memperbaiki" sendiri dengan mengubah metode.

## Keputusan terkunci
- **Validasi:** 4-fold group-balanced per `source_group` (deterministik, tanpa acak). Crosstab fold x label (Bondol/Cendrawasih/Kutilang):
  fold0 = 336/3/132, fold1 = 290/16/143, fold2 = 258/29/166, fold3 = 240/35/178.
  Metrik utama: macro-F1 pooled OOF (3 kelas) + F1 per kelas + akurasi per sumber. Skor per fold **tidak** dipakai (kelasnya timpang).
- **Fitur final v2 (384 dim):** mel 64 pita, SR 22050, hop 256 -> PCEN -> mean, std, p90, p99, max per pita + spektrum rata-rata frame dengan energi pita 1-9 kHz tertinggi (top 15%).
- **Model:** `StandardScaler` + `LogisticRegression(C=1, class_weight="balanced", max_iter=3000)` dalam satu pipeline.
- **Aturan Unknown:** prediksi `Unknown` jika max-softmax < kuantil `q` dari max-softmax OOF (sumber baru). `q` dipilih lewat simulasi leave-one-species-out dengan share Unknown 10/20/30%. `q* = 0.15`.
- Notebook acuan: `DatSci_NamaTim_Notebook.ipynb` (jangan diubah di luar langkah yang diminta).

## Angka acuan (terverifikasi di Kaggle; toleransi ±0.005 kecuali dinyatakan lain)
- v1 macro-F1 0.831. **v2 macro-F1 0.870** (F1 Bondol/Cendrawasih/Kutilang = 0.962/0.697/0.951; akurasi sumber terburuk 0.312, median 0.984).
- Ablasi: stat PCEN saja 0.850; frame-kejadian saja 0.576.
- AUROC softmax (simulasi Unknown): v1 0.733, v2 0.843.
- Simulasi q=0.15 (share 10/20/30%): 0.661 / 0.690 / 0.693. `q* = 0.15`, ambang ≈ 0.984, ±299 dari 814 file test diprediksi Unknown.

## Eksperimen yang sudah dihitung
Redesign fold, v1, v2, ablasi (2). **Batas tambahan: maksimal 2 eksperimen lagi** (perbandingan classifier; windowing). Jangan menambah eksperimen lain tanpa izin.

## Kriteria keputusan (ditetapkan sebelum melihat hasil)
Fitur/model baru menggantikan yang ada hanya jika **macro-F1 pooled naik ≥ 0.02, akurasi sumber terburuk tidak turun, dan AUROC softmax tidak turun**. Selain itu pertahankan yang ada. Laporkan semua hasil, termasuk yang kalah.

## Berkas yang dikumpulkan (nama persis)
`DatSci_NamaTim_Notebook.ipynb`, `DatSci_NamaTim_Laporan.pdf` (≤15 halaman di luar lampiran, ≤10 MB, Bahasa Indonesia, 6 bagian: Pendahuluan, EDA, Preprocessing & Feature Engineering, Modeling, Evaluasi & Validasi, Kesimpulan), `submission.csv`, opsional `DatSci_NamaTim_Pendukung.zip`.

## Gaya kerja
- Kerjakan **hanya langkah yang diminta**. Jangan membaca ulang seluruh repo; jangan mengulang isi file ini.
- Ubah file seminimal mungkin (diff kecil), jangan menulis ulang file utuh.
- Di akhir setiap langkah tulis `logs/step_XX.md` (≤25 baris): apa yang dikerjakan, file yang dihasilkan, angka kunci, anomali/peringatan. Semua angka di laporan harus bisa ditelusuri ke `logs/` atau `outputs/`.
- Jika ENV = `kaggle-saja`: agen menyiapkan/mengedit kode, **manusia** yang menjalankan di Kaggle dan menempel hasilnya ke `logs/step_XX_hasil.md`; agen lalu menulis `logs/step_XX.md` dari file itu.
