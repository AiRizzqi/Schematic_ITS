# Prompt Langkah demi Langkah untuk Agen (Antigravity)

## Cara pakai
1. Taruh `AGENT_CONTEXT.md` dan `DatSci_NamaTim_Notebook.ipynb` di root workspace. Isi bagian **Lingkungan** di `AGENT_CONTEXT.md` (ENV dan ROOT_DATA).
2. **Satu langkah = satu percakapan agen baru.** Tempel hanya prompt langkah itu. Konteks sudah ada di file, jadi tidak diulang (hemat token).
3. Setelah langkah selesai, buka `logs/step_XX.md` dan cocokkan dengan "Angka acuan" **sebelum** lanjut. Kamu tidak perlu menempelkan output ke agen lagi: hasil sudah ada di file.
4. Mode yang disarankan per langkah tertulis di tiap prompt (Fast = langkah mekanis; Planning = langkah yang butuh rencana).
5. Kalau ENV = `kaggle-saja`: ganti kata "jalankan" dengan "siapkan kode, lalu tunggu aku menjalankannya di Kaggle dan menempel hasil ke logs/step_XX_hasil.md".

---

## LANGKAH 0: Setup  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 0 (setup, belum ada analisis):
1. Buat folder src/, logs/, outputs/. Notebook acuan tetap di tempatnya, jangan diubah.
2. Verifikasi data di ROOT_DATA: ada train/metadata.csv, sample_submission.csv, 1826 file di train/audio, 814 file di test/audio. Jangan membuka atau memutar isi audio.
3. Buat requirements.txt hanya dari pustaka yang dipakai notebook acuan. Jangan menginstal apa pun.
4. Tulis logs/step_00.md (<=15 baris). Berhenti.
```

## LANGKAH 1: Fold terkunci  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 1.
Jalankan sel setup + fold dari notebook acuan. Cetak: jumlah per kelas, jumlah grup, jumlah grup dengan >1 spesies, dan crosstab fold x label.
Kriteria lulus: crosstab IDENTIK dengan yang terkunci di konteks. Jika tidak, BERHENTI dan laporkan selisihnya; jangan mengubah algoritma fold.
Simpan outputs/folds.csv. Tulis logs/step_01.md.
```

## LANGKAH 2: Fitur v2  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 2.
Jalankan ekstraksi fitur v2 dari notebook acuan; cache ke outputs/feats2_train.npy dan outputs/feats2_test.npy.
Kriteria lulus: shape (1826,384) dan (814,384); tanpa NaN/inf; deterministik (hitung ulang 20 file acak dengan seed 42 dan bandingkan dengan cache: selisih maks < 1e-5).
Catat waktu total. Jangan mengubah fungsi fitur. Tulis logs/step_02.md.
```

## LANGKAH 3: Validasi baseline  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 3.
Jalankan sel validasi (fitur v2 + LogisticRegression, fold terkunci).
Kriteria lulus: macro-F1 pooled 0.870 (+-0.005); F1 per kelas 0.962/0.697/0.951 (+-0.01); akurasi sumber terburuk sekitar 0.312.
Simpan outputs/oof_v2.npy dan outputs/akurasi_per_sumber.csv.
Jika tidak cocok: BERHENTI, laporkan versi numpy/scikit-learn/librosa/soundfile, jangan ubah metode.
Tulis logs/step_03.md.
```

## LANGKAH 4: Aturan Unknown  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 4.
Jalankan sel simulasi Unknown (leave-one-species-out, share 10/20/30%).
Kriteria lulus: q* = 0.15 dan rata-rata macro-F1 pada q=0.15 sekitar 0.661/0.690/0.693 (+-0.005).
Simpan outputs/sim_unknown.csv. Tulis logs/step_04.md.
```

## LANGKAH 5: Submission  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 5.
Jalankan sel model akhir dan tulis outputs/submission.csv.
Validasi: 814 baris; file_id unik dan urutannya sama dengan sample_submission.csv; semua label termasuk 4 kelas yang sah; tidak ada NaN.
Angka acuan: ambang sekitar 0.984; jumlah Unknown sekitar 299 (+-5).
JANGAN submit ke Kaggle. Tulis logs/step_05.md.
```

> **Uji kepercayaan:** kalau Langkah 1-5 semuanya lulus **di percobaan pertama** tanpa agen "memperbaiki" apa pun sendiri, kamu boleh menaikkan otonomi (lihat catatan mode). Kalau ada yang gagal, tetap di mode dengan review.

---

## LANGKAH 6: Eksperimen tambahan 1, perbandingan classifier  (Planning)
```
Baca AGENT_CONTEXT.md. LANGKAH 6 = eksperimen tambahan #1 dari maksimal 2.
Tulis RENCANA dulu (<=15 baris) dan tunggu persetujuanku sebelum coding.
Bandingkan pada fitur v2 dan fold terkunci (seed 42, TANPA tuning tambahan, TANPA AutoML):
- LogisticRegression (acuan)
- SVC(C=3, kernel="rbf", gamma="scale", class_weight="balanced", probability=True)
- LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced")
Keluaran: tabel model x (macro-F1 pooled, F1 Cendrawasih, akurasi sumber terburuk/median, AUROC softmax simulasi leave-one-species-out).
Terapkan "Kriteria keputusan" di konteks. JANGAN mengganti model di pipeline final; cukup usulkan. Tulis logs/step_06.md.
```

## LANGKAH 7: Eksperimen tambahan 2 (terakhir), windowing  (Planning)
```
Baca AGENT_CONTEXT.md. LANGKAH 7 = eksperimen tambahan #2 (terakhir).
Tulis RENCANA dulu (<=15 baris) dan tunggu persetujuanku.
Ide: potong tiap klip menjadi jendela 4 detik dengan hop 2 detik (klip <4 detik: pad), hitung fitur v2 per jendela, latih pada jendela, prediksi klip = rata-rata log-probabilitas jendela.
ATURAN ANTI-LEAKAGE: semua jendela dari satu klip memakai fold klip itu; evaluasi di tingkat KLIP, bukan jendela; scaler hanya di-fit pada data training tiap fold.
Keluaran dan kriteria keputusan sama seperti Langkah 6. Jangan mengubah pipeline final. Tulis logs/step_07.md.
```

## LANGKAH 8: Konsolidasi notebook final  (Planning)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 8.
Susun SATU notebook final sesuai pipeline terkunci (plus eksperimen yang diterima menurut kriteria, jika ada).
Jalankan dari nol 2 kali (restart kernel, hapus cache); bandingkan MD5 submission.csv dan nilai kunci antar-run. Kriteria lulus: identik.
Beri nama DatSci_[NAMA TIM]_Notebook.ipynb. Pastikan tidak ada path pribadi, token, atau rahasia di notebook, dan tidak ada output besar.
Tulis logs/step_08.md.
```

---

## LANGKAH 9: Laporan, bagian 1 (Pendahuluan, EDA)  (Planning)
```
Baca AGENT_CONTEXT.md. Tulis draf Bahasa Indonesia untuk bagian Pendahuluan (~0.75 halaman) dan EDA (~1.5 halaman).
Sumber angka HANYA logs/step_*.md dan outputs/*. Jika angka tidak ada, tulis [BELUM ADA]; jangan mengarang.
Sertakan: pemahaman masalah open-set dan metrik; ketidakseimbangan kelas; struktur source_group (15 grup, tiap grup satu spesies); kesamaan teknis audio train-test; spektrogram contoh (buat gambar dari outputs, simpan outputs/fig_*.png); dampak tiap temuan ke keputusan berikutnya.
Sebutkan penggunaan AI sebagai alat bantu pada metodologi. Simpan ke report/bagian_1.md.
```

## LANGKAH 10: Laporan, bagian 2 (Preprocessing & FE, Modeling)  (Planning)
```
Baca AGENT_CONTEXT.md. Tulis draf bagian Preprocessing & Feature Engineering (~2 halaman) dan Modeling (~1.75 halaman).
Sumber angka HANYA logs/ dan outputs/ ([BELUM ADA] jika tidak ada).
Sertakan: alasan PCEN dan pooling frame kejadian (hipotesis awal dan bukti), perbandingan v1/v2, ablasi dengan batasan klaimnya (v2 mengubah beberapa hal sekaligus), pencegahan leakage, hasil perbandingan classifier dan windowing (termasuk yang kalah), daftar lengkap eksperimen yang dicoba.
Simpan ke report/bagian_2.md.
```

## LANGKAH 11: Laporan, bagian 3 (Evaluasi & Validasi, Kesimpulan)  (Planning)
```
Baca AGENT_CONTEXT.md. Tulis draf bagian Evaluasi & Validasi (~3 halaman) dan Kesimpulan (~0.75 halaman).
Sumber angka HANYA logs/ dan outputs/ ([BELUM ADA] jika tidak ada).
Sertakan: alasan skema group CV 4 fold dan kenapa skor per fold tidak dipakai; tabel F1 per kelas; akurasi per sumber dan analisis kesalahan (sumber yang gagal); simulasi Unknown (tabel q x share) dan alasan memilih q*; uji ketahanan.
KETERBATASAN yang wajib ditulis jujur: hanya 15 sumber (Cendrawasih hanya 4 sumber, 83 klip); proporsi Unknown di test tidak diketahui; simulasi Unknown hanya 2 kelas dikenal; ambang dihitung dari OOF sedangkan model akhir dilatih pada seluruh train; AUROC Unknown masih moderat.
JANGAN mengklaim proporsi Unknown di test dan jangan memakai skor public LB sebagai bukti. Simpan ke report/bagian_3.md.
```

## LANGKAH 12: QC akhir  (Fast)
```
Baca AGENT_CONTEXT.md. Kerjakan HANYA LANGKAH 12 (tanpa mengubah isi analisis).
Periksa dan laporkan sebagai checklist lulus/gagal:
- nama berkas persis sesuai format; ukuran laporan <=10 MB; jumlah halaman <=10 di luar lampiran;
- submission.csv: baris, file_id unik, label sah;
- notebook jalan dari nol dan menghasilkan submission.csv yang sama (MD5);
- tidak ada data eksternal atau model pretrained yang dipakai (periksa import dan unduhan di notebook);
- tidak ada token atau rahasia di notebook.
Tulis logs/step_12.md. Jangan memperbaiki apa pun sendiri; laporkan saja.
```

---

## Catatan mode
- **Planning** untuk langkah yang butuh rencana dan keputusan (6, 7, 8, laporan); **Fast** untuk langkah mekanis (0-5, 12).
- Mulai dengan preset yang menyeimbangkan otonomi dan kontrol (terminal: Auto, review: Agent Decides). Setelah "Uji kepercayaan" lolos, naikkan terminal ke Turbo hanya untuk langkah mekanis, **dengan Deny list**: `rm`, `curl`, `wget`, `pip install`, `git push`, `kaggle competitions submit`.
- Untuk langkah 6-11 pertahankan review (jangan "Always Proceed"): keputusan di sana yang menentukan nilai dan harus kalian pahami.
