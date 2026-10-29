# DAFTAR CATATAN DAN SISA PEMERIKSAAN ([PERIKSA])
Dokumen ini mengumpulkan seluruh catatan pemeriksaan metodologis dan batasan verifikasi yang sebelumnya ditandai `[PERIKSA]` di draf bagian 1 sampai bagian 6, beserta alasan teknis dan statusnya.

---

### 1. Komposisi Kelas pada Himpunan Data Uji
- **Asal Bagian:** Bagian I (Pendahuluan) & Bagian V (Keterbatasan)
- **Teks Catatan:** `[PERIKSA: Komposisi Kelas Test Set]` Proporsi sebenarnya dari ketiga kelas dikenal (Bondol Jawa, Cendrawasih, Kutilang) dan kelas Unknown pada 814 rekaman uji tidak dipublikasikan oleh panitia; penilaian akhir sepenuhnya ditentukan pada Private Leaderboard.
- **Alasan Teknis:** Dataset uji bersifat *blind test*. Peserta hanya mengetahui jumlah total 814 berkas `.flac` dan nama berkasnya di `sample_submission.csv`. Distribusi sebenarnya baru diketahui panitia saat kompetisi berakhir.

---

### 2. Penelusuran Asal-Usul Berkas Visualisasi Gambar Grafis
- **Asal Bagian:** Bagian II (Eksplorasi Data)
- **Teks Catatan:** `[PERIKSA: Pembuatan Gambar Grafis EDA]` Visualisasi Gambar 1 (`report/images/fig1_eda_distribution.png`) dibuat dari data `outputs/folds.csv` melalui skrip pendukung `src/generate_report_figures.py` (baris 40–103), bukan di-render langsung di dalam notebook.
- **Alasan Teknis:** Notebook final berfokus pada eksekusi komputasi deterministik (ekstraksi fitur, CV, simulasi LOSO, dan pembuatan submission) untuk menjaga efisiensi memori di platform Kaggle. Gambar visualisasi beresolusi tinggi (300 DPI) untuk naskah laporan IEEE di-generate menggunakan skrip pembantu Python berbasis data keluaran `outputs/folds.csv`.

---

### 3. Ketiadaan Metadata `source_group` pada Data Uji
- **Asal Bagian:** Bagian II (Eksplorasi Data)
- **Teks Catatan:** `[PERIKSA: Metadata Uji]` Kolom penanda kelompok sumber (`source_group`) tidak tersedia pada data uji (814 klip), sehingga evaluasi ketahanan lintas kelompok sumber pada tahap inferensi hanya dapat diverifikasi melalui stabilitas kuantil OOF dan prediksi agregat.
- **Alasan Teknis:** `source_group` adalah informasi metadata sesi perekaman yang hanya disediakan pada data latih untuk perancangan validasi anti-kebocoran latar belakang.

---

### 4. Dampak Skala Amplitudo Masukan Sinyal pada PCEN Librosa
- **Asal Bagian:** Bagian III (Preprocessing & Rekayasa Fitur)
- **Teks Catatan:** `[PERIKSA: Dampak Skala Amplitudo PCEN]` Pustaka `librosa.pcen` secara teoritis dan dalam literatur bioakustik diasumsikan menerima sinyal audio pada skala integer (orde ribuan seperti 16-bit atau 32-bit), sementara pemanggilan bawaan `librosa.load` menormalkan gelombang ke skala riil $[-1,0, +1,0]$. Parameter bawaan PCEN (`gain=0.98, bias=2.0, power=0.5, eps=1e-6`) diterapkan langsung pada sinyal berskala $[-1, 1]$ tanpa pengali skala amplitudo; pengaruh matematis dari interaksi ini tidak diablasi secara terpisah.
- **Alasan Teknis:** Pipeline fitur mempertahankan implementasi awal `extract_features_v2` yang menghasilkan baseline terverifikasi. Pengubahan skala input audio berisiko mengubah distribusi representasi fitur di tengah kompetisi.

---

### 5. Sifat Kisi Diskret Filter Frekuensi Mel pada Spektrum Kejadian
- **Asal Bagian:** Bagian III (Preprocessing & Rekayasa Fitur)
- **Teks Catatan:** `[PERIKSA: Perkiraan Kisi Frekuensi Mel]` Pemilihan batas frekuensi vokal 1.000–9.000 Hz merupakan perkiraan bin diskret terdekat pada 64 kanal filter Mel (`librosa.mel_frequencies`), bukan filter lolos-pita analog ideal dengan pemotongan tajam.
- **Alasan Teknis:** Skala Mel membagi frekuensi secara logaritmik di atas 1 kHz. Indeks pita yang memenuhi rentang $[1000, 9000]$ Hz merupakan pita-pita diskret Mel terdekat yang mencakup mayoritas energi vokal burung.

---

### 6. Penetapan Bobot Fusi Konsensus Simetris (0,5 + 0,5)
- **Asal Bagian:** Bagian IV (Pemodelan) & Bagian VI (Kesimpulan)
- **Teks Catatan:** `[PERIKSA: Bobot Skor Konsensus Simetris]` Nilai bobot fusi rata-rata $0,5 \cdot \mathbf{p}_{\text{LGBM}} + 0,5 \cdot \mathbf{p}_{\text{SVC}}$ pada konfigurasi C3 dan D1_Consensus ditetapkan secara apriori tanpa eksperimen pencarian bobot kontinu (*grid search* bobot tidak dilakukan demi mematuhi kuota eksperimen preregistrasi).
- **Alasan Teknis:** Aturan ketat preregistrasi (`logs/step_06_07_prereg.md` Bab 3) mengunci pembobotan simetris tetap untuk mencegah *overfitting* bobot pada himpunan OOF data latih.

---

### 7. Status Hipotesis Penurunan Skor Public Leaderboard pada v3_512
- **Asal Bagian:** Bagian IV (Pemodelan)
- **Teks Catatan:** `[PERIKSA: Eksperimen Isolasi Penurunan v3_512]` Penurunan skor Kaggle Public Leaderboard pada fitur v3_512 (0,64067) belum dibuktikan melalui eksperimen isolasi komponen (misalnya menguji kontras energi terpisah dari modulasi delta), sehingga statusnya merupakan dugaan ilmiah berbasis pengamatan empiris.
- **Alasan Teknis:** Eksperimen v3_512 langsung ditolak demi mematuhi batasan jumlah eksperimen dan komitmen awal untuk tidak menambah dimensi fitur tanpa bukti keunggulan yang konsisten di data uji.

---

### 8. Estimasi Proporsi Evaluasi Public vs Private Leaderboard di Kaggle
- **Asal Bagian:** Bagian V (Keterbatasan)
- **Teks Catatan:** `[PERIKSA: Proporsi Test Set Kaggle]` Proporsi pembagian 30% Public Leaderboard (~244 klip) dan 70% Private Leaderboard (~570 klip) merupakan estimasi konvensi platform Kaggle standar; persentase resmi tidak dipublikasikan secara eksplisit dalam Guidebook panitia.
- **Alasan Teknis:** Panitia Schematics NPC 2026 hanya mengumumkan bahwa Public Leaderboard menentukan posisi sementara dan Private Leaderboard menentukan peringkat akhir.

---

### 9. Sinkronisasi Berkas Fisik `submission.csv` di Root Workspace
- **Asal Bagian:** Bagian V (Evaluasi)
- **Teks Catatan:** `[PERIKSA: Berkas Fisik submission.csv di Root]` Naskah laporan dan keluaran notebook 100% konsisten dengan berkas `outputs/submission_D1_consensus.csv` (SHA-256: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`, 351 Unknown). Namun, berkas fisik `submission.csv` di root workspace saat ini masih memuat keluaran model lama C1 (`b6150aa1...`, 297 Unknown) akibat proses backup/pengujian terdahulu.
- **Alasan Teknis:** Sesuai batasan keras instruksi pengguna ("Jangan mengubah notebook, outputs/, atau submission"), agen tidak memodifikasi berkas `submission.csv` di root sebelum konfirmasi eksplisit dari pengguna.

---

### 10. Karakteristik Derau Non-Biologis pada Kelas Unknown
- **Asal Bagian:** Bagian VI (Kesimpulan)
- **Teks Catatan:** `[PERIKSA: Keberadaan Derau Non-Biologis]` Potensi kehadiran derau antropogenik murni (misalnya suara kendaraan atau peralatan mekanis) pada kelas Unknown di data uji belum dianalisis secara terpisah dari derau alamiah hutan.
- **Alasan Teknis:** Data latih hanya memuat rekaman kicauan tiga spesies burung di habitat alami.
