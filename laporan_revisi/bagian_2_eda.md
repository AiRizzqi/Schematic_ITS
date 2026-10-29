# BAGIAN II: EKSPLORASI DATA DAN STRATEGI VALIDASI

Bagian ini menyajikan temuan eksplorasi data (*Exploratory Data Analysis*) pada 1.826 rekaman audio latih dan 814 rekaman uji, justifikasi fisis penurunan laju sampel ke 22,05 kHz, analisis struktur kelompok sumber rekaman, serta perancangan skema validasi silang deterministik *4-Fold Group-Balanced Split*.

---

## A. Karakteristik Audio Mentah dan Justifikasi Resampling ke 22,05 kHz

Dataset kompetisi Schematics NPC Data Science 2026 menyediakan berkas audio dalam format `.flac` dengan laju pencuplikan bawaan 48.000 Hz (48 kHz), stereo dua kanal, kedalaman 24-bit PCM, dan durasi berkisar antara 5 hingga 15 detik. Karakteristik durasi dan format ini serupa antara himpunan data latih dan data uji.

Berdasarkan pemeriksaan sifat fisik bioakustik suara burung pengicau target (*Passeriformes*), kami memutuskan untuk melakukan pra-pemrosesan awal berupa konversi ke kanal tunggal (*mono = True*) dan penurunan laju sampel (*downsampling*) menjadi **22.050 Hz (22,05 kHz)**. Keputusan ini didasari oleh tiga pertimbangan utama:

1. **Kesesuaian Rentang Frekuensi Bioakustik:** Energi vokal kicauan burung target (*Bondol Jawa*, *Kutilang*, dan *Cendrawasih*) secara dominan terkonsentrasi pada rentang frekuensi 1.000 Hz hingga 9.000 Hz (1–9 kHz). Berdasarkan teorema pencuplikan Nyquist, laju sampel 22.050 Hz menetapkan frekuensi batas tertinggi pada:
   $$f_{\text{Nyquist}} = \frac{sr}{2} = 11.025\text{ Hz}$$
   Frekuensi batas 11.025 Hz ini sudah sepenuhnya mencakup pita vokal utama beserta harmonik atas kicauan burung tanpa ada risiko distorsi lipatan frekuensi (*aliasing*). Frekuensi di atas 11 kHz pada rekaman lapangan umumnya hanya memuat derau termal mikrofon atau desis dedaunan yang tidak informatif bagi pengenalan spesies.
2. **Efisiensi Beban Komputasi:** Menurunkan laju sampel dari 48 kHz ke 22,05 kHz memangkas panjang sekuens waktu sinyal sebesar lebih dari 54%. Reduksi ini secara langsung mempercepat kalkulasi Short-Time Fourier Transform (STFT) dan pemrosesan matriks PCEN, memungkinkan ekstraksi seluruh 2.640 berkas latih dan uji tuntas dalam waktu 62,31 detik.
3. **Penyatuan Kanal Stereo ke Mono:** Perbedaan orientasi mikrofon atau jarak relatif burung ke perekam stereo pasif menghasilkan variasi amplitudo antarkanal yang tidak konsisten lintas sesi perekaman. Merata-ratakan kedua kanal stereo menjadi mono menghasilkan representasi energi yang lebih stabil dan mencegah model menghafal artefak arah datang suara.

---

## B. Ketimpangan Kelas Ekstrem dan Homogenitas Kelompok Sumber

Eksplorasi metadata data latih pada Sel 2 hingga Sel 4 di notebook mengungkap dua karakteristik struktural penting yang secara langsung menentukan arah perancangan validasi dan pemodelan:

### 1. Ketimpangan Jumlah Sampel Antar-Spesies
Dari total 1.826 rekaman latih, sebaran jumlah klip per spesies adalah:
- **Bondol Jawa (Kelas Mayoritas):** 1.124 klip (61,56%)
- **Kutilang:** 619 klip (33,90%)
- **Cendrawasih (Kelas Minoritas):** 83 klip (4,55%)

Rasio ketimpangan antara kelas mayoritas (Bondol Jawa) dan kelas minoritas (Cendrawasih) mencapai **13,5 : 1**. Ketimpangan yang tajam ini menuntut penanganan khusus agar model tidak mengalami degradasi performa pada kelas minoritas, mengingat metrik kompetisi adalah **Macro-F1 4-kelas** yang memberikan bobot setara (masing-masing 25%) bagi seluruh kelas termasuk *Unknown*.

### 2. Homogenitas Penuh Kelompok Sumber Rekaman (Source Group)
Setiap baris pada `train/metadata.csv` memuat kolom `source_group` berupa kode *hash* SHA-256 yang menandai sesi atau lokasi perekaman lapangan. Pemeriksaan pada Sel 3 notebook menghasilkan dua fakta krusial:
- Terdapat **15 kelompok sumber rekaman unik** di seluruh data latih.
- Terdapat **0 kelompok sumber yang memuat lebih dari satu spesies**.

Artinya, setiap `source_group` bersifat 100% murni memuat satu spesies tunggal (Bondol Jawa terbagi ke dalam 7 kelompok sumber, Kutilang 4 kelompok, dan Cendrawasih 4 kelompok). Lebih lanjut, ukuran kelompok sumber sangat tidak merata: kelompok terbesar `d20bbb9d...` memuat 336 klip Bondol Jawa, sedangkan kelompok terkecil `d7bc3d5b...` hanya memuat 3 klip Cendrawasih. Lima kelompok sumber terbesar mencakup 1.088 klip atau **59,58%** dari keseluruhan data latih.

> **Implikasi Kritis terhadap Strategi Validasi:** Fakta bahwa setiap kelompok sumber bersifat murni satu spesies membawa konsekuensi metodologis yang besar. Apabila validasi silang dilakukan dengan pembagian acak biasa (*Stratified K-Fold*), potongan audio dari sesi perekaman yang sama akan tersebar ke data latih dan data validasi secara bersamaan. Akibatnya, model akan menghafal karakteristik derau latar mikrofon atau dengung statis lokasi (*background noise leakage*), menghasilkan estimasi validasi yang sangat optimis semu, namun kemudian gagal saat dievaluasi pada rekaman baru di data uji. Oleh sebab itu, evaluasi model wajib dilakukan secara utuh lintas kelompok sumber (*cross-source evaluation*).

---

## C. Strategi Validasi: Deterministic 4-Fold Group-Balanced Split

Pemisahan data berbasis kelompok rekaman tidak dapat dilakukan menggunakan algoritma `GroupKFold` standar dari pustaka scikit-learn. Karena Cendrawasih hanya memiliki 4 kelompok sumber dengan jumlah sampel yang timpang (3, 16, 29, dan 35 klip), pembagian kelompok secara otomatis berisiko mengumpulkan kelompok Cendrawasih hanya pada sebagian lipatan saja, sehingga ada lipatan validasi yang tidak memiliki sampel uji Cendrawasih sama sekali.

Untuk mengatasi kendala ini, kami merancang pemetaan partisi deterministik **4-Fold Group-Balanced Split** pada Sel 3 dan Sel 4 notebook dengan aturan perancangan:
1. **Kehadiran Kelas Minoritas di Seluruh Lipatan:** Keempat kelompok sumber Cendrawasih dialokasikan tepat satu kelompok pada masing-masing lipatan validasi (Fold 0 mendapat 3 klip, Fold 1 mendapat 16 klip, Fold 2 mendapat 29 klip, dan Fold 3 mendapat 35 klip).
2. **Keseimbangan Ukuran Lipatan:** Kelompok-kelompok sumber Bondol Jawa dan Kutilang didistribusikan sedemikian rupa sehingga jumlah total rekaman per lipatan berada pada rentang yang sangat seimbang, yakni antara **449 hingga 471 klip**.
3. **Pemisahan Kelompok Tanpa Kebocoran:** Tidak ada satu pun dari ke-15 `source_group` yang terbagi antara himpunan latih dan himpunan validasi (0 kebocoran kelompok).

Distribusi rinci dari skema partisi ini disajikan pada Tabel I.

### TABEL I
**DISTRIBUSI SAMPEL DAN KELOMPOK SUMBER PADA 4-FOLD GROUP-BALANCED SPLIT (OUTPUT SEL 3 NOTEBOOK)**

| Fold | Prefix Hash Kelompok Sumber (source_group) | Bondol Jawa | Cendrawasih | Kutilang | Total Sampel |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | `d20bbb...`, `d7bc3d...`, `0d9c30...` (3 grup) | 336 | 3 | 132 | 471 |
| **1** | `6b8570...`, `feb851...`, `660c17...`, `81b28e...` (4 grup) | 290 | 16 | 143 | 449 |
| **2** | `c04cd5...`, `347254...`, `6895fb...`, `81213a...` (4 grup) | 258 | 29 | 166 | 453 |
| **3** | `90eace...`, `100f6c...`, `8a3900...`, `e6af04...` (4 grup) | 240 | 35 | 178 | 453 |
| **Total** | **15 source_group unik (0 tumpang tindih)** | **1.124** | **83** | **619** | **1.826** |

Partisi validasi ini disimpan secara permanen ke dalam berkas `outputs/folds.csv` pada Sel 4 notebook. Integritas berkas dikunci dengan tanda tangan *hash* MD5:
$$\text{MD5}(\text{folds.csv}) = \mathbf{4fbbbd8a8453a89f017384527e783b36}$$
Skema partisi deterministik ini menjadi fondasi tunggal bagi seluruh evaluasi OOF, ekstraksi fitur, studi ablasi, perbandingan model, dan kalibrasi open-set pada tahap-tahap berikutnya.

---

### Daftar Pemeriksaan [PERIKSA]
- `[PERIKSA: Pembuatan Gambar Grafis EDA]` Visualisasi Gambar 1 (grafik batang sebaran kelas, ukuran 15 grup, kurva konsentrasi kumulatif, dan distribusi per fold pada file `report/images/fig1_eda_distribution.png`) dihasilkan dari berkas `outputs/folds.csv` melalui skrip pendukung `src/generate_report_figures.py`, bukan di-render langsung dari dalam sel notebook.
- `[PERIKSA: Metadata Uji]` Kolom `source_group` tidak tersedia pada data uji (814 klip), sehingga evaluasi ketahanan lintas kelompok sumber pada tahap inferensi hanya dapat diverifikasi melalui stabilitas kuantil OOF dan prediksi agregat.
