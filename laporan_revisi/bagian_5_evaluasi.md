# BAGIAN V: EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN

Bagian ini menyajikan evaluasi kinerja model pada skema validasi silang *out-of-fold* (OOF) 4-lipatan kelompok (*4-Fold Group-Balanced Split*), simulasi kalibrasi penolakan terbuka *Leave-One-Species-Out* (LOSO), analisis kestabilan prediksi data uji, serta tinjauan kritis atas keterbatasan metodologi yang kami gunakan.

---

## A. Perbandingan Kinerja Enam Konfigurasi Model

Untuk menguji hipotesis perancangan arsitektur pemodelan secara terstruktur, kami mengevaluasi enam konfigurasi pengklasifikasi pada ruang fitur 384 dimensi yang sama. Evaluasi closed-set diukur menggunakan metrik Macro-F1 pooled OOF pada tiga kelas dikenal, akurasi kelompok sumber terburuk (*Worst SG*), serta median akurasi kelompok sumber (*Median SG*). Sementara itu, kepekaan penolakan *open-set* diukur menggunakan nilai rata-rata (*AUROC Mean*) dan nilai terendah (*AUROC Min*) kurva ROC dari skor keyakinan saat satu spesies disembunyikan sebagai *Unknown* melalui protokol simulasi LOSO. Hasil evaluasi disajikan pada Tabel IV.

### TABEL IV
**PERBANDINGAN METRIK OOF 3 KELAS, AUROC DETEKSI UNKNOWN (LOSO), DAN SKOR KAGGLE PUBLIC LEADERBOARD**

| Konfigurasi Model | Closed Macro-F1 | F1 Cendrawasih | Worst SG | AUROC Mean | AUROC Min | Public LB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v2_current (LR_C1) | 0,8508 | 0,6552 | 0,0000 | 0,8462 | 0,8388 | — |
| C1 (LGBM) | 0,8766 | 0,7308 | 0,3750 | 0,8690 | 0,8370 | 0,67251 |
| C2 (SVC_RBF_C3) | 0,8450 | 0,6415 | 0,3125 | 0,8855 | 0,8666 | — |
| C3 (Fusi 0,5·C1 + 0,5·C2) | 0,8646 | 0,6968 | 0,3125 | 0,9067 | 0,8878 | — |
| D1 (Max Score) | 0,8766 | 0,7308 | 0,3750 | 0,9077 | 0,8938 | 0,67993 |
| **D1_Consensus** | **0,8766** | **0,7308** | **0,3750** | **0,9067** | **0,8878** | **0,68053** |

*Catatan: Pada konfigurasi C1, D1, dan D1_Consensus, nilai F1 Bondol Jawa adalah 0,9588, F1 Kutilang adalah 0,9402, dan Median SG bernilai 0,9655.*

Dari perbandingan di atas, pemilihan model final kami dasarkan sepenuhnya pada karakteristik OOF dan mekanisme inferensi, bukan semata-mata mengandalkan umpan balik Public Leaderboard:

1. **Keunggulan Partisi Ruang Fitur LightGBM (C1):** Dibandingkan model dasar Regresi Logistik (v2_current), LightGBM meningkatkan Macro-F1 OOF dari 0,8508 menjadi 0,8766. Peningkatan ini terutama ditopang oleh kenaikan F1 kelas minoritas Cendrawasih dari 0,6552 menjadi 0,7308 (+7,56 poin persentase) serta peningkatan akurasi pada kelompok sumber terburuk dari 0,0000 menjadi 0,3750. Kemampuan pohon keputusan gradient boosting dalam membentuk bidang batas nonlinier tampak lebih efektif menangani persebaran akustik yang timpang.
2. **Keterbatasan Kepekaan Open-Set pada C1:** Meskipun tajam membedakan kelas dikenal, C1 mencatat nilai AUROC penolakan *Unknown* yang relatif moderat (rata-rata 0,8690; minimum 0,8370). Pohon keputusan mempartisi ruang fitur secara ortogonal yang membentang tak terbatas pada daerah kosong di luar sebaran data latih, sehingga probabilitas *softmax* LightGBM kerap menghasilkan tingkat keyakinan yang terlalu tinggi (*overconfident*) pada sampel asing.
3. **Karakteristik Dukungan Lokal Kernel RBF (C2):** Sebaliknya, Support Vector Classifier dengan kernel RBF (C2) menghasilkan batas keputusan berbasis jarak Euclidean yang meluruh menuju nol ketika sampel uji berada jauh dari kluster data latih. Karakteristik ini memberikan kepekaan deteksi *Unknown* yang lebih stabil (AUROC rata-rata 0,8855; minimum 0,8666). Namun demikian, kehalusan margin RBF menurunkan ketajaman klasifikasi kelas minoritas Cendrawasih (F1 turun ke 0,6415; Macro-F1 menjadi 0,8450).
4. **Masalah Penyatuan Konvensional (C3):** Menggabungkan probabilitas kedua model secara rata-rata sederhana pada C3 menghasilkan kompromi yang kurang menguntungkan: Macro-F1 tertutup turun menjadi 0,8646 karena terbebani performa SVC pada Cendrawasih.
5. **Rasional Pemilihan D1_Consensus:** Arsitektur terdekoplasi memecahkan pertentangan ini secara elegan. Dengan menetapkan LightGBM sebagai penentu tunggal label kelas dikenal ($y_{\text{known}}$), Macro-F1 OOF tetap berada pada angka tertinggi 0,8766. Sementara itu, penghitungan skor keyakinan open-set melalui posterior konsensus ($s_{\text{Cons}}$) memanfaatkan kepekaan spasial kernel RBF tanpa menurunkan ketajaman prediksi spesies. Nilai Public Leaderboard (0,68053) sejalan dengan rasional mekanisme ini dan mengonfirmasi bahwa penyaringan sampel kontradiktif memberikan dampak positif pada data uji.

---

## B. Evaluasi Diagnostik Per Kelas dan Per Kelompok Sumber

Untuk memahami pola keberhasilan maupun kegagalan model terpilih D1_Consensus, kami melakukan evaluasi diagnostik mendalam terhadap seluruh 1.826 sampel latih melalui prediksi OOF. Secara agregat, D1_Consensus mencapai akurasi keseluruhan sebesar 94,25% (1.721 sampel terprediksi dengan benar). Rata-rata makro presisi tercatat sebesar 0,8875, *recall* sebesar 0,8688, dan Macro-F1 sebesar 0,8766.

Rincian metrik performa untuk masing-masing spesies adalah sebagai berikut:
- **Bondol Jawa (Kelas Mayoritas, 1.124 klip):** Meraih presisi 0,9760, *recall* 0,9422 (1.059 dari 1.124 klip benar), dan F1 0,9588.
- **Kutilang (619 klip):** Meraih presisi 0,9057, *recall* 0,9774 (605 dari 619 klip benar), dan F1 0,9402.
- **Cendrawasih (Kelas Minoritas, 83 klip):** Meraih presisi 0,7808, *recall* 0,6867 (57 dari 83 klip benar), dan F1 0,7308.

Pemeriksaan matriks konfusi OOF mengungkap dinamika kesalahan klasifikasi:
- Dari 1.124 klip Bondol Jawa, 51 klip terkeliru sebagai Kutilang dan 14 klip sebagai Cendrawasih.
- Dari 619 klip Kutilang, hanya 12 klip terkeliru sebagai Bondol Jawa dan 2 klip sebagai Cendrawasih.
- Dari 83 klip Cendrawasih, 14 klip salah diprediksi sebagai Bondol Jawa dan 12 klip sebagai Kutilang.

Penyebaran kesalahan Cendrawasih yang relatif berimbang ke dua kelas lainnya menunjukkan bahwa model tidak condong secara sepihak ke salah satu kelas mayoritas tertentu, melainkan mengalami ketidakpastian pada klip-klip dengan rasio sinyal terhadap derau (*signal-to-noise ratio*) yang rendah.

Evaluasi per kelompok sumber rekaman (*source_group*) memberikan gambaran objektif mengenai variasi lingkungan akustik. Dari 15 kelompok sumber yang ada:
- **11 kelompok sumber (73,3%)** mencapai akurasi tinggi di atas 93,7%, dengan median akurasi kelompok sebesar 96,55%. Enam kelompok di antaranya bahkan mencatat akurasi di atas 99,1% (kelompok `100f6ca5...` dan `feb85101...` mencapai akurasi sempurna 100%).
- Namun demikian, terdapat **4 kelompok sumber (26,7%)** yang mencatat akurasi relatif rendah di bawah 67%:
  1. `d7bc3d5b...` (Cendrawasih, 3 klip di Fold 0): Akurasi 66,67% (2 benar, 1 salah). Walaupun meningkat dari baseline Regresi Logistik (0,00%), ukuran kelompok yang hanya 3 klip membuat estimasi akurasi sangat rentan fluktuasi.
  2. `8a3900e6...` (Cendrawasih, 35 klip di Fold 3): Akurasi 60,00% (21 benar, 14 salah).
  3. `347254a6...` (Bondol Jawa, 82 klip di Fold 2): Akurasi 43,90% (36 benar, 46 salah). Rendahnya akurasi pada kelompok ini mengindikasikan adanya interferensi akustik spesifik di lokasi perekaman tersebut yang belum sepenuhnya dinormalisasi oleh PCEN.
  4. `660c17c0...` (Cendrawasih, 16 klip di Fold 1): Akurasi 37,50% (6 benar, 10 salah). Kelompok ini merupakan kelompok dengan akurasi terendah di seluruh dataset latih.

Fakta bahwa tiga dari empat kelompok sumber Cendrawasih berada di kelompok performa rendah menegaskan bahwa keterbatasan jumlah lokasi perekaman pada spesies langka merupakan tantangan utama generalisasi model bioakustik ini.

---

## C. Kalibrasi Ambang Unknown via Simulasi LOSO

Karena data latih sama sekali tidak memuat contoh suara kelas *Unknown*, penentuan ambang batas penolakan open-set ($\tau$) tidak dapat dilakukan melalui pemisahan data biasa. Untuk mengatasi kendala ini, kami menerapkan protokol simulasi *Leave-One-Species-Out* (LOSO). Pada setiap iterasi, satu dari tiga spesies disembunyikan sebagai representasi kelas asing (*pseudo-unknown*), sementara model dilatih ulang hanya menggunakan dua spesies lainnya dengan tetap mempertahankan partisi 4-lipatan kelompok yang sama.

Pengujian dilakukan melintasi barisan kuantil $q \in \{0,05; 0,10; 0,15; 0,20; 0,25; 0,30\}$ dari distribusi skor keyakinan OOF kelas dikenal. Untuk mengantisipasi variasi proporsi kelas asing di alam bebas, kami mengevaluasi tiga skenario pangsa *Unknown* (*share* = 10%, 20%, dan 30%), di mana tiap skenario dirata-ratakan sepanjang 20 kali pencuplikan acak berulang. Tabel V merangkum hasil simulasi tersebut.

### TABEL V
**HASIL SIMULASI KALIBRASI KUANTIL OPEN-SET LOSO 3 KELAS**

| Kuantil $q$ | LR_C1 Mean | C1 (LGBM) Mean | Cons (Share 0,1) | Cons (Share 0,2) | Cons (Share 0,3) | Cons Mean_All |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,05 | 0,6646 | 0,6772 | 0,7014 | 0,7010 | 0,6828 | 0,6951 |
| **0,10 ($q^*$)** | 0,6796 | **0,7154** | **0,7213** | **0,7494** | 0,7528 | **0,7412** |
| 0,15 | **0,6801** | 0,7023 | 0,7022 | 0,7478 | **0,7652** | 0,7384 |
| 0,20 | 0,6598 | 0,6693 | 0,6737 | 0,7274 | 0,7525 | 0,7178 |
| 0,25 | 0,6410 | 0,6432 | 0,6447 | 0,7027 | 0,7335 | 0,6936 |
| 0,30 | 0,6181 | 0,6016 | 0,6099 | 0,6702 | 0,7048 | 0,6616 |

Hasil simulasi menunjukkan perilaku yang konsisten di berbagai model:
- Kurva rata-rata Macro-F1 4-kelas (*mean_all*) pada D1_Consensus mencapai puncak global pada kuantil **$q^* = 0,10$** dengan skor **0,7412**, mengungguli puncak C1 tunggal (0,7154 pada $q=0,10$) maupun Regresi Logistik (0,6801 pada $q=0,15$).
- Pada kuantil yang terlalu rendah ($q = 0,05$), model bersikap terlalu permisif sehingga banyak sampel asing yang salah dikenali sebagai spesies target (*false positive*). Sebaliknya, pada kuantil yang terlalu tinggi ($q \ge 0,20$), model bersikap terlalu konservatif dan membuang banyak kicauan burung asli menjadi *Unknown* (*false negative*).
- Dengan menetapkan $q^* = 0,10$ pada distribusi skor konsensus OOF data latih, kami memperoleh nilai ambang batas final:
  $$\tau = 0,9076$$

---

## D. Analisis 5 Klip Uji yang Berubah dan Verifikasi Prediksi Final

Perbandingan langsung antara arsitektur D1 awal ($\tau_{D1} = 0,9089$) dan arsitektur D1_Consensus ($\tau = 0,9076$) pada ke-814 rekaman uji menunjukkan bahwa kedua model menghasilkan prediksi yang identik pada **809 klip (99,39%)** dan hanya berbeda label pada tepat **5 klip uji (0,61%)**, sebagaimana dirinci pada Tabel VI.

### TABEL VI
**RINCIAN 5 KLIP UJI YANG BERUBAH ANTARA D1 DAN D1_CONSENSUS**

| No | file_id (Prefix) | Prediksi LGBM | Prediksi SVC | Skor D1 | Skor Cons | Label D1 | Label D1_Consensus |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `698540dda3c0` (Idx 14) | Cendrawasih | Bondol Jawa | 0,9157 | 0,5636 | Cendrawasih | **Unknown** |
| 2 | `91645f626e7d` (Idx 293) | Kutilang | Bondol Jawa | 0,9102 | 0,5775 | Kutilang | **Unknown** |
| 3 | `cb437feb0c5f` (Idx 332) | Bondol Jawa | Bondol Jawa | 0,9081 | 0,9081 | Unknown | **Bondol Jawa** |
| 4 | `0e33ee0e52dc` (Idx 531) | Kutilang | Cendrawasih | 0,9441 | 0,5228 | Kutilang | **Unknown** |
| 5 | `a7ef7b80f470` (Idx 794) | Bondol Jawa | Bondol Jawa | 0,9088 | 0,9088 | Unknown | **Bondol Jawa** |

Perubahan pada kelima klip ini dapat diringkas ke dalam dua mekanisme:
1. **Penyaringan Sampel Kontradiktif (3 Klip Menjadi Unknown):** Pada klip indeks 14, 293, dan 531, LightGBM dan SVC sama-sama menghasilkan nilai keyakinan puncak yang tinggi di atas 0,91, namun menunjuk pada spesies yang bertolak belakang. Pada arsitektur D1 lama, pengambilan rata-rata skor puncak secara terpisah mempertahankan nilai keyakinan di atas ambang ($\ge 0,9089$), sehingga sampel ambigu tersebut lolos sebagai spesies dikenal. Sebaliknya, pada D1_Consensus, ketidaksepakatan label menurunkan skor posterior konsensus ke rentang 0,5228–0,5775 (jauh di bawah ambang $\tau = 0,9076$), sehingga klip tersebut berhasil ditolak sebagai *Unknown*.
2. **Pemulihan Klip yang Disepakati (2 Klip Menjadi Bondol Jawa):** Peredaan skor pada sampel kontradiktif di himpunan OOF sedikit menggeser nilai kuantil persentil ke-10 dari 0,9089 ke 0,9076 (selisih 0,0013). Pergeseran minor ini menyelamatkan dua klip (indeks 332 dan 794) yang sepenuhnya disepakati oleh kedua model sebagai Bondol Jawa, sehingga tidak tereliminasi secara keliru menjadi *Unknown*.

Kami menegaskan bahwa analisis kelima klip uji ini disajikan murni sebagai kajian pasca-eksperimen untuk memahami cara kerja formula konsensus. Tidak ada satu pun keputusan pemodelan, pemilihan fitur, maupun penyetelan ambang batas yang diubah atau disesuaikan berdasarkan inspeksi visual terhadap sampel uji tersebut.

Penerapan model final D1_Consensus pada 814 rekaman data uji menghasilkan sebaran prediksi sebagai berikut:
- **Unknown:** 351 klip (43,12%)
- **Bondol Jawa:** 230 klip (28,26%)
- **Kutilang:** 182 klip (22,36%)
- **Cendrawasih:** 51 klip (6,27%)

Distribusi prediksi *Unknown* yang dihasilkan oleh model dari masing-masing lipatan juga menunjukkan konsistensi yang stabil, yakni `[364, 359, 312, 360]`. Berkas submission final tersimpan dengan tanda tangan hash SHA-256: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`.

Sebagai langkah verifikasi ketahanan numerik, kami melakukan uji perturbasi (*numerical perturbation test*) dengan menambahkan derau acak skala kecil $10^{-7} \times \mathcal{N}(0, 1)$ pada matriks fitur uji. Hasil pengujian menunjukkan bahwa **809 dari 814 prediksi (99,39%) tetap identik**. Hanya 5 klip dengan skor keyakinan yang berada tepat pada batas ambang $\tau$ yang mengalami pergeseran label, menegaskan bahwa pipeline inferensi memiliki stabilitas numerik yang baik.

---

## E. Keterbatasan Metodologi Validasi dan Pemodelan

Sebagai wujud pertanggungjawaban ilmiah, kami mengidentifikasi sejumlah keterbatasan mendasar dalam protokol validasi dan desain sistem yang kami bangun:

1. **Optimisme Ambang Batas Akibat Optimasi pada Data OOF yang Sama:** Ambang penolakan $\tau$ dikalibrasi pada skor OOF yang dihasilkan dari data latih yang sama dengan pemilihan hiperparameter model. Meskipun partisi fold dijaga ketat tanpa kebocoran kelompok, ketiadaan himpunan validasi penahan (*held-out calibration set*) yang sepenuhnya terpisah dapat menimbulkan sedikit bias optimisme pada penentuan nilai $q^*$.
2. **Keterbatasan Spesies pada Simulasi LOSO:** Protokol simulasi *Leave-One-Species-Out* hanya melibatkan 3 spesies burung yang ada di data latih. Karakteristik akustik spesies *Unknown* di habitat alami (maupun pada data uji kompetisi) bisa sangat bervariasi—mulai dari spesies burung lain dengan frekuensi berbeda, serangga nokturnal, mamalia, hingga derau angin kencang—yang perilakunya belum tentu terwakili secara sempurna oleh rotasi 3 spesies latih.
3. **Populasi Cendrawasih yang Sangat Terbatas:** Dataset latih hanya menyediakan 83 rekaman Cendrawasih yang terkonsentrasi pada 4 kelompok sumber (bahkan satu kelompok hanya berisi 3 klip). Keterbatasan sampel ini menyebabkan estimasi parameter kovarians dan pemisahan fitur untuk spesies ini memiliki variansi yang tinggi.
4. **Variasi Kualitas Lintas Kelompok Rekaman:** Evaluasi OOF menunjukkan bahwa 4 dari 15 kelompok sumber mencatat akurasi di bawah 67% (terburuk 37,50%). Hal ini menunjukkan bahwa normalisasi PCEN belum sepenuhnya mampu menghapus jejak distorsi perangkat perekam dan derau lingkungan spesifik pada lokasi-lokasi tertentu.
5. **Ketidakpastian Distribusi Data Uji:** Proporsi sebenarnya dari kelas *Unknown* pada 814 rekaman uji tidak dapat diverifikasi secara independen sebelum babak kompetisi berakhir. Evaluasi pada Public Leaderboard hanya merepresentasikan porsi minoritas (~30% data uji atau sekitar 244 klip), sehingga skor Public LB memiliki margin kesalahan statistik dan penentu sesungguhnya tetap berada pada Private Leaderboard (~70% data uji).
6. **Diskrepansi Antara Validasi OOF dan Skor Publik pada Fitur Dimensi Tinggi:** Pada eksperimen awal representasi audio v3 (512 dimensi), skor Macro-F1 OOF sempat melonjak ke 0,8907 (dengan F1 Cendrawasih 0,7586), namun saat diuji pada Public LB, skornya merosot tajam menjadi 0,64067. Temuan ini menjadi pengingat penting bahwa penambahan fitur berlebihan pada kelas minoritas di bawah keberadaan kelas terbuka sangat rentan terhadap *overfitting* representasional, yang mendasari keputusan kami untuk mengunci pipeline pada fitur v2 384 dimensi yang lebih bersahaja dan teruji.
7. **Asumsi Skala Amplitudo PCEN:** Implementasi fungsi `librosa.pcen` secara teknis mengasumsikan sinyal audio pada skala bilangan bulat (orde magnitudo besar), sedangkan kami memuat sinyal audio pada skala amplitudo riil $[-1,0, +1,0]$. Dampak matematis dari interaksi parameter kompresi default terhadap sinyal skala kecil ini tidak diablasi secara terpisah dalam penelitian ini.
