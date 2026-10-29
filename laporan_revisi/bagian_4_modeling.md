# BAGIAN IV: PEMODELAN DAN DEKOPLING KONSENSUS

Bagian ini menguraikan arsitektur pemodelan klasifikasi suara burung open-set, rasional teoretis pemilihan algoritma, transparansi penetapan hiperparameter, kriteria keputusan yang ditetapkan sebelum pengujian, serta formulasi dekopling konsensus beserta bukti analitis batas skor penolakannya.

---

## A. Rasional Pemilihan Algoritma dan Sifat Ruang Keputusan

Dalam klasifikasi akustik lingkungan terbuka, model pembelajaran mesin menghadapi dua tuntutan yang kerap saling bertolak belakang: memisahkan spesies yang berkerabat dekat pada ruang tertutup (*closed-set discrimination*) dan mengenali batas sebaran data latih untuk menolak sampel asing (*open-set rejection*). Untuk mengatasi tantangan ini, kami mengevaluasi tiga keluarga model dengan karakteristik geometris bidang keputusan yang berbeda:

1. **Regresi Logistik Terstandardisasi (v2_current — Pembanding Linier):**
   Sebagai tolok ukur dasar, kami menerapkan model linier menggunakan `StandardScaler` dan `LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)`. Pemisah hiperbidang linier memberikan interpretabilitas tinggi, namun memiliki keterbatasan mendasar dalam memodelkan interaksi nonlinier antar-pita energi frekuensi, menghasilkan Macro-F1 OOF sebesar 0,8508 dan akurasi 0,0000 pada kelompok rekaman Cendrawasih terkecil (`d7bc3d5b...`).
2. **LightGBM (C1 — Pohon Keputusan Gradient Boosting):**
   Kami memilih LightGBM (`LGBMClassifier`) karena keunggulannya dalam menangani data tabular hasil ekstraksi fitur statistik. Pohon keputusan membagi ruang fitur secara ortogonal menggunakan ambang batas pada fitur individual, sangat efektif dalam menangkap kombinasi profil energi dan puncak spektrum kicauan. Pada validasi OOF, C1 mencatatkan Macro-F1 tertinggi sebesar 0,8766 dan F1 Cendrawasih sebesar 0,7308. Akan tetapi, partisi ruang ortogonal membentang tanpa batas hingga ke daerah kosong (*unbounded partition*), membuat probabilitas *softmax* pohon keputusan cenderung memberikan keyakinan palsu yang tinggi (*overconfident*) pada sampel anomali atau spesies asing (AUROC deteksi Unknown rata-rata 0,8690; minimum 0,8370).
3. **Support Vector Classifier Kernel RBF (C2 — Pendukung Lokal Spasial):**
   Untuk mengimbangi kelemahan pohon keputusan pada sampel terbuka, kami memilih Support Vector Machine dengan fungsi kernel basis radial (RBF):
   $$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$
   Kernel Gaussian memiliki sifat dukungan lokal (*compact local support*): nilai kemiripan meluruh secara eksponensial menuju nol seiring bertambahnya jarak Euclidean dari titik-titik data latih. Karakteristik ini membuat SVC sangat peka dalam mengenali sampel yang berada di luar distribusi latih, menghasilkan AUROC deteksi Unknown yang tinggi (rata-rata 0,8855; minimum 0,8666). Namun demikian, margin pemisah RBF yang halus kurang tajam dalam memisahkan kelas minoritas Cendrawasih yang bertetangga dekat dengan Kutilang, sehingga F1 Cendrawasih turun ke 0,6415 dan Macro-F1 tertutup menjadi 0,8450.

---

## B. Transparansi Asal Hiperparameter

Sesuai komitmen keterbukaan ilmiah dan batasan kompetisi tanpa *AutoML*, seluruh hiperparameter model ditetapkan di muka (*a priori*) berdasarkan pertimbangan teoretis dan praktik rekayasa baku, bukan hasil dari pencarian otomatis (*hyperparameter tuning*) berulang kali:

- **LightGBM (C1):** Sebagaimana terdokumentasi dalam dokumen preregistrasi (`logs/step_06_07_prereg.md` Bab 3), konfigurasi `n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=42` ditetapkan secara langsung tanpa pencarian grid (*untuned*). Nilai `num_leaves=15` sengaja dibatasi kecil (jauh di bawah nilai bawaan 31) guna mencegah pohon menghafal derau pada dataset berukuran 1.826 sampel. Parameter `colsample_bytree=0.5` memaksa setiap pemisahan pohon hanya mempertimbangkan 50% fitur acak, mendorong model mempelajari kombinasi lintas pita frekuensi, sementara `subsample=0.8` memberikan regularisasi tambahan.
- **SVC RBF (C2):** Konfigurasi `C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=42` ditetapkan langsung dari praktik umum SVM kernel. Nilai $C=3,0$ memberikan penalti pelanggaran margin yang sedikit lebih tegas untuk mengakomodasi ketimpangan kelas, sementara estimasi probabilitas menggunakan kalibrasi sigmoid Platt bawaan scikit-learn.
- **Fusi Konvensional (C3):** Pembobotan probabilitas fusi ditetapkan simetris $0,5 \cdot \mathbf{p}_{\text{LGBM}} + 0,5 \cdot \mathbf{p}_{\text{SVC}}$ secara tetap, tanpa dilakukan pencarian bobot optimal di himpunan validasi.

---

## C. Kriteria Keputusan Preregistrasi dan Eksperimen yang Ditolak

Untuk menjaga integritas ilmiah dan menghindari bias konfirmasi (*p-hacking*), kami menetapkan kriteria keputusan tertulis pada 20 Oktober 2026 (`logs/step_06_07_prereg.md` Bab 4) sebelum menjalankan eksperimen tahap lanjut. Sebuah model atau fitur baru hanya dapat menggantikan baseline jika memenuhi tiga syarat sekaligus:
1. Macro-F1 pooled OOF (3 kelas) meningkat $\ge 0,02$ (+2 poin persentase vs baseline 0,8508).
2. Akurasi kelompok sumber terburuk (*Worst SG*) tidak mengalami penurunan.
3. Nilai AUROC penolakan *Unknown* pada simulasi LOSO tidak mengalami penurunan.

Semua konfigurasi yang tidak memenuhi kriteria tersebut ditolak dan dilaporkan secara transparan pada Tabel VII.

### TABEL VII
**RINGKASAN EKSPERIMEN YANG DITOLAK BERDASARKAN KRITERIA PREREGISTRASI**

| Konfigurasi Eksperimen | Dim | Closed Macro-F1 | F1 Cendrawasih | Worst SG | AUROC Mean | Public LB | Alasan Penolakan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **W1 (Windowing 4s/2s)** | 384 | 0,8150 | 0,5529 | 0,0000 | 0,7575 | — | Gagal di ketiga kriteria; Macro-F1 turun 0,0358 dan AUROC anjlok 0,0887. |
| **C2 (SVC_RBF Saja)** | 384 | 0,8450 | 0,6415 | 0,3125 | 0,8855 | — | Macro-F1 OOF turun di bawah baseline; pemisah RBF kurang tajam pada Cendrawasih. |
| **C3 (Fusi Rata-rata 0,5+0,5)** | 384 | 0,8646 | 0,6968 | 0,3125 | 0,9067 | — | Kenaikan Macro-F1 (+0,0138) di bawah syarat minimal $\ge 0,02$; F1 Cendrawasih tertekan. |
| **v3_512 (Ekspansi 512 Dim)** | 512 | 0,8907 | 0,7586 | 0,4268 | 0,9073 | 0,64067 | Skor OOF naik tajam namun Public LB anjlok ke 0,64067; diindikasi rentan overfit open-set. |

*Catatan: Nilai F1 per-kelas untuk W1 adalah Bondol Jawa = 0,9506 dan Kutilang = 0,9414 (outputs/step_07_prereg_results.csv). Nilai F1 per-kelas untuk v3_512 adalah Bondol Jawa = 0,9636 dan Kutilang = 0,9499 (outputs/step_06_08c_comparison.csv).*

Temuan pada eksperimen **v3_512** sangat krusial: penambahan 128 fitur kontras latar-depan dan modulasi delta temporal berhasil mendongkrak performa OOF tertutup secara signifikan (Macro-F1 0,8907; F1 Cendrawasih 0,7586; Worst SG 0,4268). Namun, saat diuji pada Public Leaderboard, skornya merosot tajam menjadi 0,64067 (turun 0,0392 dibanding model berbasis fitur v2). Kami belum menguji penyebab penurunan ini secara terisolasi melalui eksperimen ablasi tambahan; dugaan kami mencakup risiko *overfitting* representasi berdimensi tinggi pada kelas minoritas di bawah kontaminasi sampel asing, atau pergeseran distribusi *open-set* pada data uji. Demi kehati-hatian metodologis, representasi 512 dimensi kami tolak dan sistem dikunci pada fitur v2 384 dimensi.

---

## D. Formulasi Dekopling Konsensus dan Bukti Analitis Batas Penolakan

Untuk menyatukan ketajaman klasifikasi LightGBM dengan kepekaan batas spasial SVC tanpa saling melemahkan, kami merancang arsitektur **D1_Consensus** yang memisahkan (*decouple*) mekanisme inferensi menjadi dua peran:

1. **Pemilihan Label Kelas Dikenal ($y_{\text{known}}$):**
   Label spesies dikenal ditentukan secara eksklusif oleh probabilitas LightGBM:
   $$y_{\text{known}}(\mathbf{x}) = \arg\max_{c \in \{1, 2, 3\}} P_{\text{LGBM}}(y = c \mid \mathbf{x})$$
   Mekanisme ini memastikan bahwa kelemahan SVC pada kelas minoritas Cendrawasih tidak mengorbankan ketajaman klasifikasi tertutup (mempertahankan Macro-F1 OOF 0,8766).
2. **Penentuan Skor Keyakinan Open-Set ($s_{\text{Cons}}$):**
   Skor penerimaan dihitung dari probabilitas konsensus kelas bersama antara LightGBM dan SVC:
   $$s_{\text{Cons}}(\mathbf{x}) = \max_{c \in \{1, 2, 3\}} \left[ 0,5 \cdot P_{\text{LGBM}}(c \mid \mathbf{x}) + 0,5 \cdot P_{\text{SVC}}(c \mid \mathbf{x}) \right]$$
   Keputusan akhir prediksi dirumuskan sebagai:
   $$y_{\text{final}}(\mathbf{x}) = \begin{cases} y_{\text{known}}(\mathbf{x}), & \text{jika } s_{\text{Cons}}(\mathbf{x}) \ge \tau \\ \text{Unknown}, & \text{jika } s_{\text{Cons}}(\mathbf{x}) < \tau \end{cases}$$
   dengan ambang batas penolakan optimal $\tau = 0,9076$ yang diperoleh dari kalibrasi kuantil $q^* = 0,10$.

### Bukti Analitis Batas Skor Penolakan Kontradiksi ($s_{\text{Cons}} \le 0,75$)
Pada arsitektur D1 terdahulu, skor dihitung dari rata-rata nilai maksimum terpisah:
$$s_{\text{D1}}(\mathbf{x}) = 0,5 \max_c P_{\text{LGBM}}(c \mid \mathbf{x}) + 0,5 \max_{c'} P_{\text{SVC}}(c' \mid \mathbf{x})$$
Jika sebuah sampel bising memicu LightGBM menebak spesies A dengan keyakinan 0,95 dan SVC menebak spesies B dengan keyakinan 0,95 ($A \neq B$), arsitektur D1 tetap menghasilkan skor 0,95 ($\ge \tau$), sehingga sampel kontradiktif tersebut gagal ditolak.

Sebaliknya, pada formula konsensus persamaan di atas, berlaku teorema analitis berikut:

> **Teorema:** Jika LightGBM dan SVC mengalami ketidaksepakatan total pada kelas puncak, yakni $\arg\max_c P_{\text{LGBM}}(c \mid \mathbf{x}) = c_1$ dan $\arg\max_c P_{\text{SVC}}(c \mid \mathbf{x}) = c_2$ dengan $c_1 \neq c_2$, maka skor konsensus dijamin memenuhi batas atas teoretis:
> $$s_{\text{Cons}}(\mathbf{x}) \le 0,75$$

**Pembuktian:**
Misalkan himpunan kelas dikenal berukuran $K=3$. Karena $c_1$ adalah kelas puncak LightGBM, maka $P_{\text{LGBM}}(c_1) \le 1,0$. Sementara itu, karena $c_2$ adalah kelas puncak SVC, maka probabilitas SVC untuk kelas $c_1$ dibatasi oleh $P_{\text{SVC}}(c_1) \le P_{\text{SVC}}(c_2)$.
Mengingat $\sum_{c=1}^3 P_{\text{SVC}}(c) = 1$, maka nilai terbesar yang mungkin dicapai oleh $P_{\text{SVC}}(c_1)$ terjadi ketika probabilitas terbagi sama kuat antara dua kelas teratas ($P_{\text{SVC}}(c_1) = P_{\text{SVC}}(c_2) = 0,5$), sehingga $P_{\text{SVC}}(c_1) \le 0,5$.
Dengan demikian, skor konsensus untuk kandidat kelas $c_1$ dibatasi oleh:
$$0,5 \cdot P_{\text{LGBM}}(c_1) + 0,5 \cdot P_{\text{SVC}}(c_1) \le 0,5 \cdot (1,0) + 0,5 \cdot (0,5) = 0,75$$
Secara simetris, untuk kandidat kelas $c_2$:
$$0,5 \cdot P_{\text{LGBM}}(c_2) + 0,5 \cdot P_{\text{SVC}}(c_2) \le 0,5 \cdot (0,5) + 0,5 \cdot (1,0) = 0,75$$
Untuk kelas ketiga $c_3$ ($c_3 \neq c_1$ dan $c_3 \neq c_2$), karena bukan merupakan puncak dari kedua model, nilai probabilitasnya dibatasi oleh $P(c_3) \le 1/3$, sehingga:
$$0,5 \cdot P_{\text{LGBM}}(c_3) + 0,5 \cdot P_{\text{SVC}}(c_3) \le 0,5 \cdot (0,333) + 0,5 \cdot (0,333) \approx 0,333 \ll 0,75$$
Karena fungsi maksimum mengambil nilai terbesar di antara ketiga kelas tersebut, diperoleh hasil analitis:
$$s_{\text{Cons}}(\mathbf{x}) = \max \{ \text{skor}(c_1), \text{skor}(c_2), \text{skor}(c_3) \} \le 0,75 \quad \blacksquare$$

Karena ambang batas penolakan optimal berada pada **$\tau = 0,9076$**, maka batas analitis $s_{\text{Cons}}(\mathbf{x}) \le 0,75$ menjamin secara matematis bahwa **seluruh sampel yang memicu kontradiksi kelas puncak antara LightGBM dan SVC pasti berada di bawah ambang batas ($\le 0,75 < 0,9076$) dan otomatis ditolak sebagai Unknown**. Bukti analitis ini menjelaskan mengapa pada evaluasi empiris sampel uji (Tabel VI), ketiga sampel yang saling bertentangan mencatat skor konsensus di rentang 0,5228–0,5775 dan berhasil disaring secara konsisten.

---

## E. Protokol Reprodusibilitas dan Integritas Validasi

Untuk memastikan hasil pemodelan dapat direplikasi secara identik tanpa kebocoran data (*anti-leakage*):
1. **Penguncian Pengacakan (*Seed Locking*):** Nilai `seed = 42` diterapkan pada semua modul yang melibatkan komponen acak (pembagian data, inisialisasi LightGBM, inisialisasi SVC, dan pencuplikan acak simulasi LOSO).
2. **Pemisahan Fit Lipatan Ketat:** Seluruh transformasi data—termasuk penaksiran rata-rata dan simpangan baku pada `StandardScaler` serta kalibrasi probabilitas model—dilakukan secara ketat hanya pada data latih di masing-masing lipatan (*fit on training fold only*). Data validasi maupun data uji tidak pernah dilibatkan dalam proses *fit*.
3. **Integritas Partisi Lipatan:** Partisi lipatan validasi silang disimpan permanen dalam berkas `outputs/folds.csv` dengan tanda tangan *hash* MD5 terverifikasi: `4fbbbd8a8453a89f017384527e783b36`.
4. **Spesifikasi Pustaka:** Eksperimen dijalankan pada lingkungan Python dengan pustaka terverifikasi: `numpy==2.1.3`, `scikit-learn==1.6.1`, `librosa==0.11.0`, dan `lightgbm==4.5.0`.

---

### Daftar Pemeriksaan [PERIKSA]
- `[PERIKSA: Bobot Fusi C3]` Nilai bobot fusi rata-rata $0,5 + 0,5$ pada konfigurasi C3 dan D1_Consensus ditetapkan secara apriori tanpa eksperimen pencarian bobot kontinu (grid search bobot fusi tidak dilakukan demi menghemat kuota eksperimen preregistrasi).
- `[PERIKSA: Eksperimen Isolasi Penurunan v3_512]` Penurunan skor Kaggle Public Leaderboard pada fitur v3_512 (0,64067) belum dibuktikan melalui eksperimen isolasi komponen (misalnya menguji kontras energi terpisah dari modulasi delta), sehingga statusnya merupakan dugaan ilmiah berbasis pengamatan empiris.
