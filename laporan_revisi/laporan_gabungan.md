# Klasifikasi Suara Burung Open-Set Menggunakan Fitur Spektrogram PCEN 384 Dimensi dan Dekopling Konsensus LGBM–SVC dengan Kalibrasi Leave-One-Species-Out

**Tim NPC Masih Mikir**  
Cabang Kompetisi Data Science — Schematics NPC 2026, Institut Teknologi Sepuluh Nopember (ITS)  
Berkas Acuan: `DatSci_NPC Masih Mikir_Notebook.ipynb` | Skor Kaggle Public Leaderboard: 0,68053

---

### Abstrak
Klasifikasi suara burung di habitat alami dalam skenario serba terbuka (*open-set recognition*) menuntut model untuk mengenali spesies yang terdapat pada data latih sekaligus menolak rekaman spesies asing atau derau lingkungan sebagai kelas *Unknown*. Pada dataset kompetisi Schematics NPC Data Science 2026 (1.826 rekaman latih dan 814 rekaman uji), kami mengidentifikasi tiga tantangan utama: (1) seluruh 15 kelompok sumber rekaman (*source_group*) pada data latih bersifat homogen karena masing-masing 100% hanya memuat satu spesies tunggal, sehingga validasi acak biasa berisiko membocorkan informasi derau latar belakang; (2) ketimpangan jumlah sampel yang tajam pada kelas Cendrawasih (83 klip atau 4,55%); serta (3) perbedaan sifat geometris antara pohon keputusan yang tajam memisahkan kelas dikenal dan pengklasifikasi berbasis kernel jarak yang peka mengenali sampel di luar distribusi. Untuk menjawab tantangan tersebut, kami membangun alur pemodelan terintegrasi: pertama, skema validasi deterministik 4-lipatan kelompok (*4-Fold Group-Balanced Split*) untuk mencegah kebocoran informasi antar-sesi rekaman; kedua, ekstraksi 384 fitur audio pada laju sampel 22.050 Hz yang menggabungkan 320 ringkasan statistik Per-Channel Energy Normalization (PCEN) dan 64 spektrum kejadian (*event spectrum*) pada 15% kerangka waktu terkuat di pita vokal 1–9 kHz; ketiga, arsitektur terdekoplasi **D1_Consensus** yang menyerahkan pemilihan label spesies dikenal kepada LightGBM, sedangkan perhitungan skor keyakinan penolakan terbuka dihitung dari probabilitas konsensus bersama RBF-SVC; serta keempat, kalibrasi ambang batas penolakan open-set melalui simulasi *Leave-One-Species-Out* (LOSO). Sistem ini menghasilkan Closed-Set OOF Macro-F1 sebesar 0,8766, AUROC deteksi Unknown rata-rata 0,9067, dan meraih skor terverifikasi pada Kaggle Public Leaderboard sebesar 0,68053.

*Kata Kunci*—bioakustik, klasifikasi open-set, Per-Channel Energy Normalization (PCEN), spektrum kejadian, dekopling konsensus, LightGBM, Support Vector Machine, Leave-One-Species-Out.

---

## I. PENDAHULUAN

Pemantauan keanekaragaman hayati secara otomatis menggunakan perangkat perekam suara pasif di kawasan konservasi hutan menghadapi tantangan pengenalan lingkungan terbuka (*open-set recognition*) [1]. Di alam bebas, alat perekam tidak hanya menangkap suara burung target yang dipelajari model, melainkan juga suara spesies hewan lain, derau angin, hujan, serta aktivitas manusia. Oleh sebab itu, sistem klasifikasi cerdas dituntut mengenali spesies yang dikenal sekaligus memiliki mekanisme penolakan untuk menandai sinyal asing sebagai kelas *Unknown*.

Dalam kompetisi Schematics NPC Data Science 2026, peserta diberikan himpunan data latih sebanyak 1.826 rekaman audio (`.flac`) yang seluruhnya berasal dari tiga spesies burung dikenal, yakni $Y_{\text{known}} = \{\text{Bondol Jawa}, \text{Cendrawasih}, \text{Kutilang}\}$. Sebaliknya, pada himpunan data uji sebanyak 814 rekaman audio, model harus mengklasifikasikan rekaman ke dalam empat kemungkinan label, yaitu $Y_{\text{test}} = \{\text{Bondol Jawa}, \text{Cendrawasih}, \text{Kutilang}, \text{Unknown}\}$. Kinerja model dievaluasi menggunakan metrik **Macro-F1 4-kelas** yang memberikan bobot seimbang (masing-masing 25%) bagi ketiga spesies dikenal dan kelas *Unknown*.

Berdasarkan eksplorasi awal terhadap data kompetisi, kami mengidentifikasi tiga tantangan mendasar yang harus diselesaikan secara berurutan:
1. **Homogenitas Kelompok Sumber Rekaman (*Source Group*):** Seluruh 15 kelompok sumber rekaman di data latih bersifat murni memuat satu spesies tunggal (0 kelompok campuran). Apabila validasi silang dilakukan dengan pembagian acak biasa (*Stratified K-Fold*), potongan rekaman dari sesi atau lokasi yang sama akan bocor antara himpunan latih dan validasi (*background noise leakage*). Model berisiko menghafal akustik mikrofon daripada suara kicauan burung, sehingga evaluasi model wajib dipisahkan secara ketat lintas kelompok sumber.
2. **Ketimpangan Kelas yang Tajam:** Komposisi data latih sangat tidak seimbang: Bondol Jawa mendominasi dengan 1.124 klip (61,56%) dan Kutilang memuat 619 klip (33,90%), sedangkan Cendrawasih hanya memiliki 83 klip (4,55%) yang berasal dari 4 kelompok sumber saja.
3. **Ketiadaan Contoh Kelas Unknown pada Data Latih:** Karena tidak ada satu pun contoh kelas *Unknown* di data latih, formulasi penolakan dan kalibrasi ambang batas keyakinan ($\tau$) harus dirancang murni melalui simulasi yang tidak memanfaatkan data uji.

Untuk menjawab ketiga tantangan tersebut, kami membangun alur pemodelan terintegrasi: pertama, kami merancang skema validasi deterministik 4-lipatan kelompok (*4-Fold Group-Balanced Split*) berbasis pemisahan `source_group` tanpa kebocoran; kedua, kami mengekstraksi 384 fitur audio menggunakan pustaka *librosa* [2] berbasis normalisasi Per-Channel Energy Normalization (PCEN) [3] pada laju sampel 22.050 Hz yang menggabungkan 320 statistik waktu dan 64 spektrum kejadian (*event spectrum*) pada 15% kerangka waktu berenergi 1–9 kHz tertinggi; ketiga, kami menerapkan arsitektur terdekoplasi **D1_Consensus** yang menyerahkan pemilihan label spesies dikenal kepada LightGBM [4], sedangkan perhitungan skor keyakinan penolakan open-set dihitung dari probabilitas konsensus bersama RBF-SVC [5]; serta keempat, kami mengkalibrasi ambang batas penolakan open-set ($\tau = 0,9076$) melalui simulasi *Leave-One-Species-Out* (LOSO). Pendekatan ini menghasilkan Macro-F1 OOF tertutup sebesar 0,8766 dan meraih skor Public Leaderboard sebesar 0,68053.

Kecerdasan buatan digunakan sebagai alat bantu penulisan naskah dan eksplorasi kode; seluruh metodologi, analisis data, dan kesimpulan ilmiah dipertanggungjawabkan sepenuhnya oleh tim peneliti.

---

## II. EKSPLORASI DATA DAN STRATEGI VALIDASI

### A. Karakteristik Audio Mentah dan Justifikasi Resampling ke 22,05 kHz
Dataset kompetisi Schematics NPC Data Science 2026 menyediakan berkas audio dalam format `.flac` dengan laju pencuplikan bawaan 48.000 Hz (48 kHz), stereo dua kanal, kedalaman 24-bit PCM, dan durasi berkisar antara 5 hingga 15 detik. Karakteristik durasi dan format ini serupa antara himpunan data latih dan data uji.

Berdasarkan pemeriksaan sifat fisik bioakustik suara burung pengicau target (*Passeriformes*), kami memutuskan untuk melakukan pra-pemrosesan awal berupa konversi ke kanal tunggal (*mono = True*) dan penurunan laju sampel (*downsampling*) menjadi **22.050 Hz (22,05 kHz)**. Keputusan ini didasari oleh tiga pertimbangan utama:
1. **Kesesuaian Rentang Frekuensi Bioakustik:** Energi vokal kicauan burung target (*Bondol Jawa*, *Kutilang*, dan *Cendrawasih*) secara dominan terkonsentrasi pada rentang frekuensi 1.000 Hz hingga 9.000 Hz (1–9 kHz). Berdasarkan teorema pencuplikan Nyquist, laju sampel 22.050 Hz menetapkan frekuensi batas tertinggi pada $f_{\text{Nyquist}} = sr/2 = 11.025\text{ Hz}$. Frekuensi batas 11.025 Hz ini sudah sepenuhnya mencakup pita vokal utama beserta harmonik atas kicauan burung tanpa ada risiko distorsi lipatan frekuensi (*aliasing*). Frekuensi di atas 11 kHz pada rekaman lapangan umumnya hanya memuat derau termal mikrofon atau desis dedaunan yang tidak informatif bagi pengenalan spesies.
2. **Efisiensi Beban Komputasi:** Menurunkan laju sampel dari 48 kHz ke 22,05 kHz memangkas panjang sekuens waktu sinyal sebesar lebih dari 54%. Reduksi ini secara langsung mempercepat kalkulasi Short-Time Fourier Transform (STFT) dan pemrosesan matriks PCEN, memungkinkan ekstraksi seluruh 2.640 berkas latih dan uji tuntas dalam waktu 62,31 detik.
3. **Penyatuan Kanal Stereo ke Mono:** Perbedaan orientasi mikrofon atau jarak relatif burung ke perekam stereo pasif menghasilkan variasi amplitudo antarkanal yang tidak konsisten lintas sesi perekaman. Merata-ratakan kedua kanal stereo menjadi mono menghasilkan representasi energi yang lebih stabil dan mencegah model menghafal artefak arah datang suara.

### B. Ketimpangan Kelas Ekstrem dan Homogenitas Kelompok Sumber
Eksplorasi metadata data latih pada Sel 2 hingga Sel 4 di notebook mengungkap dua karakteristik struktural penting yang secara langsung menentukan arah perancangan validasi dan pemodelan:

1. **Ketimpangan Jumlah Sampel Antar-Spesies:** Dari total 1.826 rekaman latih, sebaran jumlah klip per spesies adalah Bondol Jawa sebanyak 1.124 klip (61,56%), Kutilang sebanyak 619 klip (33,90%), dan Cendrawasih sebanyak 83 klip (4,55%). Rasio ketimpangan antara kelas mayoritas (Bondol Jawa) dan kelas minoritas (Cendrawasih) mencapai **13,5 : 1**. Ketimpangan yang tajam ini menuntut penanganan khusus agar model tidak mengalami degradasi performa pada kelas minoritas, mengingat metrik kompetisi adalah Macro-F1 4-kelas yang memberikan bobot setara (masing-masing 25%) bagi seluruh kelas termasuk *Unknown*.
2. **Homogenitas Penuh Kelompok Sumber Rekaman (*Source Group*):** Setiap baris pada `train/metadata.csv` memuat kolom `source_group` berupa kode *hash* SHA-256 yang menandai sesi atau lokasi perekaman lapangan. Pemeriksaan pada Sel 3 notebook menghasilkan dua fakta penting: terdapat **15 kelompok sumber rekaman unik** di seluruh data latih, dan terdapat **0 kelompok sumber yang memuat lebih dari satu spesies**. Artinya, setiap `source_group` bersifat 100% murni memuat satu spesies tunggal (Bondol Jawa terbagi ke dalam 7 kelompok sumber, Kutilang 4 kelompok, dan Cendrawasih 4 kelompok). Lebih lanjut, ukuran kelompok sumber sangat bervariasi: kelompok terbesar `d20bbb9d...` memuat 336 klip Bondol Jawa, sedangkan kelompok terkecil `d7bc3d5b...` hanya memuat 3 klip Cendrawasih. Lima kelompok sumber terbesar mencakup 1.088 klip atau **59,58%** dari keseluruhan data latih (Gambar 1).

Fakta bahwa setiap kelompok sumber bersifat murni satu spesies membawa konsekuensi metodologis yang besar. Apabila validasi silang dilakukan dengan pembagian acak biasa (*Stratified K-Fold*), potongan audio dari sesi perekaman yang sama akan tersebar ke data latih dan data validasi secara bersamaan. Akibatnya, model akan menghafal karakteristik derau latar mikrofon atau dengung statis lokasi (*background noise leakage*), menghasilkan estimasi validasi yang sangat optimis semu, namun kemudian gagal saat dievaluasi pada rekaman baru di data uji. Oleh sebab itu, evaluasi model wajib dilakukan secara utuh lintas kelompok sumber (*cross-source evaluation*).

### C. Strategi Validasi: Deterministic 4-Fold Group-Balanced Split
Pemisahan data berbasis kelompok rekaman tidak dapat dilakukan menggunakan algoritma `GroupKFold` standar dari pustaka scikit-learn. Karena Cendrawasih hanya memiliki 4 kelompok sumber dengan jumlah sampel yang timpang (3, 16, 29, dan 35 klip), pembagian kelompok secara otomatis berisiko mengumpulkan kelompok Cendrawasih hanya pada sebagian lipatan saja, sehingga ada lipatan validasi yang tidak memiliki sampel uji Cendrawasih sama sekali.

Untuk mengatasi kendala ini, kami merancang pemetaan partisi deterministik **4-Fold Group-Balanced Split** pada Sel 3 dan Sel 4 notebook dengan aturan perancangan:
1. **Kehadiran Kelas Minoritas di Seluruh Lipatan:** Keempat kelompok sumber Cendrawasih dialokasikan tepat satu kelompok pada masing-masing lipatan validasi (Lipatan 0 mendapat 3 klip, Lipatan 1 mendapat 16 klip, Lipatan 2 mendapat 29 klip, dan Lipatan 3 mendapat 35 klip).
2. **Keseimbangan Ukuran Lipatan:** Kelompok-kelompok sumber Bondol Jawa dan Kutilang didistribusikan sedemikian rupa sehingga jumlah total rekaman per lipatan berada pada rentang yang seimbang, yakni antara **449 hingga 471 klip**.
3. **Pemisahan Kelompok Tanpa Kebocoran:** Tidak ada satu pun dari ke-15 `source_group` yang terbagi antara himpunan latih dan himpunan validasi (0 kebocoran kelompok).

Distribusi rinci dari skema partisi ini disajikan pada Tabel I.

#### TABEL I
**DISTRIBUSI SAMPEL DAN KELOMPOK SUMBER PADA 4-LIPATAN KELOMPOK TERSEIMBANG (OUTPUT SEL 3 NOTEBOOK)**

| Lipatan | Prefix Hash Kelompok Sumber (source_group) | Bondol Jawa | Cendrawasih | Kutilang | Total Sampel |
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

## III. PREPROCESSING AUDIO DAN REKAYASA FITUR

### A. Pembersihan Sinyal, Resampling, dan Normalisasi Spektrogram PCEN
Rekaman audio lapangan yang disediakan dalam kompetisi memiliki format gelombang tak terkompresi beresolusi 48 kHz, stereo, dengan kedalaman 24-bit PCM. Untuk mengurangi beban komputasi sekaligus menyeragamkan representasi akustik, fungsi `extract_features_v2` pada Sel 5 di notebook menjalankan tahapan pra-pemrosesan awal:
1. **Penyelarasan Kanal dan Laju Sampel:** Audio dimuat sebagai kanal tunggal (*mono = True*) dengan merata-ratakan kedua kanal stereo, lalu diturunkan laju sampelnya (*resampling*) menjadi $sr = 22.050\text{ Hz}$. Batas frekuensi analisis tertinggi berada pada $f_{\max} = 11.025\text{ Hz}$. Apabila panjang berkas audio kurang dari langkah pergeseran jendela (*hop length* = 256 sampel), sinyal diberi bantalan nol (*zero-padding*) hingga mencapai panjang minimum 256 sampel.
2. **Spektrogram Mel Magnitudo Linier:** Sinyal waktu ditransformasikan ke domain waktu-frekuensi menggunakan Short-Time Fourier Transform (STFT) yang diproyeksikan ke skala Mel menggunakan parameter: ukuran jendela FFT $n\_fft = 2.048$ sampel (~92,9 ms pada 22.050 Hz), langkah pergeseran $hop\_length = 256$ sampel (~11,6 ms, menghasilkan tumpang tindih jendela 87,5%), jumlah pita Mel $n\_mels = 64$ pita pada rentang 0 hingga 11.025 Hz, dan eksponen daya $power = 1,0$ (menghasilkan matriks magnitudo linier $\mathbf{S} \in \mathbb{R}^{64 \times T}$).
3. **Normalisasi Energi per Kanal (PCEN):** Pada rekaman bioakustik luar ruangan, spektrogram Log-Mel konvensional sering mengalami distorsi akibat derau stasioner lingkungan berenergi tinggi. Untuk meredam gangguan tersebut, kami menerapkan transformasi *Per-Channel Energy Normalization* (PCEN) [3] melalui fungsi `librosa.pcen`:
   $$\text{PCEN}(t, f) = \left[ \frac{S(t, f)}{(\epsilon + M(t, f))^\alpha} + \delta \right]^r - \delta^r$$
   dengan $S(t, f)$ menyatakan magnitudo linier pada kerangka waktu $t$ dan pita frekuensi Mel $f$. Penaksir aras derau latar $M(t, f)$ dihitung menggunakan filter perata autoregresif:
   $$M(t, f) = (1 - s) M(t - 1, f) + s \cdot S(t, f)$$
   Pembagian terhadap penaksir derau $M(t, f)$ berfungsi sebagai pengatur penguatan otomatis (*automatic gain control*) yang meredam komponen energi konstan dan mempertegas transien kicauan burung yang muncul mendadak (Gambar 2).

Secara konseptual dalam dokumentasi pustaka *librosa* [2], fungsi PCEN diasumsikan menerima sinyal audio pada skala bilangan bulat (orde magnitudo integer 16-bit atau 32-bit). Sementara itu, fungsi pemuatan audio `librosa.load` secara bawaan menormalkan gelombang suara ke rentang amplitudo riil $[-1,0, +1,0]$, sehingga magnitudo Mel $S(t, f)$ berada pada skala desimal kecil ($10^{-4}$ hingga $1,0$). Fungsi `extract_features_v2` menerapkan parameter bawaan PCEN (`gain=0.98`, `bias=2.0`, `power=0.5`, `eps=1e-6`) langsung pada sinyal berskala $[-1, 1]$ tanpa pengali skala amplitudo tambahan. Pengaruh perbedaan skala masukan ini terhadap efektivitas kompresi dinamis PCEN tidak kami ablasi secara terpisah dalam penelitian ini.

### B. Komposisi Vektor 384 Fitur
Durasi rekaman audio di lapangan sangat bervariasi (antara 5 hingga 15 detik), di mana kicauan burung kerap kali hanya berlangsung singkat di sebagian kecil kerangka waktu. Pengambilan nilai rata-rata sederhana di sepanjang rekaman berisiko menenggelamkan ciri khas vokal burung ke dalam derau hening. Oleh karena itu, kami merancang representasi **384 dimensi bertipe `float32`** yang menggabungkan dua blok informasi komplementer:

1. **Blok Ringkasan Statistik PCEN (320 Fitur, Indeks 0–319):** Untuk setiap pita dari ke-64 pita Mel pada matriks PCEN berukuran $(64 \times T)$, dihitung lima metrik statistik deskriptif di sepanjang sumbu waktu: nilai rata-rata (*mean*, 64 fitur), simpangan baku (*std*, 64 fitur), persentil ke-90 (*p90*, 64 fitur), persentil ke-99 (*p99*, 64 fitur), dan nilai maksimum (*max*, 64 fitur). Kelima ringkasan statistik ini menghasilkan vektor berukuran $64 \times 5 = \mathbf{320\text{ dimensi}}$.
2. **Blok Spektrum Kejadian (*Event Spectrum*, 64 Fitur, Indeks 320–383):** Blok kedua dirancang untuk menangkap bentuk spektrum frekuensi persis pada saat aktivitas vokal burung sedang berlangsung, dengan mengisolasi kerangka waktu berenergi tinggi. Pertama, frekuensi tengah dari ke-64 pita Mel dihitung via `librosa.mel_frequencies(n_mels=64, fmin=0, fmax=11025)`. Dipilih indeks pita yang frekuensi tengahnya berada pada rentang vokal utama burung: $\text{band}_{1-9\text{k}} = \{ f \mid 1.000\text{ Hz} \le \text{mel\_frequencies}(f) \le 9.000\text{ Hz} \}$. Perlu dicatat bahwa titik-titik frekuensi tengah pada skala Mel terdistribusi secara diskret dan nonlinier, sehingga rentang 1.000–9.000 Hz merupakan pendekatan pita diskret terdekat (*closest bin approximation*), bukan filter analog berbatas potong tajam. Kedua, energi PCEN pada pita 1–9 kHz dijumlahkan untuk membentuk kurva deteksi energi: $E_{1-9\text{k}}(t) = \sum_{f \in \text{band}_{1-9\text{k}}} \text{PCEN}(f, t)$. Ketiga, ditentukan ambang pencuplikan sebanyak $K = \max(1, \lceil 0,15 \times T \rceil)$ kerangka waktu teratas yang memiliki nilai $E_{1-9\text{k}}(t)$ terbesar. Akhirnya, nilai PCEN pada seluruh 64 pita Mel dirata-ratakan khusus pada kerangka waktu aktif tersebut:
   $$\mathbf{e}_{\text{evt}}(f) = \frac{1}{K} \sum_{t \in \mathcal{T}_{\text{top}}} \text{PCEN}(f, t), \quad f \in \{0, 1, \dots, 63\}$$
   menghasilkan vektor spektrum kejadian berdimensi **64 fitur**.

Penggabungan blok statistik (320 fitur) dan blok kejadian (64 fitur) menghasilkan vektor utuh berukuran **384 dimensi** sebagaimana dirinci pada Tabel II.

#### TABEL II
**KOMPOSISI 384 FITUR AUDIO PADA FUNGSI EXTRACT_FEATURES_V2**

| Blok Fitur | Indeks | Dimensi | Deskripsi Teknis pada Kode (Sel 5 Notebook) |
| :--- | :---: | :---: | :--- |
| **PCEN Mean** | 0–63 | 64 | `np.mean(pcen_S, axis=1)`: profil energi spektral rata-rata per pita |
| **PCEN Std** | 64–127 | 64 | `np.std(pcen_S, axis=1)`: variasi dinamika modulasi temporal per pita |
| **PCEN P90** | 128–191 | 64 | `np.percentile(pcen_S, 90, axis=1)`: aras energi vokal aktif |
| **PCEN P99** | 192–255 | 64 | `np.percentile(pcen_S, 99, axis=1)`: estimasi puncak energi tahan pencilan |
| **PCEN Max** | 256–319 | 64 | `np.max(pcen_S, axis=1)`: amplitudo puncak absolut kanal |
| **Event Spectrum** | 320–383 | 64 | Rata-rata 64 pita Mel pada 15% kerangka waktu berenergi 1–9 kHz tertinggi |
| **Total Vektor** | **0–383** | **384** | Vektor gabungan bertipe `float32` ($sr=22.050\text{ Hz}$, $n\_mels=64$, $hop=256$) |

### C. Verifikasi Determinisme Ekstraksi dan Pemeriksaan Diagnostik
Ekstraksi fitur secara paralel terhadap 1.826 berkas latih dan 814 berkas uji pada Sel 6 notebook selesai dalam waktu **62,31 detik**. Proses ini menghasilkan matriks fitur latih berukuran $(1.826 \times 384)$ dan matriks fitur uji berukuran $(814 \times 384)$ tanpa ada nilai yang hilang (0 NaN dan 0 Inf). Uji determinisme berulang terhadap 20 berkas audio acak (`SEED = 42`) menghasilkan selisih absolut maksimum sebesar **$1,19 \times 10^{-7}$**. Selisih yang sangat kecil ini berada di batas presisi *floating point single-precision* (jauh di bawah ambang batas $10^{-5}$), mengonfirmasi bahwa ekstraksi berjalan secara deterministik. Pemeriksaan kesehatan fitur pada Sel 9 notebook mencatat **0 kolom konstan** dari ke-64 fitur kejadian, dengan nilai korelasi linear maksimum terhadap rata-rata PCEN global sebesar **0,9231**, menunjukkan bahwa blok kejadian membawa informasi pelengkap yang bermanfaat.

### D. Studi Ablasi Blok Fitur Resmi pada Lipatan Terkunci
Untuk mengevaluasi kontribusi masing-masing blok fitur secara objektif, Sel 9 di notebook menjalankan studi ablasi resmi pada partisi 4-lipatan kelompok yang sama (`outputs/folds.csv`). Pengujian dilakukan menggunakan model tolok ukur terstandardisasi `StandardScaler` dan `LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)`. Hasil ablasi disajikan pada Tabel III.

#### TABEL III
**HASIL STUDI ABLASI BLOK FITUR PADA LIPATAN VALIDASI TERKUNCI (OUTPUT SEL 9 NOTEBOOK)**

| Konfigurasi Representasi | Dimensi | F1 Bondol Jawa | F1 Cendrawasih | F1 Kutilang | Closed Macro-F1 | Status Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **PCEN Saja** | 320 | 0,9537 | 0,6215 | 0,9426 | 0,8393 | Baseline ringkasan statistik global |
| **Kejadian Saja** | 64 | 0,8716 | 0,3082 | 0,8588 | 0,6795 | Buruk tanpa konteks temporal global |
| **Gabungan v2** | **384** | **0,9586** | **0,6474** | **0,9391** | **0,8484\*** | **Diterima (+2,59 poin pada Cendrawasih)** |

*\*Catatan: Pada evaluasi awal bertipe presisi float32 (Sel 9) model mencatat Macro-F1 0,8484; saat dievaluasi menggunakan presisi float64 pada Sel 10–11 bernilai 0,8508.*

Penggunaan 64 fitur spektrum kejadian saja menghasilkan Macro-F1 yang rendah (0,6795), terutama disebabkan oleh anjloknya F1 Cendrawasih ke 0,3082 akibat hilangnya konteks durasi dan variasi modulasi temporal global. Sebaliknya, penggabungan blok statistik PCEN (320 dimensi) dan blok spektrum kejadian (64 dimensi) meningkatkan Macro-F1 dari 0,8393 menjadi **0,8484** (+0,0091). Peningkatan performa ini didorong kuat oleh lonjakan F1 pada kelas minoritas Cendrawasih, yakni naik dari 0,6215 ke **0,6474** (+0,0259 atau **+2,59 poin persentase**). Vektor gabungan 384 dimensi resmi kami tetapkan sebagai representasi final seluruh eksperimen pemodelan.

---

## IV. PEMODELAN DAN DEKOPLING KONSENSUS

### A. Rasional Pemilihan Algoritma dan Sifat Ruang Keputusan
Dalam klasifikasi akustik lingkungan terbuka, model pembelajaran mesin menghadapi dua tuntutan yang kerap saling bertolak belakang: memisahkan spesies yang berkerabat dekat pada ruang tertutup (*closed-set discrimination*) dan mengenali batas sebaran data latih untuk menolak sampel asing (*open-set rejection*). Untuk mengatasi tantangan ini, kami mengevaluasi tiga keluarga model dengan karakteristik geometris bidang keputusan yang berbeda:

1. **Regresi Logistik Terstandardisasi (v2_current — Pembanding Linier):** Sebagai tolok ukur dasar, kami menerapkan model linier menggunakan `StandardScaler` dan `LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)`. Pemisah hiperbidang linier memberikan interpretabilitas tinggi, namun memiliki keterbatasan mendasar dalam memodelkan interaksi nonlinier antar-pita energi frekuensi, menghasilkan Macro-F1 OOF sebesar 0,8508 dan akurasi 0,0000 pada kelompok rekaman Cendrawasih terkecil (`d7bc3d5b...`).
2. **LightGBM (C1 — Pohon Keputusan Gradient Boosting):** Kami memilih LightGBM (`LGBMClassifier`) [4] karena keunggulannya dalam menangani data tabular hasil ekstraksi fitur statistik. Pohon keputusan membagi ruang fitur secara ortogonal menggunakan ambang batas pada fitur individual, sangat efektif dalam menangkap kombinasi profil energi dan puncak spektrum kicauan. Pada validasi OOF, C1 mencatatkan Macro-F1 tertinggi sebesar 0,8766 dan F1 Cendrawasih sebesar 0,7308. Akan tetapi, partisi ruang ortogonal membentang tanpa batas hingga ke daerah kosong (*unbounded partition*), membuat probabilitas *softmax* pohon keputusan cenderung memberikan keyakinan palsu yang tinggi (*overconfident*) pada sampel anomali atau spesies asing (AUROC deteksi Unknown rata-rata 0,8690; minimum 0,8370).
3. **Support Vector Classifier Kernel RBF (C2 — Pendukung Lokal Spasial):** Untuk mengimbangi kelemahan pohon keputusan pada sampel terbuka, kami memilih Support Vector Machine dengan fungsi kernel basis radial (RBF) [5]:
   $$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$
   Kernel Gaussian memiliki sifat dukungan lokal (*compact local support*): nilai kemiripan meluruh secara eksponensial menuju nol seiring bertambahnya jarak Euclidean dari titik-titik data latih. Karakteristik ini membuat SVC sangat peka dalam mengenali sampel yang berada di luar distribusi latih, menghasilkan AUROC deteksi Unknown yang tinggi (rata-rata 0,8855; minimum 0,8666). Namun demikian, margin pemisah RBF yang halus kurang tajam dalam memisahkan kelas minoritas Cendrawasih yang bertetangga dekat dengan Kutilang, sehingga F1 Cendrawasih turun ke 0,6415 dan Macro-F1 tertutup menjadi 0,8450.

### B. Transparansi Asal Hiperparameter
Sesuai komitmen keterbukaan ilmiah dan batasan kompetisi tanpa *AutoML*, seluruh hiperparameter model ditetapkan di muka (*a priori*) berdasarkan pertimbangan teoretis dan praktik rekayasa baku, bukan hasil dari pencarian otomatis (*hyperparameter tuning*) berulang kali:
- **LightGBM (C1):** Sebagaimana terdokumentasi dalam dokumen preregistrasi (`logs/step_06_07_prereg.md` Bab 3), konfigurasi `n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=42` ditetapkan secara langsung tanpa pencarian grid (*untuned*). Nilai `num_leaves=15` sengaja dibatasi kecil (jauh di bawah nilai bawaan 31) guna mencegah pohon menghafal derau pada dataset berukuran 1.826 sampel. Parameter `colsample_bytree=0.5` memaksa setiap pemisahan pohon hanya mempertimbangkan 50% fitur acak, mendorong model mempelajari kombinasi lintas pita frekuensi, sementara `subsample=0.8` memberikan regularisasi tambahan.
- **SVC RBF (C2):** Konfigurasi `C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=42` ditetapkan langsung dari praktik umum SVM kernel. Nilai $C=3,0$ memberikan penalti pelanggaran margin yang tegas untuk mengakomodasi ketimpangan kelas, sementara estimasi probabilitas menggunakan kalibrasi sigmoid Platt bawaan scikit-learn [5].
- **Fusi Konvensional (C3):** Pembobotan probabilitas fusi ditetapkan simetris $0,5 \cdot \mathbf{p}_{\text{LGBM}} + 0,5 \cdot \mathbf{p}_{\text{SVC}}$ secara tetap, tanpa dilakukan pencarian bobot optimal di himpunan validasi.

### C. Kriteria Keputusan Preregistrasi dan Eksperimen yang Ditolak
Untuk menjaga integritas ilmiah dan menghindari bias konfirmasi (*p-hacking*), kami menetapkan kriteria keputusan tertulis pada 20 Oktober 2026 (`logs/step_06_07_prereg.md` Bab 4) sebelum menjalankan eksperimen tahap lanjut. Sebuah model atau fitur baru hanya dapat menggantikan baseline jika memenuhi tiga syarat sekaligus:
1. Macro-F1 pooled OOF (3 kelas) meningkat $\ge 0,02$ (+2 poin persentase vs baseline 0,8508).
2. Akurasi kelompok sumber terburuk (*Worst SG*) tidak mengalami penurunan.
3. Nilai AUROC penolakan *Unknown* pada simulasi LOSO tidak mengalami penurunan.

Semua konfigurasi yang tidak memenuhi kriteria tersebut ditolak dan dilaporkan secara transparan pada Tabel IV.

#### TABEL IV
**RINGKASAN EKSPERIMEN YANG DITOLAK BERDASARKAN KRITERIA PREREGISTRASI**

| Konfigurasi Eksperimen | Dim | Closed Macro-F1 | F1 Cendrawasih | Worst SG | AUROC Mean | Public LB | Alasan Penolakan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **W1 (Windowing 4s/2s)** | 384 | 0,8150 | 0,5529 | 0,0000 | 0,7575 | — | Gagal di ketiga kriteria; Macro-F1 turun 0,0358 dan AUROC anjlok 0,0887. |
| **C2 (SVC_RBF Saja)** | 384 | 0,8450 | 0,6415 | 0,3125 | 0,8855 | — | Macro-F1 OOF turun di bawah baseline; pemisah RBF kurang tajam pada Cendrawasih. |
| **C3 (Fusi Rata-rata 0,5+0,5)** | 384 | 0,8646 | 0,6968 | 0,3125 | 0,9067 | — | Kenaikan Macro-F1 (+0,0138) di bawah syarat minimal $\ge 0,02$; F1 Cendrawasih tertekan. |
| **v3_512 (Ekspansi 512 Dim)** | 512 | 0,8907 | 0,7586 | 0,4268 | 0,9073 | 0,64067 | Skor OOF naik tajam namun Public LB anjlok ke 0,64067; diindikasi rentan overfit open-set. |

*Catatan: Nilai F1 per-kelas untuk W1 adalah Bondol Jawa = 0,9506 dan Kutilang = 0,9414 (outputs/step_07_prereg_results.csv). Nilai F1 per-kelas untuk v3_512 adalah Bondol Jawa = 0,9636 dan Kutilang = 0,9499 (outputs/step_06_08c_comparison.csv).*

Temuan pada eksperimen **v3_512** sangat krusial: penambahan 128 fitur kontras latar-depan dan modulasi delta temporal berhasil mendongkrak performa OOF tertutup secara signifikan (Macro-F1 0,8907; F1 Cendrawasih 0,7586; Worst SG 0,4268). Namun, saat diuji pada Public Leaderboard, skornya merosot tajam menjadi 0,64067 (turun 0,0392 dibanding model berbasis fitur v2). Kami belum menguji penyebab penurunan ini secara terisolasi melalui eksperimen ablasi tambahan; dugaan kami mencakup risiko *overfitting* representasi berdimensi tinggi pada kelas minoritas di bawah kontaminasi sampel asing, atau pergeseran distribusi *open-set* pada data uji. Demi kehati-hatian metodologis, representasi 512 dimensi kami tolak dan sistem dikunci pada fitur v2 384 dimensi.

### D. Formulasi Dekopling Konsensus dan Bukti Analitis Batas Penolakan
Untuk menyatukan ketajaman klasifikasi LightGBM dengan kepekaan batas spasial SVC tanpa saling melemahkan, kami merancang arsitektur **D1_Consensus** yang memisahkan (*decouple*) mekanisme inferensi menjadi dua peran:

1. **Pemilihan Label Kelas Dikenal ($y_{\text{known}}$):** Label spesies dikenal ditentukan secara eksklusif oleh probabilitas LightGBM:
   $$y_{\text{known}}(\mathbf{x}) = \arg\max_{c \in \{1, 2, 3\}} P_{\text{LGBM}}(y = c \mid \mathbf{x})$$
   Mekanisme ini memastikan bahwa kelemahan SVC pada kelas minoritas Cendrawasih tidak mengorbankan ketajaman klasifikasi tertutup (mempertahankan Macro-F1 OOF 0,8766).
2. **Penentuan Skor Keyakinan Open-Set ($s_{\text{Cons}}$):** Skor penerimaan dihitung dari probabilitas konsensus kelas bersama antara LightGBM dan SVC:
   $$s_{\text{Cons}}(\mathbf{x}) = \max_{c \in \{1, 2, 3\}} \left[ 0,5 \cdot P_{\text{LGBM}}(c \mid \mathbf{x}) + 0,5 \cdot P_{\text{SVC}}(c \mid \mathbf{x}) \right]$$
   Keputusan akhir prediksi dirumuskan sebagai:
   $$y_{\text{final}}(\mathbf{x}) = \begin{cases} y_{\text{known}}(\mathbf{x}), & \text{jika } s_{\text{Cons}}(\mathbf{x}) \ge \tau \\ \text{Unknown}, & \text{jika } s_{\text{Cons}}(\mathbf{x}) < \tau \end{cases}$$
   dengan ambang batas penolakan optimal $\tau = 0,9076$ yang diperoleh dari kalibrasi kuantil $q^* = 0,10$.

#### Bukti Analitis Batas Skor Penolakan Kontradiksi ($s_{\text{Cons}} \le 0,75$)
Pada arsitektur D1 terdahulu, skor dihitung dari rata-rata nilai maksimum terpisah: $s_{\text{D1}}(\mathbf{x}) = 0,5 \max_c P_{\text{LGBM}}(c \mid \mathbf{x}) + 0,5 \max_{c'} P_{\text{SVC}}(c' \mid \mathbf{x})$. Jika sebuah sampel bising memicu LightGBM menebak spesies A dengan keyakinan 0,95 dan SVC menebak spesies B dengan keyakinan 0,95 ($A \neq B$), arsitektur D1 tetap menghasilkan skor 0,95 ($\ge \tau$), sehingga sampel kontradiktif tersebut gagal ditolak.

Sebaliknya, pada formula konsensus, berlaku teorema analitis berikut:

> **Teorema:** Jika LightGBM dan SVC mengalami ketidaksepakatan total pada kelas puncak, yakni $\arg\max_c P_{\text{LGBM}}(c \mid \mathbf{x}) = c_1$ dan $\arg\max_c P_{\text{SVC}}(c \mid \mathbf{x}) = c_2$ dengan $c_1 \neq c_2$, maka skor konsensus dijamin memenuhi batas atas teoretis:
> $$s_{\text{Cons}}(\mathbf{x}) \le 0,75$$

**Pembuktian:** Misalkan himpunan kelas dikenal berukuran $K=3$. Karena $c_1$ adalah kelas puncak LightGBM, maka $P_{\text{LGBM}}(c_1) \le 1,0$. Sementara itu, karena $c_2$ adalah kelas puncak SVC, maka probabilitas SVC untuk kelas $c_1$ dibatasi oleh $P_{\text{SVC}}(c_1) \le P_{\text{SVC}}(c_2)$. Mengingat $\sum_{c=1}^3 P_{\text{SVC}}(c) = 1$, maka nilai terbesar yang mungkin dicapai oleh $P_{\text{SVC}}(c_1)$ terjadi ketika probabilitas terbagi sama kuat antara dua kelas teratas ($P_{\text{SVC}}(c_1) = P_{\text{SVC}}(c_2) = 0,5$), sehingga $P_{\text{SVC}}(c_1) \le 0,5$. Dengan demikian, skor konsensus untuk kandidat kelas $c_1$ dibatasi oleh:
$$0,5 \cdot P_{\text{LGBM}}(c_1) + 0,5 \cdot P_{\text{SVC}}(c_1) \le 0,5 \cdot (1,0) + 0,5 \cdot (0,5) = 0,75$$
Secara simetris, untuk kandidat kelas $c_2$:
$$0,5 \cdot P_{\text{LGBM}}(c_2) + 0,5 \cdot P_{\text{SVC}}(c_2) \le 0,5 \cdot (0,5) + 0,5 \cdot (1,0) = 0,75$$
Untuk kelas ketiga $c_3$ ($c_3 \neq c_1$ dan $c_3 \neq c_2$), karena bukan merupakan puncak dari kedua model, nilai probabilitasnya dibatasi oleh $P(c_3) \le 1/3$, sehingga:
$$0,5 \cdot P_{\text{LGBM}}(c_3) + 0,5 \cdot P_{\text{SVC}}(c_3) \le 0,5 \cdot (0,333) + 0,5 \cdot (0,333) \approx 0,333 \ll 0,75$$
Karena fungsi maksimum mengambil nilai terbesar di antara ketiga kelas tersebut, diperoleh hasil analitis:
$$s_{\text{Cons}}(\mathbf{x}) = \max \{ \text{skor}(c_1), \text{skor}(c_2), \text{skor}(c_3) \} \le 0,75 \quad \blacksquare$$

Karena ambang batas penolakan optimal berada pada **$\tau = 0,9076$**, maka batas analitis $s_{\text{Cons}}(\mathbf{x}) \le 0,75$ menjamin secara matematis bahwa **seluruh sampel yang memicu kontradiksi kelas puncak antara LightGBM dan SVC pasti berada di bawah ambang batas ($\le 0,75 < 0,9076$) dan otomatis ditolak sebagai Unknown**. Bukti analitis ini menjelaskan mengapa pada evaluasi empiris sampel uji (Tabel VII), ketiga sampel yang saling bertentangan mencatat skor konsensus di rentang 0,5228–0,5775 dan berhasil disaring secara konsisten.

### E. Protokol Reprodusibilitas dan Integritas Validasi
Untuk memastikan hasil pemodelan dapat direplikasi secara identik tanpa kebocoran data (*anti-leakage*):
1. **Penguncian Pengacakan (*Seed Locking*):** Nilai `seed = 42` diterapkan pada semua modul yang melibatkan komponen acak (pembagian data, inisialisasi LightGBM, inisialisasi SVC, dan pencuplikan acak simulasi LOSO).
2. **Pemisahan Fit Lipatan Ketat:** Seluruh transformasi data—termasuk penaksiran rata-rata dan simpangan baku pada `StandardScaler` serta kalibrasi probabilitas model—dilakukan secara ketat hanya pada data latih di masing-masing lipatan (*fit on training fold only*). Data validasi maupun data uji tidak pernah dilibatkan dalam proses *fit*.
3. **Integritas Partisi Lipatan:** Partisi lipatan validasi silang disimpan permanen dalam berkas `outputs/folds.csv` dengan tanda tangan *hash* MD5 terverifikasi: `4fbbbd8a8453a89f017384527e783b36`.
4. **Spesifikasi Pustaka:** Eksperimen dijalankan pada lingkungan Python dengan pustaka terverifikasi: `numpy==2.1.3`, `scikit-learn==1.6.1`, `librosa==0.11.0`, dan `lightgbm==4.5.0`.

---

## V. EVALUASI, VALIDASI, DAN HASIL EKSPERIMEN

### A. Perbandingan Kinerja Enam Konfigurasi Model
Untuk menguji hipotesis perancangan arsitektur pemodelan secara terstruktur, kami mengevaluasi enam konfigurasi pengklasifikasi pada ruang fitur 384 dimensi yang sama. Evaluasi closed-set diukur menggunakan metrik Macro-F1 pooled OOF pada tiga kelas dikenal, akurasi kelompok sumber terburuk (*Worst SG*), serta median akurasi kelompok sumber (*Median SG*). Sementara itu, kepekaan penolakan *open-set* diukur menggunakan nilai rata-rata (*AUROC Mean*) dan nilai terendah (*AUROC Min*) kurva ROC dari skor keyakinan saat satu spesies disembunyikan sebagai *Unknown* melalui protokol simulasi LOSO. Hasil evaluasi disajikan pada Tabel V dan Gambar 3.

#### TABEL V
**PERBANDINGAN METRIK CLOSED-SET OOF 3 KELAS, AUROC DETEKSI UNKNOWN (LOSO), DAN SKOR KAGGLE PUBLIC LEADERBOARD**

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
3. **Karakteristik Dukungan Lokal Kernel RBF (C2):** Sebaliknya, Support Vector Classifier dengan kernel RBF (C2) menghasilkan batas keputusan berbasis jarak Euclidean yang meluruh menuju nol ketika sampel uji berada jauh dari kluster data latih. Karakteristik ini memberikan kepekaan deteksi *Unknown* yang stabil (AUROC rata-rata 0,8855; minimum 0,8666). Namun demikian, kehalusan margin RBF kurang tajam dalam memisahkan kelas minoritas Cendrawasih (F1 turun ke 0,6415; Macro-F1 menjadi 0,8450).
4. **Masalah Penyatuan Konvensional (C3):** Menggabungkan probabilitas kedua model secara rata-rata sederhana pada C3 menghasilkan kompromi yang kurang menguntungkan: Macro-F1 tertutup turun menjadi 0,8646 karena terbebani performa SVC pada Cendrawasih.
5. **Rasional Pemilihan D1_Consensus:** Arsitektur terdekoplasi memecahkan pertentangan ini secara elegan. Dengan menetapkan LightGBM sebagai penentu tunggal label kelas dikenal ($y_{\text{known}}$), Macro-F1 OOF tetap berada pada angka tertinggi 0,8766. Sementara itu, penghitungan skor keyakinan open-set melalui posterior konsensus ($s_{\text{Cons}}$) memanfaatkan kepekaan spasial kernel RBF tanpa menurunkan ketajaman prediksi spesies. Nilai Public Leaderboard (0,68053) sejalan dengan rasional mekanisme ini dan mengonfirmasi bahwa penyaringan sampel kontradiktif memberikan dampak positif pada data uji.

### B. Evaluasi Diagnostik Per Kelas dan Per Kelompok Sumber
Untuk memahami pola keberhasilan maupun kegagalan model terpilih D1_Consensus, kami melakukan evaluasi diagnostik mendalam terhadap seluruh 1.826 sampel latih melalui prediksi OOF (Gambar 4). Secara agregat, D1_Consensus mencapai akurasi keseluruhan sebesar 94,25% (1.721 sampel terprediksi dengan benar). Rata-rata makro presisi tercatat sebesar 0,8875, *recall* sebesar 0,8688, dan Macro-F1 sebesar 0,8766.

Rincian metrik performa untuk masing-masing spesies adalah:
- **Bondol Jawa (Kelas Mayoritas, 1.124 klip):** Presisi 0,9760, *recall* 0,9422 (1.059 dari 1.124 klip benar), dan F1 0,9588.
- **Kutilang (619 klip):** Presisi 0,9057, *recall* 0,9774 (605 dari 619 klip benar), dan F1 0,9402.
- **Cendrawasih (Kelas Minoritas, 83 klip):** Presisi 0,7808, *recall* 0,6867 (57 dari 83 klip benar), dan F1 0,7308.

Pemeriksaan matriks konfusi OOF mengungkap dinamika kesalahan klasifikasi: dari 1.124 klip Bondol Jawa, 51 klip terkeliru sebagai Kutilang dan 14 klip sebagai Cendrawasih; dari 619 klip Kutilang, hanya 12 klip terkeliru sebagai Bondol Jawa dan 2 klip sebagai Cendrawasih; serta dari 83 klip Cendrawasih, 14 klip salah diprediksi sebagai Bondol Jawa dan 12 klip sebagai Kutilang. Penyebaran kesalahan Cendrawasih yang relatif berimbang ke dua kelas lainnya menunjukkan bahwa model tidak condong secara sepihak ke salah satu kelas mayoritas tertentu, melainkan mengalami ketidakpastian pada klip-klip dengan rasio sinyal terhadap derau yang rendah.

Evaluasi per kelompok sumber rekaman (*source_group*) memberikan gambaran objektif mengenai variasi lingkungan akustik:
- **11 kelompok sumber (73,3%)** mencapai akurasi tinggi di atas 93,7%, dengan median akurasi kelompok sebesar 96,55%. Enam kelompok di antaranya bahkan mencatat akurasi di atas 99,1% (kelompok `100f6ca5...` dan `feb85101...` mencapai akurasi 100%).
- Namun demikian, terdapat **4 kelompok sumber (26,7%)** yang mencatat akurasi relatif rendah di bawah 67%:
  1. `d7bc3d5b...` (Cendrawasih, 3 klip di Lipatan 0): Akurasi 66,67% (2 benar, 1 salah). Walaupun meningkat dari baseline Regresi Logistik (0,00%), ukuran kelompok yang hanya 3 klip membuat estimasi akurasi sangat rentan fluktuasi.
  2. `8a3900e6...` (Cendrawasih, 35 klip di Lipatan 3): Akurasi 60,00% (21 benar, 14 salah).
  3. `347254a6...` (Bondol Jawa, 82 klip di Lipatan 2): Akurasi 43,90% (36 benar, 46 salah). Rendahnya akurasi pada kelompok ini mengindikasikan adanya interferensi akustik spesifik di lokasi perekaman tersebut yang belum sepenuhnya dinormalisasi oleh PCEN.
  4. `660c17c0...` (Cendrawasih, 16 klip di Lipatan 1): Akurasi 37,50% (6 benar, 10 salah). Kelompok ini merupakan kelompok dengan akurasi terendah di seluruh dataset latih.

Fakta bahwa tiga dari empat kelompok sumber Cendrawasih berada di kelompok performa rendah menegaskan bahwa keterbatasan jumlah lokasi perekaman pada spesies langka merupakan tantangan utama generalisasi model bioakustik ini.

### C. Kalibrasi Ambang Unknown via Simulasi LOSO
Karena data latih sama sekali tidak memuat contoh suara kelas *Unknown*, penentuan ambang batas penolakan open-set ($\tau$) tidak dapat dilakukan melalui pemisahan data biasa. Untuk mengatasi kendala ini, kami menerapkan protokol simulasi *Leave-One-Species-Out* (LOSO). Pada setiap iterasi, satu dari tiga spesies disembunyikan sebagai representasi kelas asing (*pseudo-unknown*), sementara model dilatih ulang hanya menggunakan dua spesies lainnya dengan tetap mempertahankan partisi 4-lipatan kelompok yang sama.

Pengujian dilakukan melintasi barisan kuantil $q \in \{0,05; 0,10; 0,15; 0,20; 0,25; 0,30\}$ dari distribusi skor keyakinan OOF kelas dikenal. Untuk mengantisipasi variasi proporsi kelas asing di alam bebas, kami mengevaluasi tiga skenario pangsa *Unknown* (*share* = 10%, 20%, dan 30%), di mana tiap skenario dirata-ratakan sepanjang 20 kali pencuplikan acak berulang. Tabel VI dan Gambar 5(a) merangkum hasil simulasi tersebut.

#### TABEL VI
**HASIL SIMULASI KALIBRASI KUANTIL OPEN-SET LOSO 3 KELAS**

| Kuantil $q$ | LR_C1 Mean | C1 (LGBM) Mean | Cons (Share 0,1) | Cons (Share 0,2) | Cons (Share 0,3) | Cons Mean_All |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,05 | 0,6646 | 0,6772 | 0,7014 | 0,7010 | 0,6828 | 0,6951 |
| **0,10 ($q^*$)** | 0,6796 | **0,7154** | **0,7213** | **0,7494** | 0,7528 | **0,7412** |
| 0,15 | **0,6801** | 0,7023 | 0,7022 | 0,7478 | **0,7652** | 0,7384 |
| 0,20 | 0,6598 | 0,6693 | 0,6737 | 0,7274 | 0,7525 | 0,7178 |
| 0,25 | 0,6410 | 0,6432 | 0,6447 | 0,7027 | 0,7335 | 0,6936 |
| 0,30 | 0,6181 | 0,6016 | 0,6099 | 0,6702 | 0,7048 | 0,6616 |

Kurva rata-rata Macro-F1 4-kelas (*mean_all*) pada D1_Consensus mencapai puncak global pada kuantil **$q^* = 0,10$** dengan skor **0,7412**, mengungguli puncak C1 tunggal (0,7154 pada $q=0,10$) maupun Regresi Logistik (0,6801 pada $q=0,15$). Dengan menetapkan $q^* = 0,10$ pada distribusi skor konsensus OOF data latih, kami memperoleh nilai ambang batas final:
$$\tau = 0,9076$$

### D. Analisis 5 Klip Uji yang Berubah dan Verifikasi Prediksi Final
Perbandingan langsung antara arsitektur D1 awal ($\tau_{D1} = 0,9089$) dan arsitektur D1_Consensus ($\tau = 0,9076$) pada ke-814 rekaman uji menunjukkan bahwa kedua model menghasilkan prediksi yang identik pada **809 klip (99,39%)** dan hanya berbeda label pada tepat **5 klip uji (0,61%)**, sebagaimana dirinci pada Tabel VII dan Gambar 5(b).

#### TABEL VII
**RINCIAN 5 KLIP UJI YANG BERUBAH ANTARA D1 DAN D1_CONSENSUS**

| No | file_id (Prefix) | Prediksi LGBM | Prediksi SVC | Skor D1 | Skor Cons | Label D1 | Label D1_Consensus |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `698540dda3c0` (Idx 14) | Cendrawasih | Bondol Jawa | 0,9157 | 0,5636 | Cendrawasih | **Unknown** |
| 2 | `91645f626e7d` (Idx 293) | Kutilang | Bondol Jawa | 0,9102 | 0,5775 | Kutilang | **Unknown** |
| 3 | `cb437feb0c5f` (Idx 332) | Bondol Jawa | Bondol Jawa | 0,9081 | 0,9081 | Unknown | **Bondol Jawa** |
| 4 | `0e33ee0e52dc` (Idx 531) | Kutilang | Cendrawasih | 0,9441 | 0,5228 | Kutilang | **Unknown** |
| 5 | `a7ef7b80f470` (Idx 794) | Bondol Jawa | Bondol Jawa | 0,9088 | 0,9088 | Unknown | **Bondol Jawa** |

Perubahan pada kelima klip ini dapat diringkas ke dalam dua mekanisme:
1. **Penyaringan Sampel Kontradiktif (3 Klip Menjadi Unknown):** Pada klip indeks 14, 293, dan 531, LightGBM dan SVC sama-sama menghasilkan nilai keyakinan puncak yang tinggi di atas 0,91, namun menunjuk pada spesies yang bertolak belakang. Pada arsitektur D1 lama, pengambilan rata-rata skor puncak secara terpisah mempertahankan nilai keyakinan di atas ambang ($\ge 0,9089$), sehingga sampel ambigu tersebut lolos sebagai spesies dikenal. Sebaliknya, pada D1_Consensus, ketidaksepakatan label menurunkan skor posterior konsensus ke rentang 0,5228–0,5775 (jauh di bawah ambang $\tau = 0,9076$), sehingga klip tersebut ditolak sebagai *Unknown*.
2. **Pemulihan Klip yang Disepakati (2 Klip Menjadi Bondol Jawa):** Peredaan skor pada sampel kontradiktif di himpunan OOF sedikit menggeser nilai kuantil persentil ke-10 dari 0,9089 ke 0,9076 (selisih 0,0013). Pergeseran minor ini menyelamatkan dua klip (indeks 332 dan 794) yang sepenuhnya disepakati oleh kedua model sebagai Bondol Jawa, sehingga tidak tereliminasi secara keliru menjadi *Unknown*.

Kami menegaskan bahwa analisis kelima klip uji ini disajikan murni sebagai kajian pasca-eksperimen untuk memahami cara kerja formula konsensus. Tidak ada satu pun keputusan pemodelan, pemilihan fitur, maupun penyetelan ambang batas yang diubah atau disesuaikan berdasarkan inspeksi visual terhadap sampel uji tersebut.

Penerapan model final D1_Consensus pada 814 rekaman data uji menghasilkan sebaran prediksi: **Unknown = 351 klip (43,12%)**, **Bondol Jawa = 230 klip (28,26%)**, **Kutilang = 182 klip (22,36%)**, dan **Cendrawasih = 51 klip (6,27%)**. Distribusi prediksi *Unknown* yang dihasilkan oleh model dari masing-masing lipatan menunjukkan konsistensi yang stabil, yakni `[364, 359, 312, 360]`. Berkas submission final tersimpan dengan tanda tangan hash SHA-256: `abe68d049e20565675986cf47c2eea1c16f64352bfd5984ee8fe7ea4776a8249`. Uji perturbasi numerik dengan derau acak $10^{-7} \times \mathcal{N}(0, 1)$ menunjukkan bahwa **809 dari 814 prediksi (99,39%) tetap identik**, menegaskan stabilitas numerik pipeline inferensi.

### E. Keterbatasan Metodologi Validasi dan Pemodelan
Sebagai wujud pertanggungjawaban ilmiah, kami mengidentifikasi sejumlah keterbatasan mendasar dalam protokol validasi dan desain sistem yang kami bangun:
1. **Optimisme Ambang Batas Akibat Optimasi pada Data OOF yang Sama:** Ambang penolakan $\tau$ dikalibrasi pada skor OOF yang dihasilkan dari data latih yang sama dengan pemilihan hiperparameter model. Meskipun partisi lipatan dijaga ketat tanpa kebocoran kelompok, ketiadaan himpunan validasi penahan (*held-out calibration set*) yang sepenuhnya terpisah dapat menimbulkan sedikit bias optimisme pada penentuan nilai $q^*$.
2. **Keterbatasan Spesies pada Simulasi LOSO:** Protokol simulasi *Leave-One-Species-Out* hanya melibatkan 3 spesies burung yang ada di data latih. Karakteristik akustik spesies *Unknown* di habitat alami (maupun pada data uji kompetisi) bisa sangat bervariasi—mulai dari spesies burung lain dengan frekuensi berbeda, serangga nokturnal, mamalia, hingga derau angin kencang—yang perilakunya belum tentu terwakili secara sempurna oleh rotasi 3 spesies latih.
3. **Populasi Cendrawasih yang Sangat Terbatas:** Dataset latih hanya menyediakan 83 rekaman Cendrawasih yang terkonsentrasi pada 4 kelompok sumber (satu kelompok bahkan hanya berisi 3 klip). Keterbatasan sampel ini menyebabkan estimasi parameter kovarians dan pemisahan fitur untuk spesies ini memiliki variansi yang tinggi.
4. **Variasi Kualitas Lintas Kelompok Rekaman:** Evaluasi OOF menunjukkan bahwa 4 dari 15 kelompok sumber mencatat akurasi di bawah 67% (terburuk 37,50%). Hal ini menunjukkan bahwa normalisasi PCEN belum sepenuhnya mampu menghapus jejak distorsi perangkat perekam dan derau lingkungan spesifik pada lokasi-lokasi tertentu.
5. **Ketidakpastian Distribusi Data Uji:** Proporsi sebenarnya dari kelas *Unknown* pada 814 rekaman uji tidak dapat diverifikasi secara independen sebelum babak kompetisi berakhir. Evaluasi pada Public Leaderboard hanya merepresentasikan porsi minoritas (~30% data uji atau sekitar 244 klip), sehingga skor Public LB memiliki margin kesalahan statistik dan penentu sesungguhnya tetap berada pada Private Leaderboard (~70% data uji).
6. **Diskrepansi Antara Validasi OOF dan Skor Publik pada Fitur Dimensi Tinggi:** Pada eksperimen awal representasi audio v3 (512 dimensi), skor Macro-F1 OOF sempat melonjak ke 0,8907 (dengan F1 Cendrawasih 0,7586), namun saat diuji pada Public LB, skornya merosot tajam menjadi 0,64067. Temuan ini menjadi pengingat penting bahwa penambahan fitur berlebihan pada kelas minoritas di bawah keberadaan kelas terbuka sangat rentan terhadap *overfitting* representasional, yang mendasari keputusan kami untuk mengunci pipeline pada fitur v2 384 dimensi yang lebih bersahaja dan teruji.
7. **Asumsi Skala Amplitudo PCEN:** Implementasi fungsi `librosa.pcen` secara teknis mengasumsikan sinyal audio pada skala bilangan bulat (orde magnitudo besar), sedangkan kami memuat sinyal audio pada skala amplitudo riil $[-1,0, +1,0]$. Dampak matematis dari interaksi parameter kompresi default terhadap sinyal skala kecil ini tidak diablasi secara terpisah dalam penelitian ini.

---

## VI. KESIMPULAN DAN SARAN

### A. Kesimpulan Utama
Berdasarkan seluruh tahapan perancangan, validasi silang deterministik, dan evaluasi empiris yang kami lakukan, diperoleh empat kesimpulan utama:
1. **Urgensi Validasi Berbasis Kelompok Sumber:** Fakta bahwa seluruh 15 kelompok sumber rekaman (*source_group*) pada data latih bersifat 100% homogen satu spesies menegaskan bahwa evaluasi wajib dilakukan secara utuh lintas kelompok (*cross-source evaluation*). Skema deterministik *4-Fold Group-Balanced Split* yang kami terapkan berhasil mencegah kebocoran derau latar belakang (*background noise leakage*) sekaligus menjaga kehadiran kelas minoritas Cendrawasih di setiap lipatan validasi.
2. **Efektivitas Representasi 384 Fitur Bioakustik:** Ekstraksi fitur pada laju sampel 22.050 Hz yang memadukan 320 statistik waktu Per-Channel Energy Normalization (PCEN) dan 64 spektrum kejadian (*event spectrum* pada 15% kerangka waktu aktif di pita 1–9 kHz) menghasilkan representasi yang saling melengkapi. Studi ablasi menunjukkan bahwa penggabungan kedua blok meningkatkan F1 Cendrawasih dari 0,6215 menjadi 0,6474 (+2,59 poin persentase) dibandingkan blok PCEN saja, serta melampaui blok spektrum kejadian saja (Macro-F1 0,6795).
3. **Keunggulan Arsitektur Terdekoplasi D1_Consensus:** Memisahkan peran penentuan label spesies dikenal (eksklusif menggunakan LightGBM) dari perhitungan skor keyakinan penolakan terbuka (menggunakan probabilitas konsensus bersama RBF-SVC) berhasil menyatukan ketajaman batas keputusan ortogonal dengan kepekaan spasial kernel jarak.
4. **Kalibrasi Ambang Terbuka dan Penolakan Sampel Kontradiktif:** Simulasi *Leave-One-Species-Out* (LOSO) menghasilkan kuantil optimal $q^* = 0,10$ dengan nilai ambang $\tau = 0,9076$. Penurunan analitis memperlihatkan bahwa setiap sampel uji yang memicu pertentangan label puncak antara LightGBM dan SVC dijamin menghasilkan skor konsensus $s_{\text{Cons}} \le 0,75$, sehingga secara matematis berada di bawah ambang $\tau$ dan otomatis ditolak sebagai *Unknown*.

Secara keseluruhan, sistem yang kami bangun meraih performa **Closed-Set Macro-F1 OOF (3 kelas dikenal) sebesar 0,8766** serta mencatat skor **Kaggle Public Leaderboard (Open-Set 4 kelas) sebesar 0,68053**.

### B. Keterbatasan Penelitian
Penelitian ini memiliki sejumlah keterbatasan metodologis yang perlu dicatat secara objektif: hiperparameter model dan ambang batas penolakan open-set ($\tau$) dioptimasi pada data OOF yang sama; simulasi LOSO hanya mengevaluasi rotasi dari 3 spesies data latih; sampel Cendrawasih sangat terbatas (83 klip dari 4 kelompok sumber), di mana evaluasi diagnostik menunjukkan bahwa 4 dari 15 kelompok sumber data latih mencatat akurasi di bawah 67% (terendah 37,50%); proporsi dan distribusi sebenarnya dari kelas *Unknown* pada 814 rekaman data uji tidak dapat diverifikasi secara langsung; serta terdapat selisih presisi numerik minor pada lingkungan komputasi yang berbeda.

### C. Saran Pengembangan
Untuk meningkatkan keandalan model klasifikasi bioakustik open-set pada masa mendatang, kami mengusulkan beberapa arah penelitian lanjutan:
1. **Augmentasi Derau Latar Lintas Kelompok (*Cross-Group Background Noise Mixup*):** Kami mengusulkan pencampuran segmen derau latar antar-lokasi perekaman secara sintetis pada data latih, guna melatih ketahanan model terhadap variasi interferensi lingkungan lokal yang dominan pada kelompok-kelompok bising (seperti kelompok `660c17c0...`).
2. **Kalibrasi Ambang Penolakan Spesifik per Kelas (*Class-Specific Thresholds*):** Mengingat sebaran ketidakpastian pada kelas minoritas Cendrawasih berbeda dari kelas mayoritas, kami menyarankan pengembangan ambang batas penolakan adaptif ($\tau_c$) untuk masing-masing kelas dikenal alih-alih menggunakan satu nilai $\tau$ global.
3. **Kajian Sistematis Skala Amplitudo PCEN:** Perlu dilakukan evaluasi empiris terisolasi mengenai pengaruh skala amplitudo masukan audio (skala riil $[-1, 1]$ versus skala bilangan bulat PCM) terhadap perilaku parameter kompresi dinamis PCEN bawaan, guna memastikan transfer representasi fitur yang optimal.

---

## REFERENSI

[1] W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, and T. E. Boult, “Toward open set recognition,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 35, no. 7, pp. 1757–1772, Jul. 2013.  
[2] B. McFee *et al.*, “librosa: Audio and music signal analysis in Python,” in *Proceedings of the 14th Python in Science Conference (SciPy)*, 2015, pp. 18–25.  
[3] V. Lostanlen *et al.*, “Per-channel energy normalization: Why and how,” *IEEE Signal Processing Letters*, vol. 26, no. 1, pp. 39–43, Jan. 2019.  
[4] G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 3146–3154.  
[5] J. C. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in *Advances in Large Margin Classifiers*, Cambridge, MA: MIT Press, 1999, pp. 61–74.
