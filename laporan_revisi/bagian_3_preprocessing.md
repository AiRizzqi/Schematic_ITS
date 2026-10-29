# BAGIAN III: PREPROCESSING AUDIO DAN REKAYASA FITUR

Bagian ini menguraikan tahapan pra-pemrosesan sinyal suara mentah, transformasi spektrogram ternormalisasi PCEN, formulasi matematis komposisi 384 fitur audio, verifikasi determinisme komputasi, serta hasil studi ablasi blok fitur pada lipatan validasi terkunci.

---

## A. Pembersihan Sinyal, Resampling, dan Normalisasi Spektrogram PCEN

Rekaman audio lapangan yang disediakan dalam kompetisi memiliki format gelombang tak terkompresi beresolusi 48 kHz, stereo, dengan kedalaman 24-bit PCM. Untuk mengurangi beban komputasi sekaligus menyeragamkan representasi akustik, fungsi `extract_features_v2` pada Sel 5 di notebook menjalankan tahapan pra-pemrosesan awal berikut:

1. **Penyelarasan Kanal dan Laju Sampel:** Audio dimuat sebagai kanal tunggal (*mono = True*) dengan merata-ratakan kedua kanal stereo, lalu diturunkan laju sampelnya (*resampling*) menjadi:
   $$sr = 22.050\text{ Hz}$$
   Berdasarkan teorema pencuplikan Nyquist-Shannon, laju sampel ini menetapkan batas frekuensi analisis tertinggi pada $f_{\max} = sr/2 = 11.025\text{ Hz}$, yang mencakup seluruh rentang spektrum kicauan burung pengicau di alam liar. Apabila panjang berkas audio kurang dari langkah pergeseran jendela (*hop length* = 256 sampel), sinyal diberi bantalan nol (*zero-padding*) hingga mencapai panjang minimum 256 sampel.
2. **Spektrogram Mel Magnitudo Linier:** Sinyal waktu ditransformasikan ke domain waktu-frekuensi menggunakan Short-Time Fourier Transform (STFT) yang diproyeksikan ke skala frekuensi pendengaran Mel. Konfigurasi yang kami gunakan mencakup:
   - Ukuran jendela FFT: $n\_fft = 2.048$ sampel (~92,9 ms pada 22.050 Hz).
   - Jarak pergeseran antar-jendela: $hop\_length = 256$ sampel (~11,6 ms, menghasilkan tumpang tindih jendela sebesar 87,5%).
   - Jumlah pita filter frekuensi Mel: $n\_mels = 64$ pita pada rentang 0 hingga 11.025 Hz.
   - Eksponen daya: $power = 1,0$ (menghasilkan matriks magnitudo linier $\mathbf{S} \in \mathbb{R}^{64 \times T}$, bukan spektrogram daya kuadrat).
3. **Normalisasi Energi per Kanal (PCEN):** Pada rekaman bioakustik luar ruangan, spektrogram Log-Mel konvensional sering mengalami distorsi akibat derau stasioner lingkungan berenergi tinggi (seperti desis angin, aliran air, atau dengung serangga malam). Untuk meredam gangguan tersebut, kami menerapkan transformasi *Per-Channel Energy Normalization* (PCEN) melalui fungsi `librosa.pcen`:
   $$\text{PCEN}(t, f) = \left[ \frac{S(t, f)}{(\epsilon + M(t, f))^\alpha} + \delta \right]^r - \delta^r$$
   dengan $S(t, f)$ menyatakan magnitudo linier pada kerangka waktu $t$ dan pita frekuensi Mel $f$. Penaksir aras derau latar $M(t, f)$ dihitung menggunakan filter perata autoregresif berorde satu:
   $$M(t, f) = (1 - s) M(t - 1, f) + s \cdot S(t, f)$$
   Pembagian terhadap penaksir derau $M(t, f)$ berfungsi sebagai pengatur penguatan otomatis (*automatic gain control*) yang meredam komponen energi konstan dan mempertegas transien kicauan burung yang muncul mendadak.

> **Catatan Implementasi PCEN:** Secara konseptual dan dalam dokumentasi pustaka `librosa`, fungsi PCEN diasumsikan menerima sinyal audio pada skala bilangan bulat (orde magnitudo integer 16-bit atau 32-bit). Sementara itu, fungsi pemuatan audio `librosa.load` secara bawaan menormalkan gelombang suara ke rentang amplitudo riil $[-1,0, +1,0]$, sehingga magnitudo Mel $S(t, f)$ berada pada skala desimal kecil ($10^{-4}$ hingga $1,0$). Fungsi `extract_features_v2` menerapkan parameter bawaan PCEN (`gain=0.98`, `bias=2.0`, `power=0.5`, `eps=1e-6`) langsung pada sinyal berskala $[-1, 1]$ tanpa pengali skala amplitudo tambahan. Pengaruh perbedaan skala masukan ini terhadap efektivitas kompresi dinamis PCEN tidak kami ablasi secara terpisah dalam penelitian ini.

---

## B. Komposisi Vektor 384 Fitur

Durasi rekaman audio di lapangan sangat bervariasi (antara 5 hingga 15 detik), di mana kicauan burung kerap kali hanya berlangsung singkat di sebagian kecil kerangka waktu. Pengambilan nilai rata-rata sederhana di sepanjang rekaman berisiko menenggelamkan ciri khas vokal burung ke dalam derau hening. Oleh karena itu, kami merancang representasi **384 dimensi bertipe `float32`** yang menggabungkan dua blok informasi komplementer:

### 1. Blok Ringkasan Statistik PCEN (320 Fitur, Indeks 0–319)
Untuk setiap pita dari ke-64 pita Mel pada matriks PCEN berukuran $(64 \times T)$, dihitung lima metrik statistik deskriptif di sepanjang sumbu waktu (*axis = 1*):
- **Nilai Rata-rata (*mean*):** Menggambarkan profil sebaran energi spektral dasar (64 fitur).
- **Simpangan Baku (*std*):** Mengukur variasi dinamika modulasi temporal pada masing-masing pita (64 fitur).
- **Persentil ke-90 (*p90*):** Menangkap batas energi pada saat burung sedang aktif bersuara (64 fitur).
- **Persentil ke-99 (*p99*):** Menaksir puncak intensitas kicauan yang tahan terhadap pencilan ekstrem (64 fitur).
- **Nilai Maksimum (*max*):** Menandai amplitudo puncak absolut kicauan pada pita frekuensi terkait (64 fitur).

Kelima ringkasan statistik ini menghasilkan vektor berukuran $64 \times 5 = \mathbf{320\text{ dimensi}}$.

### 2. Blok Spektrum Kejadian (*Event Spectrum*, 64 Fitur, Indeks 320–383)
Blok kedua dirancang untuk menangkap bentuk spektrum frekuensi persis pada saat aktivitas vokal burung sedang berlangsung, dengan mengisolasi kerangka waktu berenergi tinggi:
- **Penentuan Pita Frekuensi Vokal:** Kami menghitung frekuensi tengah dari ke-64 pita Mel menggunakan fungsi `librosa.mel_frequencies(n_mels=64, fmin=0, fmax=11025)`. Selanjutnya, dipilih indeks pita Mel yang frekuensi tengahnya berada pada rentang vokal utama burung:
  $$\text{band}_{1-9\text{k}} = \{ f \mid 1.000\text{ Hz} \le \text{mel\_frequencies}(f) \le 9.000\text{ Hz} \}$$

> **Catatan Kisi Frekuensi Mel:** Perlu dicatat bahwa titik-titik frekuensi tengah pada skala Mel terdistribusi secara diskret dan nonlinier. Oleh sebab itu, rentang 1.000–9.000 Hz dalam implementasi kode merupakan pendekatan pita diskret terdekat (*closest bin approximation*), bukan filter analog berbatas potong tajam (*ideal bandpass filter*).

- **Penjumlahan Energi Pita Vokal:** Pada setiap kerangka waktu $t$, energi PCEN pada pita 1–9 kHz dijumlahkan untuk membentuk kurva deteksi energi:
  $$E_{1-9\text{k}}(t) = \sum_{f \in \text{band}_{1-9\text{k}}} \text{PCEN}(f, t)$$
- **Pencuplikan 15% Kerangka Waktu Terkuat:** Kami menentukan ambang pencuplikan sebanyak $K$ kerangka waktu teratas:
  $$K = \max\left(1, \left\lceil 0,15 \times T \right\rceil\right)$$
  dan memilih himpunan indeks kerangka waktu $\mathcal{T}_{\text{top}}$ yang memiliki nilai $E_{1-9\text{k}}(t)$ terbesar.
- **Rata-rata Spektral Kejadian:** Nilai PCEN pada seluruh 64 pita Mel dirata-ratakan khusus pada kerangka waktu aktif $\mathcal{T}_{\text{top}}$ tersebut:
  $$\mathbf{e}_{\text{evt}}(f) = \frac{1}{K} \sum_{t \in \mathcal{T}_{\text{top}}} \text{PCEN}(f, t), \quad f \in \{0, 1, \dots, 63\}$$
  menghasilkan vektor spektrum kejadian berdimensi **64 fitur**.

Penggabungan blok statistik (320 fitur) dan blok kejadian (64 fitur) menghasilkan vektor utuh berukuran **384 dimensi** sebagaimana dirinci pada Tabel II.

### TABEL II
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

---

## C. Verifikasi Determinisme Ekstraksi dan Pemeriksaan Diagnostik

Ekstraksi fitur secara paralel terhadap 1.826 berkas latih dan 814 berkas uji pada Sel 6 notebook selesai dalam waktu **62,31 detik**. Proses ini menghasilkan matriik fitur latih berukuran $(1.826 \times 384)$ dan matriks fitur uji berukuran $(814 \times 384)$ tanpa ada nilai yang hilang (0 NaN dan 0 Inf). 

Untuk memastikan keandalan numerik ekstraksi, kami melakukan serangkaian pengujian diagnostik pada Sel 6 dan Sel 9 notebook:
1. **Uji Determinisme Berulang:** Ekstraksi ulang terhadap 20 berkas audio acak (`SEED = 42`) menghasilkan selisih absolut maksimum sebesar **$1,19 \times 10^{-7}$**. Selisih yang sangat kecil ini berada di batas presisi *floating point single-precision* (jauh di bawah ambang toleransi $10^{-5}$), mengonfirmasi bahwa ekstraksi berjalan sepenuhnya deterministik.
2. **Kesehatan Kolom Spektrum Kejadian:** Dari ke-64 fitur kejadian, tercatat **0 kolom yang konstan** (seluruh pita memiliki simpangan baku positif). Nilai korelasi linear maksimum antara fitur kejadian dengan fitur rata-rata PCEN global adalah **0,9231**. Hal ini menunjukkan bahwa blok spektrum kejadian membawa informasi baru yang tidak sepenuhnya redundan terhadap rata-rata global.

---

## D. Studi Ablasi Blok Fitur Resmi pada Lipatan Terkunci

Untuk mengevaluasi kontribusi masing-masing blok fitur secara objektif, Sel 9 di notebook menjalankan studi ablasi resmi pada partisi 4-lipatan kelompok yang sama (`outputs/folds.csv`). Pengujian dilakukan menggunakan model tolok ukur terstandardisasi `StandardScaler` dan `LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)`. Hasil ablasi disajikan pada Tabel III.

### TABEL III
**HASIL STUDI ABLASI BLOK FITUR PADA LIPATAN VALIDASI TERKUNCI (OUTPUT SEL 9 NOTEBOOK)**

| Konfigurasi Representasi | Dimensi | F1 Bondol Jawa | F1 Cendrawasih | F1 Kutilang | Closed Macro-F1 | Status Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **PCEN Saja** | 320 | 0,9537 | 0,6215 | 0,9426 | 0,8393 | Baseline ringkasan statistik global |
| **Kejadian Saja** | 64 | 0,8716 | 0,3082 | 0,8588 | 0,6795 | Buruk tanpa konteks temporal global |
| **Gabungan v2** | **384** | **0,9586** | **0,6474** | **0,9391** | **0,8484\*** | **Diterima (+2,59 poin pada Cendrawasih)** |

*\*Catatan: Pada evaluasi awal bertipe presisi float32 (Sel 9) model mencatat Macro-F1 0,8484; saat dievaluasi menggunakan presisi float64 pada Sel 10–11 bernilai 0,8508.*

Hasil studi ablasi mengungkap temuan penting mengenai karakteristik kedua blok fitur:
- **Kelemahan Spektrum Kejadian Tunggal:** Penggunaan 64 fitur spektrum kejadian saja menghasilkan Macro-F1 yang sangat rendah (0,6795), terutama disebabkan oleh anjloknya F1 Cendrawasih ke 0,3082. Hal ini menunjukkan bahwa spektrum 15% kerangka waktu aktif saja tidak cukup untuk membedakan spesies jika kehilangan informasi durasi dan variasi modulasi temporal global yang tersimpan pada simpangan baku dan persentil.
- **Sinergi Positif pada Gabungan v2:** Penggabungan blok statistik PCEN (320 dimensi) dan blok spektrum kejadian (64 dimensi) meningkatkan Macro-F1 dari 0,8393 menjadi **0,8484** (+0,0091). Peningkatan performa ini didorong kuat oleh lonjakan F1 pada kelas minoritas Cendrawasih, yakni naik dari 0,6215 ke **0,6474** (+0,0259 atau **+2,59 poin persentase**). 

Bukti empiris ini menegaskan bahwa blok spektrum kejadian berhasil memperjelas profil vokal kicauan burung yang sesaat tanpa mengaburkan konteks latar belakang, sehingga vektor gabungan 384 dimensi resmi kami tetapkan sebagai representasi final seluruh eksperimen pemodelan.

---

### Daftar Pemeriksaan [PERIKSA]
- `[PERIKSA: Dampak Skala Amplitudo PCEN]` Pustaka librosa dirancang dengan asumsi masukan skala integer, sementara pemuatan audio menghasilkan amplitudo [-1, 1]. Parameter default PCEN diterapkan langsung tanpa pengali skala; pengaruh matematis dari interaksi ini tidak diuji secara empiris.
- `[PERIKSA: Perkiraan Kisi Frekuensi Mel]` Pemilihan batas 1.000–9.000 Hz merupakan perkiraan bin diskret terdekat pada 64 filter Mel (`mel_frequencies`), bukan filter pita tajam analog.
