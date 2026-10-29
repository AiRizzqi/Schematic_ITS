# BAGIAN VI: KESIMPULAN DAN SARAN

Bagian ini merangkum temuan utama penelitian, evaluasi capaian model, tinjauan keterbatasan metodologi, serta saran pengembangan untuk penelitian klasifikasi bioakustik terbuka selanjutnya.

---

## A. Kesimpulan Utama

Berdasarkan seluruh tahapan perancangan, validasi silang deterministik, dan evaluasi empiris yang kami lakukan, diperoleh empat kesimpulan utama:

1. **Urgensi Validasi Berbasis Kelompok Sumber:** Fakta bahwa seluruh 15 kelompok sumber rekaman (*source_group*) pada data latih bersifat 100% homogen satu spesies menegaskan bahwa evaluasi wajib dilakukan secara utuh lintas kelompok (*cross-source evaluation*). Skema deterministik *4-Fold Group-Balanced Split* yang kami terapkan berhasil mencegah kebocoran derau latar belakang (*background noise leakage*) sekaligus menjaga kehadiran kelas minoritas Cendrawasih di setiap lipatan validasi.
2. **Efektivitas Representasi 384 Fitur Bioakustik:** Ekstraksi fitur pada laju sampel 22.050 Hz yang memadukan 320 statistik waktu Per-Channel Energy Normalization (PCEN) dan 64 spektrum kejadian (*event spectrum* pada 15% kerangka waktu aktif di pita 1–9 kHz) menghasilkan representasi yang saling melengkapi. Studi ablasi menunjukkan bahwa penggabungan kedua blok meningkatkan F1 Cendrawasih dari 0,6215 menjadi 0,6474 (+2,59 poin persentase) dibandingkan blok PCEN saja, serta melampaui blok spektrum kejadian saja (Macro-F1 0,6795).
3. **Keunggulan Arsitektur Terdekoplasi D1_Consensus:** Memisahkan peran penentuan label spesies dikenal (eksklusif menggunakan LightGBM) dari perhitungan skor keyakinan penolakan terbuka (menggunakan probabilitas konsensus bersama RBF-SVC) berhasil menyatukan ketajaman batas keputusan ortogonal dengan kepekaan spasial kernel jarak.
4. **Kalibrasi Ambang Terbuka dan Penolakan Sampel Kontradiktif:** Simulasi *Leave-One-Species-Out* (LOSO) menghasilkan kuantil optimal $q^* = 0,10$ dengan nilai ambang $\tau = 0,9076$. Penurunan analitis memperlihatkan bahwa setiap sampel uji yang memicu pertentangan label puncak antara LightGBM dan SVC dijamin menghasilkan skor konsensus $s_{\text{Cons}} \le 0,75$, sehingga secara matematis berada di bawah ambang $\tau$ dan otomatis ditolak sebagai *Unknown*.

Secara keseluruhan, sistem yang kami bangun meraih performa **Closed-Set Macro-F1 OOF (3 kelas dikenal) sebesar 0,8766** serta mencatat skor **Kaggle Public Leaderboard (Open-Set 4 kelas) sebesar 0,68053**.

---

## B. Keterbatasan Penelitian

Penelitian ini memiliki sejumlah keterbatasan metodologis yang perlu dicatat secara objektif:
- Hiperparameter model dan ambang batas penolakan open-set ($\tau$) dioptimasi pada data OOF yang sama, sehingga berpotensi membawa sedikit optimisme ambang batas.
- Simulasi LOSO hanya mengevaluasi rotasi dari 3 spesies data latih, yang belum tentu mencerminkan seluruh keanekaragaman akustik spesies asing di data uji.
- Sampel Cendrawasih sangat terbatas (83 klip dari 4 kelompok sumber), di mana evaluasi diagnostik menunjukkan bahwa 4 dari 15 kelompok sumber data latih mencatat akurasi di bawah 67% (terendah 37,50%).
- Proporsi dan distribusi sebenarnya dari kelas *Unknown* pada 814 rekaman data uji tidak dapat diverifikasi secara langsung, serta terdapat selisih presisi numerik minor pada lingkungan komputasi yang berbeda.

---

## C. Saran Pengembangan

Untuk meningkatkan keandalan model klasifikasi bioakustik open-set pada masa mendatang, kami mengusulkan beberapa arah penelitian lanjutan:

1. **Augmentasi Derau Latar Lintas Kelompok (*Cross-Group Background Noise Mixup*):** Kami mengusulkan pencampuran segmen derau latar antar-lokasi perekaman secara sintetis pada data latih, guna melatih ketahanan model terhadap variasi interferensi lingkungan lokal yang dominan pada kelompok-kelompok bising (seperti kelompok `660c17c0...`).
2. **Kalibrasi Ambang Penolakan Spesifik per Kelas (*Class-Specific Thresholds*):** Mengingat sebaran ketidakpastian pada kelas minoritas Cendrawasih berbeda dari kelas mayoritas, kami menyarankan pengembangan ambang batas penolakan adaptif ($\tau_c$) untuk masing-masing kelas dikenal alih-alih menggunakan satu nilai $\tau$ global.
3. **Kajian Sistematis Skala Amplitudo PCEN:** Perlu dilakukan evaluasi empiris terisolasi mengenai pengaruh skala amplitudo masukan audio (skala riil $[-1, 1]$ versus skala bilangan bulat PCM) terhadap perilaku parameter kompresi dinamis PCEN bawaan, guna memastikan transfer representasi fitur yang optimal.

---

### Daftar Pemeriksaan [PERIKSA]
- `[PERIKSA: Bobot Skor Konsensus Simetris]` Bobot probabilitas fusi konsensus $0,5 + 0,5$ ditetapkan secara apriori; eksplorasi pembobotan asimetris berbasis ketidakpastian model dapat menjadi topik penelitian tersendiri.
- `[PERIKSA: Keberadaan Derau Non-Biologis]` Potensi kehadiran derau antropogenik murni (misalnya suara kendaraan atau peralatan mekanis) pada kelas Unknown di data uji belum dianalisis secara terpisah dari derau alamiah hutan.
