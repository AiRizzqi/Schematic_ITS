# Step 08c (Post-Audit): Evaluasi Empiris & Penguncian Kembali Fitur v2 (384 dim)
- Hasil uji Public LB `D1_DualSpace_v3` (`v3_512`) = **0.64067** (turun dari `D1_v2` **0.67993**, meskipun hanya 31/814 klip yang berubah).
- **Analisis Akar Masalah (Bukti Penting untuk Laporan Bab 3 & Bab 5):**
  1. Pada fitur `v3_512`, *Recall* `Cendrawasih` di OOF memang naik (`68.7% -> 79.5%`), tetapi **Presisi `Cendrawasih` turun dari `78.1%` (`v2`) ke `72.5%` (`v3_512`)**, dan skor Open-Set `v3_512` memiliki AUROC lebih rendah (`0.8934` vs `0.9077` pada `v2`).
  2. Akibatnya pada data Test (yang mengandung proporsi `Unknown` signifikan), pencampuran skor `v3_512` menarik **8 klip `Unknown` menjadi *False Positive* `Cendrawasih`** dan membuang **3 klip `Cendrawasih`**. Karena populasi `Cendrawasih` sangat kecil (~4.5% data, ~8 klip di 30% Public LB) namun berbobot 25% di Macro-F1, perubahan beberapa klip `Cendrawasih` tersebut menggeser skor Macro-F1 sebesar `-0.039`.
- **Keputusan Metodologis:**
  - Sesuai Kriteria Keputusan dan komitmen awal (mengunci B.2 pada `v2` 384 dim), `v3_512` **ditolak untuk pipeline final** (tetap dilaporkan secara jujur di laporan sebagai studi ablasi negatif yang membuktikan bahaya *dimensionality expansion* pada kelas minoritas di bawah kontaminasi *open-set*).
  - Pipeline dikembalikan ke **`D1_v2` (`LB = 0.67993`)** pada fitur `v2 (384 dim)` terkunci.
