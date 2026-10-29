# Prereg Step 06-07 (ditulis 2026-10-20, SEBELUM menjalankan eksperimen)

## 1. Status angka acuan
- Angka acuan lama (v2 0.870; ablasi 0.850/0.576; simulasi q 0.661/0.690/0.693)
  TIDAK dapat direproduksi dan TIDAK dipakai di laporan.
- Baseline resmi: v2_current = StandardScaler + LR(C=1, balanced, max_iter=3000)
  pada fitur v2 (384 dim). Macro-F1 pooled OOF di Kaggle = 0.8484 (lokal 0.8508).
- F1 per kelas baseline: Kaggle = 0.9586 / 0.6474 / 0.9391 (Bondol Jawa / Cendrawasih / Kutilang; lokal = 0.9581 / 0.6552 / 0.9391); akurasi sumber terburuk: 0.0000 (grup d7bc3d5b... 0/3; grup kedua terburuk 660c17c0... = 0.3125); median sumber: 0.9756; AUROC softmax: 0.8462 (lokal C=1.0; Kaggle C=0.03 = 0.8440).
- Versi pustaka (Kaggle Docker Image v28755): librosa 0.11.0, sklearn 1.6.1, numpy 2.1.3, soundfile 0.13.1 (default Kaggle image), lightgbm 4.5.0 (default Kaggle image) | (Lokal Python 3.14: librosa 1.0.0, sklearn 1.9.0, numpy 2.5.2, soundfile 0.14.0, lightgbm 4.7.0).

## 2. Protokol tetap
- seed=42, folds.csv terkunci (4-fold group-balanced per source_group), tanpa perubahan.
- Semua fit (scaler, model, PCA/jarak OOD) hanya di fold training.
- Tidak ada penyetelan memakai Public LB atau statistik/jumlah prediksi test.

## 3. Konfigurasi (total 5 run, tidak ditambah)
Eksperimen 1 - Perbandingan classifier (fitur v2_current):
  C1: LightGBM (hyperparameter default yang dicatat di sini: n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced", random_state=42, tanpa tuning)
  C2: SVC(RBF, C=3, gamma="scale", probability=True, class_weight="balanced", random_state=42)
  C3: Fusi C1+C2 = rata-rata sederhana probabilitas (bobot 0.5/0.5, TIDAK dicari)
Eksperimen 2 - Windowing:
  W1: jendela 4 detik, hop 2 detik, fitur v2 per jendela, classifier = LR baseline
  Aturan: jika jendela terakhir tidak mencapai akhir klip, tambahkan satu jendela
  yang berakhir tepat di akhir klip. Klip 5 detik -> 2 jendela (0-4 dan 1-5).
  Semua jendela ikut fold klipnya. sample_weight = 1/jumlah jendela klip.
  Agregasi = rata-rata probabilitas jendela per klip; metrik dihitung PER KLIP.
Run gabungan (C3 atau classifier terbaik + W1): HANYA 1 kali dan HANYA jika
  keduanya lolos kriteria sendiri-sendiri. Jika tidak, tidak dijalankan.

## 4. Kriteria keputusan (semua harus terpenuhi vs v2_current)
  a. macro-F1 pooled OOF (3 kelas) naik >= 0.02
  b. akurasi sumber terburuk tidak turun
  c. AUROC softmax (simulasi Unknown) tidak turun
Jika ada yang gagal, pertahankan v2_current. Semua hasil dilaporkan, termasuk yang kalah.

## 5. Kalibrasi Unknown (B.3), dilakukan ulang untuk model yang dipilih
- Simulasi leave-one-species-out DENGAN melatih ulang model tanpa satu spesies
  (hanya 2 kelas known tersisa), share Unknown 10/20/30%.
- Grid q ditetapkan di muka: {0.05, 0.10, 0.15, 0.20, 0.25, 0.30}.
- Aturan pemilihan: q dengan rata-rata macro-F1 simulasi tertinggi di 3 share.
- Jumlah Unknown di test hanya dilaporkan, TIDAK dipakai untuk memilih q.
- Keterbatasan (masuk laporan): hanya 3 spesies; Cendrawasih 83 klip / 4 grup.

## 6. Pemilihan submission akhir
Hanya berdasar kriteria OOF di atas. submission.csv dan notebook final berasal dari run yang sama.
