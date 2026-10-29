# Step 00-03: Setup & Verifikasi Baseline Lokal
- ENV: `lokal`, ROOT_DATA: `kaggle` (1826 train audio, 814 test audio, sample_submission.csv terverifikasi).
- Fold 4-group-balanced terkunci disimpan di `outputs/folds.csv` (hash fold: `4fbbbd8a8453a89f017384527e783b36`, 0 grup multi-spesies).
- Ekstraksi fitur `v2` (384 dim) selesai dalam 63.29 detik dan di-cache ke `outputs/feats2_train.npy` `(1826, 384)` serta `outputs/feats2_test.npy` `(814, 384)`, bebas NaN/Inf.
