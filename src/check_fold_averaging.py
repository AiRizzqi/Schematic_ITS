import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

SEED = 42
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(Path('kaggle') / 'sample_submission.csv', keep_default_na=False)
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_v2_te = np.load(OUTPUT_DIR / 'feats2_test.npy')

# 1. 4-Fold OOF and Fold-Averaged Test Predictions
oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))

te_lgbm_folds = np.zeros((4, len(X_v2_te), 3))
te_svc_folds  = np.zeros((4, len(X_v2_te), 3))

for k, (tr, va) in enumerate(folds):
    sc = StandardScaler().fit(X_v2_tr[tr])
    Xtr_k, Xva_k = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va])
    Xte_k = sc.transform(X_v2_te)
    
    c1 = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(Xtr_k, y[tr])
    c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(Xtr_k, y[tr])
    
    oof_lgbm[va] = c1.predict_proba(Xva_k)
    oof_svc[va]  = c2.predict_proba(Xva_k)
    
    te_lgbm_folds[k] = c1.predict_proba(Xte_k)
    te_svc_folds[k]  = c2.predict_proba(Xte_k)

# 2. Full-Fit Test Predictions (What D1 currently does)
sc_full = StandardScaler().fit(X_v2_tr)
Xtr_f, Xte_f = sc_full.transform(X_v2_tr), sc_full.transform(X_v2_te)
full_lgbm = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(Xtr_f, y)
full_svc  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(Xtr_f, y)

p_te_full_lgbm = full_lgbm.predict_proba(Xte_f)
p_te_full_svc  = full_svc.predict_proba(Xte_f)

# Fold-averaged probabilities
p_te_avg_lgbm = te_lgbm_folds.mean(axis=0)
p_te_avg_svc  = te_svc_folds.mean(axis=0)

oof_sc = 0.5 * oof_lgbm.max(1) + 0.5 * oof_svc.max(1)
tau_10 = np.quantile(oof_sc, 0.10)

# Full-fit test score (D1 current)
te_sc_full = 0.5 * p_te_full_lgbm.max(1) + 0.5 * p_te_full_svc.max(1)
pred_full = np.where(te_sc_full < tau_10, 'Unknown', classes[p_te_full_lgbm.argmax(1)])

# Fold-averaged test score
te_sc_avg = 0.5 * p_te_avg_lgbm.max(1) + 0.5 * p_te_avg_svc.max(1)
pred_avg = np.where(te_sc_avg < tau_10, 'Unknown', classes[p_te_avg_lgbm.argmax(1)])

# Fold-averaged test score with fold-averaged score per fold
te_sc_per_fold = (0.5 * te_lgbm_folds.max(2) + 0.5 * te_svc_folds.max(2)).mean(axis=0)
pred_per_fold = np.where(te_sc_per_fold < tau_10, 'Unknown', classes[p_te_avg_lgbm.argmax(1)])

sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")
print(f"tau (q=0.10) = {tau_10:.4f}")
print("D1 current (Full-fit) :", pd.Series(pred_full).value_counts().to_dict())
print("D1 Fold-averaged      :", pd.Series(pred_avg).value_counts().to_dict())
print("D1 Per-fold averaged  :", pd.Series(pred_per_fold).value_counts().to_dict())

diff_full_avg = (pred_full != pred_avg).sum()
print(f"\nDifferences between Full-fit and Fold-averaged: {diff_full_avg} clips")
if diff_full_avg > 0:
    print(pd.crosstab(pd.Series(pred_full, name='Full_fit'), pd.Series(pred_avg, name='Fold_avg')))
