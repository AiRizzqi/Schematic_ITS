import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

SEED = 42
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')

oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))

for tr, va in folds:
    sc = StandardScaler().fit(X_v2_tr[tr])
    X_tr, X_va = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va])
    c1 = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr, y[tr])
    c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
    oof_lgbm[va] = c1.predict_proba(X_va)
    oof_svc[va]  = c2.predict_proba(X_va)

oof_sc_d1 = 0.5 * oof_lgbm.max(1) + 0.5 * oof_svc.max(1)

for c in classes:
    mask = (y == c)
    print(f"\n--- Class: {c} (n={mask.sum()}) ---")
    print(f"LGBM max prob quantiles (10, 25, 50, 75, 90): {np.percentile(oof_lgbm[mask].max(1), [10, 25, 50, 75, 90]).round(4)}")
    print(f"SVC  max prob quantiles (10, 25, 50, 75, 90): {np.percentile(oof_svc[mask].max(1), [10, 25, 50, 75, 90]).round(4)}")
    print(f"D1 score quantiles      (10, 25, 50, 75, 90): {np.percentile(oof_sc_d1[mask], [10, 25, 50, 75, 90]).round(4)}")
