import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, precision_score, recall_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(Path('kaggle') / 'sample_submission.csv', keep_default_na=False)
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_v2_te = np.load(OUTPUT_DIR / 'feats2_test.npy')
X_ex_tr = np.load(OUTPUT_DIR / 'feats3_extra_train.npy')
X_ex_te = np.load(OUTPUT_DIR / 'feats3_extra_test.npy')
X_512_tr = np.hstack([X_v2_tr, X_ex_tr[:, :64], X_ex_tr[:, 128:192]])
X_512_te = np.hstack([X_v2_te, X_ex_te[:, :64], X_ex_te[:, 128:192]])

# 1. Inspect OOF confidence distribution per class on 4-fold CV!
oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))
for tr, va in folds:
    sc = StandardScaler().fit(X_v2_tr[tr])
    X_tr, X_va = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va])
    c1 = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y[tr])
    c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
    oof_lgbm[va] = c1.predict_proba(X_va)
    oof_svc[va]  = c2.predict_proba(X_va)

oof_pred_c1 = classes[oof_lgbm.argmax(axis=1)]
oof_score_c1 = oof_lgbm.max(axis=1)
oof_score_d1 = 0.5 * oof_lgbm.max(axis=1) + 0.5 * oof_svc.max(axis=1)

print("=== DIAGNOSIS 1: PROPORSI SAMPEL KNOWN YANG TERTOLAK SEBAGAI UNKNOWN PADA OOF (q* = 0.10) ===")
for name, sc in [('C1 (max LGBM)', oof_score_c1), ('D1 (0.5*LGBM + 0.5*SVC)', oof_score_d1)]:
    tau = np.quantile(sc, 0.10)
    rej = (sc < tau)
    print(f"\nModel: {name} | Global tau (q=0.10) = {tau:.4f}")
    for c in classes:
        mask_c = (y == c)
        rej_c = rej[mask_c].mean()
        # Among correctly classified samples of class c, how many get rejected as Unknown?!
        corr_c = (y == c) & (oof_pred_c1 == c)
        rej_corr_c = rej[corr_c].mean()
        print(f"  - True {c:12s} (n={mask_c.sum():4d}): {rej[mask_c].sum():3d} rejected ({rej_c*100:5.1f}%) | Of correct {c} ({corr_c.sum():4d}): {rej[corr_c].sum():3d} rejected ({rej_corr_c*100:5.1f}%)!")

    # What happens to the 3 Known classes' F1 on OOF AFTER applying the global Unknown threshold tau?!
    oof_after_rej = np.where(rej, 'Unknown', oof_pred_c1)
    for c in classes:
        tp = np.sum((y == c) & (oof_after_rej == c))
        fp = np.sum((y != c) & (oof_after_rej == c))
        fn = np.sum((y == c) & (oof_after_rej != c))
        f1_c = 2*tp / (2*tp + fp + fn)
        print(f"  -> OOF Known F1 for {c:12s} AFTER global rejection: {f1_c:.4f} (TP={tp}, FP={fp}, FN={fn})")
