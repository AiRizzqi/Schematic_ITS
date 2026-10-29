import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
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

X_448_tr = np.hstack([X_v2_tr, X_ex_tr[:, 128:192]])
X_448_te = np.hstack([X_v2_te, X_ex_te[:, 128:192]])
X_512_tr = np.hstack([X_v2_tr, X_ex_tr[:, :64], X_ex_tr[:, 128:192]])
X_512_te = np.hstack([X_v2_te, X_ex_te[:, :64], X_ex_te[:, 128:192]])

def fit_pred_models(X_tr_raw, y_tr, X_ev_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_ev_raw)
    
    uniq_cls = np.unique(y_tr)
    cls_map = {c: i for i, c in enumerate(uniq_cls)}
    y_tr_idx = np.array([cls_map[c] for c in y_tr])
    counts = pd.Series(y_tr).value_counts()
    sw = np.array([len(y_tr) / (len(uniq_cls) * counts[c]) for c in y_tr], dtype=np.float32)
    
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    
    xgb = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
        random_state=SEED, verbosity=0, n_jobs=-1
    ).fit(X_tr, y_tr_idx, sample_weight=sw)
    
    svc = SVC(
        C=3.0, kernel='rbf', gamma='scale', probability=True,
        class_weight='balanced', random_state=SEED
    ).fit(X_tr, y_tr)
    
    return {
        'lgbm': lgbm.predict_proba(X_ev),
        'xgb': xgb.predict_proba(X_ev),
        'svc': svc.predict_proba(X_ev),
    }

# Collect OOF and Full-Test for v2, v3_448, v3_512
oof = {}
te = {}
for name, X_tr_m, X_te_m in [('v2', X_v2_tr, X_v2_te), ('v3_448', X_448_tr, X_448_te), ('v3_512', X_512_tr, X_512_te)]:
    oof[name] = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
    for tr, va in folds:
        r = fit_pred_models(X_tr_m[tr], y[tr], X_tr_m[va])
        for k in ['lgbm', 'xgb', 'svc']:
            oof[name][k][va] = r[k]
    te[name] = fit_pred_models(X_tr_m, y, X_te_m)

# Check how many OOF clips and Test clips differ between C1 (v2 LGBM) and our v3 models!
pred_oof_c1 = classes[oof['v2']['lgbm'].argmax(axis=1)]
pred_te_c1  = classes[te['v2']['lgbm'].argmax(axis=1)]

for label_name, oof_p, te_p in [
    ('LGBM_v3_448 (0.8872)', oof['v3_448']['lgbm'], te['v3_448']['lgbm']),
    ('Ens_v3_512 (0.8907)', 0.4*oof['v3_512']['lgbm'] + 0.4*oof['v3_512']['xgb'] + 0.2*oof['v3_512']['svc'], 0.4*te['v3_512']['lgbm'] + 0.4*te['v3_512']['xgb'] + 0.2*te['v3_512']['svc']),
    ('CrossEns_448_512 (0.8919)', 0.5*oof['v3_448']['lgbm'] + 0.5*(0.4*oof['v3_512']['lgbm'] + 0.4*oof['v3_512']['xgb'] + 0.2*oof['v3_512']['svc']), 0.5*te['v3_448']['lgbm'] + 0.5*(0.4*te['v3_512']['lgbm'] + 0.4*te['v3_512']['xgb'] + 0.2*te['v3_512']['svc'])),
]:
    p_oof = classes[oof_p.argmax(axis=1)]
    p_te  = classes[te_p.argmax(axis=1)]
    print(f"[{label_name:26s}] Diff vs C1 on OOF: {(p_oof != pred_oof_c1).sum():3d}/1826 | Diff vs C1 on Raw Test (all 814): {(p_te != pred_te_c1).sum():3d}/814")

# Now check why on Raw Test (814 clips) there were X diffs, and how many of those diffs had score >= tau vs < tau!
p_te_cross = classes[(0.5*te['v3_448']['lgbm'] + 0.5*(0.4*te['v3_512']['lgbm'] + 0.4*te['v3_512']['xgb'] + 0.2*te['v3_512']['svc'])).argmax(axis=1)]
diff_idx = np.where(p_te_cross != pred_te_c1)[0]
sc_d1_te = 0.5*te['v2']['lgbm'].max(axis=1) + 0.5*te['v2']['svc'].max(axis=1)
sc_v3_te = 0.25*te['v2']['lgbm'].max(axis=1) + 0.25*te['v2']['svc'].max(axis=1) + 0.25*te['v3_448']['lgbm'].max(axis=1) + 0.25*te['v3_512']['svc'].max(axis=1)
print(f"\nOut of {len(diff_idx)} Raw Test clips where CrossEns_v3 != C1_v2:")
print(f"  - Mean D1_v2 score on those {len(diff_idx)} clips: {sc_d1_te[diff_idx].mean():.4f} (max={sc_d1_te[diff_idx].max():.4f})")
