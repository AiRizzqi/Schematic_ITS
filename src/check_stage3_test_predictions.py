import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score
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

oof_v2 = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
oof_v3 = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
for tr, va in folds:
    r2 = fit_pred_models(X_v2_tr[tr], y[tr], X_v2_tr[va])
    r3 = fit_pred_models(X_512_tr[tr], y[tr], X_512_tr[va])
    for k in ['lgbm', 'xgb', 'svc']:
        oof_v2[k][va] = r2[k]
        oof_v3[k][va] = r3[k]

full_v2 = fit_pred_models(X_v2_tr, y, X_v2_te)
full_v3 = fit_pred_models(X_512_tr, y, X_512_te)

oof_score_d1 = 0.5 * oof_v2['lgbm'].max(axis=1) + 0.5 * oof_v2['svc'].max(axis=1)
te_score_d1  = 0.5 * full_v2['lgbm'].max(axis=1) + 0.5 * full_v2['svc'].max(axis=1)

oof_prob_ens = 0.4 * oof_v3['lgbm'] + 0.4 * oof_v3['xgb'] + 0.2 * oof_v3['svc']
te_prob_ens  = 0.4 * full_v3['lgbm'] + 0.4 * full_v3['xgb'] + 0.2 * full_v3['svc']

oof_pred_ens = classes[oof_prob_ens.argmax(axis=1)]
te_pred_ens  = classes[te_prob_ens.argmax(axis=1)]

print("=== NILAI TAU PER KELAS PADA OOF (q = 0.10) ===")
tau_glob = np.quantile(oof_score_d1, 0.10)
tau_pred_cls = {c: np.quantile(oof_score_d1[oof_pred_ens == c], 0.10) for c in classes}
tau_true_cls = {c: np.quantile(oof_score_d1[y == c], 0.10) for c in classes}
tau_corr_cls = {c: np.quantile(oof_score_d1[(y == c) & (oof_pred_ens == c)], 0.10) for c in classes}

print(f"Global Tau     : {tau_glob:.4f}")
print(f"Pred-Class Tau : { {k: round(float(v), 4) for k, v in tau_pred_cls.items()} }")
print(f"True-Class Tau : { {k: round(float(v), 4) for k, v in tau_true_cls.items()} }")
print(f"Corr-Class Tau : { {k: round(float(v), 4) for k, v in tau_corr_cls.items()} }")

for name, tmap in [
    ('D1_v2 (Global Tau, LB 0.67993)', {c: tau_glob for c in classes}),
    ('DualSpace + Global Tau', {c: tau_glob for c in classes}),
    ('DualSpace + Pred-Class Tau (q=0.10)', tau_pred_cls),
    ('DualSpace + True-Class Tau (q=0.10)', tau_true_cls),
    ('DualSpace + Corr-Class Tau (q=0.10)', tau_corr_cls),
]:
    base_cls = classes[full_v2['lgbm'].argmax(axis=1)] if 'D1_v2' in name else te_pred_ens
    t_vec = np.array([tmap[c] for c in base_cls])
    preds = np.where(te_score_d1 < t_vec, 'Unknown', base_cls)
    vc = pd.Series(preds).value_counts().to_dict()
    print(f"[{name:38s}] -> {vc}")
