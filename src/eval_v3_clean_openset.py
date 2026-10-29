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

fg_bg_tr, d_mod_tr = X_ex_tr[:, :64], X_ex_tr[:, 128:192]
fg_bg_te, d_mod_te = X_ex_te[:, :64], X_ex_te[:, 128:192]

X_448_tr = np.hstack([X_v2_tr, d_mod_tr])
X_448_te = np.hstack([X_v2_te, d_mod_te])

X_512_tr = np.hstack([X_v2_tr, fg_bg_tr, d_mod_tr])
X_512_te = np.hstack([X_v2_te, fg_bg_te, d_mod_te])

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

# Collect LOSO predictions for v2 (384d), v3_448 (v2+d_mod), and v3_512 (v2+fg_bg+d_mod)
loso = {}
for name, X_mat in [('v2_384', X_v2_tr), ('v3_448', X_448_tr), ('v3_512', X_512_tr)]:
    loso[name] = {}
    for unk in classes:
        p_store = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc']}
        for tr, va in folds:
            tr_k = tr[y[tr] != unk]
            res = fit_pred_models(X_mat[tr_k], y[tr_k], X_mat[va])
            for k in p_store:
                p_store[k][va] = res[k]
        loso[name][unk] = p_store

# Compare Open-Set architectures
configs = [
    ('D1_v2 (Baseline Champion LB 0.67993)',
     lambda u: loso['v2_384'][u]['lgbm'],
     lambda u: 0.5 * loso['v2_384'][u]['lgbm'].max(axis=1) + 0.5 * loso['v2_384'][u]['svc'].max(axis=1)),
    ('D1_v3_448 (LGBM_448 Lab | 0.5*LGBM_448 + 0.5*SVC_448)',
     lambda u: loso['v3_448'][u]['lgbm'],
     lambda u: 0.5 * loso['v3_448'][u]['lgbm'].max(axis=1) + 0.5 * loso['v3_448'][u]['svc'].max(axis=1)),
    ('D1_v3_448_HybridSVC (LGBM_448 Lab | 0.5*LGBM_448 + 0.5*SVC_v2)',
     lambda u: loso['v3_448'][u]['lgbm'],
     lambda u: 0.5 * loso['v3_448'][u]['lgbm'].max(axis=1) + 0.5 * loso['v2_384'][u]['svc'].max(axis=1)),
    ('Ens_v3_448 (0.4L+0.4X+0.2S_448 Lab | 0.5*LGBM_448 + 0.5*SVC_448)',
     lambda u: 0.4 * loso['v3_448'][u]['lgbm'] + 0.4 * loso['v3_448'][u]['xgb'] + 0.2 * loso['v3_448'][u]['svc'],
     lambda u: 0.5 * loso['v3_448'][u]['lgbm'].max(axis=1) + 0.5 * loso['v3_448'][u]['svc'].max(axis=1)),
    ('Ens_v3_512 (0.4L+0.4X+0.2S_512 Lab | 0.5*LGBM_512 + 0.5*SVC_v2)',
     lambda u: 0.4 * loso['v3_512'][u]['lgbm'] + 0.4 * loso['v3_512'][u]['xgb'] + 0.2 * loso['v3_512'][u]['svc'],
     lambda u: 0.5 * loso['v3_512'][u]['lgbm'].max(axis=1) + 0.5 * loso['v2_384'][u]['svc'].max(axis=1)),
    ('Ens_v3_512_SameSpace (0.4L+0.4X+0.2S_512 Lab | 0.5*LGBM_512 + 0.5*SVC_512)',
     lambda u: 0.4 * loso['v3_512'][u]['lgbm'] + 0.4 * loso['v3_512'][u]['xgb'] + 0.2 * loso['v3_512'][u]['svc'],
     lambda u: 0.5 * loso['v3_512'][u]['lgbm'].max(axis=1) + 0.5 * loso['v3_512'][u]['svc'].max(axis=1)),
]

print("=== PERBANDINGAN OPEN-SET LOSO RETRAINED ===")
for cname, cls_fn, sc_fn in configs:
    aurocs = []
    q_scores = {q: [] for q in [0.05, 0.10, 0.15, 0.20]}
    for unk in classes:
        is_known = (y != unk)
        k_classes = np.array([c for c in classes if c != unk])
        scores = sc_fn(unk)
        pred_2c = k_classes[cls_fn(unk).argmax(axis=1)]
        aurocs.append(roc_auc_score(is_known.astype(int), scores))
        
        idx_k = np.where(is_known)[0]
        idx_u = np.where(~is_known)[0]
        n_k = len(idx_k)
        for q in q_scores:
            tau_q = np.quantile(scores[idx_k], q)
            for sh in [0.10, 0.20, 0.30]:
                n_u_target = int(round(n_k * sh / (1.0 - sh)))
                rng = np.random.RandomState(SEED)
                sel_u = rng.choice(idx_u, size=n_u_target, replace=(n_u_target > len(idx_u)))
                all_idx = np.concatenate([idx_k, sel_u])
                y_true = np.where(is_known[all_idx], y[all_idx], 'Unknown')
                y_hat = np.where(scores[all_idx] < tau_q, 'Unknown', pred_2c[all_idx])
                q_scores[q].append(f1_score(y_true, y_hat, labels=list(k_classes)+['Unknown'], average='macro'))
    best_q = max(q_scores, key=lambda q: np.mean(q_scores[q]))
    print(f"[{cname:72s}] AUROC={np.mean(aurocs):.4f} (Min={np.min(aurocs):.4f}) | Best q*={best_q:.2f} -> SimF1={np.mean(q_scores[best_q]):.4f} (q0.10={np.mean(q_scores[0.10]):.4f}, q0.15={np.mean(q_scores[0.15]):.4f})")
