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

# Collect OOF and Full-Test
oof = {}
te = {}
loso = {}
for name, X_tr_m, X_te_m in [('v2', X_v2_tr, X_v2_te), ('v3_448', X_448_tr, X_448_te), ('v3_512', X_512_tr, X_512_te)]:
    oof[name] = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
    for tr, va in folds:
        r = fit_pred_models(X_tr_m[tr], y[tr], X_tr_m[va])
        for k in ['lgbm', 'xgb', 'svc']:
            oof[name][k][va] = r[k]
    te[name] = fit_pred_models(X_tr_m, y, X_te_m)
    
    loso[name] = {}
    for unk in classes:
        p_store = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc']}
        for tr, va in folds:
            tr_k = tr[y[tr] != unk]
            res = fit_pred_models(X_tr_m[tr_k], y[tr_k], X_tr_m[va])
            for k in p_store:
                p_store[k][va] = res[k]
        loso[name][unk] = p_store

# Define candidate integrated pipelines (Closed-Set Prob + Open-Set Score)
candidates = [
    ('D1_v2 (Champion LB 0.67993)',
     lambda d: d['v2']['lgbm'],
     lambda d: 0.5*d['v2']['lgbm'].max(axis=1) + 0.5*d['v2']['svc'].max(axis=1)),
    
    ('F1_v2_TriModel (v2: 0.5*LGBM+0.5*XGB Lab | 1/3*(LGBM+XGB+SVC) Score)',
     lambda d: 0.5*d['v2']['lgbm'] + 0.5*d['v2']['xgb'],
     lambda d: (d['v2']['lgbm'].max(axis=1) + d['v2']['xgb'].max(axis=1) + d['v2']['svc'].max(axis=1))/3.0),

    ('F2_Hybrid_v3_512 (Closed: Ens_v3_512 [0.8907] | Open: 0.25*LGBM_512 + 0.25*XGB_512 + 0.25*LGBM_v2 + 0.25*SVC_v2)',
     lambda d: 0.4*d['v3_512']['lgbm'] + 0.4*d['v3_512']['xgb'] + 0.2*d['v3_512']['svc'],
     lambda d: 0.25*d['v3_512']['lgbm'].max(axis=1) + 0.25*d['v3_512']['xgb'].max(axis=1) + 0.25*d['v2']['lgbm'].max(axis=1) + 0.25*d['v2']['svc'].max(axis=1)),

    ('F3_Hybrid_v3_512 (Closed: Ens_v3_512 [0.8907] | Open: 1/3*(LGBM_512 + SVC_v2 + SVC_512))',
     lambda d: 0.4*d['v3_512']['lgbm'] + 0.4*d['v3_512']['xgb'] + 0.2*d['v3_512']['svc'],
     lambda d: (d['v3_512']['lgbm'].max(axis=1) + d['v2']['svc'].max(axis=1) + d['v3_512']['svc'].max(axis=1))/3.0),

    ('F4_CrossSpace_v2_v3 (Closed: 0.5*LGBM_448 + 0.5*Ens_512 | Open: 0.25*LGBM_448 + 0.25*LGBM_v2 + 0.5*SVC_v2)',
     lambda d: 0.5*d['v3_448']['lgbm'] + 0.5*(0.4*d['v3_512']['lgbm'] + 0.4*d['v3_512']['xgb'] + 0.2*d['v3_512']['svc']),
     lambda d: 0.25*d['v3_448']['lgbm'].max(axis=1) + 0.25*d['v2']['lgbm'].max(axis=1) + 0.50*d['v2']['svc'].max(axis=1)),
]

print("=== TABEL EVALUASI INTEGRATED CANDIDATES (CLOSED-SET OOF + LOSO OPEN-SET + TEST DIFF VS D1) ===")
# Reference D1_v2 test predictions
tau_d1_ref = np.quantile(0.5*oof['v2']['lgbm'].max(axis=1) + 0.5*oof['v2']['svc'].max(axis=1), 0.10)
sc_d1_te_ref = 0.5*te['v2']['lgbm'].max(axis=1) + 0.5*te['v2']['svc'].max(axis=1)
pred_d1_te_ref = np.where(sc_d1_te_ref < tau_d1_ref, 'Unknown', classes[te['v2']['lgbm'].argmax(axis=1)])

for cname, cls_fn, sc_fn in candidates:
    # 1. Closed-Set OOF
    oof_prob = cls_fn(oof)
    oof_pred = classes[oof_prob.argmax(axis=1)]
    mf1 = f1_score(y, oof_pred, average='macro')
    cf1 = f1_score(y, oof_pred, average=None, labels=classes)
    sg_accs = [accuracy_score(y[gdf.index], oof_pred[gdf.index]) for _, gdf in df_train.groupby('source_group')]
    w_sg, m_sg = np.min(sg_accs), np.median(sg_accs)
    
    # 2. LOSO Open-Set
    aurocs = []
    sim_q10 = []
    for unk in classes:
        is_k = (y != unk)
        k_cls = np.array([c for c in classes if c != unk])
        d_unk = {space: loso[space][unk] for space in ['v2', 'v3_448', 'v3_512']}
        sc_u = sc_fn(d_unk)
        pr_u = k_cls[cls_fn(d_unk).argmax(axis=1)]
        aurocs.append(roc_auc_score(is_k.astype(int), sc_u))
        
        idx_k = np.where(is_k)[0]
        idx_u = np.where(~is_k)[0]
        n_k = len(idx_k)
        tau_q = np.quantile(sc_u[idx_k], 0.10)
        for sh in [0.10, 0.20, 0.30]:
            n_u_target = int(round(n_k * sh / (1.0 - sh)))
            rng = np.random.RandomState(SEED)
            sel_u = rng.choice(idx_u, size=n_u_target, replace=(n_u_target > len(idx_u)))
            all_idx = np.concatenate([idx_k, sel_u])
            y_true = np.where(is_k[all_idx], y[all_idx], 'Unknown')
            y_hat = np.where(sc_u[all_idx] < tau_q, 'Unknown', pr_u[all_idx])
            sim_q10.append(f1_score(y_true, y_hat, labels=list(k_cls)+['Unknown'], average='macro'))
            
    # 3. Test predictions @ q*=0.10
    oof_sc = sc_fn(oof)
    tau_cand = np.quantile(oof_sc, 0.10)
    te_sc = sc_fn(te)
    te_pr = classes[cls_fn(te).argmax(axis=1)]
    pred_te = np.where(te_sc < tau_cand, 'Unknown', te_pr)
    vc = pd.Series(pred_te).value_counts().to_dict()
    n_diff_d1 = int((pred_te != pred_d1_te_ref).sum())
    
    print(f"\n[{cname}]")
    print(f"  Closed OOF : MacroF1={mf1:.4f} (B={cf1[0]:.4f}, C={cf1[1]:.4f}, K={cf1[2]:.4f}) | WorstSG={w_sg:.4f} | MedSG={m_sg:.4f}")
    print(f"  LOSO Open  : AUROC={np.mean(aurocs):.4f} (Min={np.min(aurocs):.4f}) | SimF1@q0.10={np.mean(sim_q10):.4f} | tau={tau_cand:.4f}")
    print(f"  Test (814) : {vc} | Diff vs D1_v2: {n_diff_d1} clips")
