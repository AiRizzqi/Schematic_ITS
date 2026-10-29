import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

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

sub_c1 = pd.read_csv("outputs/submission_C1_0.67251.csv")
sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")

oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))
oof_lr   = np.zeros((len(y), 3))

for tr, va in folds:
    sc = StandardScaler().fit(X_v2_tr[tr])
    X_tr, X_va = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va])
    oof_lgbm[va] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr, y[tr]).predict_proba(X_va)
    oof_svc[va]  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr]).predict_proba(X_va)
    oof_lr[va]   = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y[tr]).predict_proba(X_va)

sc_f = StandardScaler().fit(X_v2_tr)
X_tr_f, X_te_f = sc_f.transform(X_v2_tr), sc_f.transform(X_v2_te)
te_lgbm = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr_f, y).predict_proba(X_te_f)
te_svc  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f)
te_lr   = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f)

loso = {}
for unk in classes:
    loso[unk] = {'lgbm': np.zeros((len(y), 2)), 'svc': np.zeros((len(y), 2)), 'lr': np.zeros((len(y), 2))}
    for tr, va in folds:
        tr_k = tr[y[tr] != unk]
        sc = StandardScaler().fit(X_v2_tr[tr_k])
        X_tr, X_va = sc.transform(X_v2_tr[tr_k]), sc.transform(X_v2_tr[va])
        loso[unk]['lgbm'][va] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr, y[tr_k]).predict_proba(X_va)
        loso[unk]['svc'][va]  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr_k]).predict_proba(X_va)
        loso[unk]['lr'][va]   = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y[tr_k]).predict_proba(X_va)

print("=== EVALUASI TRI-FAMILY (LGBM + SVC + LR) PADA LOCKED v2 (384d) ===")
methods = [
    ('D1 (0.5*maxLGBM + 0.5*maxSVC)',
     lambda l, s, r: 0.5*l.max(1) + 0.5*s.max(1)),
    ('T1_TriMax: 1/3*(maxLGBM + maxSVC + maxLR)',
     lambda l, s, r: (l.max(1) + s.max(1) + r.max(1))/3.0),
    ('T2_TriAgree: max_c 1/3*(P_LGBM + P_SVC + P_LR)',
     lambda l, s, r: ((l + s + r)/3.0).max(1)),
]

for mname, sfn in methods:
    aurocs = []
    q_grid = {q: [] for q in [0.05, 0.10, 0.15, 0.20]}
    for unk in classes:
        is_k = (y != unk)
        k_cls = np.array([c for c in classes if c != unk])
        l, s, r = loso[unk]['lgbm'], loso[unk]['svc'], loso[unk]['lr']
        sc = sfn(l, s, r)
        pr = k_cls[l.argmax(1)]
        aurocs.append(roc_auc_score(is_k.astype(int), sc))
        idx_k, idx_u = np.where(is_k)[0], np.where(~is_k)[0]
        for q in q_grid:
            tau_q = np.quantile(sc[idx_k], q)
            for sh in [0.10, 0.20, 0.30]:
                n_u = int(round(len(idx_k)*sh/(1-sh)))
                sel_u = np.random.RandomState(SEED).choice(idx_u, size=n_u, replace=(n_u > len(idx_u)))
                all_idx = np.concatenate([idx_k, sel_u])
                y_true = np.where(is_k[all_idx], y[all_idx], 'Unknown')
                y_hat  = np.where(sc[all_idx] < tau_q, 'Unknown', pr[all_idx])
                q_grid[q].append(f1_score(y_true, y_hat, labels=list(k_cls)+['Unknown'], average='macro'))
                
    oof_sc = sfn(oof_lgbm, oof_svc, oof_lr)
    te_sc  = sfn(te_lgbm, te_svc, te_lr)
    tau_10 = np.quantile(oof_sc, 0.10)
    
    # Also check OOF Known F1 AFTER rejection at q=0.10!
    oof_pr_after = np.where(oof_sc < tau_10, 'Unknown', classes[oof_lgbm.argmax(1)])
    f1_after = []
    for c in classes:
        tp = np.sum((y == c) & (oof_pr_after == c))
        fp = np.sum((y != c) & (oof_pr_after == c))
        fn = np.sum((y == c) & (oof_pr_after != c))
        f1_after.append(2*tp/(2*tp+fp+fn))
        
    pred_te = np.where(te_sc < tau_10, 'Unknown', classes[te_lgbm.argmax(1)])
    vc = pd.Series(pred_te).value_counts().to_dict()
    print(f"\n[{mname}]")
    print(f"  LOSO AUROC Mean={np.mean(aurocs):.4f} (Min={np.min(aurocs):.4f}) | SimF1@q0.10={np.mean(q_grid[0.10]):.4f} | SimF1@q0.15={np.mean(q_grid[0.15]):.4f}")
    print(f"  OOF Known F1 After Rej (q=0.10): Mean={np.mean(f1_after):.4f} (Bondol={f1_after[0]:.4f}, Cendra={f1_after[1]:.4f}, Kutilang={f1_after[2]:.4f})")
    print(f"  Test (q=0.10, tau={tau_10:.4f}): {vc} | Diff vs D1={int((pred_te != sub_d1['label'].values).sum())}")
    print("  Crosstab D1 (rows) vs Method (cols):")
    print(pd.crosstab(sub_d1['label'], pd.Series(pred_te, name='Method')))
