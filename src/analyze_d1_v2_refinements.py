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

def norm_entropy_conf(p):
    p_clip = np.clip(p, 1e-12, 1.0)
    ent = -np.sum(p_clip * np.log(p_clip), axis=1) / np.log(p.shape[1])
    return 1.0 - ent

# Compute OOF and Test probabilities on LOCKED v2 (384d)
oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))
oof_lr   = np.zeros((len(y), 3))

fold_te_lgbm = np.zeros((4, len(X_v2_te), 3))
fold_te_svc  = np.zeros((4, len(X_v2_te), 3))

for k, (tr, va) in enumerate(folds):
    sc = StandardScaler().fit(X_v2_tr[tr])
    X_tr, X_va, X_te_k = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va]), sc.transform(X_v2_te)
    
    c1 = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y[tr])
    c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
    c3 = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y[tr])
    
    oof_lgbm[va] = c1.predict_proba(X_va)
    oof_svc[va]  = c2.predict_proba(X_va)
    oof_lr[va]   = c3.predict_proba(X_va)
    
    fold_te_lgbm[k] = c1.predict_proba(X_te_k)
    fold_te_svc[k]  = c2.predict_proba(X_te_k)

sc_f = StandardScaler().fit(X_v2_tr)
X_tr_f, X_te_f = sc_f.transform(X_v2_tr), sc_f.transform(X_v2_te)
te_lgbm = LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=15,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
).fit(X_tr_f, y).predict_proba(X_te_f)
te_svc = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f)
te_lr = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f)

# Compare OOF Closed-Set Macro-F1 of combinations on v2 (384d)
print("=== CLOSED-SET OOF COMBINATIONS ON LOCKED v2 (384d) ===")
for name, p_oof in [
    ('LGBM (C1)', oof_lgbm),
    ('0.8*LGBM + 0.2*SVC', 0.8*oof_lgbm + 0.2*oof_svc),
    ('0.7*LGBM + 0.3*SVC', 0.7*oof_lgbm + 0.3*oof_svc),
    ('0.7*LGBM + 0.2*SVC + 0.1*LR', 0.7*oof_lgbm + 0.2*oof_svc + 0.1*oof_lr),
    ('GeomMean sqrt(LGBM * SVC)', np.sqrt(oof_lgbm * oof_svc)),
]:
    pr = classes[p_oof.argmax(axis=1)]
    mf1 = f1_score(y, pr, average='macro')
    cf1 = f1_score(y, pr, average=None, labels=classes)
    sg_accs = [accuracy_score(y[gdf.index], pr[gdf.index]) for _, gdf in df_train.groupby('source_group')]
    print(f"[{name:30s}] MacroF1={mf1:.4f} (B={cf1[0]:.4f}, C={cf1[1]:.4f}, K={cf1[2]:.4f}) | WorstSG={np.min(sg_accs):.4f} | MedSG={np.median(sg_accs):.4f}")

# Compare Open-Set Score definitions on LOCKED v2 (384d)
# 1. D1_orig: 0.5*p1.max(1) + 0.5*p2.max(1)
# 2. D1_same_class: max_c (0.5*p1 + 0.5*p2)  [Requires LGBM & SVC to agree on the class!]
# 3. D1_geom_class: max_c sqrt(p1 * p2)      [Geometric mean / Product of Experts: if either model says prob ~ 0, score -> 0!]
# 4. D1_entropy: 0.5*norm_entropy_conf(p1) + 0.5*norm_entropy_conf(p2)

loso_v2 = {}
for unk in classes:
    loso_v2[unk] = {'lgbm': np.zeros((len(y), 2)), 'svc': np.zeros((len(y), 2)), 'lr': np.zeros((len(y), 2))}
    for tr, va in folds:
        tr_k = tr[y[tr] != unk]
        sc = StandardScaler().fit(X_v2_tr[tr_k])
        X_tr, X_va = sc.transform(X_v2_tr[tr_k]), sc.transform(X_v2_tr[va])
        loso_v2[unk]['lgbm'][va] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr, y[tr_k]).predict_proba(X_va)
        loso_v2[unk]['svc'][va]  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr_k]).predict_proba(X_va)
        loso_v2[unk]['lr'][va]   = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y[tr_k]).predict_proba(X_va)

score_defs = [
    ('D1_orig: 0.5*max(LGBM) + 0.5*max(SVC)',
     lambda p1, p2: 0.5*p1.max(axis=1) + 0.5*p2.max(axis=1)),
    ('D1_agree: max_c(0.5*P_LGBM + 0.5*P_SVC)',
     lambda p1, p2: (0.5*p1 + 0.5*p2).max(axis=1)),
    ('D1_PoE: max_c sqrt(P_LGBM * P_SVC)',
     lambda p1, p2: np.sqrt(p1 * p2).max(axis=1)),
    ('D1_Ent: 0.5*EntConf(LGBM) + 0.5*EntConf(SVC)',
     lambda p1, p2: 0.5*norm_entropy_conf(p1) + 0.5*norm_entropy_conf(p2)),
]

print("\n=== OPEN-SET LOSO EVALUATION ON LOCKED v2 (384d) ===")
for sname, sfn in score_defs:
    aurocs = []
    sim_q10 = []
    sim_q08 = []
    for unk in classes:
        is_k = (y != unk)
        k_cls = np.array([c for c in classes if c != unk])
        p1, p2 = loso_v2[unk]['lgbm'], loso_v2[unk]['svc']
        sc = sfn(p1, p2)
        pr = k_cls[p1.argmax(axis=1)]
        aurocs.append(roc_auc_score(is_k.astype(int), sc))
        
        idx_k, idx_u = np.where(is_k)[0], np.where(~is_k)[0]
        for q_val, target in [(0.10, sim_q10), (0.08, sim_q08)]:
            tau_q = np.quantile(sc[idx_k], q_val)
            for sh in [0.10, 0.20, 0.30]:
                n_u = int(round(len(idx_k) * sh / (1.0 - sh)))
                sel_u = np.random.RandomState(SEED).choice(idx_u, size=n_u, replace=(n_u > len(idx_u)))
                all_idx = np.concatenate([idx_k, sel_u])
                y_true = np.where(is_k[all_idx], y[all_idx], 'Unknown')
                y_hat  = np.where(sc[all_idx] < tau_q, 'Unknown', pr[all_idx])
                target.append(f1_score(y_true, y_hat, labels=list(k_cls)+['Unknown'], average='macro'))
                
    oof_sc = sfn(oof_lgbm, oof_svc)
    te_sc  = sfn(te_lgbm, te_svc)
    tau_10 = np.quantile(oof_sc, 0.10)
    pred_te = np.where(te_sc < tau_10, 'Unknown', classes[te_lgbm.argmax(axis=1)])
    vc = pd.Series(pred_te).value_counts().to_dict()
    diff_d1 = int((pred_te != sub_d1['label'].values).sum())
    print(f"[{sname:44s}] AUROC={np.mean(aurocs):.4f} (Min={np.min(aurocs):.4f}) | SimF1@0.10={np.mean(sim_q10):.4f} | Test={vc} (Diff vs D1={diff_d1})")
