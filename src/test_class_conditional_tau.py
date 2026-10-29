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

# 1. Compare Global Tau vs Class-Conditional Tau on 4-fold OOF
oof_v2 = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
oof_v3 = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc']}
for tr, va in folds:
    r2 = fit_pred_models(X_v2_tr[tr], y[tr], X_v2_tr[va])
    r3 = fit_pred_models(X_512_tr[tr], y[tr], X_512_tr[va])
    for k in ['lgbm', 'xgb', 'svc']:
        oof_v2[k][va] = r2[k]
        oof_v3[k][va] = r3[k]

oof_score_d1 = 0.5 * oof_v2['lgbm'].max(axis=1) + 0.5 * oof_v2['svc'].max(axis=1)
pred_c1 = classes[oof_v2['lgbm'].argmax(axis=1)]
pred_ens_v3 = classes[(0.4*oof_v3['lgbm'] + 0.4*oof_v3['xgb'] + 0.2*oof_v3['svc']).argmax(axis=1)]

print("=== PERBANDINGAN F1 OOF SETELAH PENOLAKAN UNKNOWN (q=0.10): GLOBAL TAU vs CLASS-CONDITIONAL TAU ===")
for label_name, pred_arr in [('LGBM_v2 (0.8766)', pred_c1), ('Ens_v3_512 (0.8907)', pred_ens_v3)]:
    tau_glob = np.quantile(oof_score_d1, 0.10)
    rej_glob = oof_score_d1 < tau_glob
    after_glob = np.where(rej_glob, 'Unknown', pred_arr)
    
    # Class-conditional tau (by predicted class on OOF)
    tau_cls = {c: np.quantile(oof_score_d1[pred_arr == c], 0.10) for c in classes}
    rej_cls = np.array([oof_score_d1[i] < tau_cls[pred_arr[i]] for i in range(len(y))])
    after_cls = np.where(rej_cls, 'Unknown', pred_arr)
    
    # Class-conditional tau (by true class on OOF)
    tau_true_cls = {c: np.quantile(oof_score_d1[y == c], 0.10) for c in classes}
    rej_true_cls = np.array([oof_score_d1[i] < tau_true_cls[pred_arr[i]] for i in range(len(y))])
    after_true_cls = np.where(rej_true_cls, 'Unknown', pred_arr)
    
    for mode_name, aft in [('Global Tau', after_glob), ('Pred-Class Tau', after_cls), ('True-Class Tau', after_true_cls)]:
        f1s = []
        for c in classes:
            tp = np.sum((y == c) & (aft == c))
            fp = np.sum((y != c) & (aft == c))
            fn = np.sum((y == c) & (aft != c))
            f1s.append(2*tp / (2*tp + fp + fn))
        print(f"[{label_name:20s} | {mode_name:15s}] Mean Known F1={np.mean(f1s):.4f} | Bondol={f1s[0]:.4f}, Cendra={f1s[1]:.4f}, Kutilang={f1s[2]:.4f}")

# 2. Now check LOSO Simulation AND 4-Class Synthetic Open-Set CV!
# In LOSO, when Cendrawasih is one of the 2 Known classes (i.e. when Bondol or Kutilang is held out as Unknown),
# compare Global Tau vs Class-Conditional Tau!
loso_v2 = {}
loso_v3 = {}
for unk in classes:
    loso_v2[unk] = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc']}
    loso_v3[unk] = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc']}
    for tr, va in folds:
        tr_k = tr[y[tr] != unk]
        r2 = fit_pred_models(X_v2_tr[tr_k], y[tr_k], X_v2_tr[va])
        r3 = fit_pred_models(X_512_tr[tr_k], y[tr_k], X_512_tr[va])
        for k in ['lgbm', 'xgb', 'svc']:
            loso_v2[unk][k][va] = r2[k]
            loso_v3[unk][k][va] = r3[k]

print("\n=== EVALUASI LOSO (KHUSUS SAAT CENDRAWASIH JADI KELAS KNOWN & RATA-RATA SEMUA 3 KELAS) ===")
for mode in ['Global Tau (D1_v2)', 'Pred-Class Tau (D1_v2)', 'True-Class Tau (D1_v2)', 'True-Class Tau (Dual-Space Ens_v3_512 + D1_v2)']:
    for q in [0.10, 0.15]:
        all_f1 = []
        cendra_known_f1 = []
        for unk in classes:
            is_known = (y != unk)
            k_classes = np.array([c for c in classes if c != unk])
            scores = 0.5 * loso_v2[unk]['lgbm'].max(axis=1) + 0.5 * loso_v2[unk]['svc'].max(axis=1)
            if 'Ens_v3_512' in mode:
                prob_2c = 0.4 * loso_v3[unk]['lgbm'] + 0.4 * loso_v3[unk]['xgb'] + 0.2 * loso_v3[unk]['svc']
            else:
                prob_2c = loso_v2[unk]['lgbm']
            pred_2c = k_classes[prob_2c.argmax(axis=1)]
            
            idx_k = np.where(is_known)[0]
            idx_u = np.where(~is_known)[0]
            n_k = len(idx_k)
            
            if 'Global' in mode:
                tau_map = {c: np.quantile(scores[idx_k], q) for c in k_classes}
            elif 'Pred-Class' in mode:
                tau_map = {c: np.quantile(scores[idx_k][pred_2c[idx_k] == c], q) for c in k_classes}
            elif 'True-Class' in mode:
                tau_map = {c: np.quantile(scores[y == c], q) for c in k_classes}
                
            for sh in [0.10, 0.20, 0.30]:
                n_u_target = int(round(n_k * sh / (1.0 - sh)))
                rng = np.random.RandomState(SEED)
                sel_u = rng.choice(idx_u, size=n_u_target, replace=(n_u_target > len(idx_u)))
                all_idx = np.concatenate([idx_k, sel_u])
                y_true = np.where(is_known[all_idx], y[all_idx], 'Unknown')
                tau_vec = np.array([tau_map[pred_2c[i]] for i in all_idx])
                y_hat = np.where(scores[all_idx] < tau_vec, 'Unknown', pred_2c[all_idx])
                f1_val = f1_score(y_true, y_hat, labels=list(k_classes)+['Unknown'], average='macro')
                all_f1.append(f1_val)
                if unk != 'Cendrawasih':
                    cendra_known_f1.append(f1_val)
        print(f"[{mode:48s} | q={q:.2f}] Mean All LOSO={np.mean(all_f1):.4f} | Mean Saat Cendra Known={np.mean(cendra_known_f1):.4f}")
