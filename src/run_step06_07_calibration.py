import os
import random
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(Path('kaggle') / 'sample_submission.csv', keep_default_na=False)
X_train = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_test = np.load(OUTPUT_DIR / 'feats2_test.npy')

y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

Q_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SHARES = [0.10, 0.20, 0.30]

def fit_predict_proba(cfg_name, X_tr_raw, y_tr, X_eval_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_eval_raw)
    
    if cfg_name == 'v2_current (LR_C1)':
        clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == 'C1 (LGBM)':
        clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == 'C2 (SVC_RBF_C3)':
        clf = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == 'C3 (Fusi 0.5*C1 + 0.5*C2)':
        c1 = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
        ).fit(X_tr, y_tr)
        c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y_tr)
        p1 = c1.predict_proba(X_ev)
        p2 = c2.predict_proba(X_ev)
        return 0.5 * p1 + 0.5 * p2, c1.classes_
    raise ValueError(cfg_name)

def calibrate_unknown_loso(cfg_name):
    loso_res = {}
    for unk in classes:
        is_known = (y != unk)
        S_max = np.full(len(y), np.nan)
        pred_loso = np.empty(len(y), dtype=object)
        for k in range(4):
            tr = is_known & (folds_arr != k)
            va_all = (folds_arr == k)
            pr, cls_order = fit_predict_proba(cfg_name, X_train[tr], y[tr], X_train[va_all])
            S_max[va_all] = pr.max(axis=1)
            pred_loso[va_all] = cls_order[pr.argmax(axis=1)]
        loso_res[unk] = dict(k_s=S_max[is_known], k_p=pred_loso[is_known], k_y=y[is_known],
                             u_s=S_max[~is_known], u_p=pred_loso[~is_known])
                             
    rng = np.random.RandomState(SEED)
    rows = []
    for unk, d in loso_res.items():
        n_known = len(d['k_s'])
        for share in SHARES:
            n_unk = int(round(share / (1 - share) * n_known))
            draws = [rng.choice(len(d['u_s']), n_unk, replace=True) for _ in range(20)]
            for q in Q_GRID:
                tau = np.quantile(d['k_s'], q)
                f1s = []
                for ix in draws:
                    yt = np.concatenate([d['k_y'], np.array(['Unknown'] * n_unk)])
                    sc_vec = np.concatenate([d['k_s'], d['u_s'][ix]])
                    pr_vec = np.concatenate([d['k_p'], d['u_p'][ix]])
                    f1s.append(f1_score(yt, np.where(sc_vec < tau, 'Unknown', pr_vec), average='macro'))
                rows.append(dict(config=cfg_name, held_out=unk, share=share, q=q, f1=np.mean(f1s)))
    df_sim = pd.DataFrame(rows)
    pv = df_sim.pivot_table(index='q', columns='share', values='f1', aggfunc='mean')
    pv['mean_all'] = pv.mean(axis=1)
    q_star = pv['mean_all'].idxmax()
    
    # Compute OOF max-proba and Test predictions at q_star
    oof_probs = np.zeros((len(y), len(classes)), dtype=np.float64)
    test_fold_probs = np.zeros((len(X_test), len(classes)), dtype=np.float64)
    for tr, va in folds:
        pr_va, cls_order = fit_predict_proba(cfg_name, X_train[tr], y[tr], X_train[va])
        oof_probs[va] = pr_va
        pr_te, _ = fit_predict_proba(cfg_name, X_train[tr], y[tr], X_test)
        test_fold_probs += pr_te / 4.0
        
    oof_max = oof_probs.max(axis=1)
    tau_star = np.quantile(oof_max, q_star)
    
    # Single full-fit model on 100% train
    pr_te_full, cls_order = fit_predict_proba(cfg_name, X_train, y, X_test)
    te_max_full = pr_te_full.max(axis=1)
    te_pred_full = np.where(te_max_full < tau_star, 'Unknown', cls_order[pr_te_full.argmax(axis=1)])
    
    # Fold-averaged test model
    te_max_foldavg = test_fold_probs.max(axis=1)
    te_pred_foldavg = np.where(te_max_foldavg < tau_star, 'Unknown', cls_order[test_fold_probs.argmax(axis=1)])
    
    print(f"\n=== KALIBRASI UNKNOWN (LOSO) : {cfg_name} ===")
    print(pv.round(4).to_string())
    print(f"[*] Selected q* = {q_star:.2f} (mean F1 = {pv.loc[q_star, 'mean_all']:.4f}) | tau* (OOF) = {tau_star:.4f}")
    print(f"    - Test Unknown count (Full-Fit 100% Train) : {(te_pred_full == 'Unknown').sum()} / 814 ({pd.Series(te_pred_full).value_counts().to_dict()})")
    print(f"    - Test Unknown count (4-Fold Avg Ensemble) : {(te_pred_foldavg == 'Unknown').sum()} / 814 ({pd.Series(te_pred_foldavg).value_counts().to_dict()})")
    return df_sim, pv, q_star, tau_star, te_pred_full, te_pred_foldavg

if __name__ == '__main__':
    all_sims = []
    for cfg in ['v2_current (LR_C1)', 'C1 (LGBM)', 'C3 (Fusi 0.5*C1 + 0.5*C2)']:
        df_s, pv, qs, ts, _, _ = calibrate_unknown_loso(cfg)
        all_sims.append(df_s)
    pd.concat(all_sims, ignore_index=True).to_csv(OUTPUT_DIR / 'sim_unknown_prereg.csv', index=False)
