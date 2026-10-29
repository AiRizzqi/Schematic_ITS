import os
import random
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path('outputs')
LOGS_DIR = Path('logs')

df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
X_train = np.load(OUTPUT_DIR / 'feats2_train.npy')

y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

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
        assert list(c1.classes_) == list(c2.classes_)
        p1 = c1.predict_proba(X_ev)
        p2 = c2.predict_proba(X_ev)
        return 0.5 * p1 + 0.5 * p2, c1.classes_
    raise ValueError(cfg_name)

def evaluate_config(cfg_name):
    # 1. Closed-set 4-fold OOF
    oof_probs = np.zeros((len(y), len(classes)), dtype=np.float64)
    oof_preds = np.empty(len(y), dtype=object)
    for tr, va in folds:
        pr, cls_order = fit_predict_proba(cfg_name, X_train[tr], y[tr], X_train[va])
        assert list(cls_order) == list(classes)
        oof_probs[va] = pr
        oof_preds[va] = cls_order[pr.argmax(axis=1)]
        
    macro_f1 = f1_score(y, oof_preds, average='macro')
    f1_cls = f1_score(y, oof_preds, average=None, labels=classes)
    
    sg_accs = []
    sg_accs_no_tiny = []
    for sg_id, gdf in df_train.groupby('source_group'):
        idx = gdf.index.values
        acc = accuracy_score(y[idx], oof_preds[idx])
        sg_accs.append(acc)
        if len(idx) > 3:
            sg_accs_no_tiny.append(acc)
            
    # 2. Symmetric LOSO (retrain without held-out species)
    aucs = {}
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
            
        y_bin = np.r_[np.ones(is_known.sum()), np.zeros((~is_known).sum())]
        s_bin = np.r_[S_max[is_known], S_max[~is_known]]
        aucs[unk] = roc_auc_score(y_bin, s_bin)
        loso_res[unk] = dict(k_s=S_max[is_known], k_p=pred_loso[is_known], k_y=y[is_known],
                             u_s=S_max[~is_known], u_p=pred_loso[~is_known])
                             
    return {
        'Config': cfg_name,
        'Macro_F1': macro_f1,
        'F1_Bondol': f1_cls[0],
        'F1_Cendra': f1_cls[1],
        'F1_Kutilang': f1_cls[2],
        'Worst_SG_All15': np.min(sg_accs),
        'Worst_SG_n>=16': np.min(sg_accs_no_tiny),
        'Median_SG': np.median(sg_accs),
        'AUROC_Mean': np.mean(list(aucs.values())),
        'AUROC_Min': np.min(list(aucs.values())),
        'AUROC_Bondol': aucs['Bondol Jawa'],
        'AUROC_Cendra': aucs['Cendrawasih'],
        'AUROC_Kutilang': aucs['Kutilang'],
    }, oof_probs, loso_res

if __name__ == '__main__':
    configs = [
        'v2_current (LR_C1)',
        'C1 (LGBM)',
        'C2 (SVC_RBF_C3)',
        'C3 (Fusi 0.5*C1 + 0.5*C2)'
    ]
    rows = []
    loso_dict = {}
    for c in configs:
        print(f"[*] Running {c}...")
        res, oof_p, loso_r = evaluate_config(c)
        rows.append(res)
        loso_dict[c] = loso_r
    df_out = pd.DataFrame(rows)
    print("\n=== HASIL EKSPERIMEN 1 (PREREGISTERED C1, C2, C3 vs v2_current) ===")
    print(df_out.round(4).to_string(index=False))
    df_out.to_csv(OUTPUT_DIR / 'step_06_prereg_results.csv', index=False)
