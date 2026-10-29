import os
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path('outputs')
LOGS_DIR = Path('logs')

df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(Path('kaggle') / 'sample_submission.csv', keep_default_na=False)
X_train = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_test = np.load(OUTPUT_DIR / 'feats2_test.npy')

y = df_train['label'].values
folds_arr = df_train['fold'].values
sg_arr = df_train['source_group'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])

folds = [
    (np.where(folds_arr != k)[0], np.where(folds_arr == k)[0])
    for k in range(4)
]

def make_clf(name):
    if name == 'LR_C1.0':
        return LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED)
    elif name == 'LR_C0.03':
        return LogisticRegression(C=0.03, class_weight='balanced', max_iter=3000, random_state=SEED)
    elif name == 'SVC_C3':
        return SVC(C=3.0, kernel='rbf', gamma='scale', class_weight='balanced', probability=True, random_state=SEED)
    elif name == 'LGBM':
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
        )
    elif name == 'ET_300':
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight='balanced',
            n_jobs=-1, random_state=SEED
        )
    raise ValueError(name)

def evaluate_closed_and_loso(model_name):
    # 1. Closed-set OOF (4-fold locked)
    oof_probs = np.zeros((len(y), len(classes)), dtype=np.float64)
    oof_preds = np.empty(len(y), dtype=object)
    
    for tr, va in folds:
        sc = StandardScaler().fit(X_train[tr])
        X_tr = sc.transform(X_train[tr])
        X_va = sc.transform(X_train[va])
        
        clf = make_clf(model_name)
        clf.fit(X_tr, y[tr])
        oof_probs[va] = clf.predict_proba(X_va)
        oof_preds[va] = clf.classes_[oof_probs[va].argmax(axis=1)]
        
    macro_f1 = f1_score(y, oof_preds, average='macro')
    f1_cls = f1_score(y, oof_preds, average=None, labels=classes)
    
    # Source group accuracies
    sg_accs = []
    for sg_id, gdf in df_train.groupby('source_group'):
        idx = gdf.index.values
        sg_accs.append(accuracy_score(y[idx], oof_preds[idx]))
    worst_sg_acc = np.min(sg_accs)
    median_sg_acc = np.median(sg_accs)
    
    # 2. Symmetric LOSO for Unknown detection (max-proba)
    aucs = {}
    loso_res = {}
    for unk in classes:
        is_known = (y != unk)
        S_max = np.full(len(y), np.nan)
        pred_loso = np.empty(len(y), dtype=object)
        for k in range(4):
            tr = is_known & (folds_arr != k)
            sc = StandardScaler().fit(X_train[tr])
            clf = make_clf(model_name)
            clf.fit(sc.transform(X_train[tr]), y[tr])
            
            for mask in [is_known & (folds_arr == k), (~is_known) & (folds_arr == k)]:
                if mask.any():
                    pr = clf.predict_proba(sc.transform(X_train[mask]))
                    S_max[mask] = pr.max(axis=1)
                    pred_loso[mask] = clf.classes_[pr.argmax(axis=1)]
        y_bin = np.r_[np.ones(is_known.sum()), np.zeros((~is_known).sum())]
        s_bin = np.r_[S_max[is_known], S_max[~is_known]]
        aucs[unk] = roc_auc_score(y_bin, s_bin)
        loso_res[unk] = dict(k_s=S_max[is_known], k_p=pred_loso[is_known], k_y=y[is_known],
                             u_s=S_max[~is_known], u_p=pred_loso[~is_known])
        
    # Simulate F1 at q=0.15 across shares 0.1, 0.2, 0.3
    rng = np.random.RandomState(SEED)
    sim_f1s = {}
    for share in [0.10, 0.20, 0.30]:
        f1_list = []
        for unk, d in loso_res.items():
            n_known = len(d['k_s'])
            n_unk = int(round(share / (1 - share) * n_known))
            tau = np.quantile(d['k_s'], 0.15)
            for _ in range(20):
                ix = rng.choice(len(d['u_s']), n_unk, replace=True)
                yt = np.concatenate([d['k_y'], np.array(['Unknown'] * n_unk)])
                sc_vec = np.concatenate([d['k_s'], d['u_s'][ix]])
                pr_vec = np.concatenate([d['k_p'], d['u_p'][ix]])
                f1_list.append(f1_score(yt, np.where(sc_vec < tau, 'Unknown', pr_vec), average='macro'))
        sim_f1s[share] = np.mean(f1_list)
        
    return {
        'Model': model_name,
        'Macro_F1': macro_f1,
        'F1_Bondol': f1_cls[0],
        'F1_Cendra': f1_cls[1],
        'F1_Kutilang': f1_cls[2],
        'Worst_SG': worst_sg_acc,
        'Median_SG': median_sg_acc,
        'AUROC_Mean': np.mean(list(aucs.values())),
        'AUROC_Min': np.min(list(aucs.values())),
        'AUROC_Bondol': aucs['Bondol Jawa'],
        'AUROC_Cendra': aucs['Cendrawasih'],
        'AUROC_Kutilang': aucs['Kutilang'],
        'SimF1_10': sim_f1s[0.10],
        'SimF1_20': sim_f1s[0.20],
        'SimF1_30': sim_f1s[0.30],
    }

if __name__ == '__main__':
    models = ['LR_C1.0', 'LR_C0.03', 'SVC_C3', 'LGBM', 'ET_300']
    results = []
    for m in models:
        print(f"[*] Evaluating {m}...")
        res = evaluate_closed_and_loso(m)
        results.append(res)
    df_res = pd.DataFrame(results)
    print("\n=== TABEL PERBANDINGAN CLASSIFIER PADA FITUR V2 (FOLD TERKUNCI) ===")
    print(df_res.round(4).to_string(index=False))
    df_res.to_csv(OUTPUT_DIR / 'exp1_classifiers_v2.csv', index=False)
