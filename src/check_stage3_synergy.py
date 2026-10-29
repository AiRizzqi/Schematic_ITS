import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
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
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2 = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_extra = np.load(OUTPUT_DIR / 'feats3_extra_train.npy')
fg_bg = X_extra[:, :64]
q_con = X_extra[:, 64:128]
d_mod = X_extra[:, 128:192]

feature_sets = {
    'v2 (384d)': X_v2,
    'v2 + fg_bg (448d)': np.hstack([X_v2, fg_bg]),
    'v2 + q_con (448d)': np.hstack([X_v2, q_con]),
    'v2 + d_mod (448d)': np.hstack([X_v2, d_mod]),
    'v2 + fg_bg + d_mod (512d)': np.hstack([X_v2, fg_bg, d_mod]),
    'v3_full (576d)': np.hstack([X_v2, X_extra]),
}

print("=== ABLASI BLOK FITUR BARU (v3) PADA LGBM & ENSEMBLE ===")
for fname, X_mat in feature_sets.items():
    oof_lgbm = np.zeros((len(y), 3))
    oof_xgb  = np.zeros((len(y), 3))
    oof_svc  = np.zeros((len(y), 3))
    for tr, va in folds:
        sc = StandardScaler().fit(X_mat[tr])
        X_tr, X_va = sc.transform(X_mat[tr]), sc.transform(X_mat[va])
        
        lgbm = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
        ).fit(X_tr, y[tr])
        oof_lgbm[va] = lgbm.predict_proba(X_va)
        
        uniq_cls = np.unique(y[tr])
        cls_map = {c: i for i, c in enumerate(uniq_cls)}
        y_tr_idx = np.array([cls_map[c] for c in y[tr]])
        counts = pd.Series(y[tr]).value_counts()
        sw = np.array([len(y[tr]) / (len(uniq_cls) * counts[c]) for c in y[tr]], dtype=np.float32)
        xgb = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
            random_state=SEED, verbosity=0, n_jobs=-1
        ).fit(X_tr, y_tr_idx, sample_weight=sw)
        oof_xgb[va] = xgb.predict_proba(X_va)
        
        svc = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
        oof_svc[va] = svc.predict_proba(X_va)
        
    for mname, prob in [('LGBM', oof_lgbm), ('0.4*LGBM+0.4*XGB+0.2*SVC', 0.4*oof_lgbm + 0.4*oof_xgb + 0.2*oof_svc)]:
        preds = classes[prob.argmax(axis=1)]
        mf1 = f1_score(y, preds, average='macro')
        cf1 = f1_score(y, preds, average=None, labels=classes)
        sg_accs = {sg: accuracy_score(y[gdf.index], preds[gdf.index]) for sg, gdf in df_train.groupby('source_group')}
        worst_sg = min(sg_accs.values())
        med_sg = np.median(list(sg_accs.values()))
        # Check the two hardest groups specifically: 660c17c0 (Cendra, 16) and 347254a6 (Bondol, 41)
        g_cendra = [v for k, v in sg_accs.items() if k.startswith('660c17c0')][0]
        g_bondol = [v for k, v in sg_accs.items() if k.startswith('347254a6')][0]
        print(f"[{fname:26s} | {mname:24s}] MacroF1={mf1:.4f} (B={cf1[0]:.3f}, C={cf1[1]:.3f}, K={cf1[2]:.3f}) | WorstSG={worst_sg:.4f} (660c={g_cendra:.3f}, 3472={g_bondol:.3f}) | MedSG={med_sg:.4f}")
