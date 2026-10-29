import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score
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

# v3_448 = v2 + d_mod; v3_512 = v2 + fg_bg + d_mod
X_448_tr = np.hstack([X_v2_tr, X_ex_tr[:, 128:192]])
X_448_te = np.hstack([X_v2_te, X_ex_te[:, 128:192]])
X_512_tr = np.hstack([X_v2_tr, X_ex_tr[:, :64], X_ex_tr[:, 128:192]])
X_512_te = np.hstack([X_v2_te, X_ex_te[:, :64], X_ex_te[:, 128:192]])

# Check realistic 4-Class Open-Set Simulation using Leave-One-Source-Group-Out or Stratified Source Holdout
# Wait: in our 15 source groups, what if we also evaluate a true 4-CLASS simulation where all 3 known species
# exist in training, and a held-out subset or synthetic OOD acts as Unknown, IN ADDITION to standard LOSO?
# First, let's check why in Closed-Set 4-fold CV:
# On v2: LGBM gets 0.8766 (Precision Cendrawasih = 0.7808, Recall = 0.6867, F1 = 0.7308)
# On v3_512: 0.4*LGBM + 0.4*XGB + 0.2*SVC gets 0.8907! Let's check Precision & Recall of Cendrawasih on v3_512!

def get_oof_and_test(X_tr_mat, X_te_mat):
    oof = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc', 'lr']}
    for tr, va in folds:
        sc = StandardScaler().fit(X_tr_mat[tr])
        X_tr, X_va = sc.transform(X_tr_mat[tr]), sc.transform(X_tr_mat[va])
        
        uniq_cls = np.unique(y[tr])
        cls_map = {c: i for i, c in enumerate(uniq_cls)}
        y_tr_idx = np.array([cls_map[c] for c in y[tr]])
        counts = pd.Series(y[tr]).value_counts()
        sw = np.array([len(y[tr]) / (len(uniq_cls) * counts[c]) for c in y[tr]], dtype=np.float32)
        
        c_lgbm = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
        ).fit(X_tr, y[tr])
        c_xgb = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
            random_state=SEED, verbosity=0, n_jobs=-1
        ).fit(X_tr, y_tr_idx, sample_weight=sw)
        c_svc = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
        c_lr  = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y[tr])
        
        oof['lgbm'][va] = c_lgbm.predict_proba(X_va)
        oof['xgb'][va]  = c_xgb.predict_proba(X_va)
        oof['svc'][va]  = c_svc.predict_proba(X_va)
        oof['lr'][va]   = c_lr.predict_proba(X_va)
        
    sc_full = StandardScaler().fit(X_tr_mat)
    X_tr_f, X_te_f = sc_full.transform(X_tr_mat), sc_full.transform(X_te_mat)
    counts = pd.Series(y).value_counts()
    sw_f = np.array([len(y) / (3.0 * counts[c]) for c in y], dtype=np.float32)
    y_idx_f = np.array([{c: i for i, c in enumerate(classes)}[c] for c in y])
    
    test_p = {
        'lgbm': LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr_f, y).predict_proba(X_te_f),
        'xgb': XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, random_state=SEED, verbosity=0, n_jobs=-1).fit(X_tr_f, y_idx_f, sample_weight=sw_f).predict_proba(X_te_f),
        'svc': SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f),
        'lr': LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f),
    }
    return oof, test_p

oof_v2, te_v2 = get_oof_and_test(X_v2_tr, X_v2_te)
oof_448, te_448 = get_oof_and_test(X_448_tr, X_448_te)
oof_512, te_512 = get_oof_and_test(X_512_tr, X_512_te)

print("=== PERBANDINGAN RINCI CLOSED-SET OOF (PRECISION / RECALL / F1 CENDRAWASIH & MACRO-F1) ===")
models_to_check = [
    ('C1: LGBM (v2 384d)', oof_v2['lgbm'], te_v2['lgbm']),
    ('LGBM (v3 448d)', oof_448['lgbm'], te_448['lgbm']),
    ('LGBM (v3 512d)', oof_512['lgbm'], te_512['lgbm']),
    ('Ens LGBM+XGB+SVC (v3 448d)', 0.4*oof_448['lgbm'] + 0.4*oof_448['xgb'] + 0.2*oof_448['svc'], 0.4*te_448['lgbm'] + 0.4*te_448['xgb'] + 0.2*te_448['svc']),
    ('Ens LGBM+XGB+SVC (v3 512d)', 0.4*oof_512['lgbm'] + 0.4*oof_512['xgb'] + 0.2*oof_512['svc'], 0.4*te_512['lgbm'] + 0.4*te_512['xgb'] + 0.2*te_512['svc']),
    ('Cross-Space Ens (0.5*LGBM_448 + 0.5*Ens_512)', 0.5*oof_448['lgbm'] + 0.5*(0.4*oof_512['lgbm'] + 0.4*oof_512['xgb'] + 0.2*oof_512['svc']), 0.5*te_448['lgbm'] + 0.5*(0.4*te_512['lgbm'] + 0.4*te_512['xgb'] + 0.2*te_512['svc'])),
]

for mname, oof_p, te_p in models_to_check:
    pred = classes[oof_p.argmax(axis=1)]
    mf1 = f1_score(y, pred, average='macro')
    cf1 = f1_score(y, pred, average=None, labels=classes)
    c_prec = precision_score(y == 'Cendrawasih', pred == 'Cendrawasih')
    c_rec  = recall_score(y == 'Cendrawasih', pred == 'Cendrawasih')
    sg_accs = [accuracy_score(y[gdf.index], pred[gdf.index]) for _, gdf in df_train.groupby('source_group')]
    te_pred_raw = classes[te_p.argmax(axis=1)]
    te_vc = pd.Series(te_pred_raw).value_counts().to_dict()
    print(f"[{mname:44s}] MacroF1={mf1:.4f} | Cendra P/R/F1={c_prec:.3f}/{c_rec:.3f}/{cf1[1]:.4f} | WorstSG={np.min(sg_accs):.4f} | MedSG={np.median(sg_accs):.4f} | RawTest={te_vc}")
