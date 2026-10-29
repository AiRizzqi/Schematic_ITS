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
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_ex_tr = np.load(OUTPUT_DIR / 'feats3_extra_train.npy')
X_448_tr = np.hstack([X_v2_tr, X_ex_tr[:, 128:192]])
X_512_tr = np.hstack([X_v2_tr, X_ex_tr[:, :64], X_ex_tr[:, 128:192]])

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

loso = {}
for name, X_mat in [('v2_384', X_v2_tr), ('v3_512', X_512_tr)]:
    loso[name] = {}
    for unk in classes:
        p_store = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc']}
        for tr, va in folds:
            tr_k = tr[y[tr] != unk]
            res = fit_pred_models(X_mat[tr_k], y[tr_k], X_mat[va])
            for k in p_store:
                p_store[k][va] = res[k]
        loso[name][unk] = p_store

# Wait: when there are only 2 classes in LOSO (y_tr has 2 classes),
# p.max(axis=1) for binary classification is identically the probability of the predicted class!
# Wait: why did S1 and D1_v2 have identical LOSO F1 (0.7459) in check_platt_and_synergy.py?
# Let's check how many samples in LOSO had different 2-class predictions between LGBM_v2 and Ens_v3_512!
for unk in classes:
    k_classes = np.array([c for c in classes if c != unk])
    p_lgbm_v2 = loso['v2_384'][unk]['lgbm']
    p_ens_v3  = 0.4*loso['v3_512'][unk]['lgbm'] + 0.4*loso['v3_512'][unk]['xgb'] + 0.2*loso['v3_512'][unk]['svc']
    pred1 = k_classes[p_lgbm_v2.argmax(axis=1)]
    pred2 = k_classes[p_ens_v3.argmax(axis=1)]
    is_k = (y != unk)
    f1_1 = f1_score(y[is_k], pred1[is_k], average='macro')
    f1_2 = f1_score(y[is_k], pred2[is_k], average='macro')
    print(f"Held-out Unknown={unk:12s} | 2-Class Known F1: LGBM_v2={f1_1:.4f} vs Ens_v3_512={f1_2:.4f} | Diff preds on Known={(pred1[is_k]!=pred2[is_k]).sum()}")
