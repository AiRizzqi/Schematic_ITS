import os, random, warnings, hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

def fit_predict_d1(X_tr_raw, y_tr, X_eval_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_eval_raw)
    
    c1 = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    
    c2 = SVC(
        C=3.0, kernel='rbf', gamma='scale', probability=True,
        class_weight='balanced', random_state=SEED
    ).fit(X_tr, y_tr)
    
    p1 = c1.predict_proba(X_ev)
    p2 = c2.predict_proba(X_ev)
    
    # Closed-set label from C1 (LGBM); Open-set score from 0.5*max(LGBM) + 0.5*max(SVC)
    pred_cls = c1.classes_[p1.argmax(axis=1)]
    open_score = 0.5 * p1.max(axis=1) + 0.5 * p2.max(axis=1)
    return pred_cls, open_score, p1, p2

oof_score_d1 = np.zeros(len(y), dtype=np.float64)
oof_score_d2_lgbm = np.zeros(len(y), dtype=np.float64)
oof_score_d2_svc = np.zeros(len(y), dtype=np.float64)

for tr, va in folds:
    _, sc_d1, p1, p2 = fit_predict_d1(X_train[tr], y[tr], X_train[va])
    oof_score_d1[va] = sc_d1
    oof_score_d2_lgbm[va] = p1.max(axis=1)
    oof_score_d2_svc[va] = p2.max(axis=1)

tau_d1 = float(np.quantile(oof_score_d1, 0.10))
te_cls, te_sc_d1, te_p1, te_p2 = fit_predict_d1(X_train, y, X_test)
te_final_d1 = np.where(te_sc_d1 < tau_d1, 'Unknown', te_cls)

# Also check D2 (ECDF fused score)
ref_l = np.sort(oof_score_d2_lgbm)
ref_s = np.sort(oof_score_d2_svc)
ecdf = lambda ref, x: np.searchsorted(ref, x, side='right') / len(ref)
oof_score_d2 = 0.5 * ecdf(ref_l, oof_score_d2_lgbm) + 0.5 * ecdf(ref_s, oof_score_d2_svc)
tau_d2 = float(np.quantile(oof_score_d2, 0.10))
te_sc_d2 = 0.5 * ecdf(ref_l, te_p1.max(axis=1)) + 0.5 * ecdf(ref_s, te_p2.max(axis=1))
te_final_d2 = np.where(te_sc_d2 < tau_d2, 'Unknown', te_cls)

print(f"=== D1 (Raw Mean Score, q*=0.10) === tau = {tau_d1:.4f}")
print(pd.Series(te_final_d1).value_counts())

print(f"\n=== D2 (ECDF Fused Score, q*=0.10) === tau = {tau_d2:.4f}")
print(pd.Series(te_final_d2).value_counts())

# Compare agreement with C1 submission
sub_c1 = pd.read_csv('submission.csv')
print(f"\nAgreement D1 vs C1 on 814 test clips: {(te_final_d1 == sub_c1['label'].values).sum()} / 814 ({(te_final_d1 != sub_c1['label'].values).sum()} changed)")
print("Cross-tab C1 (rows) vs D1 (cols):")
print(pd.crosstab(sub_c1['label'], pd.Series(te_final_d1, name='D1')))
