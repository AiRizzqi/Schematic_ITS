import os, random, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score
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

oof_lgbm = np.zeros((len(y), 3))
oof_svc  = np.zeros((len(y), 3))
for tr, va in folds:
    sc = StandardScaler().fit(X_v2_tr[tr])
    X_tr, X_va = sc.transform(X_v2_tr[tr]), sc.transform(X_v2_tr[va])
    c1 = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y[tr])
    c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y[tr])
    oof_lgbm[va] = c1.predict_proba(X_va)
    oof_svc[va]  = c2.predict_proba(X_va)

sc_f = StandardScaler().fit(X_v2_tr)
X_tr_f, X_te_f = sc_f.transform(X_v2_tr), sc_f.transform(X_v2_te)
te_lgbm = LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=15,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
    class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1
).fit(X_tr_f, y).predict_proba(X_te_f)
te_svc = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr_f, y).predict_proba(X_te_f)

# Compare on OOF when LGBM and SVC agree vs disagree!
pred_l_oof = classes[oof_lgbm.argmax(axis=1)]
pred_s_oof = classes[oof_svc.argmax(axis=1)]
disagree_oof = (pred_l_oof != pred_s_oof)
print(f"OOF Disagreement between LGBM and SVC: {disagree_oof.sum()} / {len(y)} clips")
print(f"  - Accuracy of LGBM when LGBM == SVC ({ (~disagree_oof).sum() } clips): {accuracy_score(y[~disagree_oof], pred_l_oof[~disagree_oof]):.4f}")
print(f"  - Accuracy of LGBM when LGBM != SVC ({ disagree_oof.sum() } clips): {accuracy_score(y[disagree_oof], pred_l_oof[disagree_oof]):.4f}")
print(f"  - Accuracy of SVC  when LGBM != SVC ({ disagree_oof.sum() } clips): {accuracy_score(y[disagree_oof], pred_s_oof[disagree_oof]):.4f}")

# Check in D1_v2 on Test Set: how many of the 464 non-Unknown clips had LGBM != SVC?!
tau_d1 = np.quantile(0.5*oof_lgbm.max(axis=1) + 0.5*oof_svc.max(axis=1), 0.10)
sc_d1_te = 0.5*te_lgbm.max(axis=1) + 0.5*te_svc.max(axis=1)
known_d1_te = sc_d1_te >= tau_d1
pred_l_te = classes[te_lgbm.argmax(axis=1)]
pred_s_te = classes[te_svc.argmax(axis=1)]
disagree_te_known = known_d1_te & (pred_l_te != pred_s_te)
print(f"\nTest Clips accepted as Known by D1_v2 where LGBM != SVC: {disagree_te_known.sum()} clips!")
if disagree_te_known.sum() > 0:
    df_dis = pd.DataFrame({
        'LGBM_pred': pred_l_te[disagree_te_known],
        'LGBM_maxP': te_lgbm.max(axis=1)[disagree_te_known].round(4),
        'SVC_pred': pred_s_te[disagree_te_known],
        'SVC_maxP': te_svc.max(axis=1)[disagree_te_known].round(4),
        'SVC_P_on_LGBM_cls': [te_svc[i, te_lgbm[i].argmax()].round(4) for i in np.where(disagree_te_known)[0]]
    })
    print(df_dis.to_string())
