import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

SEED = 42
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(Path('kaggle') / 'sample_submission.csv', keep_default_na=False)
y = df_train['label'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_v2_te = np.load(OUTPUT_DIR / 'feats2_test.npy')
sc = StandardScaler().fit(X_v2_tr)
X_tr, X_te = sc.transform(X_v2_tr), sc.transform(X_v2_te)

lgbm = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(X_tr, y)
svc  = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(X_tr, y)
lr   = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED).fit(X_tr, y)

p_lgbm = lgbm.predict_proba(X_te)
p_svc  = svc.predict_proba(X_te)
p_lr   = lr.predict_proba(X_te)

# Reconstruct v3_0.64067 predictions from update_notebook_stage3.py
import src.test_v3_integrated_openset as t
sc_fn = lambda d: 0.25*(d['v2']['lgbm'].max(1)+d['v2']['svc'].max(1)+d['v3_512']['lgbm'].max(1)+d['v3_512']['svc'].max(1))
cls_fn = lambda d: 0.4*d['v3_512']['lgbm']+0.4*d['v3_512']['xgb']+0.2*d['v3_512']['svc']
tau_v3 = np.quantile(sc_fn(t.oof), 0.10)
pred_v3 = np.where(sc_fn(t.te) < tau_v3, 'Unknown', classes[cls_fn(t.te).argmax(1)])

sub_c1 = pd.read_csv("outputs/submission_C1_0.67251.csv")
sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")

df_info = pd.DataFrame({
    'idx': np.arange(len(df_sub)),
    'file_id': df_sub['file_id'].str[:12],
    'C1_672': sub_c1['label'],
    'D1_679': sub_d1['label'],
    'v3_640': pred_v3,
    'LGBM_v2_C': p_lgbm[:, 1].round(3),
    'SVC_v2_C': p_svc[:, 1].round(3),
    'LR_v2_C': p_lr[:, 1].round(3),
    'D1_v2_sc': (0.5*p_lgbm.max(1) + 0.5*p_svc.max(1)).round(4),
    'v3_sc': sc_fn(t.te).round(4),
})

print("=== 3 CLIPS: D1_v2=Cendrawasih -> v3=Other (Lost by v3!) ===")
print(df_info[(df_info['D1_679'] == 'Cendrawasih') & (df_info['v3_640'] != 'Cendrawasih')].to_string(index=False))

print("\n=== 8 CLIPS: D1_v2=Unknown -> v3=Cendrawasih (Added by v3!) ===")
print(df_info[(df_info['D1_679'] == 'Unknown') & (df_info['v3_640'] == 'Cendrawasih')].to_string(index=False))
