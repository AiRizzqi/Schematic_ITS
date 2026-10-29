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

sub_c1 = pd.read_csv("outputs/submission_C1_0.67251.csv")
sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")

# Reconstruct v3_0.64067 predictions from check
X_ex_tr = np.load(OUTPUT_DIR / 'feats3_extra_train.npy')
X_ex_te = np.load(OUTPUT_DIR / 'feats3_extra_test.npy')
X_512_tr = np.hstack([X_v2_tr, X_ex_tr[:, :64], X_ex_tr[:, 128:192]])
X_512_te = np.hstack([X_v2_te, X_ex_te[:, :64], X_ex_te[:, 128:192]])

df_info = pd.DataFrame({
    'idx': np.arange(len(df_sub)),
    'file_id': df_sub['file_id'].str[:12],
    'C1': sub_c1['label'],
    'D1': sub_d1['label'],
    'LGBM_B': p_lgbm[:, 0].round(3),
    'LGBM_C': p_lgbm[:, 1].round(3),
    'LGBM_K': p_lgbm[:, 2].round(3),
    'SVC_B': p_svc[:, 0].round(3),
    'SVC_C': p_svc[:, 1].round(3),
    'SVC_K': p_svc[:, 2].round(3),
    'LR_C': p_lr[:, 1].round(3),
    'D1_sc': (0.5*p_lgbm.max(1) + 0.5*p_svc.max(1)).round(4)
})

print("=== 15 CLIPS WHERE C1=Unknown AND D1=Cendrawasih (Added by D1_v2 over C1) ===")
m_c1u_d1c = (df_info['C1'] == 'Unknown') & (df_info['D1'] == 'Cendrawasih')
print(df_info[m_c1u_d1c].to_string(index=False))

print("\n=== SUMMARY OF D1=Cendrawasih (52 clips) BY SVC ARGMAX ===")
d1_c = df_info[df_info['D1'] == 'Cendrawasih']
print("SVC argmax on D1's 52 Cendrawasih clips:", pd.Series(classes[p_svc[d1_c.index].argmax(1)]).value_counts().to_dict())
print("LR  argmax on D1's 52 Cendrawasih clips:", pd.Series(classes[p_lr[d1_c.index].argmax(1)]).value_counts().to_dict())
