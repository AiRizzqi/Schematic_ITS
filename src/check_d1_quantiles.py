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

# Wait: why did D1_v2 get 0.67993? Let's check what happens on v2 if we check the 39 clips where C1=Cendrawasih and D1=Unknown!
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

print("=== 39 CLIPS WHERE C1=Cendrawasih AND D1=Unknown (Rejected by D1_v2) ===")
m_c1c_d1u = (df_info['C1'] == 'Cendrawasih') & (df_info['D1'] == 'Unknown')
print(df_info[m_c1c_d1u].sort_values('D1_sc', ascending=False).head(15).to_string(index=False))

print("\n=== DISTRIBUTION OF D1_sc ON ALL 814 TEST CLIPS ACROSS QUANTILES q ===")
# Compute OOF D1_sc
folds_arr = df_train['fold'].values
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]
oof_sc = np.zeros(len(y))
for tr, va in folds:
    sc_k = StandardScaler().fit(X_v2_tr[tr])
    Xtr_k, Xva_k = sc_k.transform(X_v2_tr[tr]), sc_k.transform(X_v2_tr[va])
    p1 = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(Xtr_k, y[tr]).predict_proba(Xva_k)
    p2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(Xtr_k, y[tr]).predict_proba(Xva_k)
    oof_sc[va] = 0.5*p1.max(1) + 0.5*p2.max(1)

for q in [0.05, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15]:
    tau_q = np.quantile(oof_sc, q)
    pr_q = np.where(df_info['D1_sc'] < tau_q, 'Unknown', classes[p_lgbm.argmax(1)])
    vc = pd.Series(pr_q).value_counts().to_dict()
    print(f"q={q:.2f} | tau={tau_q:.4f} -> {vc}")
