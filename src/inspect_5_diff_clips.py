import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

p_l = lgbm.predict_proba(X_te)
p_s = svc.predict_proba(X_te)

sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")

# OOF scores
folds_arr = df_train['fold'].values
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]
oof_l = np.zeros((len(y), 3))
oof_s = np.zeros((len(y), 3))
for tr, va in folds:
    sc_k = StandardScaler().fit(X_v2_tr[tr])
    Xtr_k, Xva_k = sc_k.transform(X_v2_tr[tr]), sc_k.transform(X_v2_tr[va])
    oof_l[va] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(Xtr_k, y[tr]).predict_proba(Xva_k)
    oof_s[va] = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(Xtr_k, y[tr]).predict_proba(Xva_k)

tau_orig = np.quantile(0.5*oof_l.max(1) + 0.5*oof_s.max(1), 0.10)
tau_agree = np.quantile((0.5*oof_l + 0.5*oof_s).max(1), 0.10)

sc_orig = 0.5*p_l.max(1) + 0.5*p_s.max(1)
sc_agree = (0.5*p_l + 0.5*p_s).max(1)

pred_orig = np.where(sc_orig < tau_orig, 'Unknown', classes[p_l.argmax(1)])
pred_agree = np.where(sc_agree < tau_agree, 'Unknown', classes[p_l.argmax(1)])

diff = np.where(pred_orig != pred_agree)[0]
print(f"Total diff clips: {len(diff)}")
for i in diff:
    print(f"idx={i} file={df_sub.loc[i, 'file_id'][:12]} | D1_orig={pred_orig[i]} | D1_agree={pred_agree[i]}")
    print(f"   LGBM: {dict(zip(classes, p_l[i].round(4)))}")
    print(f"   SVC : {dict(zip(classes, p_s[i].round(4)))}")
    print(f"   sc_orig={sc_orig[i]:.4f} (tau={tau_orig:.4f}) | sc_agree={sc_agree[i]:.4f} (tau={tau_agree:.4f})")
