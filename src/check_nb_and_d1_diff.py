import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

nb = json.loads(Path("DatSci_NPC Masih Mikir_Notebook.ipynb").read_text(encoding="utf-8"))
print(f"Total cells in notebook: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = "".join(c['source']) if isinstance(c['source'], list) else c['source']
    first_line = [l for l in src.splitlines() if l.strip()][1] if len(src.splitlines()) > 1 else src[:60]
    print(f"  Cell {i+1:02d} (exec={c.get('execution_count')}): {first_line}")

# Verify exact D1 vs D1_Consensus comparison on cached feats2_train & feats2_test
SEED = 42
df_train = pd.read_csv("outputs/folds.csv")
df_sub = pd.read_csv("sample_submission.csv", keep_default_na=False)
X_TRAIN = np.load("outputs/feats2_train.npy")
X_TEST = np.load("outputs/feats2_test.npy")
labels_all = df_train["label"].values
folds = [(np.where(df_train["fold"] != k)[0], np.where(df_train["fold"] == k)[0]) for k in range(4)]

def fit_predict_d1_vs_cons(X_tr_raw, y_tr, X_eval_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_eval_raw)
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    svc = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=SEED).fit(X_tr, y_tr)
    p_lgbm = lgbm.predict_proba(X_ev)
    p_svc = svc.predict_proba(X_ev)
    p_fusi = 0.5 * p_lgbm + 0.5 * p_svc
    cls_order = lgbm.classes_
    return {
        "D1": (cls_order[p_lgbm.argmax(1)], 0.5 * p_lgbm.max(1) + 0.5 * p_svc.max(1), cls_order[p_svc.argmax(1)]),
        "D1_Consensus": (cls_order[p_lgbm.argmax(1)], p_fusi.max(1), cls_order[p_svc.argmax(1)])
    }

oof_d1 = np.zeros(len(labels_all))
oof_cons = np.zeros(len(labels_all))
for tr, va in folds:
    res = fit_predict_d1_vs_cons(X_TRAIN[tr], labels_all[tr], X_TRAIN[va])
    oof_d1[va] = res["D1"][1]
    oof_cons[va] = res["D1_Consensus"][1]

tau_d1 = float(np.quantile(oof_d1, 0.10))
tau_cons = float(np.quantile(oof_cons, 0.10))
print(f"\ntau_D1 (q=0.10) = {tau_d1:.4f} | tau_Cons (q=0.10) = {tau_cons:.4f}")

res_te = fit_predict_d1_vs_cons(X_TRAIN, labels_all, X_TEST)
lab_lgbm, s_d1, lab_svc = res_te["D1"]
_, s_cons, _ = res_te["D1_Consensus"]

pred_d1 = np.where(s_d1 < tau_d1, "Unknown", lab_lgbm)
pred_cons = np.where(s_cons < tau_cons, "Unknown", lab_lgbm)

diff_idx = np.where(pred_d1 != pred_cons)[0]
print(f"Total changed clips between D1 and D1_Consensus: {len(diff_idx)}")
for idx in diff_idx:
    fid = df_sub.iloc[idx]["file_id"]
    print(f"  Idx {idx:3d} | {fid[:12]} | LGBM={lab_lgbm[idx]:11s} | SVC={lab_svc[idx]:11s} | s_D1={s_d1[idx]:.4f} | s_Cons={s_cons[idx]:.4f} | D1={pred_d1[idx]:11s} -> Cons={pred_cons[idx]:11s}")
