import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score
from lightgbm import LGBMClassifier

SEED = 42
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
y = df_train['label'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds_arr = df_train['fold'].values
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_tr = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_v2_te = np.load(OUTPUT_DIR / 'feats2_test.npy')

# Compute LOSO predictions
loso_p_lgbm = {unk: np.zeros((len(y), 2)) for unk in classes}
loso_p_svc  = {unk: np.zeros((len(y), 2)) for unk in classes}

for unk in classes:
    for tr, va in folds:
        tr_k = tr[y[tr] != unk]
        sc = StandardScaler().fit(X_v2_tr[tr_k])
        Xtr_k, Xva_k = sc.transform(X_v2_tr[tr_k]), sc.transform(X_v2_tr[va])
        
        c1 = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight='balanced', random_state=SEED, verbose=-1, n_jobs=-1).fit(Xtr_k, y[tr_k])
        c2 = SVC(C=3.0, kernel='rbf', gamma='scale', probability=True, class_weight='balanced', random_state=SEED).fit(Xtr_k, y[tr_k])
        
        loso_p_lgbm[unk][va] = c1.predict_proba(Xva_k)
        loso_p_svc[unk][va]  = c2.predict_proba(Xva_k)

# Fine grid of q
q_fine = [0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
shares = [0.10, 0.20, 0.30]

print("=== FINE GRID OF q FOR D1_agree: max_c (0.5*P_LGBM + 0.5*P_SVC) ===")
results = []
for q in q_fine:
    all_f1 = []
    sh_f1 = {sh: [] for sh in shares}
    for unk in classes:
        is_k = (y != unk)
        k_cls = np.array([c for c in classes if c != unk])
        p1, p2 = loso_p_lgbm[unk], loso_p_svc[unk]
        # Consensus probability
        p_c = 0.5 * p1 + 0.5 * p2
        sc = p_c.max(axis=1)
        pr = k_cls[p_c.argmax(axis=1)]
        
        idx_k, idx_u = np.where(is_k)[0], np.where(~is_k)[0]
        tau_q = np.quantile(sc[idx_k], q)
        
        for sh in shares:
            n_u = int(round(len(idx_k)*sh/(1-sh)))
            rng = np.random.RandomState(SEED)
            sel_u = rng.choice(idx_u, size=n_u, replace=(n_u > len(idx_u)))
            all_idx = np.concatenate([idx_k, sel_u])
            y_true = np.where(is_k[all_idx], y[all_idx], 'Unknown')
            y_hat  = np.where(sc[all_idx] < tau_q, 'Unknown', pr[all_idx])
            val = f1_score(y_true, y_hat, labels=list(k_cls)+['Unknown'], average='macro')
            all_f1.append(val)
            sh_f1[sh].append(val)
    mean_f1 = np.mean(all_f1)
    results.append({
        'q': q,
        'mean_all': mean_f1,
        'sh_0.1': np.mean(sh_f1[0.10]),
        'sh_0.2': np.mean(sh_f1[0.20]),
        'sh_0.3': np.mean(sh_f1[0.30]),
    })

df_res = pd.DataFrame(results)
print(df_res.to_string(index=False))
