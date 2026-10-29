import os
import random
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
X_train = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_test = np.load(OUTPUT_DIR / 'feats2_test.npy')

y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

Q_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SHARES = [0.10, 0.20, 0.30]

def fit_lgbm_svc(X_tr_raw, y_tr, X_eval_raw):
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
    return p1, p2, c1.classes_

def ecdf_score(ref_sorted, x):
    return np.searchsorted(ref_sorted, x, side='right') / len(ref_sorted)

if __name__ == '__main__':
    print("[*] Running Symmetric LOSO Retrained for C1, D1 (Raw Mean Score), and D2 (ECDF Fused Score)...")
    loso_raw = {}
    for unk in classes:
        is_known = (y != unk)
        s_lgbm = np.full(len(y), np.nan)
        s_svc  = np.full(len(y), np.nan)
        s_c3   = np.full(len(y), np.nan)
        pred_lgbm = np.empty(len(y), dtype=object)
        pred_c3   = np.empty(len(y), dtype=object)
        
        for k in range(4):
            tr = is_known & (folds_arr != k)
            va_all = (folds_arr == k)
            p1, p2, cls_order = fit_lgbm_svc(X_train[tr], y[tr], X_train[va_all])
            p_fusi = 0.5 * p1 + 0.5 * p2
            
            s_lgbm[va_all] = p1.max(axis=1)
            s_svc[va_all]  = p2.max(axis=1)
            s_c3[va_all]   = p_fusi.max(axis=1)
            pred_lgbm[va_all] = cls_order[p1.argmax(axis=1)]
            pred_c3[va_all]   = cls_order[p_fusi.argmax(axis=1)]
            
        loso_raw[unk] = dict(
            is_known=is_known,
            s_lgbm=s_lgbm, s_svc=s_svc, s_c3=s_c3,
            pred_lgbm=pred_lgbm, pred_c3=pred_c3
        )
        
    # Construct LOSO dictionaries for C1, C3, D1, D2
    methods = {}
    for m_name in ['C1 (LGBM)', 'C3 (Fusi 0.5*C1+0.5*C2)', 'D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))', 'D2 (Decoupled: LGBM Lab + ECDF(maxLGBM, maxSVC))']:
        methods[m_name] = {}
        aucs = {}
        for unk, d in loso_raw.items():
            ik = d['is_known']
            if m_name == 'C1 (LGBM)':
                ks = d['s_lgbm'][ik]
                us = d['s_lgbm'][~ik]
                kp = d['pred_lgbm'][ik]
                up = d['pred_lgbm'][~ik]
            elif m_name == 'C3 (Fusi 0.5*C1+0.5*C2)':
                ks = d['s_c3'][ik]
                us = d['s_c3'][~ik]
                kp = d['pred_c3'][ik]
                up = d['pred_c3'][~ik]
            elif m_name == 'D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))':
                ks = 0.5 * d['s_lgbm'][ik] + 0.5 * d['s_svc'][ik]
                us = 0.5 * d['s_lgbm'][~ik] + 0.5 * d['s_svc'][~ik]
                kp = d['pred_lgbm'][ik]
                up = d['pred_lgbm'][~ik]
            elif m_name == 'D2 (Decoupled: LGBM Lab + ECDF(maxLGBM, maxSVC))':
                ref_l = np.sort(d['s_lgbm'][ik])
                ref_s = np.sort(d['s_svc'][ik])
                ks = 0.5 * ecdf_score(ref_l, d['s_lgbm'][ik]) + 0.5 * ecdf_score(ref_s, d['s_svc'][ik])
                us = 0.5 * ecdf_score(ref_l, d['s_lgbm'][~ik]) + 0.5 * ecdf_score(ref_s, d['s_svc'][~ik])
                kp = d['pred_lgbm'][ik]
                up = d['pred_lgbm'][~ik]
                
            y_bin = np.r_[np.ones(len(ks)), np.zeros(len(us))]
            s_bin = np.r_[ks, us]
            aucs[unk] = roc_auc_score(y_bin, s_bin)
            methods[m_name][unk] = dict(k_s=ks, u_s=us, k_p=kp, u_p=up, k_y=y[ik], auc=aucs[unk])
            
    # Print AUROC and Sim-F1 comparison
    summary_rows = []
    for m_name, m_dict in methods.items():
        aucs = {u: m_dict[u]['auc'] for u in classes}
        rng = np.random.RandomState(SEED)
        rows = []
        for unk, d in m_dict.items():
            n_known = len(d['k_s'])
            for share in SHARES:
                n_unk = int(round(share / (1 - share) * n_known))
                draws = [rng.choice(len(d['u_s']), n_unk, replace=True) for _ in range(20)]
                for q in Q_GRID:
                    tau = np.quantile(d['k_s'], q)
                    f1s = []
                    for ix in draws:
                        yt = np.concatenate([d['k_y'], np.array(['Unknown'] * n_unk)])
                        sc_vec = np.concatenate([d['k_s'], d['u_s'][ix]])
                        pr_vec = np.concatenate([d['k_p'], d['u_p'][ix]])
                        f1s.append(f1_score(yt, np.where(sc_vec < tau, 'Unknown', pr_vec), average='macro'))
                    rows.append(dict(held_out=unk, share=share, q=q, f1=np.mean(f1s)))
        df_sim = pd.DataFrame(rows)
        pv = df_sim.pivot_table(index='q', columns='share', values='f1', aggfunc='mean')
        pv['mean_all'] = pv.mean(axis=1)
        q_star = pv['mean_all'].idxmax()
        
        print(f"\n=== {m_name} ===")
        print(f"AUROC: Mean={np.mean(list(aucs.values())):.4f} | Min={np.min(list(aucs.values())):.4f} | Bondol={aucs['Bondol Jawa']:.4f}, Cendra={aucs['Cendrawasih']:.4f}, Kutilang={aucs['Kutilang']:.4f}")
        print(pv.round(4).to_string())
        print(f"--> Best q* = {q_star:.2f} | Mean Sim-F1 = {pv.loc[q_star, 'mean_all']:.4f}")
        summary_rows.append({
            'Method': m_name,
            'Closed_Macro_F1': 0.8646 if 'C3' in m_name else 0.8766,
            'Worst_SG': 0.3125 if 'C3' in m_name else 0.3750,
            'AUROC_Mean': np.mean(list(aucs.values())),
            'AUROC_Min': np.min(list(aucs.values())),
            'Best_q': q_star,
            'SimF1_10': pv.loc[q_star, 0.10],
            'SimF1_20': pv.loc[q_star, 0.20],
            'SimF1_30': pv.loc[q_star, 0.30],
            'SimF1_Mean': pv.loc[q_star, 'mean_all'],
        })
        
    df_sum = pd.DataFrame(summary_rows)
    print("\n=== RINGKASAN PERBANDINGAN TAHAP 2 ===")
    print(df_sum.round(4).to_string(index=False))
    df_sum.to_csv(OUTPUT_DIR / 'step_08b_stage2_results.csv', index=False)
