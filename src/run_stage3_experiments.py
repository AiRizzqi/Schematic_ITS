import os
import time
import random
import warnings
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

ROOT_DATA = Path('kaggle')
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(ROOT_DATA / 'sample_submission.csv', keep_default_na=False)

y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

X_v2_train = np.load(OUTPUT_DIR / 'feats2_train.npy')
X_v2_test = np.load(OUTPUT_DIR / 'feats2_test.npy')

def extract_extra_v3_one(audio_path, sr=22050, n_mels=64, hop_length=256, n_fft=2048):
    y_sig, _ = librosa.load(audio_path, sr=sr, mono=True)
    S = librosa.feature.melspectrogram(
        y=y_sig, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=1.0
    )
    pcen_S = librosa.pcen(S, sr=sr, hop_length=hop_length)
    
    # 1. Foreground - Background spectral contrast (64 dim)
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr/2)
    band_1_9k = np.where((mel_freqs >= 1000) & (mel_freqs <= 9000))[0]
    band_energy = np.sum(pcen_S[band_1_9k, :], axis=0)
    n_frames = pcen_S.shape[1]
    top_k = max(1, int(np.ceil(0.15 * n_frames)))
    bot_k = max(1, int(np.ceil(0.50 * n_frames)))
    order = np.argsort(band_energy)
    fg_spec = np.mean(pcen_S[:, order[-top_k:]], axis=1)
    bg_spec = np.mean(pcen_S[:, order[:bot_k]], axis=1)
    fg_bg_contrast = fg_spec - bg_spec
    
    # 2. Quantile contrast p95 - p50 per band (64 dim)
    p95 = np.percentile(pcen_S, 95, axis=1)
    p50 = np.percentile(pcen_S, 50, axis=1)
    q_contrast = p95 - p50
    
    # 3. Temporal modulation: mean absolute frame-to-frame difference (64 dim)
    if n_frames > 1:
        delta_mod = np.mean(np.abs(np.diff(pcen_S, axis=1)), axis=1)
    else:
        delta_mod = np.zeros(n_mels, dtype=np.float32)
        
    return np.concatenate([fg_bg_contrast, q_contrast, delta_mod]).astype(np.float32)

if __name__ == '__main__':
    v3_tr_path = OUTPUT_DIR / 'feats3_extra_train.npy'
    v3_te_path = OUTPUT_DIR / 'feats3_extra_test.npy'
    if not v3_tr_path.exists() or not v3_te_path.exists():
        t0 = time.time()
        print("[*] Extracting extra 192 bioacoustic features (v3) for train & test...")
        tr_paths = [ROOT_DATA / r['audio_path'] for _, r in df_train.iterrows()]
        te_paths = [ROOT_DATA / 'test' / 'audio' / f"{r['file_id']}.flac" for _, r in df_sub.iterrows()]
        extra_tr = np.vstack(Parallel(n_jobs=-1)(delayed(extract_extra_v3_one)(p) for p in tr_paths))
        extra_te = np.vstack(Parallel(n_jobs=-1)(delayed(extract_extra_v3_one)(p) for p in te_paths))
        np.save(v3_tr_path, extra_tr)
        np.save(v3_te_path, extra_te)
        print(f"[+] Extracted v3 extra features in {time.time() - t0:.2f}s.")
    else:
        extra_tr = np.load(v3_tr_path)
        extra_te = np.load(v3_te_path)
        
    X_v3_train = np.hstack([X_v2_train, extra_tr])
    X_v3_test = np.hstack([X_v2_test, extra_te])
    print(f"[*] Shapes: v2={X_v2_train.shape}, v3={X_v3_train.shape}")

    def fit_models(X_tr_raw, y_tr, X_ev_raw):
        sc = StandardScaler().fit(X_tr_raw)
        X_tr = sc.transform(X_tr_raw)
        X_ev = sc.transform(X_ev_raw)
        
        uniq_cls = np.unique(y_tr)
        cls_map = {c: i for i, c in enumerate(uniq_cls)}
        y_tr_idx = np.array([cls_map[c] for c in y_tr])
        
        # Sample weights balanced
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
        
        lr = LogisticRegression(
            C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED
        ).fit(X_tr, y_tr)
        
        return {
            'lgbm': lgbm.predict_proba(X_ev),
            'xgb': xgb.predict_proba(X_ev),
            'svc': svc.predict_proba(X_ev),
            'lr': lr.predict_proba(X_ev),
            'classes': lgbm.classes_
        }

    def norm_entropy_conf(p):
        # 1 - normalized Shannon entropy
        p_clip = np.clip(p, 1e-12, 1.0)
        ent = -np.sum(p_clip * np.log(p_clip), axis=1) / np.log(p.shape[1])
        return 1.0 - ent

    for feat_name, X_data in [('v2 (384d)', X_v2_train), ('v3 (576d)', X_v3_train)]:
        print(f"\n================ EVALUASI PADA FITUR: {feat_name} ================")
        oof_p = {k: np.zeros((len(y), 3)) for k in ['lgbm', 'xgb', 'svc', 'lr']}
        for tr, va in folds:
            res = fit_models(X_data[tr], y[tr], X_data[va])
            for k in oof_p:
                oof_p[k][va] = res[k]
                
        # Closed-set candidates
        closed_candidates = {
            'LGBM': oof_p['lgbm'],
            'XGB': oof_p['xgb'],
            '0.5*LGBM + 0.5*XGB': 0.5 * oof_p['lgbm'] + 0.5 * oof_p['xgb'],
            '0.5*LGBM + 0.5*SVC': 0.5 * oof_p['lgbm'] + 0.5 * oof_p['svc'],
            '0.4*LGBM + 0.4*XGB + 0.2*SVC': 0.4 * oof_p['lgbm'] + 0.4 * oof_p['xgb'] + 0.2 * oof_p['svc'],
        }
        for cname, prob in closed_candidates.items():
            preds = classes[prob.argmax(axis=1)]
            mf1 = f1_score(y, preds, average='macro')
            cf1 = f1_score(y, preds, average=None, labels=classes)
            sg_accs = [accuracy_score(y[gdf.index], preds[gdf.index]) for _, gdf in df_train.groupby('source_group')]
            print(f"[{cname:28s}] Macro-F1={mf1:.4f} | B/C/K={cf1[0]:.4f}/{cf1[1]:.4f}/{cf1[2]:.4f} | WorstSG={np.min(sg_accs):.4f} | MedSG={np.median(sg_accs):.4f}")

        # LOSO Open-Set evaluation
        loso_res = {unk: {} for unk in classes}
        for unk in classes:
            is_known = (y != unk)
            k_classes = np.array([c for c in classes if c != unk])
            p_store = {k: np.zeros((len(y), 2)) for k in ['lgbm', 'xgb', 'svc', 'lr']}
            for tr, va in folds:
                tr_k = tr[y[tr] != unk]
                res = fit_models(X_data[tr_k], y[tr_k], X_data[va])
                for k in p_store:
                    p_store[k][va] = res[k]
            loso_res[unk] = p_store

        # Define open-set strategies to compare
        strategies = [
            ('D1 (LGBM Lab | 0.5*maxLGBM + 0.5*maxSVC)',
             lambda d: d['lgbm'],
             lambda d: 0.5 * d['lgbm'].max(axis=1) + 0.5 * d['svc'].max(axis=1)),
            ('M1 (0.5*LGBM+0.5*XGB Lab | 0.5*maxLGBM + 0.5*maxSVC)',
             lambda d: 0.5 * d['lgbm'] + 0.5 * d['xgb'],
             lambda d: 0.5 * d['lgbm'].max(axis=1) + 0.5 * d['svc'].max(axis=1)),
            ('M2 (0.5*LGBM+0.5*XGB Lab | 1/3*(maxLGBM+maxXGB+maxSVC))',
             lambda d: 0.5 * d['lgbm'] + 0.5 * d['xgb'],
             lambda d: (d['lgbm'].max(axis=1) + d['xgb'].max(axis=1) + d['svc'].max(axis=1)) / 3.0),
            ('M3 (LGBM Lab | 0.5*EntConf(LGBM) + 0.5*EntConf(SVC))',
             lambda d: d['lgbm'],
             lambda d: 0.5 * norm_entropy_conf(d['lgbm']) + 0.5 * norm_entropy_conf(d['svc'])),
        ]

        print(f"\n--- Evaluasi LOSO Open-Set pada {feat_name} ---")
        for sname, cls_fn, sc_fn in strategies:
            aurocs = []
            sim_f1s_q10 = []
            sim_f1s_q15 = []
            for unk in classes:
                is_known = (y != unk)
                k_classes = np.array([c for c in classes if c != unk])
                d = loso_res[unk]
                scores = sc_fn(d)
                pred_2c = k_classes[cls_fn(d).argmax(axis=1)]
                aurocs.append(roc_auc_score(is_known.astype(int), scores))
                
                idx_k = np.where(is_known)[0]
                idx_u = np.where(~is_known)[0]
                n_k = len(idx_k)
                
                for q_val, target_list in [(0.10, sim_f1s_q10), (0.15, sim_f1s_q15)]:
                    tau_q = np.quantile(scores[idx_k], q_val)
                    for sh in [0.10, 0.20, 0.30]:
                        n_u_target = int(round(n_k * sh / (1.0 - sh)))
                        rng = np.random.RandomState(SEED)
                        rep = n_u_target > len(idx_u)
                        sel_u = rng.choice(idx_u, size=n_u_target, replace=rep)
                        all_idx = np.concatenate([idx_k, sel_u])
                        y_true = np.where(is_known[all_idx], y[all_idx], 'Unknown')
                        y_hat = np.where(scores[all_idx] < tau_q, 'Unknown', pred_2c[all_idx])
                        eval_labels = list(k_classes) + ['Unknown']
                        target_list.append(f1_score(y_true, y_hat, labels=eval_labels, average='macro'))
            print(f"[{sname:55s}] AUROC Mean={np.mean(aurocs):.4f} (Min={np.min(aurocs):.4f}) | SimF1@q0.10={np.mean(sim_f1s_q10):.4f} | SimF1@q0.15={np.mean(sim_f1s_q15):.4f}")
