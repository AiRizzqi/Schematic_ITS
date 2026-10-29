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
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

ROOT_DATA = Path('kaggle')
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')

y_clip = df_train['label'].values
folds_clip = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])

def compute_v2_from_signal(y_seg, sr=22050, n_mels=64, hop_length=256, n_fft=2048):
    if len(y_seg) < hop_length:
        y_seg = np.pad(y_seg, (0, hop_length - len(y_seg)))
    S = librosa.feature.melspectrogram(
        y=y_seg, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=1.0
    )
    pcen_S = librosa.pcen(S, sr=sr, hop_length=hop_length)
    feat_mean = np.mean(pcen_S, axis=1)
    feat_std  = np.std(pcen_S, axis=1)
    feat_p90  = np.percentile(pcen_S, 90, axis=1)
    feat_p99  = np.percentile(pcen_S, 99, axis=1)
    feat_max  = np.max(pcen_S, axis=1)
    stats_feat = np.concatenate([feat_mean, feat_std, feat_p90, feat_p99, feat_max])
    
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr/2)
    band_1_9k = np.where((mel_freqs >= 1000) & (mel_freqs <= 9000))[0]
    band_energy = np.sum(pcen_S[band_1_9k, :], axis=0)
    top_k = max(1, int(np.ceil(0.15 * pcen_S.shape[1])))
    top_frame_idx = np.argsort(band_energy)[-top_k:]
    event_spectrum = np.mean(pcen_S[:, top_frame_idx], axis=1)
    return np.concatenate([stats_feat, event_spectrum]).astype(np.float32)

def extract_windows_for_clip(clip_idx, audio_path, sr=22050, win_sec=4.0, hop_sec=2.0):
    y_full, _ = librosa.load(audio_path, sr=sr, mono=True)
    win_len = int(round(win_sec * sr))
    hop_len = int(round(hop_sec * sr))
    total_len = len(y_full)
    
    if total_len <= win_len:
        y_pad = np.pad(y_full, (0, max(0, win_len - total_len)))
        windows = [y_pad]
    else:
        starts = list(range(0, total_len - win_len + 1, hop_len))
        if starts[-1] + win_len < total_len:
            starts.append(total_len - win_len)
        windows = [y_full[s:s + win_len] for s in starts]
        
    feats = np.vstack([compute_v2_from_signal(w, sr=sr) for w in windows])
    n_win = len(windows)
    clip_ids = np.full(n_win, clip_idx, dtype=np.int32)
    weights = np.full(n_win, 1.0 / n_win, dtype=np.float64)
    return feats, clip_ids, weights

if __name__ == '__main__':
    win_feats_path = OUTPUT_DIR / 'w1_train_feats.npy'
    win_cids_path = OUTPUT_DIR / 'w1_train_clip_ids.npy'
    win_wts_path = OUTPUT_DIR / 'w1_train_weights.npy'
    
    if win_feats_path.exists() and win_cids_path.exists() and win_wts_path.exists():
        print("[*] Loading cached W1 window features...")
        X_win = np.load(win_feats_path)
        clip_ids = np.load(win_cids_path)
        sample_weights = np.load(win_wts_path)
    else:
        t0 = time.time()
        train_paths = [ROOT_DATA / r['audio_path'] for _, r in df_train.iterrows()]
        print(f"[*] Extracting W1 windows (4s win, 2s hop) for {len(train_paths)} clips...")
        out = Parallel(n_jobs=-1, batch_size=16)(
            delayed(extract_windows_for_clip)(i, p) for i, p in enumerate(train_paths)
        )
        X_win = np.vstack([o[0] for o in out])
        clip_ids = np.concatenate([o[1] for o in out])
        sample_weights = np.concatenate([o[2] for o in out])
        np.save(win_feats_path, X_win)
        np.save(win_cids_path, clip_ids)
        np.save(win_wts_path, sample_weights)
        print(f"[+] Extracted {len(X_win)} windows in {time.time() - t0:.2f}s.")
        
    y_win = y_clip[clip_ids]
    fold_win = folds_clip[clip_ids]
    
    # 1. Closed-set OOF (4-fold locked, aggregated per clip via mean probability)
    oof_clip_probs = np.zeros((len(y_clip), len(classes)), dtype=np.float64)
    oof_clip_preds = np.empty(len(y_clip), dtype=object)
    
    for k in range(4):
        tr_w = (fold_win != k)
        va_w = (fold_win == k)
        
        # Anti-leakage: Fit scaler ONLY on training windows of fold k
        sc = StandardScaler().fit(X_win[tr_w])
        X_tr_s = sc.transform(X_win[tr_w])
        X_va_s = sc.transform(X_win[va_w])
        
        clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED)
        clf.fit(X_tr_s, y_win[tr_w], sample_weight=sample_weights[tr_w])
        
        win_probs = clf.predict_proba(X_va_s)
        va_clip_indices = np.where(folds_clip == k)[0]
        va_cids = clip_ids[va_w]
        
        for cid in va_clip_indices:
            p_mean = win_probs[va_cids == cid].mean(axis=0)
            oof_clip_probs[cid] = p_mean
            oof_clip_preds[cid] = clf.classes_[p_mean.argmax()]
            
    macro_f1 = f1_score(y_clip, oof_clip_preds, average='macro')
    f1_cls = f1_score(y_clip, oof_clip_preds, average=None, labels=classes)
    
    sg_accs = []
    sg_accs_no_tiny = []
    for sg_id, gdf in df_train.groupby('source_group'):
        idx = gdf.index.values
        acc = accuracy_score(y_clip[idx], oof_clip_preds[idx])
        sg_accs.append(acc)
        if len(idx) > 3:
            sg_accs_no_tiny.append(acc)
            
    # 2. Symmetric LOSO on W1 (retrain without held-out species, aggregate per clip)
    aucs = {}
    for unk in classes:
        is_known_clip = (y_clip != unk)
        is_known_win = (y_win != unk)
        S_max_clip = np.full(len(y_clip), np.nan)
        
        for k in range(4):
            tr_w = is_known_win & (fold_win != k)
            va_w = (fold_win == k)
            
            sc = StandardScaler().fit(X_win[tr_w])
            clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=SEED)
            clf.fit(sc.transform(X_win[tr_w]), y_win[tr_w], sample_weight=sample_weights[tr_w])
            
            win_probs = clf.predict_proba(sc.transform(X_win[va_w]))
            va_cids = clip_ids[va_w]
            for cid in np.where(folds_clip == k)[0]:
                p_mean = win_probs[va_cids == cid].mean(axis=0)
                S_max_clip[cid] = p_mean.max()
                
        y_bin = np.r_[np.ones(is_known_clip.sum()), np.zeros((~is_known_clip).sum())]
        s_bin = np.r_[S_max_clip[is_known_clip], S_max_clip[~is_known_clip]]
        aucs[unk] = roc_auc_score(y_bin, s_bin)
        
    res_w1 = {
        'Config': 'W1 (Window 4s/2s + LR_C1)',
        'Total_Windows': len(X_win),
        'Macro_F1': macro_f1,
        'F1_Bondol': f1_cls[0],
        'F1_Cendra': f1_cls[1],
        'F1_Kutilang': f1_cls[2],
        'Worst_SG_All15': np.min(sg_accs),
        'Worst_SG_n>=16': np.min(sg_accs_no_tiny),
        'Median_SG': np.median(sg_accs),
        'AUROC_Mean': np.mean(list(aucs.values())),
        'AUROC_Min': np.min(list(aucs.values())),
        'AUROC_Bondol': aucs['Bondol Jawa'],
        'AUROC_Cendra': aucs['Cendrawasih'],
        'AUROC_Kutilang': aucs['Kutilang'],
    }
    df_w1 = pd.DataFrame([res_w1])
    print("\n=== HASIL EKSPERIMEN 2 (W1 WINDOWING PADA FOLD TERKUNCI) ===")
    print(df_w1.round(4).to_string(index=False))
    df_w1.to_csv(OUTPUT_DIR / 'step_07_prereg_results.csv', index=False)
