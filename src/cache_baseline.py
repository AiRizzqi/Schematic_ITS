import os
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from joblib import Parallel, delayed

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)

ROOT_DATA = Path('kaggle')
OUTPUT_DIR = Path('outputs')
LOGS_DIR = Path('logs')
SRC_DIR = Path('src')

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

df_train = pd.read_csv(ROOT_DATA / 'train' / 'metadata.csv')
df_sub = pd.read_csv(ROOT_DATA / 'sample_submission.csv', keep_default_na=False)

GROUP_TO_FOLD = {
    'd20bbb9d3f16cea2e0988846afe752fa7233d9de8cffd7b978a1c8096c6a89eb': 0,
    'd7bc3d5bed71ea4c9ab146301ba34f872cb0c68e681ff3cb23328687db112fda': 0,
    '0d9c30be6d4b5d92c8384b9e5fd3cf908e4b8a965c68a9e5a99d56c81c8bb09b': 0,
    '6b857072c74b632b612a73635492716c88e84caf65733651c4b79615b56771c7': 1,
    'feb85101266cbc746f76b5403257002d8bd4f5b73d4375a0acd6029e132df6ab': 1,
    '660c17c0976771310b2cc8ff4db25c3c0638ec870c6a328ea6be82e1b1dbeedb': 1,
    '81b28e5fe98ace507d968e64f7cf87d7c4af112b8d3d19a85b167f462b833bae': 1,
    'c04cd5b92abf641020d05d3c6493551c25788d00c0cf3d20fb547bb5a2218c9b': 2,
    '347254a6f705ce7e515383d02a1c3c81a22ef79a9a2b748e9224327b1a85bbf5': 2,
    '6895fb85e751062fc362a12424f238cdb6ed5164c09df37e3d0323cff46de107': 2,
    '81213a446c8b0bbeb4746c7ef40a25f2c28db396267d00bb37901ec3b1ceba6a': 2,
    '90eace95f77b860fc6f9a3ec8c870c251172f7292ca8f6a3748c8d1355549406': 3,
    '100f6ca56523c6b10f0da48fca4a3100f7e2fad1a2c2389e1c7964a1e3e19cf9': 3,
    '8a3900e65b5389d260970ab05a5415cbbd4a4548cf0e3f9051f786463c0f7ef3': 3,
    'e6af0468065784bb1d6458c2d725d3c40a377f47131365ef8cfc3c20f88b6956': 3
}

df_train['fold'] = df_train['source_group'].map(GROUP_TO_FOLD)
df_train[['file_id', 'audio_path', 'label', 'source_group', 'fold']].to_csv(OUTPUT_DIR / 'folds.csv', index=False)

def extract_features_v2(audio_path, sr=22050, n_mels=64, hop_length=256, n_fft=2048):
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    if len(y) < hop_length:
        y = np.pad(y, (0, hop_length - len(y)))
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=1.0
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

if __name__ == '__main__':
    t0 = time.time()
    train_paths = [ROOT_DATA / r['audio_path'] for _, r in df_train.iterrows()]
    test_paths = [ROOT_DATA / 'test' / 'audio' / f"{r['file_id']}.flac" for _, r in df_sub.iterrows()]
    
    print(f"[*] Extracting train ({len(train_paths)} files)...")
    feats2_train = np.vstack(Parallel(n_jobs=-1, batch_size=32)(delayed(extract_features_v2)(p) for p in train_paths))
    
    print(f"[*] Extracting test ({len(test_paths)} files)...")
    feats2_test = np.vstack(Parallel(n_jobs=-1, batch_size=32)(delayed(extract_features_v2)(p) for p in test_paths))
    
    np.save(OUTPUT_DIR / 'feats2_train.npy', feats2_train)
    np.save(OUTPUT_DIR / 'feats2_test.npy', feats2_test)
    print(f"[+] Done in {time.time() - t0:.2f}s. Shapes: {feats2_train.shape}, {feats2_test.shape}")
