import json
import io
import contextlib
from pathlib import Path

nb_path = Path("DatSci_NPC Masih Mikir_Notebook.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

import os, sys, random, time, hashlib, warnings
import numpy as np
import pandas as pd
import sklearn, librosa
import soundfile as sf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
ROOT_DATA = Path('kaggle')
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
df_sub = pd.read_csv(ROOT_DATA / 'sample_submission.csv', keep_default_na=False)
feats2_train = np.load(OUTPUT_DIR / 'feats2_train.npy')
feats2_test = np.load(OUTPUT_DIR / 'feats2_test.npy')
train_audio_paths = [ROOT_DATA / row['audio_path'] for _, row in df_train.iterrows()]
test_audio_paths = [ROOT_DATA / 'test' / 'audio' / f"{row['file_id']}.flac" for _, row in df_sub.iterrows()]
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
y = df_train['label'].values
folds = [(np.where(df_train['fold'] != k)[0], np.where(df_train['fold'] == k)[0]) for k in range(4)]

for idx in range(10, 15):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(nb["cells"][idx]["source"], globals())
    out_text = buf.getvalue()
    nb["cells"][idx]["execution_count"] = 52 + (idx - 10)
    nb["cells"][idx]["outputs"] = [
        {
            "name": "stdout",
            "output_type": "stream",
            "text": out_text
        }
    ]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("[+] Populated outputs for Cells 11-15 in DatSci_NPC Masih Mikir_Notebook.ipynb")
