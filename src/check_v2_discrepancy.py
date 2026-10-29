import numpy as np
import pandas as pd
import sklearn
import librosa
import soundfile as sf
import scipy
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

print("=== VERSI PUSTAKA LOKAL vs KAGGLE (Sel 10 Notebook) ===")
print(f"Lokal  : numpy={np.__version__}, sklearn={sklearn.__version__}, librosa={librosa.__version__}, soundfile={sf.__version__}, scipy={scipy.__version__}")
print(f"Kaggle : numpy=2.1.3, sklearn=1.6.1, librosa=0.11.0")

ROOT_DATA = Path('kaggle')
OUTPUT_DIR = Path('outputs')
df_train = pd.read_csv(OUTPUT_DIR / 'folds.csv')
y = df_train['label'].values
folds_arr = df_train['fold'].values
classes = np.array(['Bondol Jawa', 'Cendrawasih', 'Kutilang'])
folds = [(np.where(folds_arr != k)[0], np.where(folds_arr == k)[0]) for k in range(4)]

def eval_feats(X, name=""):
    oof_preds = np.empty(len(y), dtype=object)
    for tr, va in folds:
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000, random_state=42)
        clf.fit(sc.transform(X[tr]), y[tr])
        oof_preds[va] = clf.predict(sc.transform(X[va]))
    macro = f1_score(y, oof_preds, average='macro')
    per_cls = f1_score(y, oof_preds, average=None, labels=classes)
    sg_accs = [accuracy_score(y[gdf.index], oof_preds[gdf.index]) for _, gdf in df_train.groupby('source_group')]
    print(f"[{name:30s}] Macro-F1={macro:.4f} | Cls={np.round(per_cls, 3)} | WorstSG={np.min(sg_accs):.3f} | MedSG={np.median(sg_accs):.3f}")
    return macro, per_cls, np.min(sg_accs), np.median(sg_accs)

X_cached = np.load(OUTPUT_DIR / 'feats2_train.npy')
print("\n--- Evaluasi Fitur v2 yang ada di Notebook saat ini (Sel 6) ---")
eval_feats(X_cached, "Gabungan (Sel 6 saat ini)")
eval_feats(X_cached[:, :320], "PCEN stat saja (Sel 6)")
eval_feats(X_cached[:, 320:], "Frame kejadian saja (Sel 6)")
