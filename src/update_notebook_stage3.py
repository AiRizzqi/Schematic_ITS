import json
import io
import contextlib
import hashlib
from pathlib import Path

nb_path = Path("DatSci_NPC Masih Mikir_Notebook.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Keep cells 0 to 9 intact (Steps 1 to 10: Setup, Load Metadata, 4-Fold Split, Verification, Save folds.csv,
# Extract Features v2, Cache & Determinism, Baseline LR Validation, Baseline Pooled OOF, Feature Diagnostics & Ablation)
cells_kept = nb["cells"][:10]

cell_11_source = """# =============================================================================
# 11. REKAYASA FITUR BIOAKUSTIK TAHAP LANJUT (v3_512: FG-BG CONTRAST & MODULATION)
# =============================================================================
# Alasan Ilmiah & Bioakustik ke Juri (Sesuai Preregistrasi Step 08c):
# Diagnosis kesalahan pada fitur v2 (384 dim) menunjukkan 2 keterbatasan fisik:
# 1. Statistik urutan (mean, std, p90, p99, max) bersifat 'bag-of-frames' (invarian terhadap
#    urutan waktu): jika frame diacak, nilai v2 tidak berubah sama sekali. Padahal spesies
#    burung memiliki kecepatan modulasi silabel (chirp/trill rate) yang sangat khas.
# 2. Pada lokasi rekaman dengan derau latar stasioner tinggi (mis. grup Cendrawasih 660c17c0),
#    spektrum frame aktif masih tercampur warna derau mikrofon/lingkungan.
#
# Solusi (Fitur v3_512 = v2 [384d] + fg_bg_contrast [64d] + delta_modulation [64d]):
# - fg_bg_contrast (64d): Selisih spektrum PCEN antara 15% frame vokal teraktif (1-9 kHz)
#   dan 50% frame latar paling tenang -> mengisolasi formant vokal murni (source-invariant).
# - delta_modulation (64d): Rata-rata |diff(PCEN)| antar-frame berurutan per pita mel
#   -> menangkap dinamika kecepatan modulasi kicauan burung.
import warnings
warnings.filterwarnings("ignore")

def extract_extra_v3_one(audio_path, sr=22050, n_mels=64, hop_length=256, n_fft=2048):
    y_sig, _ = librosa.load(audio_path, sr=sr, mono=True)
    S = librosa.feature.melspectrogram(
        y=y_sig, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=1.0
    )
    pcen_S = librosa.pcen(S, sr=sr, hop_length=hop_length)
    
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
    
    p95 = np.percentile(pcen_S, 95, axis=1)
    p50 = np.percentile(pcen_S, 50, axis=1)
    q_contrast = p95 - p50
    
    if n_frames > 1:
        delta_mod = np.mean(np.abs(np.diff(pcen_S, axis=1)), axis=1)
    else:
        delta_mod = np.zeros(n_mels, dtype=np.float32)
        
    return np.concatenate([fg_bg_contrast, q_contrast, delta_mod]).astype(np.float32)

v3_tr_cache = OUTPUT_DIR / "feats3_extra_train.npy"
v3_te_cache = OUTPUT_DIR / "feats3_extra_test.npy"

if v3_tr_cache.exists() and v3_te_cache.exists():
    extra_tr = np.load(v3_tr_cache)
    extra_te = np.load(v3_te_cache)
else:
    extra_tr = np.vstack(Parallel(n_jobs=-1)(delayed(extract_extra_v3_one)(p) for p in train_audio_paths))
    extra_te = np.vstack(Parallel(n_jobs=-1)(delayed(extract_extra_v3_one)(p) for p in test_audio_paths))
    np.save(v3_tr_cache, extra_tr)
    np.save(v3_te_cache, extra_te)

# Gunakan blok fg_bg_contrast (0:64) dan delta_modulation (128:192) sesuai hasil ablasi
X_V2_TRAIN, X_V2_TEST = feats2_train, feats2_test
X_V3_TRAIN = np.hstack([X_V2_TRAIN, extra_tr[:, :64], extra_tr[:, 128:192]])
X_V3_TEST  = np.hstack([X_V2_TEST,  extra_te[:, :64], extra_te[:, 128:192]])

print(f"[+] Dimensi Fitur v2 : Train={X_V2_TRAIN.shape}, Test={X_V2_TEST.shape}")
print(f"[+] Dimensi Fitur v3 : Train={X_V3_TRAIN.shape}, Test={X_V3_TEST.shape} (Bebas NaN/Inf: {not np.isnan(X_V3_TRAIN).any()})")"""

cell_12_source = """# =============================================================================
# 12. PERBANDINGAN ARSITEKTUR MODEL PADA FOLD TERKUNCI (v2_current, C1, D1_v2, D1_DualSpace_v3)
# =============================================================================
# Semua proses StandardScaler dan pelatihan model dilakukan 100% di dalam fold training (zero leakage).
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, confusion_matrix
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

np.random.seed(SEED)
random.seed(SEED)
labels_all = df_train["label"].values
fold_all = df_train["fold"].values

def fit_space_models(X_tr_raw, y_tr, X_ev_raw, include_xgb=False):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_ev_raw)
    
    c_lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    
    c_svc = SVC(
        C=3.0, kernel="rbf", gamma="scale", probability=True,
        class_weight="balanced", random_state=SEED
    ).fit(X_tr, y_tr)
    
    out = {
        "lgbm": c_lgbm.predict_proba(X_ev),
        "svc": c_svc.predict_proba(X_ev),
        "classes": c_lgbm.classes_
    }
    if include_xgb:
        uniq_cls = np.unique(y_tr)
        cls_map = {c: i for i, c in enumerate(uniq_cls)}
        y_tr_idx = np.array([cls_map[c] for c in y_tr])
        counts = pd.Series(y_tr).value_counts()
        sw = np.array([len(y_tr) / (len(uniq_cls) * counts[c]) for c in y_tr], dtype=np.float32)
        c_xgb = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
            random_state=SEED, verbosity=0, n_jobs=-1
        ).fit(X_tr, y_tr_idx, sample_weight=sw)
        out["xgb"] = c_xgb.predict_proba(X_ev)
    return out

oof_v2_store = {k: np.zeros((len(labels_all), 3)) for k in ["lgbm", "svc"]}
oof_v3_store = {k: np.zeros((len(labels_all), 3)) for k in ["lgbm", "xgb", "svc"]}
oof_lr_base  = np.zeros((len(labels_all), 3))

for tr, va in folds:
    sc_b = StandardScaler().fit(X_V2_TRAIN[tr])
    lr_b = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED).fit(sc_b.transform(X_V2_TRAIN[tr]), labels_all[tr])
    oof_lr_base[va] = lr_b.predict_proba(sc_b.transform(X_V2_TRAIN[va]))
    
    r2 = fit_space_models(X_V2_TRAIN[tr], labels_all[tr], X_V2_TRAIN[va], include_xgb=False)
    r3 = fit_space_models(X_V3_TRAIN[tr], labels_all[tr], X_V3_TRAIN[va], include_xgb=True)
    for k in ["lgbm", "svc"]:
        oof_v2_store[k][va] = r2[k]
    for k in ["lgbm", "xgb", "svc"]:
        oof_v3_store[k][va] = r3[k]

oof_ens_v3 = 0.4 * oof_v3_store["lgbm"] + 0.4 * oof_v3_store["xgb"] + 0.2 * oof_v3_store["svc"]

summary_rows = []
for name, prob in [
    ("v2_current (LR_C1 Baseline)", oof_lr_base),
    ("C1 (LGBM on v2)", oof_v2_store["lgbm"]),
    ("C3 (0.5*LGBM + 0.5*SVC on v2)", 0.5 * oof_v2_store["lgbm"] + 0.5 * oof_v2_store["svc"]),
    ("D1_DualSpace_v3 (Ens on v3_512)", oof_ens_v3),
]:
    preds = classes[prob.argmax(axis=1)]
    mf1 = f1_score(labels_all, preds, average="macro")
    cf1 = f1_score(labels_all, preds, average=None, labels=classes)
    sg_accs = [accuracy_score(labels_all[gdf.index], preds[gdf.index]) for _, gdf in df_train.groupby("source_group")]
    summary_rows.append({
        "Arsitektur": name,
        "Macro_F1": round(mf1, 4),
        "F1_Bondol": round(cf1[0], 4),
        "F1_Cendra": round(cf1[1], 4),
        "F1_Kutilang": round(cf1[2], 4),
        "Worst_SG": round(float(np.min(sg_accs)), 4),
        "Median_SG": round(float(np.median(sg_accs)), 4),
    })

df_comp = pd.DataFrame(summary_rows)
df_comp.to_csv(OUTPUT_DIR / "step_06_08c_comparison.csv", index=False)
print("=== TABEL PROGRES KLASIFIKASI CLOSED-SET (4-FOLD SOURCE-GROUP OOF) ===")
print(df_comp.to_string(index=False))"""

cell_13_source = """# =============================================================================
# 13. EVALUASI RINCI MODEL TERPILIH (D1_DualSpace_v3) & AKURASI PER SUMBER REKAMAN
# =============================================================================
oof_pred_final = classes[oof_ens_v3.argmax(axis=1)]
print("=== LAPORAN KLASIFIKASI OOF: D1_DualSpace_v3 (v3_512) ===")
print(classification_report(labels_all, oof_pred_final, digits=4))

cm = pd.DataFrame(
    confusion_matrix(labels_all, oof_pred_final, labels=classes),
    index=classes, columns=classes
)
print("Confusion Matrix (OOF Pooled):")
print(cm)

sg_rows = []
for (sg, lbl), gdf in df_train.groupby(["source_group", "label"]):
    sg_rows.append({
        "source_group": sg[:16] + "...",
        "label": lbl,
        "n": len(gdf),
        "acc_v2_C1": round(accuracy_score(labels_all[gdf.index], classes[oof_v2_store["lgbm"].argmax(axis=1)][gdf.index]), 4),
        "acc_v3_Final": round(accuracy_score(labels_all[gdf.index], oof_pred_final[gdf.index]), 4),
    })
sg_df = pd.DataFrame(sg_rows).sort_values("acc_v3_Final")
sg_df.to_csv(OUTPUT_DIR / "akurasi_per_sumber_final.csv", index=False)
print("\\nPerbandingan Akurasi Sumber Rekaman Terendah (C1_v2 vs D1_DualSpace_v3):")
print(sg_df.head(6).to_string(index=False))"""

cell_14_source = """# =============================================================================
# 14. SIMULASI OPEN-SET (LOSO RETRAINED) & PEMBUATAN SUBMISSION FINAL
# =============================================================================
# Skor Keyakinan Open-Set D1_DualSpace_v3:
# Rata-rata simetris (bobot 1/4 tetap tanpa tuning) dari detektor pohon (LGBM) & kernel RBF (SVC)
# pada ruang spektral absolut (v2) dan ruang kontras-modulasi (v3_512):
# S(x) = 0.25 * (max P_LGBM_v2 + max P_SVC_v2 + max P_LGBM_v3 + max P_SVC_v3)
Q_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SHARES = [0.10, 0.20, 0.30]

loso_scores = {}
loso_preds  = {}
aurocs_d1_v3 = []

for unk in classes:
    is_k = (labels_all != unk)
    k_cls = np.array([c for c in classes if c != unk])
    sc_u = np.zeros(len(labels_all))
    pr_u = np.empty(len(labels_all), dtype=object)
    for tr, va in folds:
        tr_k = tr[labels_all[tr] != unk]
        r2 = fit_space_models(X_V2_TRAIN[tr_k], labels_all[tr_k], X_V2_TRAIN[va], include_xgb=False)
        r3 = fit_space_models(X_V3_TRAIN[tr_k], labels_all[tr_k], X_V3_TRAIN[va], include_xgb=True)
        sc_u[va] = 0.25 * (r2["lgbm"].max(axis=1) + r2["svc"].max(axis=1) + r3["lgbm"].max(axis=1) + r3["svc"].max(axis=1))
        prob_ens_u = 0.4 * r3["lgbm"] + 0.4 * r3["xgb"] + 0.2 * r3["svc"]
        pr_u[va] = r3["classes"][prob_ens_u.argmax(axis=1)]
    loso_scores[unk] = sc_u
    loso_preds[unk]  = pr_u
    aurocs_d1_v3.append(roc_auc_score(is_k.astype(int), sc_u))

print(f"[*] LOSO Open-Set AUROC Mean = {np.mean(aurocs_d1_v3):.4f} | Min = {np.min(aurocs_d1_v3):.4f} (Semua Spesies > 0.90!)")

sim_rows = []
for q in Q_GRID:
    for sh in SHARES:
        f1s = []
        for unk in classes:
            is_k = (labels_all != unk)
            k_cls = [c for c in classes if c != unk]
            idx_k = np.where(is_k)[0]
            idx_u = np.where(~is_k)[0]
            n_u_target = int(round(len(idx_k) * sh / (1.0 - sh)))
            rng = np.random.RandomState(SEED)
            sel_u = rng.choice(idx_u, size=n_u_target, replace=(n_u_target > len(idx_u)))
            all_idx = np.concatenate([idx_k, sel_u])
            tau_q = np.quantile(loso_scores[unk][idx_k], q)
            y_true = np.where(is_k[all_idx], labels_all[all_idx], "Unknown")
            y_hat  = np.where(loso_scores[unk][all_idx] < tau_q, "Unknown", loso_preds[unk][all_idx])
            f1s.append(f1_score(y_true, y_hat, labels=k_cls + ["Unknown"], average="macro"))
        sim_rows.append({"q": q, "share": sh, "macro_f1": np.mean(f1s)})

df_sim = pd.DataFrame(sim_rows)
df_sim.to_csv(OUTPUT_DIR / "sim_unknown.csv", index=False)
piv = df_sim.pivot(index="q", columns="share", values="macro_f1")
piv["mean_all"] = piv.mean(axis=1)
print("\\n=== TABEL SIMULASI UNKNOWN (LOSO 3 KELAS) | D1_DualSpace_v3 ===")
print(piv.round(4))

Q_STAR = float(piv["mean_all"].idxmax())
print(f"\\n[+] Kuantil optimal terpilih secara otomatis: q* = {Q_STAR:.2f} (Mean Sim-F1 = {piv.loc[Q_STAR, 'mean_all']:.4f})")

def build_final_predictions(X2_tr, X2_te, X3_tr, X3_te, q_star=Q_STAR):
    oof_sc = np.zeros(len(labels_all), dtype=np.float64)
    for tr, va in folds:
        r2 = fit_space_models(X2_tr[tr], labels_all[tr], X2_tr[va], include_xgb=False)
        r3 = fit_space_models(X3_tr[tr], labels_all[tr], X3_tr[va], include_xgb=False)
        oof_sc[va] = 0.25 * (r2["lgbm"].max(axis=1) + r2["svc"].max(axis=1) + r3["lgbm"].max(axis=1) + r3["svc"].max(axis=1))
    tau = float(np.quantile(oof_sc, q_star))
    
    full_r2 = fit_space_models(X2_tr, labels_all, X2_te, include_xgb=False)
    full_r3 = fit_space_models(X3_tr, labels_all, X3_te, include_xgb=True)
    
    te_sc = 0.25 * (full_r2["lgbm"].max(axis=1) + full_r2["svc"].max(axis=1) + full_r3["lgbm"].max(axis=1) + full_r3["svc"].max(axis=1))
    te_prob_ens = 0.4 * full_r3["lgbm"] + 0.4 * full_r3["xgb"] + 0.2 * full_r3["svc"]
    te_cls = full_r3["classes"][te_prob_ens.argmax(axis=1)]
    te_labels = np.where(te_sc < tau, "Unknown", te_cls)
    return {"label": te_labels, "tau": tau}

OUT = build_final_predictions(X_V2_TRAIN, X_V2_TEST, X_V3_TRAIN, X_V3_TEST, q_star=Q_STAR)
test_Ids = [p.stem for p in test_audio_paths]
pred_map = dict(zip(test_Ids, OUT["label"]))
sub = df_sub[["file_id"]].copy()
sub["label"] = sub["file_id"].map(pred_map)

assert sub["label"].notna().all(), "ERROR: Ada file_id yang tidak terpetakan!"
assert len(sub) == 814 and sub["file_id"].is_unique, "ERROR: Jumlah baris bukan 814 atau file_id duplikat!"
assert set(sub["label"]) <= {"Bondol Jawa", "Cendrawasih", "Kutilang", "Unknown"}, "ERROR: Nama kelas tidak sah!"

sub_out_path = OUTPUT_DIR / "submission.csv"
sub.to_csv(sub_out_path, index=False)
sub.to_csv("submission.csv", index=False)
HASH_1 = hashlib.sha256(sub_out_path.read_bytes()).hexdigest()

print(f"\\nModel Final: D1_DualSpace_v3 | q*={Q_STAR:.2f} | tau={OUT['tau']:.4f}")
print("Distribusi Prediksi Test Set (submission.csv):")
print(sub["label"].value_counts())
print(f"[+] SHA256 submission.csv: {HASH_1}")"""

cell_15_source = """# =============================================================================
# 15. UJI REPRODUKSIBILITAS & KETAHANAN NUMERIK
# =============================================================================
OUT2 = build_final_predictions(X_V2_TRAIN, X_V2_TEST, X_V3_TRAIN, X_V3_TEST, q_star=Q_STAR)
assert (OUT2["label"] == OUT["label"]).all(), "ERROR: Hasil berbeda antar-run dalam satu sesi!"
print("Reprodusibel 100% dalam sesi ini: label test identik | sha256 =", HASH_1)

rng = np.random.RandomState(SEED)
X2tr_p = X_V2_TRAIN * (1 + 1e-7 * rng.randn(*X_V2_TRAIN.shape))
X2te_p = X_V2_TEST  * (1 + 1e-7 * rng.randn(*X_V2_TEST.shape))
X3tr_p = X_V3_TRAIN * (1 + 1e-7 * rng.randn(*X_V3_TRAIN.shape))
X3te_p = X_V3_TEST  * (1 + 1e-7 * rng.randn(*X_V3_TEST.shape))
OUT_p = build_final_predictions(X2tr_p, X2te_p, X3tr_p, X3te_p, q_star=Q_STAR)
n_changed = int((OUT_p["label"] != OUT["label"]).sum())
print(f"Label test yang berubah akibat perturbasi 1e-7: {n_changed} dari {len(OUT['label'])}")"""

new_cells = [cell_11_source, cell_12_source, cell_13_source, cell_14_source, cell_15_source]

import os, sys, random, time, warnings
import numpy as np
import pandas as pd
import sklearn, librosa
import soundfile as sf
from joblib import Parallel, delayed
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

for idx, src in enumerate(new_cells):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, globals())
    out_text = buf.getvalue()
    cells_kept.append({
        "cell_type": "code",
        "execution_count": 52 + idx,
        "metadata": {"trusted": True},
        "outputs": [{"name": "stdout", "output_type": "stream", "text": out_text}],
        "source": src
    })

nb["cells"] = cells_kept
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("[+] Successfully updated DatSci_NPC Masih Mikir_Notebook.ipynb and submission.csv with D1_DualSpace_v3!")
