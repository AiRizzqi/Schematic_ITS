import json
import shutil
import io
import contextlib
from pathlib import Path

nb_path = Path("DatSci_NPC Masih Mikir_Notebook.ipynb")
backup_c1 = Path("outputs/backup_DatSci_NPC Masih Mikir_Notebook_C1_0.67251.ipynb")
shutil.copy2(nb_path, backup_c1)
shutil.copy2("submission.csv", "outputs/submission_C1_0.67251.csv")
print(f"[+] Saved C1 (LB 0.67251) backup to {backup_c1} and outputs/submission_C1_0.67251.csv")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells_kept = nb["cells"][:10]

cell_11_source = """# =============================================================================
# 11. EKSPERIMEN PREREGISTRASI CLASSIFIER & DECOUPLED OPEN-SET (v2_current, C1, C2, C3, D1)
# =============================================================================
# Alasan ke Juri (Sesuai Preregistrasi Step 06-08b):
# - Klasifikasi 3 kelas dikenal (Closed-Set): LightGBM (C1) unggul telak (Macro-F1 = 0.8766,
#   F1 Cendrawasih = 0.7308, Worst SG = 0.3750) karena mampu menangkap interaksi non-linear antar pita frekuensi.
# - Deteksi Unknown (Open-Set): Probabilitas pohon keputusan (LGBM) bersifat piecewise-constant di luar
#   distribusi data (tau = 0.9946), sedangkan kernel RBF pada SVC (C2) memiliki sifat compact support lokal
#   (meluruh menuju nol saat sampel jauh dari support vectors).
# - Arsitektur Decoupled (D1): Memisahkan penentu label kelas dikenal (murni argmax C1 LightGBM)
#   dari penentu skor keyakinan Open-Set (0.5 * max_proba(LGBM) + 0.5 * max_proba(SVC_RBF)),
#   sehingga mempertahankan Macro-F1 Closed-Set 0.8766 sekaligus mendongkrak AUROC Unknown ke 0.9077!
import warnings
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, confusion_matrix
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

np.random.seed(SEED)
random.seed(SEED)
X_TRAIN, X_TEST = feats2_train, feats2_test
labels_all = df_train["label"].values
fold_all = df_train["fold"].values

def fit_predict_all_models(X_tr_raw, y_tr, X_eval_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_eval_raw)
    
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED).fit(X_tr, y_tr)
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    svc = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=SEED).fit(X_tr, y_tr)
    
    p_lr = lr.predict_proba(X_ev)
    p_lgbm = lgbm.predict_proba(X_ev)
    p_svc = svc.predict_proba(X_ev)
    p_fusi = 0.5 * p_lgbm + 0.5 * p_svc
    cls_order = lgbm.classes_
    
    return {
        "v2_current (LR_C1)": (cls_order[p_lr.argmax(1)], p_lr.max(1), p_lr),
        "C1 (LGBM)": (cls_order[p_lgbm.argmax(1)], p_lgbm.max(1), p_lgbm),
        "C2 (SVC_RBF_C3)": (cls_order[p_svc.argmax(1)], p_svc.max(1), p_svc),
        "C3 (Fusi 0.5*C1 + 0.5*C2)": (cls_order[p_fusi.argmax(1)], p_fusi.max(1), p_fusi),
        "D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))": (cls_order[p_lgbm.argmax(1)], 0.5 * p_lgbm.max(1) + 0.5 * p_svc.max(1), p_lgbm),
    }

CONFIG_NAMES = [
    "v2_current (LR_C1)",
    "C1 (LGBM)",
    "C2 (SVC_RBF_C3)",
    "C3 (Fusi 0.5*C1 + 0.5*C2)",
    "D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))"
]

EXP1_PREDS = {c: np.empty(len(labels_all), dtype=object) for c in CONFIG_NAMES}
EXP1_SCORES = {c: np.zeros(len(labels_all), dtype=np.float64) for c in CONFIG_NAMES}

for tr, va in folds:
    res_fold = fit_predict_all_models(X_TRAIN[tr], labels_all[tr], X_TRAIN[va])
    for c in CONFIG_NAMES:
        EXP1_PREDS[c][va] = res_fold[c][0]
        EXP1_SCORES[c][va] = res_fold[c][1]

# Simulasi Unknown Simetris (Leave-One-Species-Out Retrained)
EXP1_LOSO = {c: {} for c in CONFIG_NAMES}
for unk in classes:
    is_known = (labels_all != unk)
    s_tmp = {c: np.full(len(labels_all), np.nan) for c in CONFIG_NAMES}
    p_tmp = {c: np.empty(len(labels_all), dtype=object) for c in CONFIG_NAMES}
    for k in range(4):
        tr = is_known & (fold_all != k)
        va_all = (fold_all == k)
        res_loso = fit_predict_all_models(X_TRAIN[tr], labels_all[tr], X_TRAIN[va_all])
        for c in CONFIG_NAMES:
            p_tmp[c][va_all] = res_loso[c][0]
            s_tmp[c][va_all] = res_loso[c][1]
    for c in CONFIG_NAMES:
        EXP1_LOSO[c][unk] = dict(
            k_s=s_tmp[c][is_known], k_p=p_tmp[c][is_known], k_y=labels_all[is_known],
            u_s=s_tmp[c][~is_known], u_p=p_tmp[c][~is_known]
        )

EXP1_ROWS = []
for c in CONFIG_NAMES:
    oof_preds = EXP1_PREDS[c]
    macro_f1 = f1_score(labels_all, oof_preds, average="macro")
    f1_cls = f1_score(labels_all, oof_preds, average=None, labels=classes)
    sg_accs = [accuracy_score(labels_all[gdf.index], oof_preds[gdf.index]) for _, gdf in df_train.groupby("source_group")]
    aucs = [
        roc_auc_score(
            np.r_[np.ones(len(d["k_s"])), np.zeros(len(d["u_s"]))],
            np.r_[d["k_s"], d["u_s"]]
        )
        for d in EXP1_LOSO[c].values()
    ]
    EXP1_ROWS.append(dict(
        Config=c, Macro_F1=macro_f1,
        F1_Bondol=f1_cls[0], F1_Cendra=f1_cls[1], F1_Kutilang=f1_cls[2],
        Worst_SG=np.min(sg_accs), Median_SG=np.median(sg_accs),
        AUROC_Mean=np.mean(aucs), AUROC_Min=np.min(aucs)
    ))

df_exp1 = pd.DataFrame(EXP1_ROWS)
print("=== TABEL HASIL EKSPERIMEN PREREGISTRASI (STEP 06 - 08b) ===")
print(df_exp1.round(4).to_string(index=False))
df_exp1.to_csv(OUTPUT_DIR / "step_06_08b_results.csv", index=False)"""

cell_12_source = """# =============================================================================
# 12. EVALUASI RINCI MODEL TERPILIH: D1 (Decoupled LGBM Label + 0.5*(maxLGBM+maxSVC))
# =============================================================================
SELECTED_CFG = "D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))"
oof_lab_sel = EXP1_PREDS[SELECTED_CFG]

print(f"=== LAPORAN KLASIFIKASI OOF (3 KELAS DIKENAL): {SELECTED_CFG} ===")
print(classification_report(labels_all, oof_lab_sel, labels=classes, digits=4))
print("Confusion Matrix (OOF Pooled):")
print(pd.DataFrame(confusion_matrix(labels_all, oof_lab_sel, labels=classes), index=classes, columns=classes))

src_eval = (
    df_train.assign(ok=(oof_lab_sel == labels_all))
    .groupby(["source_group", "label"])
    .agg(n=("ok", "size"), acc=("ok", "mean"))
    .sort_values("acc")
)
print("\\n5 Sumber dengan Akurasi OOF Terendah:")
print(src_eval.head(5))"""

cell_13_source = """# =============================================================================
# 13. KALIBRASI AMBANG UNKNOWN (SIMULASI LOSO RETRAINED PADA GRID TERKUNCI)
# =============================================================================
Q_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
SHARES = [0.10, 0.20, 0.30]

def run_loso_grid_sim(loso_res):
    rng = np.random.RandomState(SEED)
    rows = []
    for unk, d in loso_res.items():
        n_known = len(d["k_s"])
        for share in SHARES:
            n_unk = int(round(share / (1 - share) * n_known))
            draws = [rng.choice(len(d["u_s"]), n_unk, replace=True) for _ in range(20)]
            for q in Q_GRID:
                tau = np.quantile(d["k_s"], q)
                f1s = []
                for ix in draws:
                    yt = np.concatenate([d["k_y"], np.array(["Unknown"] * n_unk)])
                    sc_vec = np.concatenate([d["k_s"], d["u_s"][ix]])
                    pr_vec = np.concatenate([d["k_p"], d["u_p"][ix]])
                    f1s.append(f1_score(yt, np.where(sc_vec < tau, "Unknown", pr_vec), average="macro"))
                rows.append(dict(held_out=unk, share=share, q=q, f1=np.mean(f1s)))
    return pd.DataFrame(rows)

for cfg in ["v2_current (LR_C1)", "C1 (LGBM)", SELECTED_CFG]:
    df_sim = run_loso_grid_sim(EXP1_LOSO[cfg])
    pv = df_sim.pivot_table(index="q", columns="share", values="f1", aggfunc="mean")
    pv["mean_all"] = pv.mean(axis=1)
    print(f"\\n=== TABEL SIMULASI UNKNOWN (LOSO 3 KELAS) | {cfg} ===")
    print(pv.round(4).to_string())
    if cfg == SELECTED_CFG:
        Q_STAR = float(pv["mean_all"].idxmax())
        df_sim.to_csv(OUTPUT_DIR / "sim_unknown.csv", index=False)

print(f"\\n[+] Kuantil optimal terpilih untuk {SELECTED_CFG}: q* = {Q_STAR:.2f}")"""

cell_14_source = """# =============================================================================
# 14. PEMBUATAN SUBMISSION FINAL & VERIFIKASI INTEGRITAS
# =============================================================================
def build_final_predictions(Xtr, Xte, cfg_name=SELECTED_CFG, q_star=Q_STAR):
    oof_scores = np.zeros(len(labels_all), dtype=np.float64)
    fold_test_counts = []
    
    for tr, va in folds:
        res_va = fit_predict_all_models(Xtr[tr], labels_all[tr], Xtr[va])[cfg_name]
        oof_scores[va] = res_va[1]
        
    tau = float(np.quantile(oof_scores, q_star))
    
    for tr, va in folds:
        res_te_f = fit_predict_all_models(Xtr[tr], labels_all[tr], Xte)[cfg_name]
        fold_test_counts.append(int((res_te_f[1] < tau).sum()))
        
    te_raw_label, te_score, _ = fit_predict_all_models(Xtr, labels_all, Xte)[cfg_name]
    te_final_label = np.where(te_score < tau, "Unknown", te_raw_label)
    
    return dict(
        label=te_final_label,
        tau=tau,
        q_star=q_star,
        fold_counts=fold_test_counts,
        n_unknown_final=int((te_final_label == "Unknown").sum())
    )

OUT = build_final_predictions(X_TRAIN, X_TEST)
print(f"Model Final: {SELECTED_CFG} | q*={OUT['q_star']:.2f} | tau={OUT['tau']:.4f}")
print(f"Jumlah Unknown Final={OUT['n_unknown_final']} / 814 | Unknown per Fold Model={OUT['fold_counts']}")

test_ids = [Path(p).stem for p in test_audio_paths]
pred_map = dict(zip(test_ids, OUT["label"]))
sub = df_sub[["file_id"]].copy()
sub["label"] = sub["file_id"].map(pred_map)

assert sub["label"].notna().all(), "ERROR: Ada file_id yang tidak terpetakan!"
assert len(sub) == 814 and sub["file_id"].is_unique, "ERROR: Jumlah baris bukan 814 atau file_id duplikat!"
assert set(sub["label"]) <= {"Bondol Jawa", "Cendrawasih", "Kutilang", "Unknown"}, "ERROR: Nama kelas tidak sah!"

print("\\nDistribusi Prediksi Test Set (submission.csv):")
print(sub["label"].value_counts())

sub_out_path = OUTPUT_DIR / "submission.csv"
sub.to_csv(sub_out_path, index=False)
sub.to_csv("submission.csv", index=False)

HASH_1 = hashlib.sha256(sub_out_path.read_bytes()).hexdigest()
print(f"\\n[+] Berhasil menyimpan submission ke: {sub_out_path} dan submission.csv")
print(f"[+] SHA256 submission.csv: {HASH_1}")"""

cell_15_source = """# =============================================================================
# 15. UJI REPRODUKSIBILITAS & KETAHANAN NUMERIK
# =============================================================================
OUT2 = build_final_predictions(X_TRAIN, X_TEST)
assert (OUT2["label"] == OUT["label"]).all(), "ERROR: Hasil berbeda antar-run dalam satu sesi!"
print("Reprodusibel 100% dalam sesi ini: label test identik | sha256 =", HASH_1)

rng = np.random.RandomState(SEED)
Xtr_p = X_TRAIN * (1 + 1e-7 * rng.randn(*X_TRAIN.shape))
Xte_p = X_TEST * (1 + 1e-7 * rng.randn(*X_TEST.shape))
OUT_p = build_final_predictions(Xtr_p, Xte_p)
n_changed = int((OUT_p["label"] != OUT["label"]).sum())
print(f"Label test yang berubah akibat perturbasi 1e-7: {n_changed} dari {len(OUT['label'])}")"""

def make_code_cell(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": src
    }

nb["cells"] = cells_kept + [
    make_code_cell(cell_11_source),
    make_code_cell(cell_12_source),
    make_code_cell(cell_13_source),
    make_code_cell(cell_14_source),
    make_code_cell(cell_15_source),
]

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

print("[+] Updated DatSci_NPC Masih Mikir_Notebook.ipynb and submission.csv with D1!")
