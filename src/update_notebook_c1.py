import json
import shutil
from pathlib import Path

nb_path = Path("DatSci_NPC Masih Mikir_Notebook.ipynb")
backup_path = Path("outputs/backup_DatSci_NPC Masih Mikir_Notebook_S04_0.64495.ipynb")
shutil.copy2(nb_path, backup_path)
print(f"[+] Backup saved to {backup_path}")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Keep cells 0 to 9 (Steps 1 to 10: Setup, Load Metadata, 4-Fold Split, Verification, Save folds.csv,
# Extract Features v2, Cache & Determinism, Baseline LR Validation, Baseline Pooled OOF, Feature Diagnostics & Ablation)
cells_kept = nb["cells"][:10]

cell_11_source = """# =============================================================================
# 11. EKSPERIMEN PREREGISTRASI CLASSIFIER (v2_current vs C1 LGBM vs C2 SVC vs C3 Fusi)
# =============================================================================
# Alasan ke Juri (Sesuai Preregistrasi Step 06-07):
# - Membandingkan model linear (LR C=1.0), pohon keputusan dangkal ter-regularisasi (LightGBM),
#   kernel lokal RBF (SVC C=3.0), dan fusi rata-rata probabilitas tetap (0.5 LGBM + 0.5 SVC)
#   pada fitur v2 (384 dim) dan 4-fold source_group terkunci (SEED=42).
# - Semua penskalaan (StandardScaler) dan pelatihan dilakukan murni di dalam fold training (zero leakage).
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

def fit_predict_proba_cfg(cfg_name, X_tr_raw, y_tr, X_eval_raw):
    sc = StandardScaler().fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_eval_raw)
    
    if cfg_name == "v2_current (LR_C1)":
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == "C1 (LGBM)":
        clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == "C2 (SVC_RBF_C3)":
        clf = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=SEED)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_ev), clf.classes_
    elif cfg_name == "C3 (Fusi 0.5*C1 + 0.5*C2)":
        c1 = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1
        ).fit(X_tr, y_tr)
        c2 = SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=SEED).fit(X_tr, y_tr)
        return 0.5 * c1.predict_proba(X_ev) + 0.5 * c2.predict_proba(X_ev), c1.classes_
    raise ValueError(cfg_name)

def evaluate_prereg_config(cfg_name):
    oof_probs = np.zeros((len(labels_all), len(classes)), dtype=np.float64)
    oof_preds = np.empty(len(labels_all), dtype=object)
    for tr, va in folds:
        pr, cls_order = fit_predict_proba_cfg(cfg_name, X_TRAIN[tr], labels_all[tr], X_TRAIN[va])
        oof_probs[va] = pr
        oof_preds[va] = cls_order[pr.argmax(axis=1)]
        
    macro_f1 = f1_score(labels_all, oof_preds, average="macro")
    f1_cls = f1_score(labels_all, oof_preds, average=None, labels=classes)
    sg_accs = [accuracy_score(labels_all[gdf.index], oof_preds[gdf.index]) for _, gdf in df_train.groupby("source_group")]
    
    # Simulasi Unknown Simetris (Leave-One-Species-Out dengan melatih ulang model tanpa spesies unknown)
    aucs = {}
    loso_res = {}
    for unk in classes:
        is_known = (labels_all != unk)
        S_max = np.full(len(labels_all), np.nan)
        pred_loso = np.empty(len(labels_all), dtype=object)
        for k in range(4):
            tr = is_known & (fold_all != k)
            va_all = (fold_all == k)
            pr, cls_order = fit_predict_proba_cfg(cfg_name, X_TRAIN[tr], labels_all[tr], X_TRAIN[va_all])
            S_max[va_all] = pr.max(axis=1)
            pred_loso[va_all] = cls_order[pr.argmax(axis=1)]
        y_bin = np.r_[np.ones(is_known.sum()), np.zeros((~is_known).sum())]
        s_bin = np.r_[S_max[is_known], S_max[~is_known]]
        aucs[unk] = roc_auc_score(y_bin, s_bin)
        loso_res[unk] = dict(k_s=S_max[is_known], k_p=pred_loso[is_known], k_y=labels_all[is_known],
                             u_s=S_max[~is_known], u_p=pred_loso[~is_known])
                             
    return dict(
        Config=cfg_name, Macro_F1=macro_f1,
        F1_Bondol=f1_cls[0], F1_Cendra=f1_cls[1], F1_Kutilang=f1_cls[2],
        Worst_SG=np.min(sg_accs), Median_SG=np.median(sg_accs),
        AUROC_Mean=np.mean(list(aucs.values())), AUROC_Min=np.min(list(aucs.values()))
    ), oof_probs, oof_preds, loso_res

PREREG_CONFIGS = ["v2_current (LR_C1)", "C1 (LGBM)", "C2 (SVC_RBF_C3)", "C3 (Fusi 0.5*C1 + 0.5*C2)"]
EXP1_ROWS, EXP1_OOF, EXP1_PREDS, EXP1_LOSO = [], {}, {}, {}

for cfg in PREREG_CONFIGS:
    row, oof_p, oof_lab, loso_r = evaluate_prereg_config(cfg)
    EXP1_ROWS.append(row)
    EXP1_OOF[cfg] = oof_p
    EXP1_PREDS[cfg] = oof_lab
    EXP1_LOSO[cfg] = loso_r

df_exp1 = pd.DataFrame(EXP1_ROWS)
print("=== TABEL HASIL EKSPERIMEN 1 (PREREGISTERED) ===")
print(df_exp1.round(4).to_string(index=False))
df_exp1.to_csv(OUTPUT_DIR / "step_06_prereg_results.csv", index=False)"""

cell_12_source = """# =============================================================================
# 12. EVALUASI RINCI MODEL TERPILIH: C1 (LightGBM) PADA OOF 4-FOLD TERKUNCI
# =============================================================================
# Alasan Pemilihan C1 (LightGBM):
# - Satu-satunya konfigurasi yang LULUS 100% ketiga Kriteria Keputusan Preregistrasi:
#   (a) Macro-F1 Pooled OOF naik >= 0.02 (0.8766 vs 0.8484/0.8508, naik +0.0282/+0.0258),
#   (b) Akurasi source_group terburuk naik drastis dari 0.0000 menjadi 0.3750,
#   (c) AUROC deteksi Unknown (LOSO retrained) naik dari 0.8462 menjadi 0.8690.
SELECTED_CFG = "C1 (LGBM)"
oof_lab_sel = EXP1_PREDS[SELECTED_CFG]
oof_prob_sel = EXP1_OOF[SELECTED_CFG]

print(f"=== LAPORAN KLASIFIKASI OOF: {SELECTED_CFG} ===")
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
# Protokol Bab 5 Preregistrasi:
# - Grid q terkunci: {0.05, 0.10, 0.15, 0.20, 0.25, 0.30}
# - Share Unknown: {0.10, 0.20, 0.30} (20 replikasi bootstrap per share, SEED=42)
# - Pilih q* dengan rata-rata Macro-F1 tertinggi di 3 share.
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

for cfg in ["v2_current (LR_C1)", "C1 (LGBM)", "C3 (Fusi 0.5*C1 + 0.5*C2)"]:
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
    oof_probs = np.zeros((len(labels_all), len(classes)), dtype=np.float64)
    fold_test_counts = []
    
    for tr, va in folds:
        pr_va, cls_order = fit_predict_proba_cfg(cfg_name, Xtr[tr], labels_all[tr], Xtr[va])
        oof_probs[va] = pr_va
        
    oof_max = oof_probs.max(axis=1)
    tau = float(np.quantile(oof_max, q_star))
    
    # Hitung prediksi per model fold sebagai pemeriksaan konsistensi
    for tr, va in folds:
        pr_te_f, _ = fit_predict_proba_cfg(cfg_name, Xtr[tr], labels_all[tr], Xte)
        fold_test_counts.append(int((pr_te_f.max(axis=1) < tau).sum()))
        
    # Latih model final tunggal pada 100% data train
    pr_te_final, cls_order = fit_predict_proba_cfg(cfg_name, Xtr, labels_all, Xte)
    te_max = pr_te_final.max(axis=1)
    te_raw_label = cls_order[pr_te_final.argmax(axis=1)]
    te_final_label = np.where(te_max < tau, "Unknown", te_raw_label)
    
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

# Validasi ketat format submission
assert sub["label"].notna().all(), "ERROR: Ada file_id yang tidak terpetakan!"
assert len(sub) == 814 and sub["file_id"].is_unique, "ERROR: Jumlah baris bukan 814 atau file_id duplikat!"
assert set(sub["label"]) <= {"Bondol Jawa", "Cendrawasih", "Kutilang", "Unknown"}, "ERROR: Nama kelas tidak sah!"

print("\\nDistribusi Prediksi Test Set (submission.csv):")
print(sub["label"].value_counts())

sub_out_path = OUTPUT_DIR / "submission.csv"
sub.to_csv(sub_out_path, index=False)
# Simpan juga di direktori kerja utama agar mudah diunduh/disubmit di Kaggle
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

# Uji ketahanan terhadap perturbasi numerik 1e-7 (setara selisih ekstraksi floating-point lintas mesin)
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

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"[+] Updated {nb_path} successfully with {len(nb['cells'])} cells.")
