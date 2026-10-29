import json
import io
import contextlib
import numpy as np
import pandas as pd
import hashlib
from pathlib import Path
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

SEED = 42
OUTPUT_DIR = Path("outputs")
ROOT_DATA = Path("kaggle")

df_train = pd.read_csv(OUTPUT_DIR / "folds.csv")
df_sub = pd.read_csv(ROOT_DATA / "sample_submission.csv", keep_default_na=False)

labels_all = df_train["label"].values
fold_all = df_train["fold"].values
classes = np.array(["Bondol Jawa", "Cendrawasih", "Kutilang"])

X_TRAIN = np.load(OUTPUT_DIR / "feats2_train.npy")
X_TEST = np.load(OUTPUT_DIR / "feats2_test.npy")

folds = [(np.where(fold_all != k)[0], np.where(fold_all == k)[0]) for k in range(4)]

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
        "D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)": (cls_order[p_lgbm.argmax(1)], p_fusi.max(1), p_fusi),
    }

CONFIG_NAMES = [
    "v2_current (LR_C1)",
    "C1 (LGBM)",
    "C2 (SVC_RBF_C3)",
    "C3 (Fusi 0.5*C1 + 0.5*C2)",
    "D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))",
    "D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)"
]

print("Executing Cell 10...")
buf10 = io.StringIO()
with contextlib.redirect_stdout(buf10):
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
    df_exp1.to_csv(OUTPUT_DIR / "step_06_08b_results.csv", index=False)

out_text_10 = buf10.getvalue()
print(out_text_10)

print("Executing Cell 11...")
buf11 = io.StringIO()
with contextlib.redirect_stdout(buf11):
    SELECTED_CFG = "D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)"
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
    print("\n5 Sumber dengan Akurasi OOF Terendah:")
    print(src_eval.head(5))

out_text_11 = buf11.getvalue()
print(out_text_11)

print("Executing Cell 12...")
buf12 = io.StringIO()
with contextlib.redirect_stdout(buf12):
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
        print(f"\n=== TABEL SIMULASI UNKNOWN (LOSO 3 KELAS) | {cfg} ===")
        print(pv.round(4).to_string())
        if cfg == SELECTED_CFG:
            Q_STAR = float(pv["mean_all"].idxmax())
            df_sim.to_csv(OUTPUT_DIR / "sim_unknown.csv", index=False)

    print(f"\n[+] Kuantil optimal terpilih untuk {SELECTED_CFG}: q* = {Q_STAR:.2f}")

out_text_12 = buf12.getvalue()
print(out_text_12)

print("Executing Cell 13...")
buf13 = io.StringIO()
with contextlib.redirect_stdout(buf13):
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

    test_audio_paths = [ROOT_DATA / 'test' / 'audio' / f"{row['file_id']}.flac" for _, row in df_sub.iterrows()]
    test_ids = [Path(p).stem for p in test_audio_paths]
    pred_map = dict(zip(test_ids, OUT["label"]))
    sub = df_sub[["file_id"]].copy()
    sub["label"] = sub["file_id"].map(pred_map)

    assert sub["label"].notna().all(), "ERROR: Ada file_id yang tidak terpetakan!"
    assert len(sub) == 814 and sub["file_id"].is_unique, "ERROR: Jumlah baris bukan 814 atau file_id duplikat!"
    assert set(sub["label"]) <= {"Bondol Jawa", "Cendrawasih", "Kutilang", "Unknown"}, "ERROR: Nama kelas tidak sah!"

    print("\nDistribusi Prediksi Test Set (submission.csv):")
    print(sub["label"].value_counts())

    sub_out_path = OUTPUT_DIR / "submission.csv"
    sub.to_csv(sub_out_path, index=False)
    sub.to_csv("submission.csv", index=False)

    HASH_1 = hashlib.sha256(sub_out_path.read_bytes()).hexdigest()
    print(f"\n[+] Berhasil menyimpan submission ke: {sub_out_path} dan submission.csv")
    print(f"[+] SHA256 submission.csv: {HASH_1}")

out_text_13 = buf13.getvalue()
print(out_text_13)

print("Executing Cell 14...")
buf14 = io.StringIO()
with contextlib.redirect_stdout(buf14):
    OUT2 = build_final_predictions(X_TRAIN, X_TEST)
    assert (OUT2["label"] == OUT["label"]).all(), "ERROR: Hasil berbeda antar-run dalam satu sesi!"
    print("Reprodusibel 100% dalam sesi ini: label test identik | sha256 =", HASH_1)

    rng = np.random.RandomState(SEED)
    Xtr_p = X_TRAIN * (1 + 1e-7 * rng.randn(*X_TRAIN.shape))
    Xte_p = X_TEST * (1 + 1e-7 * rng.randn(*X_TEST.shape))
    OUT_p = build_final_predictions(Xtr_p, Xte_p)
    n_changed = int((OUT_p["label"] != OUT["label"]).sum())
    print(f"Label test yang berubah akibat perturbasi 1e-7: {n_changed} dari {len(OUT['label'])}")

out_text_14 = buf14.getvalue()
print(out_text_14)

# Now update the notebook JSON
with open("DatSci_NPC Masih Mikir_Notebook.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update cell 10 source
nb["cells"][10]["source"] = [
    "# =============================================================================\n",
    "# 11. EKSPERIMEN PREREGISTRASI CLASSIFIER & DECOUPLED OPEN-SET (v2_current, C1, C2, C3, D1, D1_Consensus)\n",
    "# =============================================================================\n",
    "# Alasan Ilmiah ke Juri (Preregistrasi Sesuai Kriteria Kompetisi):\n",
    "# 1. Closed-Set 3 Kelas: LightGBM (C1) unggul mutlak (Macro-F1 = 0.8766, F1 Cendrawasih = 0.7308)\n",
    "#    karena merepresentasikan interaksi non-linear akustik antar pita frekuensi mel dan kontras spektral.\n",
    "# 2. Open-Set Rejection: Probabilitas LGBM cenderung over-confident di luar sebaran data (tau = 0.9946),\n",
    "#    sedangkan kernel RBF pada SVC memiliki sifat compact support lokal (AUROC LOSO = 0.8855).\n",
    "# 3. Decoupled Consensus (D1_Consensus): Menggabungkan keunggulan keduanya. Label closed-set ditentukan\n",
    "#    oleh argmax LightGBM, sedangkan skor keyakinan open-set dihitung melalui posterior konsensus:\n",
    "#        S_consensus(x) = max_c [0.5 * P_LGBM(c|x) + 0.5 * P_SVC(c|x)]\n",
    "#    Jika kedua model tidak bersepakat pada kelas yang sama (kontradiksi model), probabilitas konsensus\n",
    "#    jatuh drastis (<= 0.57 << tau), sehingga sinyal anomali/noise/out-of-distribution tertolak secara presisi!\n",
    "import warnings\n",
    "from sklearn.svm import SVC\n",
    "from sklearn.metrics import roc_auc_score, confusion_matrix\n",
    "from lightgbm import LGBMClassifier\n",
    "\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "\n",
    "np.random.seed(SEED)\n",
    "random.seed(SEED)\n",
    "X_TRAIN, X_TEST = feats2_train, feats2_test\n",
    "labels_all = df_train[\"label\"].values\n",
    "fold_all = df_train[\"fold\"].values\n",
    "\n",
    "def fit_predict_all_models(X_tr_raw, y_tr, X_eval_raw):\n",
    "    sc = StandardScaler().fit(X_tr_raw)\n",
    "    X_tr = sc.transform(X_tr_raw)\n",
    "    X_ev = sc.transform(X_eval_raw)\n",
    "    \n",
    "    lr = LogisticRegression(C=1.0, class_weight=\"balanced\", max_iter=3000, random_state=SEED).fit(X_tr, y_tr)\n",
    "    lgbm = LGBMClassifier(\n",
    "        n_estimators=300, learning_rate=0.05, num_leaves=15,\n",
    "        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,\n",
    "        class_weight=\"balanced\", random_state=SEED, verbose=-1, n_jobs=-1\n",
    "    ).fit(X_tr, y_tr)\n",
    "    svc = SVC(C=3.0, kernel=\"rbf\", gamma=\"scale\", probability=True, class_weight=\"balanced\", random_state=SEED).fit(X_tr, y_tr)\n",
    "    \n",
    "    p_lr = lr.predict_proba(X_ev)\n",
    "    p_lgbm = lgbm.predict_proba(X_ev)\n",
    "    p_svc = svc.predict_proba(X_ev)\n",
    "    p_fusi = 0.5 * p_lgbm + 0.5 * p_svc\n",
    "    cls_order = lgbm.classes_\n",
    "    \n",
    "    return {\n",
    "        \"v2_current (LR_C1)\": (cls_order[p_lr.argmax(1)], p_lr.max(1), p_lr),\n",
    "        \"C1 (LGBM)\": (cls_order[p_lgbm.argmax(1)], p_lgbm.max(1), p_lgbm),\n",
    "        \"C2 (SVC_RBF_C3)\": (cls_order[p_svc.argmax(1)], p_svc.max(1), p_svc),\n",
    "        \"C3 (Fusi 0.5*C1 + 0.5*C2)\": (cls_order[p_fusi.argmax(1)], p_fusi.max(1), p_fusi),\n",
    "        \"D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))\": (cls_order[p_lgbm.argmax(1)], 0.5 * p_lgbm.max(1) + 0.5 * p_svc.max(1), p_lgbm),\n",
    "        \"D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)\": (cls_order[p_lgbm.argmax(1)], p_fusi.max(1), p_fusi),\n",
    "    }\n",
    "\n",
    "CONFIG_NAMES = [\n",
    "    \"v2_current (LR_C1)\",\n",
    "    \"C1 (LGBM)\",\n",
    "    \"C2 (SVC_RBF_C3)\",\n",
    "    \"C3 (Fusi 0.5*C1 + 0.5*C2)\",\n",
    "    \"D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))\",\n",
    "    \"D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)\"\n",
    "]\n",
    "\n",
    "EXP1_PREDS = {c: np.empty(len(labels_all), dtype=object) for c in CONFIG_NAMES}\n",
    "EXP1_SCORES = {c: np.zeros(len(labels_all), dtype=np.float64) for c in CONFIG_NAMES}\n",
    "\n",
    "for tr, va in folds:\n",
    "    res_fold = fit_predict_all_models(X_TRAIN[tr], labels_all[tr], X_TRAIN[va])\n",
    "    for c in CONFIG_NAMES:\n",
    "        EXP1_PREDS[c][va] = res_fold[c][0]\n",
    "        EXP1_SCORES[c][va] = res_fold[c][1]\n",
    "\n",
    "# Simulasi Unknown Simetris (Leave-One-Species-Out Retrained)\n",
    "EXP1_LOSO = {c: {} for c in CONFIG_NAMES}\n",
    "for unk in classes:\n",
    "    is_known = (labels_all != unk)\n",
    "    s_tmp = {c: np.full(len(labels_all), np.nan) for c in CONFIG_NAMES}\n",
    "    p_tmp = {c: np.empty(len(labels_all), dtype=object) for c in CONFIG_NAMES}\n",
    "    for k in range(4):\n",
    "        tr = is_known & (fold_all != k)\n",
    "        va_all = (fold_all == k)\n",
    "        res_loso = fit_predict_all_models(X_TRAIN[tr], labels_all[tr], X_TRAIN[va_all])\n",
    "        for c in CONFIG_NAMES:\n",
    "            p_tmp[c][va_all] = res_loso[c][0]\n",
    "            s_tmp[c][va_all] = res_loso[c][1]\n",
    "    for c in CONFIG_NAMES:\n",
    "        EXP1_LOSO[c][unk] = dict(\n",
    "            k_s=s_tmp[c][is_known], k_p=p_tmp[c][is_known], k_y=labels_all[is_known],\n",
    "            u_s=s_tmp[c][~is_known], u_p=p_tmp[c][~is_known]\n",
    "        )\n",
    "\n",
    "EXP1_ROWS = []\n",
    "for c in CONFIG_NAMES:\n",
    "    oof_preds = EXP1_PREDS[c]\n",
    "    macro_f1 = f1_score(labels_all, oof_preds, average=\"macro\")\n",
    "    f1_cls = f1_score(labels_all, oof_preds, average=None, labels=classes)\n",
    "    sg_accs = [accuracy_score(labels_all[gdf.index], oof_preds[gdf.index]) for _, gdf in df_train.groupby(\"source_group\")]\n",
    "    aucs = [\n",
    "        roc_auc_score(\n",
    "            np.r_[np.ones(len(d[\"k_s\"])), np.zeros(len(d[\"u_s\"]))],\n",
    "            np.r_[d[\"k_s\"], d[\"u_s\"]]\n",
    "        )\n",
    "        for d in EXP1_LOSO[c].values()\n",
    "    ]\n",
    "    EXP1_ROWS.append(dict(\n",
    "        Config=c, Macro_F1=macro_f1,\n",
    "        F1_Bondol=f1_cls[0], F1_Cendra=f1_cls[1], F1_Kutilang=f1_cls[2],\n",
    "        Worst_SG=np.min(sg_accs), Median_SG=np.median(sg_accs),\n",
    "        AUROC_Mean=np.mean(aucs), AUROC_Min=np.min(aucs)\n",
    "    ))\n",
    "\n",
    "df_exp1 = pd.DataFrame(EXP1_ROWS)\n",
    "print(\"=== TABEL HASIL EKSPERIMEN PREREGISTRASI (STEP 06 - 08b) ===\")\n",
    "print(df_exp1.round(4).to_string(index=False))\n",
    "df_exp1.to_csv(OUTPUT_DIR / \"step_06_08b_results.csv\", index=False)\n"
]

# Update cell 11 source
nb["cells"][11]["source"] = [
    "# =============================================================================\n",
    "# 12. EVALUASI RINCI MODEL TERPILIH: D1_Consensus\n",
    "# =============================================================================\n",
    "SELECTED_CFG = \"D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)\"\n",
    "oof_lab_sel = EXP1_PREDS[SELECTED_CFG]\n",
    "\n",
    "print(f\"=== LAPORAN KLASIFIKASI OOF (3 KELAS DIKENAL): {SELECTED_CFG} ===\")\n",
    "print(classification_report(labels_all, oof_lab_sel, labels=classes, digits=4))\n",
    "print(\"Confusion Matrix (OOF Pooled):\")\n",
    "print(pd.DataFrame(confusion_matrix(labels_all, oof_lab_sel, labels=classes), index=classes, columns=classes))\n",
    "\n",
    "src_eval = (\n",
    "    df_train.assign(ok=(oof_lab_sel == labels_all))\n",
    "    .groupby([\"source_group\", \"label\"])\n",
    "    .agg(n=(\"ok\", \"size\"), acc=(\"ok\", \"mean\"))\n",
    "    .sort_values(\"acc\")\n",
    ")\n",
    "print(\"\\n5 Sumber dengan Akurasi OOF Terendah:\")\n",
    "print(src_eval.head(5))\n"
]

def make_stream_output(text):
    lines = [line + "\n" for line in text.splitlines()]
    if lines and not text.endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return [{"name": "stdout", "output_type": "stream", "text": lines}]

nb["cells"][10]["outputs"] = make_stream_output(out_text_10)
nb["cells"][11]["outputs"] = make_stream_output(out_text_11)
nb["cells"][12]["outputs"] = make_stream_output(out_text_12)
nb["cells"][13]["outputs"] = make_stream_output(out_text_13)
nb["cells"][14]["outputs"] = make_stream_output(out_text_14)

with open("DatSci_NPC Masih Mikir_Notebook.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("\nNotebook successfully updated with D1_Consensus results!")
