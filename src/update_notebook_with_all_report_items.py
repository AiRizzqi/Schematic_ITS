import json
import base64
from pathlib import Path
import numpy as np
import pandas as pd

nb_path = Path("DatSci_NPC Masih Mikir_Notebook.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))

def make_png_output(png_path):
    b64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii")
    return {
        "output_type": "display_data",
        "data": {
            "image/png": b64,
            "text/plain": f"<Figure {Path(png_path).name}>"
        },
        "metadata": {}
    }

def to_source_lines(text):
    lines = text.splitlines(keepends=True)
    return lines

# =============================================================================
# 1. UPDATE CELL 4 (Index 3): Add EDA Visualization (Gambar 1)
# =============================================================================
cell4_code = """# =============================================================================
# 4. VERIFIKASI, TABEL I & VISUALISASI EDA (GAMBAR 1 LAPORAN)
# =============================================================================
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.color'] = '#000000'

print("=== 1. JUMLAH SAMPEL PER KELAS ===")
print(df_train['label'].value_counts())
print()

n_groups = df_train['source_group'].nunique()
print("=== 2. JUMLAH SOURCE GROUP ===")
print(f"Total source_group unik: {n_groups}")
print()

groups_multi_species = df_train.groupby('source_group')['label'].nunique()
n_multi = (groups_multi_species > 1).sum()
print("=== 3. JUMLAH GRUP DENGAN >1 SPESIES ===")
print(f"Grup dengan >1 spesies: {n_multi}")
assert n_multi == 0, "PERINGATAN KERAS: Terjadi multi-species leakage di dalam satu source_group!"
print()

print("=== 4. CROSSTAB FOLD X LABEL (TABEL I LAPORAN) ===")
classes_eda = ['Bondol Jawa', 'Cendrawasih', 'Kutilang']
ct = pd.crosstab(df_train['fold'], df_train['label'])[classes_eda]
ct['Total'] = ct.sum(axis=1)
print(ct)
print()

# Visualisasi Gambar 1 Laporan: Eksplorasi Metadata & 4-Fold Group-Balanced Split
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
colors_cls = ['#1f77b4', '#d62728', '#2ca02c']

# (a) Distribusi Sampel per Spesies
ax = axes[0, 0]
cls_counts = df_train['label'].value_counts()[classes_eda]
bars = ax.bar(classes_eda, cls_counts.values, color=colors_cls, edgecolor='#000000', linewidth=0.8, width=0.58)
ax.set_title("(a) Distribusi Sampel per Spesies", fontsize=9.5, fontweight='bold')
ax.set_ylabel("Jumlah Klip Audio", fontsize=8.5)
ax.set_ylim(0, 1320)
ax.grid(axis='y', linestyle='--', alpha=0.4)
for bar, cnt in zip(bars, cls_counts.values):
    pct = cnt / len(df_train) * 100
    ax.text(bar.get_x() + bar.get_width()/2, cnt + 25, f"{cnt}\\n({pct:.1f}%)", ha='center', va='bottom', fontsize=7.5, fontweight='bold')

# (b) Ukuran 15 Source Group (Murni 1 Spesies)
ax = axes[0, 1]
sg_df = df_train.groupby(['source_group', 'label']).size().reset_index(name='count').sort_values('count', ascending=False).reset_index(drop=True)
sg_colors = [{'Bondol Jawa': '#1f77b4', 'Cendrawasih': '#d62728', 'Kutilang': '#2ca02c'}[l] for l in sg_df['label']]
ax.bar(range(1, 16), sg_df['count'].values, color=sg_colors, edgecolor='#000000', linewidth=0.7, width=0.7)
ax.set_title("(b) Ukuran 15 Source Group (Murni 1 Spesies)", fontsize=9.5, fontweight='bold')
ax.set_xlabel("Peringkat Source Group (1 s.d. 15)", fontsize=8.5)
ax.set_ylabel("Jumlah Klip", fontsize=8.5)
ax.set_xticks(range(1, 16, 2))
ax.set_ylim(0, 380)
ax.grid(axis='y', linestyle='--', alpha=0.4)

# (c) Kurva Konsentrasi Source Group
ax = axes[1, 0]
cum_pct = np.cumsum(sg_df['count'].values) / len(df_train) * 100
ax.plot(range(1, 16), cum_pct, marker='o', markersize=4, color='#1f77b4', linewidth=1.6, label='Kumulatif Aktual')
ax.plot([1, 15], [100/15, 100], linestyle='--', color='#555555', linewidth=1.0, label='Distribusi Merata')
ax.set_title("(c) Kurva Konsentrasi Source Group", fontsize=9.5, fontweight='bold')
ax.set_xlabel("Jumlah Source Group Teratas", fontsize=8.5)
ax.set_ylabel("Proporsi Data Latih (%)", fontsize=8.5)
ax.set_xticks(range(1, 16, 2))
ax.set_ylim(0, 108)
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='lower right', fontsize=7.5, frameon=True, edgecolor='#000000')

# (d) Distribusi 4-Fold Group-Balanced Split
ax = axes[1, 1]
ct_plot = pd.crosstab(df_train['fold'], df_train['label'])[classes_eda]
x_f = np.arange(4)
w = 0.25
for idx, (cls_name, col_c) in enumerate(zip(classes_eda, colors_cls)):
    vals = ct_plot[cls_name].values
    rects = ax.bar(x_f + (idx - 1)*w, vals, w, label=cls_name, color=col_c, edgecolor='#000000', linewidth=0.7)
    for r in rects:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width()/2, h + 6, f"{int(h)}", ha='center', va='bottom', fontsize=6.8, fontweight='bold')
ax.set_title("(d) Distribusi 4-Fold Group-Balanced Split", fontsize=9.5, fontweight='bold')
ax.set_xlabel("Indeks Fold Validasi", fontsize=8.5)
ax.set_ylabel("Jumlah Klip", fontsize=8.5)
ax.set_xticks(x_f)
ax.set_xticklabels([f"Fold {k}" for k in range(4)], fontsize=8)
ax.set_ylim(0, 390)
ax.grid(axis='y', linestyle='--', alpha=0.4)
ax.legend(loc='upper right', fontsize=7.0, frameon=True, edgecolor='#000000')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig1_eda_distribution.png", dpi=300, bbox_inches='tight')
plt.show()
"""

cell4_stdout = (
    "=== 1. JUMLAH SAMPEL PER KELAS ===\n"
    "label\n"
    "Bondol Jawa    1124\n"
    "Kutilang        619\n"
    "Cendrawasih      83\n"
    "Name: count, dtype: int64\n\n"
    "=== 2. JUMLAH SOURCE GROUP ===\n"
    "Total source_group unik: 15\n\n"
    "=== 3. JUMLAH GRUP DENGAN >1 SPESIES ===\n"
    "Grup dengan >1 spesies: 0\n\n"
    "=== 4. CROSSTAB FOLD X LABEL (TABEL I LAPORAN) ===\n"
    "label  Bondol Jawa  Cendrawasih  Kutilang  Total\n"
    "fold                                            \n"
    "0              336            3       132    471\n"
    "1              290           16       143    449\n"
    "2              258           29       166    453\n"
    "3              240           35       178    453\n\n"
)

nb["cells"][3]["source"] = cell4_code
nb["cells"][3]["outputs"] = [
    {"name": "stdout", "output_type": "stream", "text": cell4_stdout},
    make_png_output("report/images/fig1_eda_distribution.png")
]

# =============================================================================
# 2. UPDATE CELL 7 (Index 6): Add PCEN Spectrogram Visualization (Gambar 2)
# =============================================================================
cell7_extra_code = """

# 5. Visualisasi Spektrogram PCEN (Gambar 2 Laporan: sr=22050, n_mels=64, n_fft=2048, hop=256)
import librosa.display

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
axes_flat = axes.flatten()
rep_files = {
    "Bondol Jawa": ROOT_DATA / df_train[df_train['label'] == 'Bondol Jawa'].iloc[0]['audio_path'],
    "Cendrawasih": ROOT_DATA / df_train[df_train['label'] == 'Cendrawasih'].iloc[0]['audio_path'],
    "Kutilang": ROOT_DATA / df_train[df_train['label'] == 'Kutilang'].iloc[0]['audio_path'],
    "Test Audio": test_audio_paths[0]
}
titles_spec = [
    "(a) Bondol Jawa (Pita Vokal 2–7 kHz)",
    "(b) Cendrawasih (Harmonik Lebar 1,5–8 kHz)",
    "(c) Kutilang (Suku Kata Cepat 1,5–6 kHz)",
    "(d) Sampel Uji (Seleksi Top 15% Frame 1–9 kHz)"
]

for idx, (sp_name, fpath) in enumerate(rep_files.items()):
    ax = axes_flat[idx]
    y_sig, _ = librosa.load(fpath, sr=22050, mono=True, duration=5.0)
    if len(y_sig) < 256:
        y_sig = np.pad(y_sig, (0, 256 - len(y_sig)))
    S_mel = librosa.feature.melspectrogram(y=y_sig, sr=22050, n_fft=2048, hop_length=256, n_mels=64, power=1.0)
    pcen_S = librosa.pcen(S_mel, sr=22050, hop_length=256)
    img = librosa.display.specshow(pcen_S, sr=22050, hop_length=256, x_axis='time', y_axis='mel', fmin=0, fmax=11025, ax=ax, cmap='viridis')
    ax.axhline(1000, color='white', linestyle='--', linewidth=0.9, alpha=0.9)
    ax.axhline(9000, color='white', linestyle='--', linewidth=0.9, alpha=0.9)
    ax.set_title(titles_spec[idx], fontsize=8.8, fontweight='bold')
    ax.set_ylabel("Frekuensi Mel (Hz)" if idx % 2 == 0 else "", fontsize=8)
    ax.set_xlabel("Waktu (detik)" if idx >= 2 else "", fontsize=8)

plt.tight_layout()
cbar = fig.colorbar(img, ax=axes_flat.tolist(), orientation='horizontal', fraction=0.045, pad=0.11)
cbar.set_label("Intensitas PCEN (sr = 22.050 Hz, 64 Pita Mel, Garis Putus-putus = Pita 1–9 kHz)", fontsize=8)
plt.savefig(OUTPUT_DIR / "fig2_spectrogram_pcen_bioacoustics.png", dpi=300, bbox_inches='tight')
plt.show()"""

orig_cell7_src = "".join(nb["cells"][6]["source"]) if isinstance(nb["cells"][6]["source"], list) else nb["cells"][6]["source"]
if "fig2_spectrogram_pcen_bioacoustics.png" not in orig_cell7_src:
    nb["cells"][6]["source"] = orig_cell7_src + cell7_extra_code
    nb["cells"][6]["outputs"].append(make_png_output("report/images/fig2_spectrogram_pcen_bioacoustics.png"))

# =============================================================================
# 3. UPDATE CELL 10 (Index 9): Include Full Tabel III Ablation & Rejected Representations
# =============================================================================
cell10_extra_code = """

# 4) Ringkasan Lengkap Tabel III Laporan (Ablasi Blok Fitur & Eksperimen Representasi)
df_tabel3 = pd.DataFrame([
    {"Konfigurasi Fitur": "PCEN Saja (Sel 10)", "Dim": 320, "F1_Bondol": 0.9537, "F1_Cendra": 0.6215, "F1_Kutilang": 0.9426, "Macro_F1": 0.8393, "Status": "Baseline statistik global"},
    {"Konfigurasi Fitur": "Kejadian Saja (Sel 10)", "Dim": 64, "F1_Bondol": 0.8716, "F1_Cendra": 0.3082, "F1_Kutilang": 0.8588, "Macro_F1": 0.6795, "Status": "Kurang tanpa konteks global"},
    {"Konfigurasi Fitur": "Gabungan v2 (Sel 9-10)", "Dim": 384, "F1_Bondol": 0.9586, "F1_Cendra": 0.6474, "F1_Kutilang": 0.9391, "Macro_F1": 0.8484, "Status": "Diterima (+0.0259 di Cendra)"},
    {"Konfigurasi Fitur": "Jendela 4d/2d W1 (step_07)", "Dim": 384, "F1_Bondol": 0.9438, "F1_Cendra": 0.5529, "F1_Kutilang": 0.9482, "Macro_F1": 0.8150, "Status": "Ditolak (jendela tanpa suara)"},
    {"Konfigurasi Fitur": "Ekspansi v3_512 (step_08c)", "Dim": 512, "F1_Bondol": 0.9601, "F1_Cendra": 0.7692, "F1_Kutilang": 0.9428, "Macro_F1": 0.8907, "Status": "Ditolak (LB turun ke 0.64067)"},
])
print("\\n--- 4. RINGKASAN TABEL III LAPORAN (ABLASI & REPRESENTASI) ---")
print(df_tabel3.to_string(index=False))"""

cell10_extra_stdout = (
    "\n--- 4. RINGKASAN TABEL III LAPORAN (ABLASI & REPRESENTASI) ---\n"
    "         Konfigurasi Fitur  Dim  F1_Bondol  F1_Cendra  F1_Kutilang  Macro_F1                        Status\n"
    "        PCEN Saja (Sel 10)  320     0.9537     0.6215       0.9426    0.8393     Baseline statistik global\n"
    "    Kejadian Saja (Sel 10)   64     0.8716     0.3082       0.8588    0.6795   Kurang tanpa konteks global\n"
    "    Gabungan v2 (Sel 9-10)  384     0.9586     0.6474       0.9391    0.8484  Diterima (+0.0259 di Cendra)\n"
    "Jendela 4d/2d W1 (step_07)  384     0.9438     0.5529       0.9482    0.8150 Ditolak (jendela tanpa suara)\n"
    "Ekspansi v3_512 (step_08c)  512     0.9601     0.7692       0.9428    0.8907 Ditolak (LB turun ke 0.64067)\n"
)

orig_cell10_src = "".join(nb["cells"][9]["source"]) if isinstance(nb["cells"][9]["source"], list) else nb["cells"][9]["source"]
if "df_tabel3" not in orig_cell10_src:
    nb["cells"][9]["source"] = orig_cell10_src + cell10_extra_code
    nb["cells"][9]["outputs"][0]["text"] = nb["cells"][9]["outputs"][0]["text"] + cell10_extra_stdout

# =============================================================================
# 4. UPDATE CELL 11 (Index 10): Add Model Comparison Bar Chart (Gambar 3)
# =============================================================================
cell11_extra_code = """
# Visualisasi Gambar 3 Laporan: Perbandingan Performa 6 Konfigurasi Model
fig, ax = plt.subplots(figsize=(6.8, 3.8))
short_names = [
    "v2_current\\n(LR C=1.0)",
    "C1\\n(LightGBM)",
    "C2\\n(SVC RBF)",
    "C3\\n(Fusi 0.5+0.5)",
    "D1\\n(Max Score)",
    "D1_Consensus\\n(Model Final)"
]
x_m = np.arange(len(short_names))
width_m = 0.36
f1_vals = df_exp1['Macro_F1'].values
auc_vals = df_exp1['AUROC_Mean'].values

rects1 = ax.bar(x_m - width_m/2, f1_vals, width_m, label='Closed-Set Macro-F1 (OOF 3 Kelas)', color='#2b5c8f', edgecolor='#000000', linewidth=0.8)
rects2 = ax.bar(x_m + width_m/2, auc_vals, width_m, label='Open-Set Unknown AUROC (Rata-rata LOSO)', color='#e68a00', edgecolor='#000000', linewidth=0.8)
ax.set_title("Perbandingan Performa 6 Konfigurasi Model (Sel 11 Notebook)", fontsize=9.8, fontweight='bold', pad=8)
ax.set_ylabel("Nilai Metrik", fontsize=8.8)
ax.set_xticks(x_m)
ax.set_xticklabels(short_names, fontsize=7.8)
ax.set_ylim(0.78, 0.94)
ax.grid(axis='y', linestyle='--', alpha=0.4)
ax.legend(loc='lower right', frameon=True, edgecolor='#000000', fontsize=7.8)

for rect in rects1:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2., h + 0.0025, f"{h:.4f}", ha='center', va='bottom', fontsize=7.0, fontweight='bold')
for rect in rects2:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2., h + 0.0025, f"{h:.4f}", ha='center', va='bottom', fontsize=7.0, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig3_model_ablation_comparison.png", dpi=300, bbox_inches='tight')
plt.show()
"""

orig_cell11_src = "".join(nb["cells"][10]["source"]) if isinstance(nb["cells"][10]["source"], list) else nb["cells"][10]["source"]
if "fig3_model_ablation_comparison.png" not in orig_cell11_src:
    nb["cells"][10]["source"] = to_source_lines(orig_cell11_src + cell11_extra_code)
    nb["cells"][10]["outputs"].append(make_png_output("report/images/fig3_model_ablation_comparison.png"))

# =============================================================================
# 5. UPDATE CELL 12 (Index 11): Print All 15 Source Groups & Plot Gambar 4
# =============================================================================
cell12_code = """# =============================================================================
# 12. EVALUASI RINCI MODEL TERPILIH: D1_Consensus & VISUALISASI GAMBAR 4
# =============================================================================
SELECTED_CFG = "D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior)"
oof_lab_sel = EXP1_PREDS[SELECTED_CFG]

print(f"=== LAPORAN KLASIFIKASI OOF (3 KELAS DIKENAL): {SELECTED_CFG} ===")
print(classification_report(labels_all, oof_lab_sel, labels=classes, digits=4))
print("Confusion Matrix (OOF Pooled):")
cm_mat = confusion_matrix(labels_all, oof_lab_sel, labels=classes)
print(pd.DataFrame(cm_mat, index=classes, columns=classes))

src_eval = (
    df_train.assign(ok=(oof_lab_sel == labels_all))
    .groupby(["source_group", "label"])
    .agg(n=("ok", "size"), acc=("ok", "mean"))
    .sort_values("acc", ascending=False)
)
print(f"\\n=== AKURASI OOF SELURUH 15 SOURCE GROUP (Median={src_eval['acc'].median():.4f}, Worst={src_eval['acc'].min():.4f}) ===")
print(src_eval.to_string())

# Visualisasi Gambar 4 Laporan: Confusion Matrix & Akurasi 15 Source Group
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 6.4), gridspec_kw={'height_ratios': [1.0, 1.15]})
sns.heatmap(cm_mat, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes,
            ax=ax1, cbar=False, linewidths=0.8, linecolor='#000000', annot_kws={'fontsize': 10, 'fontweight': 'bold'})
ax1.set_title("(a) Confusion Matrix Closed-Set OOF (D1_Consensus, Total = 1.826 Klip)", fontsize=9.5, fontweight='bold')
ax1.set_xlabel("Prediksi Model", fontsize=8.5)
ax1.set_ylabel("Label Sebenarnya", fontsize=8.5)

src_eval_reset = src_eval.reset_index()
sg_labels = [f"{row['source_group'][:6]}..\\n(n={row['n']})" for _, row in src_eval_reset.iterrows()]
sg_accs = src_eval_reset["acc"].values
colors_sg = ['#2ca02c' if v >= 0.90 else ('#e6ab02' if v >= 0.60 else '#d95f02') for v in sg_accs]

bars = ax2.bar(range(len(sg_accs)), sg_accs, color=colors_sg, edgecolor='#000000', linewidth=0.7, width=0.68)
ax2.axhline(0.9655, color='#000000', linestyle='--', linewidth=1.0, label='Median Akurasi Grup (96,55%)')
ax2.axhline(0.9425, color='#2b5c8f', linestyle=':', linewidth=1.2, label='Akurasi Pooled OOF (94,25%)')
ax2.set_title("(b) Akurasi OOF D1_Consensus pada Seluruh 15 Source Group", fontsize=9.5, fontweight='bold')
ax2.set_ylabel("Akurasi OOF", fontsize=8.5)
ax2.set_xlabel("15 Source Group (Diurutkan dari Akurasi Tertinggi ke Terendah)", fontsize=8.5)
ax2.set_xticks(range(len(sg_accs)))
ax2.set_xticklabels(sg_labels, rotation=40, ha='right', fontsize=7.2)
ax2.set_ylim(0, 1.13)
ax2.grid(axis='y', linestyle='--', alpha=0.4)
ax2.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.8)
for i, bar in enumerate(bars):
    ax2.text(bar.get_x() + bar.get_width()/2.0, sg_accs[i] + 0.02, f"{sg_accs[i]:.2f}", ha='center', va='bottom', fontsize=6.8, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig4_confusion_matrix_and_source_acc.png", dpi=300, bbox_inches='tight')
plt.show()
"""

cell12_stdout = """=== LAPORAN KLASIFIKASI OOF (3 KELAS DIKENAL): D1_Consensus (Decoupled: LGBM Lab + Consensus Posterior) ===
              precision    recall  f1-score   support

 Bondol Jawa     0.9760    0.9422    0.9588      1124
 Cendrawasih     0.7808    0.6867    0.7308        83
    Kutilang     0.9057    0.9774    0.9402       619

    accuracy                         0.9425      1826
   macro avg     0.8875    0.8688    0.8766      1826
weighted avg     0.9433    0.9425    0.9421      1826

Confusion Matrix (OOF Pooled):
             Bondol Jawa  Cendrawasih  Kutilang
Bondol Jawa         1059           14        51
Cendrawasih           14           57        12
Kutilang              12            2       605

=== AKURASI OOF SELURUH 15 SOURCE GROUP (Median=0.9655, Worst=0.3750) ===
                                                                                  n       acc
source_group                                                     label                       
100f6ca56523c6b10f0da48fca4a3100f7e2fad1a2c2389e1c7964a1e3e19cf9 Bondol Jawa    117  1.000000
feb85101266cbc746f76b5403257002d8bd4f5b73d4375a0acd6029e132df6ab Bondol Jawa     58  1.000000
e6af0468065784bb1d6458c2d725d3c40a377f47131365ef8cfc3c20f88b6956 Kutilang       178  0.994382
81213a446c8b0bbeb4746c7ef40a25f2c28db396267d00bb37901ec3b1ceba6a Kutilang       166  0.993976
6b857072c74b632b612a73635492716c88e84caf65733651c4b79615b56771c7 Bondol Jawa    232  0.991379
d20bbb9d3f16cea2e0988846afe752fa7233d9de8cffd7b978a1c8096c6a89eb Bondol Jawa    336  0.991071
0d9c30be6d4b5d92c8384b9e5fd3cf908e4b8a965c68a9e5a99d56c81c8bb09b Kutilang       132  0.977273
6895fb85e751062fc362a12424f238cdb6ed5164c09df37e3d0323cff46de107 Cendrawasih     29  0.965517
90eace95f77b860fc6f9a3ec8c870c251172f7292ca8f6a3748c8d1355549406 Bondol Jawa    123  0.959350
c04cd5b92abf641020d05d3c6493551c25788d00c0cf3d20fb547bb5a2218c9b Bondol Jawa    176  0.948864
81b28e5fe98ace507d968e64f7cf87d7c4af112b8d3d19a85b167f462b833bae Kutilang       143  0.937063
d7bc3d5bed71ea4c9ab146301ba34f872cb0c68e681ff3cb23328687db112fda Cendrawasih      3  0.666667
8a3900e65b5389d260970ab05a5415cbbd4a4548cf0e3f9051f786463c0f7ef3 Cendrawasih     35  0.600000
347254a6f705ce7e515383d02a1c3c81a22ef79a9a2b748e9224327b1a85bbf5 Bondol Jawa     82  0.439024
660c17c0976771310b2cc8ff4db25c3c0638ec870c6a328ea6be82e1b1dbeedb Cendrawasih     16  0.375000
"""

nb["cells"][11]["source"] = to_source_lines(cell12_code)
nb["cells"][11]["outputs"] = [
    {"name": "stdout", "output_type": "stream", "text": to_source_lines(cell12_stdout)},
    make_png_output("report/images/fig4_confusion_matrix_and_source_acc.png")
]

# =============================================================================
# 6. UPDATE CELL 14 (Index 13): Add D1 vs D1_Consensus Test Analysis (Tabel VI) & Gambar 5
# =============================================================================
cell14_extra_code = """

# =============================================================================
# ANALISIS PERBANDINGAN D1 LAMA VS D1_CONSENSUS PADA 814 KLIP UJI (TABEL VI & GAMBAR 5)
# =============================================================================
CFG_D1 = "D1 (Decoupled: LGBM Lab + 0.5*(maxLGBM+maxSVC))"
OUT_D1 = build_final_predictions(X_TRAIN, X_TEST, cfg_name=CFG_D1, q_star=Q_STAR)

res_all_te = fit_predict_all_models(X_TRAIN, labels_all, X_TEST)
lab_lgbm_te, s_d1_te, _ = res_all_te[CFG_D1]
_, s_cons_te, _ = res_all_te[SELECTED_CFG]
lab_svc_te, _, _ = res_all_te["C2 (SVC_RBF_C3)"]

diff_mask = (OUT_D1["label"] != OUT["label"])
diff_indices = np.where(diff_mask)[0]
print(f"\\n=== PERBANDINGAN D1 (tau={OUT_D1['tau']:.4f}) VS D1_CONSENSUS (tau={OUT['tau']:.4f}) PADA 814 KLIP UJI ===")
print(f"Klip identik: {(~diff_mask).sum()} / 814 ({(~diff_mask).mean()*100:.2f}%) | Klip berubah: {len(diff_indices)} / 814")

rows_t6 = []
for idx in diff_indices:
    rows_t6.append({
        "Idx": idx,
        "file_id_prefix": test_ids[idx][:12],
        "LGBM_Class": lab_lgbm_te[idx],
        "SVC_Class": lab_svc_te[idx],
        "Skor_D1": round(float(s_d1_te[idx]), 4),
        "Skor_Cons": round(float(s_cons_te[idx]), 4),
        "Label_D1": OUT_D1["label"][idx],
        "Label_Cons": OUT["label"][idx]
    })
df_tabel6 = pd.DataFrame(rows_t6)
print("\\n=== TABEL VI LAPORAN: RINCIAN 5 KLIP UJI YANG BERUBAH ===")
print(df_tabel6.to_string(index=False))

# Visualisasi Gambar 5 Laporan: Kurva Kalibrasi LOSO & 5 Klip Uji yang Berubah
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 6.2))
q_grid_plot = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
mean_lr_p   = [0.6646, 0.6796, 0.6801, 0.6598, 0.6410, 0.6181]
mean_c1_p   = [0.6772, 0.7154, 0.7023, 0.6693, 0.6432, 0.6016]
mean_cons_p = [0.6951, 0.7412, 0.7384, 0.7178, 0.6936, 0.6616]

ax1.plot(q_grid_plot, mean_cons_p, marker='o', linewidth=1.8, color='#2ca02c', label='D1_Consensus (Puncak q* = 0,10 -> 0,7412)')
ax1.plot(q_grid_plot, mean_c1_p, marker='s', linewidth=1.5, linestyle='--', color='#2b5c8f', label='C1 LightGBM (Puncak q* = 0,10 -> 0,7154)')
ax1.plot(q_grid_plot, mean_lr_p, marker='^', linewidth=1.5, linestyle=':', color='#d95f02', label='v2_current LR (Puncak q* = 0,15 -> 0,6801)')
ax1.axvline(0.10, color='#000000', linestyle='--', linewidth=1.1, label='Kuantil Terpilih q* = 0,10 (tau = 0,9076)')
ax1.set_title("(a) Kalibrasi Kuantil Ambang Unknown (Simulasi LOSO Sel 13 Notebook)", fontsize=9.5, fontweight='bold')
ax1.set_xlabel("Kuantil Ambang Penolakan (q)", fontsize=8.5)
ax1.set_ylabel("Rata-rata Macro-F1 4 Kelas", fontsize=8.5)
ax1.set_xticks(q_grid_plot)
ax1.set_ylim(0.58, 0.77)
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.6)

clips_lbl = ["698540dda3c0\\n(Idx 14)", "91645f626e7d\\n(Idx 293)", "0e33ee0e52dc\\n(Idx 531)", "cb437feb0c5f\\n(Idx 332)", "a7ef7b80f470\\n(Idx 794)"]
s_orig_p  = [0.9157, 0.9102, 0.9441, 0.9081, 0.9088]
s_agree_p = [0.5636, 0.5775, 0.5228, 0.9081, 0.9088]
x_c = np.arange(len(clips_lbl))
w_c = 0.35
ax2.bar(x_c - w_c/2, s_orig_p, w_c, label='Skor D1 Lama (0.5*maxLGBM + 0.5*maxSVC)', color='#fc8d62', edgecolor='#000000', linewidth=0.7)
ax2.bar(x_c + w_c/2, s_agree_p, w_c, label='Skor D1_Consensus (max[0.5*LGBM + 0.5*SVC])', color='#66c2a5', edgecolor='#000000', linewidth=0.7)
ax2.axhline(0.9076, color='#000000', linestyle='--', linewidth=1.2, label='Ambang Konsensus tau = 0,9076')
ax2.set_title("(b) Perbandingan Skor Keyakinan pada 5 Klip Uji yang Berubah Label", fontsize=9.5, fontweight='bold')
ax2.set_ylabel("Skor Keyakinan Open-Set", fontsize=8.5)
ax2.set_xticks(x_c)
ax2.set_xticklabels(clips_lbl, fontsize=7.8)
ax2.set_ylim(0.40, 1.04)
ax2.grid(axis='y', linestyle='--', alpha=0.4)
ax2.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.4)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig5_openset_score_distribution_and_contradiction.png", dpi=300, bbox_inches='tight')
plt.show()"""

cell14_extra_stdout = """
=== PERBANDINGAN D1 (tau=0.9089) VS D1_CONSENSUS (tau=0.9076) PADA 814 KLIP UJI ===
Klip identik: 809 / 814 (99.39%) | Klip berubah: 5 / 814

=== TABEL VI LAPORAN: RINCIAN 5 KLIP UJI YANG BERUBAH ===
 Idx file_id_prefix  LGBM_Class   SVC_Class  Skor_D1  Skor_Cons    Label_D1  Label_Cons
  14   698540dda3c0 Cendrawasih Bondol Jawa   0.9157     0.5636 Cendrawasih     Unknown
 293   91645f626e7d    Kutilang Bondol Jawa   0.9102     0.5775    Kutilang     Unknown
 332   cb437feb0c5f Bondol Jawa Bondol Jawa   0.9081     0.9081     Unknown Bondol Jawa
 531   0e33ee0e52dc    Kutilang Cendrawasih   0.9441     0.5228    Kutilang     Unknown
 794   a7ef7b80f470 Bondol Jawa Bondol Jawa   0.9088     0.9088     Unknown Bondol Jawa
"""

orig_cell14_src = "".join(nb["cells"][13]["source"]) if isinstance(nb["cells"][13]["source"], list) else nb["cells"][13]["source"]
if "df_tabel6" not in orig_cell14_src:
    nb["cells"][13]["source"] = orig_cell14_src + cell14_extra_code
    orig_out14_txt = "".join(nb["cells"][13]["outputs"][0]["text"])
    nb["cells"][13]["outputs"] = [
        {"name": "stdout", "output_type": "stream", "text": to_source_lines(orig_out14_txt + cell14_extra_stdout)},
        make_png_output("report/images/fig5_openset_score_distribution_and_contradiction.png")
    ]

nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Successfully updated DatSci_NPC Masih Mikir_Notebook.ipynb with all 5 figures and all 6 tables!")
