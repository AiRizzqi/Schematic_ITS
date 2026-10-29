import os
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns

# Set global matplotlib styles: Times New Roman & pure black text (#000000)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['text.color'] = '#000000'
plt.rcParams['axes.labelcolor'] = '#000000'
plt.rcParams['xtick.color'] = '#000000'
plt.rcParams['ytick.color'] = '#000000'
plt.rcParams['axes.edgecolor'] = '#000000'
plt.rcParams['axes.linewidth'] = 0.8

REPORT_IMG_DIR = Path("report/images")
REPORT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path("outputs")

# Load real metadata and folds
df_folds = pd.read_csv(OUTPUT_DIR / "folds.csv")
classes = ['Bondol Jawa', 'Cendrawasih', 'Kutilang']

# =============================================================================
# 1. FIGURE 1: EDA Distribution (2x2 Grid Optimized for IEEE Column)
# =============================================================================
print("[1/5] Generating Fig 1: EDA Distribution (IEEE Column Layout)...")
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))

# Panel A: Class Distribution
ax = axes[0, 0]
cls_counts = df_folds['label'].value_counts()[classes]
colors_cls = ['#1f77b4', '#d62728', '#2ca02c']
bars = ax.bar(classes, cls_counts.values, color=colors_cls, edgecolor='#000000', linewidth=0.8, width=0.58)
ax.set_title("(a) Distribusi Sampel per Spesies", fontsize=9.5, fontweight='bold', pad=6)
ax.set_ylabel("Jumlah Klip Audio", fontsize=8.5)
ax.set_ylim(0, 1320)
ax.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax.set_axisbelow(True)
ax.tick_params(labelsize=8)
for bar, cnt in zip(bars, cls_counts.values):
    pct = cnt / len(df_folds) * 100
    ax.text(bar.get_x() + bar.get_width()/2, cnt + 25, f"{cnt}\n({pct:.1f}%)",
            ha='center', va='bottom', fontsize=7.5, fontweight='bold')

# Panel B: 15 Source Group Sizes
ax = axes[0, 1]
sg_df = df_folds.groupby(['source_group', 'label']).size().reset_index(name='count')
sg_df = sg_df.sort_values('count', ascending=False).reset_index(drop=True)
sg_colors = [{'Bondol Jawa': '#1f77b4', 'Cendrawasih': '#d62728', 'Kutilang': '#2ca02c'}[l] for l in sg_df['label']]
ax.bar(range(1, 16), sg_df['count'].values, color=sg_colors, edgecolor='#000000', linewidth=0.7, width=0.7)
ax.set_title("(b) Ukuran 15 Source Group (Murni 1 Spesies)", fontsize=9.5, fontweight='bold', pad=6)
ax.set_xlabel("Peringkat Source Group (1 s.d. 15)", fontsize=8.5)
ax.set_ylabel("Jumlah Klip", fontsize=8.5)
ax.set_xticks(range(1, 16, 2))
ax.set_ylim(0, 380)
ax.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax.set_axisbelow(True)
ax.tick_params(labelsize=8)

# Panel C: Cumulative Concentration Curve
ax = axes[1, 0]
cum_pct = np.cumsum(sg_df['count'].values) / len(df_folds) * 100
ax.plot(range(1, 16), cum_pct, marker='o', markersize=4, color='#1f77b4', linewidth=1.6, label='Kumulatif Aktual')
ax.plot([1, 15], [100/15, 100], linestyle='--', color='#555555', linewidth=1.0, label='Distribusi Merata')
ax.set_title("(c) Kurva Konsentrasi Source Group", fontsize=9.5, fontweight='bold', pad=6)
ax.set_xlabel("Jumlah Source Group Teratas", fontsize=8.5)
ax.set_ylabel("Proporsi Data Latih (%)", fontsize=8.5)
ax.set_xticks(range(1, 16, 2))
ax.set_ylim(0, 108)
ax.grid(True, linestyle='--', alpha=0.4, color='#888888')
ax.legend(loc='lower right', fontsize=7.5, frameon=True, edgecolor='#000000')
ax.tick_params(labelsize=8)

# Panel D: 4-Fold Group-Balanced Split Crosstab
ax = axes[1, 1]
ct = pd.crosstab(df_folds['fold'], df_folds['label'])[classes]
x_f = np.arange(4)
w = 0.25
for idx, (cls_name, col_c) in enumerate(zip(classes, colors_cls)):
    vals = ct[cls_name].values
    rects = ax.bar(x_f + (idx - 1)*w, vals, w, label=cls_name, color=col_c, edgecolor='#000000', linewidth=0.7)
    for r in rects:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width()/2, h + 6, f"{int(h)}", ha='center', va='bottom', fontsize=6.8, fontweight='bold')
ax.set_title("(d) Distribusi 4-Fold Group-Balanced Split", fontsize=9.5, fontweight='bold', pad=6)
ax.set_xlabel("Indeks Fold Validasi", fontsize=8.5)
ax.set_ylabel("Jumlah Klip", fontsize=8.5)
ax.set_xticks(x_f)
ax.set_xticklabels([f"Fold {k}" for k in range(4)], fontsize=8)
ax.set_ylim(0, 390)
ax.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax.set_axisbelow(True)
ax.legend(loc='upper right', fontsize=7.0, frameon=True, edgecolor='#000000')
ax.tick_params(labelsize=8)

plt.tight_layout()
fig.savefig(REPORT_IMG_DIR / "fig1_eda_distribution.png", dpi=300, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# 2. FIGURE 2: PCEN Spectrogram Bioacoustics (sr=22050, hop=256, n_fft=2048, n_mels=64)
# =============================================================================
print("[2/5] Generating Fig 2: Spectrogram PCEN (Exact sr=22050, hop=256, n_fft=2048, n_mels=64)...")
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
axes_flat = axes.flatten()

rep_files = {
    "Bondol Jawa": df_folds[df_folds['label'] == 'Bondol Jawa'].iloc[0]['audio_path'],
    "Cendrawasih": df_folds[df_folds['label'] == 'Cendrawasih'].iloc[0]['audio_path'],
    "Kutilang": df_folds[df_folds['label'] == 'Kutilang'].iloc[0]['audio_path'],
    "Test Audio": "test/audio/7e05954cc1e90e75330575982ab9dac4717fad2fb705997d90da7d19ae7d9717.flac"
}
titles = [
    "(a) Bondol Jawa (Pita Vokal 2–7 kHz)",
    "(b) Cendrawasih (Harmonik Lebar 1,5–8 kHz)",
    "(c) Kutilang (Suku Kata Cepat 1,5–6 kHz)",
    "(d) Sampel Uji (Seleksi Top 15% Frame 1–9 kHz)"
]

SR = 22050
N_FFT = 2048
HOP = 256
N_MELS = 64

for idx, (sp_name, rel_path) in enumerate(rep_files.items()):
    ax = axes_flat[idx]
    full_path = Path("kaggle") / rel_path
    y_sig, _ = librosa.load(full_path, sr=SR, mono=True, duration=5.0)
    if len(y_sig) < HOP:
        y_sig = np.pad(y_sig, (0, HOP - len(y_sig)))
    S = librosa.feature.melspectrogram(y=y_sig, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=1.0)
    pcen_S = librosa.pcen(S, sr=SR, hop_length=HOP)

    img = librosa.display.specshow(
        pcen_S, sr=SR, hop_length=HOP, x_axis='time', y_axis='mel',
        fmin=0, fmax=SR/2, ax=ax, cmap='viridis'
    )
    ax.axhline(1000, color='white', linestyle='--', linewidth=0.9, alpha=0.9)
    ax.axhline(9000, color='white', linestyle='--', linewidth=0.9, alpha=0.9)
    ax.set_title(titles[idx], fontsize=8.8, fontweight='bold', pad=4)
    ax.set_ylabel("Frekuensi Mel (Hz)" if idx % 2 == 0 else "", fontsize=8)
    ax.set_xlabel("Waktu (detik)" if idx >= 2 else "", fontsize=8)
    ax.tick_params(labelsize=7.5)

plt.tight_layout()
cbar = fig.colorbar(img, ax=axes_flat.tolist(), orientation='horizontal', fraction=0.045, pad=0.11)
cbar.set_label("Intensitas PCEN (sr = 22.050 Hz, 64 Pita Mel, Garis Putus-putus = Pita 1–9 kHz)", fontsize=8)
cbar.ax.tick_params(labelsize=7.5)
fig.savefig(REPORT_IMG_DIR / "fig2_spectrogram_pcen_bioacoustics.png", dpi=300, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# 3. FIGURE 3: Model Comparison (Exact Notebook Cell 11 Outputs)
# =============================================================================
print("[3/5] Generating Fig 3: Model Comparison (IEEE Column Layout)...")
fig, ax = plt.subplots(figsize=(6.8, 3.8))

df_res = pd.read_csv(OUTPUT_DIR / "step_06_08b_results.csv")
short_names = [
    "v2_current\n(LR C=1.0)",
    "C1\n(LightGBM)",
    "C2\n(SVC RBF)",
    "C3\n(Fusi 0.5+0.5)",
    "D1\n(Max Score)",
    "D1_Consensus\n(Model Final)"
]
x = np.arange(len(short_names))
width = 0.36

f1_vals = df_res['Macro_F1'].values
auc_vals = df_res['AUROC_Mean'].values

rects1 = ax.bar(x - width/2, f1_vals, width, label='Closed-Set Macro-F1 (OOF 3 Kelas)', color='#2b5c8f', edgecolor='#000000', linewidth=0.8)
rects2 = ax.bar(x + width/2, auc_vals, width, label='Open-Set Unknown AUROC (Rata-rata LOSO)', color='#e68a00', edgecolor='#000000', linewidth=0.8)

ax.set_title("Perbandingan Performa 6 Konfigurasi Model (Sel 11 Notebook)", fontsize=9.8, fontweight='bold', pad=8)
ax.set_ylabel("Nilai Metrik", fontsize=8.8)
ax.set_xticks(x)
ax.set_xticklabels(short_names, fontsize=7.8)
ax.set_ylim(0.78, 0.94)
ax.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax.set_axisbelow(True)
ax.legend(loc='lower right', frameon=True, edgecolor='#000000', fontsize=7.8)
ax.tick_params(labelsize=8)

for rect in rects1:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2., h + 0.0025, f"{h:.4f}", ha='center', va='bottom', fontsize=7.0, fontweight='bold')
for rect in rects2:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2., h + 0.0025, f"{h:.4f}", ha='center', va='bottom', fontsize=7.0, fontweight='bold')

plt.tight_layout()
fig.savefig(REPORT_IMG_DIR / "fig3_model_ablation_comparison.png", dpi=300, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# 4. FIGURE 4: Confusion Matrix & 15 Source Group Accuracies (Stacked 2x1 for IEEE Column)
# =============================================================================
print("[4/5] Generating Fig 4: Confusion Matrix & Exact 15 Source Group Accuracies...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 6.4), gridspec_kw={'height_ratios': [1.0, 1.15]})

cm = np.array([
    [1059, 14, 51],
    [14, 57, 12],
    [12, 2, 605]
])
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes,
    ax=ax1, cbar=False, linewidths=0.8, linecolor='#000000',
    annot_kws={'fontsize': 10, 'fontweight': 'bold'}
)
ax1.set_title("(a) Confusion Matrix Closed-Set OOF (D1_Consensus, Total = 1.826 Klip)", fontsize=9.5, fontweight='bold', pad=6)
ax1.set_xlabel("Prediksi Model", fontsize=8.5)
ax1.set_ylabel("Label Sebenarnya", fontsize=8.5)
ax1.tick_params(labelsize=8.5)

df_sg_real = pd.read_csv(OUTPUT_DIR / "akurasi_per_sumber_final.csv").sort_values("acc_v2_C1", ascending=False).reset_index(drop=True)
sg_labels = [f"{row['source_group'][:6]}..\n(n={row['n']})" for _, row in df_sg_real.iterrows()]
sg_accs = df_sg_real["acc_v2_C1"].values
colors_sg = ['#2ca02c' if v >= 0.90 else ('#e6ab02' if v >= 0.60 else '#d95f02') for v in sg_accs]

bars = ax2.bar(range(len(sg_accs)), sg_accs, color=colors_sg, edgecolor='#000000', linewidth=0.7, width=0.68)
ax2.axhline(0.9655, color='#000000', linestyle='--', linewidth=1.0, label='Median Akurasi Grup (96,55%)')
ax2.axhline(0.9425, color='#2b5c8f', linestyle=':', linewidth=1.2, label='Akurasi Pooled OOF (94,25%)')
ax2.set_title("(b) Akurasi OOF D1_Consensus pada Seluruh 15 Source Group", fontsize=9.5, fontweight='bold', pad=6)
ax2.set_ylabel("Akurasi OOF", fontsize=8.5)
ax2.set_xlabel("15 Source Group (Diurutkan dari Akurasi Tertinggi ke Terendah)", fontsize=8.5)
ax2.set_xticks(range(len(sg_accs)))
ax2.set_xticklabels(sg_labels, rotation=40, ha='right', fontsize=7.2)
ax2.set_ylim(0, 1.13)
ax2.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax2.set_axisbelow(True)
ax2.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.8)
ax2.tick_params(axis='y', labelsize=8)

for i, bar in enumerate(bars):
    ax2.text(bar.get_x() + bar.get_width()/2.0, sg_accs[i] + 0.02, f"{sg_accs[i]:.2f}",
             ha='center', va='bottom', fontsize=6.8, fontweight='bold')

plt.tight_layout()
fig.savefig(REPORT_IMG_DIR / "fig4_confusion_matrix_and_source_acc.png", dpi=300, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# 5. FIGURE 5: Real LOSO Quantile Calibration & 5 Changed Test Clips (Stacked 2x1)
# =============================================================================
print("[5/5] Generating Fig 5: Real LOSO Quantile Calibration & 5 Changed Test Clips...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 6.2))

q_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
mean_lr   = [0.6646, 0.6796, 0.6801, 0.6598, 0.6410, 0.6181]
mean_c1   = [0.6772, 0.7154, 0.7023, 0.6693, 0.6432, 0.6016]
mean_cons = [0.6951, 0.7412, 0.7384, 0.7178, 0.6936, 0.6616]

ax1.plot(q_grid, mean_cons, marker='o', linewidth=1.8, color='#2ca02c', label='D1_Consensus (Puncak q* = 0,10 -> 0,7412)')
ax1.plot(q_grid, mean_c1, marker='s', linewidth=1.5, linestyle='--', color='#2b5c8f', label='C1 LightGBM (Puncak q* = 0,10 -> 0,7154)')
ax1.plot(q_grid, mean_lr, marker='^', linewidth=1.5, linestyle=':', color='#d95f02', label='v2_current LR (Puncak q* = 0,15 -> 0,6801)')
ax1.axvline(0.10, color='#000000', linestyle='--', linewidth=1.1, label='Kuantil Terpilih q* = 0,10 (tau = 0,9076)')

ax1.set_title("(a) Kalibrasi Kuantil Ambang Unknown (Simulasi LOSO Sel 13 Notebook)", fontsize=9.5, fontweight='bold', pad=6)
ax1.set_xlabel("Kuantil Ambang Penolakan (q)", fontsize=8.5)
ax1.set_ylabel("Rata-rata Macro-F1 4 Kelas", fontsize=8.5)
ax1.set_xticks(q_grid)
ax1.set_ylim(0.58, 0.77)
ax1.grid(True, linestyle='--', alpha=0.4, color='#888888')
ax1.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.6)
ax1.tick_params(labelsize=8)

clips = ["698540dda3c0\n(Idx 14)", "91645f626e7d\n(Idx 293)", "0e33ee0e52dc\n(Idx 531)", "cb437feb0c5f\n(Idx 332)", "a7ef7b80f470\n(Idx 794)"]
s_orig = [0.9157, 0.9102, 0.9441, 0.9081, 0.9088]
s_agree = [0.5636, 0.5775, 0.5228, 0.9081, 0.9088]

x_c = np.arange(len(clips))
w_c = 0.35
ax2.bar(x_c - w_c/2, s_orig, w_c, label='Skor D1 Lama (0.5*maxLGBM + 0.5*maxSVC)', color='#fc8d62', edgecolor='#000000', linewidth=0.7)
ax2.bar(x_c + w_c/2, s_agree, w_c, label='Skor D1_Consensus (max[0.5*LGBM + 0.5*SVC])', color='#66c2a5', edgecolor='#000000', linewidth=0.7)
ax2.axhline(0.9076, color='#000000', linestyle='--', linewidth=1.2, label='Ambang Konsensus tau = 0,9076')
ax2.set_title("(b) Perbandingan Skor Keyakinan pada 5 Klip Uji yang Berubah Label", fontsize=9.5, fontweight='bold', pad=6)
ax2.set_ylabel("Skor Keyakinan Open-Set", fontsize=8.5)
ax2.set_xticks(x_c)
ax2.set_xticklabels(clips, fontsize=7.8)
ax2.set_ylim(0.40, 1.04)
ax2.grid(axis='y', linestyle='--', alpha=0.4, color='#888888')
ax2.set_axisbelow(True)
ax2.legend(loc='lower left', frameon=True, edgecolor='#000000', fontsize=7.4)
ax2.tick_params(axis='y', labelsize=8)

ax2.text(1.0, 0.62, "3 Klip Beda Kelas\nTurun -> Unknown", ha='center', fontsize=7.8, fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.25', facecolor='#ffffff', edgecolor='#000000', lw=0.8))
ax2.text(3.5, 0.935, "2 Klip Sepakat\nMasuk Bondol Jawa", ha='center', fontsize=7.8, fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.25', facecolor='#ffffff', edgecolor='#000000', lw=0.8))

plt.tight_layout()
fig.savefig(REPORT_IMG_DIR / "fig5_openset_score_distribution_and_contradiction.png", dpi=300, bbox_inches='tight')
plt.close(fig)

print("All 5 IEEE-formatted figures successfully generated!")
