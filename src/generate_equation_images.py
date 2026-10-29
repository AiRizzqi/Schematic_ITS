import matplotlib.pyplot as plt
from pathlib import Path

IMG_DIR = Path('report/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Equation 1: PCEN
fig, ax = plt.subplots(figsize=(8.5, 1.4), dpi=300)
ax.axis('off')
eq1_text = (
    r'$\mathbf{PCEN\ Bioakustik:}\quad y[t, f] = \left( \frac{x[t, f]}{(\varepsilon + M[t, f])^\alpha} + \delta \right)^\gamma - \delta^\gamma$' + '\n' +
    r'$\mathbf{Penapis\ AGC:}\quad M[t, f] = (1 - s)\,M[t-1, f] + s\,x[t, f]$'
)
ax.text(0.5, 0.5, eq1_text, fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8fafc', edgecolor='#cbd5e0', lw=1))
plt.tight_layout()
fig.savefig(IMG_DIR / 'eq1_pcen.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# 2. Equation 2: Decoupled Consensus
fig, ax = plt.subplots(figsize=(8.5, 1.8), dpi=300)
ax.axis('off')
eq2_text = (
    r'$\mathbf{Probabilitas\ Konsensus:}\quad P_{\mathrm{consensus}}(c \mid x) = 0.5 \cdot P_{\mathrm{LGBM}}(c \mid x) + 0.5 \cdot P_{\mathrm{SVC}}(c \mid x)$' + '\n' +
    r'$\mathbf{Skor\ Keyakinan\ OSR:}\quad S_{\mathrm{consensus}}(x) = \max_{c \in \mathcal{C}} P_{\mathrm{consensus}}(c \mid x)$' + '\n' +
    r'$\mathbf{Fungsi\ Keputusan:}\quad \hat{y}(x) = \mathbf{Unknown}\quad \mathrm{jika}\ S_{\mathrm{consensus}}(x) < \tau;\quad \mathrm{lainnya}\ \operatorname{argmax}_{c} P_{\mathrm{LGBM}}(c \mid x)$'
)
ax.text(0.5, 0.5, eq2_text, fontsize=11, ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#f0fff4', edgecolor='#9ae6b4', lw=1))
plt.tight_layout()
fig.savefig(IMG_DIR / 'eq2_consensus.png', dpi=300, bbox_inches='tight')
plt.close(fig)

print('Equation images generated successfully!')
