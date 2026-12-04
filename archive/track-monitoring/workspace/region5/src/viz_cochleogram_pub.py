"""
Publication-Grade Cochlear Feature Visualization
================================================
Without raw .npy signals, generates feature-level "cochleograms":
  A. Channel envelope profiles: 24-channel envelope values for representative
     normal vs tamping windows (3-axis subplots)
  B. Per-channel discriminability: PR-AUC per ERB channel
  C. Frequency-channel importance map (config × channel heatmap)
  D. Envelope distribution shift: normal vs tamping per frequency band

Output: PDF figure to experiments/figures/
Runtime: ~10 min
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
import xgboost as xgb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import rcParams

warnings.filterwarnings('ignore')

# ── Publication style ──
rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
})

WS = Path("d:/RAILWAY/workspace/region5")
FIGURES_DIR = WS / "experiments/figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_envelope']
AXES = ['x', 'y', 'z']

print("=" * 60)
print("COCHLEAR FEATURE VISUALIZATION")
print("=" * 60)

# ── Load ──
print("\n[1/4] Loading data...", flush=True)
df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

# Labels
df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(df['_key'])
neg_set = set(df['_key']) - pos_set
k2i = {k:i for i,k in enumerate(df['_key'].values)}
pos_idx = np.array([k2i[k] for k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in neg_set], dtype=np.intp)

print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)}", flush=True)

# ── Channel envelope data ──
# Extract ch_envelope_z columns for coch_wide (best config)
# Actual column pattern: coch_wide_ch_envelope_z_env_mean0, _env_std0, _env_peak0
def get_env_cols(cfg, ax, stat='env_mean'):
    prefix = f'{cfg}_ch_envelope_{ax}_{stat}'
    cols = sorted([c for c in df.columns if c.startswith(prefix)],
                  key=lambda x: int(x.split(stat)[-1]) if stat in x else 0)
    return cols

# ── Panel A: Channel envelope profiles ──
print("\n[2/4] Panel A: Channel envelope profiles...", flush=True)

fig, axes = plt.subplots(3, 3, figsize=(10, 9))
fig.suptitle('Channel Envelope Profiles: Normal vs Tamping',
             fontweight='bold', y=0.98)

for axi, ax_name in enumerate(AXES):
    for ci, cfg in enumerate(CONFIGS):
        ax = axes[axi, ci]
        cols = get_env_cols(cfg, ax_name)
        if not cols:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center')
            continue

        X_env = StandardScaler().fit_transform(
            df[cols].values.astype(np.float32))

        # Mean profile for normal and tamping
        pos_mean = X_env[pos_idx].mean(axis=0)
        neg_mean = X_env[neg_idx].mean(axis=0)
        pos_std = X_env[pos_idx].std(axis=0)
        neg_std = X_env[neg_idx].std(axis=0)

        ch_nums = np.arange(1, len(cols)+1)
        ax.fill_between(ch_nums, neg_mean - neg_std, neg_mean + neg_std,
                         alpha=0.2, color='#2166ac', label='Normal')
        ax.fill_between(ch_nums, pos_mean - pos_std, pos_mean + pos_std,
                         alpha=0.2, color='#b2182b', label='Tamping')
        ax.plot(ch_nums, neg_mean, 'o-', color='#2166ac', ms=3, lw=1)
        ax.plot(ch_nums, pos_mean, 's-', color='#b2182b', ms=3, lw=1)

        # Mark max-difference channel
        diff = np.abs(pos_mean - neg_mean)
        max_ch = ch_nums[np.argmax(diff)]
        ax.axvline(max_ch, color='#4d4d4d', ls='--', lw=0.5, alpha=0.6)

        ax.set_title(f'{cfg} ({len(cols)}ch)', fontsize=8)
        if ci == 0:
            ax.set_ylabel(f'{ax_name}-axis\nNormalized Value', fontsize=8)
        if axi == 2:
            ax.set_xlabel('Channel #', fontsize=8)

# Single legend for whole figure
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=[0, 0.04, 1, 0.95])

fig.savefig(FIGURES_DIR / 'fig_a_channel_profiles.pdf')
plt.close(fig)
print("  Saved: fig_a_channel_profiles.pdf", flush=True)

# ── Panel B: Per-channel PR-AUC ──
print("\n[3/4] Panel B: Per-channel discriminability...", flush=True)

# Use coch_wide z-axis (best config) — env_mean stats
cols_wide_z = get_env_cols('coch_wide', 'z', 'env_mean')
X_wide_z = StandardScaler().fit_transform(
    df[cols_wide_z].values.astype(np.float32))
all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
X_all = X_wide_z[all_idx]
y = y_all

# Per-channel PR-AUC
channel_pr = {}
for i, col in enumerate(cols_wide_z):
    ch_num = int(col.split('env_mean')[-1])
    pr = average_precision_score(y, X_all[:, i])
    channel_pr[ch_num] = pr

# ERB center frequencies for coch_wide (24ch, 20-800 Hz)
import math
def erb_scale(f):
    return 21.4 * math.log10(4.37e-3 * f + 1)

def erb_to_freq(erb_val, f_min=20, f_max=800, n_ch=24):
    erb_min = erb_scale(f_min); erb_max = erb_scale(f_max)
    erb_step = (erb_max - erb_min) / (n_ch - 1)
    return 10**((erb_min + erb_step) / 21.4) / 4.37e-3 * 10**(1/4.37e-3)

freqs = []
for ch in range(24):
    erb_val = erb_scale(20) + (erb_scale(800) - erb_scale(20)) * ch / 23
    f = (10**(erb_val / 21.4) - 1) / 4.37e-3
    freqs.append(f)

fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7))

# PR-AUC bar chart
ch_nums = sorted(channel_pr.keys())
pr_vals = [channel_pr[c] for c in ch_nums]
colors = ['#b2182b' if v > np.median(pr_vals) else '#2166ac' for v in pr_vals]
bars = ax1.bar(range(len(ch_nums)), pr_vals, color=colors, edgecolor='white', lw=0.3)
ax1.set_xticks(range(len(ch_nums)))
ax1.set_xticklabels([f'ch{c}' for c in ch_nums], rotation=45, fontsize=7)
ax1.set_ylabel('PR-AUC')
ax1.set_title('Per-Channel Discriminability: coch_wide z-axis (24ch)', fontweight='bold')
ax1.axhline(y=np.median(pr_vals), color='#4d4d4d', ls='--', lw=0.5,
            label=f'Median={np.median(pr_vals):.3f}')
ax1.legend(fontsize=7)

# Annotate top channels
top3 = np.argsort(pr_vals)[-3:]
for i in top3:
    ax1.annotate(f'{pr_vals[i]:.3f}', (i, pr_vals[i]), textcoords='offset points',
                xytext=(0, 4), ha='center', fontsize=6, color='#b2182b')

# Physical resonance overlay
ax2.plot(freqs, pr_vals, 'o-', color='#2166ac', ms=4, lw=1.5)
ax2.set_xlabel('ERB Center Frequency (Hz)')
ax2.set_ylabel('Channel PR-AUC')
ax2.set_title('Channel Discriminability vs Frequency', fontweight='bold')
ax2.set_xscale('log')
ax2.xaxis.set_major_formatter(ticker.ScalarFormatter())

# Mark physical tamping resonance bands
for f_low, f_high, label in [(141, 202, 'Mode 1 shift'), (381, 419, 'Mode 2 shift'),
                                (25, 35, 'Tamping op')]:
    ax2.axvspan(f_low, f_high, alpha=0.12, color='#b2182b')
    ax2.annotate(label, (f_low, ax2.get_ylim()[1]*0.95), fontsize=6,
                color='#b2182b', rotation=90, va='top')

plt.tight_layout()
fig2.savefig(FIGURES_DIR / 'fig_b_channel_discriminability.pdf')
plt.close(fig2)
print("  Saved: fig_b_channel_discriminability.pdf", flush=True)

# ── Panel C: Channel-frequency importance map ──
print("\n[4/4] Panel C: Channel-frequency importance map...", flush=True)

# PR-AUC per (config, channel) for z-axis
fig3, axes3 = plt.subplots(1, 3, figsize=(10, 4))
fig3.suptitle('Channel-Frequency Importance Map (z-axis)', fontweight='bold')

for ci, cfg in enumerate(CONFIGS):
    ax = axes3[ci]
    cols = get_env_cols(cfg, 'z', 'env_mean')
    if not cols:
        continue
    X_c = StandardScaler().fit_transform(df[cols].values.astype(np.float32))[all_idx]
    pr_per_ch = [average_precision_score(y, X_c[:, i]) for i in range(X_c.shape[1])]
    nch = len(pr_per_ch)

    # ERB freqs for this config
    freqs_cfg = []
    for ch in range(nch):
        erb_v = erb_scale(20) + (erb_scale(800) - erb_scale(20)) * ch / max(nch-1, 1)
        f = (10**(erb_v / 21.4) - 1) / 4.37e-3
        freqs_cfg.append(f)

    im = ax.scatter(range(nch), freqs_cfg, c=pr_per_ch, cmap='RdBu_r',
                    s=100, edgecolors='white', linewidth=0.5, vmin=0.55, vmax=0.85)
    ax.set_title(f'{cfg} ({nch}ch)', fontsize=9)
    ax.set_xlabel('Channel #', fontsize=8)
    if ci == 0:
        ax.set_ylabel('Center Freq (Hz)', fontsize=8)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())

cbar = fig3.colorbar(im, ax=axes3, orientation='vertical', shrink=0.8, pad=0.02)
cbar.set_label('PR-AUC', fontsize=8)
plt.tight_layout()
fig3.savefig(FIGURES_DIR / 'fig_c_importance_map.pdf')
plt.close(fig3)
print("  Saved: fig_c_importance_map.pdf", flush=True)

print(f"\nAll figures saved to: {FIGURES_DIR}")
print("Done.", flush=True)
