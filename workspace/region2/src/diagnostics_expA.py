#!/usr/bin/env python3
"""
Exp A: Pass-vs-Fault Signal Diagnostics
────────────────────────────────────────
Quantifies pass_explained_variance vs fault effect size for each feature.
Diagnoses whether per-fault models are learning fault signatures or pass identity.

Outputs:
  experiments/diag/feature_pass_r2.csv
  experiments/diag/feature_label_d.csv
  experiments/diag/pass_covariates_corr.csv
  experiments/diag/pass_predict_rf.json
  experiments/diag/samples_by_pass.csv
  experiments/plots/pass_vs_label_scatter.png
  experiments/plots/pca_by_pass.png
  experiments/plots/pca_by_label.png
  experiments/plots/umap_by_pass.png
  experiments/plots/feature_heatmap_top50.png
  experiments/plots/pass_predict_confusion.png
  experiments/reports/diagnostics_manifest.json
  experiments/logs/diagnostics_run.log
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────
ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

# Output dirs
OUT_DIAG = EXP / "diag"
OUT_PLOT = EXP / "plots"
OUT_REPORT = EXP / "reports"
OUT_LOG = EXP / "logs"
for d in [OUT_DIAG, OUT_PLOT, OUT_REPORT, OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────
RANDOM_SEED = 42
MIN_WINDOWS_PER_PASS = 10
NUM_TOP_FEATURES_HEATMAP = 50
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
PCA_N_COMPONENTS = 10
RF_N_ESTIMATORS = 200
RF_CV_FOLDS = 5
FAULTS_TO_ANALYZE = ["frog_replacement", "point_replacement", "expansion_joint_replacement"]
TOP_PASSES_FOR_PLOT = 20

T0 = time.time()

# ── Logging ────────────────────────────────────────────
log_path = OUT_LOG / "diagnostics_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("DIAG")
log.info("=" * 60)
log.info("EXP A: Pass-vs-Fault Signal Diagnostics — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════════
# 1. LOAD & ALIGN DATA
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 1: Loading data...")

# 1a. Feature matrix
X_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)
log.info(f"  Feature matrix: {X_all.shape}")

# 1b. Metadata from parquet
df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
log.info(f"  Parquet: {len(df_pq)} rows, {df_pq['pass_id'].nunique()} passes")

# 1c. Manifest (for gps_points_in_window)
df_manifest = pd.read_csv(DATA / "manifest_windows_new40.csv")
df_manifest_250 = df_manifest[df_manifest['window_size'] == 250].copy()
df_manifest_250['center_rounded'] = df_manifest_250['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)

# Merge manifest → parquet on pass_id + center_rounded
df_pq = df_pq.merge(
    df_manifest_250[['pass_id', 'center_rounded', 'gps_points_in_window']],
    on=['pass_id', 'center_rounded'], how='left'
)
gps_null = df_pq['gps_points_in_window'].isna().sum()
log.info(f"  GPS merged: {gps_null} nulls (filling with 0)")
df_pq['gps_points_in_window'] = df_pq['gps_points_in_window'].fillna(0)

# 1d. Labels (strict90)
df_labels = pd.read_csv(EXP / "data/labels_strict90.csv")
df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)

df_pq = df_pq.merge(
    df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq['label'] = df_pq['label'].fillna(0).astype(int)
df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')
log.info(f"  Labels merged: {(df_pq['label']==1).sum()} positive windows")

# 1e. Derive date from pass_id
def pass_to_date(pid):
    parts = str(pid).split('_')
    if len(parts) >= 1:
        d = parts[0]
        if len(d) == 8:
            return datetime(int(d[:4]), int(d[4:6]), int(d[6:8]))
    return None

df_pq['date'] = df_pq['pass_id'].apply(pass_to_date)
df_pq['date_ordinal'] = df_pq['date'].apply(lambda d: d.toordinal() if d else np.nan)
log.info(f"  Date range: {df_pq['date'].min()} to {df_pq['date'].max()}")

# 1f. Filter small passes
pass_counts = df_pq['pass_id'].value_counts()
valid_passes = pass_counts[pass_counts >= MIN_WINDOWS_PER_PASS].index
mask_valid = df_pq['pass_id'].isin(valid_passes)
n_excluded = (~mask_valid).sum()
log.info(f"  Pass filter (≥{MIN_WINDOWS_PER_PASS} windows): "
         f"{len(valid_passes)}/{df_pq['pass_id'].nunique()} passes kept, {n_excluded} windows excluded")

excluded_passes = set(pass_counts[pass_counts < MIN_WINDOWS_PER_PASS].index)
if excluded_passes:
    log.info(f"  Excluded passes: {sorted(excluded_passes)}")

# Apply filter
X = X_all[mask_valid.values]
df = df_pq[mask_valid.values].reset_index(drop=True)
N, D = X.shape
log.info(f"  Final: {N} windows × {D} features, {df['pass_id'].nunique()} passes")

# 1g. Save samples_by_pass
samples_by_pass = df.groupby('pass_id').agg(
    n_windows=('window_id', 'count'),
    n_positive=('label', 'sum'),
    min_date=('date', 'min'),
    max_date=('date', 'max'),
    avg_gps_points=('gps_points_in_window', 'mean'),
    pos_faults=('maintenance_type', lambda x: ','.join(sorted(set(x[x != 'none']))) if (x != 'none').any() else ''),
).reset_index()
samples_by_pass.to_csv(OUT_DIAG / "samples_by_pass.csv", index=False)
log.info(f"  Saved: {OUT_DIAG / 'samples_by_pass.csv'}")

# 1h. Construct feature names
with open(DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json") as f:
    per_pass_stats = json.load(f)
first_pass = list(per_pass_stats.keys())[0]
stat_keys = sorted(per_pass_stats[first_pass].keys())

# Extract base feature names (60 block-level features)
base_features_set = set()
for k in stat_keys:
    if k.endswith('_mean'):
        base_features_set.add(k[:-5])
    elif k.endswith('_std'):
        base_features_set.add(k[:-4])
    else:
        base_features_set.add(k)
base_features = sorted(base_features_set)
log.info(f"  Base features: {len(base_features)} (expected 60)")

# Build 240 feature names: base_feature + _mean/_std/_max/_median
AGGREGATIONS = ['mean', 'std', 'max', 'median']
feature_names = []
for bf in base_features:
    for agg in AGGREGATIONS:
        feature_names.append(f"{bf}_{agg}")
assert len(feature_names) == D, f"Feature name count {len(feature_names)} != {D}"
log.info(f"  Feature names constructed: {len(feature_names)}")

# ═══════════════════════════════════════════════════════
# 2. PASS EXPLAINED VARIANCE (ANOVA Eta²)
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 2: Computing pass explained variance (ANOVA Eta²)...")

from scipy.stats import f_oneway

pass_ids_arr = df['pass_id'].values
unique_passes = np.unique(pass_ids_arr)
n_passes = len(unique_passes)

global_mean = X.mean(axis=0)
global_std = X.std(axis=0)
SST = np.sum((X - global_mean) ** 2, axis=0)  # Total sum of squares per feature

# Precompute per-pass sums
pass_groups = {p: X[pass_ids_arr == p] for p in unique_passes}

eta2_arr = np.zeros(D)
F_arr = np.zeros(D)
p_arr = np.zeros(D)

for j in range(D):
    SSB = 0.0
    groups_list = []
    for p in unique_passes:
        gp = pass_groups[p][:, j]
        n_p = len(gp)
        SSB += n_p * (gp.mean() - global_mean[j]) ** 2
        groups_list.append(gp)
    eta2_arr[j] = SSB / SST[j] if SST[j] > 0 else 0.0
    # ANOVA F-test
    try:
        F_stat, p_val = f_oneway(*groups_list)
        F_arr[j] = F_stat if not np.isnan(F_stat) else 0.0
        p_arr[j] = p_val if not np.isnan(p_val) else 1.0
    except Exception:
        F_arr[j] = 0.0
        p_arr[j] = 1.0

# Build DataFrame
df_pass_r2 = pd.DataFrame({
    'feature': feature_names,
    'eta2': eta2_arr,
    'F': F_arr,
    'p': p_arr,
    'global_mean': global_mean,
    'global_std': global_std,
})
df_pass_r2.sort_values('eta2', ascending=False, inplace=True)
df_pass_r2.to_csv(OUT_DIAG / "feature_pass_r2.csv", index=False)
log.info(f"  Saved: {OUT_DIAG / 'feature_pass_r2.csv'}")
log.info(f"  Eta² range: [{eta2_arr.min():.4f}, {eta2_arr.max():.4f}]")
log.info(f"  Features with eta² > 0.5: {(eta2_arr > 0.5).sum()}/{D}")
log.info(f"  Features with eta² > 0.3: {(eta2_arr > 0.3).sum()}/{D}")

# ═══════════════════════════════════════════════════════
# 3. LABEL EFFECT SIZE (Cohen's d) PER FAULT
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 3: Computing label effect size (Cohen's d)...")

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

all_d_rows = []

for fault_type in FAULTS_TO_ANALYZE:
    log.info(f"  Fault: {fault_type}")

    # Get windows for this fault
    pos_mask = (df['maintenance_type'] == fault_type).values
    neg_mask = (df['maintenance_type'] == 'none').values  # true negatives only

    n_pos = pos_mask.sum()
    n_neg = neg_mask.sum()

    if n_pos < 3:
        log.warning(f"    Too few positives ({n_pos}), skipping")
        continue

    X_pos = X[pos_mask]
    X_neg = X[neg_mask]

    mean_pos = X_pos.mean(axis=0)
    std_pos = X_pos.std(axis=0)
    mean_neg = X_neg.mean(axis=0)
    std_neg = X_neg.std(axis=0)

    # Pooled std with epsilon
    pooled_std = np.sqrt(
        ((n_pos - 1) * std_pos**2 + (n_neg - 1) * std_neg**2) / (n_pos + n_neg - 2)
    ) + 1e-12

    d_arr = (mean_pos - mean_neg) / pooled_std
    abs_d = np.abs(d_arr)

    # Mann-Whitney U per feature
    mw_p_arr = np.zeros(D)
    for j in range(D):
        try:
            _, p_val = mannwhitneyu(X_pos[:, j], X_neg[:, j], alternative='two-sided')
            mw_p_arr[j] = p_val
        except Exception:
            mw_p_arr[j] = 1.0

    # FDR correction (Benjamini-Hochberg)
    _, p_adj, _, _ = multipletests(mw_p_arr, method='fdr_bh')

    for j in range(D):
        all_d_rows.append({
            'feature': feature_names[j],
            'fault': fault_type,
            'd': d_arr[j],
            'abs_d': abs_d[j],
            'mw_p': mw_p_arr[j],
            'p_adj': p_adj[j],
            'mean_pos': mean_pos[j],
            'std_pos': std_pos[j],
            'mean_neg': mean_neg[j],
            'std_neg': std_neg[j],
            'n_pos': n_pos,
            'n_neg': n_neg,
        })

    # Per-fault summary
    sig_fdr = (p_adj < 0.05).sum()
    sig_uncorrected = (mw_p_arr < 0.05).sum()
    top5_idx = np.argsort(abs_d)[-5:][::-1]
    log.info(f"    n_pos={n_pos}, n_neg={n_neg}")
    log.info(f"    |d| range: [{abs_d.min():.4f}, {abs_d.max():.4f}]")
    log.info(f"    |d| > 0.5: {(abs_d > 0.5).sum()}/{D}")
    log.info(f"    FDR sig: {sig_fdr}, Uncorrected sig: {sig_uncorrected}")
    log.info(f"    Top 5 features by |d|:")
    for rank, idx in enumerate(top5_idx, 1):
        log.info(f"      {rank}. {feature_names[idx]}: d={d_arr[idx]:+.4f}, |d|={abs_d[idx]:.4f}, p_adj={p_adj[idx]:.4f}")

df_label_d = pd.DataFrame(all_d_rows)
df_label_d.to_csv(OUT_DIAG / "feature_label_d.csv", index=False)
log.info(f"  Saved: {OUT_DIAG / 'feature_label_d.csv'}")

# ═══════════════════════════════════════════════════════
# 4. SCATTER: pass_R2 vs |d| (per fault)
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 4: Scatter plot pass_R2 vs |d|...")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Build pass_R2 lookup
pass_r2_map = dict(zip(df_pass_r2['feature'], df_pass_r2['eta2']))

fig, axes = plt.subplots(1, len(FAULTS_TO_ANALYZE), figsize=(6 * len(FAULTS_TO_ANALYZE), 5.5))
if len(FAULTS_TO_ANALYZE) == 1:
    axes = [axes]

scatter_summary = {}

for idx, fault_type in enumerate(FAULTS_TO_ANALYZE):
    ax = axes[idx]
    ft_rows = df_label_d[df_label_d['fault'] == fault_type]

    if len(ft_rows) == 0:
        ax.text(0.5, 0.5, f'{fault_type}\n(insufficient data)', transform=ax.transAxes,
                ha='center', va='center', fontsize=12)
        continue

    x_vals = np.array([pass_r2_map.get(f, 0) for f in ft_rows['feature']])
    y_vals = ft_rows['abs_d'].values

    ax.scatter(x_vals, y_vals, alpha=0.3, s=8, c='steelblue', edgecolors='none')

    # Diagonal line: y = x
    lim_max = max(x_vals.max(), y_vals.max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], 'k--', alpha=0.3, linewidth=0.8)

    # Highlight top features
    top_n = 8
    top_by_d = ft_rows.nlargest(top_n, 'abs_d')
    top_by_r2 = df_pass_r2.nlargest(top_n, 'eta2')

    for _, row in top_by_d.iterrows():
        f_r2 = pass_r2_map.get(row['feature'], 0)
        ax.annotate(row['feature'].replace('_', '\n', 1),
                    (f_r2, row['abs_d']),
                    fontsize=5, alpha=0.8,
                    arrowprops=dict(arrowstyle='->', color='red', alpha=0.5, lw=0.5))

    # Fraction where pass dominates
    pass_dominates = (x_vals > y_vals).mean()
    label_dominates = (y_vals > x_vals).mean()

    ax.set_xlabel('Pass Eta² (explained variance)')
    ax.set_ylabel('|Cohen\'s d| (fault effect size)')
    ax.set_title(f'{fault_type}\nPass dominates: {pass_dominates:.0%}, Fault dominates: {label_dominates:.0%}',
                 fontsize=10)
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)

    scatter_summary[fault_type] = {
        'fraction_pass_dominates': float(pass_dominates),
        'fraction_label_dominates': float(label_dominates),
        'n_features_pass_r2_gt_abs_d': int((x_vals > y_vals).sum()),
        'n_features_abs_d_gt_pass_r2': int((y_vals > x_vals).sum()),
    }

fig.suptitle('Pass Identity vs Fault Signal per Feature', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOT / "pass_vs_label_scatter.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOT / 'pass_vs_label_scatter.png'}")
for ft, s in scatter_summary.items():
    log.info(f"  {ft}: pass_dominates={s['fraction_pass_dominates']:.1%}, "
             f"label_dominates={s['fraction_label_dominates']:.1%}")

# ═══════════════════════════════════════════════════════
# 5. PCA VISUALIZATION
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 5: PCA visualization...")

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Standardize (for visualization only!)
scaler_viz = StandardScaler()
X_scaled = scaler_viz.fit_transform(X)

pca = PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_scaled)
log.info(f"  PCA {PCA_N_COMPONENTS}D: explained variance = {pca.explained_variance_ratio_.sum():.3f}")
log.info(f"  PC1: {pca.explained_variance_ratio_[0]:.3f}, PC2: {pca.explained_variance_ratio_[1]:.3f}")

# Get top N most frequent passes for clear coloring
top_passes = df['pass_id'].value_counts().nlargest(TOP_PASSES_FOR_PLOT).index
df['pass_label'] = df['pass_id'].apply(lambda p: p if p in top_passes else 'other')

# Color map for passes
import matplotlib.cm as cm
pass_cmap = plt.cm.tab20 if TOP_PASSES_FOR_PLOT <= 20 else plt.cm.gist_rainbow

# ── PCA by pass ──
fig, ax = plt.subplots(figsize=(10, 7))
unique_pl = sorted(df['pass_label'].unique())
# Put 'other' last
if 'other' in unique_pl:
    unique_pl.remove('other')
    unique_pl.append('other')
colors = pass_cmap(np.linspace(0, 1, max(len(unique_pl), 1)))

for pi, pl in enumerate(unique_pl):
    mask = df['pass_label'] == pl
    alpha = 0.3 if pl == 'other' else 0.7
    s = 12 if pl == 'other' else 20
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=pl, alpha=alpha, s=s, c=[colors[pi]])

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax.set_title(f'PCA — Colored by Pass (top {TOP_PASSES_FOR_PLOT} + other)')
if len(unique_pl) <= 25:
    ax.legend(fontsize=6, loc='upper right', ncol=2, markerscale=0.7)
fig.tight_layout()
fig.savefig(OUT_PLOT / "pca_by_pass.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOT / 'pca_by_pass.png'}")

# ── PCA by label ──
fig, axes = plt.subplots(1, len(FAULTS_TO_ANALYZE) + 1, figsize=(5 * (len(FAULTS_TO_ANALYZE) + 1), 5))
# First subplot: all labels
ax = axes[0]
for lbl_val, lbl_name, color, marker in [
    (0, 'Negative', 'gray', 'o'),
    (1, 'frog_replacement', 'red', '^'),
    (2, 'point_replacement', 'blue', 's'),
    (3, 'expansion_joint', 'orange', 'D'),
    (4, 'rail_concrete', 'purple', 'v'),
]:
    if lbl_val == 0:
        mask = df['label'] == 0
    else:
        mask = df['maintenance_type'] == lbl_name
    if mask.sum() > 0:
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=lbl_name, alpha=0.6, s=15,
                   c=color, marker=marker, edgecolors='none')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax.set_title('All fault labels')
ax.legend(fontsize=6)

for idx, fault_type in enumerate(FAULTS_TO_ANALYZE):
    ax = axes[idx + 1]
    pos_mask = df['maintenance_type'] == fault_type
    neg_mask = df['maintenance_type'] == 'none'

    ax.scatter(X_pca[neg_mask, 0], X_pca[neg_mask, 1], alpha=0.15, s=8,
               c='gray', label='negative', edgecolors='none')
    ax.scatter(X_pca[pos_mask, 0], X_pca[pos_mask, 1], alpha=0.9, s=30,
               c='red', label='positive', edgecolors='black', linewidths=0.5)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title(f'{fault_type}\n(pos={pos_mask.sum()})')
    ax.legend(fontsize=7)

fig.suptitle('PCA — Feature Space by Fault Label', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOT / "pca_by_label.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOT / 'pca_by_label.png'}")

# ═══════════════════════════════════════════════════════
# 6. UMAP VISUALIZATION
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 6: UMAP visualization...")

try:
    import umap
    umap_n_neighbors = min(UMAP_N_NEIGHBORS, N - 1)
    umap_n_neighbors = max(2, umap_n_neighbors)
    reducer = umap.UMAP(
        n_neighbors=umap_n_neighbors,
        min_dist=UMAP_MIN_DIST,
        n_components=2,
        random_state=RANDOM_SEED,
        verbose=False,
    )
    X_umap = reducer.fit_transform(X_scaled)
    log.info(f"  UMAP fitted (n_neighbors={umap_n_neighbors})")

    fig, ax = plt.subplots(figsize=(10, 7))
    for pi, pl in enumerate(unique_pl):
        mask = df['pass_label'] == pl
        alpha = 0.3 if pl == 'other' else 0.7
        s = 12 if pl == 'other' else 20
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], label=pl, alpha=alpha, s=s, c=[colors[pi]])

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title(f'UMAP — Colored by Pass (n_neighbors={umap_n_neighbors})')
    if len(unique_pl) <= 25:
        ax.legend(fontsize=6, loc='upper right', ncol=2, markerscale=0.7)
    fig.tight_layout()
    fig.savefig(OUT_PLOT / "umap_by_pass.png", dpi=150)
    plt.close(fig)
    log.info(f"  Saved: {OUT_PLOT / 'umap_by_pass.png'}")

except ImportError:
    log.warning("  UMAP not installed — skipping UMAP plot. Install with: pip install umap-learn")
    # Create placeholder
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, 'UMAP not available\n(install umap-learn)', transform=ax.transAxes,
            ha='center', va='center', fontsize=14, color='gray')
    fig.savefig(OUT_PLOT / "umap_by_pass.png", dpi=150)
    plt.close(fig)

# ═══════════════════════════════════════════════════════
# 7. FEATURE HEATMAP (Top 50 features × passes)
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 7: Feature heatmap...")

# Select top K features by variance (across all windows)
feat_vars = X.var(axis=0)
top_k_idx = np.argsort(feat_vars)[-NUM_TOP_FEATURES_HEATMAP:][::-1]
top_k_names = [feature_names[i] for i in top_k_idx]

# Compute per-pass mean of each top feature
per_pass_means = {}
for p in unique_passes:
    pmask = pass_ids_arr == p
    per_pass_means[p] = X[pmask][:, top_k_idx].mean(axis=0)

# Build matrix: passes × features
heatmap_passes = sorted(unique_passes)
heatmap_matrix = np.array([per_pass_means[p] for p in heatmap_passes])

# Z-score per feature for visualization
feat_mean = heatmap_matrix.mean(axis=0)
feat_std = heatmap_matrix.std(axis=0) + 1e-12
heatmap_z = (heatmap_matrix - feat_mean) / feat_std

# Short labels for readability
def short_label(name):
    """Abbreviate feature name for plotting."""
    parts = name.split('_')
    if len(parts) >= 3:
        # e.g. 'x_psd_0-50Hz_mean' → 'x_psd_0-50\nHz_mean'
        return name[:25]
    return name[:25]

short_names = [short_label(n) for n in top_k_names]

fig, ax = plt.subplots(figsize=(max(16, NUM_TOP_FEATURES_HEATMAP * 0.28),
                                max(10, len(heatmap_passes) * 0.28)))
im = ax.imshow(heatmap_z, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3)

ax.set_xticks(range(NUM_TOP_FEATURES_HEATMAP))
ax.set_xticklabels(short_names, rotation=90, fontsize=5, ha='center')
ax.set_yticks(range(len(heatmap_passes)))
ax.set_yticklabels(heatmap_passes, fontsize=6)
ax.set_xlabel('Feature')
ax.set_ylabel('Pass')
ax.set_title(f'Top {NUM_TOP_FEATURES_HEATMAP} Features by Variance — Per-Pass Mean (Z-score)')

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Z-score')
fig.tight_layout()
fig.savefig(OUT_PLOT / "feature_heatmap_top50.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOT / 'feature_heatmap_top50.png'}")

# ═══════════════════════════════════════════════════════
# 8. CLASSIFIER: PREDICT PASS_ID FROM FEATURES
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 8: Pass prediction classifier...")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

y_pass = df['pass_id'].values

# Use StratifiedKFold on windows
skf = StratifiedKFold(n_splits=RF_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

cv_accuracies = []
cv_f1s = []
all_y_true = []
all_y_pred = []

for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y_pass)):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y_pass[train_idx], y_pass[test_idx]

    # Per-pass centering on train
    train_pass_ids = y_pass[train_idx]
    X_tr_ctr = X_tr.copy()
    for pid in np.unique(train_pass_ids):
        pm = train_pass_ids == pid
        if pm.sum() > 1:
            X_tr_ctr[pm] -= X_tr_ctr[pm].mean(axis=0, keepdims=True)

    # Apply to test using train means
    X_te_ctr = X_te.copy()
    test_pass_ids = y_te
    for pid in np.unique(test_pass_ids):
        pm_tr = train_pass_ids == pid
        if pm_tr.sum() > 0:
            train_mean = X_tr_ctr[pm_tr].mean(axis=0)
            pm_te = test_pass_ids == pid
            X_te_ctr[pm_te] -= train_mean

    scaler_fold = StandardScaler()
    X_tr_s = scaler_fold.fit_transform(X_tr_ctr)
    X_te_s = scaler_fold.transform(X_te_ctr)

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=None,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_tr_s, y_tr)
    y_pred = rf.predict(X_te_s)

    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average='macro')
    cv_accuracies.append(acc)
    cv_f1s.append(f1)
    all_y_true.extend(y_te)
    all_y_pred.extend(y_pred)
    log.info(f"  Fold {fold_idx+1}: accuracy={acc:.4f}, macro F1={f1:.4f}")

all_y_true = np.array(all_y_true)
all_y_pred = np.array(all_y_pred)

# Aggregate confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)
cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

pass_predict_results = {
    'method': 'RandomForest(n_estimators=200, StratifiedKFold=5)',
    'cv_accuracy_mean': float(np.mean(cv_accuracies)),
    'cv_accuracy_std': float(np.std(cv_accuracies)),
    'cv_accuracy_values': [float(v) for v in cv_accuracies],
    'cv_f1_macro_mean': float(np.mean(cv_f1s)),
    'cv_f1_macro_std': float(np.std(cv_f1s)),
    'n_passes': int(n_passes),
    'n_windows': int(N),
    'n_features': int(D),
    'pass_class_count': {str(p): int(c) for p, c in zip(*np.unique(all_y_true, return_counts=True))},
    'interpretation': '',
}

log.info(f"  CV Accuracy: {pass_predict_results['cv_accuracy_mean']:.4f} ± "
         f"{pass_predict_results['cv_accuracy_std']:.4f}")

if pass_predict_results['cv_accuracy_mean'] > 0.5:
    severity = 'HIGH' if pass_predict_results['cv_accuracy_mean'] > 0.8 else 'MODERATE'
    pass_predict_results['interpretation'] = (
        f"{severity}: Window features encode pass identity with "
        f"{pass_predict_results['cv_accuracy_mean']:.1%} accuracy. "
        f"Random chance would be 1/{n_passes} ≈ {1/n_passes:.1%}. "
        f"This confirms strong pass-specific signal in features."
    )
    log.warning(f"  ⚠ {pass_predict_results['interpretation']}")
else:
    pass_predict_results['interpretation'] = "LOW: Pass identity not strongly encoded in window features."

with open(OUT_DIAG / "pass_predict_rf.json", 'w') as f:
    json.dump(pass_predict_results, f, indent=2, default=str)
log.info(f"  Saved: {OUT_DIAG / 'pass_predict_rf.json'}")

# ── Confusion matrix plot ──
fig, ax = plt.subplots(figsize=(max(10, n_passes * 0.3), max(8, n_passes * 0.25)))
# Show only top 30 most-confused passes if too many
if n_passes > 30:
    # Select top passes by frequency
    pass_freq = pd.Series(all_y_true).value_counts().nlargest(30).index
    cm_subset = cm_normalized[:30, :30]
    pass_labels_subset = pass_freq.tolist()
else:
    cm_subset = cm_normalized
    pass_labels_subset = sorted(np.unique(all_y_true))

im = ax.imshow(cm_subset, aspect='auto', cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(len(pass_labels_subset)))
ax.set_xticklabels(pass_labels_subset, rotation=90, fontsize=4, ha='center')
ax.set_yticks(range(len(pass_labels_subset)))
ax.set_yticklabels(pass_labels_subset, fontsize=4)
ax.set_xlabel('Predicted Pass')
ax.set_ylabel('True Pass')
ax.set_title(f'RF Pass Prediction — Confusion Matrix\n'
             f'(Accuracy={pass_predict_results["cv_accuracy_mean"]:.3f}, Chance={1/n_passes:.3f})')
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Fraction')
fig.tight_layout()
fig.savefig(OUT_PLOT / "pass_predict_confusion.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOT / 'pass_predict_confusion.png'}")

# ═══════════════════════════════════════════════════════
# 9. FEATURE ↔ COVARIATES CORRELATION
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 9: Feature-covariate correlation...")

from scipy.stats import pearsonr, spearmanr

# Compute per-pass averages for features and covariates
per_pass_feat_means = np.zeros((n_passes, D))
per_pass_gps = np.zeros(n_passes)
per_pass_date = np.zeros(n_passes)
per_pass_center = np.zeros(n_passes)
per_pass_n_windows = np.zeros(n_passes)
pass_list = sorted(unique_passes)

for pi, p in enumerate(pass_list):
    pmask = pass_ids_arr == p
    per_pass_feat_means[pi] = X[pmask].mean(axis=0)
    per_pass_gps[pi] = df.loc[pmask, 'gps_points_in_window'].mean()
    per_pass_date[pi] = df.loc[pmask, 'date_ordinal'].mean()
    per_pass_center[pi] = df.loc[pmask, 'center_pos'].mean()
    per_pass_n_windows[pi] = pmask.sum()

# Compute correlation of each feature with each covariate
covariates = {
    'gps_points': per_pass_gps,
    'date_ordinal': per_pass_date,
    'center_pos_mean': per_pass_center,
    'n_windows': per_pass_n_windows,
}

corr_rows = []
for j in range(D):
    feat_vals = per_pass_feat_means[:, j]
    row = {'feature': feature_names[j]}
    for cov_name, cov_vals in covariates.items():
        # Pearson
        try:
            r_p, p_p = pearsonr(feat_vals, cov_vals)
        except Exception:
            r_p, p_p = np.nan, np.nan
        # Spearman
        try:
            r_s, p_s = spearmanr(feat_vals, cov_vals)
        except Exception:
            r_s, p_s = np.nan, np.nan
        row[f'{cov_name}_pearson_r'] = r_p if not np.isnan(r_p) else None
        row[f'{cov_name}_pearson_p'] = p_p if not np.isnan(p_p) else None
        row[f'{cov_name}_spearman_r'] = r_s if not np.isnan(r_s) else None
        row[f'{cov_name}_spearman_p'] = p_s if not np.isnan(p_s) else None
    corr_rows.append(row)

df_corr = pd.DataFrame(corr_rows)
df_corr.to_csv(OUT_DIAG / "pass_covariates_corr.csv", index=False)
log.info(f"  Saved: {OUT_DIAG / 'pass_covariates_corr.csv'}")

# Top correlated features summary
for cov_name in covariates:
    col = f'{cov_name}_pearson_r'
    valid = df_corr[col].dropna()
    if len(valid) > 0:
        top5 = valid.abs().nlargest(5)
        log.info(f"  {cov_name}: top |r| = {top5.values[0]:.3f} ({df_corr.iloc[top5.index[0]]['feature']})")

# ═══════════════════════════════════════════════════════
# 10. SUMMARY REPORT
# ═══════════════════════════════════════════════════════
log.info("=" * 50)
log.info("DIAGNOSTIC SUMMARY")
log.info("=" * 50)

# Compute key metrics
median_pass_r2 = np.median(eta2_arr)
median_abs_d_frog = np.median(np.abs(df_label_d[df_label_d['fault'] == 'frog_replacement']['d'].values)) \
    if 'frog_replacement' in df_label_d['fault'].values else np.nan
median_abs_d_point = np.median(np.abs(df_label_d[df_label_d['fault'] == 'point_replacement']['d'].values)) \
    if 'point_replacement' in df_label_d['fault'].values else np.nan
median_abs_d_exp = np.median(np.abs(df_label_d[df_label_d['fault'] == 'expansion_joint_replacement']['d'].values)) \
    if 'expansion_joint_replacement' in df_label_d['fault'].values else np.nan

log.info(f"  Median pass eta²: {median_pass_r2:.4f}")
log.info(f"  Median |d| frog_replacement: {median_abs_d_frog:.4f}")
log.info(f"  Median |d| point_replacement: {median_abs_d_point:.4f}")
log.info(f"  Median |d| expansion_joint: {median_abs_d_exp:.4f}")
log.info(f"  Pass prediction accuracy: {pass_predict_results['cv_accuracy_mean']:.4f} "
         f"(chance = {1/n_passes:.4f})")
log.info(f"  Features with eta² > 0.5: {(eta2_arr > 0.5).sum()}/{D}")

# Interpretation guide
if median_pass_r2 > 0.3:
    log.warning("  ⚠ HIGH pass influence: >50% features have pass explaining >30% variance")
if pass_predict_results['cv_accuracy_mean'] > 0.7:
    log.warning("  ⚠ CRITICAL: Pass identity can be predicted with >70% accuracy from features")
if not np.isnan(median_abs_d_frog) and median_pass_r2 > median_abs_d_frog:
    log.warning("  ⚠ Pass variance dominates fault signal — per-pass correction needed")

# ═══════════════════════════════════════════════════════
# 11. MANIFEST
# ═══════════════════════════════════════════════════════
elapsed = time.time() - T0
manifest = {
    'experiment': 'ExpA_PassFaultDiagnostics',
    'generated': datetime.now().isoformat(),
    'parameters': {
        'random_seed': RANDOM_SEED,
        'min_windows_per_pass': MIN_WINDOWS_PER_PASS,
        'num_top_features_heatmap': NUM_TOP_FEATURES_HEATMAP,
        'umap_n_neighbors': UMAP_N_NEIGHBORS,
        'umap_min_dist': UMAP_MIN_DIST,
        'pca_n_components': PCA_N_COMPONENTS,
        'rf_n_estimators': RF_N_ESTIMATORS,
        'rf_cv_folds': RF_CV_FOLDS,
        'faults_analyzed': FAULTS_TO_ANALYZE,
    },
    'input_files': {
        'features_summary_npz': str(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz"),
        'features_windows_parquet': str(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet"),
        'manifest': str(DATA / "manifest_windows_new40.csv"),
        'labels': str(EXP / "data/labels_strict90.csv"),
        'per_pass_stats': str(DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json"),
    },
    'data_summary': {
        'n_windows_total': int(N),
        'n_features': int(D),
        'n_passes_total': int(n_passes),
        'n_windows_excluded': int(n_excluded),
        'excluded_passes': sorted([str(p) for p in excluded_passes]),
        'date_range': [str(df['date'].min()), str(df['date'].max())],
    },
    'key_results': {
        'median_pass_eta2': float(median_pass_r2),
        'median_abs_d_frog_replacement': float(median_abs_d_frog) if not np.isnan(median_abs_d_frog) else None,
        'median_abs_d_point_replacement': float(median_abs_d_point) if not np.isnan(median_abs_d_point) else None,
        'median_abs_d_expansion_joint': float(median_abs_d_exp) if not np.isnan(median_abs_d_exp) else None,
        'pass_prediction_accuracy': float(pass_predict_results['cv_accuracy_mean']),
        'pass_prediction_chance': float(1 / n_passes),
        'scatter_summary': scatter_summary,
    },
    'runtime_seconds': float(elapsed),
    'output_files': {
        'feature_pass_r2': str(OUT_DIAG / "feature_pass_r2.csv"),
        'feature_label_d': str(OUT_DIAG / "feature_label_d.csv"),
        'pass_covariates_corr': str(OUT_DIAG / "pass_covariates_corr.csv"),
        'pass_predict_rf': str(OUT_DIAG / "pass_predict_rf.json"),
        'samples_by_pass': str(OUT_DIAG / "samples_by_pass.csv"),
        'pass_vs_label_scatter': str(OUT_PLOT / "pass_vs_label_scatter.png"),
        'pca_by_pass': str(OUT_PLOT / "pca_by_pass.png"),
        'pca_by_label': str(OUT_PLOT / "pca_by_label.png"),
        'umap_by_pass': str(OUT_PLOT / "umap_by_pass.png"),
        'feature_heatmap_top50': str(OUT_PLOT / "feature_heatmap_top50.png"),
        'pass_predict_confusion': str(OUT_PLOT / "pass_predict_confusion.png"),
    },
    'caveats': [
        "StandardScaler for PCA/UMAP fit on ALL windows — for visualization only, not for model training",
        "No GPS speed data available in processed features — used gps_points_in_window as proxy",
        "Date derived from pass_id string (YYYYMMDD format)",
    ],
}

with open(OUT_REPORT / "diagnostics_manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2, default=str)
log.info(f"  Saved: {OUT_REPORT / 'diagnostics_manifest.json'}")

log.info("─" * 50)
log.info(f"DONE in {elapsed:.1f}s ({elapsed/60:.1f} min)")
log.info(f"Log: {log_path}")
log.info("Key output files:")
for name, path in manifest['output_files'].items():
    log.info(f"  {name}: {path}")
