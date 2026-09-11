#!/usr/bin/env python3
"""
select_discriminative_faults.py
────────────────────────────────────────────────────────────
Fault-type screening: frequency × effect-size analysis
Compares strict60 vs strict90, builds per-fault subsets,
generates diagnostic visualizations and selection logs.

Inputs:
  - features_windows_250.parquet + feature_vectors_summary.npz
  - labels_strict60.csv + labels_strict90.csv
  - manifest_windows_new40.csv

Outputs:
  - experiments/data/selected_faults/selected_faults.json
  - experiments/data/selected_faults/per_fault_stats.csv
  - experiments/data/selected_faults/{fault}/positives/negatives/pairs.parquet
  - experiments/plots/fault_selection/*.png
  - experiments/reports/fault_selection_manifest.json
  - experiments/logs/fault_selection_run.log
"""

import json, logging, sys, os, warnings, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
# 0. PATHS & PARAMETERS
# ═══════════════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
DATA = ROOT / "data_processed"
EXP = ROOT / "experiments"

FEAT_PARQUET = DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet"
FEAT_NPZ = DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz"
FEAT_SEQ_NPZ = DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz"
LABELS_S60 = DATA / "labels_strict60.csv"
LABELS_S90 = EXP / "data/labels_strict90.csv"
MANIFEST = DATA / "manifest_windows_new40.csv"
PER_PASS_STATS = DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json"

OUT_DIR = EXP / "data/selected_faults"
PLOT_DIR = EXP / "plots/fault_selection"
REPORT_DIR = EXP / "reports"
LOG_DIR = EXP / "logs"

for d in [OUT_DIR, PLOT_DIR, REPORT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TOP_K = 5
MIN_FREQ = 3
EFFECT_THRESH = 0.5
N_NEG_PER_POS = 3
PAIR_RADIUS_BLOCKS = 5
FDR_ALPHA = 0.05
RANDOM_SEED = 42
PRIMARY_LABEL = "strict90"
MIN_WINDOWS_PER_FAULT = 10  # minimum positive windows to compute effect sizes

rng = np.random.RandomState(RANDOM_SEED)

# ═══════════════════════════════════════════════════════════
# 1. LOGGING
# ═══════════════════════════════════════════════════════════
log_path = LOG_DIR / "fault_selection_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)
log.info("=" * 70)
log.info("FAULT SELECTION ANALYSIS — started %s", datetime.now().isoformat())
log.info("=" * 70)

# ═══════════════════════════════════════════════════════════
# 2. FEATURE NAMES
# ═══════════════════════════════════════════════════════════
FEAT_PER_AXIS = [
    "mean", "std", "rms", "peak", "peak_to_peak", "energy",
    "skewness", "kurtosis", "zero_crossing_rate", "crest_factor",
    "psd_0-50Hz", "psd_50-200Hz", "psd_200-1000Hz", "psd_total",
    "dwt_level1_energy", "dwt_level2_energy", "dwt_level3_energy", "dwt_approx_energy",
    "envelope_rms", "envelope_peak",
]
AXES = ['x', 'y', 'z']
STATS = ['mean', 'std', 'max', 'median']
FEATURE_NAMES = []
for stat in STATS:
    for axis in AXES:
        for feat in FEAT_PER_AXIS:
            FEATURE_NAMES.append(f"{axis}_{feat}_{stat}")

STABLE_FEATURES = None
sf_path = EXP / "features/selected_feature_list.txt"
if sf_path.exists():
    with open(sf_path) as f:
        STABLE_FEATURES = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    log.info(f"Loaded {len(STABLE_FEATURES)} stable features from {sf_path}")

# ═══════════════════════════════════════════════════════════
# 3. LOAD & MERGE DATA
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Loading data...")

# Features
X = np.load(FEAT_NPZ)['vectors'].astype(np.float64)
try:
    X_seq = np.load(FEAT_SEQ_NPZ)['vectors'].astype(np.float64)
    log.info(f"  Summary features: {X.shape}, Sequence features: {X_seq.shape}")
except Exception:
    X_seq = None
    log.info(f"  Summary features: {X.shape}, Sequence features: not loaded")

df_pq = pd.read_parquet(FEAT_PARQUET)
log.info(f"  Parquet: {df_pq.shape[0]} rows, cols={list(df_pq.columns)}")

# Labels
s60 = pd.read_csv(LABELS_S60)
s90 = pd.read_csv(LABELS_S90)
log.info(f"  Labels strict60: {len(s60)}, strict90: {len(s90)}")

# Merge on pass_id + center_pos (window_id formats differ: feat_0250 vs w0250)
# Same merge logic as train_randomized_40.py
df_pq['center_rounded'] = df_pq['center_pos'].round(3)

# --- Merge strict60 ---
lbl60_250 = s60[s60['window_size'] == 250].copy()
lbl60_250['center_rounded'] = lbl60_250['center_pos'].round(3)
df_pq = df_pq.merge(
    lbl60_250[['pass_id', 'center_rounded', 'label', 'matched_event_id',
                'all_matched_events', 'maintenance_date', 'maintenance_type',
                'spatial_dist_m', 'time_diff_days']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq.rename(columns={
    'label': 'label_s60',
    'matched_event_id': 'event_s60',
    'maintenance_type': 'fault_type_s60',
    'maintenance_date': 'maintenance_date_s60',
    'spatial_dist_m': 'spatial_dist_s60',
    'time_diff_days': 'time_diff_s60',
}, inplace=True)

# --- Merge strict90 ---
lbl90_250 = s90[s90['window_size'] == 250].copy()
lbl90_250['center_rounded'] = lbl90_250['center_pos'].round(3)
df_pq = df_pq.merge(
    lbl90_250[['pass_id', 'center_rounded', 'label', 'matched_event_id',
                'maintenance_date', 'maintenance_type']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq.rename(columns={
    'label': 'label_s90',
    'matched_event_id': 'event_s90',
    'maintenance_type': 'fault_type_s90',
    'maintenance_date': 'maintenance_date_s90',
}, inplace=True)

# Fill NAs
for c in ['label_s60', 'label_s90']:
    df_pq[c] = df_pq[c].fillna(0).astype(int)
for c in ['event_s60', 'fault_type_s60', 'event_s90', 'fault_type_s90']:
    df_pq[c] = df_pq[c].fillna('none')

# Drop helper column
df_pq = df_pq.drop(columns=['center_rounded'])

df = df_pq.reset_index(drop=True)
log.info(f"  Merged dataframe: {len(df)} windows, {df['pass_id'].nunique()} passes")

# Identify which index positions are at 250m scale in the labels
# (already filtered by the parquet, which is 250m only)
log.info(f"  Positives s60: {df['label_s60'].sum()}, s90: {df['label_s90'].sum()}")
log.info(f"  Unique fault types s60: {sorted(df[df['label_s60']==1]['fault_type_s60'].unique())}")
log.info(f"  Unique fault types s90: {sorted(df[df['label_s90']==1]['fault_type_s90'].unique())}")

# ═══════════════════════════════════════════════════════════
# 4. PER-PASS CENTERING (for effect size computation)
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Per-pass centering for effect-size computation...")
X_centered = X.copy()
for pid in df['pass_id'].unique():
    mask = df['pass_id'] == pid
    if mask.sum() > 1:
        pass_mean = X[mask].mean(axis=0, keepdims=True)
        X_centered[mask] = X[mask] - pass_mean

# Standardize
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_std = scaler.fit_transform(X_centered)

# Verify shapes match
assert X_std.shape[0] == len(df), f"Mismatch: X={X_std.shape[0]}, df={len(df)}"

# ═══════════════════════════════════════════════════════════
# 5. FAULT FREQUENCY STATISTICS
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Computing fault frequency statistics...")

def build_fault_stats(df, label_col, event_col, fault_col):
    """Count events and windows per fault type."""
    pos = df[df[label_col] == 1]
    records = []
    for ft in sorted(pos[fault_col].unique()):
        sub = pos[pos[fault_col] == ft]
        events = sub[event_col].unique()
        passes = sub['pass_id'].unique()
        records.append({
            'fault_type': ft,
            'n_events': len(events),
            'n_windows': len(sub),
            'n_passes': len(passes),
            'events': ','.join(sorted(set(e for e in events if e != 'none'))),
            'passes': ','.join(sorted(passes)),
            'event_ids': sorted(set(e for e in events if e != 'none')),
        })
    return pd.DataFrame(records)

fs60 = build_fault_stats(df, 'label_s60', 'event_s60', 'fault_type_s60')
fs90 = build_fault_stats(df, 'label_s90', 'event_s90', 'fault_type_s90')

# Merge for comparison
freq = fs90.merge(fs60, on='fault_type', how='outer', suffixes=('_s90', '_s60'))
for c in freq.columns:
    if 'n_' in c:
        freq[c] = freq[c].fillna(0).astype(int)
for c in freq.columns:
    if c.startswith('events') or c.startswith('passes'):
        freq[c] = freq[c].fillna('')

freq.to_csv(OUT_DIR / "fault_counts.csv", index=False)
log.info(f"  Fault counts saved: {len(freq)} fault types")
log.info(f"\n{freq[['fault_type','n_events_s90','n_windows_s90','n_events_s60','n_windows_s60']].to_string()}")

# ═══════════════════════════════════════════════════════════
# 6. EFFECT SIZE COMPUTATION PER FAULT TYPE
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Computing per-fault effect sizes...")

def compute_effect_sizes(X, df, fault_type, label_col, fault_col, n_boot=200):
    """
    For a given fault_type, compare positive windows (that fault) vs
    negative windows (other passes without this fault).
    Computes Cohen's d, MWU p-value, KS statistic per feature.
    """
    pos_mask = (df[label_col] == 1) & (df[fault_col] == fault_type)
    n_pos = pos_mask.sum()

    # Negative: windows from passes that have NO windows of this fault type
    pos_passes = set(df.loc[pos_mask, 'pass_id'])
    neg_mask = (~df['pass_id'].isin(pos_passes)) & (df[label_col] == 0)
    # If not enough global negatives, use all negatives
    if neg_mask.sum() < max(n_pos, 50):
        neg_mask = (df[label_col] == 0)
    n_neg = neg_mask.sum()

    if n_pos < MIN_WINDOWS_PER_FAULT or n_neg < MIN_WINDOWS_PER_FAULT:
        return None, f"insufficient windows: pos={n_pos}, neg={n_neg}"

    Xpos = X[pos_mask.values]
    Xneg = X[neg_mask.values]

    n_feat = X.shape[1]
    results = {
        'cohens_d': np.zeros(n_feat),
        'median_diff': np.zeros(n_feat),
        'mwu_pval': np.zeros(n_feat),
        'mwu_u': np.zeros(n_feat),
        'ks_stat': np.zeros(n_feat),
        'kl_div': np.zeros(n_feat),
        'mean_pos': np.zeros(n_feat),
        'mean_neg': np.zeros(n_feat),
        'std_pos': np.zeros(n_feat),
        'std_neg': np.zeros(n_feat),
    }

    for j in range(n_feat):
        p = Xpos[:, j]
        n = Xneg[:, j]
        pooled_std = np.sqrt((np.var(p) + np.var(n)) / 2)
        if pooled_std > 1e-15:
            results['cohens_d'][j] = (np.mean(p) - np.mean(n)) / pooled_std
        else:
            results['cohens_d'][j] = 0.0
        results['median_diff'][j] = np.median(p) - np.median(n)
        results['mean_pos'][j] = np.mean(p)
        results['mean_neg'][j] = np.mean(n)
        results['std_pos'][j] = np.std(p)
        results['std_neg'][j] = np.std(n)
        try:
            u_stat, p_val = mannwhitneyu(p, n, alternative='two-sided')
            results['mwu_pval'][j] = p_val
            results['mwu_u'][j] = u_stat
        except Exception:
            results['mwu_pval'][j] = 1.0
            results['mwu_u'][j] = 0
        results['ks_stat'][j] = stats.ks_2samp(p, n).statistic

        # KL divergence via histogram
        try:
            bins = np.linspace(min(p.min(), n.min()), max(p.max(), n.max()), 30)
            hp, _ = np.histogram(p, bins=bins, density=True)
            hn, _ = np.histogram(n, bins=bins, density=True)
            hp = np.clip(hp + 1e-12, 1e-12, None)
            hn = np.clip(hn + 1e-12, 1e-12, None)
            hp /= hp.sum()
            hn /= hn.sum()
            kl = np.sum(hp * np.log(hp / hn))
            results['kl_div'][j] = min(kl, 10.0)  # cap
        except Exception:
            results['kl_div'][j] = 0.0

    # FDR correction
    _, pvals_corrected, _, _ = multipletests(results['mwu_pval'], alpha=FDR_ALPHA, method='fdr_bh')
    n_sig = (pvals_corrected < FDR_ALPHA).sum()

    # Bootstrap CI for median abs(d)
    boot_medians = []
    for _ in range(n_boot):
        idx = rng.choice(n_feat, size=n_feat, replace=True)
        boot_medians.append(np.median(np.abs(results['cohens_d'][idx])))
    ci_lo = np.percentile(boot_medians, 2.5)
    ci_hi = np.percentile(boot_medians, 97.5)

    summary = {
        'n_pos': n_pos, 'n_neg': n_neg,
        'n_pos_passes': len(pos_passes),
        'median_abs_d': float(np.median(np.abs(results['cohens_d']))),
        'mean_abs_d': float(np.mean(np.abs(results['cohens_d']))),
        'max_abs_d': float(np.max(np.abs(results['cohens_d']))),
        'n_sig_features_fdr': int(n_sig),
        'median_abs_d_boot_ci': [float(ci_lo), float(ci_hi)],
        'top_features': [],
    }

    # Top 20 by |d|
    order = np.argsort(-np.abs(results['cohens_d']))
    for rank, idx in enumerate(order[:20]):
        summary['top_features'].append({
            'rank': rank + 1,
            'feature': FEATURE_NAMES[idx],
            'cohens_d': float(results['cohens_d'][idx]),
            'pval_fdr': float(pvals_corrected[idx]),
            'mwu_pval': float(results['mwu_pval'][idx]),
        })

    return results, summary


# Compute for both strict60 and strict90
all_fault_stats = []
all_effect_details = {}

for label_set_name, label_col, fault_col in [
    ('strict90', 'label_s90', 'fault_type_s90'),
    ('strict60', 'label_s60', 'fault_type_s60'),
]:
    pos_df = df[df[label_col] == 1]
    fault_types = sorted(pos_df[fault_col].unique())
    log.info(f"  [{label_set_name}] {len(fault_types)} fault types: {fault_types}")

    for ft in fault_types:
        key = f"{ft}__{label_set_name}"
        detail, summary = compute_effect_sizes(X_std, df, ft, label_col, fault_col)
        all_effect_details[key] = {'detail': detail, 'summary': summary}
        if detail is not None and isinstance(summary, dict):
            summary['fault_type'] = ft
            summary['label_set'] = label_set_name
            all_fault_stats.append(summary)
            log.info(f"    {ft}: |d|_med={summary['median_abs_d']:.3f}, "
                     f"sig={summary['n_sig_features_fdr']}/{X.shape[1]}, "
                     f"pos={summary['n_pos']}w/{summary['n_pos_passes']}p")
        else:
            reason = summary if isinstance(summary, str) else 'n_windows<10'
            log.info(f"    {ft}: SKIPPED ({reason})")

stats_df = pd.DataFrame(all_fault_stats)
stats_df.to_csv(OUT_DIR / "per_fault_stats.csv", index=False)
log.info(f"  Per-fault stats saved: {len(stats_df)} entries")

# ═══════════════════════════════════════════════════════════
# 7. SELECT TOP DISCRIMINATIVE FAULTS
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Selecting top discriminative faults...")

# Use primary label set
primary_stats = stats_df[stats_df['label_set'] == PRIMARY_LABEL].copy()
if len(primary_stats) == 0:
    log.warning(f"No stats for {PRIMARY_LABEL}, falling back to strict60")
    primary_stats = stats_df[stats_df['label_set'] == 'strict60'].copy()
    PRIMARY_LABEL = 'strict60'

# Get frequency info
freq_lookup = {}
for _, row in freq.iterrows():
    ft = row['fault_type']
    freq_lookup[ft] = {
        'n_events_s90': row.get('n_events_s90', 0),
        'n_events_s60': row.get('n_events_s60', 0),
        'n_windows_s90': row.get('n_windows_s90', 0),
        'n_windows_s60': row.get('n_windows_s60', 0),
    }

for _, row in primary_stats.iterrows():
    ft = row['fault_type']
    freq_info = freq_lookup.get(ft, {})
    primary_stats.loc[_, 'n_events'] = freq_info.get(f'n_events_{PRIMARY_LABEL}', 0)

# Apply selection criteria
strong = primary_stats[
    (primary_stats['median_abs_d'] >= EFFECT_THRESH) &
    (primary_stats['n_sig_features_fdr'] >= 10) &
    (primary_stats['n_events'] >= MIN_FREQ)
].copy()

log.info(f"  Strongly discriminative (|d|≥{EFFECT_THRESH}, sig≥10, freq≥{MIN_FREQ}): {len(strong)}")
if len(strong) == 0:
    log.info("  Relaxing criteria...")
    # Relax: lower |d| threshold
    for relaxed_thresh in [0.4, 0.3, 0.2]:
        strong = primary_stats[
            (primary_stats['median_abs_d'] >= relaxed_thresh) &
            (primary_stats['n_events'] >= 2)
        ].copy()
        if len(strong) > 0:
            log.info(f"  Found {len(strong)} at relaxed |d|≥{relaxed_thresh}")
            break

if len(strong) == 0:
    # Just take top by median_abs_d
    strong = primary_stats.nlargest(min(TOP_K, len(primary_stats)), 'median_abs_d')
    log.info(f"  Taking top {len(strong)} by |d|")

# Sort: by median_abs_d desc
strong = strong.sort_values('median_abs_d', ascending=False)

selected_faults = []
for _, row in strong.iterrows():
    ft = row['fault_type']
    freq_info = freq_lookup.get(ft, {})
    # Get corresponding strict60/90 stats
    s90_stat = stats_df[(stats_df['fault_type']==ft) & (stats_df['label_set']=='strict90')]
    s60_stat = stats_df[(stats_df['fault_type']==ft) & (stats_df['label_set']=='strict60')]

    entry = {
        'fault_type': ft,
        'n_events_s90': int(freq_info.get('n_events_s90', 0)),
        'n_events_s60': int(freq_info.get('n_events_s60', 0)),
        'n_windows_s90': int(freq_info.get('n_windows_s90', 0)),
        'n_windows_s60': int(freq_info.get('n_windows_s60', 0)),
        'median_abs_d_s90': float(s90_stat['median_abs_d'].values[0]) if len(s90_stat) > 0 else None,
        'median_abs_d_s60': float(s60_stat['median_abs_d'].values[0]) if len(s60_stat) > 0 else None,
        'n_sig_s90': int(s90_stat['n_sig_features_fdr'].values[0]) if len(s90_stat) > 0 else 0,
        'n_sig_s60': int(s60_stat['n_sig_features_fdr'].values[0]) if len(s60_stat) > 0 else 0,
        'top_features_s90': s90_stat['top_features'].values[0] if len(s90_stat) > 0 else [],
        'top_features_s60': s60_stat['top_features'].values[0] if len(s60_stat) > 0 else [],
        'selection_rank': int(_) - int(strong.index[0]) + 1,
    }
    selected_faults.append(entry)

log.info(f"  Selected {len(selected_faults)} faults:")
for sf in selected_faults:
    log.info(f"    {sf['fault_type']}: |d|_s90={sf['median_abs_d_s90']}, "
             f"|d|_s60={sf['median_abs_d_s60']}, "
             f"events_s90={sf['n_events_s90']}, events_s60={sf['n_events_s60']}")

# Save selection
with open(OUT_DIR / "selected_faults.json", 'w') as f:
    json.dump({
        'generated': datetime.now().isoformat(),
        'parameters': {
            'top_k': TOP_K,
            'min_freq': MIN_FREQ,
            'effect_thresh': EFFECT_THRESH,
            'n_neg_per_pos': N_NEG_PER_POS,
            'fdr_alpha': FDR_ALPHA,
            'random_seed': RANDOM_SEED,
            'primary_label_set': PRIMARY_LABEL,
            'n_features': X.shape[1],
            'n_windows_total': len(df),
        },
        'selected_faults': selected_faults,
    }, f, indent=2, default=str)
log.info(f"  Saved: {OUT_DIR / 'selected_faults.json'}")

# ═══════════════════════════════════════════════════════════
# 8. BUILD PER-FAULT SUBSETS
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Building per-fault positive/negative/pair subsets...")

for sf in selected_faults:
    ft = sf['fault_type']
    ft_safe = ft.replace(' ', '_').replace('/', '_')
    ft_dir = OUT_DIR / ft_safe
    ft_dir.mkdir(parents=True, exist_ok=True)

    # For each label set (strict90, strict60)
    for ls_name, label_col, fault_col in [
        ('strict90', 'label_s90', 'fault_type_s90'),
        ('strict60', 'label_s60', 'fault_type_s60'),
    ]:
        # Positives
        pos_mask = (df[label_col] == 1) & (df[fault_col] == ft)
        pos_df = df[pos_mask].copy()
        pos_feat = X_std[pos_mask.values]

        if len(pos_df) == 0:
            log.info(f"  [{ft}] {ls_name}: 0 positive windows, skipping")
            continue

        # Negatives: from passes without this fault
        pos_passes = set(pos_df['pass_id'])
        neg_mask = (~df['pass_id'].isin(pos_passes)) & (df[label_col] == 0)

        # Sample n_neg_per_pos negatives per positive
        neg_indices = np.where(neg_mask.values)[0]
        n_needed = min(len(pos_df) * N_NEG_PER_POS, len(neg_indices))
        if n_needed < len(pos_df):
            # If not enough global negatives, supplement with same-pass far windows
            n_needed = len(pos_df) * N_NEG_PER_POS
            neg_indices_all = np.where(df['label_s90'] == 0)[0]  # all negatives
            if len(neg_indices_all) >= n_needed:
                neg_indices = rng.choice(neg_indices_all, size=n_needed, replace=False)
            else:
                neg_indices = rng.choice(neg_indices_all, size=n_needed, replace=True)

        chosen_neg = rng.choice(neg_indices, size=n_needed, replace=False)

        neg_df = df.iloc[chosen_neg].copy()
        neg_feat = X_std[chosen_neg]

        # Save positives
        save_cols = ['window_id', 'pass_id', 'start_pos', 'end_pos', 'center_pos', 'n_blocks']
        pos_save = pos_df[save_cols].copy()
        pos_save['fault_type'] = ft
        pos_save['label_set'] = ls_name
        pos_save.to_parquet(ft_dir / f"positives_{ls_name}.parquet", index=False)
        np.savez_compressed(ft_dir / f"positives_features_{ls_name}.npz", vectors=pos_feat)

        # Save negatives
        neg_save = neg_df[save_cols].copy()
        neg_save['fault_type'] = ft
        neg_save['label_set'] = ls_name
        neg_save.to_parquet(ft_dir / f"negatives_{ls_name}.parquet", index=False)
        np.savez_compressed(ft_dir / f"negatives_features_{ls_name}.npz", vectors=neg_feat)

        # Before/after pairs
        pair_records = []
        # Get event IDs for this fault from the frequency stats
        freq_row = freq[freq['fault_type'] == ft]
        event_ids_str = ''
        col_name = f'events_{ls_name}' if f'events_{ls_name}' in freq.columns else f'event_ids_{ls_name}'
        if col_name in freq.columns and len(freq_row) > 0:
            event_ids_str = str(freq_row.iloc[0][col_name])
        elif len(freq_row) > 0:
            # Try to find event IDs from the data directly
            suffix = fault_col.split('_type_')[1] if '_type_' in fault_col else fault_col.rsplit('_', 1)[1]
            event_col = 'event_' + suffix
            pos_wins = df[(df[label_col] == 1) & (df[fault_col] == ft)]
            event_ids_str = ','.join(sorted(set(e for e in pos_wins[event_col] if e != 'none')))

        for event_id in event_ids_str.split(','):
            if not event_id or event_id == 'none':
                continue
            suffix = fault_col.split('_type_')[1] if '_type_' in fault_col else fault_col.rsplit('_', 1)[1]
            event_col = 'event_' + suffix
            event_windows = df[(df[event_col] == event_id) & (df[fault_col] == ft)]
            # Group by pass
            for pid in event_windows['pass_id'].unique():
                pass_wins = event_windows[event_windows['pass_id'] == pid].sort_values('center_pos')
                if len(pass_wins) == 0:
                    continue
                event_center = pass_wins['center_pos'].median()
                # Find all windows in this pass
                pass_all = df[df['pass_id'] == pid].sort_values('center_pos')
                # Before: windows before event_center
                before = pass_all[pass_all['center_pos'] < event_center].tail(PAIR_RADIUS_BLOCKS)
                after = pass_all[pass_all['center_pos'] > event_center].head(PAIR_RADIUS_BLOCKS)
                for _, bw in before.iterrows():
                    pair_records.append({
                        'event_id': event_id, 'pass_id': pid,
                        'pair_type': 'before', 'window_id': bw['window_id'],
                        'center_pos': bw['center_pos'],
                        'offset_m': bw['center_pos'] - event_center,
                        'label_set': ls_name,
                    })
                for _, aw in after.iterrows():
                    pair_records.append({
                        'event_id': event_id, 'pass_id': pid,
                        'pair_type': 'after', 'window_id': aw['window_id'],
                        'center_pos': aw['center_pos'],
                        'offset_m': aw['center_pos'] - event_center,
                        'label_set': ls_name,
                    })

        if pair_records:
            pair_df = pd.DataFrame(pair_records)
            pair_df.to_parquet(ft_dir / f"pairs_{ls_name}.parquet", index=False)
            log.info(f"  [{ft}] {ls_name}: {len(pos_df)} pos, {len(neg_df)} neg, {len(pair_df)} paired windows")
        else:
            log.info(f"  [{ft}] {ls_name}: {len(pos_df)} pos, {len(neg_df)} neg, 0 paired windows")

# ═══════════════════════════════════════════════════════════
# 9. DIAGNOSTIC VISUALIZATIONS
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Generating visualizations...")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 9,
})

# 9a. Per-fault barplot: top 20 features by |d|
for sf in selected_faults:
    ft = sf['fault_type']
    ft_safe = ft.replace(' ', '_').replace('/', '_')

    for ls_name in ['strict90', 'strict60']:
        key = f"{ft}__{ls_name}"
        if key not in all_effect_details or all_effect_details[key]['detail'] is None:
            continue

        detail = all_effect_details[key]['detail']
        summ = all_effect_details[key]['summary']
        top_idx = np.argsort(-np.abs(detail['cohens_d']))[:20]

        fig, ax = plt.subplots(figsize=(10, 6))
        names = [FEATURE_NAMES[i] for i in top_idx][::-1]
        values = [detail['cohens_d'][i] for i in top_idx][::-1]
        abs_vals = [abs(v) for v in values]
        colors = ['#d62728' if v > 0 else '#1f77b4' for v in values]

        ax.barh(range(len(names)), values, color=colors, alpha=0.85, edgecolor='#333', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("Cohen's d (positive → fault-like, negative → baseline-like)")
        n_p = summ['n_pos'] if summ else '?'
        n_n = summ['n_neg'] if summ else '?'
        ax.set_title(f"{ft} — Top 20 Features by |Cohen's d| ({ls_name})\n"
                     f"median|d|={np.median(abs_vals):.3f}, pos={n_p}w, neg={n_n}w")
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"feature_effect_barplot_{ft_safe}_{ls_name}.png")
        plt.close(fig)

log.info("  Per-fault barplots done")

# 9b. Per-fault boxplots: top 6 features
for sf in selected_faults[:3]:  # top 3 only
    ft = sf['fault_type']
    ft_safe = ft.replace(' ', '_').replace('/', '_')
    ls_name = PRIMARY_LABEL
    lbl_suffix = 's90' if ls_name == 'strict90' else 's60'
    label_col_bp = f'label_{lbl_suffix}'
    fault_col_bp = f'fault_type_{lbl_suffix}'
    key = f"{ft}__{ls_name}"
    if key not in all_effect_details or all_effect_details[key]['detail'] is None:
        continue

    detail = all_effect_details[key]['detail']
    top6_idx = np.argsort(-np.abs(detail['cohens_d']))[:6]

    pos_mask = (df[label_col_bp] == 1) & (df[fault_col_bp] == ft)
    pos_passes = set(df.loc[pos_mask, 'pass_id'])
    neg_mask = (~df['pass_id'].isin(pos_passes)) & (df[label_col_bp] == 0)
    Xpos = X_std[pos_mask.values]
    Xneg = X_std[neg_mask.values]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for j, (ax, feat_idx) in enumerate(zip(axes.flat, top6_idx)):
        data_pos = Xpos[:, feat_idx]
        data_neg = Xneg[:, feat_idx]
        bp = ax.boxplot([data_neg, data_pos], labels=['Negative', 'Positive'],
                         patch_artist=True, widths=0.5)
        bp['boxes'][0].set_facecolor('#1f77b4')
        bp['boxes'][1].set_facecolor('#d62728')
        ax.set_title(f"{FEATURE_NAMES[feat_idx]}\n|d|={detail['cohens_d'][feat_idx]:.3f}", fontsize=8)
        ax.set_ylabel('Standardized value')
    fig.suptitle(f"{ft} — Top 6 Discriminative Features ({ls_name})", fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"boxplots_top_features_{ft_safe}_{ls_name}.png")
    plt.close(fig)

log.info("  Per-fault boxplots done")

# 9c. Cross-dataset comparison: counts barplot
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(selected_faults))
width = 0.35
names = [sf['fault_type'][:30] for sf in selected_faults]
s90_counts = [sf['n_windows_s90'] for sf in selected_faults]
s60_counts = [sf['n_windows_s60'] for sf in selected_faults]
ax.bar(x - width/2, s90_counts, width, label='strict90', color='#ff7f0e', alpha=0.85)
ax.bar(x + width/2, s60_counts, width, label='strict60', color='#1f77b4', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha='right', fontsize=8)
ax.set_ylabel('Positive Windows')
ax.set_title('Positive Window Counts: strict60 vs strict90')
ax.legend()
fig.tight_layout()
fig.savefig(PLOT_DIR / "barplot_counts_strict60_vs_90.png")
plt.close(fig)

# 9d. Effect size comparison scatter
fig, ax = plt.subplots(figsize=(8, 8))
for sf in selected_faults:
    d60 = sf.get('median_abs_d_s60')
    d90 = sf.get('median_abs_d_s90')
    if d60 is not None and d90 is not None:
        ax.scatter(d60, d90, s=sf['n_windows_s90'], alpha=0.7,
                   label=f"{sf['fault_type']} ({sf['n_events_s90']} ev)")
        ax.annotate(sf['fault_type'][:25], (d60, d90), fontsize=7,
                    textcoords="offset points", xytext=(5, 5))
max_val = max(
    max([sf.get('median_abs_d_s60', 0) or 0 for sf in selected_faults]),
    max([sf.get('median_abs_d_s90', 0) or 0 for sf in selected_faults]),
) * 1.2
ax.plot([0, max_val], [0, max_val], '--', color='gray', alpha=0.5, label='y=x')
ax.set_xlabel('Median |d| strict60')
ax.set_ylabel('Median |d| strict90')
ax.set_title('Effect Size Comparison: strict60 vs strict90')
ax.legend(fontsize=7, loc='lower right')
fig.tight_layout()
fig.savefig(PLOT_DIR / "effectsize_comparison_scatter.png")
plt.close(fig)

log.info("  Cross-dataset comparison plots done")

# 9e. PCA/UMAP for top fault (if selected)
if len(selected_faults) > 0:
    try:
        from sklearn.decomposition import PCA
        sf = selected_faults[0]
        ft = sf['fault_type']
        ls_name = PRIMARY_LABEL
        key = f"{ft}__{ls_name}"
        lbl_suffix = 's90' if ls_name == 'strict90' else 's60'  # column suffix
        label_col_pca = f'label_{lbl_suffix}'
        fault_col_pca = f'fault_type_{lbl_suffix}'
        if key in all_effect_details and all_effect_details[key]['detail'] is not None:
            detail = all_effect_details[key]['detail']
            pos_mask = (df[label_col_pca] == 1) & (df[fault_col_pca] == ft)
            pos_passes_set = set(df.loc[pos_mask, 'pass_id'])
            neg_mask = (~df['pass_id'].isin(pos_passes_set)) & (df[label_col_pca] == 0)

            # Use top 42 stable features if available, else top 40 by |d|
            top_idx = np.argsort(-np.abs(detail['cohens_d']))[:42]
            X_sub = np.vstack([X_std[pos_mask.values][:, top_idx],
                               X_std[neg_mask.values][:, top_idx]])
            labels_sub = np.array([1]*pos_mask.sum() + [0]*neg_mask.sum())

            pca = PCA(n_components=2, random_state=RANDOM_SEED)
            X_pca = pca.fit_transform(X_sub)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            ax1.scatter(X_pca[labels_sub==0, 0], X_pca[labels_sub==0, 1],
                       c='#1f77b4', alpha=0.4, s=15, label='Negative')
            ax1.scatter(X_pca[labels_sub==1, 0], X_pca[labels_sub==1, 1],
                       c='#d62728', alpha=0.8, s=30, label='Positive', edgecolors='#333', linewidth=0.5)
            ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
            ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
            ax1.set_title(f'{ft} — PCA (Top 42 Features, {ls_name})')
            ax1.legend()

            # Try UMAP
            try:
                import umap
                reducer = umap.UMAP(random_state=RANDOM_SEED, n_jobs=1)
                X_umap = reducer.fit_transform(X_sub)
                ax2.scatter(X_umap[labels_sub==0, 0], X_umap[labels_sub==0, 1],
                           c='#1f77b4', alpha=0.4, s=15, label='Negative')
                ax2.scatter(X_umap[labels_sub==1, 0], X_umap[labels_sub==1, 1],
                           c='#d62728', alpha=0.8, s=30, label='Positive', edgecolors='#333', linewidth=0.5)
                ax2.set_title(f'{ft} — UMAP (Top 42 Features, {ls_name})')
                ax2.legend()
            except ImportError:
                ax2.text(0.5, 0.5, 'UMAP not available', ha='center', va='center', transform=ax2.transAxes)
                ax2.set_title('UMAP (unavailable)')

            fig.tight_layout()
            fig.savefig(PLOT_DIR / f"pca_umap_{ft.replace(' ','_').replace('/','_')}_{ls_name}.png")
            plt.close(fig)
            log.info("  PCA/UMAP plot done")
    except Exception as e:
        log.warning(f"  PCA/UMAP failed: {e}")

# ═══════════════════════════════════════════════════════════
# 10. FEATURE OVERLAP ANALYSIS (strict60 vs strict90)
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Feature overlap analysis: strict60 vs strict90 top features...")
overlap_data = []
for sf in selected_faults:
    ft = sf['fault_type']
    top_s90 = sf.get('top_features_s90', [])
    top_s60 = sf.get('top_features_s60', [])
    if isinstance(top_s90, list) and isinstance(top_s60, list):
        f90_names = set(f['feature'] for f in top_s90[:20])
        f60_names = set(f['feature'] for f in top_s60[:20])
        overlap = f90_names & f60_names
        overlap_data.append({
            'fault_type': ft,
            'n_top20_s90': len(top_s90),
            'n_top20_s60': len(top_s60),
            'overlap_count': len(overlap),
            'jaccard': len(overlap) / max(len(f90_names | f60_names), 1),
            'shared_features': ','.join(sorted(overlap)[:10]),
        })

if overlap_data:
    pd.DataFrame(overlap_data).to_csv(OUT_DIR / "feature_overlap_s60_vs_s90.csv", index=False)
    log.info(f"  Saved feature overlap: Jaccard mean={np.mean([d['jaccard'] for d in overlap_data]):.3f}")

# ═══════════════════════════════════════════════════════════
# 11. STABLE FEATURES SANITY CHECK
# ═══════════════════════════════════════════════════════════
if STABLE_FEATURES and len(selected_faults) > 0:
    log.info("─" * 50)
    log.info("Stable features sanity check...")
    sf = selected_faults[0]
    key = f"{sf['fault_type']}__{PRIMARY_LABEL}"
    if key in all_effect_details and all_effect_details[key]['detail'] is not None:
        detail = all_effect_details[key]['detail']
        stable_indices = [FEATURE_NAMES.index(f) for f in STABLE_FEATURES if f in FEATURE_NAMES]
        if stable_indices:
            stable_d = np.abs(detail['cohens_d'][stable_indices])
            all_d = np.abs(detail['cohens_d'])
            log.info(f"  {len(stable_indices)} stable features: median|d|={np.median(stable_d):.4f}")
            log.info(f"  All {len(FEATURE_NAMES)} features: median|d|={np.median(all_d):.4f}")
            log.info(f"  Stable features are {np.median(stable_d)/max(np.median(all_d),1e-10):.1f}x more discriminative")

# ═══════════════════════════════════════════════════════════
# 12. SAVE REPRODUCIBILITY MANIFEST
# ═══════════════════════════════════════════════════════════
log.info("─" * 50)
log.info("Saving reproducibility manifest...")

# Compute file hashes
def file_hash(path):
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]

manifest = {
    'generated': datetime.now().isoformat(),
    'script': 'select_discriminative_faults.py',
    'inputs': {
        'features_parquet': str(FEAT_PARQUET),
        'features_npz': str(FEAT_NPZ),
        'features_seq_npz': str(FEAT_SEQ_NPZ) if X_seq is not None else None,
        'labels_s60': str(LABELS_S60),
        'labels_s90': str(LABELS_S90),
        'manifest': str(MANIFEST),
    },
    'input_hashes': {
        'features_npz': file_hash(FEAT_NPZ),
        'labels_s60': file_hash(LABELS_S60),
        'labels_s90': file_hash(LABELS_S90),
    },
    'parameters': {
        'top_k': TOP_K,
        'min_freq': MIN_FREQ,
        'effect_thresh': EFFECT_THRESH,
        'n_neg_per_pos': N_NEG_PER_POS,
        'fdr_alpha': FDR_ALPHA,
        'random_seed': RANDOM_SEED,
        'primary_label': PRIMARY_LABEL,
    },
    'results': {
        'n_selected_faults': len(selected_faults),
        'selected_fault_types': [sf['fault_type'] for sf in selected_faults],
    },
    'output_files': {
        'selected_faults_json': str(OUT_DIR / "selected_faults.json"),
        'per_fault_stats_csv': str(OUT_DIR / "per_fault_stats.csv"),
        'fault_counts_csv': str(OUT_DIR / "fault_counts.csv"),
        'plots': [str(PLOT_DIR / f) for f in sorted(os.listdir(str(PLOT_DIR)))],
    },
}

with open(REPORT_DIR / "fault_selection_manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2, default=str)

log.info(f"  Manifest saved: {REPORT_DIR / 'fault_selection_manifest.json'}")

# ═══════════════════════════════════════════════════════════
# 13. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════
log.info("=" * 70)
log.info("FAULT SELECTION COMPLETE")
log.info(f"  Selected faults: {len(selected_faults)}")
for sf in selected_faults:
    log.info(f"    {sf['selection_rank']}. {sf['fault_type']}: "
             f"|d|_s90={sf['median_abs_d_s90']:.3f}, "
             f"events_s90={sf['n_events_s90']}, "
             f"windows_s90={sf['n_windows_s90']}")
log.info(f"  Output dir: {OUT_DIR}")
log.info(f"  Plot dir: {PLOT_DIR}")
log.info(f"  Log: {log_path}")
log.info("=" * 70)

print("\nDONE. Key outputs:")
print(f"  {OUT_DIR / 'selected_faults.json'}")
print(f"  {OUT_DIR / 'per_fault_stats.csv'}")
print(f"  {OUT_DIR / 'fault_counts.csv'}")
print(f"  {PLOT_DIR}/")
print(f"  {REPORT_DIR / 'fault_selection_manifest.json'}")
print(f"  {log_path}")
