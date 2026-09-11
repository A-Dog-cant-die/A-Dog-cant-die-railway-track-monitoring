"""
Phase 2a+2b: Channel Count & Frequency Range Ablation.
Uses existing cochlear features for post-hoc analysis:
  - Channel count: Use coch_wide (24ch), drop highest-freq channels → simulate 4/8/12/16/20/24ch
  - Frequency range: Compare coch_low (5-150Hz) vs coch_mid (10-300Hz) vs coch_wide (20-800Hz)
  - Also: coch_low with n=4,8ch and coch_mid with n=8,12,16ch from existing data

For each ablation, evaluate ch_envelope features (best single extractor) + AllCochlear.
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PHASE 2a+2b: CHANNEL COUNT & FREQUENCY RANGE ABLATION")
print("=" * 80)

# ── Load data ──
print("\n[1] Loading data...", flush=True)
features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
print(f"  Features: {features_df.shape}", flush=True)

ALL_COLS = set(features_df.columns) - {'pass_id', 'center_pos', '_key'}
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
AXES = ['x', 'y', 'z']

def get_coch_cols(cfg=None, ext=None):
    cols = []
    for c in ALL_COLS:
        matched_cfg = None
        for cfg_name in CONFIGS:
            if c.startswith(cfg_name + '_'):
                matched_cfg = cfg_name; break
        if matched_cfg is None: continue
        if cfg is not None and matched_cfg != cfg: continue
        if ext is not None:
            remainder = c[len(matched_cfg) + 1:]
            if not remainder.startswith(ext): continue
        cols.append(c)
    return sorted(cols)

# ── ERB center frequencies for each config ──
# These are computed from the filterbank design: erb_spaced_frequencies(f_min, f_max, n_ch)
import sys; sys.path.insert(0, str(WS / "src"))
from cochlear_features import erb_spaced_frequencies

CONFIG_ERB = {}
for cfg_name, (f_min, f_max, n_ch) in [
    ('coch_low', 5, 150, 8),
    ('coch_mid', 10, 300, 16),
    ('coch_wide', 20, 800, 24),
]:
    CONFIG_ERB[cfg_name] = erb_spaced_frequencies(f_min, f_max, n_ch)
    print(f"  {cfg_name} ERB centers: {[f'{f:.0f}' for f in CONFIG_ERB[cfg_name]]}", flush=True)

# ── Label setup ──
features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
pos_set = set(tgt['_key']) & set(key2idx.keys())
pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

all_keys = list(features_df['_key'])
neg_pool = [k for k in all_keys if k not in pos_set]
neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = features_df['pass_id'].values[all_idx]

pos_per_pass = {p: int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
N_FOLDS = 50
fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                     key=lambda p: -pos_per_pass[p])[:N_FOLDS]

print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_idx)}, Folds: {len(fold_passes)}", flush=True)

# ── Evaluation ──
N_COMPONENTS = 50
XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=len(neg_idx)/max(len(pos_idx),1),
                  random_state=42, verbosity=0, n_jobs=1)

def evaluate(fcols, label=""):
    if len(fcols) == 0: return {'XGBoost': {'pr_mean': np.nan}}
    X = np.nan_to_num(features_df[list(fcols)].values.astype(np.float32), nan=0.0)
    scaler = StandardScaler(); X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)
    t0 = time.time()
    scores = []
    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y_all[tr].sum() < 1: continue
        Xtr, ytr = X_pca[tr], y_all[tr]; Xte, yte = X_pca[te], y_all[te]
        try:
            clf = xgb.XGBClassifier(**XGB_PARAMS)
            clf.fit(Xtr, ytr)
            proba = clf.predict_proba(Xte)[:, 1]
            scores.append({'pr': average_precision_score(yte, proba)})
        except Exception: scores.append({'pr': np.nan})
    prs = [s['pr'] for s in scores if not np.isnan(s['pr'])]
    return {'XGBoost': {'pr_mean': float(np.mean(prs)) if prs else np.nan,
                        'pr_std': float(np.std(prs)) if prs else np.nan,
                        'n_folds': len(prs), 'time_s': float(time.time()-t0)}}


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT A: Channel Count Ablation (within each config)
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 80}")
print("EXPERIMENT A: Channel Count Ablation (drop highest-freq channels)")
print(f"{'=' * 80}")

expA = {}
t0_total = time.time()

for cfg_name in CONFIGS:
    f_centers = CONFIG_ERB[cfg_name]
    n_full = len(f_centers)

    # All extractors
    all_cols_cfg = get_coch_cols(cfg=cfg_name)

    # ch_envelope only
    env_cols_cfg = get_coch_cols(cfg=cfg_name, ext='ch_envelope')

    # Channel subset levels
    if n_full <= 8:
        ch_levels = list(range(2, n_full+1, 2))
    else:
        ch_levels = [4, 8, 12, 16, 20, 24]
        ch_levels = [l for l in ch_levels if l <= n_full]
    if n_full not in ch_levels:
        ch_levels.append(n_full)

    for n_ch in ch_levels:
        # Keep only the lowest n_ch channels
        # Columns look like: coch_wide_ch_envelope_x_ch0_mean, coch_wide_ch_envelope_x_ch1_std, etc.
        # We need to filter by ch<N> where N < n_ch

        for feat_type, all_cols in [('AllExtractors', all_cols_cfg), ('ch_envelope', env_cols_cfg)]:
            # Filter columns keeping only first n_ch channels
            cols_subset = []
            for col in all_cols:
                # Extract channel number from column name like ..._ch12_...
                parts = col.split('_ch')
                if len(parts) >= 2:
                    try:
                        ch_num = int(parts[-1].split('_')[0])
                        if ch_num < n_ch:
                            cols_subset.append(col)
                    except ValueError:
                        cols_subset.append(col)  # keep if can't parse
                else:
                    cols_subset.append(col)  # keep non-channel columns

            name = f'{cfg_name}-{n_ch}ch-{feat_type}'
            f_max_equiv = f_centers[min(n_ch-1, n_full-1)] if n_ch <= n_full else f_centers[-1]
            print(f"\n  {name} ({len(cols_subset)}d, f_max≈{f_max_equiv:.0f}Hz)...", end=' ', flush=True)
            expA[name] = evaluate(cols_subset, name)
            print(f"PR={expA[name]['XGBoost']['pr_mean']:.4f}", flush=True)

print(f"\n  Experiment A done: {time.time()-t0_total:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT B: Frequency Range Ablation (cross-config comparison)
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 80}")
print("EXPERIMENT B: Frequency Range Comparison (matched channel count)")
print(f"{'=' * 80}")

expB = {}
t0 = time.time()

# Compare configs at matched channel counts
for ext in ['ch_envelope', 'AllExtractors']:
    print(f"\n  --- {ext} ---", flush=True)
    for cfg_name in CONFIGS:
        if ext == 'AllExtractors':
            cols = get_coch_cols(cfg=cfg_name)
        else:
            cols = get_coch_cols(cfg=cfg_name, ext=ext)

        n_ch = CONFIG_ERB[cfg_name].shape[0] if hasattr(CONFIG_ERB[cfg_name], 'shape') else len(CONFIG_ERB[cfg_name])
        f_min = CONFIG_ERB[cfg_name][0]
        f_max = CONFIG_ERB[cfg_name][-1]
        name = f'{cfg_name}-{ext}'
        print(f"  {name} ({len(cols)}d, {n_ch}ch, {f_min:.0f}-{f_max:.0f}Hz)...", end=' ', flush=True)
        expB[name] = evaluate(cols, name)
        print(f"PR={expB[name]['XGBoost']['pr_mean']:.4f}", flush=True)

print(f"\n  Experiment B done: {time.time()-t0:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT C: Fixed channel count, sweep frequency range
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 80}")
print("EXPERIMENT C: Fixed 8ch, Sweep f_max (simulated from coch_wide)")
print(f"{'=' * 80}")

expC = {}
t0 = time.time()

# Use coch_wide first 8 channels to simulate different f_max
# coch_wide ERB centers (24ch, 20-800Hz):
f_wide = CONFIG_ERB['coch_wide']
print(f"  coch_wide 24ch ERB centers: {[f'{f:.0f}' for f in f_wide]}", flush=True)

env_cols_wide = get_coch_cols(cfg='coch_wide', ext='ch_envelope')

# Take first N channels (lowest frequencies) for various N
for n_keep in [4, 6, 8, 10, 12, 16, 20, 24]:
    cols_subset = []
    for col in env_cols_wide:
        parts = col.split('_ch')
        if len(parts) >= 2:
            try:
                ch_num = int(parts[-1].split('_')[0])
                if ch_num < n_keep:
                    cols_subset.append(col)
            except ValueError:
                cols_subset.append(col)
        else:
            cols_subset.append(col)

    f_max_equiv = f_wide[min(n_keep-1, len(f_wide)-1)]
    name = f'coch_wide-first{n_keep}ch-env'
    print(f"  {name} ({len(cols_subset)}d, f_range≈20-{f_max_equiv:.0f}Hz)...", end=' ', flush=True)
    expC[name] = evaluate(cols_subset, name)
    print(f"PR={expC[name]['XGBoost']['pr_mean']:.4f}", flush=True)

print(f"\n  Experiment C done: {time.time()-t0:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════
# SAVE & SUMMARY
# ═══════════════════════════════════════════════════════════════════

all_results = {
    'metadata': {
        'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
        'n_folds': len(fold_passes), 'n_components': N_COMPONENTS,
        'config_erb_centers': {cfg: [float(f) for f in CONFIG_ERB[cfg]] for cfg in CONFIGS},
    },
    'A_channel_count': expA,
    'B_frequency_range': expB,
    'C_fixed_ch_sweep': expC,
}

out_path = RESULTS_DIR / "phase2a_channel_freq_ablation.json"
with open(out_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved: {out_path}", flush=True)


# ── Summary ──
def get_pr(res):
    return res.get('XGBoost', {}).get('pr_mean', np.nan)

print(f"\n{'=' * 80}")
print("SUMMARY — Channel Count Ablation")
print(f"{'=' * 80}")

for cfg_name in CONFIGS:
    print(f"\n  {cfg_name}:")
    items = [(k, v) for k, v in expA.items() if k.startswith(cfg_name)]
    for name, res in sorted(items, key=lambda x: get_pr(x[1]), reverse=True):
        print(f"    {name:<40s} PR={get_pr(res):.4f}")

print(f"\n{'=' * 80}")
print("SUMMARY — Frequency Range Comparison")
print(f"{'=' * 80}")
for name, res in sorted(expB.items(), key=lambda x: get_pr(x[1]), reverse=True):
    print(f"  {name:<40s} PR={get_pr(res):.4f}")

print(f"\n{'=' * 80}")
print("SUMMARY — Fixed 8ch, Sweep f_max (coch_wide)")
print(f"{'=' * 80}")
for name, res in sorted(expC.items(), key=lambda x: get_pr(x[1]), reverse=True):
    print(f"  {name:<40s} PR={get_pr(res):.4f}")

print(f"\nDONE.")
