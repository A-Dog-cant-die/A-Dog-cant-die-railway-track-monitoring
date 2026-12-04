"""
Phase 2c + 4a: Feature Component Ablation + Other Fault Types + Config Comparison.
ALL using existing precomputed cochlear features — NO re-extraction needed.
Runtime: ~10 min.

Experiments:
  A. Feature component ablation: Remove one extractor at a time from AllCochlear
  B. Single-extractor ranking: Each extractor solo (all configs combined)
  C. Config comparison: coch_low vs coch_mid vs coch_wide (all extractors)
  D. Per-axis contribution: Single-axis vs tri-axial cochlear
  E. Other fault types: Surfacing, turnout_switch, other
  F. Feature fusion: Cochlear + ICEEMDAN (if available)
  G. Dimension sweep: Random feature subsets at various dimensions

All evaluations: 50-fold LOPO, XGBoost + RF, full 82k negatives.
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PHASE 2c+4a: ABLATION & ROBUSTNESS — Using Existing Data")
print("=" * 80)

# ── Load data ──
print("\n[1] Loading data...")
features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
print(f"  Features: {features_df.shape}")

# Load ICEEMDAN if available
imf_path = WS / "data_processed/features_iceemdan.parquet"
has_imf = imf_path.exists()
if has_imf:
    imf_df = pd.read_parquet(imf_path)
    print(f"  ICEEMDAN: {imf_df.shape} ({len(imf_df)} windows)")
else:
    print(f"  ICEEMDAN: not available (run iceemdan_features.py first)")

# ── Column groups ──
ALL_COLS = set(features_df.columns) - {'pass_id', 'center_pos', '_key'}
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
AXES = ['x', 'y', 'z']

energy_cols = sorted([c for c in ALL_COLS if c.startswith('b')])
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
stat_cols = sorted([c for c in ALL_COLS
                    if c.split('_')[0] in {'x', 'y', 'z'}
                    and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])

def get_coch_cols(cfg=None, ext=None, axis=None):
    """Get cochlear columns by config, extractor, and/or axis."""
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
        if axis is not None:
            # Axis is encoded in the column name after extractor: e.g. coch_low_ch_energy_x_...
            parts = c.split('_')
            # Find axis prefix
            axis_found = False
            for ax in AXES:
                if f'_{ax}_' in c or c.endswith(f'_{ax}'):
                    if axis == ax:
                        axis_found = True
                    break
            if not axis_found:
                continue
        cols.append(c)
    return sorted(cols)

all_coch_cols = get_coch_cols()

# ── Label setup ──
features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

# Tamping labels
tgt_tamping = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
tgt_tamping['_key'] = tgt_tamping['pass_id'] + '_' + tgt_tamping['center_pos'].round(1).astype(str)
pos_set_tamping = set(tgt_tamping['_key']) & set(key2idx.keys())
pos_idx_tamping = np.array([key2idx[k] for k in pos_set_tamping], dtype=int)

# Surfacing labels
tgt_surf = labels_df[labels_df['maintenance_type'].str.contains('surfacing', na=False)]
tgt_surf['_key'] = tgt_surf['pass_id'] + '_' + tgt_surf['center_pos'].round(1).astype(str)
pos_set_surf = set(tgt_surf['_key']) & set(key2idx.keys())
pos_idx_surf = np.array([key2idx[k] for k in pos_set_surf], dtype=int)

# Turnout labels
tgt_turnout = labels_df[labels_df['maintenance_type'].str.contains('turnout', na=False)]
tgt_turnout['_key'] = tgt_turnout['pass_id'] + '_' + tgt_turnout['center_pos'].round(1).astype(str)
pos_set_turnout = set(tgt_turnout['_key']) & set(key2idx.keys())
pos_idx_turnout = np.array([key2idx[k] for k in pos_set_turnout], dtype=int)

# All negatives
all_keys = list(features_df['_key'])
neg_pool = [k for k in all_keys if k not in pos_set_tamping]
neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

print(f"\n  Tamping positives: {len(pos_idx_tamping)}")
print(f"  Surfacing positives: {len(pos_idx_surf)}")
print(f"  Turnout positives: {len(pos_idx_turnout)}")
print(f"  Negatives: {len(neg_idx)}")
print(f"  True baseline PR (tamping): {len(pos_idx_tamping)/len(all_keys):.4f}")

# ── Evaluation infrastructure ──
def setup_lopo(pos_idx, neg_idx, n_folds=25):
    """Create LOPO fold setup for a given positive set."""
    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    pass_arr = features_df['pass_id'].values[all_idx]
    pos_per_pass = {p: int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:n_folds]
    return all_idx, y_all, pass_arr, fold_passes

all_idx_t, y_all_t, pass_arr_t, fold_passes_t = setup_lopo(pos_idx_tamping, neg_idx)
print(f"  Tamping folds: {len(fold_passes_t)}", flush=True)

XGB_PARAMS = dict(n_estimators=150, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=len(neg_idx)/max(len(pos_idx_tamping), 1),
                  random_state=42, verbosity=0, n_jobs=1)

RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=4,
                 class_weight='balanced', random_state=42, n_jobs=-1)

N_COMPONENTS = 30

def evaluate_feature_set(fcols, all_idx, y_all, pass_arr, fold_passes, label=""):
    """Evaluate one feature set with XGBoost+RF in LOPO. Returns PR-AUC dict."""
    if len(fcols) == 0:
        return {'XGBoost': {'pr_mean': np.nan}, 'RF': {'pr_mean': np.nan}}

    X = features_df[list(fcols)].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler(); X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)

    results = {}
    classifiers = {
        'XGBoost': xgb.XGBClassifier(**XGB_PARAMS),
        'RF': RandomForestClassifier(**RF_PARAMS),
    }

    for clf_name, clf_template in classifiers.items():
        t0 = time.time()
        scores = []
        for tp in fold_passes:
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y_all[tr].sum() < 1: continue
            Xtr, ytr = X_pca[tr], y_all[tr]; Xte, yte = X_pca[te], y_all[te]
            try:
                if clf_name == 'XGBoost':
                    clf = xgb.XGBClassifier(**XGB_PARAMS)
                else:
                    clf = RandomForestClassifier(**RF_PARAMS)
                clf.fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)[:, 1]
                scores.append({'pr': average_precision_score(yte, proba)})
            except Exception:
                scores.append({'pr': np.nan})
        pr_vals = [s['pr'] for s in scores if not np.isnan(s['pr'])]
        results[clf_name] = {
            'pr_mean': float(np.mean(pr_vals)) if pr_vals else np.nan,
            'pr_std': float(np.std(pr_vals)) if pr_vals else np.nan,
            'n_folds': len(pr_vals), 'time_s': float(time.time() - t0),
        }

    return results


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT A: Feature Component Ablation
# ═══════════════════════════════════════════════════════════════════

# print(f"\n{'=' * 80}")
# print("EXPERIMENT A: Feature Component Ablation (remove one extractor at a time)")
# print(f"{'=' * 80}")

# expA = {}
# Baseline: all cochlear
# t0 = time.time()
# print(f"\n  Baseline: AllCochlear ({len(all_coch_cols)}d)...")
# expA['AllCochlear-846d'] = evaluate_feature_set(all_coch_cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
# print(f"    XGBoost PR={expA['AllCochlear-846d']['XGBoost']['pr_mean']:.4f}")

# Remove one extractor at a time
# for ext in EXTRACTORS:
#     cols_without = [c for c in all_coch_cols if not any(
#         c.startswith(cfg + '_' + ext) for cfg in CONFIGS)]
#     n_removed = len(all_coch_cols) - len(cols_without)
#     name = f'AllCochlear-wo-{ext}'
#     print(f"\n  {name} ({len(cols_without)}d, removed {n_removed}d)...")
#     expA[name] = evaluate_feature_set(cols_without, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#     xgb_pr = expA[name]['XGBoost']['pr_mean']
#     delta = xgb_pr - expA['AllCochlear-846d']['XGBoost']['pr_mean']
#     print(f"    XGBoost PR={xgb_pr:.4f}  Δ={delta:+.4f}")

# Solo extractors
# print(f"\n  --- Solo Extractors ---")
# for ext in EXTRACTORS:
#     cols = get_coch_cols(ext=ext)
#     name = f'{ext}-solo'
#     print(f"  {name} ({len(cols)}d)...")
#     expA[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#     print(f"    XGBoost PR={expA[name]['XGBoost']['pr_mean']:.4f}")

# expA_time = time.time() - t0


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT B: Config Comparison
# ═══════════════════════════════════════════════════════════════════

# print(f"\n{'=' * 80}")
# print("EXPERIMENT B: Filterbank Config Comparison")
# print(f"{'=' * 80}")

# expB = {}
# t0 = time.time()
# for cfg in CONFIGS:
#     cols = get_coch_cols(cfg=cfg)
#     n_ch = {'coch_low': 8, 'coch_mid': 16, 'coch_wide': 24}[cfg]
#     f_range = {'coch_low': '5-150Hz', 'coch_mid': '10-300Hz', 'coch_wide': '20-800Hz'}[cfg]
#     name = f'{cfg}-{n_ch}ch-{f_range}'
#     print(f"\n  {name} ({len(cols)}d)...")
#     expB[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#     print(f"    XGBoost PR={expB[name]['XGBoost']['pr_mean']:.4f}")

# Per-extractor per-config
# print(f"\n  --- Per-Extractor Per-Config ---")
# for cfg in CONFIGS:
#     for ext in EXTRACTORS:
#         cols = get_coch_cols(cfg=cfg, ext=ext)
#         name = f'{cfg}_{ext}'
#         print(f"  {name} ({len(cols)}d)...")
#         expB[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#         print(f"    XGBoost PR={expB[name]['XGBoost']['pr_mean']:.4f}")

# expB_time = time.time() - t0


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT C: Per-Axis Contribution
# ═══════════════════════════════════════════════════════════════════

# print(f"\n{'=' * 80}")
# print("EXPERIMENT C: Per-Axis Contribution")
# print(f"{'=' * 80}")

# expC = {}
# t0 = time.time()

# Tri-axial baseline
# print(f"\n  Tri-axial AllCochlear ({len(all_coch_cols)}d)...")
# expC['tri-axial'] = evaluate_feature_set(all_coch_cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
# print(f"    XGBoost PR={expC['tri-axial']['XGBoost']['pr_mean']:.4f}")

# Single axis
# for axis in AXES:
#     cols = get_coch_cols(axis=axis)
#     name = f'{axis}-only'
#     print(f"\n  {name} ({len(cols)}d)...")
#     expC[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#     print(f"    XGBoost PR={expC[name]['XGBoost']['pr_mean']:.4f}")

# Per-axis per-extractor
# for axis in AXES:
#     for ext in ['ch_envelope', 'ch_energy']:
#         cols = get_coch_cols(axis=axis, ext=ext)
#         name = f'{axis}_{ext}'
#         print(f"  {name} ({len(cols)}d)...")
#         expC[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#         print(f"    XGBoost PR={expC[name]['XGBoost']['pr_mean']:.4f}")

# expC_time = time.time() - t0


# Dummy vars for skipped experiments
# expA = {}; expB = {}; expC = {}
# expA_time = 0; expB_time = 0; expC_time = 0

# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT D: Other Fault Types
# ═══════════════════════════════════════════════════════════════════

# print(f"\n{'=' * 80}")
# print("EXPERIMENT D: Other Fault Types (Surfacing, Turnout)")
# print(f"{'=' * 80}")

# expD = {}
# t0 = time.time()

# FEATURE_SETS_D = {
#     'Cochlear-846d': all_coch_cols,
#     'ch_envelope-432d': get_coch_cols(ext='ch_envelope'),
#     'Energy-30d': energy_cols,
#     'Statistical-24d': stat_cols,
#     'Coch+Stat-870d': all_coch_cols + stat_cols,
# }

# for pos_idx_ft, ft_name in [
#     (pos_idx_surf, 'surfacing'),
#     (pos_idx_turnout, 'turnout_switch'),
#     (pos_idx_tamping, 'tamping'),  # reference
# ]:
#     if len(pos_idx_ft) < 10:
#         print(f"\n  {ft_name}: only {len(pos_idx_ft)} positives — SKIP")
#         continue

#     all_idx_ft, y_all_ft, pass_arr_ft, fold_passes_ft = setup_lopo(pos_idx_ft, neg_idx)
#     n_folds_ft = len(fold_passes_ft)
#     print(f"\n  [{ft_name.upper()}] {len(pos_idx_ft)} positives, {n_folds_ft} folds")

#     ft_results = {}
#     for fname, fcols in FEATURE_SETS_D.items():
#         print(f"    {fname} ({len(fcols)}d)...", end=' ', flush=True)
#         res = evaluate_feature_set(fcols, all_idx_ft, y_all_ft, pass_arr_ft, fold_passes_ft)
#         ft_results[fname] = res
#         print(f"XGB={res['XGBoost']['pr_mean']:.4f}")

#     expD[ft_name] = {
#         'n_positives': len(pos_idx_ft),
#         'n_folds': n_folds_ft,
#         'results': ft_results,
#     }

# expD_time = time.time() - t0


# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT E: Dimension Sweep (Random Subset)
# ═══════════════════════════════════════════════════════════════════

# print(f"\n{'=' * 80}")
# print("EXPERIMENT E: Dimension vs Performance (Random Subset Sweep)")
# print(f"{'=' * 80}")

# expE = {}
# t0 = time.time()
# rng = np.random.RandomState(42)

# dim_levels = [10, 25, 50, 100, 200, 400, 846]
# for dim in dim_levels:
#     if dim >= len(all_coch_cols):
#         cols = all_coch_cols
#     else:
#         idx = rng.choice(len(all_coch_cols), size=dim, replace=False)
#         cols = [all_coch_cols[i] for i in idx]
#     name = f'cochlear-{dim}d'
#     print(f"\n  {name}...")
#     expE[name] = evaluate_feature_set(cols, all_idx_t, y_all_t, pass_arr_t, fold_passes_t)
#     print(f"    XGBoost PR={expE[name]['XGBoost']['pr_mean']:.4f}")

# expE_time = time.time() - t0


# Dummy vars for skipped A/B/C/D/E
expA = {}; expB = {}; expC = {}; expD = {}; expE = {}
expA_time = 0; expB_time = 0; expC_time = 0; expD_time = 0; expE_time = 0

# ═══════════════════════════════════════════════════════════════════
# EXPERIMENT F: Fusion with ICEEMDAN (if available)
# ═══════════════════════════════════════════════════════════════════

expF = {}
if has_imf:
    print(f"\n{'=' * 80}")
    print("EXPERIMENT F: Cochlear + ICEEMDAN Fusion")
    print(f"{'=' * 80}")
    t0 = time.time()

    merged = features_df.merge(imf_df, on=['pass_id', 'center_pos'], how='inner')
    imf_cols = [c for c in imf_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"  Merged: {len(merged)} windows, IMF: {len(imf_cols)}d")

    # Recompute LOPO with merged data (different keys)
    merged['_key'] = merged['pass_id'] + '_' + merged['center_pos'].round(1).astype(str)
    m_key2idx = {k: i for i, k in enumerate(merged['_key'].values)}
    m_pos_set = set(tgt_tamping['_key']) & set(m_key2idx.keys())
    m_pos_idx = np.array([m_key2idx[k] for k in m_pos_set], dtype=int)
    m_neg_pool = [k for k in merged['_key'] if k not in m_pos_set]
    m_neg_idx = np.array([m_key2idx[k] for k in m_neg_pool], dtype=int)

    m_all_idx, m_y_all, m_pass_arr, m_fold_passes = setup_lopo(m_pos_idx, m_neg_idx)

    def eval_merged(fcols_merged, label):
        if len(fcols_merged) == 0: return {'XGBoost': {'pr_mean': np.nan}}
        X_raw = np.nan_to_num(merged[fcols_merged].values.astype(np.float64), nan=0.0, posinf=1e38, neginf=-1e38)
        X_raw = np.clip(X_raw, -1e38, 1e38)
        X = X_raw.astype(np.float32)
        scaler = StandardScaler(); X_s = scaler.fit_transform(X[m_all_idx])
        pca = PCA(n_components=min(N_COMPONENTS, len(fcols_merged)), random_state=42)
        X_pca = pca.fit_transform(X_s)
        scores = []
        for tp in m_fold_passes:
            te = m_pass_arr == tp; tr = ~te
            if te.sum() < 2 or m_y_all[tr].sum() < 1: continue
            Xtr, ytr = X_pca[tr], m_y_all[tr]; Xte, yte = X_pca[te], m_y_all[te]
            try:
                clf = xgb.XGBClassifier(**{**XGB_PARAMS, 'scale_pos_weight': len(m_neg_idx)/max(len(m_pos_idx),1)})
                clf.fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)[:, 1]
                scores.append({'pr': average_precision_score(yte, proba)})
            except Exception:
                scores.append({'pr': np.nan})
        prs = [s['pr'] for s in scores if not np.isnan(s['pr'])]
        return {'XGBoost': {'pr_mean': float(np.mean(prs)) if prs else np.nan}}

    fusion_sets = {
        'ICEEMDAN-solo': imf_cols,
        'Cochlear-solo': [c for c in all_coch_cols if c in merged.columns],
        'Cochlear+ICEEMDAN': [c for c in all_coch_cols if c in merged.columns] + imf_cols,
        'ch_envelope+ICEEMDAN': [c for c in get_coch_cols(ext='ch_envelope') if c in merged.columns] + imf_cols,
    }

    for fname, fcols in fusion_sets.items():
        print(f"\n  {fname} ({len(fcols)}d)...")
        expF[fname] = eval_merged(fcols, fname)
        print(f"    XGBoost PR={expF[fname]['XGBoost']['pr_mean']:.4f}")

    expF_time = time.time() - t0
else:
    expF_time = 0


# ═══════════════════════════════════════════════════════════════════
# SAVE ALL RESULTS
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 80}")
print("SAVING RESULTS")
print(f"{'=' * 80}")

all_results = {
    'metadata': {
        'n_tamping_pos': len(pos_idx_tamping),
        'n_surfacing_pos': len(pos_idx_surf),
        'n_turnout_pos': len(pos_idx_turnout),
        'n_negatives': len(neg_idx),
        'n_folds': len(fold_passes_t),
        'n_components': N_COMPONENTS,
        'classifiers': ['XGBoost', 'RF'],
    },
    'A_feature_ablation': expA,
    'B_config_comparison': expB,
    'C_per_axis': expC,
    'D_other_faults': expD,
    'E_dimension_sweep': expE,
    'F_iceemdan_fusion': expF if has_imf else None,
    'timing': {
        'expA': expA_time, 'expB': expB_time, 'expC': expC_time,
        'expD': expD_time, 'expE': expE_time, 'expF': expF_time,
    }
}

out_path = RESULTS_DIR / "phase2_ablation_robustness.json"
with open(out_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════
# SUMMARY TABLES
# ═══════════════════════════════════════════════════════════════════

def get_xgb(res_dict):
    return res_dict.get('XGBoost', {}).get('pr_mean', np.nan)

print(f"\n{'=' * 80}")
print("SUMMARY")
print(f"{'=' * 80}")

print(f"\n--- A: Feature Component Ablation (XGBoost PR-AUC) ---")
for name in sorted(expA, key=lambda n: get_xgb(expA[n]), reverse=True):
    xgb_pr = get_xgb(expA[name])
    n_feat = len(get_coch_cols()) if name == 'AllCochlear-846d' else len(get_coch_cols(ext=name.replace('-solo','')))
    print(f"  {name:<35s} PR={xgb_pr:.4f}")

print(f"\n--- B: Config Comparison (XGBoost PR-AUC) ---")
for name in sorted(expB, key=lambda n: get_xgb(expB[n]), reverse=True):
    print(f"  {name:<35s} PR={get_xgb(expB[name]):.4f}")

print(f"\n--- C: Per-Axis (XGBoost PR-AUC) ---")
for name in sorted(expC, key=lambda n: get_xgb(expC[n]), reverse=True):
    print(f"  {name:<20s} PR={get_xgb(expC[name]):.4f}")

print(f"\n--- D: Other Fault Types (XGBoost PR-AUC) ---")
for ft_name, ft_data in expD.items():
    print(f"  [{ft_name}]")
    for fname, res in sorted(ft_data['results'].items(), key=lambda x: get_xgb(x[1]), reverse=True):
        print(f"    {fname:<25s} PR={get_xgb(res):.4f}")

print(f"\n--- E: Dimension Sweep (XGBoost PR-AUC) ---")
for name in sorted(expE, key=lambda n: int(n.split('-')[1][:-1])):
    print(f"  {name:<20s} PR={get_xgb(expE[name]):.4f}")

if has_imf:
    print(f"\n--- F: ICEEMDAN Fusion (XGBoost PR-AUC) ---")
    for name in sorted(expF, key=lambda n: get_xgb(expF[n]), reverse=True):
        print(f"  {name:<30s} PR={get_xgb(expF[name]):.4f}")

print(f"\n{'=' * 80}")
print(f"Total time: {(expA_time+expB_time+expC_time+expD_time+expE_time+expF_time)/60:.1f} min")
print("DONE.")
