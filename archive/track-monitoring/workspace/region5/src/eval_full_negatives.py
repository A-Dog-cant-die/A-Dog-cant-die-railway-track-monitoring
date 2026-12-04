"""
Phase 1a: Full negative set LOPO evaluation with strong classifiers.
- ALL 82,439 negatives (not 20k subsample) → honest baseline PR
- Classifiers: kNN, LR, SVM, XGBoost, RandomForest
- Paired bootstrap significance tests between key feature sets
- Output: publication-ready comparison tables

Region 2 XGBoost config: n=300, depth=6, lr=0.1, subsample=0.8
Region 2 RF config: n=500, depth=15, class_weight='balanced'
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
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
print("PHASE 1a: FULL NEGATIVE SET LOPO — Strong Baselines")
print("=" * 80)

# ── Load data ──
print("\nLoading data...")
features_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
print(f"  Features: {features_df.shape}")

# ── Column groups ──
ALL_COLS = set(features_df.columns) - {'pass_id', 'center_pos', '_key'}
AXES_PFX = {'x', 'y', 'z'}
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']

energy_cols = sorted([c for c in ALL_COLS if c.startswith('b')])
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
stat_cols = sorted([c for c in ALL_COLS
                    if c.split('_')[0] in AXES_PFX
                    and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])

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

all_coch_cols = get_coch_cols()

# ── Feature sets for comparison ──
FEATURE_SETS = {
    'Energy-30d': energy_cols,
    'Statistical-24d': stat_cols,
    'Energy+Stat-54d': energy_cols + stat_cols,
    # Top cochlear variants from previous experiment
    'AllCochlear-846d': all_coch_cols,
    'ch_envelope-432d': get_coch_cols(ext='ch_envelope'),
    'ch_energy-144d': get_coch_cols(ext='ch_energy'),
    'coch_wide-390d': get_coch_cols(cfg='coch_wide'),
    # Best lightweight
    'coch_low+env-72d': get_coch_cols(cfg='coch_low', ext='ch_envelope'),
    # Fusions
    'Coch+Energy': all_coch_cols + energy_cols,
    'Coch+Stat': all_coch_cols + stat_cols,
    'AllCombined': all_coch_cols + energy_cols + stat_cols,
}

print(f"Feature sets: {len(FEATURE_SETS)}")
for name, cols in FEATURE_SETS.items():
    print(f"  {name}: {len(cols)}d")

# ── Label setup ──
features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
pos_set = set(tgt['_key']) & set(key2idx.keys())
pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

# ALL negatives (no subsampling)
all_keys = list(features_df['_key'])
neg_pool = [k for k in all_keys if k not in pos_set]
neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = features_df['pass_id'].values[all_idx]

true_baseline_pr = len(pos_idx) / len(all_idx)

print(f"\nLabel stats:")
print(f"  Positives: {len(pos_idx)}")
print(f"  Negatives: {len(neg_idx)} (ALL — no subsample)")
print(f"  True baseline PR: {true_baseline_pr:.4f}")

# ── Fold setup ──
pos_per_pass = {p: int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
N_FOLDS = 50
fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                      key=lambda p: -pos_per_pass[p])[:N_FOLDS]
print(f"  Folds: {len(fold_passes)}")

# ── Classifier definitions ──
CLASSIFIERS = {
    'kNN': lambda: KNeighborsClassifier(n_neighbors=5),
    'LR': lambda: LogisticRegression(C=1.0, max_iter=2000),
    'SVM': lambda: CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=5000, dual=False, random_state=42), cv=3),
    'XGBoost': lambda: xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=len(neg_idx)/len(pos_idx),
        random_state=42, verbosity=0, n_jobs=1),
    'RF': lambda: RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_leaf=4,
        class_weight='balanced', random_state=42, n_jobs=-1),
}

N_COMPONENTS = 50

# ═══════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 100}")
print(f"EVALUATION — {len(FEATURE_SETS)} feature sets × {len(CLASSIFIERS)} classifiers × {len(fold_passes)} folds")
print(f"{'=' * 100}")

all_results = {}
total_start = time.time()

for fs_key, (fname, fcols) in enumerate(FEATURE_SETS.items()):
    if len(fcols) == 0: continue
    print(f"\n[{fs_key+1}/{len(FEATURE_SETS)}] {fname} ({len(fcols)}d)...")

    X = features_df[fcols].values.astype(np.float32)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)

    fs_results = {}
    for clf_name, clf_fn in CLASSIFIERS.items():
        t0 = time.time()
        fold_scores = []
        for tp in fold_passes:
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y_all[tr].sum() < 1: continue
            Xtr, ytr = X_pca[tr], y_all[tr]
            Xte, yte = X_pca[te], y_all[te]
            hb = len(np.unique(yte)) > 1

            try:
                clf = clf_fn()
                clf.fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)[:, 1]
                pr = average_precision_score(yte, proba)
                roc = roc_auc_score(yte, proba) if hb else np.nan
                fold_scores.append({'pr': pr, 'roc': roc})
            except Exception as e:
                fold_scores.append({'pr': np.nan, 'roc': np.nan})

        elapsed = time.time() - t0
        pr_vals = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
        roc_vals = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
        pr_mean = np.mean(pr_vals) if pr_vals else np.nan
        roc_mean = np.mean(roc_vals) if roc_vals else np.nan
        pr_std = np.std(pr_vals) if pr_vals else np.nan

        fs_results[clf_name] = {
            'pr_mean': float(pr_mean), 'pr_std': float(pr_std),
            'roc_mean': float(roc_mean), 'time_s': float(elapsed),
            'n_folds': len(pr_vals),
        }
        print(f"  {clf_name:>8s}: PR={pr_mean:.4f}±{pr_std:.4f}  ROC={roc_mean:.4f}  [{elapsed:.0f}s]")

    all_results[fname] = {
        'n_features': len(fcols),
        'n_components': min(N_COMPONENTS, len(fcols)),
        'classifiers': fs_results,
    }

total_time = time.time() - total_start
print(f"\nTotal: {total_time/60:.1f} min")

# ═══════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 100}")
print("FULL NEGATIVE SET — Summary (PR-AUC)")
print(f"True baseline PR: {true_baseline_pr:.4f}")
print(f"{'=' * 100}")

# Header
clf_names = list(CLASSIFIERS.keys())
header = f"{'Feature Set':<25s}"
for cn in clf_names:
    header += f" {cn:>10s}"
print(header)
print("-" * (25 + 11 * len(clf_names)))

# Sort by XGBoost PR
def get_best_pr(fs_name):
    r = all_results.get(fs_name, {})
    clfs = r.get('classifiers', {})
    xgb_pr = clfs.get('XGBoost', {}).get('pr_mean', 0)
    rf_pr = clfs.get('RF', {}).get('pr_mean', 0)
    return max(xgb_pr, rf_pr)

for fname in sorted(all_results.keys(), key=get_best_pr, reverse=True):
    row = f"{fname:<25s}"
    for cn in clf_names:
        pr = all_results[fname]['classifiers'].get(cn, {}).get('pr_mean', np.nan)
        row += f" {pr:>10.4f}" if not np.isnan(pr) else f" {'N/A':>10s}"
    print(row)

# ═══════════════════════════════════════════════════════════════════
# PAIRED BOOTSTRAP — Cochlear vs Baselines
# ═══════════════════════════════════════════════════════════════════

print(f"\n{'=' * 100}")
print("PAIRED BOOTSTRAP TESTS — AllCochlear vs Baselines (XGBoost)")
print(f"{'=' * 100}")

def paired_bootstrap(scores_a, scores_b, n_boot=10000):
    """Paired bootstrap test: H0: mean(A-B) <= 0"""
    diffs = np.array(scores_a) - np.array(scores_b)
    n = len(diffs)
    rng = np.random.RandomState(42)
    boot_means = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        boot_means.append(np.mean(diffs[idx]))
    boot_means = np.array(boot_means)
    p_val = np.mean(boot_means <= 0)
    mean_diff = np.mean(diffs)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, ci_lo, ci_hi, p_val

# Re-compute per-fold scores for key feature sets with XGBoost
print("\nRecomputing per-fold XGBoost scores for paired tests...")
paired_results = {}
for fname, fcols in [
    ('AllCochlear-846d', all_coch_cols),
    ('Energy-30d', energy_cols),
    ('Statistical-24d', stat_cols),
    ('ch_envelope-432d', get_coch_cols(ext='ch_envelope')),
]:
    X = features_df[fcols].values.astype(np.float32)
    scaler = StandardScaler(); X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)

    per_fold_scores = {}
    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y_all[tr].sum() < 1: continue
        Xtr, ytr = X_pca[tr], y_all[tr]; Xte, yte = X_pca[te], y_all[te]
        xgb_clf = CLASSIFIERS['XGBoost']()
        xgb_clf.fit(Xtr, ytr)
        proba = xgb_clf.predict_proba(Xte)[:, 1]
        per_fold_scores[tp] = average_precision_score(yte, proba)
    paired_results[fname] = per_fold_scores

# Compare
baselines = ['Energy-30d', 'Statistical-24d']
for bl_name in baselines:
    common_folds = set(paired_results['AllCochlear-846d'].keys()) & set(paired_results[bl_name].keys())
    scores_coch = [paired_results['AllCochlear-846d'][f] for f in sorted(common_folds)]
    scores_bl = [paired_results[bl_name][f] for f in sorted(common_folds)]

    mean_diff, ci_lo, ci_hi, p_val = paired_bootstrap(scores_coch, scores_bl)
    print(f"\n  AllCochlear vs {bl_name}:")
    print(f"    Mean PR-AUC: Coch={np.mean(scores_coch):.4f}, {bl_name}={np.mean(scores_bl):.4f}")
    print(f"    Δ = {mean_diff:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"    p = {p_val:.6f} {'***' if p_val < 0.001 else '*' if p_val < 0.05 else 'n.s.'}")

# Also compare coch_wide vs all_cochlear
scores_wide = [paired_results['AllCochlear-846d'][f] for f in sorted(common_folds)]
scores_env = [paired_results['ch_envelope-432d'][f] for f in sorted(common_folds)]
mean_diff2, ci_lo2, ci_hi2, p_val2 = paired_bootstrap(scores_wide, scores_env)
print(f"\n  AllCochlear vs ch_envelope-only:")
print(f"    Δ = {mean_diff2:+.4f} [{ci_lo2:+.4f}, {ci_hi2:+.4f}]")
print(f"    p = {p_val2:.6f} {'***' if p_val2 < 0.001 else '*' if p_val2 < 0.05 else 'n.s.'}")

# ═══════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════
out_file = RESULTS_DIR / "phase1a_full_negatives.json"
with open(out_file, 'w') as f:
    json.dump({
        'true_baseline_pr': true_baseline_pr,
        'n_positives': len(pos_idx),
        'n_negatives': len(neg_idx),
        'n_folds': len(fold_passes),
        'results': all_results,
        'paired_bootstrap': {
            'method': 'paired bootstrap, 10000 resamples',
            'comparisons': [
                {'a': 'AllCochlear-846d', 'b': 'Energy-30d',
                 'mean_diff': float(mean_diff), 'ci_lo': float(ci_lo), 'ci_hi': float(ci_hi), 'p': float(p_val)},
            ]
        }
    }, f, indent=2, default=str)
print(f"\nResults saved: {out_file}")
print("DONE.")
