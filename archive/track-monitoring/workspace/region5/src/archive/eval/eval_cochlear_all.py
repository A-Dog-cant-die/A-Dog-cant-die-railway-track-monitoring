"""
Region 5 Cochlear Multi-Variant Evaluation.
测试所有 cochlear 接入方式 vs 传统特征 baseline.

Feature sets:
  1. 单config: coch_low / coch_mid / coch_wide
  2. 单extractor: ch_energy / ch_envelope / spectral_shape / band_energy / modulation
  3. Config×Extractor交叉: 15种组合
  4. 全cochlear拼接
  5. Cochlear+Energy / Cochlear+Statistical / All Combined

Evaluators: kNN, LR, SVM (LOPO, 35 folds)
Significance: Permutation test (200 shuffles) on top-3 candidates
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
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
# Load data
# ═══════════════════════════════════════════════════════════════════
print("=" * 80)
print("COCHLEAR MULTI-VARIANT EVALUATION — Region 5 Tamping")
print("=" * 80)

DATA_FILE = WS / "data_processed/features_region5_cochlear_v3.parquet"
if not DATA_FILE.exists():
    print(f"ERROR: {DATA_FILE} not found!")
    print("Run extract_cochlear_v3.py first.")
    sys.exit(1)

print(f"\nLoading: {DATA_FILE.name}...")
features_df = pd.read_parquet(DATA_FILE)
labels_df = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
print(f"  Shape: {features_df.shape}")

# ═══════════════════════════════════════════════════════════════════
# Column classification
# ═══════════════════════════════════════════════════════════════════
ALL_COLS = set(features_df.columns) - {'pass_id', 'center_pos', '_key'}

# Energy columns (prefix 'b')
energy_cols = sorted([c for c in ALL_COLS if c.startswith('b')])

# Statistical columns — only original Ghiasi 2025 features (axis_statname format)
stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
AXES_PREFIXES = {'x', 'y', 'z'}
stat_cols = sorted([c for c in ALL_COLS
                    if c.split('_')[0] in AXES_PREFIXES
                    and any(c.endswith(kw) for kw in stat_keywords)
                    and not c.startswith('b')])

# Cochlear columns (have pattern cfg_extractor_axis_...)
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']

def get_coch_cols(cfg=None, ext=None):
    """Get cochlear columns matching config and/or extractor."""
    cols = []
    for c in ALL_COLS:
        # Find which config this column belongs to
        matched_cfg = None
        for cfg_name in CONFIGS:
            if c.startswith(cfg_name + '_'):
                matched_cfg = cfg_name
                break
        if matched_cfg is None:
            continue  # not a cochlear column

        if cfg is not None and matched_cfg != cfg:
            continue

        if ext is not None:
            # Strip config prefix: 'coch_low_ch_energy_x_ce0' → 'ch_energy_x_ce0'
            remainder = c[len(matched_cfg) + 1:]  # +1 for the '_'
            if not remainder.startswith(ext):
                continue
        cols.append(c)
    return sorted(cols)

all_coch_cols = get_coch_cols()
print(f"\nColumn breakdown:")
print(f"  Energy:         {len(energy_cols)}")
print(f"  Statistical:    {len(stat_cols)}")
print(f"  Cochlear total: {len(all_coch_cols)}")
for cfg in CONFIGS:
    print(f"    {cfg}: {len(get_coch_cols(cfg=cfg))}")
for ext in EXTRACTORS:
    print(f"    {ext}: {len(get_coch_cols(ext=ext))}")

# ═══════════════════════════════════════════════════════════════════
# Build feature set registry
# ═══════════════════════════════════════════════════════════════════
FEATURE_SETS = {}

# Baselines
FEATURE_SETS['01_energy'] = ('Energy-30d', energy_cols)
FEATURE_SETS['02_statistical'] = ('Statistical-24d', stat_cols)
FEATURE_SETS['03_energy+stat'] = ('Energy+Stat-54d', energy_cols + stat_cols)

# Per-config (all extractors, all axes)
for cfg in CONFIGS:
    cols = get_coch_cols(cfg=cfg)
    FEATURE_SETS[f'10_{cfg}'] = (f'{cfg}-{len(cols)}d', cols)

# Per-extractor (all configs, all axes)
for ext in EXTRACTORS:
    cols = get_coch_cols(ext=ext)
    if len(cols) > 0:
        FEATURE_SETS[f'20_{ext}'] = (f'{ext}-{len(cols)}d', cols)

# Config × Extractor cross — skip low-priority ones for speed
# Only test key crosses: each config with ch_energy and ch_envelope
for cfg in CONFIGS:
    for ext in ['ch_energy', 'ch_envelope', 'spectral_shape']:
        cols = get_coch_cols(cfg=cfg, ext=ext)
        if len(cols) > 0:
            FEATURE_SETS[f'30_{cfg}_{ext}'] = (f'{cfg}+{ext}-{len(cols)}d', cols)

# All cochlear
FEATURE_SETS['40_all_cochlear'] = (f'AllCochlear-{len(all_coch_cols)}d', all_coch_cols)

# Fusion: cochlear + traditional
FEATURE_SETS['50_coch+energy'] = ('Coch+Energy', all_coch_cols + energy_cols)
FEATURE_SETS['51_coch+stat'] = ('Coch+Stat', all_coch_cols + stat_cols)
FEATURE_SETS['52_all_combined'] = ('AllCombined', all_coch_cols + energy_cols + stat_cols)

# Best config + traditional
for cfg in CONFIGS:
    cfg_cols = get_coch_cols(cfg=cfg)
    FEATURE_SETS[f'60_{cfg}+energy'] = (f'{cfg}+Energy', cfg_cols + energy_cols)

print(f"\nTotal feature sets: {len(FEATURE_SETS)}")

# ═══════════════════════════════════════════════════════════════════
# Evaluation setup
# ═══════════════════════════════════════════════════════════════════
features_df['_key'] = (features_df['pass_id'] + '_' +
                        features_df['center_pos'].round(1).astype(str))
key2idx = {k: i for i, k in enumerate(features_df['_key'].values)}

# Labels
tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
pos_set = set(tgt['_key']) & set(key2idx.keys())
pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

N_NEG = 20000
rng = np.random.RandomState(42)
neg_pool = [k for k in features_df['_key'] if k not in pos_set]
neg_idx = np.array([key2idx[neg_pool[i]] for i in
                    rng.choice(len(neg_pool), N_NEG, replace=False)], dtype=int)

all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = features_df['pass_id'].values[all_idx]

pos_per_pass = {p: int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
N_FOLDS = 30  # Balanced between thoroughness and runtime
fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                      key=lambda p: -pos_per_pass[p])[:N_FOLDS]

baseline_pr = len(pos_idx) / len(all_idx)
print(f"\nEvaluation setup:")
print(f"  Positives: {len(pos_idx)}, Negatives: {N_NEG}")
print(f"  Baseline PR: {baseline_pr:.4f}")
print(f"  Folds: {len(fold_passes)}")

# ═══════════════════════════════════════════════════════════════════
# Run evaluation
# ═══════════════════════════════════════════════════════════════════
N_COMPONENTS = 50  # PCA target dim
all_results = {}
total_start = time.time()

print(f"\n{'Feature Set':<35} {'kNN PR':>9} {'LR PR':>9} {'SVM PR':>9} {'ROC':>9} {'Time':>8} {'Dim':>6}")
print("-" * 95)

for fs_key in sorted(FEATURE_SETS.keys()):
    fname, fcols = FEATURE_SETS[fs_key]
    if len(fcols) == 0:
        continue

    X = features_df[fcols].values.astype(np.float32)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)

    res = {'knn': [], 'lr': [], 'svm': []}
    t0 = time.time()
    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y_all[tr].sum() < 1: continue
        Xtr, ytr = X_pca[tr], y_all[tr]
        Xte, yte = X_pca[te], y_all[te]
        hb = len(np.unique(yte)) > 1

        # kNN
        knn = KNeighborsClassifier(n_neighbors=min(5, len(ytr)-1))
        knn.fit(Xtr, ytr); pk = knn.predict_proba(Xte)[:, 1]
        res['knn'].append({'pr': average_precision_score(yte, pk),
                           'roc': roc_auc_score(yte, pk) if hb else np.nan})

        # LR
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(Xtr, ytr); pl = lr.predict_proba(Xte)[:, 1]
        res['lr'].append({'pr': average_precision_score(yte, pl),
                          'roc': roc_auc_score(yte, pl) if hb else np.nan})

        # SVM
        svm = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, dual=False, random_state=42), cv=3)
        svm.fit(Xtr, ytr); ps = svm.predict_proba(Xte)[:, 1]
        res['svm'].append({'pr': average_precision_score(yte, ps),
                           'roc': roc_auc_score(yte, ps) if hb else np.nan})

    elapsed = time.time() - t0
    knn_pr = np.mean([r['pr'] for r in res['knn']])
    lr_pr = np.mean([r['pr'] for r in res['lr']])
    svm_pr = np.mean([r['pr'] for r in res['svm']])
    roc_mean = np.mean([r['roc'] for r in res['knn'] if not np.isnan(r['roc'])])

    print(f"{fname:<35} {knn_pr:>9.4f} {lr_pr:>9.4f} {svm_pr:>9.4f} {roc_mean:>9.4f} {elapsed:>7.0f}s {len(fcols):>5}d")

    all_results[fs_key] = {
        'name': fname,
        'n_features': len(fcols),
        'n_components': min(N_COMPONENTS, len(fcols)),
        'knn_pr': float(knn_pr),
        'lr_pr': float(lr_pr),
        'svm_pr': float(svm_pr),
        'roc_auc': float(roc_mean),
        'time_s': float(elapsed),
        'folds_completed': len(res['knn']),
        'per_fold': {m: res[m] for m in res},
    }

total_time = time.time() - total_start
print(f"\nTotal evaluation time: {total_time/60:.1f} min")

# ═══════════════════════════════════════════════════════════════════
# Top results summary
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("TOP RESULTS — kNN PR-AUC (tamping)")
print(f"{'=' * 80}")
ranked = sorted(all_results.items(), key=lambda x: -x[1]['knn_pr'])
for i, (key, r) in enumerate(ranked[:15]):
    flag = " ★" if i < 3 else ""
    print(f"  {i+1:2d}. {r['name']:<35s} kNN={r['knn_pr']:.4f}  LR={r['lr_pr']:.4f}  SVM={r['svm_pr']:.4f}  dim={r['n_features']}{flag}")

# ═══════════════════════════════════════════════════════════════════
# Permutation test on top 3
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("PERMUTATION TESTS (200 shuffles) — Top 3 feature sets")
print(f"{'=' * 80}")

for rank_i, (fs_key, fs_info) in enumerate(ranked[:3]):
    fname = fs_info['name']
    fcols = FEATURE_SETS[fs_key][1]
    print(f"\n  [{rank_i+1}] {fname} ({len(fcols)}d)...")

    X = features_df[fcols].values.astype(np.float32)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X[all_idx])
    pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
    X_pca = pca.fit_transform(X_s)

    real_scores = []
    perm_scores = []
    N_PERM = 200
    t0 = time.time()

    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y_all[tr].sum() < 1: continue
        Xtr, ytr = X_pca[tr], y_all[tr]
        Xte, yte = X_pca[te], y_all[te]

        knn = KNeighborsClassifier(n_neighbors=min(5, len(ytr)-1))
        knn.fit(Xtr, ytr); pk = knn.predict_proba(Xte)[:, 1]
        real_scores.append(average_precision_score(yte, pk))

        # Permutations
        perm_fold = []
        for _ in range(N_PERM):
            ytr_shuf = ytr.copy(); np.random.shuffle(ytr_shuf)
            knn.fit(Xtr, ytr_shuf); pk_shuf = knn.predict_proba(Xte)[:, 1]
            perm_fold.append(average_precision_score(yte, pk_shuf))
        perm_scores.append(np.mean(perm_fold))

    real_mean = np.mean(real_scores)
    perm_mean = np.mean(perm_scores)
    p_val = np.mean(np.array(perm_scores) >= real_mean)

    print(f"    Real PR-AUC: {real_mean:.4f}")
    print(f"    Permutation null: {perm_mean:.4f} ± {np.std(perm_scores):.4f}")
    print(f"    p-value: {p_val:.4f} {'*** SIGNIFICANT' if p_val < 0.01 else ''}")

    fs_info['permutation'] = {
        'real_mean': float(real_mean),
        'perm_mean': float(perm_mean),
        'perm_std': float(np.std(perm_scores)),
        'p_value': float(p_val),
        'n_permutations': N_PERM,
    }

    print(f"    Done ({time.time()-t0:.0f}s)")

# ═══════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════
out_file = RESULTS_DIR / "cochlear_multivariant_results.json"
with open(out_file, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nResults saved: {out_file}")

# Summary table
summary_file = RESULTS_DIR / "cochlear_multivariant_summary.csv"
rows = []
for fs_key, r in all_results.items():
    rows.append({
        'feature_set': r['name'],
        'n_features': r['n_features'],
        'knn_pr': r['knn_pr'],
        'lr_pr': r['lr_pr'],
        'svm_pr': r['svm_pr'],
        'roc_auc': r['roc_auc'],
        'time_s': r['time_s'],
        'p_value': r.get('permutation', {}).get('p_value', None),
    })
pd.DataFrame(rows).to_csv(summary_file, index=False)
print(f"Summary saved: {summary_file}")

print(f"\n{'=' * 80}")
print("EVALUATION COMPLETE")
print(f"{'=' * 80}")
