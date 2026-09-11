"""
Feature component ablation — uses already-extracted cochlear features.
No raw data needed. Tests:
  1. Per-extractor contribution (remove one at a time)
  2. Per-config contribution (single config vs all)
  3. Per-axis contribution (single axis vs tri-axial)
  4. Channel count effect (subset channels within a config)
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("COCHLEAR FEATURE ABLATION STUDY")
print("=" * 70)

# ── Load ──
print("\n[1] Loading data...")
df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")
print(f"  Features: {df.shape}")

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']

def get_cols(cfg=None, ext=None, axis=None, ch_range=None):
    """Filter feature columns by config, extractor, axis, channel range."""
    cols = []
    for c in df.columns:
        if c in ('pass_id', 'center_pos', '_key'): continue
        # Config match
        matched_cfg = None
        for cn in CONFIGS:
            if c.startswith(cn + '_'):
                matched_cfg = cn; break
        if cfg is not None and matched_cfg != cfg: continue
        if matched_cfg is None: continue

        remainder = c[len(matched_cfg)+1:]
        # Extractor match
        if ext is not None and not remainder.startswith(ext): continue
        # Axis match
        if axis is not None:
            parts = remainder.split('_')
            if parts[0] != axis: continue
        # Channel range
        if ch_range is not None:
            # Extract channel number from end of column name
            import re
            nums = re.findall(r'\d+', c)
            if nums:
                ch_num = int(nums[-1])
                if ch_num >= ch_range: continue
        cols.append(c)
    return sorted(cols)

# ── Labels ──
df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
key2idx = {k: i for i, k in enumerate(df['_key'].values)}
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(key2idx.keys())

rng = np.random.RandomState(42)
neg_keys = list(set(df['_key']) - pos_set)
neg_keys = rng.choice(neg_keys, min(len(neg_keys), len(pos_set)*3), replace=False)

all_keys = list(pos_set) + list(neg_keys)
all_idx = np.array([key2idx[k] for k in all_keys], dtype=np.intp)
y = np.array([1]*len(pos_set) + [0]*len(neg_keys))
pass_arr = df['pass_id'].values[all_idx]

ppp = {p: int(y[pass_arr==p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:25]
print(f"  Pos={y.sum()} Neg={(1-y).sum()} Folds={len(fold_passes)}")

# ═══════════════════════════════════════════════════════════════════
# Experiment definitions
# ═══════════════════════════════════════════════════════════════════

EXPERIMENTS = {}

# 1. Per-extractor (solo)
for ext in EXTRACTORS:
    EXPERIMENTS[f'solo_{ext}'] = get_cols(ext=ext)

# 2. Remove-one (ablation)
all_coch = get_cols()
for ext in EXTRACTORS:
    remaining = [c for c in all_coch if not any(c.startswith(cfg+'_'+ext) for cfg in CONFIGS)]
    EXPERIMENTS[f'remove_{ext}'] = remaining

# 3. Per-config
for cfg in CONFIGS:
    EXPERIMENTS[f'config_{cfg}'] = get_cols(cfg=cfg)

# 4. Per-axis
for ax in ['x', 'y', 'z']:
    EXPERIMENTS[f'axis_{ax}'] = get_cols(axis=ax)

# 5. Channel subsets (within coch_wide, using ch_envelope)
# coch_wide ch_envelope: 24ch × 3 stats = 72d per axis → 216d total
for n_ch in [4, 8, 12, 16]:
    EXPERIMENTS[f'wide_env_{n_ch}ch'] = get_cols(cfg='coch_wide', ext='ch_envelope', ch_range=n_ch)

# 6. All (reference)
EXPERIMENTS['AllCochlear-846d'] = all_coch

# ═══════════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════════
print(f"\n[2] Running {len(EXPERIMENTS)} ablation experiments (XGBoost, 25-fold)...")

results = {}
for ei, (ename, ecols) in enumerate(EXPERIMENTS.items()):
    if len(ecols) == 0:
        continue
    t0 = time.time()
    X = df[ecols].values.astype(np.float32)[all_idx]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler(); X_s = scaler.fit_transform(X)
    pca = PCA(n_components=min(50, len(ecols)), random_state=42); X_pca = pca.fit_transform(X_s)

    scores = []
    for tp in fold_passes:
        te = pass_arr == tp; tr = ~te
        if te.sum() < 2 or y[tr].sum() < 1: continue
        Xtr, ytr = X_pca[tr], y[tr]; Xte, yte = X_pca[te], y[te]
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=(len(ytr)-ytr.sum())/max(ytr.sum(),1),
                              random_state=42, verbosity=0, n_jobs=-1)
        m.fit(Xtr, ytr)
        prob = m.predict_proba(Xte)[:,1]
        scores.append(average_precision_score(yte, prob))

    pr = np.mean(scores); pr_std = np.std(scores)
    results[ename] = {'dim': len(ecols), 'pr_mean': float(pr), 'pr_std': float(pr_std),
                       'time_s': round(time.time()-t0, 1)}
    print(f"  [{ei+1}/{len(EXPERIMENTS)}] {ename:<25s} {len(ecols):>4d}d  PR={pr:.4f}±{pr_std:.4f}  [{results[ename]['time_s']:.0f}s]")
    sys.stdout.flush()

# ═══════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("ABLATION SUMMARY")
print(f"{'='*70}")

print(f"\n--- Per-Extractor (solo) ---")
for ext in EXTRACTORS:
    k = f'solo_{ext}'
    if k in results:
        print(f"  {ext:<25s}: {results[k]['dim']:>4d}d  PR={results[k]['pr_mean']:.4f}")

print(f"\n--- Remove-One (drop impact) ---")
ref_pr = results.get('AllCochlear-846d', {}).get('pr_mean', 0)
for ext in EXTRACTORS:
    k = f'remove_{ext}'
    if k in results:
        delta = results[k]['pr_mean'] - ref_pr
        print(f"  drop {ext:<23s}: {results[k]['dim']:>4d}d  PR={results[k]['pr_mean']:.4f}  Δ={delta:+.4f}")

print(f"\n--- Per-Config ---")
for cfg in CONFIGS:
    k = f'config_{cfg}'
    if k in results:
        print(f"  {cfg:<25s}: {results[k]['dim']:>4d}d  PR={results[k]['pr_mean']:.4f}")

print(f"\n--- Per-Axis ---")
for ax in ['x', 'y', 'z']:
    k = f'axis_{ax}'
    if k in results:
        print(f"  {ax}-axis only: {results[k]['dim']:>4d}d  PR={results[k]['pr_mean']:.4f}")

print(f"\n--- Channel Count (coch_wide ch_envelope) ---")
for n_ch in [4,8,12,16]:
    k = f'wide_env_{n_ch}ch'
    if k in results:
        print(f"  {n_ch}ch: {results[k]['dim']:>4d}d  PR={results[k]['pr_mean']:.4f}")

# Save
with open(RESULTS_DIR / "ablation_features.json", 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved: ablation_features.json")
print("DONE.")
