"""
Phase 3b: SHAP Analysis & Channel Importance for Cochlear Features.
Runs on existing data — no re-extraction needed.
Time: ~30-60 min (SHAP TreeExplainer on XGBoost).

Analyses:
  A. Global SHAP feature importance (top-50 features)
  B. Per-extractor importance ranking
  C. Per-frequency-band importance (group by ERB channel)
  D. Per-config importance comparison
  E. Per-axis contribution via SHAP
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PHASE 3b: SHAP ANALYSIS & CHANNEL IMPORTANCE")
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

def get_coch_cols(cfg=None, ext=None, axis=None):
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
            parts = c.split('_')
            axis_found = False
            for ax in AXES:
                if f'_{ax}_' in c:
                    if axis == ax: axis_found = True
                    break
            if not axis_found: continue
        cols.append(c)
    return sorted(cols)

all_coch_cols = get_coch_cols()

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

print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_idx)}", flush=True)

# ── Train XGBoost on all data ──
print("\n[2] Training XGBoost on all cochlear features...", flush=True)
import xgboost as xgb

X = np.nan_to_num(features_df[all_coch_cols].values.astype(np.float32), nan=0.0)
scaler = StandardScaler()
X_s = scaler.fit_transform(X[all_idx])
pca = PCA(n_components=50, random_state=42)
X_pca = pca.fit_transform(X_s)

t0 = time.time()
clf = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=len(neg_idx)/len(pos_idx),
    random_state=42, verbosity=0, n_jobs=-1,
)
clf.fit(X_pca, y_all)
print(f"  Trained in {time.time()-t0:.0f}s", flush=True)


# ═══════════════════════════════════════════════════════════════════
# A: SHAP Analysis (TreeExplainer on raw features, no PCA for interpretability)
# ═══════════════════════════════════════════════════════════════════

print(f"\n[3] SHAP Analysis...", flush=True)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("  WARNING: shap not installed. Install with: pip install shap", flush=True)

if HAS_SHAP:
    # Train without PCA for interpretable SHAP values
    print("  Training interpretable XGBoost (no PCA)...", flush=True)
    clf_raw = xgb.XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,  # Smaller for SHAP speed
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=len(neg_idx)/len(pos_idx),
        random_state=42, verbosity=0, n_jobs=-1,
    )
    clf_raw.fit(X_s, y_all)

    # SHAP on a subsample (SHAP is O(n_features × n_samples))
    n_shap = min(5000, len(all_idx))
    rng = np.random.RandomState(42)
    shap_idx = rng.choice(len(all_idx), size=n_shap, replace=False)
    X_shap = X_s[shap_idx]

    print(f"  Computing SHAP on {n_shap} samples...", flush=True)
    t0 = time.time()
    explainer = shap.TreeExplainer(clf_raw)
    shap_values = explainer.shap_values(X_shap)
    print(f"  SHAP done in {time.time()-t0:.0f}s", flush=True)

    # Mean |SHAP| per feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_ranking = sorted(
        [(all_coch_cols[i], float(mean_shap[i])) for i in range(len(all_coch_cols))],
        key=lambda x: -x[1]
    )

    print(f"\n  Top-30 features by |SHAP|:", flush=True)
    for i, (name, val) in enumerate(shap_ranking[:30]):
        print(f"    {i+1:2d}. {name:<60s} |SHAP|={val:.6f}", flush=True)

    # Group SHAP by extractor
    ext_shap = {}
    for ext in EXTRACTORS:
        ext_cols = get_coch_cols(ext=ext)
        ext_indices = [all_coch_cols.index(c) for c in ext_cols if c in all_coch_cols]
        if ext_indices:
            ext_shap[ext] = float(mean_shap[ext_indices].sum())

    print(f"\n  SHAP by Extractor (total |SHAP|):", flush=True)
    for ext, total in sorted(ext_shap.items(), key=lambda x: -x[1]):
        print(f"    {ext:<25s} Σ|SHAP|={total:.6f}", flush=True)

    # Group SHAP by config
    cfg_shap = {}
    for cfg in CONFIGS:
        cfg_cols = get_coch_cols(cfg=cfg)
        cfg_indices = [all_coch_cols.index(c) for c in cfg_cols if c in all_coch_cols]
        if cfg_indices:
            cfg_shap[cfg] = float(mean_shap[cfg_indices].sum())

    print(f"\n  SHAP by Config (total |SHAP|):", flush=True)
    for cfg, total in sorted(cfg_shap.items(), key=lambda x: -x[1]):
        print(f"    {cfg:<25s} Σ|SHAP|={total:.6f}", flush=True)

    # Group SHAP by axis
    axis_shap = {}
    for axis in AXES:
        axis_indices = []
        for c in all_coch_cols:
            parts = c.split('_')
            for ax in AXES:
                if f'_{ax}_' in c and axis == ax:
                    axis_indices.append(all_coch_cols.index(c))
                    break
        if axis_indices:
            axis_shap[axis] = float(mean_shap[axis_indices].sum())

    print(f"\n  SHAP by Axis (total |SHAP|):", flush=True)
    for axis, total in sorted(axis_shap.items(), key=lambda x: -x[1]):
        print(f"    {axis:<5s} Σ|SHAP|={total:.6f}", flush=True)

    shap_results = {
        'top50_features': shap_ranking[:50],
        'by_extractor': ext_shap,
        'by_config': cfg_shap,
        'by_axis': axis_shap,
        'n_samples': n_shap,
        'n_features': len(all_coch_cols),
    }
else:
    shap_results = None


# ═══════════════════════════════════════════════════════════════════
# B: Permutation Importance (per channel, per extractor, per config)
# ═══════════════════════════════════════════════════════════════════

print(f"\n[4] Permutation Importance Analysis...", flush=True)
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

# Train on PCA features for speed
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y_all, test_size=0.2, random_state=42, stratify=y_all)

clf_perm = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, scale_pos_weight=len(neg_idx)/len(pos_idx),
    random_state=42, verbosity=0, n_jobs=-1,
)
clf_perm.fit(X_train, y_train)
proba_base = clf_perm.predict_proba(X_test)[:, 1]
pr_base = average_precision_score(y_test, proba_base)
print(f"  Baseline PR-AUC: {pr_base:.4f}", flush=True)

# Permutation importance by feature group
perm_results = {}

# By extractor
print(f"\n  --- Permutation by Extractor ---", flush=True)
for ext in EXTRACTORS:
    ext_cols = get_coch_cols(ext=ext)
    ext_indices_in_coch = [all_coch_cols.index(c) for c in ext_cols if c in all_coch_cols]
    if not ext_indices_in_coch: continue
    # Get PCA indices that contribute to these features
    # Use the PCA components to identify which PCA dims are affected
    # Simpler: shuffle the original features, re-PCA, re-train, evaluate
    X_shuffled = X_s.copy()
    rng = np.random.RandomState(42)
    for idx in ext_indices_in_coch:
        X_shuffled[:, idx] = rng.permutation(X_shuffled[:, idx])

    # Re-PCA and re-train
    X_s2 = scaler.fit_transform(X_shuffled[all_idx])
    pca2 = PCA(n_components=50, random_state=42)
    X_pca2 = pca2.fit_transform(X_s2)
    Xt2, Xv2, yt2, yv2 = train_test_split(X_pca2, y_all, test_size=0.2, random_state=42, stratify=y_all)
    clf2 = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, scale_pos_weight=len(neg_idx)/len(pos_idx),
        random_state=42, verbosity=0, n_jobs=-1,
    )
    clf2.fit(Xt2, yt2)
    proba2 = clf2.predict_proba(Xv2)[:, 1]
    pr2 = average_precision_score(yv2, proba2)
    delta = pr_base - pr2
    perm_results[f'shuffle_{ext}'] = {'pr_baseline': float(pr_base), 'pr_shuffled': float(pr2), 'delta': float(delta)}
    print(f"    {ext:<20s} PR={pr2:.4f}, Δ={delta:+.4f} {'***' if delta > 0.01 else '*' if delta > 0.001 else ''}", flush=True)

# By config
print(f"\n  --- Permutation by Config ---", flush=True)
for cfg in CONFIGS:
    cfg_cols = get_coch_cols(cfg=cfg)
    cfg_indices = [all_coch_cols.index(c) for c in cfg_cols if c in all_coch_cols]
    X_shuffled = X_s.copy()
    rng = np.random.RandomState(42)
    for idx in cfg_indices:
        X_shuffled[:, idx] = rng.permutation(X_shuffled[:, idx])

    X_s2 = scaler.fit_transform(X_shuffled[all_idx])
    pca2 = PCA(n_components=50, random_state=42)
    X_pca2 = pca2.fit_transform(X_s2)
    Xt2, Xv2, yt2, yv2 = train_test_split(X_pca2, y_all, test_size=0.2, random_state=42, stratify=y_all)
    clf2 = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, scale_pos_weight=len(neg_idx)/len(pos_idx),
        random_state=42, verbosity=0, n_jobs=-1,
    )
    clf2.fit(Xt2, yt2)
    proba2 = clf2.predict_proba(Xv2)[:, 1]
    pr2 = average_precision_score(yv2, proba2)
    delta = pr_base - pr2
    perm_results[f'shuffle_{cfg}'] = {'pr_baseline': float(pr_base), 'pr_shuffled': float(pr2), 'delta': float(delta)}
    print(f"    {cfg:<20s} PR={pr2:.4f}, Δ={delta:+.4f} {'***' if delta > 0.01 else '*' if delta > 0.001 else ''}", flush=True)

# By axis
print(f"\n  --- Permutation by Axis ---", flush=True)
for axis in AXES:
    axis_indices = []
    for c in all_coch_cols:
        parts = c.split('_')
        for ax in AXES:
            if f'_{ax}_' in c and axis == ax:
                axis_indices.append(all_coch_cols.index(c))
                break
    X_shuffled = X_s.copy()
    rng = np.random.RandomState(42)
    for idx in axis_indices:
        X_shuffled[:, idx] = rng.permutation(X_shuffled[:, idx])

    X_s2 = scaler.fit_transform(X_shuffled[all_idx])
    pca2 = PCA(n_components=50, random_state=42)
    X_pca2 = pca2.fit_transform(X_s2)
    Xt2, Xv2, yt2, yv2 = train_test_split(X_pca2, y_all, test_size=0.2, random_state=42, stratify=y_all)
    clf2 = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, scale_pos_weight=len(neg_idx)/len(pos_idx),
        random_state=42, verbosity=0, n_jobs=-1,
    )
    clf2.fit(Xt2, yt2)
    proba2 = clf2.predict_proba(Xv2)[:, 1]
    pr2 = average_precision_score(yv2, proba2)
    delta = pr_base - pr2
    perm_results[f'shuffle_axis_{axis}'] = {'pr_baseline': float(pr_base), 'pr_shuffled': float(pr2), 'delta': float(delta)}
    print(f"    {axis:<5s} PR={pr2:.4f}, Δ={delta:+.4f} {'***' if delta > 0.01 else '*' if delta > 0.001 else ''}", flush=True)


# ═══════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════

all_results = {
    'metadata': {
        'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
        'n_cochlear_features': len(all_coch_cols),
        'pca_components': 50,
        'has_shap': HAS_SHAP,
    },
    'shap_analysis': shap_results,
    'permutation_importance': perm_results,
}

out_path = RESULTS_DIR / "phase3_importance.json"
with open(out_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved: {out_path}", flush=True)

print(f"\n{'=' * 80}")
print("INTERPRETABILITY SUMMARY")
print(f"{'=' * 80}")

if shap_results:
    print(f"\nSHAP by Extractor:")
    for ext, total in sorted(shap_results['by_extractor'].items(), key=lambda x: -x[1]):
        print(f"  {ext:<25s} Σ|SHAP|={total:.6f}")

    print(f"\nSHAP by Axis:")
    for axis, total in sorted(shap_results['by_axis'].items(), key=lambda x: -x[1]):
        print(f"  {axis:<5s} Σ|SHAP|={total:.6f}")

print(f"\nPermutation Importance (PR-AUC drop when shuffled):")
for name, res in sorted(perm_results.items(), key=lambda x: -x[1]['delta']):
    sig = '***' if res['delta'] > 0.01 else '*' if abs(res['delta']) > 0.001 else 'n.s.'
    print(f"  {name:<30s} Δ={res['delta']:+.4f} {sig}")

print(f"\nDONE.")
