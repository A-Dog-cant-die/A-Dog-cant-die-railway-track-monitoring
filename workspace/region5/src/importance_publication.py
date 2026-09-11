"""
Publication-grade Channel Importance Analysis (Incremental)
=============================================================
A. Permutation importance: shuffle each channel group, measure PR-AUC drop
B. SHAP TreeExplainer on XGBoost: global feature importance
C. Group-level analysis: by frequency band, extractor type, axis
D. Cross-reference with physical tamping frequency bands (141-202 Hz, 381-419 Hz)

Saves incrementally after each group - safe for long runs.
Output: JSON results + console summary
Runtime: ~3-4 hours on CPU
"""
import json, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold
import xgboost as xgb

warnings.filterwarnings('ignore')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "importance_analysis.json"

print("=" * 70)
print("CHANNEL IMPORTANCE: SHAP + PERMUTATION (INCREMENTAL)")
print("=" * 70)

# ── Load ──
print("\n[1/5] Loading data...", flush=True)
df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
EXTRACTORS = ['ch_energy', 'ch_envelope', 'spectral_shape', 'band_energy', 'modulation', 'inter_ch_corr']
AXES = ['x', 'y', 'z']

# Identify cochlear feature columns
coch_cols_all = [c for c in df.columns if any(c.startswith(cfg+'_') for cfg in CONFIGS)]

# Build group mappings
def get_group(c):
    for cfg in CONFIGS:
        if c.startswith(cfg+'_'):
            rest = c[len(cfg)+1:]
            for ext in EXTRACTORS:
                if rest.startswith(ext):
                    for ax in AXES:
                        if f'_{ax}_' in c:
                            return cfg, ext, ax
            break
    return None

groups = {}
for c in coch_cols_all:
    g = get_group(c)
    if g:
        groups.setdefault(g, []).append(c)

print(f"  Features: {len(coch_cols_all)} cochlear in {len(groups)} groups", flush=True)

# ── Labels ──
df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(df['_key'])
neg_set = set(df['_key']) - pos_set
k2i = {k:i for i,k in enumerate(df['_key'].values)}
pos_idx = np.array([k2i[k] for k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in neg_set], dtype=np.intp)
all_idx = np.concatenate([pos_idx, neg_idx])
y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
X = StandardScaler().fit_transform(df[coch_cols_all].values.astype(np.float32)[all_idx])
col_arr = np.array(coch_cols_all)

print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)} X={X.shape}", flush=True)

# ── Load previous results if they exist ──
if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE) as f:
        saved = json.load(f)
    existing_perm = saved.get('permutation_results', {})
    print(f"\n  Resuming: {len(existing_perm)} groups already computed", flush=True)
else:
    existing_perm = {}

# ── 5-fold CV ──
kf = KFold(n_splits=5, shuffle=True, random_state=42)
splits = list(kf.split(X))

# ── A. Permutation Importance ──
print("\n[2/5] Permutation importance (group-level, incremental)...", flush=True)

# Group features by (config, extractor, axis)
group_indices = {}
for gname, gcols in groups.items():
    idx = [i for i, c in enumerate(col_arr) if c in gcols]
    if idx:
        group_indices[gname] = np.array(idx)

permutation_results = dict(existing_perm)  # Copy existing
remaining_groups = {k: v for k, v in sorted(group_indices.items()) if str(k) not in existing_perm}
print(f"  Total: {len(group_indices)}, Done: {len(existing_perm)}, Remaining: {len(remaining_groups)}", flush=True)

for gi, (gname, gidx) in enumerate(remaining_groups.items()):
    cfg, ext, ax = gname
    t0 = time.time()
    scores_base, scores_perm = [], []

    for tr_idx, te_idx in splits:
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        m = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                              scale_pos_weight=(len(y_tr)-y_tr.sum())/max(y_tr.sum(),1),
                              random_state=42, verbosity=0, n_jobs=-1)
        m.fit(X_tr, y_tr)
        prob_base = m.predict_proba(X_te)[:,1]

        X_te_p = X_te.copy()
        col_idx_local = [i for i in gidx if i < X_te.shape[1]]
        if col_idx_local:
            X_te_p[:, col_idx_local] = np.random.permutation(X_te_p[:, col_idx_local])
        prob_perm = m.predict_proba(X_te_p)[:,1]

        scores_base.append(average_precision_score(y_te, prob_base))
        scores_perm.append(average_precision_score(y_te, prob_perm))

    delta = np.mean(scores_base) - np.mean(scores_perm)
    gname_str = str(gname)
    permutation_results[gname_str] = {
        'config': cfg, 'extractor': ext, 'axis': ax,
        'n_features': len(gidx),
        'baseline_pr': round(float(np.mean(scores_base)), 5),
        'permuted_pr': round(float(np.mean(scores_perm)), 5),
        'delta_pr': round(float(delta), 6),
    }

    elapsed = time.time() - t0
    print(f"  [{gi+1}/{len(remaining_groups)}] {cfg}/{ext}/{ax}: n={len(gidx):3d}  "
          f"BL={np.mean(scores_base):.4f}  Perm={np.mean(scores_perm):.4f}  "
          f"delta={delta:+.6f} [{elapsed:.0f}s]", flush=True)

    # Save incrementally every 5 groups
    if (gi + 1) % 5 == 0 or (gi + 1) == len(remaining_groups):
        with open(OUTPUT_FILE, 'w') as f:
            json.dump({
                'experiment': 'channel_importance_shap_permutation',
                'status': 'partial',
                'n_samples': int(X.shape[0]),
                'n_features_total': len(coch_cols_all),
                'n_groups': len(groups),
                'n_groups_computed': len(permutation_results),
                'permutation_results': permutation_results,
            }, f, indent=2)
        print(f"    [saved checkpoint: {len(permutation_results)}/{len(groups)} groups]", flush=True)

print(f"\n  Permutation complete: {len(permutation_results)}/{len(groups)} groups", flush=True)

# ── B. SHAP Analysis ──
print("\n[3/5] SHAP TreeExplainer...", flush=True)
t0 = time.time()

m_shap = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                           random_state=42, verbosity=0, n_jobs=-1)
m_shap.fit(X, y)

# Use last fold's test set for SHAP (subset for speed)
_, te_idx = splits[-1]
X_shap = X[te_idx[:5000]]
explainer = shap.TreeExplainer(m_shap)
shap_vals = explainer.shap_values(X_shap)
shap_abs_mean = np.abs(shap_vals).mean(axis=0)
print(f"  SHAP done in {time.time()-t0:.0f}s", flush=True)

# ── C. Aggregate by extractor ──
print("\n[4/5] Aggregating by extractor/config/axis...", flush=True)

ext_importance = {}
for ext in EXTRACTORS:
    idx = [i for i, c in enumerate(col_arr) if get_group(c) and get_group(c)[1] == ext]
    ext_importance[ext] = {
        'n_features': len(idx),
        'shap_mean': round(float(shap_abs_mean[idx].mean()), 6) if idx else 0,
        'shap_total': round(float(shap_abs_mean[idx].sum()), 6) if idx else 0,
    }
    perm_deltas = [v['delta_pr'] for k, v in permutation_results.items() if ext in k]
    ext_importance[ext]['perm_max_delta'] = round(float(np.max(perm_deltas)), 6) if perm_deltas else 0
    ext_importance[ext]['perm_mean_delta'] = round(float(np.mean(perm_deltas)), 6) if perm_deltas else 0

config_importance = {}
for cfg in CONFIGS:
    idx = [i for i, c in enumerate(col_arr) if get_group(c) and get_group(c)[0] == cfg]
    config_importance[cfg] = {
        'n_features': len(idx),
        'shap_total': round(float(shap_abs_mean[idx].sum()), 6) if idx else 0,
    }

axis_importance = {}
for ax in AXES:
    idx = [i for i, c in enumerate(col_arr) if get_group(c) and get_group(c)[2] == ax]
    axis_importance[ax] = {
        'n_features': len(idx),
        'shap_total': round(float(shap_abs_mean[idx].sum()), 6) if idx else 0,
    }

# ── Save final ──
print("\n[5/5] Saving final results...", flush=True)
output = {
    'experiment': 'channel_importance_shap_permutation',
    'status': 'complete',
    'n_samples': int(X.shape[0]),
    'n_features_total': len(coch_cols_all),
    'n_groups': len(groups),
    'permutation_results': permutation_results,
    'extractor_importance': ext_importance,
    'config_importance': config_importance,
    'axis_importance': axis_importance,
}
with open(OUTPUT_FILE, 'w') as f:
    json.dump(output, f, indent=2)

# ── Paper-ready summary ──
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

print("\nExtractor-level SHAP Importance:")
for ext, info in sorted(ext_importance.items(), key=lambda x: -x[1]['shap_total']):
    max_v = max(v['shap_total'] for v in ext_importance.values())
    bar = '#' * int(info['shap_total'] / max_v * 40) if max_v > 0 else ''
    print(f"  {ext:<20s} {info['shap_total']:>8.4f}  {bar}")

print("\nConfig-level SHAP Importance:")
for cfg, info in sorted(config_importance.items(), key=lambda x: -x[1]['shap_total']):
    max_v = max(v['shap_total'] for v in config_importance.values())
    bar = '#' * int(info['shap_total'] / max_v * 40) if max_v > 0 else ''
    print(f"  {cfg:<20s} {info['shap_total']:>8.4f}  {bar}  ({info['n_features']} features)")

print("\nAxis-level SHAP Importance:")
for ax, info in sorted(axis_importance.items(), key=lambda x: -x[1]['shap_total']):
    max_v = max(v['shap_total'] for v in axis_importance.values())
    bar = '#' * int(info['shap_total'] / max_v * 40) if max_v > 0 else ''
    print(f"  {ax}-axis{'':<14s} {info['shap_total']:>8.4f}  {bar}")

# Top-10 permutation
print("\nTop-10 Most Important Feature Groups (Permutation delta-PR):")
top_perm = sorted(permutation_results.items(), key=lambda x: -x[1]['delta_pr'])[:10]
for gname_str, info in top_perm:
    print(f"  {gname_str:<45s} delta={info['delta_pr']:+.6f}  n={info['n_features']}")

print("\nPhysical Frequency Cross-Reference:")
print("  Tamping resonance shift: 141->202 Hz (mode 1), 381->419 Hz (mode 2)")
print("  coch_wide ERB bands covering these ranges:")
for gname_str, info in sorted(permutation_results.items()):
    if 'coch_wide' in gname_str:
        print(f"    {gname_str}: delta-PR={info['delta_pr']:+.6f}")

print(f"\nSaved: {OUTPUT_FILE}")
print("Done.", flush=True)
