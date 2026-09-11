"""
Time-Frequency Baselines vs GammaTone Cochlear — Fair Comparison
================================================================
Same XGBoost, same LOPO folds, same labels, different feature sets:
  - STFT (mel-scale, 192d)
  - MFCC + deltas (165d)
  - DWT (63d)
  - STFT+MFCC+DWT combined (420d)
  - Traditional Energy+Stat (54d)
  - GammaTone Cochlear-846d (reference)
  - z_ch_envelope-144d (compact cochlear)

Output: JSON + console summary
Runtime: ~20-30 min
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

warnings.filterwarnings('ignore')

WS = Path("d:/RAILWAY/workspace/region5")
RESULTS_DIR = WS / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TIME-FREQUENCY vs GAMMATONE COCHLEAR — FAIR COMPARISON")
print("=" * 70)

# ── Load ──
print("\n[1/4] Loading data...", flush=True)
coch_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
tf_df = pd.read_parquet(WS / "data_processed/features_tf_fast.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
coch_all = [c for c in coch_df.columns if any(c.startswith(cfg+'_') for cfg in CONFIGS)]
env_cols = [c for c in coch_all if 'ch_envelope' in c and '_z_' in c]  # z_ch_envelope
energy_cols = [c for c in coch_df.columns if '_energy' in c and c not in coch_all]
stat_cols = [c for c in coch_df.columns if any(c.endswith(s) for s in
    ['_mean','_std','_skew','_kurt','_min','_max','_rms','_ptp']) and c not in coch_all]
energy_stat = energy_cols + stat_cols

# TF feature groups
tf_feat_cols = [c for c in tf_df.columns if c not in ['pass_id','center_pos']]
stft_cols = [c for c in tf_feat_cols if 'stft' in c.lower()]
mfcc_cols = [c for c in tf_feat_cols if 'mfcc' in c.lower()]
dwt_cols = [c for c in tf_feat_cols if 'dwt' in c.lower()]
tf_all = stft_cols + mfcc_cols + dwt_cols

FEATURE_SETS = {
    'Cochlear-846d': coch_all,
    'z_ch_envelope-144d': env_cols,
    'Energy+Stat-54d': energy_stat,
    'STFT-mel-192d': stft_cols,
    'MFCC-165d': mfcc_cols,
    'DWT-63d': dwt_cols,
    'STFT+MFCC+DWT-420d': tf_all,
}

# Merge pass_id + center_pos for alignment
coch_df['_key'] = coch_df['pass_id'] + '_' + coch_df['center_pos'].round(1).astype(str)
tf_df['_key'] = tf_df['pass_id'] + '_' + tf_df['center_pos'].round(1).astype(str)

# Labels
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(coch_df['_key'])
neg_set = set(coch_df['_key']) - pos_set
k2i_coch = {k:i for i,k in enumerate(coch_df['_key'].values)}
k2i_tf = {k:i for i,k in enumerate(tf_df['_key'].values)}

common_keys = sorted(pos_set | neg_set)
common_keys = [k for k in common_keys if k in k2i_coch and k in k2i_tf]

pos_idx = np.array([k2i_coch[k] for k in common_keys if k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i_coch[k] for k in common_keys if k in neg_set], dtype=np.intp)
all_idx_coch = np.concatenate([pos_idx, neg_idx])
all_idx_tf = np.array([k2i_tf[k] for k in common_keys], dtype=np.intp)
# Reorder TF to match coch
coch_order = list(coch_df['_key'].values[all_idx_coch])
tf_order_map = {k:i for i,k in enumerate(tf_df['_key'].values[all_idx_tf])}
all_idx_tf_reorder = np.array([tf_order_map[k] for k in coch_order], dtype=np.intp)

y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = coch_df['pass_id'].values[all_idx_coch]

print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)} Passes={len(np.unique(pass_arr))}", flush=True)

# ── LOPO folds ──
ppp = {p:int(y[pass_arr==p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p,c in ppp.items() if c>=5], key=lambda p:-ppp[p])[:25]
print(f"  LOPO Folds: {len(fold_passes)}", flush=True)

# ── Run ──
print("\n[2/4] Running XGBoost LOPO comparison...", flush=True)

results = {}
for fs_name, fcols in FEATURE_SETS.items():
    t0 = time.time()
    # Extract features from correct dataframe
    if fs_name in ['STFT-mel-192d', 'MFCC-165d', 'DWT-63d', 'STFT+MFCC+DWT-420d']:
        X_raw = tf_df[fcols].values.astype(np.float32)[all_idx_tf_reorder]
    else:
        X_raw = coch_df[fcols].values.astype(np.float32)[all_idx_coch]

    fold_scores = []
    print(f"\n  {fs_name:<25s} ({X_raw.shape[1]}d) [0/{len(fold_passes)}]", end="", flush=True)

    for fi, tp in enumerate(fold_passes):
        te = pass_arr == tp
        tr = ~te
        if te.sum() < 2 or y[tr].sum() < 1:
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr])
        X_te = scaler.transform(X_raw[te])
        y_tr, y_te = y[tr], y[te]

        pw = (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=pw, random_state=42, verbosity=0, n_jobs=-1)
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        pr = average_precision_score(y_te, prob)
        roc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan
        fold_scores.append({'pr': pr, 'roc': roc})
        print(f"\r  {fs_name:<25s} ({X_raw.shape[1]}d) [{fi+1}/{len(fold_passes)}]", end="", flush=True)

    elapsed = time.time() - t0
    prs = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
    rocs = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
    results[fs_name] = {
        'dim': int(X_raw.shape[1]),
        'pr_mean': round(float(np.mean(prs)), 5) if prs else None,
        'pr_std': round(float(np.std(prs)), 5) if prs else None,
        'roc_mean': round(float(np.mean(rocs)), 5) if rocs else None,
        'n_folds': len(prs),
        'time_s': round(float(elapsed), 1),
    }
    pr_str = f"{np.mean(prs):.4f}" if prs else "N/A"
    print(f"  → PR={pr_str}±{np.std(prs):.4f} [{elapsed:.0f}s]", flush=True)

# ── Save ──
print("\n[3/4] Saving...", flush=True)
output = {
    'experiment': 'time_frequency_vs_cochlear_fair_comparison',
    'n_samples': int(len(y)),
    'n_folds': len(fold_passes),
    'classifier': 'XGBoost (n=300, depth=6, lr=0.1)',
    'validation': 'LOPO 25-fold',
    'results': results,
}
with open(RESULTS_DIR / "tf_vs_cochlear.json", 'w') as f:
    json.dump(output, f, indent=2)

# ── Summary ──
print("\n[4/4] " + "=" * 70)
print("FAIR COMPARISON RESULTS")
print("=" * 70)
print(f"{'Feature Set':<30s} {'Dim':>5s} {'PR-AUC':>10s} {'ROC':>8s}")
print("-" * 60)
# Sort by PR-AUC
sorted_results = sorted(results.items(), key=lambda x: -(x[1]['pr_mean'] or 0))
best_pr = max(v['pr_mean'] for v in results.values() if v['pr_mean'])

for name, info in sorted_results:
    pr_str = f"{info['pr_mean']:.4f}±{info['pr_std']:.4f}" if info['pr_mean'] else "N/A"
    roc_str = f"{info['roc_mean']:.4f}" if info['roc_mean'] else "N/A"
    marker = " ★" if info['pr_mean'] == best_pr else ""
    print(f"  {name:<28s} {info['dim']:>5d} {pr_str:>10s} {roc_str:>8s}{marker}")

# GammaTone vs best TF
coch_pr = results.get('Cochlear-846d', {}).get('pr_mean')
tf_best = max(v['pr_mean'] for k, v in results.items()
              if 'STFT' in k or 'MFCC' in k or 'DWT' in k and v['pr_mean'])
if coch_pr and tf_best:
    print(f"\n>> GammaTone advantage over best T-F method: {coch_pr - tf_best:+.4f} PR-AUC")

print(f"\nSaved: {RESULTS_DIR / 'tf_vs_cochlear.json'}")
print("Done.", flush=True)
