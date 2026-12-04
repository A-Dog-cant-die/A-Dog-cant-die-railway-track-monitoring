"""
Run CWT vs Cochlear comparison using pre-extracted CWT features.
Merge with existing TF comparison results for a complete table.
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
print("CWT (MORLET) vs COCHLEAR vs T-F — COMPLETE COMPARISON")
print("=" * 70)

# ── Load all data ──
print("\n[1] Loading data...")
coch_df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
tf_df = pd.read_parquet(WS / "data_processed/features_tf_fast.parquet")
cwt_df = pd.read_parquet(WS / "data_processed/features_cwt.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

print(f"  Cochlear: {coch_df.shape}")
print(f"  TF (STFT/MFCC/DWT): {tf_df.shape}")
print(f"  CWT: {cwt_df.shape}")

# ── Feature columns ──
CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
coch_all = [c for c in coch_df.columns if any(c.startswith(cfg+'_') for cfg in CONFIGS)]

tf_feat = [c for c in tf_df.columns if c not in ('pass_id','center_pos')]
stft_cols = [c for c in tf_feat if 'stft' in c.lower()]
mfcc_cols = [c for c in tf_feat if 'mfcc' in c.lower()]
dwt_cols = [c for c in tf_feat if 'dwt' in c.lower()]
cwt_feat = [c for c in cwt_df.columns if c not in ('pass_id','center_pos')]

print(f"\n  Cochlear: {len(coch_all)}d  STFT: {len(stft_cols)}d  MFCC: {len(mfcc_cols)}d  DWT: {len(dwt_cols)}d  CWT: {len(cwt_feat)}d")

# ── Merge all ──
coch_df['_key'] = coch_df['pass_id'] + '_' + coch_df['center_pos'].round(1).astype(str)
tf_df['_key'] = tf_df['pass_id'] + '_' + tf_df['center_pos'].round(1).astype(str)
cwt_df['_key'] = cwt_df['pass_id'] + '_' + cwt_df['center_pos'].round(1).astype(str)

merged = coch_df.merge(tf_df[['_key'] + tf_feat], on='_key', how='inner')
merged = merged.merge(cwt_df[['_key'] + cwt_feat], on='_key', how='inner')
print(f"\n  Merged: {len(merged)} windows")

# ── Labels ──
pos_df = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(merged['_key'])
neg_set = set(merged['_key']) - pos_set

k2i = {k: i for i, k in enumerate(merged['_key'].values)}
all_keys = sorted(pos_set | neg_set)
pos_idx = np.array([k2i[k] for k in all_keys if k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in all_keys if k in neg_set], dtype=np.intp)

# Subsample negatives 3:1 for speed
rng = np.random.RandomState(42)
max_neg = len(pos_idx) * 3
if len(neg_idx) > max_neg:
    neg_idx = neg_idx[rng.choice(len(neg_idx), max_neg, replace=False)]

all_idx = np.concatenate([pos_idx, neg_idx])
y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = merged['pass_id'].values[all_idx]

print(f"  Pos={len(pos_idx)} Neg={len(neg_idx)} (3:1) Passes={len(np.unique(pass_arr))}")

# ── LOPO folds ──
ppp = {p: int(y[pass_arr==p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:25]
print(f"  Folds: {len(fold_passes)}")

# ── Feature sets ──
FEATURE_SETS = {
    'CWT-Morlet': cwt_feat,
    'STFT-mel': stft_cols,
    'MFCC': mfcc_cols,
    'DWT': dwt_cols,
    'STFT+MFCC+DWT': stft_cols + mfcc_cols + dwt_cols,
    'STFT+MFCC+DWT+CWT': stft_cols + mfcc_cols + dwt_cols + cwt_feat,
    'Cochlear-846d': coch_all,
    'Cochlear+TF': coch_all + stft_cols + mfcc_cols + dwt_cols,
    'Cochlear+TF+CWT': coch_all + stft_cols + mfcc_cols + dwt_cols + cwt_feat,
}

# Add individual CWT per-axis breakdown
for ax in ['x', 'y', 'z']:
    ax_cwt = [c for c in cwt_feat if c.startswith(f'{ax}_cwt_')]
    if ax_cwt:
        FEATURE_SETS[f'CWT-{ax}-only'] = ax_cwt

print(f"\n[2] Running XGBoost LOPO comparison ({len(FEATURE_SETS)} feature sets)...")
results = {}

for fs_name, fcols in FEATURE_SETS.items():
    if not fcols:
        continue
    t0 = time.time()
    X_raw = merged[fcols].values.astype(np.float32)[all_idx]
    # Handle inf/nan
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_raw = np.clip(X_raw, -1e8, 1e8)

    fold_scores = []
    print(f"\n  {fs_name:<30s} ({X_raw.shape[1]}d) [0/{len(fold_passes)}]", end="", flush=True)

    for fi, tp in enumerate(fold_passes):
        te = pass_arr == tp; tr = ~te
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
        print(f"\r  {fs_name:<30s} ({X_raw.shape[1]}d) [{fi+1}/{len(fold_passes)}]", end="", flush=True)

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

# ── Summary ──
print(f"\n[3] " + "=" * 70)
print("COMPLETE COMPARISON — All Methods (XGBoost LOPO)")
print("=" * 70)
print(f"{'Method':<35s} {'Dim':>5s} {'PR-AUC':>10s} {'ROC-AUC':>8s}")
print("-" * 65)

sorted_results = sorted(results.items(), key=lambda x: -(x[1]['pr_mean'] or 0))
best_pr = max(v['pr_mean'] for v in results.values() if v['pr_mean'])

for name, info in sorted_results:
    pr_str = f"{info['pr_mean']:.4f}±{info['pr_std']:.4f}" if info['pr_mean'] else "N/A"
    roc_str = f"{info['roc_mean']:.4f}" if info['roc_mean'] else "N/A"
    marker = " ★" if info['pr_mean'] == best_pr else ""
    print(f"  {name:<33s} {info['dim']:>5d} {pr_str:>10s} {roc_str:>8s}{marker}")

# ── Key comparisons ──
print(f"\n--- Key Insights ---")
coch_pr = results.get('Cochlear-846d', {}).get('pr_mean')
cwt_pr = results.get('CWT-Morlet', {}).get('pr_mean')
tf_pr = results.get('STFT+MFCC+DWT', {}).get('pr_mean')
tf_cwt_pr = results.get('STFT+MFCC+DWT+CWT', {}).get('pr_mean')
coch_cwt_pr = results.get('Cochlear+TF+CWT', {}).get('pr_mean')

if coch_pr and cwt_pr:
    print(f"  Cochlear vs CWT:        Δ = {coch_pr - cwt_pr:+.4f}")
if coch_pr and tf_pr:
    print(f"  Cochlear vs TF-all:     Δ = {coch_pr - tf_pr:+.4f}")
if tf_cwt_pr and tf_pr:
    print(f"  TF with CWT vs without: Δ = {tf_cwt_pr - tf_pr:+.4f}")
if coch_cwt_pr and coch_pr:
    print(f"  Coch+TF+CWT vs Coch:    Δ = {coch_cwt_pr - coch_pr:+.4f}")

# ── Per-axis CWT ──
print(f"\n--- Per-Axis CWT ---")
for ax in ['x', 'y', 'z']:
    key = f'CWT-{ax}-only'
    if key in results:
        print(f"  {key}: PR={results[key]['pr_mean']:.4f}")

# ── Save ──
output = {
    'experiment': 'cwt_vs_cochlear_vs_tf_complete',
    'n_samples': int(len(y)),
    'n_folds': len(fold_passes),
    'classifier': 'XGBoost (n=300, depth=6, lr=0.1)',
    'validation': 'LOPO 25-fold',
    'results': results,
}
with open(RESULTS_DIR / "complete_tf_cwt_comparison.json", 'w') as f:
    json.dump(output, f, indent=2)
print(f"\nSaved: complete_tf_cwt_comparison.json")
print("DONE.")
