"""
Cochlear Feature FUSION Baseline — Energy (600d) + Cochlear (384d) → RF LOPO.
Compares:
  (A) Energy-only (600d PSD/DWT) — existing baseline
  (B) Cochlear-only (384d GammaTone) — new
  (C) Fusion (984d = 600d + 384d) — proposed

Usage:
    python src/cochlear_fusion_baseline.py
"""
import sys, os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
EXIST_DIR = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"
COCH_DIR = WORKSPACE / "data_processed/features_cochlear/windows/250"
LABELS_PATH = WORKSPACE / "experiments/data/labels_strict90.csv"
OUTPUT_DIR = WORKSPACE / "experiments/results/cochlear_baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCALE = 250

# ── Load features ──────────────────────────────────────────────────────────
exist_seq = np.load(EXIST_DIR / "feature_vectors_seq.npz")['vectors']    # (1365, 600)
exist_summ = np.load(EXIST_DIR / "feature_vectors_summary.npz")['vectors']  # (1365, 240)
coch_seq = np.load(COCH_DIR / "feature_vectors_seq.npz")['vectors']      # (1365, 960)
coch_summ = np.load(COCH_DIR / "feature_vectors_summary.npz")['vectors']   # (1365, 384)

# Load cochlear metadata (has correct window count and pass_ids)
coch_meta = pd.read_csv(COCH_DIR / "features_windows_meta.csv")
print(f"  Cochlear windows:    {len(coch_meta)}")

# Use cochlear metadata for window matching (same windows in both feature sets)
manifest_250 = coch_meta

print("=" * 60)
print("COCHLEAR FUSION BASELINE — Energy + GammaTone → RF LOPO")
print("=" * 60)
print(f"Features:")
print(f"  Energy (existing):   {exist_summ.shape} summary / {exist_seq.shape} seq")
print(f"  Cochlear (new):      {coch_summ.shape} summary / {coch_seq.shape} seq")
print(f"  Windows:             {len(manifest_250)}")

# ── Load labels and match ──────────────────────────────────────────────────
labels_all = pd.read_csv(LABELS_PATH)

# Both feature sets have the same 1,365 windows in the same order (same extraction pipeline).
# Use cochlear metadata for pass_ids, match to labels by center_pos.
n_windows = min(len(exist_summ), len(coch_summ), len(manifest_250))
print(f"\nUsing {n_windows} aligned windows (energy={len(exist_summ)}, coch={len(coch_summ)}, meta={len(manifest_250)})")

pass_ids_list = []
y_labels = []

for idx in range(n_windows):
    row = manifest_250.iloc[idx]
    pid = row['pass_id']
    cpos = row['center_pos']

    # Find label
    lm = labels_all[
        (labels_all['pass_id'] == pid) &
        (abs(labels_all['center_pos'] - cpos) <= 20)
    ]
    if len(lm) > 0:
        best = lm.iloc[(lm['center_pos'] - cpos).abs().argmin()]
        y_labels.append(best['label'])
        pass_ids_list.append(pid)
    else:
        y_labels.append(0)  # No maintenance event
        pass_ids_list.append(pid)

y = np.array(y_labels)
pass_ids_arr = np.array(pass_ids_list)

print(f"Label matching: {len(y)} windows")
print(f"Label distribution (all): {dict(sorted(zip(*np.unique(y, return_counts=True))))}")

# Binary: point_replacement (label==1) vs all others
# Check what label values correspond to point_replacement
non_zero_labels = y[y > 0]
if len(non_zero_labels) > 0:
    unique_nonzero = np.unique(non_zero_labels)
    print(f"Non-zero labels present: {unique_nonzero}")
    # For the Panhandle region, label=1 likely = point_replacement
    y_binary = (y == 1).astype(int)
else:
    y_binary = (y > 0).astype(int)

print(f"Binary classification (label==1): {y_binary.sum()} positive / {len(y_binary)} total ({y_binary.mean()*100:.1f}%)")

# ── Feature matrices ───────────────────────────────────────────────────────
X_energy = exist_summ[:n_windows]   # 240d summary features
X_coch = coch_summ[:n_windows]       # 384d summary features
X_fusion = np.hstack([X_energy, X_coch])     # 624d fused features

print(f"\nFeature matrices:")
print(f"  Energy-only:  {X_energy.shape}")
print(f"  Cochlear-only: {X_coch.shape}")
print(f"  Fusion:        {X_fusion.shape}")

# ── LOPO evaluation ────────────────────────────────────────────────────────
def evaluate_lopo(X, y, pass_ids, label="model"):
    """Leave-One-Pass-Out cross-validation with RF."""
    logo = LeaveOneGroupOut()
    results = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=pass_ids)):
        test_pass = pass_ids[test_idx[0]]
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        n_pos_test = y_test.sum()
        n_pos_train = y_train.sum()

        if n_pos_test == 0 or n_pos_train == 0:
            results.append({
                'fold': fold_idx, 'test_pass': str(test_pass),
                'n_test': len(y_test), 'n_pos_test': int(n_pos_test),
                'n_pos_train': int(n_pos_train), 'pr_auc': np.nan,
                'status': 'skip'
            })
            continue

        rf = RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=2,
            class_weight='balanced', random_state=42, n_jobs=-1
        )
        rf.fit(X_train, y_train)
        y_proba = rf.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)

        results.append({
            'fold': fold_idx, 'test_pass': str(test_pass),
            'n_test': len(y_test), 'n_pos_test': int(n_pos_test),
            'n_pos_train': int(n_pos_train), 'pr_auc': float(pr_auc),
            'status': 'ok'
        })

    valid = [r for r in results if r['status'] == 'ok']
    aucs = [r['pr_auc'] for r in valid]
    return {
        'folds': results,
        'n_evaluable': len(valid),
        'n_total': len(results),
        'mean_pr_auc': float(np.mean(aucs)) if aucs else np.nan,
        'std_pr_auc': float(np.std(aucs)) if aucs else np.nan,
        'min_pr_auc': float(np.min(aucs)) if aucs else np.nan,
        'max_pr_auc': float(np.max(aucs)) if aucs else np.nan,
        'pr_auc_list': [float(x) for x in aucs],
    }

print(f"\n{'='*60}")
print(f"Running LOPO evaluation...")
print(f"{'='*60}")

res_energy = evaluate_lopo(X_energy, y_binary, pass_ids_arr, "Energy-240d")
res_coch = evaluate_lopo(X_coch, y_binary, pass_ids_arr, "Cochlear-384d")
res_fusion = evaluate_lopo(X_fusion, y_binary, pass_ids_arr, "Fusion-624d")

# ── Print comparison ───────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"COMPARISON: Energy vs Cochlear vs Fusion")
print(f"{'='*60}")

for name, res in [("Energy-240d (PSD/DWT)", res_energy),
                   ("Cochlear-384d (GammaTone)", res_coch),
                   ("Fusion-624d (Energy+Coch)", res_fusion)]:
    print(f"\n{name}:")
    print(f"  Evaluable folds: {res['n_evaluable']}/{res['n_total']}")
    print(f"  Mean PR-AUC:     {res['mean_pr_auc']:.4f}")
    print(f"  Std PR-AUC:      {res['std_pr_auc']:.4f}")
    print(f"  Min PR-AUC:      {res['min_pr_auc']:.4f}")
    print(f"  Max PR-AUC:      {res['max_pr_auc']:.4f}")
    if res['pr_auc_list']:
        print(f"  Per-fold:        {[f'{x:.4f}' for x in res['pr_auc_list']]}")

# ── Significance ───────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"DELTA ANALYSIS")
print(f"{'='*60}")
delta_fusion = res_fusion['mean_pr_auc'] - res_energy['mean_pr_auc']
delta_coch = res_coch['mean_pr_auc'] - res_energy['mean_pr_auc']
print(f"  Cochlear vs Energy:  {delta_coch:+.4f}")
print(f"  Fusion vs Energy:    {delta_fusion:+.4f}")

if delta_fusion > 0.01:
    print(f"  >>> Cochlear features ADD VALUE when fused with energy features (+{delta_fusion:.4f})")
elif delta_fusion > -0.01:
    print(f"  >>> Cochlear features are NEUTRAL — similar performance to energy-only")
else:
    print(f"  >>> Cochlear features DEGRADE when fused — need feature selection")

# Detail per fold
print(f"\n{'='*60}")
print(f"PER-FOLD DETAIL (evaluable folds only)")
print(f"{'='*60}")
evaluable_passes = [r['test_pass'] for r in res_energy['folds'] if r['status'] == 'ok']
for i, tp in enumerate(evaluable_passes):
    e_auc = res_energy['pr_auc_list'][i]
    c_auc = res_coch['pr_auc_list'][i]
    f_auc = res_fusion['pr_auc_list'][i]
    best = max(e_auc, c_auc, f_auc)
    markers = []
    if e_auc == best: markers.append('E')
    if c_auc == best: markers.append('C')
    if f_auc == best: markers.append('F')
    print(f"  {tp}: E={e_auc:.4f}  C={c_auc:.4f}  F={f_auc:.4f}  best={'/'.join(markers)}")

# ── Save ────────────────────────────────────────────────────────────────────
all_results = {
    'scale': f'{SCALE}m',
    'n_windows': int(len(y_binary)),
    'n_positive': int(y_binary.sum()),
    'features': {
        'energy': '240d summary (PSD + DWT + envelope + stats)',
        'cochlear': '384d summary (GammaTone cochleogram 36ch)',
        'fusion': '624d (energy + cochlear concatenated)',
    },
    'energy_only': res_energy,
    'cochlear_only': res_coch,
    'fusion': res_fusion,
    'delta': {
        'cochlear_vs_energy': float(delta_coch),
        'fusion_vs_energy': float(delta_fusion),
    }
}

with open(OUTPUT_DIR / "cochlear_fusion_results.json", 'w') as f:
    json.dump(all_results, f, indent=2, default=str)

print(f"\nResults saved: {OUTPUT_DIR}/cochlear_fusion_results.json")
print("DONE.")
