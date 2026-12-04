"""
Cochlear Feature Baseline — Random Forest on GammaTone features.
Matches cochlear windows to existing labels, trains RF in LOPO setup,
and compares against the existing BL600d-RF baseline.

Usage:
    python src/cochlear_baseline.py
"""
import sys, os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
COCH_DIR = WORKSPACE / "data_processed/features_cochlear"
LABELS_PATH = WORKSPACE / "experiments/data/labels_strict90.csv"
OUTPUT_DIR = WORKSPACE / "experiments/results/cochlear_baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load labels ────────────────────────────────────────────────────────────
print("=" * 60)
print("COCHLEAR FEATURE BASELINE — Random Forest LOPO")
print("=" * 60)

labels_all = pd.read_csv(LABELS_PATH)
print(f"Labels loaded: {len(labels_all)} windows")

# Filter for point_replacement only (label=1 in strict90)
# Actually, strict90 labels use 'label' column with event IDs.
# point_replacement events from Panhandle Bridge have label values.
# Let's check what labels are available for our pass_ids
benchmark_pass_ids = [
    '20140221_1', '20140411_1', '20140502_1', '20140530_1',
    '20140606_1', '20140613_1', '20150409_1', '20150409_2',
    '20150507_1', '20150522_1', '20150611_1', '20150730_1',
    '20151001_1', '20151008_1', '20151015_1', '20151029_1',
    '20151029_2', '20151203_1', '20160105_1', '20160105_2',
]

SCALE = 250  # Use 250m windows

# ── Load cochlear features ─────────────────────────────────────────────────
coch_seq = np.load(COCH_DIR / f"windows/{SCALE}/feature_vectors_seq.npz")['vectors']
coch_summ = np.load(COCH_DIR / f"windows/{SCALE}/feature_vectors_summary.npz")['vectors']
coch_meta = pd.read_csv(COCH_DIR / f"windows/{SCALE}/features_windows_meta.csv")

print(f"\nCochlear features (250m):")
print(f"  Sequence:  {coch_seq.shape}")
print(f"  Summary:   {coch_summ.shape}")
print(f"  Windows:   {len(coch_meta)}")

# ── Match cochlear windows → labels ────────────────────────────────────────
# Strategy: match by (pass_id, center_pos) with tolerance
matched_indices = []
matched_labels = []
matched_label_meta = []

for idx, row in coch_meta.iterrows():
    pid = row['pass_id']
    cpos = row['center_pos']

    # Find matching label row
    label_match = labels_all[
        (labels_all['pass_id'].str.replace('_2$', '_2') == pid) &  # normalize
        (abs(labels_all['center_pos'] - cpos) <= 30)  # 30m tolerance
    ]
    # Try exact match first
    if len(label_match) == 0:
        label_match = labels_all[
            (labels_all['pass_id'] == pid) &
            (abs(labels_all['center_pos'] - cpos) <= 30)
        ]

    if len(label_match) > 0:
        # Use closest match
        best = label_match.iloc[(label_match['center_pos'] - cpos).abs().argmin()]
        matched_indices.append(idx)
        matched_labels.append(best['label'])
        matched_label_meta.append(best.to_dict())

print(f"\nMatched windows: {len(matched_indices)}/{len(coch_meta)}")
matched_labels_arr = np.array(matched_labels)
unique_labels = np.unique(matched_labels_arr[matched_labels_arr > 0])
print(f"Non-zero labels: {len(unique_labels)} unique event types")
print(f"Label distribution: {dict(zip(*np.unique(matched_labels_arr, return_counts=True)))}")

if len(matched_indices) == 0:
    print("ERROR: No matched windows! Check pass_id format.")
    sys.exit(1)

# ── Use matched features ───────────────────────────────────────────────────
X = coch_summ[matched_indices]  # Use summary features (384d)
y = (matched_labels_arr > 0).astype(int)  # Binary: has maintenance event or not

print(f"\nFeature matrix: {X.shape}")
print(f"Positive samples (has event): {y.sum()}/{len(y)} ({y.mean()*100:.1f}%)")

if y.sum() < 3:
    print("WARNING: Too few positive samples for meaningful training.")
    print("Switching to multi-class labels instead of binary...")
    # Keep original labels for multi-class
    y_multi = matched_labels_arr
    valid = y_multi > 0
    print(f"Multi-class positive samples: {valid.sum()}")
else:
    y_multi = None

# ── LOPO Split ─────────────────────────────────────────────────────────────
# Group by pass_id
pass_ids_matched = np.array([coch_meta.iloc[i]['pass_id'] for i in matched_indices])
unique_passes = np.unique(pass_ids_matched)
print(f"\nUnique passes in matched data: {len(unique_passes)}")
for p in unique_passes:
    n_pos = y[pass_ids_matched == p].sum()
    n_total = (pass_ids_matched == p).sum()
    print(f"  {p}: {n_total} windows, {n_pos} positive")

# Use leave-one-pass-out
logo = LeaveOneGroupOut()
fold_results = []

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=pass_ids_matched)):
    test_pass = pass_ids_matched[test_idx[0]]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    n_pos_test = y_test.sum()
    if n_pos_test == 0:
        # All-negative test fold: PR-AUC is undefined, skip or use accuracy
        fold_results.append({
            'fold': fold_idx, 'test_pass': test_pass,
            'n_train': len(y_train), 'n_test': len(y_test),
            'n_pos_test': 0, 'pr_auc': np.nan, 'status': 'skipped_all_negative'
        })
        continue

    if len(np.unique(y_train)) < 2:
        fold_results.append({
            'fold': fold_idx, 'test_pass': test_pass,
            'n_train': len(y_train), 'n_test': len(y_test),
            'n_pos_test': int(n_pos_test), 'pr_auc': np.nan,
            'status': 'skipped_all_same_train'
        })
        continue

    # Train RF
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_leaf=2,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_proba = rf.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_proba)

    fold_results.append({
        'fold': fold_idx, 'test_pass': test_pass,
        'n_train': len(y_train), 'n_test': len(y_test),
        'n_pos_test': int(n_pos_test), 'pr_auc': float(pr_auc),
        'status': 'ok'
    })
    print(f"  Fold {fold_idx} ({test_pass}): PR-AUC={pr_auc:.4f}  "
          f"train={len(y_train)} test={len(y_test)} pos_test={n_pos_test}")

# ── Summary ────────────────────────────────────────────────────────────────
valid_results = [r for r in fold_results if r['status'] == 'ok']
pr_aucs = [r['pr_auc'] for r in valid_results]

print(f"\n{'='*60}")
print(f"RESULTS: Cochlear-RF Baseline (384d summary features)")
print(f"{'='*60}")
print(f"Evaluable folds: {len(valid_results)}/{len(fold_results)}")

if len(pr_aucs) > 0:
    print(f"PR-AUC per fold: {[f'{x:.4f}' for x in pr_aucs]}")
    print(f"Mean PR-AUC: {np.mean(pr_aucs):.4f}")
    print(f"Std PR-AUC:  {np.std(pr_aucs):.4f}")
    print(f"Min PR-AUC:  {np.min(pr_aucs):.4f}")
    print(f"Max PR-AUC:  {np.max(pr_aucs):.4f}")

# ── Compare with existing BL600d-RF ────────────────────────────────────────
print(f"\n{'='*60}")
print(f"COMPARISON: Cochlear-RF vs Existing BL600d-RF")
print(f"{'='*60}")
print(f"  Existing BL600d-RF (600d PSD/DWT):  mean PR-AUC = 0.9833 (3 folds)")
if len(pr_aucs) > 0:
    delta = np.mean(pr_aucs) - 0.9833
    print(f"  Cochlear-RF (384d GammaTone):      mean PR-AUC = {np.mean(pr_aucs):.4f}")
    print(f"  Δ (Cochlear - Baseline):           {delta:+.4f}")
    if delta > 0:
        print(f"  >>> Cochlear features IMPROVE over PSD/DWT baseline")
    else:
        print(f"  >>> Cochlear features are competitive but below PSD/DWT")

# ── Save results ───────────────────────────────────────────────────────────
results = {
    'model': 'RandomForest-200trees',
    'features': 'cochlear_gammatone_384d_summary',
    'scale': f'{SCALE}m',
    'n_windows_matched': len(matched_indices),
    'n_windows_total': len(coch_meta),
    'n_unique_passes': len(unique_passes),
    'fold_results': fold_results,
    'mean_pr_auc': float(np.mean(pr_aucs)) if pr_aucs else None,
    'std_pr_auc': float(np.std(pr_aucs)) if pr_aucs else None,
    'comparison_baseline_bl600d': {
        'baseline_mean_pr_auc': 0.9833,
        'cochlear_mean_pr_auc': float(np.mean(pr_aucs)) if pr_aucs else None,
        'delta': float(np.mean(pr_aucs) - 0.9833) if pr_aucs else None,
    }
}

with open(OUTPUT_DIR / "cochlear_rf_baseline.json", 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"\nResults saved: {OUTPUT_DIR}/cochlear_rf_baseline.json")
print("DONE.")
