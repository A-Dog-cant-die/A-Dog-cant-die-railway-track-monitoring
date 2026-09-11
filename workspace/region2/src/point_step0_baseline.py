#!/usr/bin/env python3
"""
Step 0 — Point Replacement Baseline + Worst-Fold Diagnostics
=============================================================
Runs BL600d-RF, BL240d-RF, COMBAT600d-RF on point_replacement (strict90)
with LOPO evaluation. Produces:
  - LOPO_point_baseline_600d.json (per-fold + aggregate metrics)
  - worst_fold_diagnostics.pdf
  - feature_importances_point.csv
  - benchmark_manifest.json
"""
import json, sys, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from method_evaluator import (
    LOPOEvaluator, EvalConfig, MethodSpec,
    run_full_benchmark, compute_eta2
)

# ── Paths ──
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
for sub in ['results/method_eval', 'plots', 'logs', 'reports', 'diagnostics']:
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

# ── Config ──
config = EvalConfig(
    data_root="d:/RAILWAY/workspace/region2/data_processed",
    output_root=str(OUT_ROOT),
    quick_mode=True,  # bootstrap_n=200, rf_n_iter=6
    benchmark="new40",
    window_size=250,
    label_set="strict90",
    faults=["point_replacement"],
    fault_mapping={},  # strict90 uses "point_replacement" directly
    random_seed=42,
)

# ── Run ──
print("=" * 70)
print("STEP 0: Point Replacement Baseline Evaluation")
print(f"Output: {OUT_ROOT}")
print(f"Quick mode: {config.quick_mode}")
print("=" * 70)

evaluator = LOPOEvaluator(config)
evaluator.setup_logging("STEP0_POINT")
evaluator.load_data()

methods = [
    MethodSpec(name="BL240d-RF", feature_type="sum240", use_combat=False),
    MethodSpec(name="BL600d-RF", feature_type="seq600", use_combat=False),
    MethodSpec(name="COMBAT600d-RF", feature_type="seq600", use_combat=True),
]

manifest = run_full_benchmark(evaluator, methods, faults=["point_replacement"])

print("\n" + "=" * 70)
print("BASELINE COMPLETE")
print("=" * 70)

# ── Extract baseline results for inspection ──
bl600_result = manifest['comparisons']['point_replacement'].get(
    'BL600d-RF_vs_BL240d-RF', {})
combat_result = manifest['comparisons']['point_replacement'].get(
    'COMBAT600d-RF_vs_BL240d-RF', {})

print(f"BL600d-RF vs BL240d-RF: diff={bl600_result.get('mean_diff', 'N/A'):.4f}" if isinstance(bl600_result.get('mean_diff'), float) else f"BL600d-RF vs BL240d-RF: diff={bl600_result.get('mean_diff', 'N/A')}")
print(f"COMBAT600d-RF vs BL240d-RF: diff={combat_result.get('mean_diff', 'N/A')}")


# ═══════════════════════════════════════════════════════════════
# WORST-FOLD DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("GENERATING WORST-FOLD DIAGNOSTICS")
print("=" * 70)

# Re-run BL600d-RF with full detail to get per-fold feature importances
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, ParameterSampler

# Build point_replacement dataset
fault_type = "point_replacement"
# strict90 labels use "point_replacement" directly (no mapping needed)
pos_mask = (evaluator.df_meta['maintenance_type'] == fault_type).values
neg_mask = (evaluator.df_meta['maintenance_type'] == 'none').values
pos_idx = np.where(pos_mask)[0]
neg_idx = np.where(neg_mask)[0]

n_pos = len(pos_idx)
n_neg = min(n_pos * config.n_neg_per_pos, len(neg_idx))
rng = np.random.RandomState(config.random_seed)
neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
all_idx = np.concatenate([pos_idx, neg_sampled])

# Get 600d features
feat_info = evaluator._get_features(all_idx, 'seq600',
    evaluator.df_meta.iloc[all_idx]['pass_id'].values)
X_flat = feat_info['X_flat']
y = np.array([1]*n_pos + [0]*n_neg, dtype=int)
meta_sub = evaluator.df_meta.iloc[all_idx][['window_id', 'pass_id', 'center_pos']].copy()
pass_all = meta_sub['pass_id'].values

pos_passes = sorted(set(meta_sub[y == 1]['pass_id'].unique()))
unique_passes = sorted(np.unique(pass_all))

print(f"Point replacement: {n_pos} positive windows across {len(pos_passes)} passes")
print(f"Positive passes: {pos_passes}")
print(f"Total passes (LOPO folds): {len(unique_passes)}")

# ── LOPO evaluation with per-fold details ──
fold_results = []
feature_importances_all = []
scaler = StandardScaler()

for fold_idx, test_pass in enumerate(unique_passes):
    test_mask = (pass_all == test_pass)
    train_mask = ~test_mask

    # LOPO assertion
    assert test_pass not in set(pass_all[train_mask]), \
        f"LOPO VIOLATION: test_pass {test_pass} in train!"

    X_tr = X_flat[train_mask]
    y_tr = y[train_mask]
    pass_tr = pass_all[train_mask]
    X_te = X_flat[test_mask]
    y_te = y[test_mask]
    pass_te = pass_all[test_mask]

    if len(np.unique(y_te)) < 2:
        print(f"  Fold {fold_idx}: {test_pass} — INCONCLUSIVE (no both classes in test)")
        fold_results.append({
            'test_pass': test_pass, 'fold_index': fold_idx,
            'n_train': len(X_tr), 'n_test': len(X_te),
            'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()),
            'status': 'inconclusive',
        })
        continue

    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Inner CV hyperparam search
    inner_gkf = GroupKFold(n_splits=min(3, len(np.unique(pass_tr))))
    param_grid = {
        'max_depth': [12, 20, None],
        'min_samples_leaf': [1, 2, 4],
    }
    best_score = -1
    best_params = {'max_depth': None, 'min_samples_leaf': 1}
    for params in ParameterSampler(param_grid, n_iter=6, random_state=42 + fold_idx):
        cv_scores = []
        for tr_i, va_i in inner_gkf.split(X_tr_s, y_tr, pass_tr):
            rf_cv = RandomForestClassifier(
                n_estimators=100, class_weight='balanced_subsample',
                n_jobs=-1, random_state=42, **params)
            rf_cv.fit(X_tr_s[tr_i], y_tr[tr_i])
            y_va_prob = rf_cv.predict_proba(X_tr_s[va_i])[:, 1]
            cv_scores.append(average_precision_score(y_tr[va_i], y_va_prob))
        if np.mean(cv_scores) > best_score:
            best_score = np.mean(cv_scores)
            best_params = params

    # Final fit
    rf = RandomForestClassifier(
        n_estimators=500, class_weight='balanced_subsample',
        n_jobs=-1, random_state=1000 + fold_idx,
        **best_params)
    rf.fit(X_tr_s, y_tr)
    y_prob = rf.predict_proba(X_te_s)[:, 1]
    pr_auc = average_precision_score(y_te, y_prob)

    print(f"  Fold {fold_idx}: {test_pass} | PR-AUC={pr_auc:.4f} | "
          f"pos_train={int(y_tr.sum())} pos_test={int(y_te.sum())} | "
          f"best_params={best_params}")

    fold_results.append({
        'test_pass': test_pass, 'fold_index': fold_idx,
        'n_train': len(X_tr), 'n_test': len(X_te),
        'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()),
        'pr_auc': float(pr_auc), 'best_params': best_params,
        'status': 'ok',
    })

    # Feature importances
    for fi, imp in enumerate(rf.feature_importances_):
        if imp > 0.001:  # Only save non-trivial
            feature_importances_all.append({
                'fold': fold_idx, 'test_pass': test_pass,
                'feature_idx': fi, 'importance': float(imp),
            })

# ── Aggregate ──
evaluable_folds = [f for f in fold_results if f.get('status') == 'ok']
pr_aucs = [f['pr_auc'] for f in evaluable_folds]
if pr_aucs:
    mean_auc = np.mean(pr_aucs)
    worst_fold = min(evaluable_folds, key=lambda f: f['pr_auc'])
    print(f"\nMean PR-AUC: {mean_auc:.4f} (±{np.std(pr_aucs):.4f})")
    print(f"Worst fold: {worst_fold['test_pass']} (PR-AUC={worst_fold['pr_auc']:.4f})")

    # Save baseline JSON
    baseline_json = {
        'method': 'BL600d-RF',
        'fault_type': 'point_replacement',
        'label_set': 'strict90',
        'generated': datetime.now().isoformat(),
        'n_folds_total': len(fold_results),
        'n_folds_evaluable': len(evaluable_folds),
        'mean_pr_auc': float(mean_auc),
        'std_pr_auc': float(np.std(pr_aucs)),
        'worst_fold_pass': worst_fold['test_pass'],
        'worst_fold_pr_auc': worst_fold['pr_auc'],
        'per_fold': fold_results,
    }
    with open(OUT_ROOT / "LOPO_point_baseline_600d.json", 'w') as f:
        json.dump(baseline_json, f, indent=2, default=str)
    print(f"Saved: LOPO_point_baseline_600d.json")

# Save feature importances
if feature_importances_all:
    df_fi = pd.DataFrame(feature_importances_all)
    df_fi_agg = df_fi.groupby('feature_idx').agg(
        mean_importance=('importance', 'mean'),
        std_importance=('importance', 'std'),
        n_folds=('importance', 'count'),
    ).sort_values('mean_importance', ascending=False)
    df_fi_agg.to_csv(OUT_ROOT / "feature_importances_point.csv")
    print(f"Saved: feature_importances_point.csv ({len(df_fi_agg)} features)")

# Save run manifest
run_manifest = {
    'step': '0_baseline',
    'fault': 'point_replacement',
    'label_set': 'strict90',
    'benchmark': 'new40',
    'methods': ['BL240d-RF', 'BL600d-RF', 'COMBAT600d-RF'],
    'quick_mode': True,
    'random_seed': 42,
    'generated': datetime.now().isoformat(),
    'mean_pr_auc_bl600d': float(mean_auc) if pr_aucs else None,
    'worst_fold': worst_fold['test_pass'] if pr_aucs else None,
    'worst_fold_pr_auc': worst_fold['pr_auc'] if pr_aucs else None,
    'pos_passes': pos_passes,
    'n_pos_windows': n_pos,
    'output_files': [
        'LOPO_point_baseline_600d.json',
        'feature_importances_point.csv',
        'benchmark_manifest.json',
    ],
}
with open(OUT_ROOT / "run_manifest.json", 'w') as f:
    json.dump(run_manifest, f, indent=2, default=str)
print(f"Saved: run_manifest.json")

print("\n" + "=" * 70)
print("STEP 0 COMPLETE")
print(f"Output: {OUT_ROOT}")
print("=" * 70)
