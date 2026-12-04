#!/usr/bin/env python3
"""
Prompt 2: LOPO (Leave-One-Pass-Out) Validation for per-fault RF/XGB
────────────────────────────────────────────────────────────────────
For each fault type, leaves one pass out as test, trains on all other
passes, evaluates per-pass PR-AUC. Detects overfitting to specific passes.
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_REPORT = EXP / "reports"
OUT_PLOT = EXP / "plots"
OUT_LOG = EXP / "logs"
for d in [OUT_REPORT, EXP/"reports/per_pass_debug", OUT_PLOT, OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
FAULTS = ["frog_replacement", "point_replacement"]
MODELS = ["RandomForest", "XGBoost"]

log_path = OUT_LOG / "lopo_run.log"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("LOPO")
log.info("="*60)
log.info("LOPO VALIDATION — %s", datetime.now().isoformat())

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                              recall_score, precision_recall_curve)
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ═══════════════════════════════════════════════════
all_lopo_results = {}
all_per_pass_details = {}

for fault_type in FAULTS:
    log.info("="*50)
    log.info(f"LOPO: {fault_type}")
    ft_dir = EXP / "data/selected_faults" / fault_type.replace(' ', '_')

    # Load per-fault subset
    pos_X = np.load(ft_dir / "positives_features_strict90.npz")['vectors'].astype(np.float64)
    neg_X = np.load(ft_dir / "negatives_features_strict90.npz")['vectors'].astype(np.float64)
    pos_df = pd.read_parquet(ft_dir / "positives_strict90.parquet")
    neg_df = pd.read_parquet(ft_dir / "negatives_strict90.parquet")

    X = np.vstack([pos_X, neg_X])
    y = np.array([1]*len(pos_X) + [0]*len(neg_X))
    pass_ids = np.array(list(pos_df['pass_id']) + list(neg_df['pass_id']))
    window_ids = np.array(list(pos_df['window_id']) + list(neg_df['window_id']))

    # Get unique passes with positive windows
    pos_passes = sorted(pos_df['pass_id'].unique())
    all_passes_in_set = sorted(set(pass_ids))

    log.info(f"  Pos: {len(pos_X)}w from {len(pos_passes)} passes: {pos_passes}")
    log.info(f"  Neg: {len(neg_X)}w from {len(set(neg_df['pass_id']))} passes")
    log.info(f"  Total: {len(X)} samples, {len(all_passes_in_set)} unique passes")

    per_pass_results = []

    for test_pass in all_passes_in_set:
        test_mask = pass_ids == test_pass
        train_mask = ~test_mask

        X_test = X[test_mask]
        y_test = y[test_mask]
        X_train_full = X[train_mask]
        y_train_full = y[train_mask]
        train_pass_ids = pass_ids[train_mask]

        n_pos_test = int(y_test.sum())
        n_pos_train = int(y_train_full.sum())

        if n_pos_train < 2:
            log.info(f"    {test_pass}: SKIP (train_pos={n_pos_train} < 2)")
            per_pass_results.append({
                'pass_id': test_pass, 'status': 'skipped',
                'reason': f'train_pos={n_pos_train} < 2',
                'n_pos_test': n_pos_test, 'n_neg_test': int((y_test==0).sum()),
            })
            continue

        # Per-pass centering on TRAIN only
        X_train = X_train_full.copy()
        for pid in np.unique(train_pass_ids):
            pmask = train_pass_ids == pid
            if pmask.sum() > 1:
                X_train[pmask] -= X_train[pmask].mean(axis=0, keepdims=True)

        # Apply same centering to test
        X_test_ctr = X_test.copy()
        for pid in np.unique(pass_ids[test_mask]):
            pmask_train = train_pass_ids == pid
            if pmask_train.sum() > 0:
                train_mean = X_train[pmask_train].mean(axis=0)
                pmask_test = pass_ids[test_mask] == pid
                X_test_ctr[pmask_test] -= train_mean

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test_ctr)

        pass_entry = {
            'pass_id': test_pass, 'status': 'evaluated',
            'n_train': len(X_train), 'n_test': len(X_test),
            'n_pos_train': n_pos_train, 'n_pos_test': n_pos_test,
            'n_neg_test': int((y_test==0).sum()),
            'models': {},
        }

        for model_name in MODELS:
            try:
                if model_name == "RandomForest":
                    clf = RandomForestClassifier(
                        n_estimators=300, max_depth=12, min_samples_leaf=2,
                        class_weight='balanced_subsample', random_state=RANDOM_SEED, n_jobs=-1)
                elif model_name == "XGBoost":
                    if not HAS_XGB:
                        continue
                    sw = (y_train_full == 0).sum() / max((y_train_full == 1).sum(), 1)
                    clf = xgb.XGBClassifier(
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        scale_pos_weight=sw, random_state=RANDOM_SEED,
                        eval_metric='logloss', verbosity=0)

                clf.fit(X_train_s, y_train_full)
                y_prob = clf.predict_proba(X_test_s)[:, 1]
                y_pred = clf.predict(X_test_s)

                if n_pos_test < 1 or len(np.unique(y_test)) < 2:
                    ap = float('nan')
                    f1 = float('nan')
                else:
                    ap = average_precision_score(y_test, y_prob)
                    f1 = f1_score(y_test, y_pred)

                # Per-window details
                window_details = []
                for i in range(len(y_test)):
                    window_details.append({
                        'window_id': str(window_ids[test_mask][i]),
                        'true_label': int(y_test[i]),
                        'pred_prob': float(y_prob[i]),
                        'pred_label': int(y_pred[i]),
                    })

                pass_entry['models'][model_name] = {
                    'pr_auc': float(ap) if not np.isnan(ap) else None,
                    'f1': float(f1) if not np.isnan(f1) else None,
                    'n_pos_correct': int(((y_pred == 1) & (y_test == 1)).sum()),
                    'n_pos_missed': int(((y_pred == 0) & (y_test == 1)).sum()),
                    'window_predictions': window_details,
                }

                log.info(f"    {test_pass} | {model_name}: PR-AUC={ap:.4f}, "
                         f"pos_test={n_pos_test}, pos_correct={int(((y_pred==1)&(y_test==1)).sum())}")

            except Exception as e:
                log.warning(f"    {test_pass}/{model_name} FAILED: {e}")
                pass_entry['models'][model_name] = {'error': str(e)}

        per_pass_results.append(pass_entry)

    # Aggregate
    rf_vals = []
    xgb_vals = []
    for r in per_pass_results:
        if r['status'] != 'evaluated':
            continue
        for m in ['RandomForest', 'XGBoost']:
            if m in r['models'] and r['models'][m].get('pr_auc') is not None:
                val = r['models'][m]['pr_auc']
                if not np.isnan(val):
                    if m == 'RandomForest': rf_vals.append(val)
                    else: xgb_vals.append(val)

    lopo_result = {
        'fault_type': fault_type,
        'parameters': {
            'n_passes_evaluated': len([r for r in per_pass_results if r['status']=='evaluated']),
            'n_passes_skipped': len([r for r in per_pass_results if r['status']=='skipped']),
        },
        'aggregate': {},
        'per_pass': per_pass_results,
    }

    for m_name, vals in [('RandomForest', rf_vals), ('XGBoost', xgb_vals)]:
        if vals:
            mean_val = np.mean(vals)
            median_val = np.median(vals)
            gap = mean_val - median_val
            n_bad = sum(1 for v in vals if v < 0.2)
            n_good = sum(1 for v in vals if v > 0.5)
            overfit_concern = (gap > 0.15) and (median_val < mean_val) and (n_bad > len(vals)*0.5)

            lopo_result['aggregate'][m_name] = {
                'pr_auc_mean': float(mean_val),
                'pr_auc_std': float(np.std(vals)),
                'pr_auc_median': float(median_val),
                'pr_auc_values': [float(v) for v in vals],
                'mean_minus_median': float(gap),
                'n_bad': n_bad, 'n_good': n_good,
                'overfitting_concern': overfit_concern,
            }
            log.info(f"  {m_name}: mean={mean_val:.4f}, median={median_val:.4f}, "
                     f"gap={gap:.4f}, bad={n_bad}/{len(vals)}, good={n_good}/{len(vals)}")
            if overfit_concern:
                log.warning(f"  ⚠ OVERFITTING CONCERN: mean-median gap={gap:.3f} > 0.15, >50% passes < 0.4")

    all_lopo_results[fault_type] = lopo_result

    # Save per-pass debug for worst and best passes
    evaluated = [r for r in per_pass_results if r['status'] == 'evaluated']
    if evaluated:
        # Sort by RF PR-AUC
        for pass_info in evaluated:
            pass_info['_sort_key'] = pass_info['models'].get('RandomForest', {}).get('pr_auc') or 0
        evaluated_sorted = sorted(evaluated, key=lambda x: x['_sort_key'])

        for tag, idx in [('best', -1), ('worst', 0)]:
            pinfo = evaluated_sorted[idx]
            with open(OUT_REPORT / "per_pass_debug" / f"{pinfo['pass_id']}_{fault_type.replace(' ','_')}.json", 'w') as f:
                json.dump(pinfo, f, indent=2, default=str)

    # Save LOPO report
    with open(OUT_REPORT / f"LOPO_{fault_type.replace(' ','_')}.json", 'w') as f:
        json.dump(lopo_result, f, indent=2, default=str)

# ═══════════════════════════════════════════════════
# Cross-fault comparison
# ═══════════════════════════════════════════════════
log.info("="*50)
log.info("LOPO SUMMARY")

for ft in FAULTS:
    res = all_lopo_results[ft]
    log.info(f"\n{ft}:")
    for m in MODELS:
        agg = res['aggregate'].get(m, {})
        if agg:
            log.info(f"  {m}: PR-AUC = {agg.get('pr_auc_mean',0):.4f} ± {agg.get('pr_auc_std',0):.4f} "
                     f"(median={agg.get('pr_auc_median',0):.4f}, gap={agg.get('mean_minus_median',0):.4f})")
            log.info(f"       Bad={agg.get('n_bad',0)}, Good={agg.get('n_good',0)}, "
                     f"Overfit={'⚠ YES' if agg.get('overfitting_concern') else '✓ NO'}")

# Try to generate boxplot
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for idx, ft in enumerate(FAULTS):
        ax = axes[idx]
        res = all_lopo_results[ft]
        data = {}
        for m in MODELS:
            vals = [r['models'][m]['pr_auc'] for r in res['per_pass']
                    if r['status']=='evaluated' and m in r['models']
                    and r['models'][m].get('pr_auc') is not None
                    and not np.isnan(r['models'][m]['pr_auc'])]
            if vals:
                data[m] = vals
        if data:
            bp = ax.boxplot(data.values(), labels=data.keys(), patch_artist=True)
            for patch, color in zip(bp['boxes'], ['#1f77b4', '#ff7f0e']):
                patch.set_facecolor(color)
            ax.set_title(f'{ft} — LOPO Per-Pass PR-AUC')
            ax.set_ylabel('PR-AUC')
            ax.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='random baseline')
            ax.legend()
    fig.suptitle('Leave-One-Pass-Out Validation', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT_PLOT / "LOPO_pr_dist_combined.png", dpi=150)
    plt.close(fig)
    log.info(f"Boxplot saved: {OUT_PLOT / 'LOPO_pr_dist_combined.png'}")
except Exception as e:
    log.warning(f"Boxplot failed: {e}")

log.info("─"*50)
log.info("DONE. Key outputs:")
log.info(f"  {OUT_REPORT}/LOPO_frog_replacement.json")
log.info(f"  {OUT_REPORT}/LOPO_point_replacement.json")
log.info(f"  {OUT_PLOT}/LOPO_pr_dist_combined.png")
log.info(f"  {OUT_REPORT}/per_pass_debug/")
log.info(f"  {log_path}")
