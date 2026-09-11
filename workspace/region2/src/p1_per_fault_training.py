#!/usr/bin/env python3
"""
P1: Per-fault RF/XGB Supervised Training
────────────────────────────────────────
Trains RandomForest & XGBoost classifiers on strict90-selected
frog_replacement and point_replacement subsets.

Key adaptations for tiny datasets:
- frog_replacement: 12 pos, 2 passes → use stratified repeated splits (not grouped by pass)
- point_replacement: 17 pos, 4 passes → use existing grouped CV splits where possible
- Feature arms: full 240d | stable 42 | union(stable+RF top20)
"""

import json, logging, sys, os, warnings, time, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_MODEL = EXP / "models/per_fault"
OUT_REPORT = EXP / "reports/per_fault"
OUT_PLOT = EXP / "plots/per_fault"
OUT_DATA = EXP / "data/per_fault"
OUT_LOG = EXP / "logs/per_fault"
for d in [OUT_MODEL, OUT_REPORT, OUT_PLOT, OUT_DATA, OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

# Config
FAULTS = ["frog_replacement", "point_replacement"]
MODELS = ["RandomForest", "XGBoost"]
FEATURE_ARMS = ["full_240d", "stable_42", "union"]
SEEDS = list(range(300, 310))  # 10 seeds for repeatable random splits
N_REPEATS = 5  # reduced for tiny data
RANDOM_SEED = 300

# Logging
log_path = OUT_LOG / f"train_per_fault_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler(log_path, mode='w'), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("P1")
log.info("="*60)
log.info("P1: Per-fault RF/XGB Training — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════
log.info("Loading data...")
# Full summary for per-pass centering reference
full_X = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors']
df_full = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
s90 = pd.read_csv(EXP / "data/labels_strict90.csv")
s90_250 = s90[s90['window_size'] == 250].copy()
s90_250['center_rounded'] = s90_250['center_pos'].round(3)
df_full['center_rounded'] = df_full['center_pos'].round(3)
df_full = df_full.merge(s90_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
                        on=['pass_id', 'center_rounded'], how='left')
df_full['label'] = df_full['label'].fillna(0).astype(int)
df_full['maintenance_type'] = df_full['maintenance_type'].fillna('none')

# Per-pass stats for centering
with open(DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json") as f:
    pass_stats = json.load(f)

# Load stable features (parse pipe-separated format)
# NOTE: NAME_TO_IDX must be defined first (see below)
stable_features = []

# RF top 20 from strict90 run
rf_top20 = []
rf_path = EXP / "reports/feature_importance_RF_strict90_randomized.csv"
if rf_path.exists():
    rf_df = pd.read_csv(rf_path)
    rf_top20 = rf_df['feature'].head(20).tolist()

# Feature name indices
FEAT_PER_AXIS = ["mean","std","rms","peak","peak_to_peak","energy","skewness","kurtosis",
                 "zero_crossing_rate","crest_factor","psd_0-50Hz","psd_50-200Hz",
                 "psd_200-1000Hz","psd_total","dwt_level1_energy","dwt_level2_energy",
                 "dwt_level3_energy","dwt_approx_energy","envelope_rms","envelope_peak"]
AXES = ['x','y','z']
STATS = ['mean','std','max','median']
FEATURE_NAMES = [f"{a}_{f}_{s}" for s in STATS for a in AXES for f in FEAT_PER_AXIS]
NAME_TO_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}

# Parse stable features (after NAME_TO_IDX is defined)
sf_path = EXP / "features/selected_feature_list.txt"
if sf_path.exists():
    with open(sf_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('|')
            if len(parts) >= 2:
                feat_name = parts[1].strip()
                if feat_name in NAME_TO_IDX:
                    stable_features.append(feat_name)
    log.info(f"Loaded {len(stable_features)} stable features from {sf_path}")

def get_feature_indices(arm):
    if arm == "full_240d":
        return list(range(240))
    elif arm == "stable_42":
        return sorted(set(NAME_TO_IDX.get(f, 0) for f in stable_features if f in NAME_TO_IDX))
    elif arm == "union":
        union_set = set(stable_features) | set(rf_top20)
        return sorted(set(NAME_TO_IDX.get(f, 0) for f in union_set if f in NAME_TO_IDX))
    return list(range(240))

log.info(f"Feature arms: full_240d={240}, stable_42={len(get_feature_indices('stable_42'))}, "
         f"union={len(get_feature_indices('union'))}")

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                              recall_score, roc_auc_score, precision_recall_curve)
from sklearn.inspection import permutation_importance
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    log.warning("XGBoost not available, will skip XGB")

# ═══════════════════════════════════════════════════
# 2. Per-fault training
# ═══════════════════════════════════════════════════
all_results = {}

for fault_type in FAULTS:
    log.info("─" * 50)
    log.info(f"Training for: {fault_type}")

    ft_dir_safe = fault_type.replace(' ', '_')
    ft_model_dir = OUT_MODEL / ft_dir_safe
    ft_model_dir.mkdir(parents=True, exist_ok=True)

    # Load per-fault positives + negatives
    ft_data_dir = EXP / "data/selected_faults" / ft_dir_safe
    pos_X = np.load(ft_data_dir / "positives_features_strict90.npz")['vectors']
    neg_X = np.load(ft_data_dir / "negatives_features_strict90.npz")['vectors']
    pos_df = pd.read_parquet(ft_data_dir / "positives_strict90.parquet")
    neg_df = pd.read_parquet(ft_data_dir / "negatives_strict90.parquet")

    log.info(f"  Pos: {pos_X.shape}, Neg: {neg_X.shape}")
    pos_passes = sorted(pos_df['pass_id'].unique())
    log.info(f"  Positive passes: {pos_passes}")

    # Build combined dataset
    X = np.vstack([pos_X, neg_X]).astype(np.float64)
    y = np.array([1]*len(pos_X) + [0]*len(neg_X))
    groups = np.array(list(pos_df['pass_id']) + list(neg_df['pass_id']))

    n_pos = len(pos_X)
    n_neg = len(neg_X)
    log.info(f"  Combined: {len(X)} samples, {n_pos} pos, {n_neg} neg")

    fault_results = {arm: {m: [] for m in MODELS} for arm in FEATURE_ARMS}

    for arm in FEATURE_ARMS:
        feat_idx = get_feature_indices(arm)
        n_feat = len(feat_idx)
        log.info(f"  Arm: {arm} ({n_feat} features)")

        X_arm = X[:, feat_idx]

        for repeat in range(N_REPEATS):
            seed = SEEDS[repeat]
            rng = np.random.RandomState(seed)

            # For tiny data: use stratified shuffle split (not grouped by pass)
            # Test: hold out ~30% of positive windows, balanced
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]

            n_test_pos = max(1, int(len(pos_idx) * 0.3))
            n_test_neg = max(1, int(len(neg_idx) * 0.3))

            rng.shuffle(pos_idx)
            rng.shuffle(neg_idx)

            test_pos_idx = pos_idx[:n_test_pos]
            test_neg_idx = neg_idx[:n_test_neg]
            train_pos_idx = pos_idx[n_test_pos:]
            train_neg_idx = neg_idx[n_test_neg:]

            test_idx = np.concatenate([test_pos_idx, test_neg_idx])
            train_idx = np.concatenate([train_pos_idx, train_neg_idx])

            X_train, y_train = X_arm[train_idx], y[train_idx]
            X_test, y_test = X_arm[test_idx], y[test_idx]

            # Per-pass centering on train
            train_groups = groups[train_idx]
            for g in np.unique(train_groups):
                gmask = train_groups == g
                if gmask.sum() > 1:
                    X_train[gmask] -= X_train[gmask].mean(axis=0, keepdims=True)
            # Apply same centering to test
            for g in np.unique(groups[test_idx]):
                gmask_test = groups[test_idx] == g
                if gmask_test.sum() > 0:
                    train_gmask = train_groups == g
                    if train_gmask.sum() > 0:
                        train_mean = X_train[train_gmask].mean(axis=0)
                        X_test_tmp = X_test.copy()
                        X_test_tmp[gmask_test] -= train_mean
                        X_test = X_test_tmp

            # Scale
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            for model_name in MODELS:
                try:
                    if model_name == "RandomForest":
                        clf = RandomForestClassifier(
                            n_estimators=500, max_depth=12, min_samples_leaf=2,
                            class_weight='balanced_subsample', random_state=seed, n_jobs=-1)
                    elif model_name == "XGBoost":
                        if not HAS_XGB:
                            continue
                        scale_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
                        clf = xgb.XGBClassifier(
                            n_estimators=200, max_depth=4, learning_rate=0.05,
                            scale_pos_weight=scale_weight, random_state=seed,
                            eval_metric='logloss', verbosity=0)
                    elif model_name == "LogisticRegression":
                        clf = LogisticRegression(C=1.0, class_weight='balanced',
                                                  solver='liblinear', random_state=seed)

                    clf.fit(X_train_s, y_train)
                    y_prob = clf.predict_proba(X_test_s)[:, 1]
                    y_pred = clf.predict(X_test_s)

                    if len(np.unique(y_test)) < 2:
                        ap = float('nan')
                    else:
                        ap = average_precision_score(y_test, y_prob)

                    f1 = f1_score(y_test, y_pred) if len(np.unique(y_test)) >= 2 else float('nan')

                    fault_results[arm][model_name].append({
                        'repeat': repeat, 'seed': seed,
                        'pr_auc': float(ap), 'f1': float(f1),
                        'n_train': len(train_idx), 'n_test': len(test_idx),
                        'n_pos_train': int(y_train.sum()), 'n_pos_test': int(y_test.sum()),
                    })

                except Exception as e:
                    log.warning(f"    {model_name}/{arm}/repeat{repeat} FAILED: {e}")
                    fault_results[arm][model_name].append({
                        'repeat': repeat, 'seed': seed, 'error': str(e)
                    })

        # Aggregate per arm
        for model_name in MODELS:
            vals = [r['pr_auc'] for r in fault_results[arm][model_name]
                    if 'pr_auc' in r and not np.isnan(r['pr_auc'])]
            if vals:
                log.info(f"    {arm}/{model_name}: PR-AUC = {np.mean(vals):.4f} ± {np.std(vals):.4f} [{len(vals)}/{N_REPEATS}]")

    all_results[fault_type] = fault_results

# ═══════════════════════════════════════════════════
# 3. Permutation importance for best models
# ═══════════════════════════════════════════════════
log.info("─" * 50)
log.info("Computing permutation importance...")

for fault_type in FAULTS:
    ft_dir_safe = fault_type.replace(' ', '_')
    ft_data_dir = EXP / "data/selected_faults" / ft_dir_safe
    pos_X = np.load(ft_data_dir / "positives_features_strict90.npz")['vectors']
    neg_X = np.load(ft_data_dir / "negatives_features_strict90.npz")['vectors']
    X = np.vstack([pos_X, neg_X]).astype(np.float64)
    y = np.array([1]*len(pos_X) + [0]*len(neg_X))
    groups = np.array(list(pd.read_parquet(ft_data_dir / "positives_strict90.parquet")['pass_id']) +
                       list(pd.read_parquet(ft_data_dir / "negatives_strict90.parquet")['pass_id']))

    for arm in FEATURE_ARMS[:2]:  # full_240d and stable_42
        feat_idx = get_feature_indices(arm)
        X_arm = X[:, feat_idx]
        feat_names = [FEATURE_NAMES[i] for i in feat_idx]

        try:
            # Simple train/test split for importance
            rng = np.random.RandomState(42)
            pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
            rng.shuffle(pos_idx); rng.shuffle(neg_idx)
            test_pos = pos_idx[:max(2, len(pos_idx)//3)]
            test_neg = neg_idx[:max(2, len(neg_idx)//3)]
            test_idx = np.concatenate([test_pos, test_neg])
            train_idx = np.array([i for i in range(len(y)) if i not in set(test_idx)])

            X_tr, y_tr = X_arm[train_idx], y[train_idx]
            X_te, y_te = X_arm[test_idx], y[test_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            rf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight='balanced',
                                        random_state=42, n_jobs=-1)
            rf.fit(X_tr_s, y_tr)

            perm = permutation_importance(rf, X_te_s, y_te, n_repeats=10, random_state=42, n_jobs=-1)

            imp_df = pd.DataFrame({
                'feature': feat_names,
                'importance_mean': perm.importances_mean,
                'importance_std': perm.importances_std,
            }).sort_values('importance_mean', ascending=False)

            imp_df.to_csv(OUT_REPORT / f"{ft_dir_safe}_permutation_importance_{arm}.csv", index=False)
            log.info(f"  {fault_type}/{arm}: top5 = {imp_df['feature'].head(5).tolist()}")

        except Exception as e:
            log.warning(f"  Importance for {fault_type}/{arm} FAILED: {e}")

# ═══════════════════════════════════════════════════
# 4. Save report
# ═══════════════════════════════════════════════════
report = {
    'generated': datetime.now().isoformat(),
    'parameters': {
        'n_repeats': N_REPEATS,
        'models': MODELS,
        'feature_arms': FEATURE_ARMS,
        'seeds': SEEDS[:N_REPEATS],
    },
    'dataset_info': {},
    'results': {},
}

for fault_type in FAULTS:
    ft_data_dir = EXP / "data/selected_faults" / fault_type.replace(' ', '_')
    pos_X = np.load(ft_data_dir / "positives_features_strict90.npz")['vectors']
    neg_X = np.load(ft_data_dir / "negatives_features_strict90.npz")['vectors']
    report['dataset_info'][fault_type] = {
        'n_pos': int(len(pos_X)), 'n_neg': int(len(neg_X)),
        'n_pos_passes': len(set(pd.read_parquet(ft_data_dir / "positives_strict90.parquet")['pass_id'])),
    }
    # Aggregate
    report['results'][fault_type] = {}
    for arm in FEATURE_ARMS:
        report['results'][fault_type][arm] = {}
        for m in MODELS:
            vals = [r['pr_auc'] for r in all_results[fault_type][arm][m] if 'pr_auc' in r and not np.isnan(r['pr_auc'])]
            report['results'][fault_type][arm][m] = {
                'pr_auc_mean': float(np.mean(vals)) if vals else None,
                'pr_auc_std': float(np.std(vals)) if vals else None,
                'n_successful': len(vals),
                'values': vals,
            }

with open(OUT_REPORT / "per_fault_rf_xgb_report.json", 'w') as f:
    json.dump(report, f, indent=2, default=str)

log.info("─" * 50)
log.info("Report saved: %s", OUT_REPORT / "per_fault_rf_xgb_report.json")
log.info("DONE. Key outputs in experiments/{models,reports,plots,data}/per_fault/")

# Print summary
for fault_type in FAULTS:
    for arm in FEATURE_ARMS:
        for m in MODELS:
            vals = [r['pr_auc'] for r in all_results[fault_type][arm][m] if 'pr_auc' in r and not np.isnan(r['pr_auc'])]
            if vals:
                log.info(f"  {fault_type} | {arm} | {m}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
