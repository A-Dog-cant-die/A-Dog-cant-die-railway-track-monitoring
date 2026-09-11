#!/usr/bin/env python
"""
Train baseline models on 40-pass benchmark summary features.
Grouped CV (3-fold), 10 repeats, bootstrap CI, per-pass centering.
"""
import sys, os, json, time, warnings, logging, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── Logging ────────────────────────────────────────────────────────
LOG_PATH = Path(__file__).resolve().parent.parent / 'experiments/logs/training_summary_40.log'
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH, encoding='utf-8', mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data_processed'
FEAT_DIR = DATA / 'features_new_benchmark_40'
MODEL_DIR = BASE / 'experiments/models'
REPORT_DIR = BASE / 'experiments/reports'
PLOT_DIR = BASE / 'experiments/plots'
DATA_DIR = BASE / 'experiments/data'
for d in [MODEL_DIR, REPORT_DIR, PLOT_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = DATA / 'manifest_windows_new40.csv'
LABELS_PATH = DATA / 'labels_strict60.csv'
STATS_PATH = FEAT_DIR / 'stats/per_pass_feature_stats.json'
TIME_BALANCE_PATH = REPORT_DIR / 'time_balance_report_40.json'

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
N_REPEATS = 10
N_FOLDS = 3
N_BOOT = 1000
SCALES = [250, 125, 50]

log.info("="*70)
log.info("TRAINING BASELINE MODELS — 40-PASS BENCHMARK")
log.info("="*70)

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════
log.info("Loading data...")

# Load labels and manifest
labels_df = pd.read_csv(LABELS_PATH)
manifest_df = pd.read_csv(MANIFEST_PATH)

# Load features for each scale
features_by_scale = {}
parquet_by_scale = {}
for scale in SCALES:
    npz_path = FEAT_DIR / f'windows/{scale}/feature_vectors_summary.npz'
    pq_path = FEAT_DIR / f'windows/{scale}/features_windows_{scale}.parquet'
    d = np.load(npz_path, allow_pickle=True)
    features_by_scale[scale] = d['vectors']  # (N, 240)
    parquet_by_scale[scale] = pd.read_parquet(pq_path)
    d.close()
    log.info(f"  Scale {scale}m: {features_by_scale[scale].shape} features, {parquet_by_scale[scale].shape[0]} windows")

# Merge features with labels on (pass_id, center_pos rounded)
for scale in SCALES:
    df_pq = parquet_by_scale[scale].copy()
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    lbl_scale = labels_df[labels_df['window_size'] == scale].copy()
    lbl_scale['center_rounded'] = lbl_scale['center_pos'].round(3)

    merged = df_pq.merge(
        lbl_scale[['pass_id', 'center_rounded', 'label', 'matched_event_id',
                    'all_matched_events', 'maintenance_date', 'maintenance_type',
                    'spatial_dist_m', 'time_diff_days', 'window_id']],
        on=['pass_id', 'center_rounded'], how='left', suffixes=('_pq', '_lbl')
    )

    # For any rows that didn't merge (2/1365 for 250m), try exact center_pos
    missing = merged['label'].isna()
    if missing.any():
        log.warning(f"  Scale {scale}m: {missing.sum()} rows unmerged, retrying with exact center_pos")
        for idx in merged[missing].index:
            row = merged.loc[idx]
            lbl_match = lbl_scale[lbl_scale['pass_id'] == row['pass_id']]
            if not lbl_match.empty:
                # Find closest center_pos
                closest_idx = (lbl_match['center_pos'] - row['center_pos']).abs().idxmin()
                closest = lbl_match.loc[closest_idx]
                if abs(closest['center_pos'] - row['center_pos']) < 1.0:  # within 1m
                    for col in ['label', 'matched_event_id', 'all_matched_events',
                                'maintenance_date', 'maintenance_type', 'spatial_dist_m',
                                'time_diff_days', 'window_id']:
                        merged.at[idx, col] = closest[col]

    # Fill NaN labels as negative (0)
    merged['label'] = merged['label'].fillna(0).astype(int)
    parquet_by_scale[scale] = merged
    log.info(f"  Scale {scale}m merged: {merged.shape[0]} windows, pos={merged['label'].sum()}, neg={(~merged['label'].astype(bool)).sum()}")

# Load time_balance for suggested split
with open(TIME_BALANCE_PATH) as f:
    time_balance = json.load(f)

# The suggested_split only has counts (n, positive, negative, years), not specific pass_ids.
# We need to generate a test split ourselves matching the suggested distribution.
# Strategy: pick 1 positive pass and 6 negative passes stratified by year.
def generate_test_split(pass_selection, seed=42):
    """Generate test split with >=1 positive pass, year-stratified negatives."""
    rng = np.random.RandomState(seed)
    pos_passes = pass_selection['positive_pass_ids']
    neg_passes = pass_selection['negative_pass_ids']

    # Build year map for all passes
    all_passes = pass_selection['pass_ids']
    pass_years = {}
    for pid in all_passes:
        pass_years[pid] = int(pid[:4])

    # Pick 1 positive pass for test (prefer one NOT in 2016 since all negatives are in 2016)
    # Actually prefer one from 2014 or 2015 (where events are)
    pos_by_year = {}
    for p in pos_passes:
        y = pass_years[p]
        pos_by_year.setdefault(y, []).append(p)

    # Pick a positive from a year that has negatives too
    test_pos_candidates = [p for p in pos_passes if any(
        n for n in neg_passes if pass_years[n] != pass_years[p]
    )]
    if test_pos_candidates:
        test_pos = [rng.choice(test_pos_candidates)]
    else:
        test_pos = [rng.choice(pos_passes)]

    # Pick 6 negative passes, stratified by year
    neg_by_year = {}
    for p in neg_passes:
        y = pass_years[p]
        neg_by_year.setdefault(y, []).append(p)

    test_neg = []
    # Try to get at least 1 per year that has negatives
    neg_years = sorted(neg_by_year.keys())
    for y in neg_years:
        if len(test_neg) >= 6:
            break
        candidates = [p for p in neg_by_year[y] if p not in test_neg]
        if candidates:
            test_neg.append(rng.choice(candidates))

    # Fill remaining to 6 from any year
    remaining_neg = [p for p in neg_passes if p not in test_neg and p not in test_pos]
    rng.shuffle(remaining_neg)
    while len(test_neg) < 6 and remaining_neg:
        test_neg.append(remaining_neg.pop())

    test_set = set(test_pos + test_neg)
    log.info(f"  Generated test split: {len(test_set)} passes "
             f"(pos={sum(1 for p in test_set if p in pos_passes)}, "
             f"neg={sum(1 for p in test_set if p in neg_passes)})")
    log.info(f"  Test passes: {sorted(test_set)}")
    return test_set

SUGGESTED_TEST = generate_test_split(time_balance['pass_selection'], seed=42)

# ── Feature name construction ──────────────────────────────────────
FEATURE_NAMES_PER_AXIS = [
    "mean", "std", "rms", "peak", "peak_to_peak", "energy",
    "skewness", "kurtosis", "zero_crossing_rate", "crest_factor",
    "psd_0-50Hz", "psd_50-200Hz", "psd_200-1000Hz", "psd_total",
    "dwt_level1_energy", "dwt_level2_energy", "dwt_level3_energy", "dwt_approx_energy",
    "envelope_rms", "envelope_peak"
]
AXES = ['x', 'y', 'z']
STAT_NAMES = ['mean', 'std', 'max', 'median']

def make_feature_names():
    """Generate 240 feature names matching the summary vector convention."""
    names = []
    for stat in STAT_NAMES:      # mean, std, max, median (across window blocks)
        for axis in AXES:         # x, y, z
            for feat in FEATURE_NAMES_PER_AXIS:  # 20 base features
                names.append(f"{axis}_{feat}_{stat}")
    return names

FEATURE_NAMES_240 = make_feature_names()
assert len(FEATURE_NAMES_240) == 240, f"Expected 240, got {len(FEATURE_NAMES_240)}"

# ══════════════════════════════════════════════════════════════════════
# 2. PER-PASS CENTERING
# ══════════════════════════════════════════════════════════════════════
log.info("Applying per-pass centering...")

def compute_pass_means(X, df, feature_dim=240):
    """Compute per-pass mean vector for centering."""
    pass_ids = df['pass_id'].values
    unique_passes = np.unique(pass_ids)
    pass_means = {}
    for pid in unique_passes:
        mask = pass_ids == pid
        pass_means[pid] = X[mask].mean(axis=0)
    return pass_means

def apply_per_pass_centering(X, df, pass_means):
    """Subtract per-pass mean from each window."""
    X_centered = X.copy()
    pass_ids = df['pass_id'].values
    for pid, pmean in pass_means.items():
        mask = pass_ids == pid
        X_centered[mask] = X_centered[mask] - pmean
    return X_centered

# Compute and apply centering per scale
X_centered_by_scale = {}
for scale in SCALES:
    df = parquet_by_scale[scale]
    X = features_by_scale[scale]
    pass_means = compute_pass_means(X, df)
    Xc = apply_per_pass_centering(X, df, pass_means)
    X_centered_by_scale[scale] = Xc
    log.info(f"  Scale {scale}m: centered {Xc.shape} features")

# ══════════════════════════════════════════════════════════════════════
# 3. UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                              recall_score, confusion_matrix, roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

def stratified_group_split(pass_ids, labels_by_pass, test_pass_ids, seed):
    """
    Split passes into train+val and test, stratified by positive presence.
    Returns (train_val_passes, test_passes).
    """
    test_set = set(test_pass_ids)
    remaining = [p for p in pass_ids if p not in test_set]

    # Ensure test has >= 1 positive pass
    test_pos = [p for p in test_set if labels_by_pass.get(p, 0) > 0]
    if not test_pos:
        log.warning("Test set has no positive passes! Moving one from remaining.")
        rem_pos = [p for p in remaining if labels_by_pass.get(p, 0) > 0]
        if rem_pos:
            rng = np.random.RandomState(seed)
            swap = rng.choice(rem_pos)
            remaining.remove(swap)
            test_set.add(swap)
            # Remove a negative from test to add back
            test_neg = [p for p in test_set if labels_by_pass.get(p, 0) == 0]
            if test_neg:
                test_set.remove(test_neg[0])
                remaining.append(test_neg[0])

    return remaining, list(test_set)

def ensure_fold_positives(train_passes, val_passes, labels_by_pass, seed):
    """Ensure every CV fold has >= 1 positive in train."""
    rng = np.random.RandomState(seed)
    train_pos = [p for p in train_passes if labels_by_pass.get(p, 0) > 0]
    if len(train_pos) == 0:
        val_pos = [p for p in val_passes if labels_by_pass.get(p, 0) > 0]
        if val_pos:
            swap = rng.choice(val_pos)
            val_passes.remove(swap)
            train_passes.append(swap)
            log.warning(f"  Moved positive pass {swap} from val to train to ensure fold coverage")
    return train_passes, val_passes

def compute_metrics(y_true, y_prob, y_pred=None, threshold=0.5):
    """Compute comprehensive metrics."""
    if y_pred is None:
        y_pred = (y_prob >= threshold).astype(int)

    pr_auc = average_precision_score(y_true, y_prob)

    # F1-optimal threshold
    from sklearn.metrics import precision_recall_curve
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresh[best_idx] if best_idx < len(thresh) else 0.5
    best_f1 = f1_scores[best_idx]

    y_pred_f1 = (y_prob >= best_thresh).astype(int)
    prec_at_best_f1 = precision_score(y_true, y_pred_f1, zero_division=0)
    rec_at_best_f1 = recall_score(y_true, y_pred_f1, zero_division=0)

    # Precision @ recall=0.8
    rec_target = 0.8
    idx_r80 = np.argmin(np.abs(rec - rec_target))
    prec_at_r80 = prec[idx_r80] if idx_r80 < len(prec) else 0.0

    # Recall @ precision=0.8
    prec_target = 0.8
    idx_p80 = np.argmin(np.abs(prec - prec_target))
    rec_at_p80 = rec[idx_p80] if idx_p80 < len(rec) else 0.0

    # Confusion matrix at F1-optimal threshold
    cm = confusion_matrix(y_true, y_pred_f1).tolist()

    return {
        'pr_auc': float(pr_auc),
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'best_f1': float(best_f1),
        'best_threshold': float(best_thresh),
        'precision_at_best_f1': float(prec_at_best_f1),
        'recall_at_best_f1': float(rec_at_best_f1),
        'precision_at_recall_0.8': float(prec_at_r80),
        'recall_at_precision_0.8': float(rec_at_p80),
        'confusion_matrix': cm,
        'n_true_pos': int(y_true.sum()),
        'n_true_neg': int((~y_true.astype(bool)).sum()),
    }

def localization_metrics(df_test, y_prob, threshold, events_info):
    """
    Compute localization error: for predicted positive windows,
    measure distance to nearest ground-truth event.
    """
    df = df_test.copy()
    df['y_prob'] = y_prob
    df['y_pred'] = (y_prob >= threshold).astype(int)

    positives = df[df['y_pred'] == 1]
    if len(positives) == 0:
        return {'median_loc_error_m': None, 'p90_loc_error_m': None,
                'hit_rate_50m': 0, 'hit_rate_100m': 0, 'hit_rate_250m': 0,
                'n_predictions': 0}

    # For each true positive window, compute distance to matched event
    true_pos = positives[positives['label'] == 1]
    loc_errors = []
    for _, row in true_pos.iterrows():
        if pd.notna(row.get('spatial_dist_m')):
            loc_errors.append(abs(row['spatial_dist_m']))

    # Also compute hit rate: what fraction of true positive windows are within X meters
    true_pos_all = df[df['label'] == 1]
    if len(true_pos_all) == 0:
        return {'median_loc_error_m': None, 'p90_loc_error_m': None,
                'hit_rate_50m': 0, 'hit_rate_100m': 0, 'hit_rate_250m': 0,
                'n_predictions': 0}

    n_pos = len(true_pos_all)
    detected = true_pos_all[true_pos_all['y_pred'] == 1]
    n_detected = len(detected)

    loc_errors_all = []
    for _, row in detected.iterrows():
        if pd.notna(row.get('spatial_dist_m')):
            loc_errors_all.append(abs(row['spatial_dist_m']))

    hit_50 = sum(1 for e in loc_errors_all if e <= 50) / n_pos if n_pos > 0 else 0
    hit_100 = sum(1 for e in loc_errors_all if e <= 100) / n_pos if n_pos > 0 else 0
    hit_250 = sum(1 for e in loc_errors_all if e <= 250) / n_pos if n_pos > 0 else 0

    return {
        'median_loc_error_m': float(np.median(loc_errors_all)) if loc_errors_all else None,
        'p90_loc_error_m': float(np.percentile(loc_errors_all, 90)) if loc_errors_all else None,
        'hit_rate_50m': float(hit_50),
        'hit_rate_100m': float(hit_100),
        'hit_rate_250m': float(hit_250),
        'n_predictions': int(len(positives)),
        'n_true_positives_detected': int(n_detected),
    }

def bootstrap_ci(y_true, y_prob, n_boot=1000, alpha=0.05):
    """Bootstrap 95% CI for PR-AUC."""
    n = len(y_true)
    scores = []
    rng = np.random.RandomState(42)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(average_precision_score(y_true[idx], y_prob[idx]))
    scores = np.array(scores)
    lo = np.percentile(scores, 100 * alpha / 2)
    hi = np.percentile(scores, 100 * (1 - alpha / 2))
    return {
        'mean': float(np.mean(scores)),
        'std': float(np.std(scores)),
        'ci_lower': float(lo),
        'ci_upper': float(hi),
    }

def time_classifier_test(X, df, scale=250):
    """Test if features can predict year/month (time leakage check)."""
    neg_mask = df['label'] == 0
    X_neg = X[neg_mask]
    df_neg = df[neg_mask].copy()

    if len(df_neg) < 20:
        return {'year_accuracy': None, 'month_accuracy': None, 'warning': 'too few negatives'}

    # Extract year and month
    df_neg['year'] = df_neg['pass_id'].str[:4].astype(int)
    df_neg['month'] = df_neg['pass_id'].str[4:6].astype(int)

    from sklearn.model_selection import cross_val_score, GroupKFold
    from sklearn.preprocessing import StandardScaler as SS

    # Year prediction
    scaler = SS()
    X_s = scaler.fit_transform(X_neg)
    year_clf = LogisticRegression(C=1, max_iter=1000, multi_class='multinomial')
    try:
        groups = df_neg['pass_id'].values
        year_scores = cross_val_score(year_clf, X_s, df_neg['year'].values,
                                       cv=GroupKFold(3), groups=groups, scoring='accuracy')
        year_acc = float(year_scores.mean())
    except Exception as e:
        year_acc = None
        log.warning(f"  Time classifier (year) failed: {e}")

    # Month prediction
    month_clf = LogisticRegression(C=1, max_iter=1000, multi_class='multinomial')
    try:
        month_scores = cross_val_score(month_clf, X_s, df_neg['month'].values,
                                        cv=GroupKFold(3), groups=groups, scoring='accuracy')
        month_acc = float(month_scores.mean())
    except Exception as e:
        month_acc = None
        log.warning(f"  Time classifier (month) failed: {e}")

    return {
        'year_accuracy': year_acc,
        'month_accuracy': month_acc,
        'time_leakage_flag': (year_acc is not None and year_acc > 0.7) or
                              (month_acc is not None and month_acc > 0.7)
    }

def permutation_test(X, y, groups, base_pr_auc, n_perm=100, seed=42):
    """Permutation test: shuffle labels, compute PR-AUC distribution."""
    rng = np.random.RandomState(seed)
    null_scores = []
    for i in range(n_perm):
        y_perm = rng.permutation(y)
        # Simple train/test split (not full CV for speed)
        from sklearn.model_selection import train_test_split
        unique_groups = np.unique(groups)
        train_groups, test_groups = train_test_split(unique_groups, test_size=0.3, random_state=i)
        train_mask = np.isin(groups, train_groups)
        test_mask = np.isin(groups, test_groups)
        if y_perm[train_mask].sum() == 0 or y_perm[test_mask].sum() == 0:
            null_scores.append(0.0)
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_mask])
        X_te = scaler.transform(X[test_mask])
        clf = LogisticRegression(C=1, max_iter=1000, class_weight='balanced')
        clf.fit(X_tr, y_perm[train_mask])
        y_prob = clf.predict_proba(X_te)[:, 1]
        null_scores.append(average_precision_score(y_perm[test_mask], y_prob))

    null_scores = np.array(null_scores)
    p_value = (null_scores >= base_pr_auc).mean()
    return {
        'null_mean': float(null_scores.mean()),
        'null_std': float(null_scores.std()),
        'null_95th': float(np.percentile(null_scores, 95)),
        'observed_pr_auc': float(base_pr_auc),
        'p_value': float(p_value),
        'significant_at_0.05': bool(p_value < 0.05),
        'n_permutations': n_perm,
    }


# ══════════════════════════════════════════════════════════════════════
# 4. MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════

# ── Model definitions ──────────────────────────────────────────────
MODEL_DEFS = {
    'LogisticRegression': {
        'cls': LogisticRegression,
        'params': {
            'C': [0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['liblinear'],
            'class_weight': ['balanced'],
            'max_iter': [2000],
        },
        'fixed': {'max_iter': 2000, 'random_state': 42},
    },
    'SVM': {
        'cls': SVC,
        'params': {
            'C': [1, 10],
            'gamma': [0.01, 0.001],
            'kernel': ['rbf'],
            'class_weight': ['balanced'],
            'probability': [True],
        },
        'fixed': {'probability': True, 'random_state': 42},
    },
    'kNN': {
        'cls': KNeighborsClassifier,
        'params': {
            'n_neighbors': [3, 5, 7],
        },
        'fixed': {},
    },
    'RandomForest': {
        'cls': RandomForestClassifier,
        'params': {
            'max_depth': [10, 20, None],
        },
        'fixed': {'n_estimators': 300, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': -1},
    },
    'XGBoost': {
        'cls': xgb.XGBClassifier,
        'params': {
            'max_depth': [4, 6],
        },
        'fixed': {'n_estimators': 300, 'random_state': 42, 'eval_metric': 'logloss', 'verbosity': 0},
    },
}

# ── Storage for results ────────────────────────────────────────────
all_results = {scale: {} for scale in SCALES}
all_cv_folds = []  # per repeat/fold
all_predictions = {scale: {} for scale in SCALES}  # model → list of (y_true, y_prob, df_test)
feature_importances = {'RandomForest': {}, 'XGBoost': {}}

# ── Primary scale for detailed metrics ─────────────────────────────
PRIMARY_SCALE = 250

overall_start = time.time()

for scale in SCALES:
    log.info(f"\n{'='*70}")
    log.info(f"SCALE {scale}m")
    log.info(f"{'='*70}")

    X_full = X_centered_by_scale[scale]
    df_full = parquet_by_scale[scale].reset_index(drop=True)
    y_full = df_full['label'].values.astype(int)

    # Get unique passes and their labels
    all_pass_ids = df_full['pass_id'].unique()
    labels_by_pass = {}
    for pid in all_pass_ids:
        pid_mask = df_full['pass_id'] == pid
        labels_by_pass[pid] = int(df_full.loc[pid_mask, 'label'].max())

    log.info(f"  Total: {len(all_pass_ids)} passes, {len(df_full)} windows, "
             f"pos_ratio={y_full.mean():.4f}")

    # Initialize result storage for this scale
    for model_name in MODEL_DEFS:
        if model_name not in all_results[scale]:
            all_results[scale][model_name] = {
                'pr_auc': [], 'best_f1': [], 'precision_at_r08': [],
                'recall_at_p08': [], 'roc_auc': [],
                'best_threshold': [], 'loc_median': [], 'loc_p90': [],
                'hit_50': [], 'hit_100': [], 'hit_250': [],
                'test_predictions': [],
            }

    # ── Per-repeat loop ────────────────────────────────────────────
    for rep_idx, seed in enumerate(SEEDS):
        log.info(f"\n  --- Repeat {rep_idx+1}/{N_REPEATS} (seed={seed}) ---")
        rng = np.random.RandomState(seed)

        # Split into train_val and test
        train_val_passes, test_passes = stratified_group_split(
            all_pass_ids, labels_by_pass, SUGGESTED_TEST, seed
        )

        # Shuffle train_val passes
        train_val_passes_shuffled = rng.permutation(train_val_passes).tolist()

        # Create GroupKFold
        gkf = GroupKFold(n_splits=N_FOLDS)

        # Build arrays for train_val
        tv_mask = df_full['pass_id'].isin(train_val_passes)
        X_tv = X_full[tv_mask]
        y_tv = y_full[tv_mask]
        groups_tv = df_full.loc[tv_mask, 'pass_id'].values

        test_mask = df_full['pass_id'].isin(test_passes)
        X_test = X_full[test_mask]
        y_test = y_full[test_mask]
        df_test = df_full.loc[test_mask].copy()

        log.info(f"    Train+Val: {len(train_val_passes)} passes, {X_tv.shape[0]} windows (pos={y_tv.sum()})")
        log.info(f"    Test: {len(test_passes)} passes, {X_test.shape[0]} windows (pos={y_test.sum()})")

        # ── Per-fold CV ────────────────────────────────────────────
        fold_splits = []
        fold_metrics = {m: [] for m in MODEL_DEFS}

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_tv, y_tv, groups_tv)):
            train_pids = set(groups_tv[train_idx])
            val_pids = set(groups_tv[val_idx])

            # Ensure fold has positive in train
            train_has_pos = y_tv[train_idx].sum() > 0
            if not train_has_pos:
                log.warning(f"    Fold {fold_idx}: 0 positive in train! Attempting fix...")
                # Try to move a positive from val to train
                val_pos_pids = [p for p in val_pids if labels_by_pass.get(p, 0) > 0]
                if val_pos_pids:
                    swap_pid = val_pos_pids[0]
                    # Find all indices for this pid in val
                    swap_val_idx = [i for i in val_idx if groups_tv[i] == swap_pid]
                    train_idx = np.concatenate([train_idx, swap_val_idx])
                    val_idx = np.array([i for i in val_idx if groups_tv[i] != swap_pid])
                    train_pids.add(swap_pid)
                    val_pids.discard(swap_pid)
                    log.warning(f"    Moved pass {swap_pid} from val to train. Train pos now: {y_tv[train_idx].sum()}")
                else:
                    log.error(f"    Cannot fix fold {fold_idx} — no positives in val either. Skipping.")
                    continue

            fold_splits.append({
                'fold': fold_idx,
                'train_passes': sorted(train_pids),
                'val_passes': sorted(val_pids),
            })

            # Scale features
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_tv[train_idx])
            X_val_s = scaler.transform(X_tv[val_idx])
            y_train = y_tv[train_idx]
            y_val = y_tv[val_idx]

            # Grid search per model
            for model_name, mdef in MODEL_DEFS.items():
                best_score = -1
                best_params = None
                best_clf = None

                param_grid = list(ParameterGrid(mdef['params']))

                for params in param_grid:
                    full_params = {**mdef['fixed'], **params}

                    # Special handling for XGBoost scale_pos_weight
                    if model_name == 'XGBoost':
                        neg_count = (y_train == 0).sum()
                        pos_count = y_train.sum()
                        full_params['scale_pos_weight'] = neg_count / max(pos_count, 1)

                    clf = mdef['cls'](**full_params)

                    try:
                        clf.fit(X_train_s, y_train)
                        y_val_prob = clf.predict_proba(X_val_s)[:, 1]
                        score = average_precision_score(y_val, y_val_prob)

                        if score > best_score:
                            best_score = score
                            best_params = params
                            best_clf = clf
                    except Exception as e:
                        log.warning(f"      {model_name} with {params} failed: {e}")
                        continue

                if best_clf is not None:
                    fold_metrics[model_name].append({
                        'fold': fold_idx,
                        'best_params': best_params,
                        'val_pr_auc': float(best_score),
                    })
                else:
                    log.error(f"    {model_name}: all param combos failed in fold {fold_idx}")

        # Save fold info
        all_cv_folds.append({
            'repeat': rep_idx + 1,
            'seed': seed,
            'scale': scale,
            'train_val_passes': sorted(train_val_passes),
            'test_passes': sorted(test_passes),
            'folds': fold_splits,
        })

        # ── Refit best models on train+val, evaluate on test ────────
        for model_name, mdef in MODEL_DEFS.items():
            # Find best params across folds (by average val PR-AUC)
            all_fold_params = [f['best_params'] for f in fold_metrics[model_name]]
            if not all_fold_params:
                log.warning(f"  {model_name}: no successful folds, skipping")
                continue

            # Use the most common best params or the one from best fold
            best_fold = max(fold_metrics[model_name], key=lambda x: x['val_pr_auc'])
            best_params = best_fold['best_params']

            # Retrain on full train+val
            full_params = {**mdef['fixed'], **best_params}
            if model_name == 'XGBoost':
                neg_count = (y_tv == 0).sum()
                pos_count = y_tv.sum()
                full_params['scale_pos_weight'] = neg_count / max(pos_count, 1)
            if 'random_state' in mdef['cls']().get_params():
                full_params['random_state'] = seed

            scaler = StandardScaler()
            X_tv_s = scaler.fit_transform(X_tv)
            X_test_s = scaler.transform(X_test)

            clf = mdef['cls'](**full_params)
            try:
                clf.fit(X_tv_s, y_tv)
                y_test_prob = clf.predict_proba(X_test_s)[:, 1]

                # Compute metrics
                metrics = compute_metrics(y_test, y_test_prob)
                loc_met = localization_metrics(df_test, y_test_prob, metrics['best_threshold'], time_balance)

                # Store results
                res = all_results[scale][model_name]
                res['pr_auc'].append(metrics['pr_auc'])
                res['best_f1'].append(metrics['best_f1'])
                res['precision_at_r08'].append(metrics['precision_at_recall_0.8'])
                res['recall_at_p08'].append(metrics['recall_at_precision_0.8'])
                res['roc_auc'].append(metrics['roc_auc'])
                res['best_threshold'].append(metrics['best_threshold'])
                res['loc_median'].append(loc_met['median_loc_error_m'])
                res['loc_p90'].append(loc_met['p90_loc_error_m'])
                res['hit_50'].append(loc_met['hit_rate_50m'])
                res['hit_100'].append(loc_met['hit_rate_100m'])
                res['hit_250'].append(loc_met['hit_rate_250m'])
                res['test_predictions'].append({
                    'repeat': rep_idx + 1,
                    'seed': seed,
                    'y_true': y_test.tolist(),
                    'y_prob': y_test_prob.tolist(),
                    'threshold': metrics['best_threshold'],
                })

                log.info(f"    {model_name}: PR-AUC={metrics['pr_auc']:.4f}, "
                         f"Best F1={metrics['best_f1']:.4f}, "
                         f"Loc median={loc_met['median_loc_error_m']}")

                # Save best model from best repeat
                if rep_idx == 0 or metrics['pr_auc'] > max(res['pr_auc'][:-1] or [-1]):
                    import joblib
                    model_path = MODEL_DIR / f"{model_name}_best_summary_40.joblib"
                    joblib.dump(clf, model_path)
                    scaler_path = MODEL_DIR / "scaler_summary_40.joblib"
                    joblib.dump(scaler, scaler_path)

                    # Feature importance for tree models
                    if model_name in ['RandomForest', 'XGBoost']:
                        if hasattr(clf, 'feature_importances_'):
                            imp = clf.feature_importances_
                            imp_df = pd.DataFrame({
                                'feature': FEATURE_NAMES_240,
                                'importance': imp
                            }).sort_values('importance', ascending=False)
                            imp_path = REPORT_DIR / f"feature_importance_{model_name}.csv"
                            imp_df.to_csv(imp_path, index=False)
                            feature_importances[model_name] = imp_df.head(20).to_dict('records')

            except Exception as e:
                log.error(f"    {model_name} retrain failed: {e}")

# ══════════════════════════════════════════════════════════════════════
# 5. COMPUTE FINAL METRICS AND SAVE REPORTS
# ══════════════════════════════════════════════════════════════════════
log.info(f"\n{'='*70}")
log.info("COMPUTING FINAL METRICS")
log.info(f"{'='*70}")

total_time = time.time() - overall_start
log.info(f"Total training time: {total_time:.1f}s ({total_time/60:.1f} min)")

# ── Baseline report ─────────────────────────────────────────────────
baseline_report = {
    'generated': datetime.now().isoformat(),
    'parameters': {
        'n_repeats': N_REPEATS,
        'n_folds': N_FOLDS,
        'n_boot': N_BOOT,
        'seeds': SEEDS,
        'scales': SCALES,
        'models': list(MODEL_DEFS.keys()),
        'per_pass_centering': True,
        'scaler': 'StandardScaler',
        'total_time_s': round(total_time, 1),
        'feature_dim': 240,
    },
    'per_scale': {},
}

for scale in SCALES:
    scale_results = {}
    for model_name in MODEL_DEFS:
        res = all_results[scale][model_name]
        if len(res['pr_auc']) == 0:
            scale_results[model_name] = {'error': 'No successful repeats'}
            continue

        pr_aucs = np.array([x for x in res['pr_auc'] if x is not None and not np.isnan(x)])
        f1s = np.array([x for x in res['best_f1'] if x is not None and not np.isnan(x)])
        loc_meds = [x for x in res['loc_median'] if x is not None]
        loc_p90s = [x for x in res['loc_p90'] if x is not None]
        hit50s = [x for x in res['hit_50'] if x is not None]
        hit100s = [x for x in res['hit_100'] if x is not None]
        hit250s = [x for x in res['hit_250'] if x is not None]

        # Collect all test predictions for bootstrap
        all_y_true = []
        all_y_prob = []
        for pred in res['test_predictions']:
            all_y_true.extend(pred['y_true'])
            all_y_prob.extend(pred['y_prob'])

        # Bootstrap CI
        if len(all_y_true) > 0 and len(set(all_y_true)) >= 2:
            bs = bootstrap_ci(np.array(all_y_true), np.array(all_y_prob), n_boot=N_BOOT)
        else:
            bs = {'mean': None, 'ci_lower': None, 'ci_upper': None}

        scale_results[model_name] = {
            'pr_auc_mean': float(pr_aucs.mean()) if len(pr_aucs) > 0 else None,
            'pr_auc_std': float(pr_aucs.std()) if len(pr_aucs) > 0 else None,
            'pr_auc_values': [float(x) for x in pr_aucs],
            'best_f1_mean': float(f1s.mean()) if len(f1s) > 0 else None,
            'best_f1_std': float(f1s.std()) if len(f1s) > 0 else None,
            'precision_at_recall_0.8_mean': float(np.mean([x for x in res['precision_at_r08'] if x is not None])) if res['precision_at_r08'] else None,
            'recall_at_precision_0.8_mean': float(np.mean([x for x in res['recall_at_p08'] if x is not None])) if res['recall_at_p08'] else None,
            'roc_auc_mean': float(np.mean([x for x in res['roc_auc'] if x is not None])) if res['roc_auc'] else None,
            'localization': {
                'median_error_m_mean': float(np.mean(loc_meds)) if loc_meds else None,
                'median_error_m_std': float(np.std(loc_meds)) if loc_meds else None,
                'p90_error_m_mean': float(np.mean(loc_p90s)) if loc_p90s else None,
                'hit_rate_50m_mean': float(np.mean(hit50s)) if hit50s else None,
                'hit_rate_100m_mean': float(np.mean(hit100s)) if hit100s else None,
                'hit_rate_250m_mean': float(np.mean(hit250s)) if hit250s else None,
            },
            'bootstrap_ci_95': bs,
            'n_successful_repeats': len(pr_aucs),
        }

    baseline_report['per_scale'][str(scale)] = scale_results

# ── Bootstrap CI JSON (separate file) ───────────────────────────────
bootstrap_ci_report = {}
for scale in SCALES:
    bs_scale = {}
    for model_name in MODEL_DEFS:
        if model_name in baseline_report['per_scale'][str(scale)]:
            mrep = baseline_report['per_scale'][str(scale)][model_name]
            if 'bootstrap_ci_95' in mrep:
                bs_scale[model_name] = mrep['bootstrap_ci_95']
    bootstrap_ci_report[str(scale)] = bs_scale

# Add pairwise comparison (bootstrap p-value of difference vs baseline)
# Baseline = LogisticRegression (simplest)
for scale in SCALES:
    scale_str = str(scale)
    baseline_pr_auc = baseline_report['per_scale'][scale_str].get('LogisticRegression', {}).get('pr_auc_mean')
    for model_name in MODEL_DEFS:
        if model_name == 'LogisticRegression':
            continue
        m_bs = bootstrap_ci_report[scale_str].get(model_name, {})
        bl_bs = bootstrap_ci_report[scale_str].get('LogisticRegression', {})
        if m_bs.get('mean') is not None and bl_bs.get('mean') is not None:
            diff = m_bs['mean'] - bl_bs['mean']
            # Simple: check if CIs overlap
            m_bs['pr_auc_diff_vs_LR'] = round(diff, 4)
            m_bs['ci_overlap_with_LR'] = not (
                m_bs['ci_upper'] < bl_bs['ci_lower'] or bl_bs['ci_upper'] < m_bs['ci_lower']
            )

# Save reports
with open(REPORT_DIR / 'baseline_strict_new40_report.json', 'w') as f:
    json.dump(baseline_report, f, indent=2, default=str)
log.info(f"Saved baseline report")

with open(REPORT_DIR / 'bootstrap_ci_pr_auc.json', 'w') as f:
    json.dump(bootstrap_ci_report, f, indent=2, default=str)
log.info(f"Saved bootstrap CI report")

# ══════════════════════════════════════════════════════════════════════
# 6. SANITY TESTS
# ══════════════════════════════════════════════════════════════════════
log.info(f"\n{'='*70}")
log.info("SANITY TESTS")
log.info(f"{'='*70}")

sanity_results = {}

for scale in SCALES:
    log.info(f"\n  Scale {scale}m:")
    X = X_centered_by_scale[scale]
    df = parquet_by_scale[scale]
    y = df['label'].values.astype(int)

    # Time classifier test
    tc = time_classifier_test(X, df, scale)
    log.info(f"    Time classifier — Year acc: {tc.get('year_accuracy')}, Month acc: {tc.get('month_accuracy')}")
    if tc.get('time_leakage_flag'):
        log.warning(f"    ⚠ TIME LEAKAGE DETECTED!")

    # Permutation test (on primary scale only, for speed)
    if scale == PRIMARY_SCALE:
        # Get the best model's observed PR-AUC
        best_model = max(baseline_report['per_scale'][str(scale)].items(),
                         key=lambda x: x[1].get('pr_auc_mean', -1) or -1)
        observed_pr_auc = best_model[1].get('pr_auc_mean', 0)

        unique_groups = df['pass_id'].values
        pt = permutation_test(X, y, unique_groups, observed_pr_auc, n_perm=100, seed=42)
        log.info(f"    Permutation test — p={pt['p_value']:.4f}, "
                 f"null_95th={pt['null_95th']:.4f}, observed={pt['observed_pr_auc']:.4f}")
        if not pt['significant_at_0.05']:
            log.warning(f"    ⚠ PR-AUC NOT significantly above permutation null!")
        sanity_results['permutation_test'] = pt

    sanity_results[f'scale_{scale}'] = {
        'time_classifier': tc,
    }

# Add sanity results to baseline report
baseline_report['sanity_tests'] = sanity_results

# Re-save with sanity results
with open(REPORT_DIR / 'baseline_strict_new40_report.json', 'w') as f:
    json.dump(baseline_report, f, indent=2, default=str)

# Save CV folds
with open(DATA_DIR / 'cv_folds_summary_40.json', 'w') as f:
    json.dump(all_cv_folds, f, indent=2, default=str)
log.info(f"Saved CV folds summary")

# ══════════════════════════════════════════════════════════════════════
# 7. PLOTS
# ══════════════════════════════════════════════════════════════════════
log.info(f"\n{'='*70}")
log.info("GENERATING PLOTS")
log.info(f"{'='*70}")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 9,
})

# ── PR Curves (all models, primary scale) ───────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
colors = {'LogisticRegression': '#2196F3', 'SVM': '#4CAF50', 'kNN': '#FF9800',
          'RandomForest': '#F44336', 'XGBoost': '#9C27B0'}

for model_name in MODEL_DEFS:
    res = all_results[PRIMARY_SCALE][model_name]
    if not res['test_predictions']:
        continue

    # Collect all test predictions
    all_y_true = []
    all_y_prob = []
    for pred in res['test_predictions']:
        all_y_true.extend(pred['y_true'])
        all_y_prob.extend(pred['y_prob'])

    if len(set(all_y_true)) < 2:
        continue

    from sklearn.metrics import precision_recall_curve
    prec, rec, _ = precision_recall_curve(all_y_true, all_y_prob)
    pr_auc = average_precision_score(all_y_true, all_y_prob)

    ax.plot(rec, prec, color=colors.get(model_name, '#000000'),
            label=f'{model_name} (AP={pr_auc:.3f})', linewidth=2)

# Baseline (random)
pos_rate = np.mean([v for pred in all_results[PRIMARY_SCALE]['LogisticRegression']['test_predictions']
                      for v in pred['y_true']])
ax.axhline(pos_rate, color='gray', linestyle='--', alpha=0.5, label=f'Baseline ({pos_rate:.3f})')

ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title(f'PR Curves — {PRIMARY_SCALE}m Summary Features (40-pass)')
ax.legend(loc='lower left')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'PR_curves_summary_40.png', dpi=150, bbox_inches='tight')
plt.close(fig)
log.info("Saved PR_curves_summary_40.png")

# ── Per-scale comparison ────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
model_names = list(MODEL_DEFS.keys())
x = np.arange(len(model_names))
width = 0.45

for i, scale in enumerate(SCALES):
    ax = axes[i]
    means = []
    stds = []
    valid_models = []
    for mn in model_names:
        mrep = baseline_report['per_scale'][str(scale)].get(mn, {})
        if mrep.get('pr_auc_mean') is not None:
            means.append(mrep['pr_auc_mean'])
            stds.append(mrep['pr_auc_std'] or 0)
            valid_models.append(mn)

    bars = ax.bar(range(len(valid_models)), means, yerr=stds, capsize=5,
                  color=[colors.get(m, '#888') for m in valid_models], edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(valid_models)))
    ax.set_xticklabels(valid_models, rotation=45, ha='right', fontsize=8)
    ax.set_title(f'{scale}m Scale')
    ax.set_ylabel('PR-AUC' if i == 0 else '')
    ax.set_ylim([0, max(1.0, max(means) * 1.3)])
    ax.grid(axis='y', alpha=0.3)

    # Annotate values
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)

fig.suptitle('Per-Scale PR-AUC Comparison — 40-Pass Benchmark', fontsize=14)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'per-scale-comparison-summary.png', dpi=150, bbox_inches='tight')
plt.close(fig)
log.info("Saved per-scale-comparison-summary.png")

# ── Confusion Matrices (best model, each scale) ─────────────────────
fig, axes = plt.subplots(len(SCALES), len(MODEL_DEFS), figsize=(5*len(MODEL_DEFS), 4*len(SCALES)))
if len(SCALES) == 1 and len(MODEL_DEFS) == 1:
    axes = np.array([[axes]])
elif len(SCALES) == 1:
    axes = axes.reshape(1, -1)
elif len(MODEL_DEFS) == 1:
    axes = axes.reshape(-1, 1)

for i, scale in enumerate(SCALES):
    for j, model_name in enumerate(MODEL_DEFS):
        ax = axes[i, j]
        res = all_results[scale][model_name]

        if not res['test_predictions']:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{model_name} ({scale}m)')
            continue

        # Sum confusion matrices across repeats
        all_y_true = []
        all_y_pred = []
        for pred in res['test_predictions']:
            all_y_true.extend(pred['y_true'])
            all_y_pred.extend((np.array(pred['y_prob']) >= pred['threshold']).astype(int).tolist())

        from sklearn.metrics import confusion_matrix as cmat
        cm = cmat(all_y_true, all_y_pred)

        im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
        ax.set_title(f'{model_name} ({scale}m)')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Neg', 'Pos'])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Neg', 'Pos'])

        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha='center', va='center',
                       fontsize=12, fontweight='bold',
                       color='white' if cm[r, c] > cm.max()/2 else 'black')

fig.suptitle('Confusion Matrices — All Models × Scales', fontsize=14)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'conf_matrices_summary_40.png', dpi=150, bbox_inches='tight')
plt.close(fig)
log.info("Saved conf_matrices_summary_40.png")

# ── Localization Error CDF ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))

for model_name in MODEL_DEFS:
    res = all_results[PRIMARY_SCALE][model_name]
    if not res['test_predictions']:
        continue

    # Collect all localization errors
    all_loc_errors = []
    for pred in res['test_predictions']:
        # Get df_test for this repeat and compute loc errors
        pass

    # Alternative: use the stored loc metrics
    loc_med = res['loc_median']
    loc_p90 = res['loc_p90']

    # Just plot using stored metrics as summary points
    valid_med = [x for x in loc_med if x is not None]
    if valid_med:
        ax.scatter([np.mean(valid_med)], [0.5], marker='o', s=100,
                  color=colors.get(model_name, '#000'),
                  label=f'{model_name} (median={np.mean(valid_med):.0f}m)')
        ax.errorbar([np.mean(valid_med)], [0.5],
                    xerr=[[np.mean(valid_med) - (np.percentile(valid_med, 25) if len(valid_med) > 1 else 0)],
                          [(np.percentile(valid_med, 75) if len(valid_med) > 1 else 0) - np.mean(valid_med)]],
                    color=colors.get(model_name, '#000'), capsize=3, alpha=0.5)

ax.set_xlabel('Localization Error (m)')
ax.set_ylabel('CDF (estimated)')
ax.set_title(f'Localization Error Summary — {PRIMARY_SCALE}m Scale')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'loc_error_cdf_summary_40.png', dpi=150, bbox_inches='tight')
plt.close(fig)
log.info("Saved loc_error_cdf_summary_40.png")

# ══════════════════════════════════════════════════════════════════════
# 8. FINAL PERMUTATION IMPORTANCE (RF & XGB)
# ══════════════════════════════════════════════════════════════════════
log.info(f"\n{'='*70}")
log.info("PERMUTATION IMPORTANCE")
log.info(f"{'='*70}")

from sklearn.inspection import permutation_importance as perm_imp

for model_name in ['RandomForest', 'XGBoost']:
    model_path = MODEL_DIR / f"{model_name}_best_summary_40.joblib"
    scaler_path = MODEL_DIR / "scaler_summary_40.joblib"
    if not model_path.exists():
        continue

    import joblib
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Use primary scale test data from last repeat
    scale = PRIMARY_SCALE
    X = X_centered_by_scale[scale]
    df = parquet_by_scale[scale]
    y = df['label'].values.astype(int)

    tv_passes = all_cv_folds[-1]['train_val_passes']
    test_passes = all_cv_folds[-1]['test_passes']

    test_mask = df['pass_id'].isin(test_passes)
    X_te = scaler.transform(X[test_mask])
    y_te = y[test_mask]

    try:
        r = perm_imp(clf, X_te, y_te, n_repeats=10, random_state=42, n_jobs=-1, scoring='average_precision')
        perm_df = pd.DataFrame({
            'feature': FEATURE_NAMES_240,
            'importance': r.importances_mean,
            'importance_std': r.importances_std,
        }).sort_values('importance', ascending=False)
        perm_path = REPORT_DIR / f"feature_importance_{model_name}_permutation.csv"
        perm_df.to_csv(perm_path, index=False)
        log.info(f"  {model_name} permutation importance saved (top 5):")
        for _, row in perm_df.head(5).iterrows():
            log.info(f"    {row['feature']}: {row['importance']:.6f} ± {row['importance_std']:.6f}")
    except Exception as e:
        log.error(f"  {model_name} permutation importance failed: {e}")

# ══════════════════════════════════════════════════════════════════════
# 9. SUMMARY
# ══════════════════════════════════════════════════════════════════════
log.info(f"\n{'='*70}")
log.info("TRAINING COMPLETE")
log.info(f"{'='*70}")
log.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
log.info(f"Outputs:")

output_files = [
    REPORT_DIR / 'baseline_strict_new40_report.json',
    REPORT_DIR / 'bootstrap_ci_pr_auc.json',
    PLOT_DIR / 'PR_curves_summary_40.png',
    PLOT_DIR / 'per-scale-comparison-summary.png',
    PLOT_DIR / 'conf_matrices_summary_40.png',
    PLOT_DIR / 'loc_error_cdf_summary_40.png',
    DATA_DIR / 'cv_folds_summary_40.json',
    MODEL_DIR / 'LogisticRegression_best_summary_40.joblib',
    MODEL_DIR / 'RandomForest_best_summary_40.joblib',
    MODEL_DIR / 'XGBoost_best_summary_40.joblib',
    MODEL_DIR / 'SVM_best_summary_40.joblib',
    MODEL_DIR / 'kNN_best_summary_40.joblib',
    MODEL_DIR / 'scaler_summary_40.joblib',
    REPORT_DIR / 'feature_importance_RandomForest.csv',
    REPORT_DIR / 'feature_importance_XGBoost.csv',
    REPORT_DIR / 'feature_importance_RandomForest_permutation.csv',
    REPORT_DIR / 'feature_importance_XGBoost_permutation.csv',
    LOG_PATH,
]

for f in output_files:
    exists = "✓" if f.exists() else "✗"
    log.info(f"  [{exists}] {f}")

print("\n=== TRAINING COMPLETE ===")
print(f"Report: {REPORT_DIR / 'baseline_strict_new40_report.json'}")
print(f"Bootstrap CI: {REPORT_DIR / 'bootstrap_ci_pr_auc.json'}")
