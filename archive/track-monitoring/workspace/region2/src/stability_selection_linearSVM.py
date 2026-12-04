#!/usr/bin/env python
"""
Stability Feature Selection + LinearSVM training on the 40-pass benchmark.
Performs stability selection via L1-regularized LogisticRegression bootstraps,
then trains a calibrated LinearSVC on the selected features.
"""
import sys, os, json, time, warnings, logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── Logging ────────────────────────────────────────────────────────────
LOG_PATH = Path(__file__).resolve().parent.parent / 'experiments/logs/stability_selection_linearSVM.log'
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

# ── Paths ───────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data_processed'
FEAT_DIR = DATA / 'features_new_benchmark_40'
MODEL_DIR = BASE / 'experiments/models'
REPORT_DIR = BASE / 'experiments/reports'
PLOT_DIR = BASE / 'experiments/plots'
DATA_DIR = BASE / 'experiments/data'
LOG_DIR = BASE / 'experiments/logs'
FEATURES_DIR = BASE / 'experiments/features'
for d in [MODEL_DIR, REPORT_DIR, PLOT_DIR, DATA_DIR, LOG_DIR, FEATURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LABELS_PATH = DATA / 'labels_strict60.csv'
BASELINE_REPORT_PATH = REPORT_DIR / 'baseline_strict_new40_randomized_report.json'

# ── Parameters ──────────────────────────────────────────────────────────
SEEDS = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209]
N_REPEATS = 10
N_BOOTSTRAPS = 100
N_INNER_FOLDS = 3
TEST_SIZE = 7
MAX_SPLIT_ATTEMPTS = 50
SCALE = 250

# Stability selection params
C_GRID_L1 = [0.01, 0.1, 1.0]
SELECTION_FREQ_THRESHOLD = 0.6
MIN_FEATURES_THRESHOLD = 10
FALLBACK_THRESHOLD = 0.5

# SVM grid
C_GRID_SVM = [1e-3, 1e-2, 1e-1, 1, 10]

# Pre-filtering params
VARIANCE_THRESHOLD = 1e-10
CORRELATION_THRESHOLD = 0.95
AP_LOW_FILTER_ENABLED = False
AP_FILTER_MULTIPLIER = 0.51

log.info("=" * 70)
log.info("STABILITY SELECTION + LineaSVM — 40-PASS BENCHMARK")
log.info("=" * 70)

# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════
log.info("Loading data...")

labels_df = pd.read_csv(LABELS_PATH)
scale_str = str(SCALE)

# Load features
npz_path = FEAT_DIR / f'windows/{SCALE}/feature_vectors_summary.npz'
pq_path = FEAT_DIR / f'windows/{SCALE}/features_windows_{SCALE}.parquet'
d = np.load(npz_path, allow_pickle=True)
X_raw = d['vectors']
df_pq = pd.read_parquet(pq_path)
d.close()
log.info(f"  Features: {X_raw.shape}, parquet: {df_pq.shape[0]} windows")

# ── Feature names (240) ──────────────────────────────────────────────────
FEATURE_NAMES_PER_AXIS = [
    "mean", "std", "rms", "peak", "peak_to_peak", "energy",
    "skewness", "kurtosis", "zero_crossing_rate", "crest_factor",
    "psd_0-50Hz", "psd_50-200Hz", "psd_200-1000Hz", "psd_total",
    "dwt_level1_energy", "dwt_level2_energy", "dwt_level3_energy", "dwt_approx_energy",
    "envelope_rms", "envelope_peak"
]
AXES = ['x', 'y', 'z']
STAT_NAMES = ['mean', 'std', 'max', 'median']
FEATURE_NAMES_240 = []
for stat in STAT_NAMES:
    for axis in AXES:
        for feat in FEATURE_NAMES_PER_AXIS:
            FEATURE_NAMES_240.append(f"{axis}_{feat}_{stat}")

# Verify feature count
assert len(FEATURE_NAMES_240) == X_raw.shape[1], (
    f"Expected 240 features, got {X_raw.shape[1]}"
)

# Merge with labels
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
lbl_scale = labels_df[labels_df['window_size'] == SCALE].copy()
lbl_scale['center_rounded'] = lbl_scale['center_pos'].round(3)
merged = df_pq.merge(
    lbl_scale[['pass_id', 'center_rounded', 'label', 'matched_event_id',
               'all_matched_events', 'maintenance_date', 'maintenance_type',
               'spatial_dist_m', 'time_diff_days']],
    on=['pass_id', 'center_rounded'], how='left', suffixes=('_pq', '_lbl')
)
missing = merged['label'].isna()
if missing.any():
    log.warning(f"  {missing.sum()} rows unmerged, retrying exact center_pos")
    for idx in merged[missing].index:
        row = merged.loc[idx]
        lbl_match = lbl_scale[lbl_scale['pass_id'] == row['pass_id']]
        if not lbl_match.empty:
            closest_idx = (lbl_match['center_pos'] - row['center_pos']).abs().idxmin()
            closest = lbl_match.loc[closest_idx]
            if abs(closest['center_pos'] - row['center_pos']) < 1.0:
                for col in ['label', 'matched_event_id', 'all_matched_events',
                            'maintenance_date', 'maintenance_type', 'spatial_dist_m', 'time_diff_days']:
                    merged.at[idx, col] = closest[col]
merged['label'] = merged['label'].fillna(0).astype(int)
df_full = merged.reset_index(drop=True)
y_full = df_full['label'].values.astype(int)

all_pass_ids = np.array(sorted(df_full['pass_id'].unique()))
labels_by_pass = {}
for pid in all_pass_ids:
    labels_by_pass[pid] = int(df_full.loc[df_full['pass_id'] == pid, 'label'].max())

pos_passes = sorted([p for p in all_pass_ids if labels_by_pass[p] > 0])
neg_passes = sorted([p for p in all_pass_ids if labels_by_pass[p] == 0])
log.info(f"  {len(all_pass_ids)} passes: {len(pos_passes)} pos, {len(neg_passes)} neg")
log.info(f"  Windows: {len(df_full)}, pos_ratio={y_full.mean():.4f}")

# ══════════════════════════════════════════════════════════════════════════
# 2. IMPORTS & UTILITIES
# ══════════════════════════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                              recall_score, confusion_matrix, roc_auc_score,
                              precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import joblib


def compute_pass_means(X, df):
    """Compute per-pass mean vectors."""
    pass_ids = df['pass_id'].values
    unique_passes = np.unique(pass_ids)
    return {pid: X[pass_ids == pid].mean(axis=0) for pid in unique_passes}


def apply_per_pass_centering(X, df, pass_means):
    """Subtract per-pass mean from each window's feature vector."""
    Xc = X.copy()
    pass_ids = df['pass_id'].values
    for pid, pmean in pass_means.items():
        Xc[pass_ids == pid] -= pmean
    return Xc


def compute_metrics(y_true, y_prob):
    """Compute classification metrics."""
    y_pred = (y_prob >= 0.5).astype(int)
    pr_auc = average_precision_score(y_true, y_prob)
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresh[best_idx] if best_idx < len(thresh) else 0.5
    best_f1 = f1_scores[best_idx]
    y_pred_f1 = (y_prob >= best_thresh).astype(int)
    prec_r80 = prec[np.argmin(np.abs(rec - 0.8))]
    rec_p80 = rec[np.argmin(np.abs(prec - 0.8))]
    cm = confusion_matrix(y_true, y_pred_f1).tolist()
    roc_auc = roc_auc_score(y_true, y_prob)
    return {
        'pr_auc': float(pr_auc),
        'roc_auc': float(roc_auc),
        'best_f1': float(best_f1),
        'best_threshold': float(best_thresh),
        'precision_at_best_f1': float(precision_score(y_true, y_pred_f1, zero_division=0)),
        'recall_at_best_f1': float(recall_score(y_true, y_pred_f1, zero_division=0)),
        'precision_at_recall_0.8': float(prec_r80),
        'recall_at_precision_0.8': float(rec_p80),
        'confusion_matrix': cm,
    }


def localization_metrics(df_test, y_prob, threshold):
    """Compute localization metrics."""
    df = df_test.copy()
    df['y_prob'] = y_prob
    df['y_pred'] = (y_prob >= threshold).astype(int)
    detected = df[(df['y_pred'] == 1) & (df['label'] == 1)]
    n_pos = int(df['label'].sum())
    if n_pos == 0 or len(detected) == 0:
        return {
            'median_loc_error_m': None, 'p90_loc_error_m': None,
            'hit_rate_50m': 0.0, 'hit_rate_100m': 0.0, 'hit_rate_250m': 0.0,
            'n_detected': len(detected), 'n_pos': n_pos,
        }
    locs = [abs(v) for v in detected['spatial_dist_m'].dropna()]
    return {
        'median_loc_error_m': float(np.median(locs)) if locs else None,
        'p90_loc_error_m': float(np.percentile(locs, 90)) if locs else None,
        'hit_rate_50m': float(sum(1 for e in locs if e <= 50) / n_pos),
        'hit_rate_100m': float(sum(1 for e in locs if e <= 100) / n_pos),
        'hit_rate_250m': float(sum(1 for e in locs if e <= 250) / n_pos),
        'n_detected': int(len(detected)), 'n_pos': n_pos,
    }


def random_test_split(all_pass_ids, labels_by_pass, test_size, rng, max_attempts=50):
    """
    Randomly sample test passes (>=3 passes, train must have >=1 positive).
    Returns (train_val_passes, test_passes, attempts) or (None, None, max_attempts).
    """
    pos_passes = [p for p in all_pass_ids if labels_by_pass[p] > 0]
    neg_passes = [p for p in all_pass_ids if labels_by_pass[p] == 0]
    n_pos = len(pos_passes)
    n_neg = len(neg_passes)

    for attempt in range(max_attempts):
        max_pos_in_test = min(n_pos - 1, test_size)
        min_pos_in_test = 0
        n_pos_test = rng.randint(min_pos_in_test, max_pos_in_test + 1)
        n_neg_test = min(test_size - n_pos_test, n_neg)
        if n_neg_test < 1:
            continue
        if n_pos_test + n_neg_test < 3:
            if n_neg > n_neg_test:
                n_neg_test = min(test_size - n_pos_test, n_neg)
            if n_pos_test + n_neg_test < 3:
                n_pos_test = min(3 - n_neg_test, max_pos_in_test)
        if n_pos_test + n_neg_test < 3:
            continue
        test_pos = list(rng.choice(pos_passes, size=n_pos_test, replace=False)) if n_pos_test > 0 else []
        remaining_pos = [p for p in pos_passes if p not in test_pos]
        test_neg = list(rng.choice(neg_passes, size=n_neg_test, replace=False))
        remaining_neg = [p for p in neg_passes if p not in test_neg]
        train_val = remaining_pos + remaining_neg
        test = test_pos + test_neg
        train_pos_count = sum(1 for p in train_val if labels_by_pass[p] > 0)
        if train_pos_count < 1:
            continue
        if len(test) < 3:
            continue
        rng.shuffle(train_val)
        rng.shuffle(test)
        return sorted(train_val), sorted(test), attempt + 1
    return None, None, max_attempts


def univariate_ap(X, y):
    """Compute univariate AP for each feature."""
    n_features = X.shape[1]
    aps = np.zeros(n_features)
    for j in range(n_features):
        col = X[:, j]
        if np.std(col) < 1e-12:
            aps[j] = 0.0
            continue
        aps[j] = average_precision_score(y, col)
    return aps


def pre_filter_features(X_train, y_train, feature_names, variance_threshold, corr_threshold,
                         ap_filter_enabled, ap_filter_multiplier):
    """
    Pre-filter features on training data only:
      1. Remove features with variance < variance_threshold
      2. For pairs with |r| > corr_threshold, keep feature with higher univariate AP
      3. Optionally drop features with AP < ap_filter_multiplier * baseline_rate
    Returns: (filtered_X_train, kept_indices, filter_log)
    """
    n_features = X_train.shape[1]
    kept = np.ones(n_features, dtype=bool)
    filter_log = {}

    # Step 1: Variance filtering
    variances = X_train.var(axis=0)
    low_var_mask = variances < variance_threshold
    n_low_var = int(low_var_mask.sum())
    kept[low_var_mask] = False
    filter_log['n_removed_low_variance'] = n_low_var
    log.info(f"  Pre-filter: removed {n_low_var}/{n_features} features with variance < {variance_threshold}")

    if n_low_var == n_features:
        log.error("  ALL features removed by variance filter!")
        return X_train, np.arange(n_features), filter_log

    # Compute univariate AP on currently kept features
    kept_idx = np.where(kept)[0]
    X_tmp = X_train[:, kept_idx]
    aps_all = np.full(n_features, -1.0)
    aps_all[kept_idx] = univariate_ap(X_tmp, y_train)

    # Step 2: Correlation filtering among kept features
    remaining_idx = np.where(kept)[0]
    X_rem = X_train[:, remaining_idx]
    corr_matrix = np.corrcoef(X_rem, rowvar=False)
    n_corr_removed = 0
    removed_by_corr = set()
    for i in range(len(remaining_idx)):
        if remaining_idx[i] in removed_by_corr:
            continue
        for j in range(i + 1, len(remaining_idx)):
            if remaining_idx[j] in removed_by_corr:
                continue
            if abs(corr_matrix[i, j]) > corr_threshold:
                ap_i = aps_all[remaining_idx[i]]
                ap_j = aps_all[remaining_idx[j]]
                if ap_i >= ap_j:
                    removed_by_corr.add(remaining_idx[j])
                else:
                    removed_by_corr.add(remaining_idx[i])
                n_corr_removed += 1
    for idx in removed_by_corr:
        kept[idx] = False
    filter_log['n_removed_correlation'] = n_corr_removed
    log.info(f"  Pre-filter: removed {n_corr_removed} features by correlation > {corr_threshold}")

    # Step 3: Optional AP low filter
    n_ap_removed = 0
    if ap_filter_enabled:
        baseline_rate = float(y_train.mean())
        ap_threshold = ap_filter_multiplier * baseline_rate
        kept_idx2 = np.where(kept)[0]
        for idx in kept_idx2:
            if aps_all[idx] < ap_threshold:
                kept[idx] = False
                n_ap_removed += 1
        filter_log['n_removed_low_ap'] = n_ap_removed
        filter_log['ap_threshold'] = ap_threshold
        log.info(f"  Pre-filter: removed {n_ap_removed} features with AP < {ap_threshold:.6f}")
    else:
        filter_log['n_removed_low_ap'] = 0
        filter_log['ap_threshold'] = None

    filter_log['n_total_removed'] = int(np.sum(~kept))
    filter_log['n_kept'] = int(np.sum(kept))
    filter_log['kept_indices'] = np.where(kept)[0].tolist()
    filter_log['removed_indices'] = np.where(~kept)[0].tolist()

    log.info(f"  Pre-filter complete: {filter_log['n_kept']}/{n_features} features kept")
    return X_train[:, kept] if filter_log['n_kept'] > 0 else X_train, np.where(kept)[0], filter_log


def stability_selection(X_train, y_train, n_bootstraps, c_grid, selection_threshold,
                        min_features, fallback_threshold):
    """
    Stability selection via L1-regularized LogisticRegression bootstraps.
    Returns: (selected_indices, selection_frequencies, best_C, bootstrap_details)
    """
    n_samples, n_features = X_train.shape
    rng = np.random.RandomState(42)

    # accumulated selection counts per C
    selection_counts = {c: np.zeros(n_features, dtype=int) for c in c_grid}
    # out-of-bag predictions per C (for validation PR-AUC)
    oob_scores = {c: [] for c in c_grid}
    # track number of bootstraps where each C actually ran
    n_bootstraps_effective = {c: 0 for c in c_grid}

    for b in range(n_bootstraps):
        # Window-level bootstrap
        boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
        oob_idx = np.setdiff1d(np.arange(n_samples), boot_idx)

        X_boot = X_train[boot_idx]
        y_boot = y_train[boot_idx]
        X_oob = X_train[oob_idx] if len(oob_idx) > 0 else None
        y_oob = y_train[oob_idx] if len(oob_idx) > 0 else None

        # Check: bootstrap must have both classes
        if y_boot.sum() == 0 or (len(y_boot) - y_boot.sum()) == 0:
            continue

        for c_val in c_grid:
            clf = LogisticRegression(
                penalty='l1', solver='liblinear', C=c_val,
                class_weight='balanced', max_iter=5000, random_state=b,
                fit_intercept=True,
            )
            try:
                clf.fit(X_boot, y_boot)
            except Exception:
                continue

            n_bootstraps_effective[c_val] += 1

            # Record non-zero coefficients
            nonzero = np.abs(clf.coef_[0]) > 1e-10
            selection_counts[c_val][nonzero] += 1

            # OOB PR-AUC
            if X_oob is not None and len(y_oob) > 0 and len(np.unique(y_oob)) > 1:
                try:
                    y_oob_prob = clf.predict_proba(X_oob)[:, 1]
                    oob_scores[c_val].append(average_precision_score(y_oob, y_oob_prob))
                except Exception:
                    pass

        if (b + 1) % 20 == 0:
            log.info(f"    Bootstrap {b + 1}/{n_bootstraps} complete")

    # Compute selection frequencies: divide selection counts by effective bootstraps
    n_effective = {}
    for c in c_grid:
        n_eff = max(1, n_bootstraps_effective[c])
        n_effective[c] = n_eff

    selection_freq = {}
    for c in c_grid:
        selection_freq[c] = selection_counts[c] / max(1, n_effective[c])

    # Average OOB PR-AUC per C
    avg_oob_pr_auc = {}
    for c in c_grid:
        scores = oob_scores[c]
        avg_oob_pr_auc[c] = float(np.mean(scores)) if scores else 0.0

    # Choose best C by average OOB PR-AUC
    best_c = max(avg_oob_pr_auc, key=avg_oob_pr_auc.get)
    log.info(f"    Best C (by OOB PR-AUC): {best_c} (avg OOB PR-AUC={avg_oob_pr_auc[best_c]:.4f})")
    for c in c_grid:
        log.info(f"      C={c}: avg OOB PR-AUC={avg_oob_pr_auc[c]:.4f}, n_features_selected@0.6={int((selection_freq[c] >= selection_threshold).sum())}")

    # Select features at best C with threshold
    freq_best = selection_freq[best_c]
    selected_mask = freq_best >= selection_threshold
    n_selected = int(selected_mask.sum())

    log.info(f"    Selected {n_selected} features at threshold {selection_threshold}")

    if n_selected < min_features:
        log.warning(f"    Selected only {n_selected} features (< {min_features}), lowering threshold to {fallback_threshold}")
        selected_mask = freq_best >= fallback_threshold
        n_selected = int(selected_mask.sum())
        log.info(f"    Selected {n_selected} features at fallback threshold {fallback_threshold}")

    if n_selected == 0:
        log.error("    NO features selected! Keeping top 20 features by frequency.")
        top_indices = np.argsort(freq_best)[::-1][:20]
        selected_mask = np.zeros(n_features, dtype=bool)
        selected_mask[top_indices] = True
        n_selected = 20

    selected_indices = np.where(selected_mask)[0]

    bootstrap_details = {
        'n_effective_bootstraps': int(n_effective[best_c]),
        'selection_frequencies_by_C': {str(c): selection_freq[c].tolist() for c in c_grid},
        'avg_oob_pr_auc_by_C': {str(c): avg_oob_pr_auc[c] for c in c_grid},
        'n_selected_by_C': {str(c): int((selection_freq[c] >= selection_threshold).sum()) for c in c_grid},
    }

    return selected_indices, selection_freq[best_c], best_c, bootstrap_details


def inner_cv_linear_svm(X_train, y_train, groups_train, selected_indices, c_grid, n_folds):
    """
    Inner CV for LinearSVM hyperparameter C on selected features.
    Uses GroupKFold + CalibratedClassifierCV(sigmoid, cv=3) for probability estimates.
    Returns: (best_C, cv_results)
    """
    X_sel = X_train[:, selected_indices]
    cv_results = {}

    for c_val in c_grid:
        fold_scores = []
        gkf = GroupKFold(n_splits=n_folds)
        for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X_sel, y_train, groups_train)):
            if y_train[tr_idx].sum() == 0 or y_train[val_idx].sum() == 0:
                continue
            X_tr, X_val = X_sel[tr_idx], X_sel[val_idx]
            y_tr, y_val = y_train[tr_idx], y_train[val_idx]

            base_svm = LinearSVC(
                C=c_val, max_iter=10000, class_weight='balanced',
                dual=False, random_state=42, fit_intercept=True,
            )
            calib = CalibratedClassifierCV(estimator=base_svm, method='sigmoid', cv=3)
            try:
                calib.fit(X_tr, y_tr)
                y_prob = calib.predict_proba(X_val)[:, 1]
                score = average_precision_score(y_val, y_prob)
                fold_scores.append(score)
            except Exception as e:
                log.warning(f"      C={c_val}, fold {fold_idx} failed: {e}")
                continue

        if fold_scores:
            cv_results[c_val] = {
                'mean_val_pr_auc': float(np.mean(fold_scores)),
                'std_val_pr_auc': float(np.std(fold_scores)),
                'fold_scores': [float(s) for s in fold_scores],
                'n_successful_folds': len(fold_scores),
            }
            log.info(f"    C={c_val}: mean PR-AUC={cv_results[c_val]['mean_val_pr_auc']:.4f} "
                     f"± {cv_results[c_val]['std_val_pr_auc']:.4f} ({len(fold_scores)} folds)")
        else:
            cv_results[c_val] = {
                'mean_val_pr_auc': 0.0, 'std_val_pr_auc': 0.0,
                'fold_scores': [], 'n_successful_folds': 0,
            }
            log.warning(f"    C={c_val}: NO successful folds!")

    # Pick best C
    valid_c_results = {c: r for c, r in cv_results.items() if r['n_successful_folds'] > 0}
    if not valid_c_results:
        log.warning("    No valid C found, using C=1.0")
        best_c = 1.0
    else:
        best_c = max(valid_c_results, key=lambda c: valid_c_results[c]['mean_val_pr_auc'])

    return best_c, cv_results


# ══════════════════════════════════════════════════════════════════════════
# 3. MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════
overall_start = time.time()

per_repeat_results = []
all_test_y_true = []
all_test_y_prob = []
failed_repeats = []
resample_log = []
feature_selection_counts = np.zeros(240, dtype=int)  # count across repeats

for rep_idx, seed in enumerate(SEEDS):
    log.info(f"\n{'=' * 60}")
    log.info(f"REPEAT {rep_idx + 1}/{N_REPEATS} (seed={seed})")
    log.info(f"{'=' * 60}")

    rng = np.random.RandomState(seed)

    # ── 3a. Random test split ─────────────────────────────────────────
    train_val_passes, test_passes, attempts = random_test_split(
        all_pass_ids, labels_by_pass, TEST_SIZE, rng, MAX_SPLIT_ATTEMPTS
    )

    if train_val_passes is None:
        log.error(f"  FAILED after {attempts} attempts — no valid split found!")
        failed_repeats.append({'repeat': rep_idx + 1, 'seed': seed,
                               'attempts': attempts, 'reason': 'no valid split'})
        continue

    if attempts > 1:
        log.warning(f"  Split found after {attempts} attempts")
        resample_log.append({'repeat': rep_idx + 1, 'seed': seed, 'attempts': attempts})

    train_pos = sum(1 for p in train_val_passes if labels_by_pass[p] > 0)
    test_pos = sum(1 for p in test_passes if labels_by_pass[p] > 0)
    log.info(f"  Train+Val: {len(train_val_passes)} passes (pos={train_pos})")
    log.info(f"  Test: {len(test_passes)} passes (pos={test_pos})")
    log.info(f"  Test passes: {test_passes}")

    # ── 3b. Build masks & center ──────────────────────────────────────
    tv_mask = df_full['pass_id'].isin(train_val_passes)
    test_mask = df_full['pass_id'].isin(test_passes)
    X_tv_raw = X_raw[tv_mask.values]
    X_test_raw = X_raw[test_mask.values]
    y_tv = y_full[tv_mask.values]
    y_test = y_full[test_mask.values]
    df_tv = df_full.loc[tv_mask].copy()
    df_test = df_full.loc[test_mask].copy()

    # Per-pass centering
    pass_means_tv = compute_pass_means(X_tv_raw, df_tv)
    X_tv = apply_per_pass_centering(X_tv_raw, df_tv, pass_means_tv)
    pass_means_test = compute_pass_means(X_test_raw, df_test)
    X_test_ctr = apply_per_pass_centering(X_test_raw, df_test, pass_means_test)

    groups_tv = df_tv['pass_id'].values

    log.info(f"  TV shape: {X_tv.shape}, Test shape: {X_test_ctr.shape}")

    # ── 3c. Pre-filtering on training data ─────────────────────────────
    X_tv_filt, kept_indices, filter_log = pre_filter_features(
        X_tv, y_tv, FEATURE_NAMES_240,
        VARIANCE_THRESHOLD, CORRELATION_THRESHOLD,
        AP_LOW_FILTER_ENABLED, AP_FILTER_MULTIPLIER,
    )

    if filter_log['n_kept'] == 0:
        log.error(f"  ALL {filter_log['n_total_removed']} features removed by pre-filter! Skipping repeat.")
        failed_repeats.append({'repeat': rep_idx + 1, 'seed': seed,
                               'reason': 'all features removed by pre-filter'})
        continue

    kept_feature_names = [FEATURE_NAMES_240[i] for i in kept_indices]
    n_kept = filter_log['n_kept']
    log.info(f"  After pre-filter: {n_kept} features")

    # ── 3d. Stability selection (on kept features, using raw indices) ─
    log.info(f"  Starting stability selection ({N_BOOTSTRAPS} bootstraps)...")
    t_ss = time.time()

    # Stability selection operates on the filtered feature space
    selected_indices_in_filt, selection_freq_filt, best_c_stab, bootstrap_details = stability_selection(
        X_tv_filt, y_tv, N_BOOTSTRAPS, C_GRID_L1, SELECTION_FREQ_THRESHOLD,
        MIN_FEATURES_THRESHOLD, FALLBACK_THRESHOLD
    )

    # Map back to original feature indices
    selected_indices_orig = kept_indices[selected_indices_in_filt]

    n_selected = len(selected_indices_orig)
    selected_feature_names = [FEATURE_NAMES_240[i] for i in selected_indices_orig]

    # Track across repeats
    for idx in selected_indices_orig:
        feature_selection_counts[idx] += 1

    log.info(f"  Stability selection took {time.time() - t_ss:.1f}s")
    log.info(f"  Selected {n_selected} features (in original 240 space)")

    if n_selected == 0:
        log.error("  NO features selected after stability selection! Skipping repeat.")
        failed_repeats.append({'repeat': rep_idx + 1, 'seed': seed,
                               'reason': 'zero features after stability selection'})
        continue

    # ── 3e. Inner CV for LinearSVM ────────────────────────────────────
    log.info(f"  Inner CV for LinearSVM on {n_selected} features...")
    t_icv = time.time()

    best_c_svm, cv_svm_results = inner_cv_linear_svm(
        X_tv_filt, y_tv, groups_tv, selected_indices_in_filt, C_GRID_SVM, N_INNER_FOLDS
    )

    log.info(f"  Inner CV took {time.time() - t_icv:.1f}s, best C={best_c_svm}")

    # ── 3f. Retrain on full train+val, evaluate on test ───────────────
    log.info(f"  Training final LinearSVM on train+val, evaluating on test...")
    X_tv_sel = X_tv_filt[:, selected_indices_in_filt]
    X_test_sel = X_test_ctr[:, kept_indices][:, selected_indices_in_filt]

    base_svm_final = LinearSVC(
        C=best_c_svm, max_iter=10000, class_weight='balanced',
        dual=False, random_state=seed, fit_intercept=True,
    )
    calib_final = CalibratedClassifierCV(estimator=base_svm_final, method='sigmoid', cv=3)

    try:
        calib_final.fit(X_tv_sel, y_tv)
        y_test_prob = calib_final.predict_proba(X_test_sel)[:, 1]
        metrics = compute_metrics(y_test, y_test_prob)
        loc_met = localization_metrics(df_test, y_test_prob, metrics['best_threshold'])

        log.info(f"  Test PR-AUC={metrics['pr_auc']:.4f}, F1={metrics['best_f1']:.4f}, "
                 f"ROC-AUC={metrics['roc_auc']:.4f}")
        log.info(f"  Loc: median={loc_met['median_loc_error_m']}, p90={loc_met['p90_loc_error_m']}, "
                 f"hit_50={loc_met['hit_rate_50m']:.2f}")

        all_test_y_true.extend(y_test.tolist())
        all_test_y_prob.extend(y_test_prob.tolist())
    except Exception as e:
        log.error(f"  Final training/evaluation failed: {e}")
        failed_repeats.append({'repeat': rep_idx + 1, 'seed': seed,
                               'reason': f'final training failed: {str(e)}'})
        continue

    # ── 3g. Save per-repeat results ────────────────────────────────────
    # Build full selection frequencies array (240)
    # We need to reconstruct: for each original feature, what was its freq
    # in the filtered space if kept, else 0
    selection_freq_full = np.zeros(240)
    full_freq_in_filt = selection_freq_filt  # length = n_kept
    for j, orig_idx in enumerate(kept_indices):
        selection_freq_full[orig_idx] = full_freq_in_filt[j]

    repeat_result = {
        'repeat': rep_idx + 1,
        'seed': seed,
        'scale': SCALE,
        'split_attempts': attempts,
        'train_val_passes': sorted(train_val_passes),
        'test_passes': sorted(test_passes),
        'n_train_val_windows': int(len(df_tv)),
        'n_test_windows': int(len(df_test)),
        'n_train_pos': int(y_tv.sum()),
        'n_test_pos': int(y_test.sum()),
        'pre_filter': {
            'n_kept': filter_log['n_kept'],
            'n_removed_low_variance': filter_log['n_removed_low_variance'],
            'n_removed_correlation': filter_log['n_removed_correlation'],
            'n_removed_low_ap': filter_log['n_removed_low_ap'],
            'ap_threshold': filter_log['ap_threshold'],
            'kept_feature_indices': kept_indices.tolist(),
        },
        'stability_selection': {
            'n_selected': n_selected,
            'selected_indices': selected_indices_orig.tolist(),
            'selected_features': selected_feature_names,
            'selection_frequencies': selection_freq_full.tolist(),
            'best_C_l1': float(best_c_stab),
            'selection_threshold': SELECTION_FREQ_THRESHOLD,
            'bootstrap_details': bootstrap_details,
        },
        'inner_cv': {
            'best_C_svm': float(best_c_svm),
            'cv_results': {str(k): v for k, v in cv_svm_results.items()},
        },
        'test_metrics': metrics,
        'localization': loc_met,
        'test_y_true': y_test.tolist(),
        'test_y_prob': y_test_prob.tolist(),
    }
    per_repeat_results.append(repeat_result)

    # Save per-repeat model
    try:
        joblib.dump(calib_final, MODEL_DIR / f'linearSVM_selected_repeat{rep_idx + 1}.joblib')
    except Exception as e:
        log.warning(f"  Could not save per-repeat model: {e}")

n_successful = len(per_repeat_results)
log.info(f"\n{'=' * 70}")
log.info(f"COMPLETED: {n_successful}/{N_REPEATS} repeats successful")
if failed_repeats:
    log.info(f"FAILED: {len(failed_repeats)} repeats")
    for fr in failed_repeats:
        log.info(f"  Repeat {fr['repeat']} (seed {fr['seed']}): {fr['reason']}")
if n_successful < 3:
    log.error("INSUFFICIENT REPEATS (<3) — ABORTING")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════
# 4. AGGREGATE RESULTS
# ══════════════════════════════════════════════════════════════════════════
total_time = time.time() - overall_start
log.info(f"Total time: {total_time:.1f}s ({total_time / 60:.1f} min)")

# Aggregate test metrics
pr_aucs = [r['test_metrics']['pr_auc'] for r in per_repeat_results]
f1s = [r['test_metrics']['best_f1'] for r in per_repeat_results]
roc_aucs = [r['test_metrics']['roc_auc'] for r in per_repeat_results]
prec_r08s = [r['test_metrics']['precision_at_recall_0.8'] for r in per_repeat_results]
rec_p08s = [r['test_metrics']['recall_at_precision_0.8'] for r in per_repeat_results]
loc_meds = [r['localization']['median_loc_error_m'] for r in per_repeat_results
            if r['localization']['median_loc_error_m'] is not None]
loc_p90s = [r['localization']['p90_loc_error_m'] for r in per_repeat_results
            if r['localization']['p90_loc_error_m'] is not None]
hit50s = [r['localization']['hit_rate_50m'] for r in per_repeat_results]
hit100s = [r['localization']['hit_rate_100m'] for r in per_repeat_results]
hit250s = [r['localization']['hit_rate_250m'] for r in per_repeat_results]

# Bootstrap CI from pooled predictions
def bootstrap_ci_pooled(y_true_list, y_prob_list, n_boot=1000):
    yt = np.array(y_true_list)
    yp = np.array(y_prob_list)
    n = len(yt)
    rng_boot = np.random.RandomState(42)
    scores = []
    for _ in range(n_boot):
        idx = rng_boot.choice(n, size=n, replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        scores.append(average_precision_score(yt[idx], yp[idx]))
    if not scores:
        return {'mean': 0.0, 'std': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0}
    scores = np.array(scores)
    return {
        'mean': float(np.mean(scores)), 'std': float(np.std(scores)),
        'ci_lower': float(np.percentile(scores, 2.5)),
        'ci_upper': float(np.percentile(scores, 97.5)),
    }

bs_ci_pooled = bootstrap_ci_pooled(all_test_y_true, all_test_y_prob, 1000)

# Aggregate selection frequencies across repeats
selection_frequency_across_repeats = np.zeros(240)
for r in per_repeat_results:
    freqs = np.array(r['stability_selection']['selection_frequencies'])
    selection_frequency_across_repeats += freqs
selection_frequency_across_repeats /= max(1, n_successful)

# Rank features by across-repeat selection frequency
sorted_feature_indices = np.argsort(selection_frequency_across_repeats)[::-1]
sorted_feature_names = [FEATURE_NAMES_240[i] for i in sorted_feature_indices]
sorted_feature_freqs = [float(selection_frequency_across_repeats[i]) for i in sorted_feature_indices]
sorted_feature_counts = [int(feature_selection_counts[i]) for i in sorted_feature_indices]

# Top features (consistently selected: count >= n_successful / 2)
consistently_selected = [
    {'feature': FEATURE_NAMES_240[i], 'index': int(i),
     'mean_frequency': float(selection_frequency_across_repeats[i]),
     'n_repeats_selected': int(feature_selection_counts[i])}
    for i in sorted_feature_indices
    if feature_selection_counts[i] >= n_successful / 2
]

# Build report
report = {
    'generated': datetime.now().isoformat(),
    'algorithm': 'stability_selection_linearSVM',
    'parameters': {
        'n_repeats': N_REPEATS,
        'n_successful': n_successful,
        'n_failed': len(failed_repeats),
        'n_bootstraps': N_BOOTSTRAPS,
        'n_inner_folds': N_INNER_FOLDS,
        'test_size': TEST_SIZE,
        'max_split_attempts': MAX_SPLIT_ATTEMPTS,
        'seeds': SEEDS,
        'scale': SCALE,
        'c_grid_l1': C_GRID_L1,
        'c_grid_svm': C_GRID_SVM,
        'selection_freq_threshold': SELECTION_FREQ_THRESHOLD,
        'fallback_threshold': FALLBACK_THRESHOLD,
        'min_features': MIN_FEATURES_THRESHOLD,
        'variance_threshold': VARIANCE_THRESHOLD,
        'correlation_threshold': CORRELATION_THRESHOLD,
        'ap_low_filter_enabled': AP_LOW_FILTER_ENABLED,
        'ap_filter_multiplier': AP_FILTER_MULTIPLIER,
        'per_pass_centering': True,
        'total_time_s': round(total_time, 1),
        'feature_dim': 240,
    },
    'failed_repeats': failed_repeats,
    'resample_log': resample_log,
    'aggregated_metrics': {
        'pr_auc_mean': float(np.mean(pr_aucs)),
        'pr_auc_std': float(np.std(pr_aucs)),
        'pr_auc_median': float(np.median(pr_aucs)),
        'pr_auc_min': float(np.min(pr_aucs)),
        'pr_auc_max': float(np.max(pr_aucs)),
        'pr_auc_values': [float(x) for x in pr_aucs],
        'best_f1_mean': float(np.mean(f1s)),
        'best_f1_std': float(np.std(f1s)),
        'best_f1_values': [float(x) for x in f1s],
        'roc_auc_mean': float(np.mean(roc_aucs)) if roc_aucs else None,
        'roc_auc_std': float(np.std(roc_aucs)) if roc_aucs else None,
        'precision_at_recall_0.8_mean': float(np.mean(prec_r08s)) if prec_r08s else None,
        'precision_at_recall_0.8_std': float(np.std(prec_r08s)) if prec_r08s else None,
        'recall_at_precision_0.8_mean': float(np.mean(rec_p08s)) if rec_p08s else None,
        'recall_at_precision_0.8_std': float(np.std(rec_p08s)) if rec_p08s else None,
        'localization': {
            'median_error_m_mean': float(np.mean(loc_meds)) if loc_meds else None,
            'median_error_m_std': float(np.std(loc_meds)) if loc_meds else None,
            'p90_error_m_mean': float(np.mean(loc_p90s)) if loc_p90s else None,
            'p90_error_m_std': float(np.std(loc_p90s)) if loc_p90s else None,
            'hit_rate_50m_mean': float(np.mean(hit50s)) if hit50s else None,
            'hit_rate_100m_mean': float(np.mean(hit100s)) if hit100s else None,
            'hit_rate_250m_mean': float(np.mean(hit250s)) if hit250s else None,
        },
        'bootstrap_ci_95_pooled': bs_ci_pooled,
        'n_successful_repeats': n_successful,
    },
    'feature_selection': {
        'consistently_selected_features': consistently_selected,
        'n_consistently_selected': len(consistently_selected),
        'all_features_sorted_by_frequency': [
            {'rank': i + 1, 'feature': sorted_feature_names[i],
             'mean_frequency': sorted_feature_freqs[i],
             'n_repeats_selected': sorted_feature_counts[i]}
            for i in range(len(sorted_feature_names))
        ],
    },
    'per_repeat_results': [],
}

# Summarize per-repeat for report (keep key fields, drop large arrays)
for r in per_repeat_results:
    summary = {
        'repeat': r['repeat'],
        'seed': r['seed'],
        'split_attempts': r['split_attempts'],
        'train_val_passes': r['train_val_passes'],
        'test_passes': r['test_passes'],
        'pre_filter': r['pre_filter'],
        'stability_selection': {
            'n_selected': r['stability_selection']['n_selected'],
            'selected_features': r['stability_selection']['selected_features'],
            'best_C_l1': r['stability_selection']['best_C_l1'],
            'selection_threshold': r['stability_selection']['selection_threshold'],
        },
        'inner_cv': r['inner_cv'],
        'test_metrics': r['test_metrics'],
        'localization': r['localization'],
    }
    report['per_repeat_results'].append(summary)

# ── Comparison with baseline ─────────────────────────────────────────────
comparison = None
if BASELINE_REPORT_PATH.exists():
    with open(BASELINE_REPORT_PATH, 'r') as f:
        baseline = json.load(f)
    lr_baseline = baseline.get('per_model', {}).get('LogisticRegression', {})
    baseline_pr_auc_mean = lr_baseline.get('pr_auc_mean')
    baseline_pr_auc_std = lr_baseline.get('pr_auc_std')
    if baseline_pr_auc_mean is not None:
        delta = report['aggregated_metrics']['pr_auc_mean'] - baseline_pr_auc_mean
        comparison = {
            'baseline_model': 'LogisticRegression (full 240d)',
            'baseline_pr_auc_mean': baseline_pr_auc_mean,
            'baseline_pr_auc_std': baseline_pr_auc_std,
            'stability_selection_pr_auc_mean': report['aggregated_metrics']['pr_auc_mean'],
            'stability_selection_pr_auc_std': report['aggregated_metrics']['pr_auc_std'],
            'delta_pr_auc': round(delta, 6),
            'delta_note': 'positive = stability > baseline',
        }
        log.info(f"\n  Comparison vs baseline LR (240d):")
        log.info(f"    Baseline LR: PR-AUC = {baseline_pr_auc_mean:.4f} ± {baseline_pr_auc_std:.4f}")
        log.info(f"    Stability SS: PR-AUC = {report['aggregated_metrics']['pr_auc_mean']:.4f} ± {report['aggregated_metrics']['pr_auc_std']:.4f}")
        log.info(f"    Δ = {delta:+.4f}")
    report['comparison_vs_baseline'] = comparison

# ── Save reports ──────────────────────────────────────────────────────────
with open(REPORT_DIR / 'stability_selection_linearSVM_report.json', 'w') as f:
    json.dump(report, f, indent=2, default=str)
log.info(f"  Report saved to {REPORT_DIR / 'stability_selection_linearSVM_report.json'}")

# Save CV random repeats data
with open(DATA_DIR / 'cv_random_repeats_feature_select.json', 'w') as f:
    cv_export = []
    for r in per_repeat_results:
        cv_export.append({
            'repeat': r['repeat'],
            'seed': r['seed'],
            'split_attempts': r['split_attempts'],
            'train_val_passes': r['train_val_passes'],
            'test_passes': r['test_passes'],
            'pre_filter': r['pre_filter'],
            'stability_selection': r['stability_selection'],
            'inner_cv': r['inner_cv'],
            'test_metrics': r['test_metrics'],
            'localization': r['localization'],
            'test_y_true': r['test_y_true'],
            'test_y_prob': r['test_y_prob'],
        })
    json.dump(cv_export, f, indent=2, default=str)
log.info(f"  CV data saved to {DATA_DIR / 'cv_random_repeats_feature_select.json'}")

# Save selected feature list (ordered by across-repeat frequency)
with open(FEATURES_DIR / 'selected_feature_list.txt', 'w') as f:
    f.write("# Features ordered by across-repeat selection frequency\n")
    f.write(f"# {n_successful}/{N_REPEATS} repeats, {len(consistently_selected)} consistently selected\n")
    f.write("# rank | feature | mean_frequency | n_repeats_selected\n")
    for i in range(len(sorted_feature_names)):
        f.write(f"{i + 1:4d} | {sorted_feature_names[i]:30s} | {sorted_feature_freqs[i]:.4f} | {sorted_feature_counts[i]}\n")
log.info(f"  Feature list saved to {FEATURES_DIR / 'selected_feature_list.txt'}")

# ── Save best model (from repeat with highest test PR-AUC) ────────────────
best_repeat_idx = np.argmax(pr_aucs)
best_repeat = per_repeat_results[best_repeat_idx]
log.info(f"  Best repeat: {best_repeat['repeat']} (seed={best_repeat['seed']}), PR-AUC={pr_aucs[best_repeat_idx]:.4f}")

# Retrain best model on the full train+val of the best repeat
try:
    best_seed = best_repeat['seed']
    best_rng = np.random.RandomState(best_seed)
    best_tv_passes_list = best_repeat['train_val_passes']

    best_tv_mask = df_full['pass_id'].isin(best_tv_passes_list)
    X_best_tv_raw = X_raw[best_tv_mask.values]
    y_best_tv = y_full[best_tv_mask.values]
    df_best_tv = df_full.loc[best_tv_mask].copy()

    # Per-pass centering
    best_pass_means = compute_pass_means(X_best_tv_raw, df_best_tv)
    X_best_tv_ctr = apply_per_pass_centering(X_best_tv_raw, df_best_tv, best_pass_means)

    # Pre-filter (same kept_indices from the best repeat)
    kept_indices_best = np.array(best_repeat['pre_filter']['kept_feature_indices'])
    X_best_tv_filt = X_best_tv_ctr[:, kept_indices_best]

    # Selected features
    sel_indices_in_filt_best = np.array([
        int(np.where(kept_indices_best == idx)[0][0])
        for idx in best_repeat['stability_selection']['selected_indices']
    ])
    X_best_tv_sel = X_best_tv_filt[:, sel_indices_in_filt_best]

    best_c_svm = best_repeat['inner_cv']['best_C_svm']
    best_base_svm = LinearSVC(
        C=best_c_svm, max_iter=10000, class_weight='balanced',
        dual=False, random_state=best_seed, fit_intercept=True,
    )
    best_model = CalibratedClassifierCV(estimator=best_base_svm, method='sigmoid', cv=3)
    best_model.fit(X_best_tv_sel, y_best_tv)
    joblib.dump(best_model, MODEL_DIR / 'linearSVM_selected_features.joblib')
    log.info(f"  Best model saved to {MODEL_DIR / 'linearSVM_selected_features.joblib'}")
except Exception as e:
    log.error(f"  Failed to save best model: {e}")

# ══════════════════════════════════════════════════════════════════════════
# 5. PLOTS
# ══════════════════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Feature Selection Frequency Bar Chart (top 30) ──────────────────────
top_n = min(30, len(sorted_feature_freqs))
fig, ax = plt.subplots(figsize=(14, 8))
top_names = [sorted_feature_names[i] for i in range(top_n)]
top_freqs = [sorted_feature_freqs[i] for i in range(top_n)]
top_counts = [sorted_feature_counts[i] for i in range(top_n)]

colors_bar = ['#2196F3' if cnt >= n_successful / 2 else '#90CAF9'
              for cnt in top_counts]
bars = ax.barh(range(top_n), top_freqs[::-1], color=colors_bar[::-1], edgecolor='white')
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_names[::-1], fontsize=9)
ax.set_xlabel('Mean Selection Frequency Across Repeats')
ax.set_title(f'Top {top_n} Features by Stability Selection Frequency\n'
             f'({N_BOOTSTRAPS} bootstraps × {n_successful} repeats, threshold={SELECTION_FREQ_THRESHOLD})')
ax.axvline(SELECTION_FREQ_THRESHOLD, color='red', ls='--', alpha=0.7,
           label=f'Threshold ({SELECTION_FREQ_THRESHOLD})')
ax.legend(loc='lower right')
ax.invert_xaxis() if False else None
# Add count labels
for i, (freq, cnt) in enumerate(zip(top_freqs[::-1], top_counts[::-1])):
    ax.text(freq + 0.01, i, f'{cnt}/{n_successful}', va='center', fontsize=8, color='#333')
ax.set_xlim(0, 1.15)
fig.tight_layout()
fig.savefig(PLOT_DIR / 'feature_selection_frequency.png', dpi=150, bbox_inches='tight')
plt.close()
log.info(f"  Plot saved: {PLOT_DIR / 'feature_selection_frequency.png'}")

# ── PR Curve (pooled predictions) ───────────────────────────────────────
if all_test_y_true:
    fig, ax = plt.subplots(figsize=(8, 7))
    prec, rec, _ = precision_recall_curve(all_test_y_true, all_test_y_prob)
    ap = average_precision_score(all_test_y_true, all_test_y_prob)
    ax.plot(rec, prec, color='#2196F3', lw=2,
            label=f'Stability SS + LinearSVM (AP={ap:.3f})')
    pos_rate = float(np.mean(y_full))
    ax.axhline(pos_rate, color='gray', ls='--', alpha=0.5,
               label=f'Baseline rate ({pos_rate:.3f})')
    ax.set(xlabel='Recall', ylabel='Precision',
           title=f'PR Curve — Stability Selection + LinearSVM ({SCALE}m)\n'
                 f'{n_successful} pooled repeats, {len(consistently_selected)} consistently selected features',
           xlim=[0, 1], ylim=[0, 1])
    ax.legend(loc='lower left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / 'pr_curve_linearSVM_selected.png', dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"  Plot saved: {PLOT_DIR / 'pr_curve_linearSVM_selected.png'}")

# ── PR-AUC distribution across repeats ───────────────────────────────────
if len(pr_aucs) > 1:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Boxplot
    bp = ax1.boxplot([pr_aucs], patch_artist=True, widths=0.3)
    bp['boxes'][0].set_facecolor('#2196F3')
    bp['boxes'][0].set_alpha(0.6)
    jitter = np.random.RandomState(42).uniform(-0.05, 0.05, len(pr_aucs))
    ax1.scatter(np.ones(len(pr_aucs)) + jitter, pr_aucs, alpha=0.7, s=40,
                c='#1565C0', zorder=5)
    pos_rate_val = float(np.mean(y_full))
    ax1.axhline(pos_rate_val, color='gray', ls='--', alpha=0.5,
                label=f'Baseline rate ({pos_rate_val:.3f})')
    ax1.set(ylabel='PR-AUC', title=f'PR-AUC Across {n_successful} Repeats')
    ax1.set_xticklabels(['Stability SS + LinearSVM'])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # Bar chart
    ax2.bar(range(len(pr_aucs)), pr_aucs, color=['#2196F3' if v >= np.mean(pr_aucs)
              else '#90CAF9' for v in pr_aucs], edgecolor='white')
    ax2.axhline(np.mean(pr_aucs), color='red', ls='--', alpha=0.7,
                label=f'Mean = {np.mean(pr_aucs):.4f}')
    ax2.set(xlabel='Repeat', ylabel='PR-AUC',
            title=f'PR-AUC per Repeat (mean={np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f})')
    ax2.set_xticks(range(len(pr_aucs)))
    ax2.set_xticklabels([f'R{r["repeat"]}' for r in per_repeat_results], rotation=45)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / 'pr_auc_distribution_selected.png', dpi=150, bbox_inches='tight')
    plt.close()

# ── Final summary ────────────────────────────────────────────────────────
log.info(f"\n{'=' * 70}")
log.info(f"DONE — {n_successful}/{N_REPEATS} repeats, {total_time:.0f}s total")
log.info(f"  PR-AUC: {report['aggregated_metrics']['pr_auc_mean']:.4f} ± "
         f"{report['aggregated_metrics']['pr_auc_std']:.4f} "
         f"[{report['aggregated_metrics']['pr_auc_min']:.4f}–{report['aggregated_metrics']['pr_auc_max']:.4f}]")
log.info(f"  Best F1: {report['aggregated_metrics']['best_f1_mean']:.4f} ± "
         f"{report['aggregated_metrics']['best_f1_std']:.4f}")
log.info(f"  ROC-AUC: {report['aggregated_metrics']['roc_auc_mean']}")
log.info(f"  Loc median error: {report['aggregated_metrics']['localization']['median_error_m_mean']}")
log.info(f"  Consistently selected features: {len(consistently_selected)}")
log.info(f"  Top 10 features: {sorted_feature_names[:10]}")
if comparison:
    log.info(f"  Δ vs baseline LR (240d): {comparison['delta_pr_auc']:+.4f}")

print("\n=== STABILITY SELECTION + LineaSVM TRAINING COMPLETE ===")
