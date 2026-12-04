#!/usr/bin/env python
"""
Randomized outer-split baseline training — 40-pass benchmark.
Each repeat randomly samples test passes (grouped by pass_id, ≥3 passes,
train ≥1 positive). Otherwise identical to prior run.
"""
import sys, os, json, time, warnings, logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── Logging ────────────────────────────────────────────────────────
LOG_PATH = Path(__file__).resolve().parent.parent / 'experiments/logs/training_randomized_summary_40.log'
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

LABELS_PATH = DATA / 'labels_strict60.csv'

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
N_REPEATS = 10
N_FOLDS = 3
N_BOOT = 1000
TEST_SIZE = 7
MAX_SPLIT_ATTEMPTS = 50
SCALE = 250  # primary scale

log.info("="*70)
log.info("RANDOMIZED OUTER-SPLIT TRAINING — 40-PASS BENCHMARK")
log.info("="*70)

# ══════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════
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

# Merge with labels (same logic as before)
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

# ── Feature names ──────────────────────────────────────────────────
FEATURE_NAMES_PER_AXIS = [
    "mean","std","rms","peak","peak_to_peak","energy",
    "skewness","kurtosis","zero_crossing_rate","crest_factor",
    "psd_0-50Hz","psd_50-200Hz","psd_200-1000Hz","psd_total",
    "dwt_level1_energy","dwt_level2_energy","dwt_level3_energy","dwt_approx_energy",
    "envelope_rms","envelope_peak"
]
AXES = ['x','y','z']
STAT_NAMES = ['mean','std','max','median']
FEATURE_NAMES_240 = []
for stat in STAT_NAMES:
    for axis in AXES:
        for feat in FEATURE_NAMES_PER_AXIS:
            FEATURE_NAMES_240.append(f"{axis}_{feat}_{stat}")

# ══════════════════════════════════════════════════════════════════════
# 2. IMPORTS & UTILITIES
# ══════════════════════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                              recall_score, confusion_matrix, roc_auc_score, precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance as perm_imp
import xgboost as xgb
import joblib

MODEL_DEFS = {
    'LogisticRegression': {
        'cls': LogisticRegression,
        'params': {'C': [0.1, 1, 10], 'penalty': ['l2'], 'solver': ['liblinear'], 'class_weight': ['balanced'], 'max_iter': [2000]},
        'fixed': {'max_iter': 2000},
    },
    'SVM': {
        'cls': SVC,
        'params': {'C': [1, 10], 'gamma': [0.01, 0.001], 'kernel': ['rbf'], 'class_weight': ['balanced'], 'probability': [True]},
        'fixed': {'probability': True},
    },
    'kNN': {
        'cls': KNeighborsClassifier,
        'params': {'n_neighbors': [3, 5, 7]},
        'fixed': {},
    },
    'RandomForest': {
        'cls': RandomForestClassifier,
        'params': {'max_depth': [10, 20, None]},
        'fixed': {'n_estimators': 300, 'class_weight': 'balanced', 'n_jobs': -1},
    },
    'XGBoost': {
        'cls': xgb.XGBClassifier,
        'params': {'max_depth': [4, 6]},
        'fixed': {'n_estimators': 300, 'eval_metric': 'logloss', 'verbosity': 0},
    },
}

def compute_pass_means(X, df):
    pass_ids = df['pass_id'].values
    unique_passes = np.unique(pass_ids)
    return {pid: X[pass_ids == pid].mean(axis=0) for pid in unique_passes}

def apply_per_pass_centering(X, df, pass_means):
    Xc = X.copy()
    pass_ids = df['pass_id'].values
    for pid, pmean in pass_means.items():
        Xc[pass_ids == pid] -= pmean
    return Xc

def compute_metrics(y_true, y_prob):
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
    return {
        'pr_auc': float(pr_auc),
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'best_f1': float(best_f1),
        'best_threshold': float(best_thresh),
        'precision_at_best_f1': float(precision_score(y_true, y_pred_f1, zero_division=0)),
        'recall_at_best_f1': float(recall_score(y_true, y_pred_f1, zero_division=0)),
        'precision_at_recall_0.8': float(prec_r80),
        'recall_at_precision_0.8': float(rec_p80),
        'confusion_matrix': cm,
    }

def localization_metrics(df_test, y_prob, threshold):
    df = df_test.copy()
    df['y_prob'] = y_prob
    df['y_pred'] = (y_prob >= threshold).astype(int)
    detected = df[(df['y_pred'] == 1) & (df['label'] == 1)]
    n_pos = int(df['label'].sum())
    if n_pos == 0 or len(detected) == 0:
        return {'median_loc_error_m': None, 'p90_loc_error_m': None,
                'hit_rate_50m': 0.0, 'hit_rate_100m': 0.0, 'hit_rate_250m': 0.0,
                'n_detected': len(detected), 'n_pos': n_pos}
    locs = [abs(v) for v in detected['spatial_dist_m'].dropna()]
    return {
        'median_loc_error_m': float(np.median(locs)) if locs else None,
        'p90_loc_error_m': float(np.percentile(locs, 90)) if locs else None,
        'hit_rate_50m': float(sum(1 for e in locs if e <= 50) / n_pos),
        'hit_rate_100m': float(sum(1 for e in locs if e <= 100) / n_pos),
        'hit_rate_250m': float(sum(1 for e in locs if e <= 250) / n_pos),
        'n_detected': int(len(detected)), 'n_pos': n_pos,
    }

def bootstrap_ci(y_true_list, y_prob_list, n_boot=1000):
    """Bootstrap CI from pooled predictions across repeats."""
    yt = np.array(y_true_list)
    yp = np.array(y_prob_list)
    n = len(yt)
    rng = np.random.RandomState(42)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        scores.append(average_precision_score(yt[idx], yp[idx]))
    scores = np.array(scores)
    return {
        'mean': float(np.mean(scores)), 'std': float(np.std(scores)),
        'ci_lower': float(np.percentile(scores, 2.5)),
        'ci_upper': float(np.percentile(scores, 97.5)),
    }

def time_classifier_test(X, df):
    neg_mask = df['label'] == 0
    X_neg = X[neg_mask]
    df_neg = df[neg_mask].copy()
    if len(df_neg) < 20:
        return {'year_accuracy': None, 'month_accuracy': None, 'time_leakage_flag': False}
    df_neg['year'] = df_neg['pass_id'].str[:4].astype(int)
    df_neg['month'] = df_neg['pass_id'].str[4:6].astype(int)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_neg)
    groups = df_neg['pass_id'].values
    from sklearn.model_selection import cross_val_score
    try:
        year_clf = LogisticRegression(C=1, max_iter=1000, multi_class='multinomial')
        year_acc = float(cross_val_score(year_clf, X_s, df_neg['year'].values,
                        cv=GroupKFold(3), groups=groups, scoring='accuracy').mean())
    except:
        year_acc = None
    try:
        month_clf = LogisticRegression(C=1, max_iter=1000, multi_class='multinomial')
        month_acc = float(cross_val_score(month_clf, X_s, df_neg['month'].values,
                         cv=GroupKFold(3), groups=groups, scoring='accuracy').mean())
    except:
        month_acc = None
    return {
        'year_accuracy': year_acc, 'month_accuracy': month_acc,
        'time_leakage_flag': (year_acc is not None and year_acc > 0.7) or
                              (month_acc is not None and month_acc > 0.7)
    }


# ══════════════════════════════════════════════════════════════════════
# 3. RANDOMIZED SPLIT FUNCTION
# ══════════════════════════════════════════════════════════════════════
def random_test_split(all_pass_ids, labels_by_pass, test_size, rng, max_attempts=50):
    """
    Randomly sample test passes (>=3 passes, train must have >=1 positive).
    Returns (train_val_passes, test_passes) or (None, None) on failure.
    """
    pos_passes = [p for p in all_pass_ids if labels_by_pass[p] > 0]
    neg_passes = [p for p in all_pass_ids if labels_by_pass[p] == 0]
    n_pos = len(pos_passes)
    n_neg = len(neg_passes)

    for attempt in range(max_attempts):
        # Determine how many pos passes go to test (0 to min(n_pos-1, test_size))
        # We need >=1 positive to remain in train
        max_pos_in_test = min(n_pos - 1, test_size)
        min_pos_in_test = 0  # test can have 0 positives

        n_pos_test = rng.randint(min_pos_in_test, max_pos_in_test + 1)
        n_neg_test = min(test_size - n_pos_test, n_neg)

        if n_neg_test < 1:
            # Need at least some passes in test
            continue

        # Ensure total test size is at least 3
        if n_pos_test + n_neg_test < 3:
            if n_neg > n_neg_test:
                n_neg_test = min(test_size - n_pos_test, n_neg)
            if n_pos_test + n_neg_test < 3:
                n_pos_test = min(3 - n_neg_test, max_pos_in_test)

        if n_pos_test + n_neg_test < 3:
            continue

        # Sample
        test_pos = list(rng.choice(pos_passes, size=n_pos_test, replace=False)) if n_pos_test > 0 else []
        remaining_pos = [p for p in pos_passes if p not in test_pos]
        test_neg = list(rng.choice(neg_passes, size=n_neg_test, replace=False))
        remaining_neg = [p for p in neg_passes if p not in test_neg]

        train_val = remaining_pos + remaining_neg
        test = test_pos + test_neg

        # Validate: train must have >=1 positive
        train_pos_count = sum(1 for p in train_val if labels_by_pass[p] > 0)
        if train_pos_count < 1:
            continue

        # Validate: test must have >=3 passes
        if len(test) < 3:
            continue

        rng.shuffle(train_val)
        rng.shuffle(test)
        return sorted(train_val), sorted(test), attempt + 1

    return None, None, max_attempts


# ══════════════════════════════════════════════════════════════════════
# 4. MAIN LOOP
# ══════════════════════════════════════════════════════════════════════
overall_start = time.time()

all_results = {m: {
    'pr_auc': [], 'best_f1': [], 'precision_at_r08': [], 'recall_at_p08': [],
    'roc_auc': [], 'loc_median': [], 'loc_p90': [],
    'hit_50': [], 'hit_100': [], 'hit_250': [],
    'test_y_true': [], 'test_y_prob': [],
} for m in MODEL_DEFS}

all_cv_records = []
failed_repeats = []
resample_log = []
perm_imp_rf = []  # accumulate RF permutation importance

for rep_idx, seed in enumerate(SEEDS):
    log.info(f"\n{'='*60}")
    log.info(f"REPEAT {rep_idx+1}/{N_REPEATS} (seed={seed})")
    log.info(f"{'='*60}")

    rng = np.random.RandomState(seed)

    # Randomized test split
    train_val_passes, test_passes, attempts = random_test_split(
        all_pass_ids, labels_by_pass, TEST_SIZE, rng, MAX_SPLIT_ATTEMPTS
    )

    if train_val_passes is None:
        log.error(f"  FAILED after {attempts} attempts — no valid split found!")
        failed_repeats.append({'repeat': rep_idx+1, 'seed': seed, 'attempts': attempts, 'reason': 'no valid split'})
        continue

    if attempts > 1:
        log.warning(f"  Split found after {attempts} attempts")
        resample_log.append({'repeat': rep_idx+1, 'seed': seed, 'attempts': attempts})

    train_pos = sum(1 for p in train_val_passes if labels_by_pass[p] > 0)
    test_pos = sum(1 for p in test_passes if labels_by_pass[p] > 0)
    log.info(f"  Train+Val: {len(train_val_passes)} passes (pos={train_pos})")
    log.info(f"  Test: {len(test_passes)} passes (pos={test_pos})")
    log.info(f"  Test passes: {test_passes}")

    # Build masks
    tv_mask = df_full['pass_id'].isin(train_val_passes)
    test_mask = df_full['pass_id'].isin(test_passes)
    X_tv_raw = X_raw[tv_mask.values]
    X_test_raw = X_raw[test_mask.values]
    y_tv = y_full[tv_mask.values]
    y_test = y_full[test_mask.values]
    df_tv = df_full.loc[tv_mask].copy()
    df_test = df_full.loc[test_mask].copy()

    # Per-pass centering (on train+val only; apply same to test)
    pass_means_tv = compute_pass_means(X_tv_raw, df_tv)
    X_tv = apply_per_pass_centering(X_tv_raw, df_tv, pass_means_tv)
    # For test, use the pass means computed from train+val (if pass exists there)
    # If a test pass is NOT in train+val (always true by design), use its own mean
    pass_means_test = compute_pass_means(X_test_raw, df_test)
    X_test = apply_per_pass_centering(X_test_raw, df_test, pass_means_test)

    groups_tv = df_tv['pass_id'].values

    # Create folds
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_records = []

    # ── Per-fold CV ────────────────────────────────────────────────
    fold_metrics = {m: [] for m in MODEL_DEFS}
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_tv, y_tv, groups_tv)):
        train_pids = sorted(set(groups_tv[train_idx]))
        val_pids = sorted(set(groups_tv[val_idx]))

        # Ensure train has positive
        if y_tv[train_idx].sum() == 0:
            val_pos_pids = [p for p in val_pids if labels_by_pass.get(p, 0) > 0]
            if val_pos_pids:
                swap_pid = val_pos_pids[0]
                swap_val = [i for i in val_idx if groups_tv[i] == swap_pid]
                train_idx = np.concatenate([train_idx, swap_val])
                val_idx = np.array([i for i in val_idx if groups_tv[i] != swap_pid])
                train_pids.append(swap_pid)
                val_pids.remove(swap_pid)
                log.warning(f"    Fold {fold_idx}: moved positive {swap_pid} from val to train")
            else:
                log.error(f"    Fold {fold_idx}: no positives available, skipping")
                continue

        fold_records.append({'fold': fold_idx, 'train_passes': sorted(train_pids), 'val_passes': sorted(val_pids)})

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tv[train_idx])
        X_val_s = scaler.transform(X_tv[val_idx])
        y_tr = y_tv[train_idx]
        y_val = y_tv[val_idx]

        for model_name, mdef in MODEL_DEFS.items():
            best_score = -1
            best_params = None
            for params in list(ParameterGrid(mdef['params'])):
                full_params = {**mdef['fixed'], **params}
                if model_name == 'XGBoost':
                    full_params['scale_pos_weight'] = (y_tr == 0).sum() / max(y_tr.sum(), 1)
                if 'random_state' in mdef['cls']().get_params():
                    full_params['random_state'] = seed
                try:
                    clf = mdef['cls'](**full_params)
                    clf.fit(X_tr_s, y_tr)
                    score = average_precision_score(y_val, clf.predict_proba(X_val_s)[:, 1])
                    if score > best_score:
                        best_score = score
                        best_params = params
                except Exception as e:
                    continue
            if best_params is not None:
                fold_metrics[model_name].append({'fold': fold_idx, 'best_params': best_params, 'val_pr_auc': float(best_score)})

    # ── Retrain on full train+val, evaluate on test ────────────────
    for model_name, mdef in MODEL_DEFS.items():
        if not fold_metrics[model_name]:
            log.warning(f"  {model_name}: no successful folds, skipping")
            continue

        best_fold = max(fold_metrics[model_name], key=lambda x: x['val_pr_auc'])
        best_params = best_fold['best_params']
        full_params = {**mdef['fixed'], **best_params}
        if model_name == 'XGBoost':
            full_params['scale_pos_weight'] = (y_tv == 0).sum() / max(y_tv.sum(), 1)
        if 'random_state' in mdef['cls']().get_params():
            full_params['random_state'] = seed

        scaler = StandardScaler()
        X_tv_s = scaler.fit_transform(X_tv)
        X_test_s = scaler.transform(X_test)

        clf = mdef['cls'](**full_params)
        try:
            clf.fit(X_tv_s, y_tv)
            y_test_prob = clf.predict_proba(X_test_s)[:, 1]
            metrics = compute_metrics(y_test, y_test_prob)
            loc_met = localization_metrics(df_test, y_test_prob, metrics['best_threshold'])

            res = all_results[model_name]
            res['pr_auc'].append(metrics['pr_auc'])
            res['best_f1'].append(metrics['best_f1'])
            res['precision_at_r08'].append(metrics['precision_at_recall_0.8'])
            res['recall_at_p08'].append(metrics['recall_at_precision_0.8'])
            res['roc_auc'].append(metrics['roc_auc'])
            res['loc_median'].append(loc_met['median_loc_error_m'])
            res['loc_p90'].append(loc_met['p90_loc_error_m'])
            res['hit_50'].append(loc_met['hit_rate_50m'])
            res['hit_100'].append(loc_met['hit_rate_100m'])
            res['hit_250'].append(loc_met['hit_rate_250m'])
            res['test_y_true'].extend(y_test.tolist())
            res['test_y_prob'].extend(y_test_prob.tolist())

            # Save per-repeat model
            joblib.dump(clf, MODEL_DIR / f"{model_name}_best_summary_40_repeat{rep_idx+1}.joblib")
            joblib.dump(scaler, MODEL_DIR / f"scaler_summary_40_repeat{rep_idx+1}.joblib")

            log.info(f"  {model_name}: PR-AUC={metrics['pr_auc']:.4f}, F1={metrics['best_f1']:.4f}, loc_median={loc_met['median_loc_error_m']}")

            # Permutation importance for best RF model
            if model_name == 'RandomForest' and len(y_test) > 10:
                try:
                    pi = perm_imp(clf, X_test_s, y_test, n_repeats=5, random_state=seed, scoring='average_precision')
                    perm_imp_rf.append(pi.importances_mean)
                except:
                    pass

        except Exception as e:
            log.error(f"  {model_name} retrain failed: {e}")

    # Save CV record
    all_cv_records.append({
        'repeat': rep_idx + 1, 'seed': seed, 'scale': SCALE,
        'split_attempts': attempts,
        'train_val_passes': sorted(train_val_passes),
        'test_passes': sorted(test_passes),
        'folds': fold_records,
    })

n_successful = len(all_cv_records)
log.info(f"\n{'='*70}")
log.info(f"COMPLETED: {n_successful}/{N_REPEATS} repeats successful")
if failed_repeats:
    log.info(f"FAILED: {failed_repeats}")
if n_successful < 5:
    log.error("INSUFFICIENT REPEATS (<5) — ABORTING")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════
# 5. AGGREGATE & REPORT
# ══════════════════════════════════════════════════════════════════════
total_time = time.time() - overall_start
log.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")

report = {
    'generated': datetime.now().isoformat(),
    'parameters': {
        'n_repeats': N_REPEATS, 'n_successful': n_successful, 'n_failed': len(failed_repeats),
        'n_folds': N_FOLDS, 'n_boot': N_BOOT, 'test_size': TEST_SIZE,
        'max_split_attempts': MAX_SPLIT_ATTEMPTS,
        'seeds': SEEDS, 'scale': SCALE,
        'models': list(MODEL_DEFS.keys()),
        'per_pass_centering': True, 'total_time_s': round(total_time, 1),
        'feature_dim': 240,
    },
    'failed_repeats': failed_repeats,
    'resample_log': resample_log,
    'per_model': {},
}

for model_name in MODEL_DEFS:
    res = all_results[model_name]
    n = len(res['pr_auc'])
    if n == 0:
        report['per_model'][model_name] = {'error': 'No successful repeats'}
        continue
    prs = np.array(res['pr_auc'])
    f1s = np.array(res['best_f1'])
    loc_meds = [x for x in res['loc_median'] if x is not None]
    loc_p90s = [x for x in res['loc_p90'] if x is not None]
    hit50s = [x for x in res['hit_50'] if x is not None]
    hit100s = [x for x in res['hit_100'] if x is not None]
    hit250s = [x for x in res['hit_250'] if x is not None]

    bs = bootstrap_ci(res['test_y_true'], res['test_y_prob'], N_BOOT) if len(res['test_y_true']) > 0 else {}

    report['per_model'][model_name] = {
        'pr_auc_mean': float(prs.mean()), 'pr_auc_std': float(prs.std()),
        'pr_auc_values': [float(x) for x in prs],
        'pr_auc_median': float(np.median(prs)),
        'pr_auc_min': float(prs.min()), 'pr_auc_max': float(prs.max()),
        'best_f1_mean': float(f1s.mean()), 'best_f1_std': float(f1s.std()),
        'precision_at_recall_0.8_mean': float(np.mean([x for x in res['precision_at_r08'] if x is not None])) if res['precision_at_r08'] else None,
        'recall_at_precision_0.8_mean': float(np.mean([x for x in res['recall_at_p08'] if x is not None])) if res['recall_at_p08'] else None,
        'roc_auc_mean': float(np.mean([x for x in res['roc_auc'] if x is not None])) if res['roc_auc'] else None,
        'localization': {
            'median_error_m_mean': float(np.mean(loc_meds)) if loc_meds else None,
            'p90_error_m_mean': float(np.mean(loc_p90s)) if loc_p90s else None,
            'hit_rate_50m_mean': float(np.mean(hit50s)) if hit50s else None,
            'hit_rate_100m_mean': float(np.mean(hit100s)) if hit100s else None,
            'hit_rate_250m_mean': float(np.mean(hit250s)) if hit250s else None,
        },
        'bootstrap_ci_95': bs,
        'n_successful_repeats': n,
    }

# ── Permutation test ────────────────────────────────────────────────
log.info("\nPermutation test (200 shuffles)...")
from sklearn.model_selection import train_test_split

# Use all data
X_c = apply_per_pass_centering(X_raw, df_full, compute_pass_means(X_raw, df_full))
y_all = y_full
groups_all = df_full['pass_id'].values
base_pr_auc = report['per_model'].get('LogisticRegression', {}).get('pr_auc_mean', 0)

null_scores = []
rng_perm = np.random.RandomState(99)
for i in range(200):
    y_perm = rng_perm.permutation(y_all)
    unique_g = np.unique(groups_all)
    train_g, test_g = train_test_split(unique_g, test_size=0.3, random_state=i)
    tr_mask = np.isin(groups_all, train_g)
    te_mask = np.isin(groups_all, test_g)
    if y_perm[tr_mask].sum() == 0 or y_perm[te_mask].sum() == 0:
        null_scores.append(0.0)
        continue
    sc = StandardScaler()
    clf_perm = LogisticRegression(C=1, max_iter=2000, class_weight='balanced')
    clf_perm.fit(sc.fit_transform(X_c[tr_mask]), y_perm[tr_mask])
    yp = clf_perm.predict_proba(sc.transform(X_c[te_mask]))[:, 1]
    null_scores.append(average_precision_score(y_perm[te_mask], yp))

null_scores = np.array(null_scores)
perm_test = {
    'null_mean': float(null_scores.mean()), 'null_std': float(null_scores.std()),
    'null_95th': float(np.percentile(null_scores, 95)),
    'observed_pr_auc': float(base_pr_auc) if base_pr_auc else None,
    'p_value': float((null_scores >= base_pr_auc).mean()) if base_pr_auc else None,
    'significant_at_0.05': bool((null_scores >= base_pr_auc).mean() < 0.05) if base_pr_auc else None,
    'n_permutations': 200,
}
report['permutation_test'] = perm_test
log.info(f"  p={perm_test['p_value']:.4f}, null_95th={perm_test['null_95th']:.4f}")

# ── Time classifier ─────────────────────────────────────────────────
tc = time_classifier_test(X_c, df_full)
report['time_classifier'] = tc
log.info(f"  Time classifier — year={tc['year_accuracy']:.4f}, month={tc['month_accuracy']:.4f}")

# ── Aggregate RF permutation importance ────────────────────────────
if perm_imp_rf:
    avg_imp = np.mean(perm_imp_rf, axis=0)
    imp_df = pd.DataFrame({'feature': FEATURE_NAMES_240, 'importance': avg_imp}).sort_values('importance', ascending=False)
    imp_df.to_csv(REPORT_DIR / 'feature_importance_RF_randomized.csv', index=False)
    report['feature_importance_RF_top20'] = imp_df.head(20).to_dict('records')

# ── Save reports ────────────────────────────────────────────────────
with open(REPORT_DIR / 'baseline_strict_new40_randomized_report.json', 'w') as f:
    json.dump(report, f, indent=2, default=str)

bs_report = {}
for mn in MODEL_DEFS:
    if mn in report['per_model'] and 'bootstrap_ci_95' in report['per_model'][mn]:
        bs_report[mn] = report['per_model'][mn]['bootstrap_ci_95']
# Add pairwise diff vs LR
lr_mean = report['per_model'].get('LogisticRegression', {}).get('pr_auc_mean')
for mn in MODEL_DEFS:
    if mn == 'LogisticRegression' or mn not in report['per_model']:
        continue
    m_mean = report['per_model'][mn].get('pr_auc_mean')
    if lr_mean and m_mean:
        bs_report[mn]['pr_auc_diff_vs_LR'] = round(m_mean - lr_mean, 4)
        bs_report[mn]['ci_overlap_with_LR'] = not (
            bs_report[mn].get('ci_upper', 0) < bs_report.get('LogisticRegression', {}).get('ci_lower', 1) or
            bs_report.get('LogisticRegression', {}).get('ci_upper', 0) < bs_report[mn].get('ci_lower', 1)
        )
with open(REPORT_DIR / 'bootstrap_ci_pr_auc_randomized.json', 'w') as f:
    json.dump(bs_report, f, indent=2)

with open(DATA_DIR / 'cv_random_repeats_summary_40.json', 'w') as f:
    json.dump(all_cv_records, f, indent=2, default=str)

# ══════════════════════════════════════════════════════════════════════
# 6. PLOTS
# ══════════════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# PR curves (pooled predictions)
fig, ax = plt.subplots(figsize=(8, 7))
colors = {'LogisticRegression':'#2196F3','SVM':'#4CAF50','kNN':'#FF9800','RandomForest':'#F44336','XGBoost':'#9C27B0'}
for mn in MODEL_DEFS:
    res = all_results[mn]
    if not res['test_y_true']:
        continue
    prec, rec, _ = precision_recall_curve(res['test_y_true'], res['test_y_prob'])
    ap = average_precision_score(res['test_y_true'], res['test_y_prob'])
    ax.plot(rec, prec, color=colors.get(mn,'#000'), label=f'{mn} (AP={ap:.3f})', lw=2)
pos_rate = np.mean(y_full)
ax.axhline(pos_rate, color='gray', ls='--', alpha=0.5, label=f'Baseline ({pos_rate:.3f})')
ax.set(xlabel='Recall', ylabel='Precision', title=f'PR Curves — {SCALE}m (Randomized Splits, {n_successful} repeats)',
       xlim=[0,1], ylim=[0,1])
ax.legend(loc='lower left'); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(PLOT_DIR / 'PR_curves_summary_40_randomized.png', dpi=150, bbox_inches='tight'); plt.close()

# PR-AUC distribution boxplot
fig, ax = plt.subplots(figsize=(10, 6))
box_data = []
labels = []
for mn in MODEL_DEFS:
    vals = all_results[mn]['pr_auc']
    if vals:
        box_data.append(vals)
        labels.append(f'{mn}\n(n={len(vals)})')
bp = ax.boxplot(box_data, labels=labels, patch_artist=True)
for i, (patch, mn) in enumerate(zip(bp['boxes'], [m for m in MODEL_DEFS if all_results[m]['pr_auc']])):
    patch.set_facecolor(colors.get(mn, '#888'))
    patch.set_alpha(0.6)
# Individual points
for i, vals in enumerate(box_data):
    jitter = np.random.RandomState(42).uniform(-0.1, 0.1, len(vals))
    ax.scatter(np.ones(len(vals))* (i+1) + jitter, vals, alpha=0.5, s=30, c=colors.get(labels[i].split('\n')[0], '#000'))
ax.axhline(pos_rate, color='gray', ls='--', alpha=0.5, label=f'Baseline rate ({pos_rate:.3f})')
ax.set(ylabel='PR-AUC', title=f'PR-AUC Distribution Across {n_successful} Randomized Splits ({SCALE}m)')
ax.legend(); ax.grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig(PLOT_DIR / 'pr_dist_boxplot_randomized.png', dpi=150, bbox_inches='tight'); plt.close()

log.info("Plots saved.")

# ── Final summary ───────────────────────────────────────────────────
log.info(f"\n{'='*70}")
log.info(f"DONE — {n_successful} repeats, {total_time:.0f}s")
for mn in MODEL_DEFS:
    m = report['per_model'].get(mn, {})
    if m.get('pr_auc_mean'):
        log.info(f"  {mn}: PR-AUC={m['pr_auc_mean']:.4f} ± {m['pr_auc_std']:.4f} [{m['pr_auc_min']:.4f}–{m['pr_auc_max']:.4f}]")
log.info(f"  Permutation p={perm_test.get('p_value', 'N/A')}")
log.info(f"  Time leakage: {tc.get('time_leakage_flag', 'N/A')}")
print("\n=== RANDOMIZED TRAINING COMPLETE ===")
