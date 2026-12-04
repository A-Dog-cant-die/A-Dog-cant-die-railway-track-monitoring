#!/usr/bin/env python3
"""
Exp B1: Covariate Regression Residualization + LOPO Validation
================================================================
For each fault type, fits per-feature Ridge regressions on pass-level
covariates (date, gps_points, center_pos, n_windows), computes residuals,
then evaluates RF/XGBoost under strict Leave-One-Pass-Out cross-validation.

Compares residualized vs baseline (original features) with paired bootstrap.

Key principle: ALL fitting (regression, scaling, centering, hyperparam search)
is done on TRAIN only. Test pass only receives transforms.

Outputs (in experiments/results/residualization/):
  LOPO_{fault}_residualized.json
  LOPO_{fault}_baseline.json
  residualization_params.json
  feature_pass_r2_pre_post.csv
  pass_vs_label_scatter_postresid.png
  pr_dist_boxplot_residualized.png
  residualization_manifest.json
  experiments/logs/residualization_run.log
"""

import json, logging, sys, os, warnings, time, copy
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────
ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_RESULTS = EXP / "results" / "residualization"
OUT_PLOTS = EXP / "plots"
OUT_REPORTS = EXP / "reports"
OUT_LOG = EXP / "logs"
OUT_MODELS = EXP / "models"
OUT_DATA = EXP / "data"

for d in [OUT_RESULTS, OUT_PLOTS, OUT_REPORTS, OUT_LOG, OUT_MODELS, OUT_DATA]:
    d.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────
RANDOM_SEED = 42
FAULTS_TO_RUN = ["frog_replacement", "point_replacement"]
N_NEG_PER_POS = 3
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0]
CV_INNER_FOLDS = 3
BOOTSTRAP_PAIRED_N = 1000

# RF hyperparams
RF_N_ESTIMATORS_CV = 200   # for inner CV selection
RF_N_ESTIMATORS_FINAL = 500
RF_MAX_DEPTH_GRID = [12, None]
RF_MIN_SAMPLES_LEAF_GRID = [2, 4]

# XGB hyperparams
XGB_N_ESTIMATORS = 400
XGB_MAX_DEPTH_GRID = [4, 6]
XGB_LR = 0.05

T0 = time.time()

# ── Logging ────────────────────────────────────────────
log_path = OUT_LOG / "residualization_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("B1")
log.info("=" * 70)
log.info("EXP B1: Covariate Residualization + LOPO — %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════════
# IMPORTS (heavy ones here so errors surface early)
# ═══════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from scipy.stats import mannwhitneyu, f_oneway, pearsonr
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    log.warning("XGBoost not installed — will use RF only")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════
# 1. LOAD ALL DATA
# ═══════════════════════════════════════════════════════
log.info("─" * 50)
log.info("STEP 1: Loading data...")

# Features
X_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)
D = X_all.shape[1]

# Parquet metadata + manifest (for gps_points)
df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
df_manifest = pd.read_csv(DATA / "manifest_windows_new40.csv")
df_manifest_250 = df_manifest[df_manifest['window_size'] == 250].copy()
df_manifest_250['center_rounded'] = df_manifest_250['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
df_pq = df_pq.merge(
    df_manifest_250[['pass_id', 'center_rounded', 'gps_points_in_window']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq['gps_points_in_window'] = df_pq['gps_points_in_window'].fillna(0)

# Labels
df_labels = pd.read_csv(EXP / "data/labels_strict90.csv")
df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)
df_pq = df_pq.merge(
    df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq['label'] = df_pq['label'].fillna(0).astype(int)
df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

# Date covariate
def pass_to_date(pid):
    parts = str(pid).split('_')
    if len(parts) >= 1 and len(parts[0]) == 8:
        d = parts[0]
        return datetime(int(d[:4]), int(d[4:6]), int(d[6:8]))
    return None

df_pq['date'] = df_pq['pass_id'].apply(pass_to_date)
ref_date = df_pq['date'].min()
df_pq['date_ordinal'] = df_pq['date'].apply(lambda d: (d - ref_date).days)

# Build per-pass covariate lookup
pass_cov_lookup = {}
for pid, grp in df_pq.groupby('pass_id'):
    pass_cov_lookup[pid] = {
        'date_ordinal': grp['date_ordinal'].iloc[0],
        'avg_gps_points': grp['gps_points_in_window'].mean(),
        'n_windows': len(grp),
        'position_range': grp['center_pos'].max() - grp['center_pos'].min(),
        'avg_center_pos': grp['center_pos'].mean(),
    }

log.info(f"  Full dataset: {len(df_pq)} windows, {df_pq['pass_id'].nunique()} passes")
log.info(f"  Feature dim: {D}")

# Feature names
with open(DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json") as f:
    per_pass_stats = json.load(f)
first_pass = list(per_pass_stats.keys())[0]
stat_keys = sorted(per_pass_stats[first_pass].keys())
base_features_set = set()
for k in stat_keys:
    if k.endswith('_mean'): base_features_set.add(k[:-5])
    elif k.endswith('_std'): base_features_set.add(k[:-4])
    else: base_features_set.add(k)
base_features = sorted(base_features_set)
AGGREGATIONS = ['mean', 'std', 'max', 'median']
FEATURE_NAMES = []
for bf in base_features:
    for agg in AGGREGATIONS:
        FEATURE_NAMES.append(f"{bf}_{agg}")
assert len(FEATURE_NAMES) == D

# Covariate names for regression
COVARIATE_NAMES = ['date_ordinal', 'avg_gps_points', 'n_windows', 'position_range', 'center_pos']

log.info(f"  Covariates: {COVARIATE_NAMES}")
log.info(f"  (Note: 'pass_mean_speed' unavailable — no GPS timestamp data)")

# ═══════════════════════════════════════════════════════
# 2. HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def build_fault_dataset(fault_type):
    """Build balanced subset for a fault type with covariate matrix."""
    pos_mask = (df_pq['maintenance_type'] == fault_type).values
    neg_mask = (df_pq['maintenance_type'] == 'none').values

    pos_indices = np.where(pos_mask)[0]
    neg_indices = np.where(neg_mask)[0]

    # Sample negatives: n_neg_per_pos * n_pos, stratified by pass
    n_neg_needed = min(len(pos_indices) * N_NEG_PER_POS, len(neg_indices))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_indices, size=n_neg_needed, replace=False)

    all_indices = np.concatenate([pos_indices, neg_sampled])
    y = np.array([1] * len(pos_indices) + [0] * len(neg_sampled))
    X = X_all[all_indices]

    # Build metadata
    meta = df_pq.iloc[all_indices][['window_id', 'pass_id', 'center_pos']].copy()
    meta['y'] = y

    # Attach covariates
    meta['date_ordinal'] = meta['pass_id'].map(lambda p: pass_cov_lookup[p]['date_ordinal'])
    meta['avg_gps_points'] = meta['pass_id'].map(lambda p: pass_cov_lookup[p]['avg_gps_points'])
    meta['n_windows'] = meta['pass_id'].map(lambda p: pass_cov_lookup[p]['n_windows'])
    meta['position_range'] = meta['pass_id'].map(lambda p: pass_cov_lookup[p]['position_range'])
    meta['center_pos'] = meta['center_pos']  # window-level

    X_cov = meta[COVARIATE_NAMES].values.astype(np.float64)

    return X, y, meta, X_cov


def per_pass_center(X_data, pass_ids_train, pass_ids_apply, train_data=None):
    """Center features per pass using train means. X_data and train_data can differ."""
    if train_data is None:
        train_data = X_data
    X_out = X_data.copy()
    for pid in np.unique(pass_ids_apply):
        train_mask = pass_ids_train == pid
        apply_mask = pass_ids_apply == pid
        if train_mask.sum() > 0:
            train_mean = train_data[train_mask].mean(axis=0)
            X_out[apply_mask] -= train_mean
        elif apply_mask.sum() > 1:
            # Pass not in train — self-center
            X_out[apply_mask] -= X_out[apply_mask].mean(axis=0, keepdims=True)
    return X_out


def fit_ridge_cv(X_cov_train, y_feat_train, pass_ids_train, alpha_grid, cv_folds):
    """Select alpha via GroupKFold on pass_id. Returns best alpha and fitted model."""
    gkf = GroupKFold(n_splits=min(cv_folds, len(np.unique(pass_ids_train))))
    best_alpha = alpha_grid[0]
    best_score = -np.inf

    for alpha in alpha_grid:
        scores = []
        for tr_idx, va_idx in gkf.split(X_cov_train, y_feat_train, groups=pass_ids_train):
            model = Ridge(alpha=alpha, fit_intercept=True)
            model.fit(X_cov_train[tr_idx], y_feat_train[tr_idx])
            y_pred = model.predict(X_cov_train[va_idx])
            # Use R² on validation
            ss_res = np.sum((y_feat_train[va_idx] - y_pred) ** 2)
            ss_tot = np.sum((y_feat_train[va_idx] - y_feat_train[va_idx].mean()) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-12)
            scores.append(r2)
        avg_r2 = np.mean(scores)
        if avg_r2 > best_score:
            best_score = avg_r2
            best_alpha = alpha

    # Fit on full train with best alpha
    final_model = Ridge(alpha=best_alpha, fit_intercept=True)
    final_model.fit(X_cov_train, y_feat_train)
    return best_alpha, final_model


def compute_eta2(X_data, pass_ids):
    """Compute per-feature Eta^2 (pass explained variance)."""
    SST = np.sum((X_data - X_data.mean(axis=0)) ** 2, axis=0)
    eta2 = np.zeros(X_data.shape[1])
    for p in np.unique(pass_ids):
        pmask = pass_ids == p
        n_p = pmask.sum()
        gp_mean = X_data[pmask].mean(axis=0)
        eta2 += n_p * (gp_mean - X_data.mean(axis=0)) ** 2
    eta2 /= (SST + 1e-12)
    return eta2


def inner_cv_classifier(X_train, y_train, pass_ids_train, model_type='RF'):
    """Select best hyperparams via GroupKFold CV on pass_id. Returns best params dict."""
    n_splits = min(CV_INNER_FOLDS, len(np.unique(pass_ids_train)))
    if n_splits < 2:
        # Not enough groups for CV — return defaults
        return {'max_depth': 12, 'min_samples_leaf': 2} if model_type == 'RF' else {'max_depth': 4}

    gkf = GroupKFold(n_splits=n_splits)

    if model_type == 'RF':
        param_grid = list(ParameterGrid({
            'max_depth': RF_MAX_DEPTH_GRID,
            'min_samples_leaf': RF_MIN_SAMPLES_LEAF_GRID,
        }))
        best_params = param_grid[0]
        best_score = -np.inf

        for params in param_grid:
            scores = []
            for tr_idx, va_idx in gkf.split(X_train, y_train, groups=pass_ids_train):
                if len(np.unique(y_train[va_idx])) < 2 or len(np.unique(y_train[tr_idx])) < 2:
                    continue
                rf = RandomForestClassifier(
                    n_estimators=RF_N_ESTIMATORS_CV,
                    max_depth=params['max_depth'],
                    min_samples_leaf=params['min_samples_leaf'],
                    class_weight='balanced_subsample',
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )
                rf.fit(X_train[tr_idx], y_train[tr_idx])
                if len(rf.classes_) < 2:
                    continue
                y_prob = rf.predict_proba(X_train[va_idx])[:, 1]
                scores.append(average_precision_score(y_train[va_idx], y_prob))
            if scores:
                avg_pr = np.mean(scores)
                if avg_pr > best_score:
                    best_score = avg_pr
                    best_params = params
        return best_params

    elif model_type == 'XGB':
        param_grid = list(ParameterGrid({'max_depth': XGB_MAX_DEPTH_GRID}))
        best_params = param_grid[0]
        best_score = -np.inf

        for params in param_grid:
            scores = []
            for tr_idx, va_idx in gkf.split(X_train, y_train, groups=pass_ids_train):
                if len(np.unique(y_train[va_idx])) < 2 or len(np.unique(y_train[tr_idx])) < 2:
                    continue
                sw = (y_train[tr_idx] == 0).sum() / max((y_train[tr_idx] == 1).sum(), 1)
                model = xgb.XGBClassifier(
                    n_estimators=200, max_depth=params['max_depth'],
                    learning_rate=XGB_LR, scale_pos_weight=sw,
                    random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0,
                )
                model.fit(X_train[tr_idx], y_train[tr_idx])
                if len(model.classes_) < 2:
                    continue
                y_prob = model.predict_proba(X_train[va_idx])[:, 1]
                scores.append(average_precision_score(y_train[va_idx], y_prob))
            if scores:
                avg_pr = np.mean(scores)
                if avg_pr > best_score:
                    best_score = avg_pr
                    best_params = params
        return best_params

    return {}


def evaluate_predictions(y_true, y_prob, y_pred, window_ids):
    """Compute per-pass metrics for a single test pass."""
    n_pos = int(y_true.sum())
    if n_pos < 1 or len(np.unique(y_true)) < 2:
        return None

    ap = float(average_precision_score(y_true, y_prob))
    try:
        roc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc = None
    f1 = float(f1_score(y_true, y_pred))

    # precision@recall0.8
    from sklearn.metrics import precision_recall_curve
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    prec_at_rec80 = None
    for p_val, r_val in zip(prec, rec):
        if r_val >= 0.8:
            prec_at_rec80 = float(p_val)
            break

    return {
        'pr_auc': ap,
        'roc_auc': roc,
        'f1': f1,
        'precision_at_recall0.8': prec_at_rec80,
        'n_pos_test': n_pos,
        'n_neg_test': int((y_true == 0).sum()),
        'n_pos_correct': int(((y_pred == 1) & (y_true == 1)).sum()),
    }


# ═══════════════════════════════════════════════════════
# 3. MAIN LOPO LOOP
# ═══════════════════════════════════════════════════════

all_results = {}
pre_post_eta2_data = []  # for feature_pass_r2_pre_post.csv

for fault_type in FAULTS_TO_RUN:
    log.info("=" * 70)
    log.info(f"FAULT: {fault_type}")
    log.info("=" * 70)

    # ── 3a. Build dataset ──
    X, y, meta, X_cov = build_fault_dataset(fault_type)
    pass_ids = meta['pass_id'].values
    window_ids = meta['window_id'].values
    unique_passes = sorted(np.unique(pass_ids))
    pos_passes = sorted(meta[meta['y'] == 1]['pass_id'].unique())

    log.info(f"  Dataset: {len(X)} windows ({int(y.sum())} pos, {int((y==0).sum())} neg)")
    log.info(f"  Unique passes: {len(unique_passes)}, positive passes: {pos_passes}")
    log.info(f"  Pos pass counts: {dict(meta[meta['y']==1]['pass_id'].value_counts())}")

    # ── Store per-fold results ──
    baseline_folds = []
    residualized_folds = []
    all_alpha_selections = []

    for test_pass in unique_passes:
        test_mask = (pass_ids == test_pass)
        train_mask = ~test_mask

        X_tr = X[train_mask].copy()
        y_tr = y[train_mask].copy()
        X_te = X[test_mask].copy()
        y_te = y[test_mask].copy()
        pass_tr = pass_ids[train_mask]
        pass_te = pass_ids[test_mask]
        win_te = window_ids[test_mask]
        X_cov_tr = X_cov[train_mask]
        X_cov_te = X_cov[test_mask]
        meta_tr = meta.iloc[train_mask]

        n_pos_test = int(y_te.sum())
        n_pos_train = int(y_tr.sum())

        t_fold_start = time.time()

        # ── 3b. Baseline (original features) ──
        log.info(f"  [{test_pass}] Baseline: train={len(X_tr)}, test={len(X_te)}, pos_test={n_pos_test}")

        # Per-pass center on train, apply to test
        X_tr_base = per_pass_center(X_tr, pass_tr, pass_tr)
        X_te_base = per_pass_center(X_te, pass_tr, pass_te, X_tr)

        scaler_base = StandardScaler()
        X_tr_base_s = scaler_base.fit_transform(X_tr_base)
        X_te_base_s = scaler_base.transform(X_te_base)

        # RF
        rf_params = inner_cv_classifier(X_tr_base_s, y_tr, pass_tr, 'RF')
        rf = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS_FINAL,
            max_depth=rf_params['max_depth'],
            min_samples_leaf=rf_params['min_samples_leaf'],
            class_weight='balanced_subsample', random_state=RANDOM_SEED, n_jobs=-1,
        )
        rf.fit(X_tr_base_s, y_tr)
        y_prob_rf = rf.predict_proba(X_te_base_s)[:, 1]
        y_pred_rf = rf.predict(X_te_base_s)

        base_rf_metrics = evaluate_predictions(y_te, y_prob_rf, y_pred_rf, win_te)

        # XGB
        base_xgb_metrics = None
        if HAS_XGB:
            xgb_params = inner_cv_classifier(X_tr_base_s, y_tr, pass_tr, 'XGB')
            sw_xgb = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
            xgb_model = xgb.XGBClassifier(
                n_estimators=XGB_N_ESTIMATORS, max_depth=xgb_params['max_depth'],
                learning_rate=XGB_LR, scale_pos_weight=sw_xgb,
                random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0,
            )
            xgb_model.fit(X_tr_base_s, y_tr)
            y_prob_xgb = xgb_model.predict_proba(X_te_base_s)[:, 1]
            y_pred_xgb = xgb_model.predict(X_te_base_s)
            base_xgb_metrics = evaluate_predictions(y_te, y_prob_xgb, y_pred_xgb, win_te)

        baseline_entry = {
            'test_pass': test_pass,
            'n_pos_test': n_pos_test, 'n_pos_train': n_pos_train,
            'RF': base_rf_metrics,
            'XGB': base_xgb_metrics,
        }
        if base_rf_metrics:
            log.info(f"    Baseline RF: PR-AUC={base_rf_metrics['pr_auc']:.4f}")
        else:
            log.info(f"    Baseline: inconclusive (0 test positives)")

        baseline_folds.append(baseline_entry)

        # ── 3c. Residualization ──
        log.info(f"  [{test_pass}] Residualizing...")

        # Per-feature Ridge regression on train covariates
        R_tr = np.zeros_like(X_tr)
        R_te = np.zeros_like(X_te)
        alpha_records = []  # per-feature selected alphas

        def process_feature(j):
            """Fit Ridge for feature j on train, compute residuals for train+test."""
            yf_tr = X_tr[:, j]
            yf_te = X_te[:, j]

            # Skip if train has near-zero variance
            if yf_tr.std() < 1e-8:
                return j, yf_tr.copy(), yf_te.copy(), 0.0, 0.0

            try:
                best_alpha, model = fit_ridge_cv(
                    X_cov_tr, yf_tr, pass_tr, ALPHA_GRID, CV_INNER_FOLDS
                )
                pred_tr = model.predict(X_cov_tr)
                pred_te = model.predict(X_cov_te)
                resid_tr = yf_tr - pred_tr
                resid_te = yf_te - pred_te
                r2_train = model.score(X_cov_tr, yf_tr)
                return j, resid_tr, resid_te, float(best_alpha), float(r2_train)
            except Exception as e:
                log.debug(f"    Feature {j} Ridge failed: {e} — using original")
                return j, yf_tr.copy(), yf_te.copy(), 0.0, 0.0

        results = Parallel(n_jobs=-1, verbose=0)(
            delayed(process_feature)(j) for j in range(D)
        )

        for j, resid_tr, resid_te, alpha, r2 in results:
            R_tr[:, j] = resid_tr
            R_te[:, j] = resid_te
            alpha_records.append({
                'feature': FEATURE_NAMES[j],
                'alpha': alpha,
                'r2_train': r2,
            })

        # Per-pass center residuals (train only)
        R_tr_ctr = per_pass_center(R_tr, pass_tr, pass_tr)
        R_te_ctr = per_pass_center(R_te, pass_tr, pass_te, R_tr)

        # Scale residuals (train only)
        scaler_resid = StandardScaler()
        R_tr_s = scaler_resid.fit_transform(R_tr_ctr)
        R_te_s = scaler_resid.transform(R_te_ctr)

        # RF on residuals
        rf_params_resid = inner_cv_classifier(R_tr_s, y_tr, pass_tr, 'RF')
        rf_resid = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS_FINAL,
            max_depth=rf_params_resid['max_depth'],
            min_samples_leaf=rf_params_resid['min_samples_leaf'],
            class_weight='balanced_subsample', random_state=RANDOM_SEED, n_jobs=-1,
        )
        rf_resid.fit(R_tr_s, y_tr)
        y_prob_rf_r = rf_resid.predict_proba(R_te_s)[:, 1]
        y_pred_rf_r = rf_resid.predict(R_te_s)
        resid_rf_metrics = evaluate_predictions(y_te, y_prob_rf_r, y_pred_rf_r, win_te)

        # XGB on residuals
        resid_xgb_metrics = None
        if HAS_XGB:
            xgb_params_resid = inner_cv_classifier(R_tr_s, y_tr, pass_tr, 'XGB')
            sw_xgb_r = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
            xgb_resid = xgb.XGBClassifier(
                n_estimators=XGB_N_ESTIMATORS, max_depth=xgb_params_resid['max_depth'],
                learning_rate=XGB_LR, scale_pos_weight=sw_xgb_r,
                random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0,
            )
            xgb_resid.fit(R_tr_s, y_tr)
            y_prob_xgb_r = xgb_resid.predict_proba(R_te_s)[:, 1]
            y_pred_xgb_r = xgb_resid.predict(R_te_s)
            resid_xgb_metrics = evaluate_predictions(y_te, y_prob_xgb_r, y_pred_xgb_r, win_te)

        # Compute Eta² on train residuals for this fold
        eta2_resid_train = compute_eta2(R_tr_ctr, pass_tr)
        eta2_orig_train = compute_eta2(X_tr_base, pass_tr)

        for j in range(D):
            pre_post_eta2_data.append({
                'fault': fault_type,
                'fold_test_pass': test_pass,
                'feature': FEATURE_NAMES[j],
                'eta2_pre': float(eta2_orig_train[j]),
                'eta2_post': float(eta2_resid_train[j]),
            })

        # Average alpha per feature across folds
        fold_avg_alpha = np.mean([r['alpha'] for r in alpha_records])
        fold_avg_r2 = np.mean([r['r2_train'] for r in alpha_records])

        residualized_entry = {
            'test_pass': test_pass,
            'n_pos_test': n_pos_test, 'n_pos_train': n_pos_train,
            'RF': resid_rf_metrics,
            'XGB': resid_xgb_metrics,
            'ridge_avg_alpha': float(fold_avg_alpha),
            'ridge_avg_r2_train': float(fold_avg_r2),
        }
        if resid_rf_metrics:
            log.info(f"    Residualized RF: PR-AUC={resid_rf_metrics['pr_auc']:.4f}")
        else:
            log.info(f"    Residualized: inconclusive (0 test positives)")

        residualized_folds.append(residualized_entry)
        all_alpha_selections.extend(alpha_records)

        t_fold_elapsed = time.time() - t_fold_start
        log.info(f"    Fold done in {t_fold_elapsed:.1f}s")

    # ── 3d. Aggregate per-fault ──
    def aggregate_folds(folds, label):
        rf_vals = [f['RF']['pr_auc'] for f in folds if f['RF'] is not None]
        xgb_vals = [f['XGB']['pr_auc'] for f in folds if f['XGB'] is not None]

        agg = {
            'fault_type': fault_type,
            'label': label,
            'n_folds_total': len(folds),
            'n_folds_evaluated': len(rf_vals),
            'n_folds_inconclusive': len(folds) - len(rf_vals),
            'RF': {
                'pr_auc_mean': float(np.mean(rf_vals)) if rf_vals else None,
                'pr_auc_std': float(np.std(rf_vals)) if rf_vals else None,
                'pr_auc_median': float(np.median(rf_vals)) if rf_vals else None,
                'pr_auc_values': [float(v) for v in rf_vals],
                'n_folds': len(rf_vals),
            } if rf_vals else None,
            'XGB': {
                'pr_auc_mean': float(np.mean(xgb_vals)) if xgb_vals else None,
                'pr_auc_std': float(np.std(xgb_vals)) if xgb_vals else None,
                'pr_auc_median': float(np.median(xgb_vals)) if xgb_vals else None,
                'pr_auc_values': [float(v) for v in xgb_vals],
                'n_folds': len(xgb_vals),
            } if xgb_vals and HAS_XGB else None,
            'per_pass': folds,
        }
        return agg

    base_agg = aggregate_folds(baseline_folds, 'baseline')
    resid_agg = aggregate_folds(residualized_folds, 'residualized')

    # ── 3e. Paired bootstrap comparison ──
    # Match folds by test_pass
    base_map = {f['test_pass']: f for f in baseline_folds}
    resid_map = {f['test_pass']: f for f in residualized_folds}

    common_passes = [p for p in base_map if p in resid_map
                     and base_map[p]['RF'] is not None
                     and resid_map[p]['RF'] is not None]

    paired_rf = []
    paired_xgb = []
    for p in common_passes:
        paired_rf.append((base_map[p]['RF']['pr_auc'], resid_map[p]['RF']['pr_auc']))
        if base_map[p]['XGB'] and resid_map[p]['XGB']:
            paired_xgb.append((base_map[p]['XGB']['pr_auc'], resid_map[p]['XGB']['pr_auc']))

    def paired_bootstrap(pairs, n_boot=BOOTSTRAP_PAIRED_N):
        if len(pairs) < 2:
            return {'mean_diff': None, 'ci_lower': None, 'ci_upper': None, 'p_value': None}
        diffs = np.array([r - b for b, r in pairs])
        mean_diff = np.mean(diffs)
        rng = np.random.RandomState(RANDOM_SEED)
        boot_means = []
        for _ in range(n_boot):
            idx = rng.choice(len(diffs), size=len(diffs), replace=True)
            boot_means.append(np.mean(diffs[idx]))
        boot_means = np.array(boot_means)
        ci_lower = float(np.percentile(boot_means, 2.5))
        ci_upper = float(np.percentile(boot_means, 97.5))
        # Two-sided p-value: fraction of bootstrap samples crossing zero
        p_val = float(min(
            np.mean(boot_means <= 0),
            np.mean(boot_means >= 0)
        ) * 2)
        return {
            'mean_diff': float(mean_diff),
            'ci_lower': ci_lower, 'ci_upper': ci_upper,
            'p_value': p_val,
            'n_pairs': len(pairs),
        }

    bootstrap_rf = paired_bootstrap(paired_rf)
    bootstrap_xgb = paired_bootstrap(paired_xgb) if paired_xgb else None

    log.info(f"  Paired bootstrap ({len(paired_rf)} matched folds):")
    log.info(f"    RF: mean diff={bootstrap_rf['mean_diff']:.4f}, "
             f"95%CI=[{bootstrap_rf['ci_lower']:.4f}, {bootstrap_rf['ci_upper']:.4f}], p={bootstrap_rf['p_value']:.4f}")

    # ── 3f. Save per-fault results ──
    resid_output = {
        'fault_type': fault_type,
        'parameters': {
            'covariates': COVARIATE_NAMES,
            'alpha_grid': ALPHA_GRID,
            'cv_inner_folds': CV_INNER_FOLDS,
            'rf_n_estimators_cv': RF_N_ESTIMATORS_CV,
            'rf_n_estimators_final': RF_N_ESTIMATORS_FINAL,
            'xgb_n_estimators': XGB_N_ESTIMATORS,
            'random_seed': RANDOM_SEED,
        },
        'aggregate_baseline': base_agg['RF'],
        'aggregate_residualized': resid_agg['RF'],
        'aggregate_baseline_xgb': base_agg['XGB'],
        'aggregate_residualized_xgb': resid_agg['XGB'],
        'paired_bootstrap_rf': bootstrap_rf,
        'paired_bootstrap_xgb': bootstrap_xgb,
        'per_pass_baseline': baseline_folds,
        'per_pass_residualized': residualized_folds,
    }

    with open(OUT_RESULTS / f"LOPO_{fault_type}_residualized.json", 'w') as f:
        json.dump(resid_output, f, indent=2, default=str)
    log.info(f"  Saved: {OUT_RESULTS / f'LOPO_{fault_type}_residualized.json'}")

    # Save baseline separately
    baseline_output = {
        'fault_type': fault_type,
        'aggregate': base_agg['RF'],
        'per_pass': baseline_folds,
    }
    with open(OUT_RESULTS / f"LOPO_{fault_type}_baseline.json", 'w') as f:
        json.dump(baseline_output, f, indent=2, default=str)

    all_results[fault_type] = resid_output

# ═══════════════════════════════════════════════════════
# 4. CROSS-FAULT DIAGNOSTICS
# ═══════════════════════════════════════════════════════
log.info("=" * 70)
log.info("STEP 4: Cross-fault diagnostics")

# ── 4a. Pre/post Eta² comparison ──
df_eta2 = pd.DataFrame(pre_post_eta2_data)
df_eta2_agg = df_eta2.groupby(['fault', 'feature']).agg(
    eta2_pre_mean=('eta2_pre', 'mean'),
    eta2_post_mean=('eta2_post', 'mean'),
    eta2_pre_median=('eta2_pre', 'median'),
    eta2_post_median=('eta2_post', 'median'),
    n_folds=('fold_test_pass', 'count'),
).reset_index()

# Add reduction column
df_eta2_agg['eta2_reduction'] = df_eta2_agg['eta2_pre_mean'] - df_eta2_agg['eta2_post_mean']
df_eta2_agg.to_csv(OUT_RESULTS / "feature_pass_r2_pre_post.csv", index=False)

# Summary
for ft in FAULTS_TO_RUN:
    ft_data = df_eta2_agg[df_eta2_agg['fault'] == ft]
    pre_median = ft_data['eta2_pre_median'].median()
    post_median = ft_data['eta2_post_median'].median()
    pre_gt_05 = (ft_data['eta2_pre_median'] > 0.5).sum()
    post_gt_05 = (ft_data['eta2_post_median'] > 0.5).sum()
    log.info(f"  {ft}:")
    log.info(f"    Median Eta2: {pre_median:.4f} -> {post_median:.4f} (delta={pre_median-post_median:.4f})")
    log.info(f"    Eta2 > 0.5: {pre_gt_05}/{D} -> {post_gt_05}/{D}")

log.info(f"  Saved: {OUT_RESULTS / 'feature_pass_r2_pre_post.csv'}")

# ── 4b. Residualization params ──
if all_alpha_selections:
    df_alphas = pd.DataFrame(all_alpha_selections)
    alpha_summary = df_alphas.groupby('feature').agg(
        alpha_mean=('alpha', 'mean'),
        r2_mean=('r2_train', 'mean'),
    ).reset_index()
    resid_params = {
        'covariates_used': COVARIATE_NAMES,
        'covariates_available': COVARIATE_NAMES + ['center_pos (window-level)'],
        'covariates_unavailable': ['pass_mean_speed (no GPS timestamp data)'],
        'regression_model': 'Ridge',
        'alpha_grid': ALPHA_GRID,
        'alpha_selection_method': 'GroupKFold on pass_id (inner CV)',
        'mean_alpha_selected': float(df_alphas['alpha'].mean()),
        'mean_r2_train': float(df_alphas['r2_train'].mean()),
        'features_with_r2_gt_05': int((alpha_summary['r2_mean'] > 0.5).sum()),
        'total_features': D,
    }
    with open(OUT_RESULTS / "residualization_params.json", 'w') as f:
        json.dump(resid_params, f, indent=2, default=str)
    log.info(f"  Saved: {OUT_RESULTS / 'residualization_params.json'}")
    log.info(f"  Mean alpha: {resid_params['mean_alpha_selected']:.3f}, Mean R2: {resid_params['mean_r2_train']:.3f}")

# ── 4c. Boxplot: PR distribution ──
log.info("─" * 50)
log.info("Generating boxplot...")

fig, axes = plt.subplots(1, len(FAULTS_TO_RUN), figsize=(6 * len(FAULTS_TO_RUN), 5))
if len(FAULTS_TO_RUN) == 1:
    axes = [axes]

for idx, fault_type in enumerate(FAULTS_TO_RUN):
    ax = axes[idx]
    res = all_results[fault_type]

    # Collect PR-AUC values for baseline and residualized
    plot_data = {}
    for label, source in [('Baseline', res['per_pass_baseline']),
                           ('Residualized', res['per_pass_residualized'])]:
        vals = [f['RF']['pr_auc'] for f in source if f['RF'] is not None]
        if vals:
            plot_data[label] = vals

    if plot_data:
        positions = list(range(len(plot_data)))
        bp = ax.boxplot(plot_data.values(), positions=positions, patch_artist=True, widths=0.5)
        colors = ['#d62728', '#2ca02c']
        for patch, color in zip(bp['boxes'], colors[:len(plot_data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticks(positions)
        ax.set_xticklabels(plot_data.keys())
        ax.set_ylabel('PR-AUC')
        ax.set_title(f'{fault_type}\n({len(plot_data.get("Baseline",[]))} evaluated folds)')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)

        # Add bootstrap p-value annotation
        bt = res.get('paired_bootstrap_rf', {})
        if bt.get('p_value') is not None:
            ax.annotate(f"Bootstrap p={bt['p_value']:.3f}\nDiff={bt['mean_diff']:+.3f}",
                        xy=(0.5, 0.95), xycoords='axes fraction',
                        ha='center', va='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

fig.suptitle('LOPO PR-AUC: Baseline vs Covariate-Residualized', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOTS / "pr_dist_boxplot_residualized.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOTS / 'pr_dist_boxplot_residualized.png'}")

# ── 4d. Pass vs label scatter (post-residualization) ──
log.info("Generating post-residualization scatter...")

# Compute global post-residualization Eta² and |d| (using all folds, for visualization only)
# Use the aggregated eta2_post from df_eta2_agg
fig, axes = plt.subplots(1, len(FAULTS_TO_RUN), figsize=(6 * len(FAULTS_TO_RUN), 5.5))
if len(FAULTS_TO_RUN) == 1:
    axes = [axes]

for idx, fault_type in enumerate(FAULTS_TO_RUN):
    ax = axes[idx]
    ft_eta2 = df_eta2_agg[df_eta2_agg['fault'] == fault_type]

    # Compute post-residualization |d| — use train residuals from last fold as approximation
    # For proper visualization, we recompute from the raw data
    # Use eta2_post_mean for x-axis; for y-axis we can compute from original X using the df_label_d from Exp A
    df_d_orig = pd.read_csv(EXP / "diag/feature_label_d.csv")
    ft_d = df_d_orig[df_d_orig['fault'] == fault_type]

    # Merge eta2 post with original |d|
    merged = ft_eta2.merge(ft_d[['feature', 'abs_d']], on='feature', how='inner')

    x_vals = merged['eta2_post_mean'].values
    y_vals = merged['abs_d'].values

    ax.scatter(x_vals, y_vals, alpha=0.3, s=8, c='steelblue', edgecolors='none')
    lim_max = max(x_vals.max(), y_vals.max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], 'k--', alpha=0.3, linewidth=0.8)

    pass_dom = (x_vals > y_vals).mean()
    label_dom = (y_vals > x_vals).mean()

    ax.set_xlabel('Pass Eta2 (post-residualization)')
    ax.set_ylabel("|Cohen's d| (original)")
    ax.set_title(f'{fault_type} — Post-Resid\nPass dominates: {pass_dom:.0%}, Fault: {label_dom:.0%}', fontsize=10)
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)

fig.suptitle('Pass Identity vs Fault Signal — AFTER Covariate Residualization', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOTS / "pass_vs_label_scatter_postresid.png", dpi=150)
plt.close(fig)
log.info(f"  Saved: {OUT_PLOTS / 'pass_vs_label_scatter_postresid.png'}")

# ═══════════════════════════════════════════════════════
# 5. MANIFEST
# ═══════════════════════════════════════════════════════
elapsed = time.time() - T0

# Summary verdict
verdicts = {}
for ft in FAULTS_TO_RUN:
    bt = all_results[ft].get('paired_bootstrap_rf', {})
    if bt.get('mean_diff') is not None and bt.get('p_value') is not None:
        effective = (bt['mean_diff'] >= 0.08 and bt['p_value'] < 0.05)
        verdicts[ft] = {
            'effective': effective,
            'mean_diff': bt['mean_diff'],
            'p_value': bt['p_value'],
            'criterion': 'mean_diff >= 0.08 AND p < 0.05',
        }
    else:
        verdicts[ft] = {'effective': None, 'reason': 'insufficient valid folds for bootstrap'}

manifest = {
    'experiment': 'ExpB1_CovariateResidualization_LOPO',
    'generated': datetime.now().isoformat(),
    'parameters': {
        'random_seed': RANDOM_SEED,
        'faults': FAULTS_TO_RUN,
        'covariates': COVARIATE_NAMES,
        'alpha_grid': ALPHA_GRID,
        'cv_inner_folds': CV_INNER_FOLDS,
        'rf_n_estimators_cv': RF_N_ESTIMATORS_CV,
        'rf_n_estimators_final': RF_N_ESTIMATORS_FINAL,
        'rf_max_depth_grid': RF_MAX_DEPTH_GRID,
        'rf_min_samples_leaf_grid': RF_MIN_SAMPLES_LEAF_GRID,
        'bootstrap_paired_n': BOOTSTRAP_PAIRED_N,
    },
    'input_files': {
        'features_summary_npz': str(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz"),
        'features_parquet': str(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet"),
        'manifest': str(DATA / "manifest_windows_new40.csv"),
        'labels': str(EXP / "data/labels_strict90.csv"),
        'per_pass_stats': str(DATA / "features_new_benchmark_40/stats/per_pass_feature_stats.json"),
        'selected_faults': str(EXP / "data/selected_faults/selected_faults.json"),
    },
    'covariates_note': 'pass_mean_speed unavailable — no GPS timestamps in processed data. Using avg_gps_points as proxy.',
    'verdict': verdicts,
    'runtime_seconds': float(elapsed),
    'output_files': {
        'frog_replacement_residualized': str(OUT_RESULTS / "LOPO_frog_replacement_residualized.json"),
        'point_replacement_residualized': str(OUT_RESULTS / "LOPO_point_replacement_residualized.json"),
        'frog_replacement_baseline': str(OUT_RESULTS / "LOPO_frog_replacement_baseline.json"),
        'point_replacement_baseline': str(OUT_RESULTS / "LOPO_point_replacement_baseline.json"),
        'residualization_params': str(OUT_RESULTS / "residualization_params.json"),
        'feature_pass_r2_pre_post': str(OUT_RESULTS / "feature_pass_r2_pre_post.csv"),
        'pr_dist_boxplot': str(OUT_PLOTS / "pr_dist_boxplot_residualized.png"),
        'pass_vs_label_scatter_postresid': str(OUT_PLOTS / "pass_vs_label_scatter_postresid.png"),
        'manifest': str(OUT_REPORTS / "residualization_manifest.json"),
        'log': str(log_path),
    },
}

with open(OUT_REPORTS / "residualization_manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2, default=str)
log.info(f"  Saved: {OUT_REPORTS / 'residualization_manifest.json'}")

# ═══════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════
log.info("=" * 70)
log.info("EXP B1 COMPLETE")
log.info("=" * 70)
for ft in FAULTS_TO_RUN:
    v = verdicts[ft]
    if v.get('effective') is True:
        log.info(f"  {ft}: RESIDUALIZATION EFFECTIVE (diff={v['mean_diff']:+.4f}, p={v['p_value']:.4f})")
    elif v.get('effective') is False:
        log.info(f"  {ft}: residualization NOT effective (diff={v['mean_diff']:+.4f}, p={v['p_value']:.4f})")
    else:
        log.info(f"  {ft}: INCONCLUSIVE ({v.get('reason', 'unknown')})")

log.info(f"Total runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)")
log.info(f"Log: {log_path}")
