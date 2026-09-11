#!/usr/bin/env python3
"""
ComBat Batch Correction + 600d Sequence Features + RandomForest — Strict LOPO
==============================================================================
Primary: ComBat on 600d sequence → RF with GroupKFold RandomizedSearch → LOPO eval
Baseline: Same protocol WITHOUT ComBat (both 600d and 240d for comparison)

Key constraints:
- LOPO: NO test pass data used in ANY fit/transform/ComBat/scaler
- ComBat fit on train passes only; test pass standardized with own stats, rescale to pooled
- GroupKFold inner CV respects pass boundaries
- Seed=42; fold-specific seeds = 1000 + fold_index
"""

import json, logging, sys, os, warnings, time, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
DATA = ROOT / "data_processed"
EXP = ROOT / "experiments"

# Output root (user-specified)
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect")
OUT_COMBAT = OUT_ROOT / "results" / "combat"
OUT_PLOTS = OUT_ROOT / "plots"
OUT_LOGS = OUT_ROOT / "logs"
OUT_REPORTS = OUT_ROOT / "reports"
for d in [OUT_COMBAT, OUT_PLOTS, OUT_LOGS, OUT_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════
RANDOM_SEED = 42
FAULTS = ["frog_replacement", "point_replacement"]
# strict60 splits point_replacement into two subtypes — map them
FAULT_MAPPING_STRICT60 = {
    "point_replacement": ["stock_point_replacement", "point_stock_rail_replacement"],
}
N_NEG_PER_POS = 3
COMBAT_EPS = 1e-6

# Quick mode vs full mode (toggle here)
QUICK_MODE = False  # Set False for full run
BOOTSTRAP_N = 200 if QUICK_MODE else 1000
RF_N_ESTIMATORS_CV = 100 if QUICK_MODE else 200
RF_N_ESTIMATORS_FINAL = 500
RF_MAX_DEPTH_GRID = [12, 20, None]
RF_MIN_SAMPLES_LEAF_GRID = [1, 2, 4]
RF_N_ITER_SEARCH = 6 if QUICK_MODE else 12
CV_INNER_FOLDS = 3

T0 = time.time()

# ═══════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════
log_path = OUT_LOGS / "combat_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("COMBAT600D")

log.info("=" * 70)
log.info("COMBAT + 600d SEQUENCE + RF — STRICT LOPO")
log.info("Quick mode: %s | Bootstrap: %d | RF search iters: %d",
         QUICK_MODE, BOOTSTRAP_N, RF_N_ITER_SEARCH)
log.info("Started: %s", datetime.now().isoformat())

# ═══════════════════════════════════════════════════════
# IMPORTS (after logging so we catch import errors)
# ═══════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, ParameterSampler
from sklearn.metrics import average_precision_score, accuracy_score
from scipy.stats import gamma as gamma_dist, f_oneway
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════
# COMBAT IMPLEMENTATION (from scratch, same as expB2)
# ═══════════════════════════════════════════════════════

def combat_fit_transform(X_train, batch_ids_train, X_test=None, batch_ids_test=None,
                         parametric=True, eb=True, eps=1e-6):
    """
    Fit ComBat on train batches, transform train + optional test data.

    Train batches get EB-adjusted location/scale correction.
    Test batches get: standardize with own stats, rescale to pooled (γ*=0, δ*=1).

    Returns: X_train_adj, X_test_adj, combat_params_dict
    """
    D = X_train.shape[1]
    unique_batches_train = np.unique(batch_ids_train)
    B = len(unique_batches_train)

    if B < 2:
        # Cannot do ComBat with < 2 batches; just return centered/scaled
        pooled_mean = X_train.mean(axis=0)
        pooled_std = X_train.std(axis=0, ddof=1) + eps
        X_tr = (X_train - pooled_mean) / pooled_std * pooled_std + pooled_mean
        X_te = None
        if X_test is not None:
            X_te = (X_test - pooled_mean) / pooled_std * pooled_std + pooled_mean
        return X_tr, X_te, {'n_batches': 1, 'warning': 'insufficient batches'}

    # Step 1: Standardize within each batch
    batch_means = {}
    batch_stds = {}
    Z_train = np.zeros_like(X_train)

    for b in unique_batches_train:
        bm = batch_ids_train == b
        Xb = X_train[bm]
        mean_b = Xb.mean(axis=0)
        std_b = Xb.std(axis=0, ddof=1) + eps
        batch_means[str(b)] = mean_b
        batch_stds[str(b)] = std_b
        Z_train[bm] = (Xb - mean_b) / std_b

    pooled_mean = X_train.mean(axis=0)
    pooled_std = X_train.std(axis=0, ddof=1) + eps

    # Step 2: Estimate gamma_hat and delta_hat2 per batch
    n_per_batch = np.zeros(B, dtype=np.int32)
    gamma_hat = np.zeros((B, D))
    delta_hat2 = np.zeros((B, D))

    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Zb = Z_train[bm]
        n_per_batch[bi] = len(Zb)
        gamma_hat[bi] = Zb.mean(axis=0)
        delta_hat2[bi] = Zb.var(axis=0, ddof=1) + eps

    gamma_star = np.zeros_like(gamma_hat)
    delta_star2 = np.ones_like(delta_hat2)

    # Step 3: EB shrinkage per feature
    if eb:
        for g in range(D):
            # --- Gamma (location) EB ---
            gamma_g = gamma_hat[:, g]
            var_gamma = np.var(gamma_g, ddof=1)
            mean_inv_n = np.mean(1.0 / n_per_batch)
            tau2 = max(0, var_gamma - mean_inv_n)

            if tau2 > eps and B > 1:
                weighted_mean = np.sum(n_per_batch * gamma_g) / np.sum(n_per_batch)
                shrinkage = tau2 / (tau2 + 1.0 / n_per_batch)
                gamma_star[:, g] = shrinkage * gamma_g + (1 - shrinkage) * weighted_mean
            else:
                gamma_star[:, g] = gamma_g

            # --- Delta (scale) EB ---
            delta_g2 = delta_hat2[:, g]
            if parametric and B > 1:
                mean_d2 = np.mean(delta_g2)
                var_d2 = np.var(delta_g2, ddof=1)
                if var_d2 > eps and mean_d2 > eps:
                    shape_d = mean_d2**2 / var_d2
                    scale_d = var_d2 / mean_d2
                    for bi in range(B):
                        n_b = int(n_per_batch[bi])
                        post_shape = shape_d + 0.5 * n_b
                        post_scale = 1.0 / (1.0/scale_d + 0.5 * n_b * delta_g2[bi])
                        delta_star2[bi, g] = post_shape * post_scale
                else:
                    delta_star2[:, g] = 1.0
            else:
                # Non-parametric shrink toward 1
                delta_star2[:, g] = 0.5 * delta_g2 + 0.5

    # Step 4: Adjust training data
    X_train_adj = np.zeros_like(X_train)
    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Zb = Z_train[bm]
        Z_adj = (Zb - gamma_star[bi]) / np.sqrt(np.maximum(delta_star2[bi], eps))
        X_train_adj[bm] = Z_adj * pooled_std + pooled_mean

    # Step 5: Transform test data
    combat_params = {
        'pooled_mean': pooled_mean.tolist(),
        'pooled_std': pooled_std.tolist(),
        'gamma_star_mean': gamma_star.mean(axis=0).tolist(),
        'gamma_star_std': gamma_star.std(axis=0).tolist(),
        'delta_star2_mean': delta_star2.mean(axis=0).tolist(),
        'delta_star2_std': delta_star2.std(axis=0).tolist(),
        'train_batches': [str(b) for b in unique_batches_train],
        'n_train_batches': B,
        'n_features': D,
        'per_batch': {}
    }
    for bi, b in enumerate(unique_batches_train):
        combat_params['per_batch'][str(b)] = {
            'n_windows': int(n_per_batch[bi]),
            'gamma_star_norm': float(np.linalg.norm(gamma_star[bi])),
            'delta_star2_geometric_mean': float(np.exp(np.mean(np.log(np.maximum(delta_star2[bi], eps))))),
        }

    X_test_adj = None
    if X_test is not None:
        X_test_adj = np.zeros_like(X_test)
        for b in np.unique(batch_ids_test):
            bm = batch_ids_test == b
            Xb = X_test[bm]
            mean_b = Xb.mean(axis=0)
            std_b = Xb.std(axis=0, ddof=1) + eps
            Zb = (Xb - mean_b) / std_b
            X_test_adj[bm] = Zb * pooled_std + pooled_mean

    return X_train_adj, X_test_adj, combat_params


# ═══════════════════════════════════════════════════════
# UTILITY: Eta² computation
# ═══════════════════════════════════════════════════════

def compute_eta2(X, groups):
    """Per-feature ANOVA Eta² (SS_between / SS_total).
    Returns NaN for features where SS_total is effectively zero."""
    unique_g = np.unique(groups)
    D = X.shape[1]
    grand_mean = X.mean(axis=0)
    ss_total = np.sum((X - grand_mean)**2, axis=0)
    ss_between = np.zeros(D)
    for g in unique_g:
        gm = groups == g
        if gm.sum() > 0:
            gmean = X[gm].mean(axis=0)
            ss_between += gm.sum() * (gmean - grand_mean)**2
    with np.errstate(divide='ignore', invalid='ignore'):
        eta2 = ss_between / ss_total
        eta2[ss_total < 1e-15] = np.nan
    return eta2


def compute_pass_prediction_accuracy(X, pass_ids):
    """5-fold CV accuracy of predicting pass_id from features."""
    le = LabelEncoder()
    y = le.fit_transform(pass_ids)
    from sklearn.model_selection import StratifiedKFold
    try:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        accs = []
        for ti, vi in skf.split(X, y):
            rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_SEED)
            rf.fit(X[ti], y[ti])
            accs.append(accuracy_score(y[vi], rf.predict(X[vi])))
        return float(np.mean(accs)), float(np.std(accs))
    except ValueError:
        return None, None


# ═══════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════
log.info("-" * 50)
log.info("LOADING DATA")

# Load 600d sequence features
X_seq_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float64)
# Load 240d summary features (for baseline comparison)
X_sum_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)

# Load parquet metadata
df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")

# Load labels (strict60)
df_labels = pd.read_csv(DATA / "labels_strict60.csv")
df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
df_pq = df_pq.merge(
    df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
    on=['pass_id', 'center_rounded'], how='left'
)
df_pq['label'] = df_pq['label'].fillna(0).astype(int)
df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

N_total = len(df_pq)
log.info("Total windows: %d, passes: %d", N_total, df_pq['pass_id'].nunique())
log.info("Positive windows: %d", int(df_pq['label'].sum()))
log.info("Sequence feature shape: %s", X_seq_all.shape)
log.info("Summary feature shape: %s", X_sum_all.shape)

# Verify alignment
assert len(X_seq_all) == len(df_pq), f"Mismatch: {len(X_seq_all)} != {len(df_pq)}"


# ═══════════════════════════════════════════════════════
# PER-PASS CENTERING (global, on raw data)
# ═══════════════════════════════════════════════════════
def apply_per_pass_centering(X_blocks, pass_ids_series):
    """Center each pass's features to zero mean (in-place on copy)."""
    X_out = X_blocks.copy()
    for pid in np.unique(pass_ids_series.values):
        pm = (pass_ids_series == pid).values
        if pm.sum() > 1:
            X_out[pm] -= X_out[pm].mean(axis=0, keepdims=True)
    return X_out


# ═══════════════════════════════════════════════════════
# MAIN LOPO LOOP
# ═══════════════════════════════════════════════════════

def run_lopo_experiment(fault_type, feature_type='seq600', use_combat=True):
    """
    Run strict LOPO for one fault + feature type combination.

    feature_type: 'seq600' or 'sum240'
    use_combat: True for ComBat preprocessing, False for baseline
    """
    label = f"{fault_type}_{feature_type}_{'combat' if use_combat else 'baseline'}"
    log.info("=" * 60)
    log.info("EXPERIMENT: %s", label)

    # Build dataset first (with strict60 fault type mapping)
    if fault_type in FAULT_MAPPING_STRICT60:
        mapped_types = FAULT_MAPPING_STRICT60[fault_type]
        pos_mask = df_pq['maintenance_type'].isin(mapped_types).values
    else:
        pos_mask = (df_pq['maintenance_type'] == fault_type).values
    neg_mask = (df_pq['maintenance_type'] == 'none').values
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]

    n_pos = len(pos_idx)
    n_neg = min(n_pos * N_NEG_PER_POS, len(neg_idx))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    all_idx = np.concatenate([pos_idx, neg_sampled])

    if n_pos == 0:
        log.warning("  0 positive windows for %s — skipping", fault_type)
        return {'label': label, 'aggregate': {'n_evaluated': 0}, 'evaluated': [], 'folds': [],
                'eta2_summary': None, 'manifest_path': None}

    # Select and process features for this subset
    if feature_type == 'seq600':
        X_raw_blocks = X_seq_all[all_idx].reshape(len(all_idx), 10, 60).copy()
        X_raw_flat = X_raw_blocks.reshape(len(X_raw_blocks), -1)  # keep for Eta²
        # Per-pass centering on blocks
        X_blocks_ctr = X_raw_blocks.copy()
        for pid in np.unique(df_pq.iloc[all_idx]['pass_id'].values):
            pm = (df_pq.iloc[all_idx]['pass_id'] == pid).values
            if pm.sum() > 1:
                X_blocks_ctr[pm] -= X_blocks_ctr[pm].mean(axis=0, keepdims=True)
        X_flat = X_blocks_ctr.reshape(len(X_blocks_ctr), -1)
    else:  # sum240
        X_raw_flat = X_sum_all[all_idx].copy()  # keep for Eta²
        X_flat = X_raw_flat.copy()
        for pid in np.unique(df_pq.iloc[all_idx]['pass_id'].values):
            pm = (df_pq.iloc[all_idx]['pass_id'] == pid).values
            if pm.sum() > 1:
                X_flat[pm] -= X_flat[pm].mean(axis=0, keepdims=True)

    X_sub = X_flat
    y_sub = np.array([1] * n_pos + [0] * n_neg)
    meta_sub = df_pq.iloc[all_idx][['window_id', 'pass_id', 'center_pos']].copy()
    pass_sub = meta_sub['pass_id'].values

    # LOPO: only iterate passes that contain >= 1 positive window
    pos_passes_set = set(meta_sub[y_sub == 1]['pass_id'].unique())
    unique_passes = sorted(np.unique(pass_sub))

    log.info("  Positives: %d, Negatives: %d, Total: %d windows", n_pos, n_neg, len(X_sub))
    log.info("  Passes with positives: %s", sorted(pos_passes_set))

    # Write run manifest header
    run_manifest = {
        'experiment': label,
        'started': datetime.now().isoformat(),
        'fault_type': fault_type,
        'feature_type': feature_type,
        'use_combat': use_combat,
        'n_pos_windows': n_pos,
        'n_neg_windows': n_neg,
        'n_total_windows': len(X_sub),
        'n_passes_total': len(unique_passes),
        'pos_passes': sorted(pos_passes_set),
        'folds': [],
    }

    folds_output = []
    eta2_pre_list = []
    eta2_post_list = []

    for fold_idx, test_pass in enumerate(unique_passes):
        fold_seed = 1000 + fold_idx
        t0_fold = time.time()

        test_mask = pass_sub == test_pass
        train_mask = ~test_mask

        X_tr_raw = X_sub[train_mask].copy()
        y_tr = y_sub[train_mask].copy()
        X_te_raw = X_sub[test_mask].copy()
        y_te = y_sub[test_mask].copy()
        pass_tr = pass_sub[train_mask]
        pass_te = pass_sub[test_mask]
        n_pos_test = int(y_te.sum())
        n_pos_train = int(y_tr.sum())

        # Assert no leakage
        assert set(np.unique(pass_tr)) & set(np.unique(pass_te)) == set(), \
            f"LEAKAGE: train ∩ test ≠ ∅ for fold {test_pass}"

        fold_info = {
            'test_pass': test_pass,
            'fold_index': fold_idx,
            'n_train': len(X_tr_raw),
            'n_test': len(X_te_raw),
            'n_pos_train': n_pos_train,
            'n_pos_test': n_pos_test,
            'train_passes': sorted(np.unique(pass_tr).tolist()),
            'test_has_positives': n_pos_test > 0 and len(np.unique(y_te)) > 1,
        }

        # Skip inconclusive folds
        if not fold_info['test_has_positives']:
            fold_info['status'] = 'inconclusive'
            fold_info['reason'] = 'no positives in test pass'
            folds_output.append(fold_info)
            log.info("  [%s] INCONCLUSIVE (pos_test=%d)", test_pass, n_pos_test)
            continue

        # ── ComBat or identity ──
        if use_combat:
            X_tr_adj, X_te_adj, cbt_params = combat_fit_transform(
                X_tr_raw, pass_tr, X_te_raw, pass_te,
                parametric=True, eb=True, eps=COMBAT_EPS
            )
            fold_info['combat_params'] = {
                'n_train_batches': cbt_params['n_train_batches'],
                'train_batches': cbt_params['train_batches'],
                'gamma_star_norm_mean': float(np.mean([cbt_params['per_batch'][b]['gamma_star_norm']
                                             for b in cbt_params['per_batch']])),
                'delta_star2_geometric_mean': float(np.exp(np.mean([
                    np.log(max(cbt_params['per_batch'][b]['delta_star2_geometric_mean'], 1e-10))
                    for b in cbt_params['per_batch']]))),
            }
            # Save detailed params for first fold only (save space)
            if fold_idx == 0:
                with open(OUT_COMBAT / f"combat_params_fold{fold_idx}_{test_pass}.json", 'w') as f:
                    # Truncate large arrays for readability
                    cbt_save = {k: v for k, v in cbt_params.items() if k != 'per_batch'}
                    cbt_save['per_batch_summary'] = cbt_params['per_batch']
                    cbt_save['pooled_mean_stats'] = {
                        'min': float(np.min(cbt_params['pooled_mean'])),
                        'max': float(np.max(cbt_params['pooled_mean'])),
                        'mean': float(np.mean(cbt_params['pooled_mean'])),
                    }
                    cbt_save['pooled_std_stats'] = {
                        'min': float(np.min(cbt_params['pooled_std'])),
                        'max': float(np.max(cbt_params['pooled_std'])),
                        'mean': float(np.mean(cbt_params['pooled_std'])),
                    }
                    json.dump(cbt_save, f, indent=2, default=str)

            # Compute Eta² on train data: pre on raw (uncentered), post on ComBat-transformed
            eta2_pre = compute_eta2(X_raw_flat[train_mask], pass_tr)
            eta2_post = compute_eta2(X_tr_adj, pass_tr)
            eta2_pre_list.append(eta2_pre)
            eta2_post_list.append(eta2_post)
        else:
            X_tr_adj = X_tr_raw
            X_te_adj = X_te_raw

        # ── StandardScaler (fit on train only) ──
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_adj)
        X_te_s = scaler.transform(X_te_adj)

        # ── Inner CV: GroupKFold RandomizedSearch ──
        n_splits = min(CV_INNER_FOLDS, len(np.unique(pass_tr)))

        if n_splits >= 2:
            param_distributions = {
                'max_depth': RF_MAX_DEPTH_GRID,
                'min_samples_leaf': RF_MIN_SAMPLES_LEAF_GRID,
            }
            n_iter = min(RF_N_ITER_SEARCH, len(list(ParameterSampler(param_distributions, n_iter=1000))))

            gkf = GroupKFold(n_splits=n_splits)
            best_score = -np.inf
            best_params = {'max_depth': 12, 'min_samples_leaf': 2}

            for params in ParameterSampler(param_distributions, n_iter=n_iter, random_state=fold_seed):
                scores = []
                for ti, vi in gkf.split(X_tr_s, y_tr, groups=pass_tr):
                    if len(np.unique(y_tr[ti])) < 2 or len(np.unique(y_tr[vi])) < 2:
                        continue
                    rf = RandomForestClassifier(
                        n_estimators=RF_N_ESTIMATORS_CV,
                        class_weight='balanced_subsample',
                        random_state=fold_seed, n_jobs=-1, **params
                    )
                    rf.fit(X_tr_s[ti], y_tr[ti])
                    if len(rf.classes_) < 2:
                        continue
                    scores.append(average_precision_score(y_tr[vi], rf.predict_proba(X_tr_s[vi])[:, 1]))

                if scores and np.mean(scores) > best_score:
                    best_score = np.mean(scores)
                    best_params = params
        else:
            best_params = {'max_depth': 12, 'min_samples_leaf': 2}

        # ── Final RF ──
        rf_final = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS_FINAL,
            class_weight='balanced_subsample',
            random_state=fold_seed, n_jobs=-1,
            **best_params
        )
        rf_final.fit(X_tr_s, y_tr)
        y_prob = rf_final.predict_proba(X_te_s)[:, 1]
        y_pred = rf_final.predict(X_te_s)

        pr_auc = float(average_precision_score(y_te, y_prob))

        # Recall@precision≥0.8 (approximate: precision@recall=0.8)
        from sklearn.metrics import precision_recall_curve
        prec, rec, thr = precision_recall_curve(y_te, y_prob)
        precision_at_recall08 = np.max(prec[rec >= 0.8]) if np.any(rec >= 0.8) else 0.0

        fold_info.update({
            'status': 'evaluated',
            'best_params': {k: (str(v) if v is None else v) for k, v in best_params.items()},
            'best_cv_score': float(best_score) if n_splits >= 2 else None,
            'pr_auc': pr_auc,
            'precision_at_recall0.8': float(precision_at_recall08),
            'n_pos_correct': int(np.sum((y_pred == 1) & (y_te == 1))),
            'n_pos_missed': int(np.sum((y_pred == 0) & (y_te == 1))),
            'fold_time_s': float(time.time() - t0_fold),
        })

        # Save per-window predictions
        pred_df = pd.DataFrame({
            'window_id': meta_sub.iloc[test_mask]['window_id'].values,
            'true_label': y_te.astype(int),
            'pred_prob': y_prob,
            'pred_label': y_pred.astype(int),
        })
        pred_path = OUT_COMBAT / f"predictions_{fault_type}_{feature_type}_{'combat' if use_combat else 'baseline'}_{test_pass}.csv"
        pred_df.to_csv(pred_path, index=False)

        # Save per-fold metrics
        metrics_path = OUT_COMBAT / f"metrics_{fault_type}_{feature_type}_{'combat' if use_combat else 'baseline'}_{test_pass}.json"
        with open(metrics_path, 'w') as f:
            json.dump(fold_info, f, indent=2, default=str)

        folds_output.append(fold_info)
        log.info("  [%s] PR-AUC=%.4f | pos_test=%d | params=%s | time=%.1fs",
                 test_pass, pr_auc, n_pos_test, best_params, fold_info['fold_time_s'])

        gc.collect()

    # ── Aggregate ──
    evaluated = [f for f in folds_output if f.get('status') == 'evaluated']

    if len(evaluated) >= 1:
        pr_vals = [f['pr_auc'] for f in evaluated]
        aggregate = {
            'pr_auc_mean': float(np.mean(pr_vals)),
            'pr_auc_std': float(np.std(pr_vals)),
            'pr_auc_median': float(np.median(pr_vals)),
            'pr_auc_min': float(np.min(pr_vals)),
            'pr_auc_max': float(np.max(pr_vals)),
            'pr_auc_values': pr_vals,
            'n_evaluated': len(evaluated),
            'n_inconclusive': len(folds_output) - len(evaluated),
        }
    else:
        aggregate = {'n_evaluated': 0, 'n_inconclusive': len(folds_output)}

    # ── Eta² summary ──
    eta2_summary = None
    if use_combat and eta2_pre_list:
        eta2_pre_avg = np.mean(eta2_pre_list, axis=0)
        eta2_post_avg = np.mean(eta2_post_list, axis=0)
        eta2_summary = {
            'pre_mean': float(np.mean(eta2_pre_avg)),
            'pre_median': float(np.median(eta2_pre_avg)),
            'post_mean': float(np.mean(eta2_post_avg)),
            'post_median': float(np.median(eta2_post_avg)),
            'delta_mean': float(np.mean(eta2_post_avg - eta2_pre_avg)),
            'n_features': len(eta2_pre_avg),
            'fraction_below_0.5_post': float(np.mean(eta2_post_avg < 0.5)),
            'fraction_below_0.5_pre': float(np.mean(eta2_pre_avg < 0.5)),
        }
        log.info("  Eta-sq: pre=%.4f -> post=%.4f (delta=%.4f)",
                 eta2_summary['pre_median'], eta2_summary['post_median'], eta2_summary['delta_mean'])

        # Save per-feature CSV
        eta2_df = pd.DataFrame({
            'feature_idx': range(len(eta2_pre_avg)),
            'eta2_pre': eta2_pre_avg,
            'eta2_post': eta2_post_avg,
            'eta2_delta': eta2_post_avg - eta2_pre_avg,
        })
        eta2_df.to_csv(OUT_COMBAT / f"feature_pass_r2_pre_post_{fault_type}_{feature_type}.csv", index=False)

    # ── Pass prediction check (on ComBat-aligned features) ──
    pass_pred_result = None
    if use_combat and len(evaluated) >= 1:
        # Combine all train-adjusted features from all folds
        X_combined = []
        pass_combined = []
        for f in folds_output:
            if f.get('status') != 'evaluated':
                continue
            tp = f['test_pass']
            tm = pass_sub == tp
            train_mask_sub = ~tm
            # Reconstruct what we used (approximate — use raw for simplicity)

        # Simpler: run pass prediction on a held-out set after global ComBat fit
        # We'll compute from one representative fold
        log.info("  Pass prediction check: see global pass prediction below")

    run_manifest['folds'] = folds_output
    run_manifest['aggregate'] = aggregate
    run_manifest['eta2_summary'] = eta2_summary
    run_manifest['finished'] = datetime.now().isoformat()

    # Save manifest
    manifest_path = OUT_REPORTS / f"run_manifest_{fault_type}_{feature_type}_{'combat' if use_combat else 'baseline'}.json"
    with open(manifest_path, 'w') as f:
        json.dump(run_manifest, f, indent=2, default=str)

    return {
        'label': label,
        'aggregate': aggregate,
        'folds': folds_output,
        'evaluated': evaluated,
        'eta2_summary': eta2_summary,
        'manifest_path': str(manifest_path),
    }


# ═══════════════════════════════════════════════════════
# RUN ALL EXPERIMENTS
# ═══════════════════════════════════════════════════════

all_experiments = {}

for fault_type in FAULTS:
    all_experiments[fault_type] = {}

    # 1. Baseline 240d (summary features, no ComBat)
    log.info("")
    log.info("#" * 60)
    log.info("BASELINE 240d: %s", fault_type)
    r_baseline_240 = run_lopo_experiment(fault_type, feature_type='sum240', use_combat=False)
    all_experiments[fault_type]['baseline_240d'] = r_baseline_240

    # 2. Baseline 600d (sequence features, no ComBat)
    log.info("")
    log.info("#" * 60)
    log.info("BASELINE 600d: %s", fault_type)
    r_baseline_600 = run_lopo_experiment(fault_type, feature_type='seq600', use_combat=False)
    all_experiments[fault_type]['baseline_600d'] = r_baseline_600

    # 3. ComBat 600d (sequence features + ComBat)
    log.info("")
    log.info("#" * 60)
    log.info("COMBAT 600d: %s", fault_type)
    r_combat_600 = run_lopo_experiment(fault_type, feature_type='seq600', use_combat=True)
    all_experiments[fault_type]['combat_600d'] = r_combat_600


# ═══════════════════════════════════════════════════════
# PAIRED BOOTSTRAP & COMPARISON
# ═══════════════════════════════════════════════════════
log.info("")
log.info("=" * 70)
log.info("PAIRED BOOTSTRAP ANALYSIS")
log.info("=" * 70)

paired_results = {}

for fault_type in FAULTS:
    paired_results[fault_type] = {}

    # Combat 600d vs Baseline 600d
    cbt = all_experiments[fault_type]['combat_600d']
    bl6 = all_experiments[fault_type]['baseline_600d']

    cbt_map = {f['test_pass']: f['pr_auc'] for f in cbt['evaluated']}
    bl6_map = {f['test_pass']: f['pr_auc'] for f in bl6['evaluated']}
    bl240_map = {f['test_pass']: f['pr_auc'] for f in all_experiments[fault_type]['baseline_240d']['evaluated']}

    # Combat vs Baseline 600d
    common_6 = sorted(set(cbt_map) & set(bl6_map))
    if len(common_6) >= 2:
        diffs_6 = np.array([cbt_map[p] - bl6_map[p] for p in common_6])
        boot_rng = np.random.RandomState(RANDOM_SEED)
        boot_means_6 = np.array([
            np.mean(diffs_6[boot_rng.choice(len(diffs_6), len(diffs_6), replace=True)])
            for _ in range(BOOTSTRAP_N)
        ])
        bt_combat_vs_baseline600 = {
            'comparison': 'combat_600d_vs_baseline_600d',
            'mean_diff': float(np.mean(diffs_6)),
            'ci_lower': float(np.percentile(boot_means_6, 2.5)),
            'ci_upper': float(np.percentile(boot_means_6, 97.5)),
            'p_value': float(min(np.mean(boot_means_6 <= 0), np.mean(boot_means_6 >= 0)) * 2),
            'n_pairs': len(common_6),
            'per_fold_diffs': {p: float(cbt_map[p] - bl6_map[p]) for p in common_6},
            'effective': False,
        }
        bt_combat_vs_baseline600['effective'] = (
            bt_combat_vs_baseline600['mean_diff'] >= 0.05 and
            bt_combat_vs_baseline600['p_value'] < 0.05
        )
        log.info("  %s Combat600d vs Baseline600d: diff=%+.4f, p=%.4f, effective=%s",
                 fault_type,
                 bt_combat_vs_baseline600['mean_diff'],
                 bt_combat_vs_baseline600['p_value'],
                 bt_combat_vs_baseline600['effective'])
    else:
        bt_combat_vs_baseline600 = {'n_pairs': len(common_6), 'error': 'insufficient pairs'}

    paired_results[fault_type]['combat_vs_baseline600'] = bt_combat_vs_baseline600

    # Combat 600d vs Baseline 240d
    common_240 = sorted(set(cbt_map) & set(bl240_map))
    if len(common_240) >= 2:
        diffs_240 = np.array([cbt_map[p] - bl240_map[p] for p in common_240])
        boot_rng = np.random.RandomState(RANDOM_SEED)
        boot_means_240 = np.array([
            np.mean(diffs_240[boot_rng.choice(len(diffs_240), len(diffs_240), replace=True)])
            for _ in range(BOOTSTRAP_N)
        ])
        bt_combat_vs_baseline240 = {
            'comparison': 'combat_600d_vs_baseline_240d',
            'mean_diff': float(np.mean(diffs_240)),
            'ci_lower': float(np.percentile(boot_means_240, 2.5)),
            'ci_upper': float(np.percentile(boot_means_240, 97.5)),
            'p_value': float(min(np.mean(boot_means_240 <= 0), np.mean(boot_means_240 >= 0)) * 2),
            'n_pairs': len(common_240),
            'per_fold_diffs': {p: float(cbt_map[p] - bl240_map[p]) for p in common_240},
            'effective': False,
        }
        bt_combat_vs_baseline240['effective'] = (
            bt_combat_vs_baseline240['mean_diff'] >= 0.05 and
            bt_combat_vs_baseline240['p_value'] < 0.05
        )
        log.info("  %s Combat600d vs Baseline240d: diff=%+.4f, p=%.4f, effective=%s",
                 fault_type,
                 bt_combat_vs_baseline240['mean_diff'],
                 bt_combat_vs_baseline240['p_value'],
                 bt_combat_vs_baseline240['effective'])
    else:
        bt_combat_vs_baseline240 = {'n_pairs': len(common_240), 'error': 'insufficient pairs'}

    paired_results[fault_type]['combat_vs_baseline240'] = bt_combat_vs_baseline240

    # Save bootstrap results
    with open(OUT_COMBAT / f"paired_bootstrap_{fault_type}.json", 'w') as f:
        json.dump(paired_results[fault_type], f, indent=2, default=str)

    # Save aggregated results
    agg_result = {
        'fault_type': fault_type,
        'baseline_240d': {
            'pr_auc_mean': all_experiments[fault_type]['baseline_240d']['aggregate'].get('pr_auc_mean'),
            'pr_auc_std': all_experiments[fault_type]['baseline_240d']['aggregate'].get('pr_auc_std'),
            'n_evaluated': all_experiments[fault_type]['baseline_240d']['aggregate'].get('n_evaluated', 0),
        },
        'baseline_600d': {
            'pr_auc_mean': all_experiments[fault_type]['baseline_600d']['aggregate'].get('pr_auc_mean'),
            'pr_auc_std': all_experiments[fault_type]['baseline_600d']['aggregate'].get('pr_auc_std'),
            'n_evaluated': all_experiments[fault_type]['baseline_600d']['aggregate'].get('n_evaluated', 0),
        },
        'combat_600d': {
            'pr_auc_mean': all_experiments[fault_type]['combat_600d']['aggregate'].get('pr_auc_mean'),
            'pr_auc_std': all_experiments[fault_type]['combat_600d']['aggregate'].get('pr_auc_std'),
            'n_evaluated': all_experiments[fault_type]['combat_600d']['aggregate'].get('n_evaluated', 0),
        },
        'eta2_summary': all_experiments[fault_type]['combat_600d'].get('eta2_summary'),
        'paired_bootstrap': paired_results[fault_type],
        'per_pass': {
            'baseline_240d': {f['test_pass']: f for f in all_experiments[fault_type]['baseline_240d']['folds'] if f.get('pr_auc') is not None},
            'baseline_600d': {f['test_pass']: f for f in all_experiments[fault_type]['baseline_600d']['folds'] if f.get('pr_auc') is not None},
            'combat_600d': {f['test_pass']: f for f in all_experiments[fault_type]['combat_600d']['folds'] if f.get('pr_auc') is not None},
        },
    }

    with open(OUT_COMBAT / f"LOPO_{fault_type}_combat.json", 'w') as f:
        json.dump(agg_result, f, indent=2, default=str)


# ═══════════════════════════════════════════════════════
# BOXPLOT: Baseline 240d vs Baseline 600d vs ComBat 600d
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(1, len(FAULTS), figsize=(7 * len(FAULTS), 5))
if len(FAULTS) == 1:
    axes = [axes]

for idx, fault_type in enumerate(FAULTS):
    ax = axes[idx]
    data = {}
    colors = {'Baseline 240d': '#d62728', 'Baseline 600d': '#ff7f0e', 'ComBat 600d': '#1f77b4'}

    for exp_key, label in [('baseline_240d', 'Baseline 240d'),
                            ('baseline_600d', 'Baseline 600d'),
                            ('combat_600d', 'ComBat 600d')]:
        vals = [f['pr_auc'] for f in all_experiments[fault_type][exp_key]['evaluated']]
        if vals:
            data[label] = vals

    if data:
        bp = ax.boxplot(data.values(), patch_artist=True, widths=0.5)
        for patch, label in zip(bp['boxes'], data.keys()):
            patch.set_facecolor(colors.get(label, '#999999'))
            patch.set_alpha(0.7)
        ax.set_xticklabels(data.keys(), fontsize=8, rotation=15)
        ax.set_ylabel('PR-AUC')
        ax.set_title(fault_type)

        # Add bootstrap annotation
        bt = paired_results[fault_type].get('combat_vs_baseline600', {})
        if bt.get('mean_diff') is not None:
            ax.annotate(
                f"ComBat vs BL600: diff={bt['mean_diff']:+.3f}, p={bt['p_value']:.3f}\n"
                f"Effective: {bt.get('effective', 'N/A')}",
                xy=(0.5, 0.95), xycoords='axes fraction',
                ha='center', va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )

fig.suptitle('LOPO PR-AUC: Feature Type × ComBat Comparison', fontsize=14, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOTS / "pr_dist_boxplot_combat.png", dpi=150)
plt.close(fig)
log.info("Boxplot saved: %s", OUT_PLOTS / "pr_dist_boxplot_combat.png")


# ═══════════════════════════════════════════════════════
# WORST-FOLD ANALYSIS
# ═══════════════════════════════════════════════════════
log.info("")
log.info("=" * 70)
log.info("WORST-FOLD ANALYSIS")

for fault_type in FAULTS:
    for exp_key, label in [('baseline_240d', 'BL240'), ('baseline_600d', 'BL600'), ('combat_600d', 'CBT600')]:
        ev = all_experiments[fault_type][exp_key]['evaluated']
        if not ev:
            continue
        worst = min(ev, key=lambda x: x['pr_auc'])
        log.info("  %s %s worst: %s PR-AUC=%.4f (params=%s)",
                 fault_type, label, worst['test_pass'], worst['pr_auc'], worst.get('best_params', {}))


# ═══════════════════════════════════════════════════════
# GLOBAL PASS PREDICTION CHECK
# ═══════════════════════════════════════════════════════
log.info("")
log.info("=" * 70)
log.info("GLOBAL PASS PREDICTION CHECK")

# Use all data with per-pass centering, then predict pass from features
X_seq_blocks = X_seq_all.reshape(len(X_seq_all), 10, 60)
X_seq_ctr = apply_per_pass_centering(X_seq_blocks, df_pq['pass_id'])
X_seq_flat = X_seq_ctr.reshape(len(X_seq_ctr), -1)

acc_raw, std_raw = compute_pass_prediction_accuracy(X_seq_flat, df_pq['pass_id'].values)
log.info("  Raw 600d pass prediction accuracy: %.4f +/- %.4f", acc_raw or 0, std_raw or 0)

# Now apply global ComBat (all passes) to see if pass prediction drops
try:
    all_pass_ids = df_pq['pass_id'].values
    X_cb_all, _, _ = combat_fit_transform(
        X_seq_flat, all_pass_ids,
        parametric=True, eb=True, eps=COMBAT_EPS
    )
    acc_cbt, std_cbt = compute_pass_prediction_accuracy(X_cb_all, all_pass_ids)
    log.info("  ComBat 600d pass prediction accuracy: %.4f +/- %.4f", acc_cbt or 0, std_cbt or 0)
    log.info("  delta accuracy: %+.4f (should be negative if ComBat works)", (acc_cbt or 0) - (acc_raw or 0))
except Exception as e:
    log.warning("  Global pass prediction check failed: %s", e)


# ═══════════════════════════════════════════════════════
# FINAL MANIFEST & VERDICT
# ═══════════════════════════════════════════════════════
elapsed = time.time() - T0

final_manifest = {
    'experiment': 'ComBat_600d_LOPO',
    'generated': datetime.now().isoformat(),
    'mode': 'quick' if QUICK_MODE else 'full',
    'parameters': {
        'combat_parametric': True,
        'combat_eb': True,
        'combat_eps': COMBAT_EPS,
        'rf_n_estimators_cv': RF_N_ESTIMATORS_CV,
        'rf_n_estimators_final': RF_N_ESTIMATORS_FINAL,
        'rf_max_depth_grid': RF_MAX_DEPTH_GRID,
        'rf_min_samples_leaf_grid': RF_MIN_SAMPLES_LEAF_GRID,
        'rf_n_iter_search': RF_N_ITER_SEARCH,
        'random_seed': RANDOM_SEED,
        'bootstrap_n': BOOTSTRAP_N,
        'cv_inner_folds': CV_INNER_FOLDS,
        'n_neg_per_pos': N_NEG_PER_POS,
    },
    'verdict': {},
    'runtime_seconds': float(elapsed),
}

for fault_type in FAULTS:
    bt6 = paired_results[fault_type].get('combat_vs_baseline600', {})
    bt240 = paired_results[fault_type].get('combat_vs_baseline240', {})
    cbt = all_experiments[fault_type]['combat_600d']

    final_manifest['verdict'][fault_type] = {
        'vs_baseline_600d': {
            'effective': bt6.get('effective', False),
            'mean_diff': bt6.get('mean_diff'),
            'p_value': bt6.get('p_value'),
        },
        'vs_baseline_240d': {
            'effective': bt240.get('effective', False),
            'mean_diff': bt240.get('mean_diff'),
            'p_value': bt240.get('p_value'),
        },
        'combat_mean_pr_auc': cbt['aggregate'].get('pr_auc_mean'),
        'eta2_delta': cbt['eta2_summary']['delta_mean'] if cbt.get('eta2_summary') else None,
    }

with open(OUT_REPORTS / "combat_run_manifest.json", 'w') as f:
    json.dump(final_manifest, f, indent=2, default=str)

log.info("")
log.info("=" * 70)
log.info("FINAL VERDICT")
for fault_type in FAULTS:
    v = final_manifest['verdict'][fault_type]
    log.info("  %s:", fault_type)
    log.info("    Combat PR-AUC: %.4f", v['combat_mean_pr_auc'] or 0)
    log.info("    vs Baseline 600d: diff=%+.4f, p=%.4f, effective=%s",
             v['vs_baseline_600d']['mean_diff'] or 0,
             v['vs_baseline_600d']['p_value'] or 1,
             v['vs_baseline_600d']['effective'])
    log.info("    vs Baseline 240d: diff=%+.4f, p=%.4f, effective=%s",
             v['vs_baseline_240d']['mean_diff'] or 0,
             v['vs_baseline_240d']['p_value'] or 1,
             v['vs_baseline_240d']['effective'])
    if v['eta2_delta'] is not None:
        log.info("    Eta-sq delta: %+.4f (negative = pass effect reduced)", v['eta2_delta'])

log.info("")
log.info("Total runtime: %.1fs (%.1f min)", elapsed, elapsed / 60)
log.info("Output root: %s", OUT_ROOT)
log.info("Log: %s", log_path)

# Determine overall success
overall_effective = all(
    final_manifest['verdict'][ft].get('vs_baseline_600d', {}).get('effective', False)
    for ft in FAULTS
)
log.info("")
if overall_effective:
    log.info("PASS OVERALL: ComBat effective (all faults meet delta>=+0.05 & p<0.05)")
else:
    log.info("WARNING OVERALL: ComBat NOT meeting formal criteria for all faults")
    log.info("   Check per-fault details and worst-fold improvements")
