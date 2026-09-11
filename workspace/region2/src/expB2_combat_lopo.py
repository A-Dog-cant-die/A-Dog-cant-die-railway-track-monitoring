#!/usr/bin/env python3
"""
Prompt A: ComBat Batch Correction + LOPO Validation
=====================================================
Implements empirical Bayes batch correction (Johnson, Li & Rabinovic 2007)
adapted for LOPO: fits ComBat on train passes only, applies to test pass.

Key difference from covariate residualization:
- ComBat models per-batch additive + multiplicative effects with EB shrinkage
- NO covariates needed — uses pass_id as batch label directly
- EB shrinkage pools information across training batches for stable estimates

Algorithm (per LOPO fold):
  1. Standardize within each train pass: Z = (Y - mean_pass) / std_pass
  2. EB: estimate posterior γ* (location) and δ* (scale) per pass per feature
  3. Adjust train: Y* = (Z - γ*)/δ* * σ_pooled + μ_pooled
  4. Test pass: standardize with own stats, rescale to pooled (no EB, γ*=0, δ*=1)
  5. Classifier on aligned features + LOPO evaluation
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────
ROOT = Path("d:/RAILWAY/workspace/region2")
EXP = ROOT / "experiments"
DATA = ROOT / "data_processed"

OUT_COMBAT = EXP / "results" / "combat"
OUT_PLOTS = EXP / "plots"
OUT_REPORTS = EXP / "reports"
OUT_LOG = EXP / "logs"
for d in [OUT_COMBAT, OUT_PLOTS, OUT_REPORTS, OUT_LOG]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
FAULTS = ["frog_replacement", "point_replacement"]
N_NEG_PER_POS = 3
BOOTSTRAP_N = 1000
RF_N_ESTIMATORS_CV = 200
RF_N_ESTIMATORS_FINAL = 500
RF_MAX_DEPTH_GRID = [12, None]
RF_MIN_SAMPLES_LEAF_GRID = [2, 4]
COMBAT_EPS = 1e-6
CV_INNER_FOLDS = 3

T0 = time.time()

log_path = OUT_LOG / "combat_run.log"
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'), logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("COMBAT")

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.metrics import average_precision_score
from scipy.stats import gamma as gamma_dist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════
# COMBAT IMPLEMENTATION
# ═══════════════════════════════════════════════════════

def combat_fit_transform(X_train, batch_ids_train, X_test=None, batch_ids_test=None,
                         parametric=True, eb=True):
    """
    Fit ComBat on train batches, transform train + optional test data.

    Parameters
    ----------
    X_train : (n_train, D) — training data
    batch_ids_train : (n_train,) — batch (pass) IDs for training
    X_test : (n_test, D) or None — test data
    batch_ids_test : (n_test,) — batch IDs for test
    parametric : bool — use parametric EB priors
    eb : bool — use empirical Bayes shrinkage

    Returns
    -------
    X_train_adj, X_test_adj, combat_params
    """
    D = X_train.shape[1]
    unique_batches_train = np.unique(batch_ids_train)
    B = len(unique_batches_train)

    # ── Step 1: Standardize within each batch ──
    batch_means = {}
    batch_stds = {}
    Z_train = np.zeros_like(X_train)

    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Xb = X_train[bm]
        mean_b = Xb.mean(axis=0)
        std_b = Xb.std(axis=0, ddof=1) + COMBAT_EPS
        batch_means[b] = mean_b
        batch_stds[b] = std_b
        Z_train[bm] = (Xb - mean_b) / std_b

    # ── Step 2: Empirical Bayes estimation ──
    # Pooled mean and std across all training data
    pooled_mean = X_train.mean(axis=0)
    pooled_std = X_train.std(axis=0, ddof=1) + COMBAT_EPS

    # γ_hat (location shift) per batch per feature: mean of standardized data
    gamma_hat = np.zeros((B, D))
    delta_hat2 = np.zeros((B, D))  # variance of standardized data (should be ~1)
    n_per_batch = np.zeros(B)

    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Zb = Z_train[bm]
        n_per_batch[bi] = len(Zb)
        gamma_hat[bi] = Zb.mean(axis=0)
        delta_hat2[bi] = Zb.var(axis=0, ddof=1) + COMBAT_EPS

    # EB shrinkage for gamma (additive batch effects)
    gamma_star = np.zeros_like(gamma_hat)
    delta_star2 = np.ones_like(delta_hat2)  # default: no adjustment

    if eb:
        for g in range(D):
            # ── Gamma (location) EB ──
            gamma_g = gamma_hat[:, g]  # B values
            # Method of moments for τ² (variance of batch location effects)
            var_gamma = np.var(gamma_g, ddof=1)
            mean_inv_n = np.mean(1.0 / n_per_batch)
            tau2 = max(0, var_gamma - mean_inv_n)

            if tau2 > COMBAT_EPS and B > 1:
                # Posterior variance for each batch
                post_var = 1.0 / (1.0 / tau2 + n_per_batch)
                # Shrink toward weighted mean
                weighted_mean = np.sum(n_per_batch * gamma_g) / np.sum(n_per_batch)
                shrinkage = tau2 / (tau2 + 1.0 / n_per_batch)
                gamma_star[:, g] = shrinkage * gamma_g + (1 - shrinkage) * weighted_mean
            else:
                gamma_star[:, g] = gamma_g  # no shrinkage

            # ── Delta (scale) EB ──
            delta_g2 = delta_hat2[:, g]  # B values, should be ~1
            if parametric and B > 1:
                # Fit gamma distribution to delta_hat2
                mean_delta2 = np.mean(delta_g2)
                var_delta2 = np.var(delta_g2, ddof=1)
                if var_delta2 > COMBAT_EPS and mean_delta2 > COMBAT_EPS:
                    # Gamma parameters
                    shape_delta = mean_delta2**2 / var_delta2
                    scale_delta = var_delta2 / mean_delta2
                    # Posterior: combine prior with observed
                    for bi in range(B):
                        n_b = int(n_per_batch[bi])
                        # Posterior shape = prior_shape + n_b/2
                        post_shape = shape_delta + 0.5 * n_b
                        # Posterior scale
                        post_scale = 1.0 / (1.0/scale_delta + 0.5 * n_b * delta_g2[bi])
                        delta_star2[bi, g] = post_shape * post_scale
                else:
                    delta_star2[:, g] = 1.0
            else:
                # Non-parametric: shrink toward 1
                shrinkage_scale = 0.5
                delta_star2[:, g] = shrinkage_scale * delta_g2 + (1 - shrinkage_scale) * 1.0

    # ── Step 3: Adjust training data ──
    X_train_adj = np.zeros_like(X_train)
    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Zb = Z_train[bm]
        # Apply batch adjustment
        Z_adj = (Zb - gamma_star[bi]) / np.sqrt(delta_star2[bi])
        X_train_adj[bm] = Z_adj * pooled_std + pooled_mean

    # ── Step 4: Transform test data (if provided) ──
    combat_params = {
        'pooled_mean': pooled_mean,
        'pooled_std': pooled_std,
        'batch_means': {str(b): batch_means[b].tolist() for b in unique_batches_train},
        'batch_stds': {str(b): batch_stds[b].tolist() for b in unique_batches_train},
        'gamma_star_mean': gamma_star.mean(axis=0).tolist(),
        'delta_star2_mean': delta_star2.mean(axis=0).tolist(),
        'train_batches': [str(b) for b in unique_batches_train],
        'n_train_features': D,
    }

    X_test_adj = None
    if X_test is not None:
        X_test_adj = np.zeros_like(X_test)
        for b in np.unique(batch_ids_test):
            bm = batch_ids_test == b
            Xb = X_test[bm]
            # Standardize using test batch's own statistics
            mean_b = Xb.mean(axis=0)
            std_b = Xb.std(axis=0, ddof=1) + COMBAT_EPS
            Zb = (Xb - mean_b) / std_b
            # No EB adjustment for unknown batch: γ*=0, δ*=1
            # Just rescale to pooled statistics
            X_test_adj[bm] = Zb * pooled_std + pooled_mean

    return X_train_adj, X_test_adj, combat_params


# ═══════════════════════════════════════════════════════
# DATA LOADING (reuse from Exp A/B1)
# ═══════════════════════════════════════════════════════
log.info("=" * 60)
log.info("PROMPT A: ComBat + LOPO — %s", datetime.now().isoformat())

X_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)
df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
df_manifest = pd.read_csv(DATA / "manifest_windows_new40.csv")
df_manifest_250 = df_manifest[df_manifest['window_size'] == 250].copy()
df_manifest_250['center_rounded'] = df_manifest_250['center_pos'].round(3)
df_pq['center_rounded'] = df_pq['center_pos'].round(3)
df_pq = df_pq.merge(df_manifest_250[['pass_id', 'center_rounded', 'gps_points_in_window']],
                     on=['pass_id', 'center_rounded'], how='left')
df_pq['gps_points_in_window'] = df_pq['gps_points_in_window'].fillna(0)
df_labels = pd.read_csv(EXP / "data/labels_strict90.csv")
df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)
df_pq = df_pq.merge(df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
                     on=['pass_id', 'center_rounded'], how='left')
df_pq['label'] = df_pq['label'].fillna(0).astype(int)
df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')
log.info("Data loaded: %d windows, %d passes", len(df_pq), df_pq['pass_id'].nunique())


def inner_cv_rf(X_tr, y_tr, pass_tr):
    """GroupKFold inner CV for RF hyperparams."""
    n_splits = min(CV_INNER_FOLDS, len(np.unique(pass_tr)))
    if n_splits < 2:
        return {'max_depth': 12, 'min_samples_leaf': 2}
    gkf = GroupKFold(n_splits=n_splits)
    best_score = -np.inf
    best_params = {'max_depth': 12, 'min_samples_leaf': 2}
    for params in ParameterGrid({'max_depth': RF_MAX_DEPTH_GRID, 'min_samples_leaf': RF_MIN_SAMPLES_LEAF_GRID}):
        scores = []
        for ti, vi in gkf.split(X_tr, y_tr, groups=pass_tr):
            if len(np.unique(y_tr[ti])) < 2 or len(np.unique(y_tr[vi])) < 2:
                continue
            rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS_CV, class_weight='balanced_subsample',
                                        random_state=RANDOM_SEED, n_jobs=-1, **params)
            rf.fit(X_tr[ti], y_tr[ti])
            if len(rf.classes_) < 2: continue
            scores.append(average_precision_score(y_tr[vi], rf.predict_proba(X_tr[vi])[:, 1]))
        if scores and np.mean(scores) > best_score:
            best_score = np.mean(scores)
            best_params = params
    return best_params


# ═══════════════════════════════════════════════════════
# MAIN LOPO LOOP
# ═══════════════════════════════════════════════════════
all_results = {}

for fault_type in FAULTS:
    log.info("=" * 50)
    log.info(f"FAULT: {fault_type}")

    pos_mask = (df_pq['maintenance_type'] == fault_type).values
    neg_mask = (df_pq['maintenance_type'] == 'none').values
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    n_neg = min(len(pos_idx) * N_NEG_PER_POS, len(neg_idx))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    all_idx = np.concatenate([pos_idx, neg_sampled])

    X = X_all[all_idx]
    y = np.array([1]*len(pos_idx) + [0]*n_neg)
    meta = df_pq.iloc[all_idx][['window_id', 'pass_id']].copy()
    pass_ids = meta['pass_id'].values
    unique_passes = sorted(np.unique(pass_ids))
    pos_passes = sorted(meta[y == 1]['pass_id'].unique())

    log.info(f"  {len(X)} windows ({int(y.sum())} pos), {len(unique_passes)} passes, pos passes: {pos_passes}")

    baseline_folds = []
    combat_folds = []
    all_combat_params = []

    for test_pass in unique_passes:
        test_mask = pass_ids == test_pass
        train_mask = ~test_mask
        X_tr, y_tr = X[train_mask].copy(), y[train_mask].copy()
        X_te, y_te = X[test_mask].copy(), y[test_mask].copy()
        pass_tr = pass_ids[train_mask]
        pass_te = pass_ids[test_mask]
        n_pos_test = int(y_te.sum())

        t0_fold = time.time()

        # ── BASELINE ──
        # Per-pass centering (train only)
        for pid in np.unique(pass_tr):
            pm = pass_tr == pid
            if pm.sum() > 1: X_tr[pm] -= X_tr[pm].mean(axis=0, keepdims=True)
        for pid in np.unique(pass_te):
            pm_tr = pass_tr == pid; pm_te = pass_te == pid
            if pm_tr.sum() > 0:
                X_te[pm_te] -= X_tr[pm_tr].mean(axis=0)
            elif pm_te.sum() > 1:
                X_te[pm_te] -= X_te[pm_te].mean(axis=0, keepdims=True)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        base_rf_metrics = None
        if n_pos_test > 0 and len(np.unique(y_te)) > 1:
            params_rf = inner_cv_rf(X_tr_s, y_tr, pass_tr)
            rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS_FINAL, class_weight='balanced_subsample',
                                        random_state=RANDOM_SEED, n_jobs=-1, **params_rf)
            rf.fit(X_tr_s, y_tr)
            y_prob = rf.predict_proba(X_te_s)[:, 1]
            base_rf_metrics = {
                'pr_auc': float(average_precision_score(y_te, y_prob)),
                'n_pos_test': n_pos_test,
            }

        baseline_folds.append({'test_pass': test_pass, 'RF': base_rf_metrics})

        if base_rf_metrics:
            log.info(f"  [{test_pass}] Baseline RF: PR-AUC={base_rf_metrics['pr_auc']:.4f} (pos_test={n_pos_test})")
        else:
            log.info(f"  [{test_pass}] Baseline: inconclusive (pos_test={n_pos_test})")

        # ── COMBAT ──
        # Use fresh copies for ComBat
        X_tr_c = X[train_mask].copy()
        X_te_c = X[test_mask].copy()

        X_tr_adj, X_te_adj, cbt_params = combat_fit_transform(
            X_tr_c, pass_tr, X_te_c, pass_te, parametric=True, eb=True
        )

        all_combat_params.append({
            'test_pass': test_pass,
            'n_train_passes': len(cbt_params['train_batches']),
            'train_passes': cbt_params['train_batches'],
        })

        # Scale aligned features (train only)
        scaler_c = StandardScaler()
        X_tr_as = scaler_c.fit_transform(X_tr_adj)
        X_te_as = scaler_c.transform(X_te_adj)

        cbt_rf_metrics = None
        if n_pos_test > 0 and len(np.unique(y_te)) > 1:
            params_cbt = inner_cv_rf(X_tr_as, y_tr, pass_tr)
            rf_c = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS_FINAL, class_weight='balanced_subsample',
                                          random_state=RANDOM_SEED, n_jobs=-1, **params_cbt)
            rf_c.fit(X_tr_as, y_tr)
            y_prob_c = rf_c.predict_proba(X_te_as)[:, 1]
            cbt_rf_metrics = {
                'pr_auc': float(average_precision_score(y_te, y_prob_c)),
                'n_pos_test': n_pos_test,
            }

        combat_folds.append({'test_pass': test_pass, 'RF': cbt_rf_metrics})

        if cbt_rf_metrics:
            log.info(f"  [{test_pass}] ComBat RF:    PR-AUC={cbt_rf_metrics['pr_auc']:.4f} (pos_test={n_pos_test})")
        else:
            log.info(f"  [{test_pass}] ComBat:    inconclusive")

        log.info(f"    Fold time: {time.time()-t0_fold:.1f}s")

    # ── Aggregate ──
    base_vals = [f['RF']['pr_auc'] for f in baseline_folds if f['RF'] is not None]
    cbt_vals = [f['RF']['pr_auc'] for f in combat_folds if f['RF'] is not None]

    base_map = {f['test_pass']: f for f in baseline_folds if f['RF'] is not None}
    cbt_map = {f['test_pass']: f for f in combat_folds if f['RF'] is not None}
    common = sorted(set(base_map) & set(cbt_map))
    paired = [(base_map[p]['RF']['pr_auc'], cbt_map[p]['RF']['pr_auc']) for p in common]

    # Paired bootstrap
    if len(paired) >= 2:
        diffs = np.array([c - b for b, c in paired])
        boot_rng = np.random.RandomState(RANDOM_SEED)
        boot_means = np.array([np.mean(diffs[boot_rng.choice(len(diffs), len(diffs), replace=True)])
                               for _ in range(BOOTSTRAP_N)])
        bt_result = {
            'mean_diff': float(np.mean(diffs)),
            'ci_lower': float(np.percentile(boot_means, 2.5)),
            'ci_upper': float(np.percentile(boot_means, 97.5)),
            'p_value': float(min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)) * 2),
            'n_pairs': len(paired),
        }
    else:
        bt_result = {'mean_diff': None, 'p_value': None, 'n_pairs': len(paired)}

    # Save ComBat params for first fold (representative)
    with open(OUT_COMBAT / f"combat_params_{fault_type}.json", 'w') as f:
        json.dump(all_combat_params[0] if all_combat_params else {}, f, indent=2, default=str)

    result = {
        'fault_type': fault_type,
        'baseline': {
            'pr_auc_mean': float(np.mean(base_vals)) if base_vals else None,
            'pr_auc_std': float(np.std(base_vals)) if base_vals else None,
            'pr_auc_values': base_vals,
            'n_folds': len(base_vals),
        },
        'combat': {
            'pr_auc_mean': float(np.mean(cbt_vals)) if cbt_vals else None,
            'pr_auc_std': float(np.std(cbt_vals)) if cbt_vals else None,
            'pr_auc_values': cbt_vals,
            'n_folds': len(cbt_vals),
        },
        'paired_bootstrap': bt_result,
        'per_pass_baseline': baseline_folds,
        'per_pass_combat': combat_folds,
    }

    with open(OUT_COMBAT / f"LOPO_{fault_type}_combat.json", 'w') as f:
        json.dump(result, f, indent=2, default=str)

    log.info(f"  Baseline:   PR-AUC = {result['baseline']['pr_auc_mean']:.4f} +/- {result['baseline']['pr_auc_std']:.4f}")
    log.info(f"  ComBat:     PR-AUC = {result['combat']['pr_auc_mean']:.4f} +/- {result['combat']['pr_auc_std']:.4f}")
    if bt_result['mean_diff'] is not None:
        effective = bt_result['mean_diff'] >= 0.05 and bt_result['p_value'] < 0.05
        log.info(f"  Bootstrap:  diff={bt_result['mean_diff']:+.4f}, p={bt_result['p_value']:.4f}, effective={effective}")
    log.info(f"  Saved: {OUT_COMBAT / f'LOPO_{fault_type}_combat.json'}")

    all_results[fault_type] = result

# ═══════════════════════════════════════════════════════
# BOXPLOT + MANIFEST
# ═══════════════════════════════════════════════════════
fig, axes = plt.subplots(1, len(FAULTS), figsize=(6 * len(FAULTS), 5))
if len(FAULTS) == 1: axes = [axes]

for idx, ft in enumerate(FAULTS):
    ax = axes[idx]
    res = all_results[ft]
    data = {}
    for label, source in [('Baseline', res['per_pass_baseline']),
                           ('ComBat', res['per_pass_combat'])]:
        vals = [f['RF']['pr_auc'] for f in source if f['RF'] is not None]
        if vals: data[label] = vals
    if data:
        bp = ax.boxplot(data.values(), patch_artist=True, widths=0.5)
        for patch, c in zip(bp['boxes'], ['#d62728', '#1f77b4']):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_xticklabels(data.keys())
        ax.set_ylabel('PR-AUC'); ax.set_title(ft)
        bt = res.get('paired_bootstrap', {})
        if bt.get('p_value') is not None:
            ax.annotate(f"p={bt['p_value']:.3f}\ndiff={bt.get('mean_diff',0):+.3f}",
                        xy=(0.5, 0.95), xycoords='axes fraction', ha='center', va='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

fig.suptitle('LOPO PR-AUC: Baseline vs ComBat', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(OUT_PLOTS / "combat_pr_boxplot.png", dpi=150)
plt.close(fig)

elapsed = time.time() - T0
manifest = {
    'experiment': 'PromptA_ComBat_LOPO',
    'generated': datetime.now().isoformat(),
    'parameters': {
        'combat_parametric': True, 'combat_eb': True, 'combat_eps': COMBAT_EPS,
        'rf_n_estimators_cv': RF_N_ESTIMATORS_CV, 'rf_n_estimators_final': RF_N_ESTIMATORS_FINAL,
        'rf_max_depth_grid': RF_MAX_DEPTH_GRID, 'rf_min_samples_leaf_grid': RF_MIN_SAMPLES_LEAF_GRID,
        'random_seed': RANDOM_SEED, 'bootstrap_n': BOOTSTRAP_N,
    },
    'verdict': {ft: {
        'effective': (all_results[ft]['paired_bootstrap'].get('mean_diff', -99) or -99) >= 0.05
                      and (all_results[ft]['paired_bootstrap'].get('p_value', 1) or 1) < 0.05,
        'mean_diff': all_results[ft]['paired_bootstrap'].get('mean_diff'),
        'p_value': all_results[ft]['paired_bootstrap'].get('p_value'),
    } for ft in FAULTS},
    'runtime_seconds': float(elapsed),
}
with open(OUT_REPORTS / "combat_manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2, default=str)

log.info("=" * 50)
for ft in FAULTS:
    v = manifest['verdict'][ft]
    log.info(f"  {ft}: effective={v['effective']}, diff={v['mean_diff']:+.4f}, p={v['p_value']:.4f}")
log.info(f"Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
log.info(f"Log: {log_path}")
