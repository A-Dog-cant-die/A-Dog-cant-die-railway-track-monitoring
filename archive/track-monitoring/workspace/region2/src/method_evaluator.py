#!/usr/bin/env python3
"""
Unified Method Evaluator — LOPO + Paired Bootstrap + Pass Leakage Check
=======================================================================
Protocol-standardized evaluation pipeline for per-fault binary classifiers.

Usage:
    from method_evaluator import LOPOEvaluator, MethodSpec, compare_methods

    eval = LOPOEvaluator(output_root=..., quick_mode=True)
    eval.load_data()  # loads features + labels + metadata

    spec_baseline = MethodSpec(name="RF-240d", feature_type="sum240", use_combat=False)
    spec_combat   = MethodSpec(name="RF-600d+ComBat", feature_type="seq600", use_combat=True)

    result_bl = eval.evaluate(spec_baseline, fault_type="frog_replacement")
    result_cb = eval.evaluate(spec_combat, fault_type="frog_replacement")

    comparison = compare_methods(result_bl, result_cb, eval.config)
    eval.save_comparison(comparison, "frog_replacement")

Design principles:
- STRICT LOPO isolation: NO test-pass data in any fit/transform/scale/ComBat
- All random states derived from fold_seed = 1000 + fold_index
- Standardized JSON output → directly pasteable into paper tables
- Every run produces a self-checking manifest with assertions
"""

import json, logging, sys, os, warnings, time, gc
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple, Literal
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

@dataclass
class EvalConfig:
    """All hyperparameters in one place — single source of truth."""
    # Paths
    data_root: str = "d:/RAILWAY/workspace/region2/data_processed"
    output_root: str = "c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect"

    # Data
    benchmark: str = "new40"          # "new40" or "original"
    window_size: int = 250
    label_set: str = "strict60"       # "strict60" or "strict90"

    # Fault types to evaluate
    faults: List[str] = field(default_factory=lambda: ["frog_replacement", "point_replacement"])
    fault_mapping: Dict[str, List[str]] = field(default_factory=lambda: {
        "point_replacement": ["stock_point_replacement", "point_stock_rail_replacement"],
    })

    # Sampling
    n_neg_per_pos: int = 3
    random_seed: int = 42

    # ComBat
    combat_parametric: bool = True
    combat_eb: bool = True
    combat_eps: float = 1e-6

    # Inner CV
    cv_inner_folds: int = 3
    rf_n_estimators_cv: int = 200
    rf_n_estimators_final: int = 500
    rf_max_depth_grid: List = field(default_factory=lambda: [12, 20, None])
    rf_min_samples_leaf_grid: List = field(default_factory=lambda: [1, 2, 4])
    rf_n_iter_search: int = 12

    # Bootstrap
    bootstrap_n: int = 1000

    # Mode
    quick_mode: bool = False

    def __post_init__(self):
        if self.quick_mode:
            self.bootstrap_n = 200
            self.rf_n_estimators_cv = 100
            self.rf_n_iter_search = 6


# ═══════════════════════════════════════════════════════════════
# METHOD SPECIFICATION
# ═══════════════════════════════════════════════════════════════

@dataclass
class MethodSpec:
    """Defines one method/arm in an experiment.

    name:         Human-readable label (e.g. "RF-240d", "RF-600d+ComBat")
    feature_type: "sum240" or "seq600"
    use_combat:   Whether to apply ComBat batch correction
    preprocessor: Optional callable(X_train, groups_train, X_test, groups_test) -> (X_train', X_test')
                  If provided, overrides use_combat. Signature must match combat_fit_transform.
    model_class:  sklearn-style classifier class (default: RandomForestClassifier)
    model_kwargs: Fixed kwargs passed to model_class __init__
    param_grid:   Dict for ParameterSampler inner CV search
    """
    name: str
    feature_type: Literal["sum240", "seq600"] = "seq600"
    use_combat: bool = False
    preprocessor: Optional[callable] = None
    model_class: type = None  # set default after sklearn import
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    param_grid: Dict[str, List[Any]] = field(default_factory=dict)

    def __post_init__(self):
        if self.model_class is None:
            from sklearn.ensemble import RandomForestClassifier
            self.model_class = RandomForestClassifier
        if not self.model_kwargs:
            self.model_kwargs = {
                'class_weight': 'balanced_subsample',
                'n_jobs': -1,
            }
        if not self.param_grid:
            self.param_grid = {
                'max_depth': [12, 20, None],
                'min_samples_leaf': [1, 2, 4],
            }


# ═══════════════════════════════════════════════════════════════
# COMBAT IMPLEMENTATION
# ═══════════════════════════════════════════════════════════════

def combat_fit_transform(X_train, batch_ids_train, X_test=None, batch_ids_test=None,
                         parametric=True, eb=True, eps=1e-6):
    """Fit ComBat on train batches, transform train + optional test.

    Train batches get EB-adjusted location/scale correction.
    Test batches: standardize with own stats, rescale to pooled (γ*=0, δ*=1).

    Returns: X_train_adj, X_test_adj, combat_params_dict
    """
    D = X_train.shape[1]
    unique_batches_train = np.unique(batch_ids_train)
    B = len(unique_batches_train)

    if B < 2:
        pooled_mean = X_train.mean(axis=0)
        pooled_std = X_train.std(axis=0, ddof=1) + eps
        X_tr = (X_train - pooled_mean) / pooled_std * pooled_std + pooled_mean
        X_te = None
        if X_test is not None:
            X_te = (X_test - pooled_mean) / pooled_std * pooled_std + pooled_mean
        return X_tr, X_te, {'n_batches': 1, 'warning': 'insufficient batches'}

    # Step 1: Standardize within each batch
    batch_means, batch_stds = {}, {}
    Z_train = np.zeros_like(X_train)
    for b in unique_batches_train:
        bm = batch_ids_train == b
        Xb = X_train[bm]
        batch_means[str(b)] = Xb.mean(axis=0)
        batch_stds[str(b)] = Xb.std(axis=0, ddof=1) + eps
        Z_train[bm] = (Xb - batch_means[str(b)]) / batch_stds[str(b)]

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
            # Gamma (location) EB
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

            # Delta (scale) EB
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
                delta_star2[:, g] = 0.5 * delta_g2 + 0.5

    # Step 4: Adjust training data
    X_train_adj = np.zeros_like(X_train)
    for bi, b in enumerate(unique_batches_train):
        bm = batch_ids_train == b
        Zb = Z_train[bm]
        Z_adj = (Zb - gamma_star[bi]) / np.sqrt(np.maximum(delta_star2[bi], eps))
        X_train_adj[bm] = Z_adj * pooled_std + pooled_mean

    # Step 5: Transform test data (γ*=0, δ*=1)
    combat_params = {
        'pooled_mean': pooled_mean.tolist(),
        'pooled_std': pooled_std.tolist(),
        'train_batches': [str(b) for b in unique_batches_train],
        'n_train_batches': B, 'n_features': D,
    }
    X_test_adj = None
    if X_test is not None:
        X_test_adj = np.zeros_like(X_test)
        for b in np.unique(batch_ids_test):
            bm = batch_ids_test == b
            Xb = X_test[bm]
            mean_b = Xb.mean(axis=0)
            std_b = Xb.std(axis=0, ddof=1) + eps
            X_test_adj[bm] = (Xb - mean_b) / std_b * pooled_std + pooled_mean

    return X_train_adj, X_test_adj, combat_params


# ═══════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def compute_eta2(X, groups):
    """Per-feature ANOVA Eta² = SS_between / SS_total."""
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


def compute_pass_prediction_accuracy(X, pass_ids, seed=42):
    """5-fold CV accuracy of predicting pass_id from features."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score

    le = LabelEncoder()
    y = le.fit_transform(pass_ids)
    try:
        skf = StratifiedKFold(n_splits=min(5, len(np.unique(y))), shuffle=True, random_state=seed)
        accs = []
        for ti, vi in skf.split(X, y):
            rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
            rf.fit(X[ti], y[ti])
            accs.append(accuracy_score(y[vi], rf.predict(X[vi])))
        return float(np.mean(accs)), float(np.std(accs))
    except ValueError:
        return None, None


def paired_bootstrap(diffs, n_boot=1000, seed=42):
    """Paired bootstrap on per-fold differences.

    Args:
        diffs: array of per-fold Δ = method_A - method_B
    Returns:
        dict with mean_diff, ci_lower, ci_upper, p_value (two-sided), n_pairs
    """
    if len(diffs) < 2:
        return {'mean_diff': float(np.mean(diffs)) if len(diffs) else None,
                'ci_lower': None, 'ci_upper': None,
                'p_value': None, 'n_pairs': len(diffs),
                'warning': 'insufficient pairs (<2)'}

    boot_rng = np.random.RandomState(seed)
    boot_means = np.array([
        np.mean(diffs[boot_rng.choice(len(diffs), len(diffs), replace=True)])
        for _ in range(n_boot)
    ])
    p_value = min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)) * 2
    return {
        'mean_diff': float(np.mean(diffs)),
        'ci_lower': float(np.percentile(boot_means, 2.5)),
        'ci_upper': float(np.percentile(boot_means, 97.5)),
        'p_value': float(p_value),
        'n_pairs': len(diffs),
        'effective': float(np.mean(diffs)) >= 0.05 and float(p_value) < 0.05,
    }


def per_pass_center(X, pass_ids, n_blocks=10, block_size=60):
    """Center each pass's features to zero mean.

    For seq600: reshapes to (N, n_blocks, block_size), centers, flattens back.
    For sum240: centers directly on flat features.
    """
    if n_blocks > 1:
        X_blocks = X.reshape(len(X), n_blocks, block_size).copy()
        for pid in np.unique(pass_ids):
            pm = (pass_ids == pid)
            if pm.sum() > 1:
                X_blocks[pm] -= X_blocks[pm].mean(axis=0, keepdims=True)
        return X_blocks.reshape(len(X_blocks), -1), X_blocks
    else:
        X_out = X.copy()
        for pid in np.unique(pass_ids):
            pm = (pass_ids == pid)
            if pm.sum() > 1:
                X_out[pm] -= X_out[pm].mean(axis=0, keepdims=True)
        return X_out, None


# ═══════════════════════════════════════════════════════════════
# MAIN EVALUATOR CLASS
# ═══════════════════════════════════════════════════════════════

class LOPOEvaluator:
    """Unified LOPO evaluation engine.

    Usage:
        config = EvalConfig(output_root="...", quick_mode=True)
        eval = LOPOEvaluator(config)
        eval.setup_logging()
        eval.load_data()

        spec = MethodSpec(name="RF-600d+ComBat", feature_type="seq600", use_combat=True)
        result = eval.evaluate(spec, fault_type="frog_replacement")
    """

    def __init__(self, config: EvalConfig):
        self.cfg = config
        self.log = None

        # Will be populated by load_data()
        self.X_seq_all = None     # (N, 600) float64
        self.X_sum_all = None     # (N, 240) float64
        self.df_meta = None       # DataFrame with pass_id, center_pos, maintenance_type, label
        self.all_pass_ids = None  # np.array of pass_id strings

        # Output directories
        self.out_results = Path(config.output_root) / "results" / "method_eval"
        self.out_plots = Path(config.output_root) / "plots"
        self.out_logs = Path(config.output_root) / "logs"
        self.out_reports = Path(config.output_root) / "reports"
        for d in [self.out_results, self.out_plots, self.out_logs, self.out_reports]:
            d.mkdir(parents=True, exist_ok=True)

    # ── Logging ──
    def setup_logging(self, name="METHOD_EVAL"):
        log_path = self.out_logs / "method_eval.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_path, mode='w', encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.log = logging.getLogger(name)
        self.log.info("=" * 70)
        self.log.info("METHOD EVALUATOR — Unified LOPO Pipeline")
        self.log.info("Quick mode: %s | Bootstrap: %d | RF search: %d",
                      self.cfg.quick_mode, self.cfg.bootstrap_n, self.cfg.rf_n_iter_search)
        return self

    # ── Data Loading ──
    def load_data(self) -> "LOPOEvaluator":
        """Load features, labels, and metadata. Auto-detects benchmark version."""
        data = Path(self.cfg.data_root)

        # Determine feature directory
        if self.cfg.benchmark == "new40":
            feat_dir = data / "features_new_benchmark_40" / "windows" / str(self.cfg.window_size)
        else:
            feat_dir = data / "features_new_benchmark" / "windows" / str(self.cfg.window_size)

        # Load features
        self.X_seq_all = np.load(feat_dir / "feature_vectors_seq.npz")['vectors'].astype(np.float64)
        self.X_sum_all = np.load(feat_dir / "feature_vectors_summary.npz")['vectors'].astype(np.float64)

        # Load metadata
        df_pq = pd.read_parquet(feat_dir / f"features_windows_{self.cfg.window_size}.parquet")

        # Load and merge labels
        df_labels = pd.read_csv(data / f"labels_{self.cfg.label_set}.csv")
        df_lbl_ws = df_labels[df_labels['window_size'] == self.cfg.window_size].copy()
        df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
        df_pq['center_rounded'] = df_pq['center_pos'].round(3)
        df_pq = df_pq.merge(
            df_lbl_ws[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
            on=['pass_id', 'center_rounded'], how='left'
        )
        df_pq['label'] = df_pq['label'].fillna(0).astype(int)
        df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')
        self.df_meta = df_pq
        self.all_pass_ids = df_pq['pass_id'].values

        assert len(self.X_seq_all) == len(self.df_meta), \
            f"Feature/metadata mismatch: {len(self.X_seq_all)} != {len(self.df_meta)}"

        if self.log:
            self.log.info("Loaded: %d windows, %d passes | seq=%s sum=%s",
                          len(self.df_meta), self.df_meta['pass_id'].nunique(),
                          self.X_seq_all.shape, self.X_sum_all.shape)
            self.log.info("Positive windows: %d", int(self.df_meta['label'].sum()))
            for mt in sorted(self.df_meta['maintenance_type'].dropna().unique()):
                if mt == 'none': continue
                n = (self.df_meta['maintenance_type'] == mt).sum()
                self.log.info("  %s: %d windows", mt, n)
        return self

    # ── Feature Extraction for a Fault Subset ──
    def _build_dataset(self, fault_type: str) -> Dict[str, Any]:
        """Build X, y, metadata for one fault type.

        Returns dict with keys: X_raw_flat, X_flat, y, meta, pass_ids, n_pos, n_neg, all_idx
        """
        # Determine positive mask
        if fault_type in self.cfg.fault_mapping:
            pos_mask = self.df_meta['maintenance_type'].isin(
                self.cfg.fault_mapping[fault_type]).values
        else:
            pos_mask = (self.df_meta['maintenance_type'] == fault_type).values

        neg_mask = (self.df_meta['maintenance_type'] == 'none').values
        pos_idx = np.where(pos_mask)[0]
        neg_idx = np.where(neg_mask)[0]

        n_pos = len(pos_idx)
        n_neg = min(n_pos * self.cfg.n_neg_per_pos, len(neg_idx))
        rng = np.random.RandomState(self.cfg.random_seed)
        neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
        all_idx = np.concatenate([pos_idx, neg_sampled])

        meta_sub = self.df_meta.iloc[all_idx][['window_id', 'pass_id', 'center_pos']].copy()
        y_sub = np.array([1] * n_pos + [0] * n_neg, dtype=int)

        return {
            'n_pos': n_pos, 'n_neg': n_neg, 'all_idx': all_idx,
            'meta': meta_sub, 'y': y_sub,
            'pass_ids': meta_sub['pass_id'].values,
        }

    def _get_features(self, all_idx, feature_type, pass_ids) -> Dict[str, Any]:
        """Extract and preprocess features for a given type.

        Returns:
            X_raw_flat: raw (uncentered) features for Eta² computation
            X_flat: per-pass centered features ready for modeling
            n_blocks, block_size: for reshape during ComBat
        """
        if feature_type == 'seq600':
            X_raw = self.X_seq_all[all_idx].copy()
            n_blocks, block_size = 10, 60
            X_blocks = X_raw.reshape(len(X_raw), n_blocks, block_size)
            X_raw_flat = X_blocks.reshape(len(X_blocks), -1)
            # Per-pass center
            X_blocks_ctr = X_blocks.copy()
            for pid in np.unique(pass_ids):
                pm = (pass_ids == pid)
                if pm.sum() > 1:
                    X_blocks_ctr[pm] -= X_blocks_ctr[pm].mean(axis=0, keepdims=True)
            X_flat = X_blocks_ctr.reshape(len(X_blocks_ctr), -1)
        else:  # sum240
            X_raw = self.X_sum_all[all_idx].copy()
            X_raw_flat = X_raw.copy()
            X_flat = X_raw.copy()
            n_blocks, block_size = 1, X_raw.shape[1]
            for pid in np.unique(pass_ids):
                pm = (pass_ids == pid)
                if pm.sum() > 1:
                    X_flat[pm] -= X_flat[pm].mean(axis=0, keepdims=True)
        return {
            'X_raw_flat': X_raw_flat,
            'X_flat': X_flat,
            'n_blocks': n_blocks,
            'block_size': block_size,
        }

    # ── Single Fold Execution ──
    def _run_one_fold(self, X_tr_raw, y_tr, pass_tr, X_te_raw, y_te, pass_te,
                      fold_idx, test_pass, method: MethodSpec,
                      X_raw_flat_train=None, meta_test=None) -> Dict:
        """Execute one LOPO fold: preprocessor → scaler → inner CV → final fit → metrics."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import GroupKFold, ParameterSampler
        from sklearn.metrics import average_precision_score, precision_recall_curve

        fold_seed = 1000 + fold_idx
        fold_info = {
            'test_pass': test_pass, 'fold_index': fold_idx,
            'n_train': len(X_tr_raw), 'n_test': len(X_te_raw),
            'n_pos_train': int(y_tr.sum()), 'n_pos_test': int(y_te.sum()),
            'train_passes': sorted(np.unique(pass_tr).tolist()),
            'test_has_positives': int(y_te.sum()) > 0 and len(np.unique(y_te)) > 1,
        }

        if not fold_info['test_has_positives']:
            fold_info['status'] = 'inconclusive'
            return fold_info

        # ── Preprocessor (ComBat or identity) ──
        eta2_pre, eta2_post = None, None
        if method.use_combat:
            X_tr_adj, X_te_adj, cbt_params = combat_fit_transform(
                X_tr_raw, pass_tr, X_te_raw, pass_te,
                parametric=self.cfg.combat_parametric,
                eb=self.cfg.combat_eb, eps=self.cfg.combat_eps
            )
            if X_raw_flat_train is not None:
                eta2_pre = compute_eta2(X_raw_flat_train, pass_tr)
                eta2_post = compute_eta2(X_tr_adj, pass_tr)
            fold_info['combat'] = {
                'n_train_batches': cbt_params['n_train_batches'],
            }
        elif method.preprocessor is not None:
            X_tr_adj, X_te_adj = method.preprocessor(
                X_tr_raw, pass_tr, X_te_raw, pass_te)
        else:
            X_tr_adj, X_te_adj = X_tr_raw, X_te_raw

        # ── StandardScaler ──
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_adj)
        X_te_s = scaler.transform(X_te_adj)

        # ── Inner CV: GroupKFold + ParameterSampler ──
        n_splits = min(self.cfg.cv_inner_folds, len(np.unique(pass_tr)))
        best_params = {'max_depth': 12, 'min_samples_leaf': 2}
        best_score = -np.inf

        if n_splits >= 2:
            n_iter = min(self.cfg.rf_n_iter_search,
                        len(list(ParameterSampler(method.param_grid, n_iter=1000))))
            gkf = GroupKFold(n_splits=n_splits)

            for params in ParameterSampler(method.param_grid, n_iter=n_iter,
                                           random_state=fold_seed):
                scores = []
                for ti, vi in gkf.split(X_tr_s, y_tr, groups=pass_tr):
                    if len(np.unique(y_tr[ti])) < 2 or len(np.unique(y_tr[vi])) < 2:
                        continue
                    model_kwargs = {**method.model_kwargs, **params,
                                    'n_estimators': self.cfg.rf_n_estimators_cv,
                                    'random_state': fold_seed}
                    rf = method.model_class(**model_kwargs)
                    rf.fit(X_tr_s[ti], y_tr[ti])
                    if len(rf.classes_) < 2:
                        continue
                    scores.append(average_precision_score(
                        y_tr[vi], rf.predict_proba(X_tr_s[vi])[:, 1]))
                if scores and np.mean(scores) > best_score:
                    best_score = np.mean(scores)
                    best_params = params

        # ── Final Model ──
        model_kwargs = {**method.model_kwargs, **best_params,
                        'n_estimators': self.cfg.rf_n_estimators_final,
                        'random_state': fold_seed}
        rf_final = method.model_class(**model_kwargs)
        rf_final.fit(X_tr_s, y_tr)
        y_prob = rf_final.predict_proba(X_te_s)[:, 1]
        y_pred = rf_final.predict(X_te_s)

        pr_auc = float(average_precision_score(y_te, y_prob))
        prec, rec, thr = precision_recall_curve(y_te, y_prob)
        precision_at_recall08 = float(np.max(prec[rec >= 0.8])) if np.any(rec >= 0.8) else 0.0

        fold_info.update({
            'status': 'evaluated',
            'best_params': {k: (str(v) if v is None else v) for k, v in best_params.items()},
            'best_cv_score': float(best_score) if n_splits >= 2 else None,
            'pr_auc': pr_auc,
            'precision_at_recall0.8': precision_at_recall08,
            'n_pos_correct': int(np.sum((y_pred == 1) & (y_te == 1))),
            'n_pos_missed': int(np.sum((y_pred == 0) & (y_te == 1))),
            # Store predictions for saving (popped by caller)
            '_pred_window_ids': meta_test['window_id'].values.tolist() if meta_test is not None else [],
            '_pred_true_labels': y_te.astype(int).tolist(),
            '_pred_probs': y_prob.tolist(),
        })
        if eta2_pre is not None:
            fold_info['eta2_pre_mean'] = float(np.nanmean(eta2_pre))
            fold_info['eta2_post_mean'] = float(np.nanmean(eta2_post))
        return fold_info

    # ── Full Method Evaluation ──
    def evaluate(self, method: MethodSpec, fault_type: str) -> Dict[str, Any]:
        """Run full LOPO evaluation for one method on one fault type.

        Returns standardized result dict.
        """
        t0 = time.time()
        label = f"{method.name} | {fault_type}"
        if self.log:
            self.log.info("=" * 60)
            self.log.info("EVALUATE: %s", label)

        # Build dataset
        ds = self._build_dataset(fault_type)
        if ds['n_pos'] == 0:
            if self.log:
                self.log.warning("0 positives for %s — skipping", fault_type)
            return {'method': method.name, 'fault_type': fault_type,
                    'aggregate': {'n_evaluated': 0}, 'folds': [], 'evaluated': []}

        # Extract features
        ft = self._get_features(ds['all_idx'], method.feature_type, ds['pass_ids'])

        pos_passes = set(ds['meta'][ds['y'] == 1]['pass_id'].unique())
        unique_passes = sorted(np.unique(ds['pass_ids']))

        if self.log:
            self.log.info("  Pos=%d Neg=%d | Evaluable passes=%d",
                          ds['n_pos'], ds['n_neg'], len(pos_passes))

        folds_output = []
        eta2_pre_folds, eta2_post_folds = [], []

        for fold_idx, test_pass in enumerate(unique_passes):
            test_mask = ds['pass_ids'] == test_pass
            train_mask = ~test_mask

            X_tr_raw = ft['X_flat'][train_mask].copy()
            y_tr = ds['y'][train_mask].copy()
            X_te_raw = ft['X_flat'][test_mask].copy()
            y_te = ds['y'][test_mask].copy()
            pass_tr = ds['pass_ids'][train_mask]
            pass_te = ds['pass_ids'][test_mask]

            # Assert no leakage
            assert set(np.unique(pass_tr)) & set(np.unique(pass_te)) == set(), \
                f"LEAKAGE: train ∩ test ≠ ∅ for {test_pass}"

            meta_test = ds['meta'].iloc[test_mask]
            fold_info = self._run_one_fold(
                X_tr_raw, y_tr, pass_tr, X_te_raw, y_te, pass_te,
                fold_idx, test_pass, method,
                X_raw_flat_train=ft['X_raw_flat'][train_mask] if method.use_combat else None,
                meta_test=meta_test
            )

            folds_output.append(fold_info)

            if fold_info.get('status') == 'evaluated':
                if self.log:
                    self.log.info("  [%s] PR-AUC=%.4f | pos_test=%d | params=%s",
                                  test_pass, fold_info['pr_auc'],
                                  fold_info['n_pos_test'], fold_info.get('best_params', {}))

                # Save per-fold predictions
                safe_name = method.name.lower().replace(' ', '_').replace('+', 'plus')
                pred_df = pd.DataFrame({
                    'window_id': fold_info.pop('_pred_window_ids'),
                    'true_label': fold_info.pop('_pred_true_labels'),
                    'pred_prob': fold_info.pop('_pred_probs'),
                })
                pred_path = self.out_results / f"predictions_{fault_type}_{safe_name}_{test_pass}.csv"
                pred_df.to_csv(pred_path, index=False)

            gc.collect()

        # ── Aggregate ──
        evaluated = [f for f in folds_output if f.get('status') == 'evaluated']
        if evaluated:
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
                'runtime_s': float(time.time() - t0),
            }
        else:
            aggregate = {'n_evaluated': 0, 'n_inconclusive': len(folds_output),
                        'runtime_s': float(time.time() - t0)}

        result = {
            'method': method.name,
            'fault_type': fault_type,
            'feature_type': method.feature_type,
            'use_combat': method.use_combat,
            'aggregate': aggregate,
            'folds': folds_output,
            'evaluated': evaluated,
            'config_snapshot': {
                'label_set': self.cfg.label_set,
                'window_size': self.cfg.window_size,
                'n_pos': ds['n_pos'],
                'n_neg': ds['n_neg'],
                'pos_passes': sorted(pos_passes),
            },
        }

        # Save result
        safe_name = method.name.lower().replace(' ', '_').replace('+', 'plus')
        result_path = self.out_results / f"result_{fault_type}_{safe_name}.json"
        with open(result_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)

        return result

    # ── Global Pass Prediction Check ──
    def check_pass_predictability(self, method_specs: List[MethodSpec]) -> Dict:
        """For each method, compute global pass prediction accuracy.

        Lower accuracy = better batch effect removal.
        """
        if self.log:
            self.log.info("=" * 60)
            self.log.info("GLOBAL PASS PREDICTION CHECK")

        results = {}
        for spec in method_specs:
            ft = self._get_features(
                np.arange(len(self.df_meta)), spec.feature_type, self.all_pass_ids)

            acc_raw, std_raw = compute_pass_prediction_accuracy(
                ft['X_flat'], self.all_pass_ids, seed=self.cfg.random_seed)

            if spec.use_combat:
                X_cb, _, _ = combat_fit_transform(
                    ft['X_flat'], self.all_pass_ids,
                    parametric=self.cfg.combat_parametric,
                    eb=self.cfg.combat_eb, eps=self.cfg.combat_eps)
                acc_post, std_post = compute_pass_prediction_accuracy(
                    X_cb, self.all_pass_ids, seed=self.cfg.random_seed)
            else:
                acc_post, std_post = acc_raw, std_raw

            results[spec.name] = {
                'accuracy_raw': acc_raw, 'accuracy_post': acc_post,
                'delta': (acc_post or 0) - (acc_raw or 0),
            }
            if self.log:
                self.log.info("  %s: raw=%.4f -> post=%.4f (delta=%+.4f)",
                              spec.name, acc_raw or 0, acc_post or 0,
                              results[spec.name]['delta'])

        return results


# ═══════════════════════════════════════════════════════════════
# CROSS-METHOD COMPARISON
# ═══════════════════════════════════════════════════════════════

def compare_methods(result_a: Dict, result_b: Dict, config: EvalConfig,
                    comparison_name: str = None) -> Dict:
    """Paired bootstrap comparison of two method evaluation results.

    Args:
        result_a: result dict from evaluate() for method A (baseline)
        result_b: result dict from evaluate() for method B (candidate)
    Returns:
        Standardized comparison dict.
    """
    a_name = result_a['method']
    b_name = result_b['method']
    name = comparison_name or f"{b_name}_vs_{a_name}"

    a_map = {f['test_pass']: f['pr_auc'] for f in result_a.get('evaluated', [])}
    b_map = {f['test_pass']: f['pr_auc'] for f in result_b.get('evaluated', [])}

    common = sorted(set(a_map) & set(b_map))
    if len(common) < 2:
        return {'comparison': name, 'n_pairs': len(common),
                'error': 'insufficient common folds'}

    diffs = np.array([b_map[p] - a_map[p] for p in common])
    bt = paired_bootstrap(diffs, n_boot=config.bootstrap_n, seed=config.random_seed)

    return {
        'comparison': name,
        'method_a': a_name,
        'method_b': b_name,
        'fault_type': result_a['fault_type'],
        **bt,
        'per_fold': {
            'common_passes': common,
            'a_values': [float(a_map[p]) for p in common],
            'b_values': [float(b_map[p]) for p in common],
            'diffs': [float(d) for d in diffs],
        },
    }


def run_full_benchmark(evaluator: LOPOEvaluator, methods: List[MethodSpec],
                       faults: List[str] = None) -> Dict:
    """Run all methods on all faults and produce comprehensive comparison.

    Args:
        evaluator: configured LOPOEvaluator with data loaded
        methods: list of MethodSpec to evaluate
        faults: fault types (default: from config)
    Returns:
        Full benchmark dict ready for JSON serialization.
    """
    if faults is None:
        faults = evaluator.cfg.faults

    all_results = {}
    comparisons = {}

    for fault_type in faults:
        all_results[fault_type] = {}
        for method in methods:
            evaluator.log.info("")
            evaluator.log.info("#" * 60)
            evaluator.log.info("METHOD: %s | FAULT: %s", method.name, fault_type)
            all_results[fault_type][method.name] = evaluator.evaluate(method, fault_type)

        # Pairwise comparisons against first method (baseline)
        baseline_name = methods[0].name
        baseline_result = all_results[fault_type][baseline_name]
        comparisons[fault_type] = {}
        for method in methods[1:]:
            comp = compare_methods(
                baseline_result, all_results[fault_type][method.name], evaluator.cfg)
            comparisons[fault_type][f"{method.name}_vs_{baseline_name}"] = comp

            # Save comparison
            comp_path = evaluator.out_results / f"comparison_{fault_type}_{method.name}_vs_{baseline_name}.json"
            with open(comp_path, 'w') as f:
                json.dump(comp, f, indent=2, default=str)

            if evaluator.log:
                evaluator.log.info("  %s vs %s: diff=%+.4f, p=%.4f, effective=%s",
                                   method.name, baseline_name,
                                   comp.get('mean_diff', 0), comp.get('p_value', 1),
                                   comp.get('effective', False))

    # Global pass prediction
    pass_pred = evaluator.check_pass_predictability(methods)

    # Final manifest
    manifest = {
        'benchmark': evaluator.cfg.benchmark,
        'label_set': evaluator.cfg.label_set,
        'window_size': evaluator.cfg.window_size,
        'mode': 'quick' if evaluator.cfg.quick_mode else 'full',
        'generated': datetime.now().isoformat(),
        'methods': [m.name for m in methods],
        'faults': faults,
        'comparisons': comparisons,
        'pass_prediction': pass_pred,
        'verdict': {},
    }

    for fault_type in faults:
        manifest['verdict'][fault_type] = {}
        for comp_name, comp in comparisons[fault_type].items():
            manifest['verdict'][fault_type][comp_name] = {
                'mean_diff': comp.get('mean_diff'),
                'p_value': comp.get('p_value'),
                'ci_95': [comp.get('ci_lower'), comp.get('ci_upper')],
                'effective': comp.get('effective', False),
                'n_pairs': comp.get('n_pairs', 0),
            }

    manifest_path = evaluator.out_reports / "benchmark_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    if evaluator.log:
        evaluator.log.info("")
        evaluator.log.info("=" * 70)
        evaluator.log.info("BENCHMARK COMPLETE — Manifest: %s", manifest_path)
        for fault_type in faults:
            evaluator.log.info("  %s:", fault_type)
            for comp_name, v in manifest['verdict'][fault_type].items():
                evaluator.log.info("    %s: diff=%+.4f p=%.4f eff=%s",
                                   comp_name,
                                   v['mean_diff'] or 0, v['p_value'] or 1, v['effective'])

    return manifest


# ═══════════════════════════════════════════════════════════════
# QUICK SMOKE TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Quick smoke test: baseline 240d vs combat 600d on frog_replacement
    config = EvalConfig(
        output_root="c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect",
        quick_mode=True,
        faults=["frog_replacement"],
    )

    evaluator = LOPOEvaluator(config)
    evaluator.setup_logging("SMOKE_TEST")
    evaluator.load_data()

    methods = [
        MethodSpec(name="RF-240d", feature_type="sum240", use_combat=False),
        MethodSpec(name="RF-600d", feature_type="seq600", use_combat=False),
        MethodSpec(name="RF-600d+ComBat", feature_type="seq600", use_combat=True),
    ]

    manifest = run_full_benchmark(evaluator, methods)
    print("\nDone. Manifest:", evaluator.out_reports / "benchmark_manifest.json")
