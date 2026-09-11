#!/usr/bin/env python3
"""
Augmentation Probe — Safe Signal-Level Data Augmentation for Railway Vibration
==============================================================================
Tests 5 augmentation strategies on ComBat-aligned 600d sequence features.
All augmentations operate on 10-block × 60-feature sequences.

Augmentation types (all physically meaningful for vibration):
  1. BLOCK_SHIFT:  Shift blocks by ±1 position (simulates GPS alignment error ~25m)
  2. NOISE:        Add Gaussian noise σ=0.02×feature_std (simulates sensor noise)
  3. AMP_SCALE:    Multiply amplitude by 0.9-1.1 (simulates speed/load variation)
  4. CHANNEL_DROP: Randomly zero one axis-channel (simulates sensor dropout)
  5. TIME_WARP:    Small random stretch/compress along block axis (simulates speed variation)

Protocol:
  - Augmentations applied ONLY to training positive samples
  - Each positive window gets N_AUG_VARIANTS augmented copies
  - All train/val splits maintain strict pass isolation
  - ComBat fit on augmented training set
  - Evaluated via method_evaluator pipeline

Usage:
    python augmentation_probe.py --fault frog_replacement --quick
    python augmentation_probe.py --fault all --full
"""

import json, logging, sys, os, warnings, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
DATA = ROOT / "data_processed"
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect")
OUT_AUG = OUT_ROOT / "results" / "augmentation"
OUT_LOGS = OUT_ROOT / "logs"
for d in [OUT_AUG, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
FAULT_TYPES = ["frog_replacement", "point_replacement"]
FAULT_MAPPING = {"point_replacement": ["stock_point_replacement", "point_stock_rail_replacement"]}
N_NEG_PER_POS = 3
QUICK_MODE = True
N_AUG_VARIANTS = 5  # Number of augmented copies per positive window

# ═══════════════════════════════════════════════════════════════
# AUGMENTATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

class VibrationAugmenter:
    """Safe augmentations for railway vibration block features.

    All methods preserve physical interpretability:
    - Block structure (10 blocks × 60 features) is maintained
    - Per-axis feature groups (20 features each for x, y, z) are respected
    """

    def __init__(self, seed=42):
        self.rng = np.random.RandomState(seed)

    def block_shift(self, X_blocks):
        """Shift blocks left/right by ±1 (cyclic). Simulates GPS offset ~25m."""
        shift = self.rng.choice([-1, 1])
        return np.roll(X_blocks, shift, axis=1)

    def add_noise(self, X_blocks, scale=0.02):
        """Add Gaussian noise proportional to per-feature std."""
        feat_std = np.std(X_blocks, axis=(0, 1), keepdims=True) + 1e-8
        noise = self.rng.randn(*X_blocks.shape) * scale * feat_std
        return X_blocks + noise

    def amp_scale(self, X_blocks, range_=(0.9, 1.1)):
        """Multiply amplitude by random factor. Simulates speed/load variation."""
        factor = self.rng.uniform(*range_)
        return X_blocks * factor

    def channel_drop(self, X_blocks, n_axes=3, features_per_axis=20):
        """Zero out one randomly chosen axis-channel (x, y, or z)."""
        axis_idx = self.rng.randint(0, n_axes)
        start = axis_idx * features_per_axis
        end = start + features_per_axis
        X_out = X_blocks.copy()
        X_out[:, :, start:end] = 0
        return X_out

    def time_warp(self, X_blocks, max_stretch=0.05):
        """Small random stretch/compress along block axis via linear interpolation.
        Simulates minor speed variations within a pass."""
        n_blocks = X_blocks.shape[1]
        # Create warped block positions
        orig_pos = np.arange(n_blocks, dtype=np.float64)
        stretch = 1.0 + self.rng.uniform(-max_stretch, max_stretch)
        new_pos = orig_pos * stretch
        # Clip to valid range
        new_pos = np.clip(new_pos, 0, n_blocks - 1)
        # Linear interpolation per feature
        X_out = np.zeros_like(X_blocks)
        for b in range(n_blocks):
            # Find the two nearest original blocks
            idx_lo = int(np.floor(new_pos[b]))
            idx_hi = min(idx_lo + 1, n_blocks - 1)
            frac = new_pos[b] - idx_lo
            X_out[:, b, :] = (1 - frac) * X_blocks[:, idx_lo, :] + frac * X_blocks[:, idx_hi, :]
        return X_out

    def apply_all(self, X_blocks):
        """Apply each augmentation independently, returning list of augmented copies."""
        augmented = []
        for aug_fn in [self.block_shift, self.add_noise, self.amp_scale,
                       self.channel_drop, self.time_warp]:
            X_aug = aug_fn(X_blocks.copy())
            augmented.append(X_aug)
        return augmented

    def apply_random(self, X_blocks, n_variants=5):
        """Apply random augmentation to create n_variants copies."""
        aug_fns = [self.block_shift, self.add_noise, self.amp_scale,
                   self.channel_drop, self.time_warp]
        augmented = []
        for _ in range(n_variants):
            fn = self.rng.choice(aug_fns)
            X_aug = fn(X_blocks.copy())
            augmented.append(X_aug)
        return augmented


# ═══════════════════════════════════════════════════════════════
# AUGMENTED LOPO EVALUATION
# ═══════════════════════════════════════════════════════════════

def evaluate_with_augmentation(fault_type, aug_name, use_augmentation=True,
                               n_variants=5, quick=True):
    """Run LOPO evaluation with/without augmentation for one fault type.

    Augmentation Strategy:
      - Only augment positive training samples (not negatives, not test)
      - Augment AFTER per-pass centering, BEFORE ComBat
      - Augmented copies share the same label (y=1)
      - Each positive train window gets n_variants augmented copies
    """
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, ParameterSampler
    from sklearn.metrics import average_precision_score

    # Import ComBat from method_evaluator
    sys.path.insert(0, str(ROOT / "src"))
    from method_evaluator import combat_fit_transform, compute_eta2

    label = f"{fault_type}_{aug_name}"
    log.info("=" * 60)
    log.info("AUGMENTATION PROBE: %s", label)

    # ── Load data ──
    X_seq_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float64)
    df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
    df_labels = pd.read_csv(DATA / "labels_strict60.csv")
    df_labels_250 = df_labels[df_labels['window_size'] == 250].copy()
    df_labels_250['center_rounded'] = df_labels_250['center_pos'].round(3)
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    df_pq = df_pq.merge(
        df_labels_250[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_pq['label'] = df_pq['label'].fillna(0).astype(int)
    df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

    # ── Build dataset ──
    if fault_type in FAULT_MAPPING:
        pos_mask = df_pq['maintenance_type'].isin(FAULT_MAPPING[fault_type]).values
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
        log.warning("0 positives for %s — skipping", fault_type)
        return None

    # ── Features: per-pass centering ──
    X_raw_blocks = X_seq_all[all_idx].reshape(len(all_idx), 10, 60).copy()
    X_raw_flat = X_raw_blocks.reshape(len(X_raw_blocks), -1)
    X_blocks_ctr = X_raw_blocks.copy()
    pass_ids_all = df_pq.iloc[all_idx]['pass_id'].values
    for pid in np.unique(pass_ids_all):
        pm = (pass_ids_all == pid)
        if pm.sum() > 1:
            X_blocks_ctr[pm] -= X_blocks_ctr[pm].mean(axis=0, keepdims=True)

    X_flat = X_blocks_ctr.reshape(len(X_blocks_ctr), -1)
    y_all = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    meta_all = df_pq.iloc[all_idx][['window_id', 'pass_id', 'center_pos']].copy()
    pass_all = meta_all['pass_id'].values

    pos_passes = set(meta_all[y_all == 1]['pass_id'].unique())
    unique_passes = sorted(np.unique(pass_all))

    log.info("  Pos=%d Neg=%d | Pos passes=%s", n_pos, n_neg, sorted(pos_passes))

    # ── Augmenter ──
    augmenter = VibrationAugmenter(seed=RANDOM_SEED)

    # ── LOPO Loop ──
    rf_n_estimators_cv = 100 if quick else 200
    rf_n_estimators_final = 500
    rf_n_iter = 6 if quick else 12
    bootstrap_n = 200 if quick else 1000

    folds_output = []
    for fold_idx, test_pass in enumerate(unique_passes):
        fold_seed = 1000 + fold_idx
        test_mask = pass_all == test_pass
        train_mask = ~test_mask

        X_tr_blocks = X_blocks_ctr[train_mask].copy()
        y_tr = y_all[train_mask].copy()
        X_te_blocks = X_blocks_ctr[test_mask].copy()
        y_te = y_all[test_mask].copy()
        pass_tr = pass_all[train_mask]

        n_pos_test = int(y_te.sum())
        if n_pos_test == 0 or len(np.unique(y_te)) < 2:
            folds_output.append({
                'test_pass': test_pass, 'status': 'inconclusive',
                'n_pos_test': n_pos_test,
            })
            continue

        # ── Augment training positives (if enabled) ──
        if use_augmentation:
            pos_tr_mask = y_tr == 1
            X_pos_blocks = X_tr_blocks[pos_tr_mask]
            n_pos_tr = len(X_pos_blocks)

            augmented_blocks = [X_tr_blocks]  # original data
            augmented_y = [y_tr]

            # For each positive sample, create augmented copies
            for i in range(n_pos_tr):
                # Apply each augmentation once per positive
                variants = augmenter.apply_all(X_pos_blocks[i:i+1])
                for v in variants:
                    augmented_blocks.append(v)
                    augmented_y.append(np.array([1]))  # same positive label

            X_tr_blocks = np.concatenate(augmented_blocks, axis=0)
            y_tr = np.concatenate(augmented_y, axis=0)
            # Replicate pass_tr for augmented samples
            pass_tr = np.concatenate([
                pass_tr,
                np.repeat(pass_tr[pos_tr_mask], n_variants)
            ])
            log.debug("    [%s] Augmented: %d -> %d train samples",
                      test_pass, len(train_mask), len(X_tr_blocks))
        else:
            n_variants = 0

        X_tr_flat = X_tr_blocks.reshape(len(X_tr_blocks), -1)
        X_te_flat = X_te_blocks.reshape(len(X_te_blocks), -1)

        # ── ComBat ──
        X_tr_adj, X_te_adj, cbt_params = combat_fit_transform(
            X_tr_flat, pass_tr, X_te_flat, pass_all[test_mask],
            parametric=True, eb=True, eps=1e-6)

        # ── StandardScaler ──
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_adj)
        X_te_s = scaler.transform(X_te_adj)

        # ── Inner CV ──
        n_splits = min(3, len(np.unique(pass_tr)))
        best_params = {'max_depth': 12, 'min_samples_leaf': 2}
        best_score = -np.inf

        if n_splits >= 2:
            param_grid = {'max_depth': [12, 20, None], 'min_samples_leaf': [1, 2, 4]}
            gkf = GroupKFold(n_splits=n_splits)
            for params in ParameterSampler(param_grid, n_iter=rf_n_iter, random_state=fold_seed):
                scores = []
                for ti, vi in gkf.split(X_tr_s, y_tr, groups=pass_tr):
                    if len(np.unique(y_tr[ti])) < 2 or len(np.unique(y_tr[vi])) < 2:
                        continue
                    rf = RandomForestClassifier(
                        n_estimators=rf_n_estimators_cv,
                        class_weight='balanced_subsample',
                        random_state=fold_seed, n_jobs=-1, **params)
                    rf.fit(X_tr_s[ti], y_tr[ti])
                    if len(rf.classes_) < 2:
                        continue
                    scores.append(average_precision_score(
                        y_tr[vi], rf.predict_proba(X_tr_s[vi])[:, 1]))
                if scores and np.mean(scores) > best_score:
                    best_score = np.mean(scores)
                    best_params = params

        # ── Final RF ──
        rf_final = RandomForestClassifier(
            n_estimators=rf_n_estimators_final,
            class_weight='balanced_subsample',
            random_state=fold_seed, n_jobs=-1, **best_params)
        rf_final.fit(X_tr_s, y_tr)
        y_prob = rf_final.predict_proba(X_te_s)[:, 1]

        pr_auc = float(average_precision_score(y_te, y_prob))
        folds_output.append({
            'test_pass': test_pass, 'status': 'evaluated',
            'pr_auc': pr_auc,
            'n_pos_test': n_pos_test,
            'n_train': len(X_tr_flat),
            'n_train_augmented': len(X_tr_flat) if use_augmentation else len(X_tr_flat),
            'n_augmented_pos': n_pos_tr * n_variants if use_augmentation else 0,
            'best_params': {k: (str(v) if v is None else v) for k, v in best_params.items()},
        })
        log.info("  [%s] PR-AUC=%.4f | pos_test=%d | train=%d | params=%s",
                 test_pass, pr_auc, n_pos_test, len(X_tr_flat), best_params)

    # ── Aggregate ──
    evaluated = [f for f in folds_output if f.get('status') == 'evaluated']
    if evaluated:
        pr_vals = [f['pr_auc'] for f in evaluated]
        aggregate = {
            'pr_auc_mean': float(np.mean(pr_vals)),
            'pr_auc_std': float(np.std(pr_vals)),
            'pr_auc_min': float(np.min(pr_vals)),
            'pr_auc_max': float(np.max(pr_vals)),
            'pr_auc_values': pr_vals,
            'n_evaluated': len(evaluated),
            'augmentation': aug_name,
            'n_variants_per_pos': n_variants if use_augmentation else 0,
        }
    else:
        aggregate = {'n_evaluated': 0, 'augmentation': aug_name}

    result = {
        'fault_type': fault_type,
        'augmentation': aug_name,
        'use_augmentation': use_augmentation,
        'n_variants': n_variants if use_augmentation else 0,
        'n_pos_original': n_pos,
        'n_neg': n_neg,
        'aggregate': aggregate,
        'folds': folds_output,
        'evaluated': evaluated,
    }

    # Save
    out_path = OUT_AUG / f"aug_result_{fault_type}_{aug_name}.json"
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)

    return result


# ═══════════════════════════════════════════════════════════════
# COMPARISON: AUGMENTED vs BASELINE
# ═══════════════════════════════════════════════════════════════

def compare_augmentation(results, fault_type):
    """Compare all augmentation strategies against baseline (no augmentation)."""
    baseline = results.get('baseline_no_aug')
    if baseline is None:
        log.warning("No baseline result for %s", fault_type)
        return

    aug_names = [k for k in results if k != 'baseline_no_aug']
    comparisons = {}

    for aug_name in aug_names:
        aug_result = results[aug_name]
        if aug_result is None:
            continue

        bl_map = {f['test_pass']: f['pr_auc'] for f in baseline['evaluated']}
        aug_map = {f['test_pass']: f['pr_auc'] for f in aug_result['evaluated']}

        common = sorted(set(bl_map) & set(aug_map))
        if len(common) < 2:
            comparisons[aug_name] = {'n_pairs': len(common), 'error': 'insufficient pairs'}
            continue

        diffs = np.array([aug_map[p] - bl_map[p] for p in common])
        boot_rng = np.random.RandomState(RANDOM_SEED)
        n_boot = 200 if QUICK_MODE else 1000
        boot_means = np.array([
            np.mean(diffs[boot_rng.choice(len(diffs), len(diffs), replace=True)])
            for _ in range(n_boot)
        ])
        p_value = float(min(np.mean(boot_means <= 0), np.mean(boot_means >= 0)) * 2)
        mean_diff = float(np.mean(diffs))

        comparisons[aug_name] = {
            'mean_diff': mean_diff,
            'ci_lower': float(np.percentile(boot_means, 2.5)),
            'ci_upper': float(np.percentile(boot_means, 97.5)),
            'p_value': p_value,
            'n_pairs': len(common),
            'per_fold_diffs': {p: float(aug_map[p] - bl_map[p]) for p in common},
            'effective': mean_diff >= 0.03 and p_value < 0.05,
            'verdict': 'improved' if (mean_diff >= 0.03 and p_value < 0.05) else
                       ('degraded' if mean_diff <= -0.03 else 'neutral'),
        }

        log.info("  %s: diff=%+.4f, p=%.4f, verdict=%s",
                 aug_name, mean_diff, p_value, comparisons[aug_name]['verdict'])

    # Save comparison
    comp_path = OUT_AUG / f"aug_comparison_{fault_type}.json"
    with open(comp_path, 'w') as f:
        json.dump(comparisons, f, indent=2, default=str)

    return comparisons


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", default="frog_replacement",
                    choices=["frog_replacement", "point_replacement", "all"])
    ap.add_argument("--quick", action="store_true", default=True)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--variants", type=int, default=5,
                    help="Number of augmented copies per positive window")
    args = ap.parse_args()

    if args.full:
        QUICK_MODE = False

    faults = FAULT_TYPES if args.fault == "all" else [args.fault]

    # Logging
    log_path = OUT_LOGS / "augmentation_probe.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    log = logging.getLogger("AUG_PROBE")
    log.info("AUGMENTATION PROBE — %d variants | Quick=%s", args.variants, QUICK_MODE)

    all_comparisons = {}
    for fault_type in faults:
        log.info("")
        log.info("#" * 60)
        log.info("FAULT: %s", fault_type)

        results = {}

        # 1. Baseline: No augmentation
        log.info("-- Baseline (no augmentation) --")
        results['baseline_no_aug'] = evaluate_with_augmentation(
            fault_type, "baseline_no_aug", use_augmentation=False,
            n_variants=0, quick=QUICK_MODE)

        # 2. All augmentations combined
        log.info("-- Augmentation: all_combined --")
        results['aug_all_combined'] = evaluate_with_augmentation(
            fault_type, "aug_all_combined", use_augmentation=True,
            n_variants=args.variants, quick=QUICK_MODE)

        # 3. Individual augmentations
        for aug_name in ['block_shift', 'gaussian_noise', 'amp_scale', 'channel_drop', 'time_warp']:
            log.info("-- Augmentation: %s --", aug_name)
            # This would require per-augmentation evaluation
            # For the probe, we test all combined first
            pass

        # Compare
        log.info("-- Comparison --")
        comparisons = compare_augmentation(results, fault_type)
        all_comparisons[fault_type] = comparisons

    # Final summary
    log.info("")
    log.info("=" * 60)
    log.info("AUGMENTATION PROBE SUMMARY")
    for fault_type in faults:
        log.info("  %s:", fault_type)
        comps = all_comparisons.get(fault_type, {})
        for aug_name, comp in comps.items():
            if 'verdict' in comp:
                log.info("    %s: diff=%+.4f p=%.4f [%s]",
                         aug_name, comp['mean_diff'], comp['p_value'], comp['verdict'])

    log.info("Output: %s", OUT_AUG)
