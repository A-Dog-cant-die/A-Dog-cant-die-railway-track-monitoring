#!/usr/bin/env python3
"""
Fix 1+2: Per-Pass RMS Normalization + Speed-Conditional Modeling
================================================================
Implements two countermeasures against worst-fold failure modes:

Fix 1 — RMS Normalization (LOPO-safe):
  Scale energy-type features so each pass has same median RMS level.
  Energy features per axis (14 of 20): rms, peak, peak_to_peak, energy,
    psd_0-50Hz, psd_50-200Hz, psd_200-1000Hz, psd_total,
    dwt_level1-3_energy, dwt_approx_energy, envelope_rms, envelope_peak
  Scale factor: scale_p = global_median_RMS / (pass_median_RMS_p + eps)
  Applied only to energy features; shape features (skewness, kurtosis, etc.) untouched.

Fix 2 — Speed Covariate (Strategy B):
  Adds per-window median speed as an additional feature.
  Also adds speed_bin (3 bins: <9, 9-12, >12 m/s) as categorical.
  RF naturally learns speed×feature interactions.

Evaluation:
  Runs strict90 LOPO on point_replacement + expansion_joint_replacement.
  Four arms: baseline → +RMS_norm → +Speed → +RMS_norm+Speed
"""

import json, logging, sys, os, warnings, time, gc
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
EXP_DATA = ROOT / "experiments" / "data"
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect")
OUT_FIX = OUT_ROOT / "results" / "fix_rms_speed"
OUT_LOGS = OUT_ROOT / "logs"
OUT_REPORTS = OUT_ROOT / "reports"
for d in [OUT_FIX, OUT_LOGS, OUT_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
QUICK_MODE = False  # Full mode for final results
FAULTS = ["point_replacement", "expansion_joint_replacement"]
N_NEG_PER_POS = 3

# Energy feature indices WITHIN EACH AXIS (0-indexed within the 20 per-axis features)
# Axis features (20): mean(0), std(1), rms(2), peak(3), p2p(4), energy(5),
#   skewness(6), kurtosis(7), zcr(8), crest_factor(9),
#   psd_0-50(10), psd_50-200(11), psd_200-1000(12), psd_total(13),
#   dwt_l1(14), dwt_l2(15), dwt_l3(16), dwt_approx(17),
#   envelope_rms(18), envelope_peak(19)
ENERGY_IDX_IN_AXIS = [2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]  # 14 features
SHAPE_IDX_IN_AXIS = [0, 1, 6, 7, 8, 9]  # 6 features (NOT scaled)
FEAT_PER_AXIS = 20
N_AXES = 3
FEAT_PER_BLOCK = FEAT_PER_AXIS * N_AXES  # 60
N_BLOCKS = 10
FEAT_TOTAL = N_BLOCKS * FEAT_PER_BLOCK  # 600

# Build global energy feature indices for the 600d vector
def build_energy_mask():
    """Returns boolean mask of length 600: True for energy-type features."""
    mask = np.zeros(FEAT_TOTAL, dtype=bool)
    for block in range(N_BLOCKS):
        offset = block * FEAT_PER_BLOCK
        for axis in range(N_AXES):
            axis_offset = offset + axis * FEAT_PER_AXIS
            for idx in ENERGY_IDX_IN_AXIS:
                mask[axis_offset + idx] = True
    return mask

ENERGY_MASK = build_energy_mask()  # 420 True out of 600

# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
log_path = OUT_LOGS / "fix_rms_speed.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'),
              logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("FIX_RMS_SPEED")

# ═══════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(ROOT / "src"))
from method_evaluator import combat_fit_transform, paired_bootstrap

# ═══════════════════════════════════════════════════════════════
# FIX 1: PER-PASS RMS NORMALIZATION
# ═══════════════════════════════════════════════════════════════

def compute_pass_median_rms(X_flat, pass_ids, energy_mask):
    """Compute median RMS for each pass using energy features.

    Uses the mean of all energy features as a proxy for 'RMS level' per window.
    """
    # Per-window energy level: median of all energy features
    window_energy_level = np.median(np.abs(X_flat[:, energy_mask]), axis=1)
    pass_median_rms = {}
    for pid in np.unique(pass_ids):
        pm = pass_ids == pid
        pass_median_rms[pid] = float(np.median(window_energy_level[pm]))
    return pass_median_rms, window_energy_level


def apply_rms_normalization(X_flat, pass_ids, energy_mask, global_median_rms, eps=1e-9):
    """Scale energy features per-pass to match global median RMS level.

    LOPO-safe: pass_median_rms computed from provided pass_ids (train only in LOPO),
    test pass scaled using its own pass_median_rms (covariate, not label-dependent).
    """
    X_out = X_flat.copy()
    pass_medians, _ = compute_pass_median_rms(X_flat, pass_ids, energy_mask)

    for pid in np.unique(pass_ids):
        pm = pass_ids == pid
        scale = global_median_rms / (pass_medians[pid] + eps)
        # Apply only to energy features
        X_out[np.ix_(pm, energy_mask)] *= scale
        if np.any(pm):
            pass  # scale applied

    return X_out


# ═══════════════════════════════════════════════════════════════
# FIX 2: SPEED COVARIATE
# ═══════════════════════════════════════════════════════════════

def compute_per_window_speed(df_meta, l0_path):
    """Compute median speed for each window from L0 alignment data.

    Joins window (pass_id, start_pos, end_pos) with L0 (pass_id, mileage_m).
    """
    l0 = pd.read_csv(l0_path)
    speeds = []
    for _, row in df_meta.iterrows():
        pid = row['pass_id']
        lo, hi = row['start_pos'], row['end_pos']
        l0_pass = l0[(l0['pass_id'] == pid) &
                     (l0['mileage_m'] >= lo) &
                     (l0['mileage_m'] <= hi)]
        if len(l0_pass) > 0:
            speeds.append(float(l0_pass['speed_mps'].median()))
        else:
            speeds.append(np.nan)
    return np.array(speeds)


def add_speed_features(X_flat, window_speeds):
    """Append speed and speed_bin as additional features.

    Returns: X_augmented (N, D+2), feature_names list
    """
    n = len(X_flat)
    speed_bin = np.zeros(n, dtype=int)
    speed_bin[window_speeds < 9] = 0
    speed_bin[(window_speeds >= 9) & (window_speeds < 12)] = 1
    speed_bin[window_speeds >= 12] = 2

    # Fill NaN speeds with median
    nan_mask = np.isnan(window_speeds)
    if nan_mask.any():
        window_speeds = window_speeds.copy()
        window_speeds[nan_mask] = np.nanmedian(window_speeds)

    X_aug = np.column_stack([
        X_flat,
        window_speeds.reshape(-1, 1),
        speed_bin.reshape(-1, 1).astype(float),
    ])
    return X_aug


# ═══════════════════════════════════════════════════════════════
# LOPO EVALUATION WITH FIXES
# ═══════════════════════════════════════════════════════════════

def evaluate_with_fixes(fault_type, apply_rms_norm=False, add_speed=False,
                        use_combat=True, quick=True):
    """Run LOPO for one configuration."""

    config_label = []
    if apply_rms_norm: config_label.append("RMSnorm")
    if add_speed: config_label.append("Speed")
    if use_combat: config_label.append("ComBat")
    label = "+".join(config_label) if config_label else "Baseline"
    full_label = f"{fault_type}_{label}"

    log.info("=" * 60)
    log.info("FIX EVAL: %s", full_label)

    # ── Load data ──
    X_seq_all = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float64)
    df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")

    # Merge strict90 labels
    df_labels = pd.read_csv(EXP_DATA / "labels_strict90.csv")
    df_lbl_ws = df_labels[df_labels['window_size'] == 250].copy()
    df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    df_pq = df_pq.merge(
        df_lbl_ws[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_pq['label'] = df_pq['label'].fillna(0).astype(int)
    df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

    # ── Speed data (if needed) ──
    window_speeds_all = None
    if add_speed:
        log.info("  Computing per-window speeds from L0 alignment...")
        window_speeds_all = compute_per_window_speed(df_pq, DATA / "L0_alignment_long.csv")
        n_nan = int(np.isnan(window_speeds_all).sum())
        log.info("  Speed: median=%.1f m/s, NaN=%d/%d",
                 np.nanmedian(window_speeds_all), n_nan, len(window_speeds_all))

    # ── Build dataset ──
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
        log.warning("  0 positives for %s", fault_type)
        return None

    # ── Features: per-pass centering ──
    X_raw_blocks = X_seq_all[all_idx].reshape(len(all_idx), N_BLOCKS, FEAT_PER_BLOCK).copy()
    X_raw_flat = X_raw_blocks.reshape(len(X_raw_blocks), -1)
    X_blocks_ctr = X_raw_blocks.copy()
    pass_ids_all = df_pq.iloc[all_idx]['pass_id'].values
    for pid in np.unique(pass_ids_all):
        pm = (pass_ids_all == pid)
        if pm.sum() > 1:
            X_blocks_ctr[pm] -= X_blocks_ctr[pm].mean(axis=0, keepdims=True)
    X_flat = X_blocks_ctr.reshape(len(X_blocks_ctr), -1)

    y_all = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    meta_all = df_pq.iloc[all_idx][['window_id', 'pass_id', 'center_pos', 'start_pos', 'end_pos']].copy()
    pass_all = meta_all['pass_id'].values

    if add_speed and window_speeds_all is not None:
        speeds_all = window_speeds_all[all_idx]
    else:
        speeds_all = None

    pos_passes = set(meta_all[y_all == 1]['pass_id'].unique())
    unique_passes = sorted(np.unique(pass_all))

    log.info("  Pos=%d Neg=%d | Pos passes=%s", n_pos, n_neg, sorted(pos_passes))
    if apply_rms_norm:
        log.info("  RMS norm: %d energy features will be scaled", ENERGY_MASK.sum())

    # ── RF params ──
    rf_n_est_cv = 100 if quick else 200
    rf_n_est_final = 500
    rf_n_iter = 6 if quick else 12
    bootstrap_n = 200 if quick else 1000

    folds_output = []
    for fold_idx, test_pass in enumerate(unique_passes):
        fold_seed = 1000 + fold_idx
        test_mask = pass_all == test_pass
        train_mask = ~test_mask

        X_tr = X_flat[train_mask].copy()
        y_tr = y_all[train_mask].copy()
        X_te = X_flat[test_mask].copy()
        y_te = y_all[test_mask].copy()
        pass_tr = pass_all[train_mask]
        pass_te = pass_all[test_mask]
        speeds_tr = speeds_all[train_mask] if speeds_all is not None else None
        speeds_te = speeds_all[test_mask] if speeds_all is not None else None

        n_pos_test = int(y_te.sum())
        if n_pos_test == 0 or len(np.unique(y_te)) < 2:
            folds_output.append({'test_pass': test_pass, 'status': 'inconclusive',
                                'n_pos_test': n_pos_test})
            continue

        # ── Fix 1: RMS Normalization ──
        if apply_rms_norm:
            # Compute global median RMS from TRAIN passes only
            pass_medians_tr, _ = compute_pass_median_rms(X_tr, pass_tr, ENERGY_MASK)
            global_med = float(np.median(list(pass_medians_tr.values())))
            X_tr = apply_rms_normalization(X_tr, pass_tr, ENERGY_MASK, global_med)
            X_te = apply_rms_normalization(X_te, pass_te, ENERGY_MASK, global_med)

        # ── Fix 2: Speed features ──
        if add_speed and speeds_tr is not None:
            X_tr = add_speed_features(X_tr, speeds_tr)
            X_te = add_speed_features(X_te, speeds_te)

        # ── ComBat ──
        if use_combat:
            X_tr_adj, X_te_adj, _ = combat_fit_transform(
                X_tr, pass_tr, X_te, pass_te,
                parametric=True, eb=True, eps=1e-6)
        else:
            X_tr_adj, X_te_adj = X_tr, X_te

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
                        n_estimators=rf_n_est_cv, class_weight='balanced_subsample',
                        random_state=fold_seed, n_jobs=-1, **params)
                    rf.fit(X_tr_s[ti], y_tr[ti])
                    if len(rf.classes_) < 2: continue
                    scores.append(average_precision_score(
                        y_tr[vi], rf.predict_proba(X_tr_s[vi])[:, 1]))
                if scores and np.mean(scores) > best_score:
                    best_score = np.mean(scores)
                    best_params = params

        # ── Final RF ──
        rf_final = RandomForestClassifier(
            n_estimators=rf_n_est_final, class_weight='balanced_subsample',
            random_state=fold_seed, n_jobs=-1, **best_params)
        rf_final.fit(X_tr_s, y_tr)
        y_prob = rf_final.predict_proba(X_te_s)[:, 1]
        pr_auc = float(average_precision_score(y_te, y_prob))

        folds_output.append({
            'test_pass': test_pass, 'status': 'evaluated',
            'pr_auc': pr_auc, 'n_pos_test': n_pos_test,
            'n_train': len(X_tr_adj), 'feature_dim': X_tr_adj.shape[1],
            'best_params': {k: (str(v) if v is None else v) for k, v in best_params.items()},
        })
        log.info("  [%s] PR-AUC=%.4f | pos_test=%d | dim=%d | params=%s",
                 test_pass, pr_auc, n_pos_test, X_tr_adj.shape[1], best_params)

        gc.collect()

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
        }
    else:
        aggregate = {'n_evaluated': 0}

    result = {
        'fault_type': fault_type,
        'config': {'rms_norm': apply_rms_norm, 'speed': add_speed, 'combat': use_combat},
        'label': label,
        'aggregate': aggregate,
        'folds': folds_output,
        'evaluated': evaluated,
    }

    # Save
    out_path = OUT_FIX / f"result_{full_label}.json"
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)

    return result


# ═══════════════════════════════════════════════════════════════
# MAIN: RUN ALL CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════

def main():
    log.info("=" * 70)
    log.info("FIX 1+2: RMS Normalization + Speed-Conditional Modeling")
    log.info("Quick mode: %s | Faults: %s", QUICK_MODE, FAULTS)
    log.info("Energy features: %d/%d will be scaled", ENERGY_MASK.sum(), FEAT_TOTAL)
    log.info("Started: %s", datetime.now().isoformat())

    # Configurations to test
    configs = [
        # (name, rms_norm, speed, combat)
        ("Baseline", False, False, True),
        ("+RMSnorm", True, False, True),
        ("+Speed", False, True, True),
        ("+RMSnorm+Speed", True, True, True),
    ]

    all_results = {}
    for fault_type in FAULTS:
        all_results[fault_type] = {}
        for cfg_name, rms_norm, add_speed, combat in configs:
            log.info("")
            r = evaluate_with_fixes(fault_type, apply_rms_norm=rms_norm,
                                    add_speed=add_speed, use_combat=combat,
                                    quick=QUICK_MODE)
            if r:
                all_results[fault_type][cfg_name] = r

    # ── Comparison tables ──
    log.info("")
    log.info("=" * 70)
    log.info("RESULTS SUMMARY")
    log.info("=" * 70)

    for fault_type in FAULTS:
        log.info("")
        log.info("--- %s ---", fault_type)
        baseline = all_results[fault_type].get("Baseline")
        if baseline is None: continue

        bl_map = {f['test_pass']: f['pr_auc'] for f in baseline['evaluated']}
        bl_mean = baseline['aggregate']['pr_auc_mean']
        bl_min = baseline['aggregate']['pr_auc_min']
        log.info("  Baseline (ComBat600d):           mean=%.4f  worst=%.4f", bl_mean, bl_min)

        for cfg_name in ["+RMSnorm", "+Speed", "+RMSnorm+Speed"]:
            r = all_results[fault_type].get(cfg_name)
            if r is None: continue
            cfg_map = {f['test_pass']: f['pr_auc'] for f in r['evaluated']}
            common = sorted(set(bl_map) & set(cfg_map))
            if len(common) >= 2:
                diffs = np.array([cfg_map[p] - bl_map[p] for p in common])
                bt = paired_bootstrap(diffs, n_boot=1000 if not QUICK_MODE else 200, seed=RANDOM_SEED)
                agg = r['aggregate']
                worst_new = agg['pr_auc_min']
                log.info("  %-20s: mean=%.4f  worst=%.4f  Δ=%+.4f  p=%.4f  eff=%s",
                         cfg_name, agg['pr_auc_mean'], worst_new,
                         bt['mean_diff'], bt['p_value'], bt['effective'])

    # ── Per-fold breakdown ──
    log.info("")
    log.info("=" * 70)
    log.info("PER-FOLD BREAKDOWN")
    for fault_type in FAULTS:
        log.info("")
        log.info("--- %s ---", fault_type)
        for cfg_name in ["Baseline", "+RMSnorm", "+Speed", "+RMSnorm+Speed"]:
            r = all_results[fault_type].get(cfg_name)
            if r is None: continue
            ev = r['evaluated']
            folds_str = " | ".join([f"{f['test_pass']}={f['pr_auc']:.4f}" for f in ev])
            log.info("  %-20s: %s", cfg_name, folds_str)

    # ── Save manifest ──
    manifest = {
        'experiment': 'Fix1_RMSnorm_Fix2_SpeedConditional',
        'generated': datetime.now().isoformat(),
        'mode': 'quick' if QUICK_MODE else 'full',
        'energy_feature_count': int(ENERGY_MASK.sum()),
        'total_features': FEAT_TOTAL,
        'results': {},
    }
    for fault_type in FAULTS:
        manifest['results'][fault_type] = {}
        for cfg_name in ["Baseline", "+RMSnorm", "+Speed", "+RMSnorm+Speed"]:
            r = all_results[fault_type].get(cfg_name)
            if r:
                manifest['results'][fault_type][cfg_name] = r['aggregate']

    manifest_path = OUT_REPORTS / "fix_rms_speed_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)
    log.info("\nManifest saved: %s", manifest_path)


if __name__ == "__main__":
    main()
