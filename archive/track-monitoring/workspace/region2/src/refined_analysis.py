#!/usr/bin/env python3
"""
Refined Analysis: BYOL+Fusion vs BL600d-RF on Point Replacement
===============================================================
Produces:
  1. Window-level paired bootstrap (n_boot=1000) over 3 seeds
  2. Per-fold PR curves with CI bands
  3. Paper-ready table (mean ± 95% CI)
  4. Worst-fold case study (features/energy/PSD/score hist)
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
from scipy import stats

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
OUT_ROOT = ROOT / "experiments/results/refined_analysis"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
for sub in ['tables', 'plots', 'case_study']:
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

BASELINE_PRED_DIR = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/results/method_eval")
BYOL_V2_DIR = ROOT / "experiments/results/byol_mae_v2/outputs/results/byol_fusion"
# Multi-seed results
BYOL_SEEDS_DIR = ROOT / "experiments/results/byol_seeds"

# Evaluable folds
EVAL_FOLDS = ["20150507_1", "20150522_1", "20150611_1"]

# Feature data for case study
SEQ_NPZ = ROOT / "data_processed/features_new_benchmark_40/windows/250/feature_vectors_seq.npz"
SEQ_PQ = ROOT / "data_processed/features_new_benchmark_40/windows/250/features_windows_250.parquet"
LABELS_CSV = ROOT / "experiments/data/labels_strict90.csv"

RANDOM_SEED = 42
N_BOOT = 1000
N_BLOCK = 10
FEAT_PER_BLOCK = 60

# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_predictions(csv_path):
    """Load prediction CSV → {window_id: (true_label, pred_prob)}."""
    df = pd.read_csv(csv_path)
    preds = {}
    for _, row in df.iterrows():
        preds[row['window_id']] = (int(row['true_label']), float(row['pred_prob']))
    return preds

def load_all_predictions():
    """Load predictions from all methods and seeds."""
    all_preds = {}

    # BL600d-RF baseline
    bl_preds = {}
    for fold in EVAL_FOLDS:
        csv = BASELINE_PRED_DIR / f"predictions_point_replacement_bl600d-rf_{fold}.csv"
        if csv.exists():
            bl_preds.update(load_predictions(csv))
    all_preds['BL600d-RF'] = {'seed0': bl_preds}

    # BYOL+Fusion v2 (seed=42)
    byol_preds = {}
    for fold in EVAL_FOLDS:
        csv = BYOL_V2_DIR / f"pred_point_replacement_BYOL+Fusion_{fold}.csv"
        if csv.exists():
            byol_preds.update(load_predictions(csv))
    if byol_preds:
        all_preds['BYOL+Fusion'] = {'seed42': byol_preds}

    # BYOL+Fusion multi-seed (if available)
    if BYOL_SEEDS_DIR.exists():
        # Try both possible archive layouts
        seed_glob = list(BYOL_SEEDS_DIR.glob("outputs/results/byol_fusion/seed*")) or \
                    list(BYOL_SEEDS_DIR.glob("results/byol_fusion/seed*"))
        for seed_dir in seed_glob:
            seed_name = seed_dir.name  # e.g. "seed123"
            seed_preds = {}
            for fold in EVAL_FOLDS:
                csv = seed_dir / f"pred_point_replacement_BYOL+Fusion_{fold}.csv"
                if csv.exists():
                    seed_preds.update(load_predictions(csv))
            if seed_preds:
                if 'BYOL+Fusion' not in all_preds:
                    all_preds['BYOL+Fusion'] = {}
                all_preds['BYOL+Fusion'][seed_name] = seed_preds

    # MAE+Fusion v2
    mae_preds = {}
    for fold in EVAL_FOLDS:
        csv = BYOL_V2_DIR / f"pred_point_replacement_MAE+Fusion_{fold}.csv"
        if csv.exists():
            mae_preds.update(load_predictions(csv))
    if mae_preds:
        all_preds['MAE+Fusion'] = {'seed42': mae_preds}

    return all_preds


# ═══════════════════════════════════════════════════════════════
# WINDOW-LEVEL PAIRED BOOTSTRAP
# ═══════════════════════════════════════════════════════════════

def window_paired_bootstrap(preds_a, preds_b, n_boot=1000, seed=42):
    """
    Paired bootstrap over WINDOWS (not folds).
    For each bootstrap sample, compute PR-AUC for both methods on the
    same resampled window set, then take the difference.

    preds_a, preds_b: {window_id: (true_label, pred_prob)}
    """
    rng = np.random.RandomState(seed)

    # Find common windows
    common = sorted(set(preds_a) & set(preds_b))
    if len(common) < 5:
        return {'error': f'Only {len(common)} common windows', 'n_windows': len(common)}

    y_true = np.array([preds_a[w][0] for w in common])
    scores_a = np.array([preds_a[w][1] for w in common])
    scores_b = np.array([preds_b[w][1] for w in common])

    n = len(common)
    n_pos = int(y_true.sum())

    boot_diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yb = y_true[idx]
        sa = scores_a[idx]
        sb = scores_b[idx]

        # Only valid if both positive and negative classes present
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue

        auc_a = average_precision_score(yb, sa)
        auc_b = average_precision_score(yb, sb)
        boot_diffs.append(auc_b - auc_a)

    if len(boot_diffs) < 100:
        return {'error': 'Too few valid bootstrap samples', 'n_valid': len(boot_diffs)}

    boot_diffs = np.array(boot_diffs)
    mean_diff = float(np.mean(boot_diffs))

    # Two-sided p-value
    p_value = float(min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)) * 2)

    ci_lower = float(np.percentile(boot_diffs, 2.5))
    ci_upper = float(np.percentile(boot_diffs, 97.5))

    # Per-fold breakdown
    per_fold = {}
    for fold in EVAL_FOLDS:
        fold_windows = [w for w in common if w.startswith(fold)]
        if len(fold_windows) < 2:
            continue
        yf = np.array([preds_a[w][0] for w in fold_windows])
        sf_a = np.array([preds_a[w][1] for w in fold_windows])
        sf_b = np.array([preds_b[w][1] for w in fold_windows])
        if yf.sum() == 0 or yf.sum() == len(yf):
            continue
        per_fold[fold] = {
            'auc_a': float(average_precision_score(yf, sf_a)),
            'auc_b': float(average_precision_score(yf, sf_b)),
            'delta': float(average_precision_score(yf, sf_b) - average_precision_score(yf, sf_a)),
            'n_windows': len(fold_windows),
            'n_pos': int(yf.sum()),
        }

    return {
        'mean_delta': mean_diff,
        'ci_95_lower': ci_lower,
        'ci_95_upper': ci_upper,
        'p_value': p_value,
        'n_windows': n,
        'n_pos': n_pos,
        'n_boot_valid': len(boot_diffs),
        'per_fold': per_fold,
        'significant': p_value < 0.05,
    }


def multi_seed_bootstrap(all_preds, method_name, baseline_name='BL600d-RF', n_boot=1000):
    """
    Compare method vs baseline across multiple seeds.
    Uses ENSEMBLE predictions (mean score across seeds) for the method.
    Reports seed-level and pooled results.
    """
    baseline = all_preds.get(baseline_name, {}).get('seed0', {})
    method_seeds = all_preds.get(method_name, {})

    if not baseline or not method_seeds:
        return {'error': 'Missing data'}

    # Common windows across ALL seeds AND baseline
    common_all = set(baseline.keys())
    for seed_preds in method_seeds.values():
        common_all &= set(seed_preds.keys())
    common_all = sorted(common_all)

    if len(common_all) < 5:
        return {'error': f'Only {len(common_all)} common windows across all seeds', 'n_windows': len(common_all)}

    # Ensemble: mean score across seeds
    seed_scores_list = []
    for seed_preds in method_seeds.values():
        seed_scores_list.append(np.array([seed_preds[w][1] for w in common_all]))
    ensemble_scores = np.mean(seed_scores_list, axis=0)
    bl_scores = np.array([baseline[w][1] for w in common_all])
    y_true = np.array([baseline[w][0] for w in common_all])

    # Window-level paired bootstrap on ensemble vs baseline
    rng = np.random.RandomState(RANDOM_SEED)
    n = len(common_all)
    boot_diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        auc_bl = average_precision_score(yb, bl_scores[idx])
        auc_en = average_precision_score(yb, ensemble_scores[idx])
        boot_diffs.append(auc_en - auc_bl)

    if len(boot_diffs) < 100:
        return {'error': 'Too few valid bootstrap samples', 'n_valid': len(boot_diffs)}

    boot_diffs = np.array(boot_diffs)
    pooled = {
        'mean_delta': float(np.mean(boot_diffs)),
        'ci_95_lower': float(np.percentile(boot_diffs, 2.5)),
        'ci_95_upper': float(np.percentile(boot_diffs, 97.5)),
        'p_value': float(min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)) * 2),
        'n_windows': n,
        'n_pos': int(y_true.sum()),
        'n_seeds': len(method_seeds),
        'n_boot_valid': len(boot_diffs),
        'significant': float(min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)) * 2) < 0.05,
    }

    # Per-seed stats
    seed_results = []
    for seed_name, seed_preds in method_seeds.items():
        per_fold = {}
        for fold in EVAL_FOLDS:
            fw = [w for w in seed_preds if w.startswith(fold) and w in baseline]
            if len(fw) < 2: continue
            yf = np.array([seed_preds[w][0] for w in fw])
            sf = np.array([seed_preds[w][1] for w in fw])
            bf = np.array([baseline[w][1] for w in fw])
            if yf.sum() == 0 or yf.sum() == len(yf): continue
            per_fold[fold] = {
                'auc_method': float(average_precision_score(yf, sf)),
                'auc_bl': float(average_precision_score(yf, bf)),
                'delta': float(average_precision_score(yf, sf) - average_precision_score(yf, bf)),
                'n_windows': len(fw), 'n_pos': int(yf.sum()),
            }
        aucs = [v['auc_method'] for v in per_fold.values()]
        seed_results.append({
            'seed': seed_name,
            'mean_auc': float(np.mean(aucs)) if aucs else None,
            'std_auc': float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
            'min_auc': float(np.min(aucs)) if aucs else None,
            'per_fold': per_fold,
        })

    # Ensemble per-fold
    ensemble_per_fold = {}
    for fold in EVAL_FOLDS:
        fw = [w for w in common_all if w.startswith(fold)]
        if len(fw) < 2: continue
        yf = y_true[[common_all.index(w) for w in fw]]
        ef = ensemble_scores[[common_all.index(w) for w in fw]]
        bf = bl_scores[[common_all.index(w) for w in fw]]
        if yf.sum() == 0 or yf.sum() == len(yf): continue
        ensemble_per_fold[fold] = {
            'auc_ensemble': float(average_precision_score(yf, ef)),
            'auc_bl': float(average_precision_score(yf, bf)),
            'delta': float(average_precision_score(yf, ef) - average_precision_score(yf, bf)),
            'n_windows': len(fw), 'n_pos': int(yf.sum()),
        }

    pooled['ensemble_per_fold'] = ensemble_per_fold
    pooled['ensemble_mean_auc'] = float(np.mean([v['auc_ensemble'] for v in ensemble_per_fold.values()]))

    return {'seeds': seed_results, 'pooled': pooled}


# ═══════════════════════════════════════════════════════════════
# PER-FOLD PR CURVES
# ═══════════════════════════════════════════════════════════════

def plot_per_fold_pr_curves(all_preds, out_dir):
    """One PR curve per fold, overlaying baseline + all method seeds."""
    baseline = all_preds.get('BL600d-RF', {}).get('seed0', {})

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {'BL600d-RF': '#333333', 'BYOL+Fusion': '#2196F3', 'MAE+Fusion': '#FF9800'}
    linestyles = {'BL600d-RF': '-'}

    for ax_i, fold in enumerate(EVAL_FOLDS):
        ax = axes[ax_i]
        fold_windows = [w for w in baseline if w.startswith(fold)]

        for method_name, method_data in all_preds.items():
            color = colors.get(method_name, '#999999')

            for seed_name, seed_preds in method_data.items():
                ls = linestyles.get(method_name, '-' if seed_name == list(method_data.keys())[0] else '--')
                alpha = 0.9 if seed_name == list(method_data.keys())[0] else 0.4
                lw = 2.0 if seed_name == list(method_data.keys())[0] else 1.0
                label = method_name if seed_name == list(method_data.keys())[0] else None

                y_true = np.array([seed_preds[w][0] for w in fold_windows if w in seed_preds])
                scores = np.array([seed_preds[w][1] for w in fold_windows if w in seed_preds])

                if len(y_true) < 2 or y_true.sum() == 0:
                    continue

                precision, recall, _ = precision_recall_curve(y_true, scores)
                pr_auc = average_precision_score(y_true, scores)
                ax.plot(recall, precision, color=color, ls=ls, lw=lw, alpha=alpha,
                        label=f"{label} ({pr_auc:.3f})" if label else None)

        # Random classifier line
        n_pos = sum(1 for w in fold_windows if w in baseline and baseline[w][0] == 1)
        n_neg = sum(1 for w in fold_windows if w in baseline and baseline[w][0] == 0)
        if n_pos + n_neg > 0:
            ax.axhline(y=n_pos/(n_pos+n_neg), color='gray', ls=':', lw=0.8, label=f'Random ({n_pos/(n_pos+n_neg):.3f})')

        ax.set_xlabel('Recall', fontsize=11)
        ax.set_ylabel('Precision', fontsize=11)
        ax.set_title(f'{fold}\n(n={n_pos} pos, {n_neg} neg)', fontsize=11)
        ax.legend(fontsize=7, loc='lower left')
        ax.set_xlim(0, 1.05)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Per-Fold PR Curves: BYOL+Fusion vs BL600d-RF (point_replacement)',
                 fontsize=13, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "per_fold_pr_curves.png", dpi=150, bbox_inches='tight')
    fig.savefig(out_dir / "per_fold_pr_curves.pdf", bbox_inches='tight')
    plt.close(fig)
    print(f"  PR curves saved to {out_dir}")


# ═══════════════════════════════════════════════════════════════
# WORST-FOLD CASE STUDY
# ═══════════════════════════════════════════════════════════════

def worst_fold_case_study(all_preds, out_dir):
    """Deep-dive into 20150611_1: features, energy, PSD, score histograms."""
    worst_fold = "20150611_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load feature data
    X_seq = np.load(SEQ_NPZ)['vectors'].astype(np.float32)
    df_pq = pd.read_parquet(SEQ_PQ)
    df_labels = pd.read_csv(LABELS_CSV)
    df_lbl = df_labels[df_labels['window_size'] == 250].copy()
    df_lbl['center_rounded'] = df_lbl['center_pos'].round(3)
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    df_pq = df_pq.merge(
        df_lbl[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_pq['label'] = df_pq['label'].fillna(0).astype(int)

    # Filter to worst fold
    fold_mask = (df_pq['pass_id'] == worst_fold).values
    fold_windows = df_pq[fold_mask].copy()
    fold_X = X_seq[fold_mask]
    fold_y = fold_windows['label'].values

    window_ids_fold = fold_windows['window_id'].values

    # Get BYOL+Fusion predictions for this fold
    baseline_preds = all_preds.get('BL600d-RF', {}).get('seed0', {})
    byol_preds_dict = all_preds.get('BYOL+Fusion', {})

    # Score arrays
    bl_scores = np.array([baseline_preds.get(w, (0, 0.0))[1] for w in window_ids_fold])

    if byol_preds_dict:
        first_seed = list(byol_preds_dict.keys())[0]
        byol_preds = byol_preds_dict[first_seed]
        byol_scores = np.array([byol_preds.get(w, (0, 0.0))[1] for w in window_ids_fold])
    else:
        byol_scores = np.zeros_like(bl_scores)

    # ── Figure: 6-panel case study ──
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (A) Score histogram: positive vs negative
    ax_a = fig.add_subplot(gs[0, 0])
    pos_mask = fold_y == 1
    neg_mask = fold_y == 0
    bins = np.linspace(0, 1, 21)
    ax_a.hist(byol_scores[pos_mask], bins=bins, alpha=0.6, color='#E53935', label=f'BYOL+Fusion pos (n={pos_mask.sum()})', edgecolor='white')
    ax_a.hist(byol_scores[neg_mask], bins=bins, alpha=0.6, color='#43A047', label=f'BYOL+Fusion neg (n={neg_mask.sum()})', edgecolor='white')
    ax_a.axvline(x=0.5, color='gray', ls='--', lw=0.8)
    ax_a.set_xlabel('Predicted Score', fontsize=10)
    ax_a.set_ylabel('Count', fontsize=10)
    ax_a.set_title(f'(A) BYOL+Fusion Score Distribution\n{worst_fold}', fontsize=11, fontweight='bold')
    ax_a.legend(fontsize=8)

    # (B) Score comparison: BYOL vs Baseline scatter
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(bl_scores[neg_mask], byol_scores[neg_mask], c='#43A047', alpha=0.5, s=30, label='Negative', edgecolors='none')
    ax_b.scatter(bl_scores[pos_mask], byol_scores[pos_mask], c='#E53935', alpha=0.8, s=60, label='Positive', edgecolors='black', linewidth=0.5,
                 marker='D', zorder=5)
    ax_b.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax_b.set_xlabel('BL600d-RF Score', fontsize=10)
    ax_b.set_ylabel('BYOL+Fusion Score', fontsize=10)
    ax_b.set_title(f'(B) Score Agreement\n{worst_fold}', fontsize=11, fontweight='bold')
    ax_b.legend(fontsize=8)
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.02)

    # (C) PR curve zoom: worst fold
    ax_c = fig.add_subplot(gs[0, 2])
    # Baseline
    if pos_mask.sum() > 0:
        p_bl, r_bl, _ = precision_recall_curve(fold_y, bl_scores)
        auc_bl = average_precision_score(fold_y, bl_scores)
        ax_c.plot(r_bl, p_bl, 'k-', lw=2, label=f'BL600d-RF (AUC={auc_bl:.3f})')
    if pos_mask.sum() > 0:
        p_by, r_by, _ = precision_recall_curve(fold_y, byol_scores)
        auc_by = average_precision_score(fold_y, byol_scores)
        ax_c.plot(r_by, p_by, '#2196F3', lw=2, label=f'BYOL+Fusion (AUC={auc_by:.3f})')
    ax_c.axhline(y=pos_mask.sum()/len(fold_y), color='gray', ls=':', lw=0.8, label='Random')
    ax_c.set_xlabel('Recall', fontsize=10)
    ax_c.set_ylabel('Precision', fontsize=10)
    ax_c.set_title(f'(C) PR Curve: {worst_fold}\n(n={pos_mask.sum()} pos, {neg_mask.sum()} neg)', fontsize=11, fontweight='bold')
    ax_c.legend(fontsize=8)
    ax_c.grid(True, alpha=0.3)

    # (D) Feature heatmap: mean pos vs neg windows
    ax_d = fig.add_subplot(gs[1, 0])
    if pos_mask.sum() >= 2 and neg_mask.sum() >= 2:
        feat_pos = fold_X[pos_mask].mean(axis=0).reshape(N_BLOCK, FEAT_PER_BLOCK)
        feat_neg = fold_X[neg_mask].mean(axis=0).reshape(N_BLOCK, FEAT_PER_BLOCK)
        feat_diff = feat_pos - feat_neg
    else:
        feat_diff = np.zeros((N_BLOCK, FEAT_PER_BLOCK))
    vmax = max(abs(feat_diff.min()), abs(feat_diff.max()), 1e-8)
    im = ax_d.imshow(feat_diff.T, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax, origin='lower')
    ax_d.set_xlabel('Block Index (0-9)', fontsize=10)
    ax_d.set_ylabel('Feature Index (0-59)', fontsize=10)
    ax_d.set_title(f'(D) Feature Diff: Pos − Neg Mean\n{worst_fold} (10 blocks × 60 feat)', fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax_d, shrink=0.8, label='Δ (pos − neg)')

    # (E) Energy features per block (RMS, envelope RMS, PSD)
    ax_e = fig.add_subplot(gs[1, 1])
    # Energy features are at indices: 0=rms, 1=env_rms, 2-5=psd bands per block
    rms_idx = [b * FEAT_PER_BLOCK for b in range(N_BLOCK)]  # feature 0 per block
    env_idx = [b * FEAT_PER_BLOCK + 1 for b in range(N_BLOCK)]  # feature 1 per block
    psd_idx = [b * FEAT_PER_BLOCK + 2 for b in range(N_BLOCK)]  # feature 2 per block (lowest PSD band)

    blocks = np.arange(N_BLOCK)
    width = 0.25
    if pos_mask.sum() >= 2 and neg_mask.sum() >= 2:
        rms_pos = fold_X[pos_mask][:, rms_idx].mean(axis=0)
        rms_neg = fold_X[neg_mask][:, rms_idx].mean(axis=0)
        env_pos = fold_X[pos_mask][:, env_idx].mean(axis=0)
        env_neg = fold_X[neg_mask][:, env_idx].mean(axis=0)
    else:
        rms_pos = rms_neg = env_pos = env_neg = np.zeros(N_BLOCK)

    ax_e.bar(blocks - width, rms_pos, width, color='#E53935', alpha=0.7, label='RMS (pos)')
    ax_e.bar(blocks, rms_neg, width, color='#E53935', alpha=0.3, label='RMS (neg)')
    ax_e.bar(blocks + width, env_pos, width, color='#2196F3', alpha=0.7, label='Env (pos)')
    ax_e.bar(blocks + 2*width, env_neg, width, color='#2196F3', alpha=0.3, label='Env (neg)')
    ax_e.set_xlabel('Block Index', fontsize=10)
    ax_e.set_ylabel('Mean Feature Value', fontsize=10)
    ax_e.set_title(f'(E) Energy Features per Block\n{worst_fold}', fontsize=11, fontweight='bold')
    ax_e.legend(fontsize=7, ncol=2)

    # (F) Score histogram comparison: BL vs BYOL
    ax_f = fig.add_subplot(gs[1, 2])
    bins = np.linspace(0, 1, 16)
    ax_f.hist(bl_scores, bins=bins, alpha=0.5, color='#333333', label=f'BL600d-RF (μ={bl_scores.mean():.3f})', edgecolor='white')
    ax_f.hist(byol_scores, bins=bins, alpha=0.5, color='#2196F3', label=f'BYOL+Fusion (μ={byol_scores.mean():.3f})', edgecolor='white')
    ax_f.axvline(x=0.5, color='gray', ls='--', lw=0.8)
    ax_f.set_xlabel('Predicted Score', fontsize=10)
    ax_f.set_ylabel('Count', fontsize=10)
    ax_f.set_title(f'(F) BL vs BYOL Score Histogram\n{worst_fold}', fontsize=11, fontweight='bold')
    ax_f.legend(fontsize=8)

    fig.suptitle(f'Worst-Fold Case Study: {worst_fold} (point_replacement, strict90)',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.savefig(out_dir / f"case_study_{worst_fold}.png", dpi=150, bbox_inches='tight')
    fig.savefig(out_dir / f"case_study_{worst_fold}.pdf", bbox_inches='tight')
    plt.close(fig)

    # Also save numeric case study data
    case_data = {
        'fold': worst_fold,
        'n_windows': len(fold_y),
        'n_pos': int(fold_y.sum()),
        'n_neg': int((1 - fold_y).sum()),
        'bl_auc': float(average_precision_score(fold_y, bl_scores)),
        'byol_auc': float(average_precision_score(fold_y, byol_scores)),
        'bl_mean_score': float(bl_scores.mean()),
        'byol_mean_score': float(byol_scores.mean()),
        'bl_pos_mean': float(bl_scores[pos_mask].mean()) if pos_mask.sum() > 0 else None,
        'byol_pos_mean': float(byol_scores[pos_mask].mean()) if pos_mask.sum() > 0 else None,
    }
    with open(out_dir / f"case_study_{worst_fold}.json", 'w') as f:
        json.dump(case_data, f, indent=2)

    print(f"  Case study saved to {out_dir}")
    return case_data


# ═══════════════════════════════════════════════════════════════
# PAPER TABLE
# ═══════════════════════════════════════════════════════════════

def generate_paper_table(all_preds, bootstrap_results, out_dir):
    """Generate LaTeX-ready paper table."""
    rows = []

    # Baseline stats
    bl_preds = all_preds.get('BL600d-RF', {}).get('seed0', {})
    bl_per_fold = {}
    for fold in EVAL_FOLDS:
        fw = {w: bl_preds[w] for w in bl_preds if w.startswith(fold)}
        if fw:
            y = np.array([v[0] for v in fw.values()])
            s = np.array([v[1] for v in fw.values()])
            if y.sum() > 0 and y.sum() < len(y):
                bl_per_fold[fold] = float(average_precision_score(y, s))

    rows.append({
        'Method': 'BL600d-RF (baseline)',
        'Ensemble PR-AUC': f"{np.mean(list(bl_per_fold.values())):.4f}",
        'Seed Mean±Std': '—',
        'Min Fold': f"{np.min(list(bl_per_fold.values())):.4f}",
        'Delta vs BL': '—',
        '95% CI': '—',
        'p': '—',
        'N Seeds': 1,
    })

    # Method rows — ensemble across seeds
    for method_name, bt_result in bootstrap_results.items():
        pooled = bt_result.get('pooled', {})
        if not pooled:
            continue

        # Ensemble per-fold stats
        ens_per_fold = pooled.get('ensemble_per_fold', {})
        ens_aucs = [v['auc_ensemble'] for v in ens_per_fold.values()]
        ens_mean = np.mean(ens_aucs) if ens_aucs else 0
        ens_std = np.std(ens_aucs, ddof=1) if len(ens_aucs) > 1 else 0
        ens_min = np.min(ens_aucs) if ens_aucs else 0

        # Cross-seed stats
        seed_aucs = []
        for sr in bt_result.get('seeds', []):
            if sr.get('mean_auc') is not None:
                seed_aucs.append(sr['mean_auc'])
        seed_mean = np.mean(seed_aucs) if seed_aucs else ens_mean
        seed_std = np.std(seed_aucs, ddof=1) if len(seed_aucs) > 1 else 0

        delta = pooled.get('mean_delta', 0)
        ci_str = f"[{pooled.get('ci_95_lower', 0):+.4f}, {pooled.get('ci_95_upper', 0):+.4f}]"
        p_str = f"{pooled.get('p_value', 1):.4f}"
        sig = '*' if pooled.get('significant', False) else ''

        rows.append({
            'Method': f'{method_name}{sig}',
            'Ensemble PR-AUC': f"{ens_mean:.4f}",
            'Seed Mean±Std': f"{seed_mean:.4f}±{seed_std:.4f}",
            'Min Fold': f"{ens_min:.4f}",
            'Delta vs BL': f"{delta:+.4f}",
            '95% CI': ci_str,
            'p': p_str,
            'N Seeds': pooled.get("n_seeds", 1),
        })

    df = pd.DataFrame(rows)

    # Save as CSV
    df.to_csv(out_dir / "paper_table.csv", index=False)

    # Save as LaTeX
    latex = df.to_latex(index=False, escape=False, column_format='lccccccc')
    (out_dir / "paper_table.tex").write_text(latex)

    # Print
    print("\n" + "=" * 80)
    print("PAPER TABLE: Point Replacement (strict90, LOPO, n_boot=1000)")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    return df


# ═══════════════════════════════════════════════════════════════
# PER-FOLD DETAILED TABLE
# ═══════════════════════════════════════════════════════════════

def generate_per_fold_table(all_preds, bootstrap_results, out_dir):
    """Detailed per-fold breakdown."""
    rows = []
    bl_preds = all_preds.get('BL600d-RF', {}).get('seed0', {})

    for method_name, method_data in all_preds.items():
        for seed_name, seed_preds in method_data.items():
            for fold in EVAL_FOLDS:
                fw = {w: seed_preds[w] for w in seed_preds if w.startswith(fold)}
                if not fw:
                    continue
                y = np.array([v[0] for v in fw.values()])
                s = np.array([v[1] for v in fw.values()])
                if y.sum() == 0 or y.sum() == len(y):
                    continue

                # Baseline for same fold
                bl_fw = {w: bl_preds[w] for w in bl_preds if w.startswith(fold)}
                bl_y = np.array([v[0] for v in bl_fw.values()])
                bl_s = np.array([v[1] for v in bl_fw.values()])

                rows.append({
                    'Method': method_name,
                    'Seed': seed_name,
                    'Fold': fold,
                    'PR-AUC': f"{average_precision_score(y, s):.4f}",
                    'BL PR-AUC': f"{average_precision_score(bl_y, bl_s):.4f}",
                    'Δ': f"{average_precision_score(y, s) - average_precision_score(bl_y, bl_s):+.4f}",
                    'n_pos': int(y.sum()),
                    'n_total': len(y),
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_fold_table.csv", index=False)

    print("\n" + "-" * 80)
    print("PER-FOLD DETAILED TABLE")
    print("-" * 80)
    print(df.to_string(index=False))

    return df


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("REFINED ANALYSIS: BYOL+Fusion vs BL600d-RF")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading predictions...")
    all_preds = load_all_predictions()
    for method, seeds in all_preds.items():
        print(f"  {method}: {len(seeds)} seeds, {sum(len(v) for v in seeds.values())} total predictions")

    # 2. Bootstrap comparisons
    print("\n[2/5] Running window-level paired bootstrap (n_boot=1000)...")
    bootstrap_results = {}
    for method_name in ['BYOL+Fusion', 'MAE+Fusion']:
        if method_name in all_preds:
            print(f"  Comparing {method_name} vs BL600d-RF...")
            bt = multi_seed_bootstrap(all_preds, method_name, n_boot=N_BOOT)
            bootstrap_results[method_name] = bt

            pooled = bt.get('pooled', {})
            if pooled:
                print(f"    Δ = {pooled['mean_delta']:+.4f} "
                      f"[{pooled['ci_95_lower']:+.4f}, {pooled['ci_95_upper']:+.4f}] "
                      f"p = {pooled['p_value']:.4f} "
                      f"({'SIGNIFICANT' if pooled['significant'] else 'n.s.'}) "
                      f"(ensemble of {pooled.get('n_seeds', 1)} seeds, {pooled.get('n_windows', 0)} windows)")
            for sr in bt.get('seeds', []):
                if 'error' in sr:
                    print(f"    {sr['seed']}: ERROR - {sr['error']}")

    # 3. Per-fold PR curves
    print("\n[3/5] Generating per-fold PR curves...")
    plot_per_fold_pr_curves(all_preds, OUT_ROOT / 'plots')

    # 4. Paper table
    print("\n[4/5] Generating paper table...")
    paper_df = generate_paper_table(all_preds, bootstrap_results, OUT_ROOT / 'tables')
    per_fold_df = generate_per_fold_table(all_preds, bootstrap_results, OUT_ROOT / 'tables')

    # 5. Worst-fold case study
    print("\n[5/5] Generating worst-fold case study...")
    case_data = worst_fold_case_study(all_preds, OUT_ROOT / 'case_study')

    # Save full bootstrap results
    with open(OUT_ROOT / 'bootstrap_results.json', 'w') as f:
        json.dump(bootstrap_results, f, indent=2, default=str)

    print("\n" + "="*60)
    print(f"All outputs saved to: {OUT_ROOT}")
    print("  plots/    -> per_fold_pr_curves.png, per_fold_pr_curves.pdf")
    print("  tables/   -> paper_table.csv, paper_table.tex, per_fold_table.csv")
    print("  case_study/ -> case_study_20150611_1.png, case_study_20150611_1.pdf, case_study_20150611_1.json")
    print("  bootstrap_results.json")


if __name__ == '__main__':
    main()
