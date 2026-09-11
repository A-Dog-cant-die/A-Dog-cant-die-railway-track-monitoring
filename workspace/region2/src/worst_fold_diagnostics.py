#!/usr/bin/env python3
"""
Worst-Fold Deep Error Analysis — Diagnostic Report
===================================================
For each fault's hardest LOPO fold, produces:
  1. Train vs test feature distribution comparison (top-10 features)
  2. Per-block spatial pattern comparison (600d → 10×60 heatmaps)
  3. Metadata comparison (speed, coverage, date, pass-level)
  4. Prediction-vs-truth scatter per window position
  5. Summary diagnostic table with root-cause hypotheses

Output: multi-page PDF + JSON diagnostic summary
"""

import json, sys, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
ROOT = Path("d:/RAILWAY/workspace/region2")
DATA = ROOT / "data_processed"
EXP_DATA = ROOT / "experiments" / "data"
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/batch_effect")
OUT_DIAG = OUT_ROOT / "diagnostics"
OUT_DIAG.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_FEATURES_TO_PLOT = 10

# Worst folds to analyze
WORST_FOLDS = {
    "point_replacement": {
        "worst_pass": "20150611_1",
        "label_set": "strict90",
        "other_positive_passes": ["20150313_1", "20150507_1", "20150522_1"],
    },
    "expansion_joint_replacement": {
        "worst_pass": "20151001_1",
        "label_set": "strict90",
        "other_positive_passes": ["20150730_1", "20150730_2", "20151008_1", "20151015_1"],
    },
}

# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_all_data():
    """Load features, labels, metadata."""
    X_seq = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float64)
    X_sum = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_summary.npz")['vectors'].astype(np.float64)
    df_meta = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")

    # Merge strict90 labels
    df_labels = pd.read_csv(EXP_DATA / "labels_strict90.csv")
    df_lbl_ws = df_labels[df_labels['window_size'] == 250].copy()
    df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
    df_meta['center_rounded'] = df_meta['center_pos'].round(3)
    df_meta = df_meta.merge(
        df_lbl_ws[['pass_id', 'center_rounded', 'label', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_meta['label'] = df_meta['label'].fillna(0).astype(int)
    df_meta['maintenance_type'] = df_meta['maintenance_type'].fillna('none')

    # L0 pass stats for speed/coverage metadata
    df_pass = pd.read_csv(DATA / "L0_pass_stats.csv")

    return X_seq, X_sum, df_meta, df_pass


def get_fault_subset(df_meta, fault_type):
    """Get positive and negative indices for a fault type."""
    pos_mask = df_meta['maintenance_type'] == fault_type
    neg_mask = df_meta['maintenance_type'] == 'none'
    pos_idx = np.where(pos_mask.values)[0]
    neg_idx = np.where(neg_mask.values)[0]

    # Balanced sampling
    n_pos = len(pos_idx)
    n_neg = min(n_pos * 3, len(neg_idx))
    rng = np.random.RandomState(RANDOM_SEED)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    all_idx = np.concatenate([pos_idx, neg_sampled])

    meta_sub = df_meta.iloc[all_idx].copy()
    y = np.array([1] * n_pos + [0] * n_neg, dtype=int)
    return meta_sub, y, all_idx, n_pos, n_neg


# ═══════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE (quick RF on all training data)
# ═══════════════════════════════════════════════════════════════

def get_top_features(X, y, groups, n_top=10):
    """Train a quick RF and return indices of top-n important features."""
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample',
                                random_state=42, n_jobs=-1, max_depth=12)
    rf.fit(X, y)
    importances = rf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:n_top]
    return top_idx, importances[top_idx]


# ═══════════════════════════════════════════════════════════════
# DIAGNOSTIC PLOTS PER FAULT
# ═══════════════════════════════════════════════════════════════

def diagnose_fault(pdf, fault_type, config, X_seq, X_sum, df_meta, df_pass):
    """Generate diagnostic pages for one fault's worst fold."""
    worst_pass = config["worst_pass"]
    other_passes = config["other_positive_passes"]

    meta_sub, y, all_idx, n_pos, n_neg = get_fault_subset(df_meta, fault_type)

    # Per-pass centering on 600d
    X_blocks = X_seq[all_idx].reshape(len(all_idx), 10, 60).copy()
    pass_ids = meta_sub['pass_id'].values
    for pid in np.unique(pass_ids):
        pm = pass_ids == pid
        if pm.sum() > 1:
            X_blocks[pm] -= X_blocks[pm].mean(axis=0, keepdims=True)
    X_flat = X_blocks.reshape(len(X_blocks), -1)

    # Split train/test
    test_mask = pass_ids == worst_pass
    train_mask = ~test_mask

    X_train = X_flat[train_mask]
    y_train = y[train_mask]
    X_test = X_flat[test_mask]
    y_test = y[test_mask]
    meta_test = meta_sub[test_mask]

    n_pos_test = int(y_test.sum())
    n_neg_test = int((y_test == 0).sum())

    # Get top features from training data
    top_idx, top_imp = get_top_features(X_train, y_train, pass_ids[train_mask], N_FEATURES_TO_PLOT)

    # ═══════════════════════════════════════════════════════
    # PAGE 1: Overview + Feature Distributions
    # ═══════════════════════════════════════════════════════
    fig = plt.figure(figsize=(16, 22))
    gs = GridSpec(5, 2, figure=fig, hspace=0.4, wspace=0.3)

    # -- Title --
    fig.suptitle(f"Worst-Fold Diagnostic: {fault_type} | Test Pass: {worst_pass}\n"
                 f"Train: {X_train.shape[0]} windows ({n_pos - n_pos_test} pos) | "
                 f"Test: {X_test.shape[0]} windows ({n_pos_test} pos, {n_neg_test} neg)",
                 fontsize=13, fontweight='bold', y=0.98)

    # -- A1: Feature importance bar --
    ax_imp = fig.add_subplot(gs[0, :])
    feat_labels = [f"F{i}" for i in top_idx]
    colors_imp = ['#d62728' if imp > np.median(top_imp) else '#1f77b4' for imp in top_imp]
    ax_imp.barh(range(len(top_idx)), top_imp[::-1], color=colors_imp[::-1])
    ax_imp.set_yticks(range(len(top_idx)))
    ax_imp.set_yticklabels(feat_labels[::-1])
    ax_imp.set_xlabel('Feature Importance')
    ax_imp.set_title(f'Top {N_FEATURES_TO_PLOT} RF Feature Importances (trained on non-{worst_pass} passes)')

    # -- B1-B5: Train vs test distributions for top 5 features --
    for i in range(5):
        row, col = 1 + i // 3, i % 3
        if col >= 2:  # adjust for 2-col layout
            row += (i // 2)
            col = i % 2
        ax = fig.add_subplot(gs[1 + i // 2, i % 2]) if i < 4 else fig.add_subplot(gs[3, i % 2])
        # Re-map for 5 plots
        if i < 2:
            ax = fig.add_subplot(gs[1, i])
        elif i < 4:
            ax = fig.add_subplot(gs[2, i - 2])
        else:
            ax = fig.add_subplot(gs[3, 0])

    # Redo with simpler layout
    plt.close(fig)

    fig = plt.figure(figsize=(18, 24))
    fig.suptitle(f"Worst-Fold Diagnostic: {fault_type} | Test: {worst_pass}\n"
                 f"Train={X_train.shape[0]}w ({(n_pos-n_pos_test)}pos/{n_neg-n_neg_test}neg) | "
                 f"Test={X_test.shape[0]}w ({n_pos_test}pos/{n_neg_test}neg) | "
                 f"Other pos passes: {', '.join(other_passes[:3])}",
                 fontsize=11, fontweight='bold', y=0.99)

    # Row 1: Feature importance
    ax_imp = fig.add_subplot(6, 2, (1, 2))
    ax_imp.barh(range(len(top_idx)), top_imp[::-1], color=plt.cm.RdYlGn(top_imp[::-1] / top_imp.max()))
    ax_imp.set_yticks(range(len(top_idx)))
    ax_imp.set_yticklabels([f"F{i} (idx={i})" for i in top_idx[::-1]])
    ax_imp.set_xlabel('Importance')
    ax_imp.set_title('Top-10 RF Feature Importances')

    # Rows 2-6: Train vs Test distributions for top 5 features
    for i in range(5):
        fidx = top_idx[i]
        ax = fig.add_subplot(6, 2, 3 + i)

        # Train: positive vs negative
        train_pos = X_train[y_train == 1, fidx]
        train_neg = X_train[y_train == 0, fidx]
        test_pos = X_test[y_test == 1, fidx]
        test_neg = X_test[y_test == 0, fidx]

        bins = np.linspace(
            min(np.percentile(X_train[:, fidx], 0.5), np.percentile(X_test[:, fidx], 0.5)),
            max(np.percentile(X_train[:, fidx], 99.5), np.percentile(X_test[:, fidx], 99.5)),
            40
        )

        ax.hist(train_pos, bins=bins, alpha=0.5, label='Train Pos', color='#1f77b4', density=True)
        ax.hist(train_neg, bins=bins, alpha=0.3, label='Train Neg', color='#ff7f0e', density=True)
        ax.hist(test_pos, bins=bins, alpha=0.6, label='Test Pos', color='#2ca02c', density=True, histtype='step', linewidth=2)
        ax.hist(test_neg, bins=bins, alpha=0.6, label='Test Neg', color='#d62728', density=True, histtype='step', linewidth=2)

        # KS statistic: test pos vs train pos
        from scipy.stats import ks_2samp
        if len(test_pos) > 0 and len(train_pos) > 0:
            ks_pos, p_pos = ks_2samp(train_pos, test_pos)
        else:
            ks_pos, p_pos = 0, 1

        ax.set_title(f'F{fidx} (imp={top_imp[i]:.3f}) | KS(train_pos,test_pos)={ks_pos:.2f} p={p_pos:.3f}',
                     fontsize=9)
        ax.legend(fontsize=7, loc='upper right')
        ax.set_ylabel('Density', fontsize=8)

    # Row 7-8: Spatial pattern comparison
    # Reshape features to 10 blocks x 60 features for visualization
    ax_spatial = fig.add_subplot(6, 1, 6)
    # Average per-block feature magnitude for train vs test positives
    X_tr_blocks = X_train.reshape(len(X_train), 10, 60)
    X_te_blocks = X_test.reshape(len(X_test), 10, 60)

    train_pos_blocks = X_tr_blocks[y_train == 1].mean(axis=0)  # (10, 60)
    test_pos_blocks = X_te_blocks[y_test == 1].mean(axis=0)

    # Per-block mean absolute deviation from overall mean
    overall_mean = np.concatenate([train_pos_blocks, test_pos_blocks], axis=0).mean(axis=0)
    train_dev = np.abs(train_pos_blocks - overall_mean).mean(axis=1)  # (10,)
    test_dev = np.abs(test_pos_blocks - overall_mean).mean(axis=1)

    x = np.arange(10)
    w = 0.35
    ax_spatial.bar(x - w/2, train_dev, w, label='Train Pos (mean of other passes)', color='#1f77b4', alpha=0.7)
    ax_spatial.bar(x + w/2, test_dev, w, label=f'Test Pos ({worst_pass})', color='#d62728', alpha=0.7)
    ax_spatial.set_xlabel('Spatial Block (0=start, 9=end of 250m window)')
    ax_spatial.set_ylabel('Mean |Deviation from Global Mean|')
    ax_spatial.set_title('Per-Block Feature Deviation: Train Pos vs Test Pos')
    ax_spatial.legend(fontsize=8)
    ax_spatial.set_xticks(x)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # PAGE 2: Metadata Analysis + Prediction Scatter
    # ═══════════════════════════════════════════════════════
    fig2 = plt.figure(figsize=(18, 20))
    fig2.suptitle(f"Metadata & Prediction Analysis: {fault_type} | Test: {worst_pass}",
                  fontsize=13, fontweight='bold')

    # -- Metadata table --
    ax_meta = fig2.add_subplot(3, 2, 1)
    ax_meta.axis('off')

    # Gather pass stats
    all_pos_passes = [worst_pass] + [p for p in other_passes if p in df_pass['pass_id'].values]
    meta_rows = []
    for pid in all_pos_passes:
        row = df_pass[df_pass['pass_id'] == pid]
        if len(row) > 0:
            r = row.iloc[0]
            meta_rows.append([
                pid,
                r['date_str'],
                f"{r['mean_speed_mps']:.1f}",
                f"{r['min_speed_mps']:.1f}-{r['max_speed_mps']:.1f}",
                f"{r['coverage_m']:.0f}",
                f"{r['mean_rms']:.4f}",
            ])

    meta_df = pd.DataFrame(meta_rows, columns=['Pass', 'Date', 'Mean Speed\n(m/s)', 'Speed Range\n(m/s)',
                                                'Coverage\n(m)', 'Mean RMS'])
    # Highlight worst pass
    table = ax_meta.table(cellText=meta_df.values, colLabels=meta_df.columns,
                          cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    # Color the worst pass row
    for j in range(len(meta_df.columns)):
        table[(1, j)].set_facecolor('#ffcccc')  # worst pass is first row
    ax_meta.set_title('Pass-Level Metadata Comparison (worst pass highlighted)', fontsize=11, fontweight='bold')

    # -- Speed distribution (all windows in fault zone) --
    ax_speed = fig2.add_subplot(3, 2, 2)
    # We don't have per-window speed, so use pass-level mean speed for context
    speeds = [float(r[0]) for r in df_pass[df_pass['pass_id'].isin(all_pos_passes)][['mean_speed_mps']].values]
    pass_labels = all_pos_passes[:len(speeds)]
    bar_colors = ['#d62728' if p == worst_pass else '#1f77b4' for p in pass_labels]
    ax_speed.bar(range(len(speeds)), speeds, color=bar_colors, alpha=0.7)
    ax_speed.set_xticks(range(len(speeds)))
    ax_speed.set_xticklabels([p.split('_')[0] for p in pass_labels], rotation=45, fontsize=7)
    ax_speed.set_ylabel('Mean Speed (m/s)')
    ax_speed.set_title('Per-Pass Mean Speed Comparison')
    for i, s in enumerate(speeds):
        ax_speed.text(i, s + 0.1, f'{s:.1f}', ha='center', fontsize=8)

    # -- Prediction vs center_pos scatter --
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score
    ax_pred = fig2.add_subplot(3, 1, 2)

    # Quick LOPO-style RF fit (train on all except worst_pass)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=500, class_weight='balanced_subsample',
                                random_state=42, n_jobs=-1, max_depth=12)
    rf.fit(X_tr_s, y_train)
    y_prob = rf.predict_proba(X_te_s)[:, 1]
    ap_score = average_precision_score(y_test, y_prob)

    # Scatter: center_pos vs pred_prob, colored by true label
    center_positions = meta_test['center_pos'].values
    colors_true = ['#d62728' if lbl == 1 else '#1f77b4' for lbl in y_test]
    ax_pred.scatter(center_positions[y_test == 0], y_prob[y_test == 0],
                    c='#1f77b4', alpha=0.6, s=40, label='True Negative', edgecolors='none')
    ax_pred.scatter(center_positions[y_test == 1], y_prob[y_test == 1],
                    c='#d62728', alpha=0.8, s=60, label='True Positive', edgecolors='black', linewidth=0.5)
    ax_pred.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax_pred.set_xlabel('Center Position (m)')
    ax_pred.set_ylabel('Predicted Probability')
    ax_pred.set_title(f'Predictions on {worst_pass}: PR-AUC={ap_score:.4f}')
    ax_pred.legend(fontsize=8)

    # -- Confusion matrix by spatial zone --
    ax_cm = fig2.add_subplot(3, 2, 5)
    # Split into 3 spatial zones
    pos_sorted = np.sort(center_positions)
    z1 = pos_sorted[len(pos_sorted)//3]
    z2 = pos_sorted[2*len(pos_sorted)//3]
    zones = ['Start', 'Middle', 'End']
    zone_data = []
    for zi, (lo, hi) in enumerate([(center_positions.min(), z1), (z1, z2), (z2, center_positions.max())]):
        zm = (center_positions >= lo) & (center_positions < hi)
        n_correct = ((y_prob[zm] > 0.5) == (y_test[zm] == 1)).sum()
        n_total = zm.sum()
        n_pos_zone = (y_test[zm] == 1).sum()
        zone_data.append([zones[zi], f'{lo:.0f}-{hi:.0f}', n_total, n_pos_zone,
                         f'{n_correct/n_total:.2%}' if n_total > 0 else '-'])

    ax_cm.axis('off')
    cm_table = ax_cm.table(cellText=zone_data,
                           colLabels=['Zone', 'Range (m)', 'N Windows', 'N Pos', 'Accuracy'],
                           cellLoc='center', loc='center')
    cm_table.auto_set_font_size(False)
    cm_table.set_fontsize(8)
    ax_cm.set_title('Prediction Accuracy by Spatial Zone', fontsize=10, fontweight='bold')

    # -- Feature deviation summary --
    ax_dev = fig2.add_subplot(3, 2, 6)
    # Per-feature deviation of test from train (for top features)
    train_means = X_train.mean(axis=0)
    train_stds = X_train.std(axis=0) + 1e-8
    test_zscore = np.abs((X_test.mean(axis=0) - train_means) / train_stds)

    ax_dev.bar(range(len(top_idx)), test_zscore[top_idx], color=['#d62728' if z > 2 else '#ff7f0e' if z > 1 else '#1f77b4' for z in test_zscore[top_idx]])
    ax_dev.axhline(y=2, color='red', linestyle='--', alpha=0.5, label='|Z|=2 (p≈0.05)')
    ax_dev.set_xticks(range(len(top_idx)))
    ax_dev.set_xticklabels([f'F{i}' for i in top_idx], rotation=45, fontsize=8)
    ax_dev.set_ylabel('|Z-score| (Test vs Train Mean)')
    ax_dev.set_title('Top Feature Distribution Shift (Test vs Train)')
    ax_dev.legend(fontsize=8)

    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    pdf.savefig(fig2, dpi=150)
    plt.close(fig2)

    # ═══════════════════════════════════════════════════════
    # PAGE 3: Per-block heatmaps (600d positive windows only)
    # ═══════════════════════════════════════════════════════
    fig3, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig3.suptitle(f"Per-Block Feature Heatmaps: {fault_type} | {worst_pass}", fontsize=13, fontweight='bold')

    # Train positive mean pattern
    im1 = axes[0, 0].imshow(train_pos_blocks.T, aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[0, 0].set_title(f'Train Pos Mean Pattern (n={int(y_train.sum())})')
    axes[0, 0].set_xlabel('Block')
    axes[0, 0].set_ylabel('Feature (0-59)')
    plt.colorbar(im1, ax=axes[0, 0])

    # Test positive mean pattern
    im2 = axes[0, 1].imshow(test_pos_blocks.T, aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[0, 1].set_title(f'Test Pos Mean Pattern ({worst_pass}, n={n_pos_test})')
    axes[0, 1].set_xlabel('Block')
    axes[0, 1].set_ylabel('Feature (0-59)')
    plt.colorbar(im2, ax=axes[0, 1])

    # Difference
    im3 = axes[1, 0].imshow((test_pos_blocks - train_pos_blocks).T, aspect='auto', cmap='RdBu_r', interpolation='nearest')
    axes[1, 0].set_title('Difference (Test - Train)')
    axes[1, 0].set_xlabel('Block')
    axes[1, 0].set_ylabel('Feature (0-59)')
    plt.colorbar(im3, ax=axes[1, 0])

    # Block-wise correlation between train and test patterns
    block_corr = np.array([np.corrcoef(train_pos_blocks[b], test_pos_blocks[b])[0, 1] for b in range(10)])
    axes[1, 1].bar(range(10), block_corr, color=['#d62728' if c < 0.5 else '#1f77b4' for c in block_corr])
    axes[1, 1].axhline(y=0, color='gray', linestyle='--')
    axes[1, 1].axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='weak threshold')
    axes[1, 1].set_xlabel('Block')
    axes[1, 1].set_ylabel('Pearson r (Train vs Test Pos Pattern)')
    axes[1, 1].set_title('Per-Block Pattern Similarity')
    axes[1, 1].legend(fontsize=8)

    fig3.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig3, dpi=150)
    plt.close(fig3)

    # ═══════════════════════════════════════════════════════
    # Compile diagnostic summary
    # ═══════════════════════════════════════════════════════
    n_low_corr_blocks = int(np.sum(block_corr < 0.5))
    n_high_z_features = int(np.sum(test_zscore[top_idx] > 2))

    # Speed analysis
    worst_speed = df_pass[df_pass['pass_id'] == worst_pass]['mean_speed_mps'].values
    other_speeds = df_pass[df_pass['pass_id'].isin(other_passes)]['mean_speed_mps'].values
    worst_speed_val = float(worst_speed[0]) if len(worst_speed) > 0 else None
    other_speed_mean = float(np.mean(other_speeds)) if len(other_speeds) > 0 else None
    speed_diff_pct = ((worst_speed_val - other_speed_mean) / other_speed_mean * 100) if worst_speed_val and other_speed_mean else None

    summary = {
        'fault_type': fault_type,
        'worst_pass': worst_pass,
        'n_train_windows': len(X_train),
        'n_test_windows': len(X_test),
        'n_pos_test': n_pos_test,
        'pr_auc': float(ap_score),
        'top_features': [int(i) for i in top_idx],
        'top_importances': [float(i) for i in top_imp],
        'n_features_with_high_shift': n_high_z_features,
        'fraction_high_shift': float(n_high_z_features / N_FEATURES_TO_PLOT),
        'n_low_corr_blocks': n_low_corr_blocks,
        'worst_pass_mean_speed': worst_speed_val,
        'other_passes_mean_speed': other_speed_mean,
        'speed_diff_pct': speed_diff_pct,
        'diagnostic_hypotheses': [],
    }

    # Generate hypotheses
    if n_high_z_features >= 3:
        summary['diagnostic_hypotheses'].append(
            f"FEATURE_SHIFT: {n_high_z_features}/{N_FEATURES_TO_PLOT} top features have |Z|>2 between train and test. "
            "Test pass has systematically different feature distributions — possible sensor degradation or different operating conditions.")
    if n_low_corr_blocks >= 3:
        summary['diagnostic_hypotheses'].append(
            f"SPATIAL_MISMATCH: {n_low_corr_blocks}/10 blocks have low correlation (r<0.5) between test and train positive patterns. "
            "Fault signature may appear at different spatial locations in this pass — check GPS alignment.")
    if speed_diff_pct and abs(speed_diff_pct) > 20:
        summary['diagnostic_hypotheses'].append(
            f"SPEED_ANOMALY: Worst pass speed ({worst_speed_val:.1f} m/s) deviates {speed_diff_pct:+.0f}% from other passes ({other_speed_mean:.1f} m/s). "
            "Speed-dependent features may not generalize — consider speed correction or speed-binned modeling.")
    if n_pos_test <= 5:
        summary['diagnostic_hypotheses'].append(
            f"FEW_POSITIVES: Only {n_pos_test} positive windows in test pass. "
            "PR-AUC estimate is noisy — a single misclassified window has large impact.")
    if not summary['diagnostic_hypotheses']:
        summary['diagnostic_hypotheses'].append(
            "NO_CLEAR_CAUSE: No single factor explains the low PR-AUC. "
            "Likely combination of subtle distribution shifts and limited positive samples.")

    return summary


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    X_seq, X_sum, df_meta, df_pass = load_all_data()

    pdf_path = OUT_DIAG / "worst_fold_diagnostics.pdf"
    pdf = PdfPages(pdf_path)
    all_summaries = []

    for fault_type, config in WORST_FOLDS.items():
        print(f"\n{'='*60}")
        print(f"Analyzing: {fault_type} -> {config['worst_pass']}")
        print(f"{'='*60}")

        summary = diagnose_fault(pdf, fault_type, config, X_seq, X_sum, df_meta, df_pass)
        all_summaries.append(summary)

        print(f"  PR-AUC on worst fold: {summary['pr_auc']:.4f}")
        print(f"  Top features: {summary['top_features'][:5]}")
        print(f"  Features with |Z|>2: {summary['n_features_with_high_shift']}/{N_FEATURES_TO_PLOT}")
        print(f"  Low-corr blocks: {summary['n_low_corr_blocks']}/10")
        if summary['speed_diff_pct']:
            print(f"  Speed diff: {summary['speed_diff_pct']:+.0f}%")
        print(f"  Hypotheses:")
        for h in summary['diagnostic_hypotheses']:
            print(f"    - {h[:120]}...")

    pdf.close()
    print(f"\nPDF saved: {pdf_path}")

    # Save summary JSON
    summary_path = OUT_DIAG / "worst_fold_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(all_summaries, f, indent=2, default=str)
    print(f"Summary saved: {summary_path}")

    # Print final recommendations
    print("\n" + "="*60)
    print("ROOT-CAUSE HYPOTHESES & RECOMMENDATIONS")
    print("="*60)
    for s in all_summaries:
        print(f"\n{s['fault_type']} | Worst: {s['worst_pass']} | PR-AUC={s['pr_auc']:.4f}")
        for i, h in enumerate(s['diagnostic_hypotheses']):
            print(f"  [{i+1}] {h}")


if __name__ == "__main__":
    main()
