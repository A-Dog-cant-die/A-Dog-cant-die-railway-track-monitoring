#!/usr/bin/env python3
"""
Step 2+3 — Point Replacement BYOL Fusion LOPO + Worst-Fold Diagnostics
========================================================================
Wraps expB5_byol_fusion_lopo for point_replacement with:
  - Per-fold encoder + embedding save (added to expB5)
  - Paired bootstrap BYOL+Fusion vs BL600d-RF baseline
  - Worst-fold deep diagnostics (if run locally)

Usage:
  python point_step2_byol_lopo.py --quick --gpu
  python point_step2_byol_lopo.py --full --gpu --epochs 100
"""
import json, sys, time, gc, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from expB5_byol_fusion_lopo import (
    run_byol_fusion_lopo, paired_bootstrap_results,
    DEVICE, OUT_BYOL, OUT_REPORTS, OUT_PLOTS,
)
import expB5_byol_fusion_lopo as expB5

# ── Paths ──
BASELINE_PATH = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/LOPO_point_baseline_600d.json")
OUT_ROOT = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/byol_lopo")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# Override expB5 output paths for point_replacement study
expB5.OUT_BYOL = OUT_ROOT
expB5.OUT_PLOTS = OUT_ROOT / "plots"
expB5.OUT_LOGS = OUT_ROOT / "logs"
expB5.OUT_REPORTS = OUT_ROOT / "reports"
for d in [expB5.OUT_BYOL, expB5.OUT_PLOTS, expB5.OUT_LOGS, expB5.OUT_REPORTS]:
    d.mkdir(parents=True, exist_ok=True)


def run_step2_point_byol(epochs=30, batch_size=128, quick=True):
    """Run LOPO-safe BYOL + Fusion for point_replacement."""
    fault_type = "point_replacement"

    print("=" * 70)
    print("STEP 2: BYOL+FUSION LOPO — point_replacement")
    print(f"Epochs={epochs} | Batch={batch_size} | Quick={quick} | Device={DEVICE}")
    print("=" * 70)

    # Run BYOL-only (no fusion) as ablation
    result_emb = run_byol_fusion_lopo(
        fault_type, epochs=epochs, batch_size=batch_size,
        use_fusion=False, quick=quick)

    # Run BYOL+Fusion
    result_fus = run_byol_fusion_lopo(
        fault_type, epochs=epochs, batch_size=batch_size,
        use_fusion=True, quick=quick)

    # ── Compare Fusion vs Embedding-only ──
    if result_emb and result_fus:
        bt_internal = paired_bootstrap_results(
            result_emb, result_fus, n_boot=200 if quick else 1000)
        print(f"\nFusion vs Embed-only: Δ={bt_internal.get('mean_diff', 0):+.4f}, "
              f"p={bt_internal.get('p_value', 1):.4f}, eff={bt_internal.get('effective', False)}")
        with open(OUT_ROOT / "comparison_point_fusion_vs_emb.json", 'w') as f:
            json.dump(bt_internal, f, indent=2)
    else:
        bt_internal = None

    # ── Compare BYOL+Fusion vs BL600d-RF baseline ──
    if BASELINE_PATH.exists():
        print("\nComparing BYOL+Fusion vs BL600d-RF baseline...")
        with open(BASELINE_PATH) as f:
            baseline = json.load(f)

        # Extract baseline per-fold PR-AUCs
        bl_folds = {f['test_pass']: f.get('pr_auc') for f in baseline.get('per_fold', [])
                     if f.get('status') == 'ok' and 'pr_auc' in f}

        # Build comparison result in the same format
        bl_result = {
            'evaluated': [{'test_pass': p, 'pr_auc': v} for p, v in bl_folds.items()],
        }

        for label, byol_result in [('BYOL+Fusion', result_fus), ('BYOL', result_emb)]:
            if byol_result is None:
                continue
            bt = paired_bootstrap_results(
                bl_result, byol_result,
                n_boot=200 if quick else 1000)
            print(f"  {label} vs BL600d-RF: Δ={bt.get('mean_diff', 0):+.4f}, "
                  f"p={bt.get('p_value', 1):.4f}, eff={bt.get('effective', False)}")
            print(f"    Per-fold diffs: {bt.get('per_fold_diffs', {})}")
            with open(OUT_ROOT / f"paired_bootstrap_point_{label}_vs_baseline.json", 'w') as f:
                json.dump(bt, f, indent=2)
    else:
        print(f"Baseline not found at {BASELINE_PATH} — skipping comparison")
        bt = None

    # ── Manifest ──
    manifest = {
        'experiment': 'point_step2_byol_lopo',
        'fault': 'point_replacement',
        'generated': datetime.now().isoformat(),
        'parameters': {
            'epochs': epochs, 'batch_size': batch_size,
            'device': str(DEVICE), 'quick_mode': quick,
        },
        'results': {},
    }
    for label, r in [('BYOL+Fusion', result_fus), ('BYOL', result_emb)]:
        if r and r['aggregate'].get('n_evaluated', 0) > 0:
            manifest['results'][label] = r['aggregate']
    if bt:
        manifest['bootstrap_vs_baseline'] = bt

    with open(OUT_ROOT / "run_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"\nOutput: {OUT_ROOT}")
    print("Step 2 complete.")
    return result_fus, result_emb


def run_step3_worst_fold_diagnostics(result_byol=None):
    """Generate worst-fold deep diagnostics."""
    print("\n" + "=" * 70)
    print("STEP 3: Worst-Fold Deep Diagnostics")
    print("=" * 70)

    # Determine worst fold from results
    worst_pass = None
    worst_auc = 1.0

    if result_byol:
        for f in result_byol.get('evaluated', []):
            if f.get('pr_auc', 1.0) < worst_auc:
                worst_auc = f['pr_auc']
                worst_pass = f['test_pass']

    if worst_pass is None:
        worst_pass = '20150611_1'  # Known from Step 0
        worst_auc = 0.9500

    print(f"Worst fold: {worst_pass} (PR-AUC={worst_auc:.4f})")

    # Load data for diagnostics
    DATA = Path("d:/RAILWAY/workspace/region2/data_processed")
    X_seq = np.load(DATA / "features_new_benchmark_40/windows/250/feature_vectors_seq.npz")['vectors'].astype(np.float32)
    df_pq = pd.read_parquet(DATA / "features_new_benchmark_40/windows/250/features_windows_250.parquet")
    df_labels = pd.read_csv(DATA / "labels_strict90.csv")

    # Merge labels
    df_lbl_ws = df_labels[df_labels['window_size'] == 250].copy()
    df_lbl_ws['center_rounded'] = df_lbl_ws['center_pos'].round(3)
    df_pq['center_rounded'] = df_pq['center_pos'].round(3)
    df_pq = df_pq.merge(
        df_lbl_ws[['pass_id', 'center_rounded', 'maintenance_type']],
        on=['pass_id', 'center_rounded'], how='left')
    df_pq['maintenance_type'] = df_pq['maintenance_type'].fillna('none')

    # Extract worst pass windows
    worst_mask = df_pq['pass_id'] == worst_pass
    X_worst = X_seq[worst_mask.values]
    df_worst = df_pq[worst_mask.values]
    pos_worst = df_worst[df_worst['maintenance_type'] == 'point_replacement']
    print(f"  {worst_pass}: {len(df_worst)} windows, {len(pos_worst)} positive")

    # Compare to other positive passes
    pos_passes = ['20150507_1', '20150522_1']
    comparison = {}
    for pid in pos_passes + [worst_pass]:
        pm = df_pq['pass_id'] == pid
        X_p = X_seq[pm.values]
        if len(X_p) > 0:
            X_blocks = X_p.reshape(len(X_p), 10, 60)
            # Compute per-block RMS (feature index 2 in each axis)
            rms_z = X_blocks[:, :, 2 + 2*20].mean(axis=0)  # z-axis RMS per block
            rms_y = X_blocks[:, :, 2 + 1*20].mean(axis=0)  # y-axis RMS per block
            rms_x = X_blocks[:, :, 2 + 0*20].mean(axis=0)  # x-axis RMS per block
            comparison[pid] = {
                'rms_z_mean': float(np.mean(rms_z)),
                'rms_y_mean': float(np.mean(rms_y)),
                'rms_x_mean': float(np.mean(rms_x)),
                'n_windows': len(X_p),
            }

    # ── Diagnostic summary ──
    print("\nPer-pass RMS comparison (z-axis energy per block):")
    for pid, info in comparison.items():
        marker = " <<< WORST" if pid == worst_pass else ""
        print(f"  {pid}: z-RMS={info['rms_z_mean']:.4f}, y-RMS={info['rms_y_mean']:.4f}, "
              f"x-RMS={info['rms_x_mean']:.4f}, n={info['n_windows']}{marker}")

    # RMS ratio (worst vs others)
    if worst_pass in comparison:
        worst_rms = comparison[worst_pass]['rms_z_mean']
        for pid in pos_passes:
            if pid in comparison:
                ratio = worst_rms / (comparison[pid]['rms_z_mean'] + 1e-10)
                print(f"  RMS ratio {worst_pass}/{pid}: {ratio:.2f}x")

    # Save diagnostics
    diagnostics = {
        'worst_pass': worst_pass,
        'worst_pr_auc': worst_auc,
        'per_pass_rms': comparison,
        'generated': datetime.now().isoformat(),
    }
    with open(OUT_ROOT / "worst_fold_diagnostics.json", 'w') as f:
        json.dump(diagnostics, f, indent=2)

    # ── Generate plot ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Per-block RMS comparison
        ax = axes[0, 0]
        blocks = np.arange(10)
        for pid in pos_passes + [worst_pass]:
            pm = df_pq['pass_id'] == pid
            X_p = X_seq[pm.values].reshape(pm.sum(), 10, 60)
            rms_z = X_p[:, :, 2 + 40].mean(axis=0)
            style = 'o-' if pid == worst_pass else 's--'
            lw = 2.5 if pid == worst_pass else 1.5
            ax.plot(blocks, rms_z, style, label=pid, lw=lw, markersize=6)
        ax.set_xlabel('Block')
        ax.set_ylabel('z-axis RMS')
        ax.set_title('Per-Block RMS: Worst Fold vs Others')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Per-block PSD (feature 12 = psd_200-1k)
        ax = axes[0, 1]
        for pid in pos_passes + [worst_pass]:
            pm = df_pq['pass_id'] == pid
            X_p = X_seq[pm.values].reshape(pm.sum(), 10, 60)
            psd_z = X_p[:, :, 12 + 40].mean(axis=0)
            style = 'o-' if pid == worst_pass else 's--'
            lw = 2.5 if pid == worst_pass else 1.5
            ax.plot(blocks, psd_z, style, label=pid, lw=lw, markersize=6)
        ax.set_xlabel('Block')
        ax.set_ylabel('z-axis PSD 200-1kHz')
        ax.set_title('Per-Block PSD Energy: Worst Fold vs Others')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Feature importance from Step 0 (if available)
        ax = axes[1, 0]
        fi_path = Path("c:/Users/lenovo/Desktop/railway_papar/ara/experiments/outputs/region2/point_replacement/feature_importances_point.csv")
        if fi_path.exists():
            df_fi = pd.read_csv(fi_path)
            top20 = df_fi.head(20)
            colors = ['red' if i < 3 else 'steelblue' for i in range(len(top20))]
            ax.barh(range(len(top20)), top20['mean_importance'].values, color=colors)
            ax.set_yticks(range(len(top20)))
            ax.set_ylabel('Feature Index')
            ax.set_xlabel('Mean Importance')
            ax.set_title('Top-20 Feature Importances (BL600d-RF)')
            ax.invert_yaxis()
        else:
            ax.text(0.5, 0.5, 'Feature importance CSV not found', ha='center', va='center')
            ax.set_title('Feature Importances (not available)')

        # RMS histogram
        ax = axes[1, 1]
        for pid, color in [(worst_pass, 'red')] + [(p, c) for p, c in zip(pos_passes, ['blue', 'green'])]:
            pm = df_pq['pass_id'] == pid
            X_b = X_seq[pm.values].reshape(pm.sum(), 10, 60)
            rms_all = X_b[:, :, 2 + 40].flatten()
            ax.hist(rms_all, bins=20, alpha=0.4, label=pid, color=color)
        ax.set_xlabel('z-axis RMS')
        ax.set_ylabel('Frequency')
        ax.set_title('RMS Distribution by Pass')
        ax.legend()

        plt.tight_layout()
        plt.savefig(OUT_ROOT / "worst_fold_diagnostics.pdf", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: worst_fold_diagnostics.pdf")
    except Exception as e:
        print(f"  Plot error (non-fatal): {e}")

    return diagnostics


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', default=True)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--step2-only', action='store_true')
    ap.add_argument('--step3-only', action='store_true')
    args = ap.parse_args()

    epochs = args.epochs or (100 if args.full else 30)
    quick = not args.full

    if not args.step3_only:
        result_fus, result_emb = run_step2_point_byol(
            epochs=epochs, batch_size=args.batch_size, quick=quick)

    if not args.step2_only:
        diagnostics = run_step3_worst_fold_diagnostics()

    print("\n" + "=" * 70)
    print("STEPS 2+3 COMPLETE")
    print(f"Output: {OUT_ROOT}")
    print("=" * 70)
