"""
Fixed per-location normalization with robust clipping.
Addresses: spectral_shape_rolloff features exploding due to near-zero MAD.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")

def per_location_normalize_robust(features_df, min_passes=5, neighbor_radius=50.0, clip_val=10.0):
    """
    Per-location MAD normalization with robust clipping.

    Fix: after normalization, clip values to [-clip_val, clip_val]
    to prevent extreme outliers when MAD ≈ 0.
    """
    df = features_df.copy()
    feat_cols = [c for c in df.columns
                 if c not in ('pass_id', 'center_pos')
                 and df[c].dtype in ('float64', 'float32', 'int64', 'int32')]

    positions = sorted(df['center_pos'].unique())
    grouped = df.groupby('center_pos')

    # Compute per-position stats
    medians = {}
    mads = {}
    pass_counts = {}

    for pos, grp in grouped:
        data = grp[feat_cols].values
        med = np.median(data, axis=0)
        mad = np.median(np.abs(data - med), axis=0) * 1.4826
        medians[pos] = med
        mads[pos] = mad
        pass_counts[pos] = len(grp)

    # Fill sparse positions
    for pos in positions:
        if pass_counts.get(pos, 0) >= min_passes:
            continue
        neighbors = [p for p in positions
                     if abs(p - pos) <= neighbor_radius and pass_counts.get(p, 0) >= min_passes]
        if len(neighbors) >= 2:
            medians[pos] = np.median([medians[p] for p in neighbors], axis=0)
            mads[pos] = np.median([mads[p] for p in neighbors], axis=0)

    # Apply normalization
    feat_arr = df[feat_cols].values
    pos_arr = df['center_pos'].values

    for pos in positions:
        if pos not in medians:
            continue
        mask = pos_arr == pos
        med = medians[pos]
        # Use larger epsilon and clip the result
        mad = np.maximum(mads[pos], 1e-4)  # Larger epsilon (was 1e-8)
        feat_arr[mask] = (feat_arr[mask] - med) / mad

    # CRITICAL FIX: Clip extreme values
    feat_arr = np.clip(feat_arr, -clip_val, clip_val)
    feat_arr = np.nan_to_num(feat_arr, nan=0.0, posinf=0.0, neginf=0.0)

    df[feat_cols] = feat_arr.astype(np.float32)

    # Stats
    n_sparse = sum(1 for p in positions if pass_counts.get(p, 0) < min_passes)
    n_filled = sum(1 for p in positions if pass_counts.get(p, 0) < min_passes and p in medians)
    print(f"  Positions: {len(positions)}, Features: {len(feat_cols)}")
    print(f"  Sparse (<{min_passes}): {n_sparse} (filled: {n_filled})")

    # Verify variance is reasonable
    final_var = np.var(feat_arr, axis=0)
    print(f"  Post-norm var: median={np.median(final_var):.2f}, mean={np.mean(final_var):.2f}, "
          f"max={np.max(final_var):.2f}, features with var>100: {np.sum(final_var>100)}")

    return df


def coral_align(source_df, target_df):
    """CORAL alignment: source -> target covariance."""
    feat_cols = [c for c in source_df.columns
                 if c not in ('pass_id', 'center_pos')
                 and source_df[c].dtype in ('float64', 'float32', 'int64', 'int32')]
    common = sorted(set(feat_cols) & set(target_df.columns))

    X_s = source_df[common].values.astype(np.float64)
    X_t = target_df[common].values.astype(np.float64)

    mean_s = np.mean(X_s, axis=0, keepdims=True)
    mean_t = np.mean(X_t, axis=0, keepdims=True)
    X_s_c = X_s - mean_s
    X_t_c = X_t - mean_t

    cov_s = (X_s_c.T @ X_s_c) / (max(len(X_s_c), 1) - 1)
    cov_t = (X_t_c.T @ X_t_c) / (max(len(X_t_c), 1) - 1)

    reg = 1e-6 * np.eye(len(common))
    eig_s, vec_s = np.linalg.eigh(cov_s + reg)
    eig_t, vec_t = np.linalg.eigh(cov_t + reg)

    sqrt_inv_s = vec_s @ np.diag(1.0 / np.sqrt(np.maximum(eig_s, 1e-10))) @ vec_s.T
    sqrt_t = vec_t @ np.diag(np.sqrt(np.maximum(eig_t, 1e-10))) @ vec_t.T

    X_s_aligned = (X_s_c @ sqrt_inv_s @ sqrt_t + mean_t).astype(np.float32)

    result = source_df.copy()
    result[common] = X_s_aligned
    return result


if __name__ == '__main__':
    import time
    print("=" * 70)
    print("ROBUST PER-LOCATION NORMALIZATION + BIDIRECTIONAL CORAL")
    print("=" * 70)

    # Load raw features
    print("\n[1] Loading raw features...")
    r5_raw = pd.read_parquet(ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3.parquet")
    r8_raw = pd.read_parquet(ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3.parquet")

    # Per-location MAD normalization (with robust clipping)
    print("\n[2] Per-location MAD normalization (robust, clip=10)...")
    print("  R5:")
    r5_norm = per_location_normalize_robust(r5_raw)
    print("  R8:")
    r8_norm = per_location_normalize_robust(r8_raw)

    # Save
    r5_out = ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2.parquet"
    r8_out = ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2.parquet"
    r5_norm.to_parquet(r5_out, index=False)
    r8_norm.to_parquet(r8_out, index=False)
    print(f"  Saved: {r5_out}")
    print(f"  Saved: {r8_out}")

    # Bidirectional CORAL
    print("\n[3] Bidirectional CORAL alignment...")
    t0 = time.time()

    # R5 -> R8 alignment
    r5_coral_58 = coral_align(r5_norm, r8_norm)
    out58 = ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm_v2_coral58.parquet"
    r5_coral_58.to_parquet(out58, index=False)

    # R8 -> R5 alignment
    r8_coral_85 = coral_align(r8_norm, r5_norm)
    out85 = ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm_v2_coral85.parquet"
    r8_coral_85.to_parquet(out85, index=False)

    print(f"  CORAL completed in {time.time()-t0:.1f}s")
    print(f"  Saved: {out58}")
    print(f"  Saved: {out85}")
    print("\nDone.")
