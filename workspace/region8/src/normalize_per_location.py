"""
Per-location normalization for cross-region generalization.

Methods:
  1. Speed compensation (vibration ∝ exp(k*v))
  2. Per-location MAD normalization (remove track geometry fingerprint)
  3. CORAL covariance alignment (cross-domain distribution matching)

First principles:
  - Track geometry (curves, switches) produces location-specific vibration patterns
    that are CONSISTENT across passes → captured by per-location median
  - Degradation produces DEVIATIONS from the normal pattern → preserved after subtraction
  - Different regions have different geometry → per-region independent normalization
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")

# ── Speed estimation from pass metadata ──
def estimate_pass_speeds(features_df, region=5):
    """Estimate average speed per pass from GPS mileage range and timestamp data."""
    # Fallback: use the spatial extent of windows / typical recording time
    # More accurate: load GPS data, but this is a reasonable proxy
    passes = features_df.groupby('pass_id')
    speeds = {}
    for pid, grp in passes:
        pos_range = grp['center_pos'].max() - grp['center_pos'].min()  # meters
        # Estimate time from pass duration in GPS (not available in features)
        # Use rough estimate: region 8 passes ~5-15 min, region 5 ~3-10 min
        # Better: compute from GPS data timestamps
        speeds[pid] = pos_range  # Will be replaced with actual speed
    return speeds


def speed_compensate(features_df, region=5):
    """
    Speed compensation: normalize vibration energy by estimated speed.
    a_comp = a_raw * exp(k * v_ref) / exp(k * v_actual)

    Uses GPS-derived speed from pass metadata.
    For now: estimate speed as distance_covered / recording_duration.
    """
    # Load GPS-derived speed data if available, else estimate
    feat_cols = [c for c in features_df.columns if c not in ('pass_id', 'center_pos')]

    # For each pass, compute mean feature energy as speed proxy
    # and normalize to a common reference
    df = features_df.copy()

    for pid in df['pass_id'].unique():
        mask = df['pass_id'] == pid
        pass_data = df.loc[mask, feat_cols].values

        # Compute per-pass RMS energy (proxy for speed)
        pass_rms = np.sqrt(np.mean(pass_data ** 2))
        if pass_rms < 1e-10:
            continue

        # Normalize to global median RMS
        # This is a simplified speed compensation — removes pass-level energy variation
        # More accurate version would use actual GPS speed
        scale_factor = 1.0  # Will be calibrated

    return df


def per_location_normalize(features_df, min_passes=5, neighbor_radius=50.0):
    """
    Per-location MAD normalization.

    For each (center_pos, feature_col):
        median = median of all passes at this position
        mad = median absolute deviation
        z = (x - median) / (mad + eps)

    This removes the track geometry fingerprint while preserving
    pass-specific deviations (degradation signals).

    For positions with < min_passes: use neighboring positions (±neighbor_radius meters).

    Returns:
        normalized_df: same shape as input
        stats: dict with median and mad for each position
    """
    # Exclude non-numeric columns from feature normalization
    df = features_df.copy()
    feat_cols = [c for c in df.columns
                 if c not in ('pass_id', 'center_pos')
                 and df[c].dtype in ('float64', 'float32', 'int64', 'int32')]

    positions = sorted(df['center_pos'].unique())
    pos_to_idx = {p: i for i, p in enumerate(positions)}

    print(f"  Positions: {len(positions)}, Features: {len(feat_cols)}")

    # Group by center_pos, compute median and MAD
    grouped = df.groupby('center_pos')

    # Pre-compute stats per position
    medians = {}  # position -> array of shape (n_features,)
    mads = {}
    pass_counts = {}

    for pos, grp in grouped:
        data = grp[feat_cols].values  # (n_passes, n_features)
        med = np.median(data, axis=0)
        # MAD = median(|x - median|) * 1.4826 (to match std for normal dist)
        mad = np.median(np.abs(data - med), axis=0) * 1.4826
        medians[pos] = med
        mads[pos] = mad
        pass_counts[pos] = len(grp)

    # Fill sparse positions with neighbor median
    for pos in positions:
        if pass_counts.get(pos, 0) >= min_passes:
            continue
        # Find neighbors within radius
        neighbors = [p for p in positions
                     if abs(p - pos) <= neighbor_radius and pass_counts.get(p, 0) >= min_passes]
        if len(neighbors) >= 2:
            medians[pos] = np.median([medians[p] for p in neighbors], axis=0)
            mads[pos] = np.median([mads[p] for p in neighbors], axis=0)

    # Apply normalization
    feat_arr = df[feat_cols].values
    pos_arr = df['center_pos'].values

    for i, pos in enumerate(positions):
        if pos not in medians:
            continue
        mask = pos_arr == pos
        med = medians[pos]
        mad = np.maximum(mads[pos], 1e-8)  # Avoid division by zero
        feat_arr[mask] = (feat_arr[mask] - med) / mad

    # NaN/Inf cleanup
    feat_arr = np.nan_to_num(feat_arr, nan=0.0, posinf=0.0, neginf=0.0)
    df[feat_cols] = feat_arr

    # Stats
    n_sparse = sum(1 for p in positions if pass_counts.get(p, 0) < min_passes)
    n_filled = sum(1 for p in positions if pass_counts.get(p, 0) < min_passes and p in medians)
    print(f"  Sparse positions (<{min_passes} passes): {n_sparse}, filled via neighbors: {n_filled}")

    return df


def coral_align(source_df, target_df):
    """
    CORAL: align covariance matrices between source and target domains.

    X_aligned = X_source @ cov_source^{-1/2} @ cov_target^{1/2}
    Then add target mean.

    This removes second-order distribution differences between regions.
    """
    feat_cols = [c for c in source_df.columns
                 if c not in ('pass_id', 'center_pos')
                 and source_df[c].dtype in ('float64', 'float32', 'int64', 'int32')]
    common = sorted(set(feat_cols) & set(target_df.columns))

    X_s = source_df[common].values.astype(np.float64)
    X_t = target_df[common].values.astype(np.float64)

    # Center
    mean_s = np.mean(X_s, axis=0)
    mean_t = np.mean(X_t, axis=0)
    X_s_c = X_s - mean_s
    X_t_c = X_t - mean_t

    # Covariance matrices
    cov_s = (X_s_c.T @ X_s_c) / (len(X_s_c) - 1)
    cov_t = (X_t_c.T @ X_t_c) / (len(X_t_c) - 1)

    # Regularize
    reg = 1e-6 * np.eye(len(common))
    cov_s += reg
    cov_t += reg

    # Matrix square root via eigendecomposition
    eig_s, vec_s = np.linalg.eigh(cov_s)
    eig_t, vec_t = np.linalg.eigh(cov_t)

    # sqrt and inv_sqrt
    eig_s_sqrt_inv = np.diag(1.0 / np.sqrt(np.maximum(eig_s, 1e-10)))
    eig_t_sqrt = np.diag(np.sqrt(np.maximum(eig_t, 1e-10)))

    cov_s_sqrt_inv = vec_s @ eig_s_sqrt_inv @ vec_s.T
    cov_t_sqrt = vec_t @ eig_t_sqrt @ vec_t.T

    # Align
    X_s_aligned = X_s_c @ cov_s_sqrt_inv @ cov_t_sqrt + mean_t

    # Update dataframe
    result = source_df.copy()
    result[common] = X_s_aligned.astype(np.float32)

    return result


# ── Main ──
if __name__ == '__main__':
    print("=" * 70)
    print("PER-LOCATION NORMALIZATION FOR CROSS-REGION GENERALIZATION")
    print("=" * 70)

    # Load data
    print("\n[1] Loading features...")
    r5_raw = pd.read_parquet(ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3.parquet")
    r8_raw = pd.read_parquet(ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3.parquet")
    print(f"  R5: {r5_raw.shape}, passes={r5_raw['pass_id'].nunique()}")
    print(f"  R8: {r8_raw.shape}, passes={r8_raw['pass_id'].nunique()}")

    # ── Step 1: Per-location MAD normalization (per region independently) ──
    print("\n[2] Per-location MAD normalization...")
    print("  R5:")
    r5_norm = per_location_normalize(r5_raw)
    print("  R8:")
    r8_norm = per_location_normalize(r8_raw)

    # Save normalized features
    r5_out = ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm.parquet"
    r8_out = ROOT / "workspace/region8/data_processed/features_region8_cochlear_v3_norm.parquet"
    r5_norm.to_parquet(r5_out, index=False)
    r8_norm.to_parquet(r8_out, index=False)
    print(f"  Saved: {r5_out}")
    print(f"  Saved: {r8_out}")

    # ── Step 2: CORAL alignment (optional, R5→R8) ──
    print("\n[3] CORAL alignment (R5 → R8)...")
    r5_coral = coral_align(r5_norm, r8_norm)
    r5_coral_out = ROOT / "workspace/region5/data_processed/features_region5_cochlear_v3_norm_coral.parquet"
    r5_coral.to_parquet(r5_coral_out, index=False)
    print(f"  Saved: {r5_coral_out}")

    print(f"\n{'='*70}")
    print("NORMALIZATION COMPLETE")
    print(f"{'='*70}")
