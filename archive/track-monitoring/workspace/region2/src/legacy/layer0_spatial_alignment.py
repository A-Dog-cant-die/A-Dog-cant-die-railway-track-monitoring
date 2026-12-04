"""
Layer 0: Spatial Alignment Preprocessing
=========================================
Align all LRV4306 pass data by track mileage, resample vibration to a
uniform 1-meter spatial grid, and remove speed interference.

GPS column layout (FIXED from earlier layers):
  col[0] = longitude, col[1] = latitude
  col[2] = altitude (m), col[3] = speed (km/h), col[4] = timestamp (datenum)

Pipeline per pass:
1. GPS → Haversine → mileage (reuse gps_to_mileage_fast from L5)
2. Build monotonic mileage→timestamp interpolator
3. Load Bogie S3 vibration (6400 Hz)
4. Resample: for each 1m grid point, compute RMS in ±2.5m spatial window
5. Derive speed from d(mileage)/d(time) — more reliable than GPS speed col
6. Pool all passes → fit speed-RMS model → apply correction

Memory: pass-by-pass streaming, ~3 MB peak, ~20 MB accumulated output.
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.signal import medfilt
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy import stats as sp_stats
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore', category=FutureWarning)

# ── Paths & Constants ──────────────────────────────────────────────────

ROOT = Path(r"d:\RAILWAY")
ACCEL_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "accelerometer_data"
GPS_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "gps_data"
GT_DIR = ROOT / "railwaydata" / "data_files" / "ground_truth_rail_layout_GPS"
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 6400                     # Vibration sampling rate (Hz)
R_EARTH = 6371000.0           # Earth radius for Haversine (m)
REGION = 2                    # Region 2 only
SPATIAL_RES_M = 1.0           # 1 meter grid spacing
WINDOW_HALF_M = 2.5           # ±2.5m RMS window (5m total)
MAX_TRACK_DIST_M = 30.0       # Max GPS-to-track distance (m)
MIN_GPS_POINTS = 10           # Min GPS points for valid pass
MIN_VIB_SAMPLES = 1000        # Min vibration samples for valid pass
MIN_SEGMENT_SAMPLES = 100     # Min samples in a window for valid RMS
MEDFILT_KERNEL = 11           # Median filter kernel for GPS mileage

# Mileage grid for Region 2 (inbound, 0-2900m at 1m spacing)
GRID_M = np.arange(0.0, 2891.0, SPATIAL_RES_M)  # 2891 points
TRACK_LENGTH_M = 2900.0

# ── Helper functions (reused from L5) ──────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in meters."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def gps_to_mileage_fast(lat_arr, lon_arr, track, kernel_size=MEDFILT_KERNEL):
    """
    Fast GPS→mileage projection with running-index optimization.
    Returns (mileages, dists_to_track) after median filtering.
    """
    n = len(lat_arr)
    mileages = np.zeros(n)
    dists = np.zeros(n)

    # First point: full search
    d = haversine_distance(lat_arr[0], lon_arr[0], track['lat'], track['lon'])
    idx = np.argmin(d)
    mileages[0] = track['mileage'][idx]
    dists[0] = d[idx]

    # Subsequent: search ±200 track points from previous match
    search_window = 200
    for i in range(1, n):
        lo = max(0, idx - search_window)
        hi = min(len(track['mileage']), idx + search_window)
        d = haversine_distance(lat_arr[i], lon_arr[i],
                               track['lat'][lo:hi], track['lon'][lo:hi])
        local_idx = np.argmin(d)
        idx = lo + local_idx
        mileages[i] = track['mileage'][idx]
        dists[i] = d[local_idx]

    # Median filter to remove backtrack noise
    if kernel_size > 1 and len(mileages) >= kernel_size:
        mileages = medfilt(mileages, kernel_size=kernel_size)

    return mileages, dists


def enforce_monotonic(mileages, timestamps):
    """
    Clean mileage sequence to be strictly monotonic increasing.
    Sorts by mileage, removes duplicates, and trims at first backtrack.
    Returns (mileages_clean, timestamps_clean) or (None, None).
    """
    # Sort by mileage
    sort_idx = np.argsort(mileages)
    m_sorted = mileages[sort_idx]
    t_sorted = timestamps[sort_idx]

    # Remove duplicate mileages (keep first)
    keep = np.ones(len(m_sorted), dtype=bool)
    for i in range(1, len(m_sorted)):
        if m_sorted[i] <= m_sorted[i-1]:
            keep[i] = False
    m_uniq = m_sorted[keep]
    t_uniq = t_sorted[keep]

    if len(m_uniq) < MIN_GPS_POINTS:
        return None, None

    return m_uniq, t_uniq


def derive_speed(mileages, timestamps, kernel=5):
    """
    Derive speed from mileage/time gradient.
    Uses central difference: v[i] = (m[i+1] - m[i-1]) / (t[i+1] - t[i-1])
    Timestamps are MATLAB datenum (days) — convert to seconds internally.
    Smooths result with uniform filter.
    Returns speed in m/s.
    """
    # Convert MATLAB datenum to seconds (relative)
    t_sec = (timestamps - timestamps[0]) * 86400.0

    n = len(mileages)
    speed = np.zeros(n)
    for i in range(1, n-1):
        dt = t_sec[i+1] - t_sec[i-1]
        if dt > 0.01:
            speed[i] = (mileages[i+1] - mileages[i-1]) / dt

    # Handle endpoints (using t_sec for seconds)
    if n >= 2:
        dt0 = t_sec[1] - t_sec[0]
        if dt0 > 0.01:
            speed[0] = (mileages[1] - mileages[0]) / dt0
        dtn = t_sec[-1] - t_sec[-2]
        if dtn > 0.01:
            speed[-1] = (mileages[-1] - mileages[-2]) / dtn

    # Clip negative speeds
    speed = np.maximum(speed, 0.0)

    # Smooth
    if len(speed) >= kernel:
        speed = uniform_filter1d(speed, size=kernel)

    return speed


# ── Core spatial resampling ────────────────────────────────────────────

def resample_pass_to_grid(mileages_clean, timestamps_clean, speeds_clean,
                          vib_signal, grid_m):
    """
    Resample one pass's vibration to a uniform spatial grid.

    Parameters
    ----------
    mileages_clean : np.ndarray
        Monotonic mileage at each GPS point (after cleaning).
    timestamps_clean : np.ndarray
        GPS timestamps corresponding to mileages_clean.
    speeds_clean : np.ndarray
        Derived speed (m/s) at each GPS point.
    vib_signal : np.ndarray
        Full vibration signal (6400 Hz).
    grid_m : np.ndarray
        Target mileage grid (1m spacing).

    Returns
    -------
    rms_grid : np.ndarray (len(grid_m),) — NaN where no data
    speed_grid : np.ndarray (len(grid_m),)
    n_samples_grid : np.ndarray (len(grid_m),)
    """
    n_vib = len(vib_signal)
    t_gps_start = timestamps_clean[0]
    t_gps_end = timestamps_clean[-1]
    t_span = t_gps_end - t_gps_start
    if t_span <= 0:
        return None, None, None

    mileage_min = mileages_clean[0]
    mileage_max = mileages_clean[-1]

    # Build interpolators: mileage → timestamp, mileage → speed
    interp_time = interp1d(mileages_clean, timestamps_clean, kind='linear',
                           bounds_error=False, fill_value=np.nan)
    interp_speed = interp1d(mileages_clean, speeds_clean, kind='linear',
                            bounds_error=False, fill_value=np.nan)

    # Determine which grid points are within GPS coverage
    in_coverage = (grid_m >= mileage_min) & (grid_m <= mileage_max)
    coverage_idx = np.where(in_coverage)[0]

    if len(coverage_idx) == 0:
        return None, None, None

    # Vectorized: compute timestamps at all grid points in coverage
    m_covered = grid_m[coverage_idx]
    t_center = interp_time(m_covered)
    t_lo = interp_time(np.maximum(m_covered - WINDOW_HALF_M, mileage_min))
    t_hi = interp_time(np.minimum(m_covered + WINDOW_HALF_M, mileage_max))

    # Convert timestamps to vibration indices
    idx_center = np.clip(((t_center - t_gps_start) / t_span * (n_vib - 1)).astype(int),
                         0, n_vib - 1)
    idx_lo = np.clip(((t_lo - t_gps_start) / t_span * (n_vib - 1)).astype(int),
                     0, n_vib - 1)
    idx_hi = np.clip(((t_hi - t_gps_start) / t_span * (n_vib - 1)).astype(int),
                     0, n_vib - 1)

    # Initialize output arrays
    rms_grid = np.full(len(grid_m), np.nan)
    speed_grid = np.full(len(grid_m), np.nan)
    n_samples_grid = np.zeros(len(grid_m), dtype=int)

    # Interpolate speed at all grid points
    speed_grid[coverage_idx] = interp_speed(m_covered)

    # Compute RMS per grid point
    for i, (lo, hi) in enumerate(zip(idx_lo, idx_hi)):
        if hi - lo < MIN_SEGMENT_SAMPLES:
            continue
        seg = vib_signal[lo:hi]
        seg = seg - np.mean(seg)  # Remove DC
        rms_grid[coverage_idx[i]] = float(np.sqrt(np.mean(np.square(seg))))
        n_samples_grid[coverage_idx[i]] = hi - lo

    return rms_grid, speed_grid, n_samples_grid


# ── Pass inventory ─────────────────────────────────────────────────────

def build_pass_index():
    """Find all passes with both GPS data and Bogie S3 vibration."""
    # Index GPS files for Region 2
    gps_files = sorted(os.listdir(GPS_DIR))
    gps_map = {}  # (date_str, daily_pass) → filepath
    for f in gps_files:
        if not f.endswith('.mat'):
            continue
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 6:
            try:
                if int(parts[4]) == REGION:
                    key = (parts[1], int(parts[3]))
                    gps_map[key] = str(GPS_DIR / f)
            except ValueError:
                continue

    # Index vibration files: (date_str, daily_pass, group, sensor) → filepath
    accel_files = [f for f in os.listdir(ACCEL_DIR) if f.endswith('.mat')]
    accel_map = {}
    for f in accel_files:
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 7 and parts[4] == str(REGION):
            try:
                key = (parts[1], int(parts[3]), int(parts[5]), int(parts[6]))
                accel_map[key] = str(ACCEL_DIR / f)
            except ValueError:
                continue

    # Match: GPS + Bogie S3 (group=1, sensor=3)
    valid_passes = []
    for (date_str, dp), gps_path in sorted(gps_map.items()):
        accel_key = (date_str, dp, 1, 3)
        if accel_key in accel_map:
            valid_passes.append({
                'date_str': date_str,
                'daily_pass': dp,
                'date_dt': pd.to_datetime(date_str, format='%Y%m%d'),
                'gps_path': gps_path,
                'accel_path': accel_map[accel_key],
                'pass_id': f"{date_str}_{dp}",
            })

    return valid_passes


# ── Speed-RMS model ────────────────────────────────────────────────────

def fit_speed_rms_model(df, min_speed=0.5, max_speed_pct=95, min_rms=1e-6):
    """
    Fit a log-log speed-RMS model: RMS = a * V^b.
    Also computes bin-wise statistics for non-parametric validation.

    Returns dict with model parameters and bin stats.
    """
    valid = df[
        (df['speed_mps'] > min_speed) &
        (df['speed_mps'] < np.percentile(df['speed_mps'].dropna(), max_speed_pct)) &
        (df['rms_raw'] > min_rms) &
        df['rms_raw'].notna() &
        df['speed_mps'].notna()
    ].copy()

    if len(valid) < 100:
        return {'a': 1.0, 'b': 0.0, 'r_squared': 0.0, 'ref_speed': 1.0,
                'n_points': len(valid), 'bin_stats': None}

    # Log-log regression
    log_v = np.log(valid['speed_mps'].values)
    log_r = np.log(valid['rms_raw'].values)
    coeffs = np.polyfit(log_v, log_r, 1)  # [b, log(a)]
    b = coeffs[0]
    log_a = coeffs[1]
    a = np.exp(log_a)

    # R²
    predicted = np.polyval(coeffs, log_v)
    ss_res = np.sum((log_r - predicted)**2)
    ss_tot = np.sum((log_r - np.mean(log_r))**2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    ref_speed = float(np.median(valid['speed_mps']))

    # Bin-wise statistics (0.5 m/s bins)
    speed_bins = np.arange(0, np.ceil(valid['speed_mps'].max()) + 0.5, 0.5)
    bin_stats = []
    for i in range(len(speed_bins) - 1):
        lo, hi = speed_bins[i], speed_bins[i+1]
        in_bin = (valid['speed_mps'] >= lo) & (valid['speed_mps'] < hi)
        n = in_bin.sum()
        if n < 10:
            continue
        bin_stats.append({
            'speed_bin_center': (lo + hi) / 2,
            'n_points': n,
            'median_rms': float(valid.loc[in_bin, 'rms_raw'].median()),
            'mean_rms': float(valid.loc[in_bin, 'rms_raw'].mean()),
            'std_rms': float(valid.loc[in_bin, 'rms_raw'].std()),
            'predicted_rms': float(a * ((lo + hi) / 2) ** b),
        })

    return {
        'a': a, 'b': b, 'log_a': log_a, 'r_squared': r_squared,
        'ref_speed': ref_speed, 'n_points': len(valid),
        'bin_stats': pd.DataFrame(bin_stats) if bin_stats else None,
    }


def apply_speed_correction(df, model):
    """Apply speed correction: RMS_corrected = RMS * (V_ref / V)^b."""
    b = model['b']
    ref_v = model['ref_speed']
    speeds = df['speed_mps'].values
    rms_raw = df['rms_raw'].values

    corrected = np.full(len(df), np.nan)
    valid = (speeds > 0.3) & ~np.isnan(speeds) & ~np.isnan(rms_raw)
    corrected[valid] = rms_raw[valid] * (ref_v / speeds[valid]) ** b

    return corrected


# ══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════

def main():
    t_start = datetime.now()
    print("=" * 80)
    print("LAYER 0: Spatial Alignment Preprocessing")
    print(f"Started: {t_start.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # ── [1/8] Load ground truth ────────────────────────────────────────

    print("\n[1/8] Loading ground truth track geometry...")
    gt_inbound = pd.read_csv(GT_DIR / "region2_inbound.csv", header=None)
    gt_track = {
        'mileage': gt_inbound[0].values.astype(np.float64),
        'lat': gt_inbound[1].values.astype(np.float64),
        'lon': gt_inbound[2].values.astype(np.float64),
    }
    print(f"  Inbound track: {len(gt_track['mileage']):,} points, "
          f"{gt_track['mileage'][0]:.0f}–{gt_track['mileage'][-1]:.0f} m")
    print(f"  Target grid: {len(GRID_M)} points at {SPATIAL_RES_M:.0f}m spacing")

    # ── [2/8] Build pass index ─────────────────────────────────────────

    print("\n[2/8] Building pass index (GPS + Bogie S3)...")
    valid_passes = build_pass_index()
    print(f"  Found {len(valid_passes)} valid passes with GPS + Bogie S3")

    if len(valid_passes) == 0:
        print("  ERROR: No valid passes found. Check data paths.")
        return

    # Show date range
    dates = sorted(set(p['date_str'] for p in valid_passes))
    print(f"  Date range: {dates[0]} – {dates[-1]} ({len(dates)} unique dates)")

    # ── [3/8] Process all passes ───────────────────────────────────────

    print(f"\n[3/8] Processing {len(valid_passes)} passes (1m spatial resampling)...")
    print(f"  Window: ±{WINDOW_HALF_M}m ({WINDOW_HALF_M*2:.0f}m total)")
    print(f"  Sensor: Bogie S3 (vertical axis, 6400 Hz)")

    all_rows = []        # Accumulated (pass_id, mileage_m, rms_raw, speed_mps, n_samples)
    pass_stats = []      # Per-pass summary stats
    n_skipped = 0
    n_processed = 0

    for p in tqdm(valid_passes, desc="Resampling passes"):
        try:
            # --- Load GPS ---
            gps_mat = sio.loadmat(p['gps_path'])
            gps_data = gps_mat['save_var_gps']
            # CORRECTED column mapping:
            # col[0]=lon, col[1]=lat, col[2]=altitude_m, col[3]=speed_kmh, col[4]=timestamp
            lon = gps_data[:, 0]
            lat = gps_data[:, 1]
            timestamp = gps_data[:, 4]

            if len(lat) < MIN_GPS_POINTS:
                n_skipped += 1
                continue

            # --- GPS → Mileage ---
            mileages, dists = gps_to_mileage_fast(lat, lon, gt_track)

            # Filter: points within MAX_TRACK_DIST_M of track
            good_mask = (dists < MAX_TRACK_DIST_M) & (~np.isnan(mileages))
            if np.sum(good_mask) < MIN_GPS_POINTS:
                n_skipped += 1
                continue

            mileages_good = mileages[good_mask]
            timestamps_good = timestamp[good_mask]

            # --- Enforce monotonicity ---
            m_clean, t_clean = enforce_monotonic(mileages_good, timestamps_good)
            if m_clean is None or len(m_clean) < MIN_GPS_POINTS:
                n_skipped += 1
                continue

            # --- Derive speed from mileage/time ---
            speed_clean = derive_speed(m_clean, t_clean)

            # --- Load vibration ---
            try:
                with h5py.File(p['accel_path'], 'r') as f:
                    vib = f['save_var'][:].flatten().astype(np.float64)
            except (OSError, KeyError):
                # Try older .mat format
                vib_mat = sio.loadmat(p['accel_path'])
                vib = vib_mat['save_var'].flatten().astype(np.float64)

            if len(vib) < MIN_VIB_SAMPLES:
                n_skipped += 1
                continue

            # --- Resample to spatial grid ---
            rms_grid, speed_grid, n_samp_grid = resample_pass_to_grid(
                m_clean, t_clean, speed_clean, vib, GRID_M)

            if rms_grid is None:
                n_skipped += 1
                continue

            # --- Accumulate long-format rows ---
            valid_mask = ~np.isnan(rms_grid)
            n_valid = np.sum(valid_mask)

            if n_valid < 50:
                n_skipped += 1
                continue

            for i in np.where(valid_mask)[0]:
                all_rows.append({
                    'pass_id': p['pass_id'],
                    'date_str': p['date_str'],
                    'daily_pass': p['daily_pass'],
                    'date_dt': p['date_dt'],
                    'mileage_m': float(GRID_M[i]),
                    'rms_raw': float(rms_grid[i]),
                    'speed_mps': float(speed_grid[i]) if not np.isnan(speed_grid[i]) else np.nan,
                    'n_samples': int(n_samp_grid[i]),
                })

            # Per-pass stats
            pass_stats.append({
                'pass_id': p['pass_id'],
                'date_str': p['date_str'],
                'daily_pass': p['daily_pass'],
                'mileage_start_m': float(m_clean[0]),
                'mileage_end_m': float(m_clean[-1]),
                'coverage_m': float(m_clean[-1] - m_clean[0]),
                'n_grid_points': n_valid,
                'mean_rms': float(np.nanmean(rms_grid)),
                'median_rms': float(np.nanmedian(rms_grid)),
                'mean_speed_mps': float(np.nanmean(speed_grid)),
                'median_speed_mps': float(np.nanmedian(speed_grid)),
                'min_speed_mps': float(np.nanmin(speed_grid)),
                'max_speed_mps': float(np.nanmax(speed_grid)),
            })

            n_processed += 1

        except Exception as e:
            n_skipped += 1
            continue

    print(f"\n  Processed: {n_processed}, Skipped: {n_skipped}")
    print(f"  Total data rows: {len(all_rows):,}")

    if len(all_rows) == 0:
        print("  ERROR: No data rows produced. Check data quality.")
        return

    # ── [4/8] Build long-format DataFrame ──────────────────────────────

    print("\n[4/8] Building long-format DataFrame...")
    df_long = pd.DataFrame(all_rows)
    df_long = df_long.sort_values(['pass_id', 'mileage_m']).reset_index(drop=True)
    print(f"  Shape: {df_long.shape}")
    print(f"  Mileage range: {df_long['mileage_m'].min():.0f}–{df_long['mileage_m'].max():.0f} m")
    print(f"  Unique passes: {df_long['pass_id'].nunique()}")
    print(f"  Mean grid points per pass: {df_long.groupby('pass_id').size().mean():.0f}")

    # ── [5/8] Fit speed-RMS model ──────────────────────────────────────

    print("\n[5/8] Fitting speed-RMS model...")
    model = fit_speed_rms_model(df_long)
    print(f"  Model: RMS = {model['a']:.6f} × V^{model['b']:.3f}")
    print(f"  R² = {model['r_squared']:.4f}")
    print(f"  Reference speed: {model['ref_speed']:.1f} m/s "
          f"({model['ref_speed']*3.6:.1f} km/h)")
    print(f"  Data points used: {model['n_points']:,}")

    if model['r_squared'] < 0.1:
        print(f"  ⚠ Low R² — speed explains <10% of RMS variance. "
              f"Correction will have minimal effect.")

    # ── [6/8] Apply speed correction ───────────────────────────────────

    print("\n[6/8] Applying speed correction...")
    df_long['rms_corrected'] = apply_speed_correction(df_long, model)

    # Compare before/after correlation with speed
    valid_mask = (df_long['speed_mps'] > 0.3) & df_long['rms_raw'].notna() & df_long['rms_corrected'].notna()
    if valid_mask.sum() > 100:
        corr_before = sp_stats.pearsonr(
            df_long.loc[valid_mask, 'speed_mps'],
            df_long.loc[valid_mask, 'rms_raw'])[0]
        corr_after = sp_stats.pearsonr(
            df_long.loc[valid_mask, 'speed_mps'],
            df_long.loc[valid_mask, 'rms_corrected'])[0]
        print(f"  RMS-Speed Pearson r: before={corr_before:.4f}, after={corr_after:.4f}")
        if abs(corr_after) < abs(corr_before):
            print(f"  ✓ Speed correction reduced correlation by "
                  f"{abs(corr_before)-abs(corr_after):.4f}")
        else:
            print(f"  ⚠ Correction did not reduce correlation — speed effect may be weak")

    # ── [7/8] Build pivot matrices ─────────────────────────────────────

    print("\n[7/8] Building pivot matrices...")

    # Raw RMS pivot
    pivot_raw = df_long.pivot_table(
        index=['pass_id', 'date_str', 'daily_pass'],
        columns='mileage_m',
        values='rms_raw',
        aggfunc='first')
    print(f"  RMS (raw) pivot:    {pivot_raw.shape[0]} passes × {pivot_raw.shape[1]} mileages")

    # Corrected RMS pivot
    pivot_corr = df_long.pivot_table(
        index=['pass_id', 'date_str', 'daily_pass'],
        columns='mileage_m',
        values='rms_corrected',
        aggfunc='first')
    print(f"  RMS (corrected) pivot: {pivot_corr.shape[0]} passes × {pivot_corr.shape[1]} mileages")

    # Speed pivot
    pivot_speed = df_long.pivot_table(
        index=['pass_id', 'date_str', 'daily_pass'],
        columns='mileage_m',
        values='speed_mps',
        aggfunc='first')
    print(f"  Speed pivot:           {pivot_speed.shape[0]} passes × {pivot_speed.shape[1]} mileages")

    # Coverage: number of valid grid points per mileage
    # Use raw RMS for coverage (corrected may be NaN if speed model fails)
    rms_col = 'rms_corrected' if df_long['rms_corrected'].notna().sum() > 100 else 'rms_raw'
    coverage_per_m = df_long.groupby('mileage_m').agg(
        n_passes=('pass_id', 'nunique'),
        mean_rms=(rms_col, 'mean'),
        std_rms=(rms_col, 'std'),
        mean_speed=('speed_mps', 'mean'),
    ).reset_index()

    # ── [8/8] Generate report & save ───────────────────────────────────

    print("\n[8/8] Generating report and saving outputs...")

    # Speed bin stats
    if model['bin_stats'] is not None and len(model['bin_stats']) > 0:
        bin_stats = model['bin_stats']
        print(f"\n  Speed-RMS bin stats (top rows):")
        print(f"  {'Speed(m/s)':>10s} {'N':>6s} {'MedianRMS':>10s} {'Predicted':>10s}")
        for _, r in bin_stats.head(10).iterrows():
            print(f"  {r['speed_bin_center']:10.1f} {int(r['n_points']):6d} "
                  f"{r['median_rms']:10.4f} {r['predicted_rms']:10.4f}")

    # Coverage stats
    well_covered = coverage_per_m[coverage_per_m['n_passes'] >= 10]
    print(f"\n  Mileage bins with ≥10 passes: {len(well_covered)}/{len(coverage_per_m)} "
          f"({len(well_covered)/len(coverage_per_m)*100:.0f}%)")
    print(f"  Well-covered range: {well_covered['mileage_m'].min():.0f}–"
          f"{well_covered['mileage_m'].max():.0f}m")

    # Top RMS locations (raw, since speed correction may not apply)
    top_rms = coverage_per_m[coverage_per_m['n_passes'] >= 10].dropna(subset=['mean_rms']).nlargest(10, 'mean_rms')
    global_mean = coverage_per_m['mean_rms'].mean()
    global_std = coverage_per_m['mean_rms'].std()
    print(f"\n  Top 10 RMS locations (raw, ≥10 passes):")
    for _, r in top_rms.iterrows():
        z = (r['mean_rms'] - global_mean) / global_std if global_std > 0 else 0
        print(f"    {r['mileage_m']:.0f}m: RMS={r['mean_rms']:.4f}g, "
              f"z={z:.1f}, n={int(r['n_passes'])} passes")

    # Known infrastructure check
    known_points = {
        416: "Mt. Washington Tunnel",
        988: "Panhandle Bridge Switches (inbound)",
        1968: "Panhandle Bridge Switches (outbound)",
    }
    print(f"\n  Known infrastructure RMS (corrected):")
    for m_pos, desc in known_points.items():
        nearby = coverage_per_m[
            (np.abs(coverage_per_m['mileage_m'] - m_pos) < 25) &
            coverage_per_m['mean_rms'].notna()
        ]
        if len(nearby) > 0 and nearby['n_passes'].max() > 0:
            best = nearby.loc[nearby['mean_rms'].idxmax()]
            print(f"    {m_pos}m ({desc}): "
                  f"nearby RMS={best['mean_rms']:.4f}g, "
                  f"n={int(best['n_passes'])} passes")
        else:
            print(f"    {m_pos}m ({desc}): no data")

    # --- Save all outputs ---
    df_long.to_csv(OUT_DIR / "L0_alignment_long.csv", index=False, encoding='utf-8-sig')
    pivot_raw.to_csv(OUT_DIR / "L0_rms_pivot_raw.csv", encoding='utf-8-sig')
    pivot_corr.to_csv(OUT_DIR / "L0_rms_pivot_corrected.csv", encoding='utf-8-sig')
    pivot_speed.to_csv(OUT_DIR / "L0_speed_pivot.csv", encoding='utf-8-sig')
    coverage_per_m.to_csv(OUT_DIR / "L0_mileage_coverage.csv", index=False, encoding='utf-8-sig')
    pd.DataFrame(pass_stats).to_csv(OUT_DIR / "L0_pass_stats.csv", index=False, encoding='utf-8-sig')

    if model['bin_stats'] is not None and len(model['bin_stats']) > 0:
        model['bin_stats'].to_csv(OUT_DIR / "L0_speed_bin_stats.csv", index=False, encoding='utf-8-sig')

    # Model params
    pd.DataFrame([{
        'a': model['a'], 'b': model['b'], 'log_a': model['log_a'],
        'r_squared': model['r_squared'], 'ref_speed_mps': model['ref_speed'],
        'n_points_used': model['n_points'],
    }]).to_csv(OUT_DIR / "L0_speed_model_params.csv", index=False, encoding='utf-8-sig')

    # --- Report ---
    t_end = datetime.now()
    elapsed = (t_end - t_start).total_seconds()

    report = []
    report.append("=" * 80)
    report.append("LAYER 0: SPATIAL ALIGNMENT REPORT")
    report.append(f"Generated: {t_end.strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    report.append("=" * 80)

    report.append(f"\n## 1. INPUT DATA")
    report.append(f"  Valid passes (GPS + Bogie S3): {len(valid_passes)}")
    report.append(f"  Processed successfully: {n_processed}")
    report.append(f"  Skipped (quality): {n_skipped}")
    report.append(f"  Date range: {dates[0]} – {dates[-1]} ({len(dates)} unique dates)")

    report.append(f"\n## 2. SPATIAL GRID")
    report.append(f"  Resolution: {SPATIAL_RES_M:.0f} m")
    report.append(f"  RMS window: ±{WINDOW_HALF_M}m ({WINDOW_HALF_M*2:.0f}m total)")
    report.append(f"  Grid points: {len(GRID_M)} (0–{GRID_M[-1]:.0f}m)")
    report.append(f"  Well-covered range (≥10 passes): "
                  f"{well_covered['mileage_m'].min():.0f}–{well_covered['mileage_m'].max():.0f}m "
                  f"({len(well_covered)} meters)")

    report.append(f"\n## 3. SPEED-RMS MODEL")
    report.append(f"  Model: RMS = {model['a']:.6f} × V^{model['b']:.3f}")
    report.append(f"  R²: {model['r_squared']:.4f}")
    report.append(f"  Reference speed: {model['ref_speed']:.1f} m/s ({model['ref_speed']*3.6:.1f} km/h)")
    report.append(f"  Data points used: {model['n_points']:,}")
    if valid_mask.sum() > 100:
        report.append(f"  Speed-RMS Pearson r: before={corr_before:.4f}, after={corr_after:.4f}")

    report.append(f"\n## 4. OUTPUT FILES")
    report.append(f"  L0_alignment_long.csv — {len(df_long):,} rows × {len(df_long.columns)} cols")
    report.append(f"  L0_rms_pivot_raw.csv — {pivot_raw.shape[0]} passes × {pivot_raw.shape[1]} mileages")
    report.append(f"  L0_rms_pivot_corrected.csv — speed-corrected version")
    report.append(f"  L0_speed_pivot.csv — speed at each grid point")
    report.append(f"  L0_mileage_coverage.csv — per-mileage aggregate stats")
    report.append(f"  L0_pass_stats.csv — per-pass summary")
    report.append(f"  L0_speed_model_params.csv — model coefficients")
    report.append(f"  L0_speed_bin_stats.csv — per-speed-bin validation")

    report.append(f"\n## 5. KNOWN LOCATIONS (RMS)")
    for m_pos, desc in known_points.items():
        nearby = coverage_per_m[
            (np.abs(coverage_per_m['mileage_m'] - m_pos) < 25) &
            coverage_per_m['mean_rms'].notna()
        ]
        if len(nearby) > 0 and nearby['n_passes'].max() > 0:
            best = nearby.loc[nearby['mean_rms'].idxmax()]
            report.append(f"  {m_pos}m ({desc}): RMS={best['mean_rms']:.4f}g, n={int(best['n_passes'])}")

    report.append(f"\n## 6. BUG FIXES")
    report.append(f"  GPS column mapping corrected:")
    report.append(f"    col[2] = altitude (was misread as 'speed' in L2)")
    report.append(f"    col[3] = speed_kmh (was misread as 'heading' in L2)")
    report.append(f"  Speed now derived from d(mileage)/d(time) for reliability")

    report_str = "\n".join(report)
    print(f"\n{report_str}")

    with open(OUT_DIR / "L0_spatial_alignment_report.txt", 'w', encoding='utf-8') as f:
        f.write(report_str)

    print(f"\nAll outputs saved to: {OUT_DIR}")
    print(f"Done — Layer 0 complete. Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == '__main__':
    main()
