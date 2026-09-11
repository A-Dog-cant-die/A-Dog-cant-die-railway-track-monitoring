"""
Data preparation: spatial alignment, speed correction, resampling to 1m grid.

Consolidated from:
  - layer0_spatial_alignment.py (resample_pass_to_grid, speed model, correction)
  - layer2_gps_coverage.py (pass matching patterns)
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from utils import (load_gps_data, load_vibration_data, load_ground_truth,
                   gps_to_mileage_fast, derive_speed, enforce_monotonic,
                   build_pass_index)

# ── Default paths (override via config) ────────────────────────────────────
ROOT = r"d:\RAILWAY"
ACCEL_DIR = ROOT + r"\railwaydata\data_files\LRV4306\accelerometer_data"
GPS_DIR = ROOT + r"\railwaydata\data_files\LRV4306\gps_data"
GT_DIR = ROOT + r"\railwaydata\data_files\ground_truth_rail_layout_GPS"


def resample_pass_to_grid(
    lat: np.ndarray,
    lon: np.ndarray,
    timestamp_datenum: np.ndarray,
    vibration: np.ndarray,
    track: dict,
    grid_mileages: np.ndarray,
    window_half_m: float = 2.5,
    max_dist_m: float = 30.0,
    fs: float = 6400.0,
) -> Optional[pd.DataFrame]:
    """
    Resample one pass onto a uniform spatial grid.

    Pipeline:
      1. GPS → mileage via Haversine + medfilt
      2. Filter points > max_dist_m from track
      3. Enforce monotonic mileage
      4. interp1d: mileage → vibration_index
      5. For each grid point: extract ±window_half_m, compute RMS

    Parameters
    ----------
    window_half_m : half-width of the RMS computation window (m).
    max_dist_m : max perpendicular distance from track to keep a GPS point.
    fs : vibration sampling rate (Hz) — used for index estimation fallback.

    Returns
    -------
    DataFrame with cols [mileage_m, rms_raw, speed_mps, n_samples] or None if pass invalid.
    """
    # 1. GPS → mileage
    mileages, dists = gps_to_mileage_fast(lat, lon, track)

    # 2. Filter poor GPS points
    good = dists < max_dist_m
    if np.sum(good) < 10:
        return None
    m_raw = mileages[good]
    t_raw = timestamp_datenum[good]

    # 3. Convert datenum → seconds; enforce monotonic
    t_sec = (t_raw - t_raw[0]) * 86400.0
    m_raw, t_sec = enforce_monotonic(m_raw, t_sec)
    if len(m_raw) < 10:
        return None

    # 4. Derive speed from mileage gradient
    speed = derive_speed(m_raw, t_sec)

    # 5. Map mileage → vibration index
    # GPS timestamps are ~linearly spaced in vibration; use normalised time
    t_norm = (t_sec - t_sec[0]) / (t_sec[-1] - t_sec[0] + 1e-10)
    vib_indices = (t_norm * (len(vibration) - 1)).astype(int)
    vib_indices = np.clip(vib_indices, 0, len(vibration) - 1)

    # Build interpolators: mileage → (vib_index, speed)
    # Drop duplicate mileages for interp1d
    _, unique_idx = np.unique(m_raw, return_index=True)
    m_u = m_raw[unique_idx]
    v_u = vib_indices[unique_idx]
    s_u = speed[unique_idx]
    t_u = t_sec[unique_idx]

    if len(m_u) < 4:
        return None

    try:
        vib_interp = interp1d(m_u, v_u, kind='linear',
                              bounds_error=False, fill_value='extrapolate')
        speed_interp = interp1d(m_u, s_u, kind='linear',
                                bounds_error=False, fill_value='extrapolate')
    except ValueError:
        return None

    # 6. Resample to grid
    results = []
    for m_target in grid_mileages:
        vib_center = float(vib_interp(m_target))
        spd = float(speed_interp(m_target))

        # Determine window in vibration samples
        # At speed spd (m/s), window_m → idx_range
        if spd > 0.5:
            samples_per_m = fs / spd
            half_samples = max(100, int(window_half_m * samples_per_m))
        else:
            half_samples = int(window_half_m * fs / 0.5)  # fallback at min speed

        lo = max(0, int(vib_center) - half_samples)
        hi = min(len(vibration), int(vib_center) + half_samples)

        if hi - lo < 100:
            continue

        segment = vibration[lo:hi]
        rms = float(np.sqrt(np.mean(np.square(segment - np.mean(segment)))))
        results.append({
            'mileage_m': m_target,
            'rms_raw': rms,
            'speed_mps': spd,
            'n_samples': hi - lo,
        })

    if len(results) < 50:
        return None
    return pd.DataFrame(results)


def fit_speed_rms_model(
    long_df: pd.DataFrame,
    speed_bin_mps: float = 0.5,
    smooth_window: int = 5,
) -> Dict:
    """
    Non-parametric speed–RMS model: bin-wise median RMS.

    Returns dict with:
      - bin_centers, median_rms, smoothed_rms
      - a, b from log-log power-law fit (RMS = a * V^b)
      - r_squared, ref_speed
    """
    df = long_df[(long_df['speed_mps'] > 0.5) & (long_df['rms_raw'] > 0)].copy()
    if len(df) < 100:
        return {'a': 1.0, 'b': 0.0, 'r_squared': 0.0, 'ref_speed': 1.0,
                'bin_centers': [], 'median_rms': [], 'smoothed_rms': []}

    bin_edges = np.arange(df['speed_mps'].min(), df['speed_mps'].max() + speed_bin_mps, speed_bin_mps)
    df['speed_bin'] = pd.cut(df['speed_mps'], bins=bin_edges, labels=False)
    bin_stats = df.groupby('speed_bin').agg(
        median_rms=('rms_raw', 'median'),
        n=('rms_raw', 'count'),
    ).query('n >= 5').reset_index()

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_stats['speed_center'] = bin_stats['speed_bin'].apply(lambda i: bin_centers[int(i)])

    if len(bin_stats) >= smooth_window:
        bin_stats['smoothed_rms'] = uniform_filter1d(bin_stats['median_rms'].values, size=smooth_window)
    else:
        bin_stats['smoothed_rms'] = bin_stats['median_rms']

    # Log-log regression for power-law: RMS = a * V^b
    valid = (bin_stats['speed_center'] > 0) & (bin_stats['smoothed_rms'] > 0)
    if valid.sum() >= 3:
        x = np.log(bin_stats.loc[valid, 'speed_center'].values)
        y = np.log(bin_stats.loc[valid, 'smoothed_rms'].values)
        coeffs = np.polyfit(x, y, 1)
        b, log_a = coeffs[0], coeffs[1]
        a = np.exp(log_a)
        y_pred = np.polyval(coeffs, x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r_squared = 1 - ss_res / (ss_tot + 1e-10)
    else:
        a, b, r_squared = 1.0, 0.0, 0.0

    ref_speed = float(df['speed_mps'].median())

    return {
        'a': a, 'b': b, 'r_squared': r_squared,
        'ref_speed': ref_speed,
        'bin_centers': bin_centers.tolist(),
        'median_rms': bin_stats['median_rms'].tolist(),
        'smoothed_rms': bin_stats['smoothed_rms'].tolist(),
        'bin_speed_centers': bin_stats['speed_center'].tolist(),
    }


def apply_speed_correction(long_df: pd.DataFrame, model: Dict) -> pd.Series:
    """
    RMS_corrected = RMS_raw × (V_ref / V)^b

    Clips b to [-1, 1] range for stability.
    """
    b = np.clip(model.get('b', 0.0), -1.0, 1.0)
    v_ref = model.get('ref_speed', 10.0)
    speed = long_df['speed_mps'].clip(lower=0.5)
    correction = (v_ref / speed) ** b
    return long_df['rms_raw'] * correction


# ── Main pipeline ──────────────────────────────────────────────────────────

def run_spatial_alignment(
    accel_dir: str = ACCEL_DIR,
    gps_dir: str = GPS_DIR,
    gt_dir: str = GT_DIR,
    region: int = 2,
    group: int = 1,
    sensor: int = 3,
    grid_start: int = 0,
    grid_end: int = 2900,
    grid_step: int = 1,
    window_half_m: float = 2.5,
    fs: float = 6400.0,
    exclude_passes: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Full spatial alignment pipeline.

    Returns
    -------
    long_df : DataFrame with all passes on uniform 1m grid.
    speed_model : dict with speed–RMS model parameters.
    """
    exclude_passes = exclude_passes or []
    track = load_ground_truth(gt_dir, region)
    passes = build_pass_index(accel_dir, gps_dir, region, group, sensor)
    passes = [p for p in passes if p['pass_id'] not in exclude_passes]

    grid_mileages = np.arange(grid_start, grid_end + grid_step, grid_step)

    print(f"Processing {len(passes)} passes on {len(grid_mileages)}-point grid...")

    all_rows = []
    skipped = 0
    for p in tqdm(passes, desc="Resampling passes"):
        try:
            gps = load_gps_data(p['gps_path'])
            lat, lon = gps['lat'], gps['lon']
            ts = gps['timestamp_datenum']

            if len(lat) < 10:
                skipped += 1
                continue

            vibration = load_vibration_data(p['accel_path'])
            if len(vibration) < 1000:
                skipped += 1
                continue

            pass_df = resample_pass_to_grid(
                lat, lon, ts, vibration, track, grid_mileages,
                window_half_m=window_half_m, fs=fs,
            )

            if pass_df is None:
                skipped += 1
                continue

            pass_df['pass_id'] = p['pass_id']
            pass_df['date_str'] = p['date_str']
            pass_df['daily_pass'] = p['daily_pass']
            all_rows.append(pass_df)

        except Exception:
            skipped += 1
            continue

    if not all_rows:
        return pd.DataFrame(), {}

    long_df = pd.concat(all_rows, ignore_index=True)
    long_df['date_dt'] = pd.to_datetime(long_df['date_str'], format='%Y%m%d', errors='coerce')

    # Speed model
    print("Fitting speed–RMS model...")
    speed_model = fit_speed_rms_model(long_df)

    # Apply correction (may be weak — see R²)
    long_df['rms_corrected'] = apply_speed_correction(long_df, speed_model)

    print(f"Done. {len(passes) - skipped}/{len(passes)} passes processed, "
          f"{len(long_df)} rows, "
          f"R²={speed_model.get('r_squared', 0):.4f}")

    return long_df, speed_model


def build_pivot_matrices(long_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Build pivot matrices (pass × mileage) from long-format data."""
    pivots = {}
    for col in ['rms_raw', 'rms_corrected', 'speed_mps']:
        if col in long_df.columns:
            piv = long_df.pivot_table(
                index='pass_id', columns='mileage_m', values=col, aggfunc='mean'
            )
            pivots[col] = piv
    return pivots
