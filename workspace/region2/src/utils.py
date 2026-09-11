"""
Utility functions: Haversine, GPS→mileage, file I/O, monotonicity enforcement.

Reused and consolidated from:
  - layer5_mileage_vibration.py (Haversine, gps_to_mileage_fast, file matching)
  - layer0_spatial_alignment.py (derive_speed, enforce_monotonic)
"""

import os
import numpy as np
import h5py
import scipy.io as sio
from pathlib import Path
from scipy.signal import medfilt
from typing import Tuple, Optional, List, Dict

R_EARTH = 6371000.0  # Haversine Earth radius (m)


# ── Haversine & GPS → Mileage ─────────────────────────────────────────────

def haversine_distance(lat1: np.ndarray, lon1: np.ndarray,
                       lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorised Haversine distance between (lat1,lon1) and arrays (lat2,lon2)."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def gps_to_mileage_fast(lat_arr: np.ndarray, lon_arr: np.ndarray,
                        track: dict, kernel_size: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast GPS→mileage projection with running-index optimisation.

    Parameters
    ----------
    lat_arr, lon_arr : GPS coordinates of a single pass.
    track : dict with keys 'lat', 'lon', 'mileage' (ground truth).
    kernel_size : median-filter kernel size for smoothing.

    Returns
    -------
    mileages : mileage at each GPS sample (m).
    dists : perpendicular distance to track at each sample (m).
    """
    n = len(lat_arr)
    mileages = np.zeros(n)
    dists = np.zeros(n)

    # First point: full search
    d = haversine_distance(lat_arr[0], lon_arr[0], track['lat'], track['lon'])
    idx = np.argmin(d)
    mileages[0] = track['mileage'][idx]
    dists[0] = d[idx]

    # Subsequent points: search within ±200 track points of previous match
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

    if kernel_size > 1:
        mileages = medfilt(mileages, kernel_size=kernel_size)

    return mileages, dists


# ── Speed Derivation ──────────────────────────────────────────────────────

def derive_speed(mileages: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """
    Compute instantaneous speed from d(mileage)/d(time).

    Parameters
    ----------
    mileages : mileage array (m), must be monotonic after medfilt.
    timestamps : GPS timestamps **in seconds** (not MATLAB datenum).

    Returns
    -------
    speed : speed at each point (m/s).  First/last points extrapolated.
    """
    n = len(mileages)
    speed = np.zeros(n)

    for i in range(1, n - 1):
        dm = mileages[i + 1] - mileages[i - 1]
        dt = timestamps[i + 1] - timestamps[i - 1]
        if dt > 1e-6:
            speed[i] = dm / dt

    # Endpoints
    if n >= 2:
        dt0 = timestamps[1] - timestamps[0]
        speed[0] = (mileages[1] - mileages[0]) / dt0 if dt0 > 1e-6 else speed[1]
        dtn = timestamps[-1] - timestamps[-2]
        speed[-1] = (mileages[-1] - mileages[-2]) / dtn if dtn > 1e-6 else speed[-2]

    return speed


# ── Monotonicity ──────────────────────────────────────────────────────────

def enforce_monotonic(mileages: np.ndarray, timestamps: np.ndarray,
                      *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
    """
    Sort by mileage, remove duplicates, trim backtrack segments.

    Returns the filtered mileages, timestamps, and any extra arrays.
    """
    # Sort by mileage
    order = np.argsort(mileages)
    m = mileages[order]
    t = timestamps[order]

    # Remove duplicates
    keep = np.ones(len(m), dtype=bool)
    keep[1:] = np.diff(m) > 0
    m, t = m[keep], t[keep]

    # Trim backtracks (drop after last monotonic point)
    increasing = np.diff(m) > 0
    if not np.all(increasing):
        last_good = int(np.argmin(increasing)) + 1 if not increasing[0] else len(m)
        m, t = m[:last_good], t[:last_good]

    results = [m, t]
    for arr in arrays:
        a = arr[order][keep]
        results.append(a[:len(m)])
    return tuple(results)


# ── File I/O ──────────────────────────────────────────────────────────────

def load_gps_data(filepath: str) -> dict:
    """
    Load a GPS .mat file. Handles both v7.3 (HDF5) and older formats.

    Returns
    -------
    dict with keys: lon, lat, altitude_m, speed_kmh, timestamp_datenum
    """
    try:
        mat = sio.loadmat(filepath)
        gps_data = mat['save_var_gps']
        return {
            'lon': gps_data[:, 0],
            'lat': gps_data[:, 1],
            'altitude_m': gps_data[:, 2],
            'speed_kmh': gps_data[:, 3],
            'timestamp_datenum': gps_data[:, 4],
        }
    except NotImplementedError:
        # v7.3 HDF5 format
        with h5py.File(filepath, 'r') as f:
            gps_data = f['save_var_gps'][:]
            return {
                'lon': gps_data[:, 0],
                'lat': gps_data[:, 1],
                'altitude_m': gps_data[:, 2],
                'speed_kmh': gps_data[:, 3],
                'timestamp_datenum': gps_data[:, 4],
            }


def load_vibration_data(filepath: str) -> np.ndarray:
    """Load vibration .mat file, return 1-D float64 array."""
    try:
        mat = sio.loadmat(filepath)
        return mat['save_var'].flatten().astype(np.float64)
    except NotImplementedError:
        with h5py.File(filepath, 'r') as f:
            return f['save_var'][:].flatten().astype(np.float64)


def load_ground_truth(gt_dir: str, region: int = 2) -> dict:
    """Load ground truth track layout CSV for a given region."""
    import pandas as pd
    gt = pd.read_csv(Path(gt_dir) / f'region{region}_inbound.csv', header=None)
    return {
        'mileage': gt[0].values.astype(np.float64),
        'lat': gt[1].values.astype(np.float64),
        'lon': gt[2].values.astype(np.float64),
    }


def build_pass_index(accel_dir: str, gps_dir: str, region: int = 2,
                     group: int = 1, sensor: int = 3) -> List[Dict]:
    """
    Find all passes that have both GPS and accelerometer data for a given sensor.

    Returns list of dicts with keys: date_str, daily_pass, gps_path, accel_path.
    """
    gps_files = sorted(os.listdir(gps_dir))
    gps_map = {}
    for f in gps_files:
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 6:
            try:
                if int(parts[4]) == region:
                    key = (parts[1], int(parts[3]))
                    gps_map[key] = str(Path(gps_dir) / f)
            except ValueError:
                continue

    accel_files = [f for f in os.listdir(accel_dir) if f.endswith('.mat')]
    accel_map = {}
    for f in accel_files:
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 7 and parts[4] == str(region):
            try:
                key = (parts[1], int(parts[3]), int(parts[5]), int(parts[6]))
                accel_map[key] = str(Path(accel_dir) / f)
            except ValueError:
                continue

    valid_passes = []
    for (date_str, dp), gps_path in gps_map.items():
        accel_key = (date_str, dp, group, sensor)
        if accel_key in accel_map:
            valid_passes.append({
                'pass_id': f'{date_str}_{dp}',
                'date_str': date_str,
                'daily_pass': dp,
                'gps_path': gps_path,
                'accel_path': accel_map[accel_key],
            })

    return valid_passes
