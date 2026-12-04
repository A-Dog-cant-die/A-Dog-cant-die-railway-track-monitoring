"""
Data loader for DR-Train railway vibration dataset.

Loads accelerometer .mat files (MATLAB v7.3 HDF5 format) and organizes them
by sensor group (bogie vs car body), date, and region.
"""

import os
import re
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import h5py
from tqdm import tqdm

from .config import (
    DATA_DIR, LRV4306_ACCEL_DIR, SENSOR_CONFIG, DEFAULT_FS
)


def parse_filename(filename: str) -> Dict[str, object]:
    """
    Parse acceleration filename into components.

    Format: {file#}_{date}_{root_idx}_{daily_pass#}_{region}_{group}_{sensor}.mat

    Returns dict with keys: file_num, date, root_idx, daily_pass,
                            region, group, sensor
    """
    name = filename.replace('.mat', '')
    parts = name.split('_')

    if len(parts) != 7:
        raise ValueError(f"Unexpected filename format: {filename} ({len(parts)} parts)")

    return {
        'file_num': int(parts[0]),
        'date': parts[1],
        'root_idx': int(parts[2]),
        'daily_pass': int(parts[3]),
        'region': int(parts[4]),
        'group': int(parts[5]),      # 1=bogie, 2=car_body
        'sensor': int(parts[6]),     # 1-5
        'filename': filename,
    }


def list_accel_files(train: str = "LRV4306") -> pd.DataFrame:
    """
    List all accelerometer data files and parse metadata.

    Returns DataFrame with parsed filename components.
    """
    import pandas as pd

    accel_dir = DATA_DIR / train / "accelerometer_data"
    if not accel_dir.exists():
        raise FileNotFoundError(f"Accelerometer data directory not found: {accel_dir}")

    files = sorted([f for f in os.listdir(accel_dir) if f.endswith('.mat')])

    records = []
    for f in files:
        try:
            info = parse_filename(f)
            info['filepath'] = str(accel_dir / f)
            # Add sensor description
            sensor_info = SENSOR_CONFIG.get(info['sensor'], {})
            info['group_name'] = sensor_info.get('group', 'unknown')
            info['location'] = sensor_info.get('location', 'unknown')
            info['axis'] = sensor_info.get('axis', 'unknown')
            info['description'] = sensor_info.get('description', 'unknown')
            records.append(info)
        except ValueError:
            continue

    df = pd.DataFrame(records)
    return df


def load_accel_file(filepath: str) -> np.ndarray:
    """
    Load a single accelerometer .mat file.

    Returns 1D numpy array of acceleration values.
    """
    with h5py.File(filepath, 'r') as f:
        data = f['save_var'][:]
    return data.flatten()


def load_accel_batch(filepaths: List[str], verbose: bool = True) -> List[np.ndarray]:
    """Load multiple accelerometer files."""
    results = []
    iterator = tqdm(filepaths, desc="Loading .mat files") if verbose else filepaths
    for fp in iterator:
        try:
            results.append(load_accel_file(fp))
        except Exception as e:
            warnings.warn(f"Failed to load {fp}: {e}")
            results.append(None)
    return results


def load_by_sensor_group(df: pd.DataFrame,
                         group: int = 1,
                         sensor: Optional[int] = None,
                         date: Optional[str] = None,
                         region: Optional[int] = None,
                         max_files: Optional[int] = None) -> Dict[str, object]:
    """
    Load acceleration data filtered by group (1=bogie, 2=car_body) and other criteria.

    Parameters
    ----------
    df : DataFrame from list_accel_files()
    group : 1 for bogie (转向架), 2 for car body (车体)
    sensor : specific sensor channel 1-5, or None for all
    date : date string like '20140911', or None for all
    region : region index 1-8, or None for all
    max_files : limit number of files loaded

    Returns
    -------
    dict with keys: signals (list of arrays), metadata (DataFrame)
    """
    mask = df['group'] == group
    if sensor is not None:
        mask &= (df['sensor'] == sensor)
    if date is not None:
        mask &= (df['date'] == date)
    if region is not None:
        mask &= (df['region'] == region)

    subset = df[mask].copy()
    if max_files is not None and len(subset) > max_files:
        subset = subset.sample(n=max_files, random_state=42)

    signals = load_accel_batch(subset['filepath'].tolist())

    return {
        'signals': signals,
        'metadata': subset.reset_index(drop=True),
        'group': 'bogie' if group == 1 else 'car_body',
        'group_cn': '转向架' if group == 1 else '车体',
    }


def get_data_summary(df: pd.DataFrame) -> str:
    """Generate a summary of the available data."""
    lines = []
    lines.append("=" * 70)
    lines.append("DR-Train Dataset Summary - LRV4306 Accelerometer Data")
    lines.append("=" * 70)
    lines.append(f"Total files: {len(df)}")
    lines.append(f"Date range: {df['date'].min()} to {df['date'].max()}")
    lines.append(f"Number of unique dates: {df['date'].nunique()}")

    lines.append("")
    lines.append("--- By Group (accelerometer location) ---")
    for g in sorted(df['group'].unique()):
        gname = "Bogie (转向架)" if g == 1 else "Car Body (车体)"
        subset = df[df['group'] == g]
        lines.append(f"  Group {g} - {gname}: {len(subset)} files")
        for s in sorted(subset['sensor'].unique()):
            lines.append(f"    Sensor {s}: {len(subset[subset['sensor']==s])} files")

    lines.append("")
    lines.append("--- By Date ---")
    for d in sorted(df['date'].unique()):
        lines.append(f"  {d}: {len(df[df['date']==d])} files")

    lines.append("")
    lines.append("--- By Region ---")
    for r in sorted(df['region'].unique()):
        lines.append(f"  Region {r}: {len(df[df['region']==r])} files")

    lines.append("")
    lines.append("--- Sensor Configuration ---")
    lines.append("  Group 1 (Bogie/转向架): Tri-axial accelerometer on wheel truck")
    lines.append("    Sensor 1: Lateral (X) - but data shows all 5 sensors present")
    lines.append("    Sensor 2: Longitudinal (Y)")
    lines.append("    Sensor 3: Vertical (Z)")
    lines.append("  Group 2 (Car Body/车体): Uni-axial accelerometers inside train")
    lines.append("    Sensor 4: Vertical #1")
    lines.append("    Sensor 5: Vertical #2")
    lines.append("=" * 70)

    return "\n".join(lines)


def get_signal_stats(signals: List[np.ndarray]) -> pd.DataFrame:
    """Compute basic statistics for a list of signals."""
    import pandas as pd

    stats = []
    for i, sig in enumerate(signals):
        if sig is None:
            stats.append({'idx': i, 'length': 0, 'mean': np.nan, 'std': np.nan,
                          'min': np.nan, 'max': np.nan, 'rms': np.nan})
            continue
        stats.append({
            'idx': i,
            'length': len(sig),
            'mean': float(np.mean(sig)),
            'std': float(np.std(sig)),
            'min': float(np.min(sig)),
            'max': float(np.max(sig)),
            'rms': float(np.sqrt(np.mean(np.square(sig)))),
            'peak_to_peak': float(np.max(sig) - np.min(sig)),
            'kurtosis': float(pd.Series(sig).kurtosis()),
        })
    return pd.DataFrame(stats)
