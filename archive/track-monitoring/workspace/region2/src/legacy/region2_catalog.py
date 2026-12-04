"""
Region 2 Data Catalog
=====================
Raw data inventory for Region 2 — no judgment labels, just facts.

Region 2 track: inbound 0~2869m, outbound 0~2890m
Ground truth: 14 CSV files (region2_inbound.csv 8370pts, region2_outbound.csv 8330pts)
"""

import os
import re
import warnings
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm

# ── Paths ──
ROOT = Path(r"d:\RAILWAY")
DATA_DIR = ROOT / "railwaydata" / "data_files"
ACCEL_DIR = DATA_DIR / "LRV4306" / "accelerometer_data"
GT_DIR = DATA_DIR / "ground_truth_rail_layout_GPS"
EVENTS_PATH = ROOT / "railwaydata" / "maintenance_event_spatial_candidates_all.csv"
CAMPAIGNS_PATH = ROOT / "railwaydata" / "three_type_location_campaigns.csv"
MILEAGE_PATH = ROOT / "workspace" / "outputs" / "location_mileage_mapping.csv"

REGION = 2
R2_OUT = ROOT / "workspace" / "region2" / "outputs"

# ═══════════════════════════════════════════════════════════════════
# 1. EVENT CATALOG
# ═══════════════════════════════════════════════════════════════════

def _has_region(region_str, target: int) -> bool:
    if pd.isna(region_str):
        return False
    for part in str(region_str).split(';'):
        try:
            if int(float(part.strip())) == target:
                return True
        except ValueError:
            pass
    return False


def load_region2_events() -> pd.DataFrame:
    """Load all maintenance events that include Region 2."""
    events = pd.read_csv(EVENTS_PATH)
    mask = events['candidate_region_from_geocode'].apply(
        lambda x: _has_region(x, REGION)
    )
    r2 = events[mask].copy()
    r2['start_date_dt'] = pd.to_datetime(r2['start_date_dt'], errors='coerce')
    r2['end_date_dt'] = pd.to_datetime(r2['end_date_dt'], errors='coerce')

    # Merge mileage
    mile = pd.read_csv(MILEAGE_PATH)
    r2 = r2.merge(
        mile[['location_clean', 'endpoint_a_mileage_m', 'endpoint_b_mileage_m',
               'mileage_start_m', 'mileage_end_m', 'endpoint_a_direction',
               'endpoint_a_distance_to_track_m']],
        on='location_clean', how='left', suffixes=('', '_mileage')
    )
    return r2


def print_event_catalog(df: pd.DataFrame):
    """Print all Region 2 events sorted by date."""
    cols = ['event_id', 'start_date', 'end_date', 'direction_norm',
            'location_clean', 'work_family', 'maintenance_type_set',
            'mileage_start_m', 'mileage_end_m',
            'endpoint_a_distance_to_track_m',
            'candidate_region_from_geocode', 'spatial_mapping_quality']
    available = [c for c in cols if c in df.columns]

    print(f"\n{'='*100}")
    print(f"Region 2 Events: {len(df)} total")
    print(f"{'='*100}")
    for _, r in df.sort_values('start_date_dt').iterrows():
        ms = f"{r.get('mileage_start_m', np.nan):.0f}m" if pd.notna(r.get('mileage_start_m')) else 'N/A'
        me = f"{r.get('mileage_end_m', np.nan):.0f}m" if pd.notna(r.get('mileage_end_m')) else 'N/A'
        dist = f"{r.get('endpoint_a_distance_to_track_m', np.nan):.0f}m" if pd.notna(r.get('endpoint_a_distance_to_track_m')) else 'N/A'
        wf = str(r['work_family'])[:35]
        mt = str(r['maintenance_type_set'])[:55]
        print(f"  {r['event_id']:6s} | {str(r['start_date']):12s} | {str(r['direction_norm']):10s} | "
              f"[{ms:>6s}, {me:>6s}] | dist={dist:>5s} | "
              f"{wf:35s} | {mt}")


# ═══════════════════════════════════════════════════════════════════
# 2. CAMPAIGN CATALOG
# ═══════════════════════════════════════════════════════════════════

def load_region2_campaigns() -> pd.DataFrame:
    """Load all campaigns that include Region 2."""
    campaigns = pd.read_csv(CAMPAIGNS_PATH)
    mask = campaigns['candidate_region_from_geocode'].apply(
        lambda x: _has_region(x, REGION)
    )
    r2 = campaigns[mask].copy()
    return r2


def print_campaign_catalog(df: pd.DataFrame):
    """Print all Region 2 campaigns with vibration pass counts."""
    print(f"\n{'='*120}")
    print(f"Region 2 Campaigns: {len(df)} total")
    print(f"{'='*120}")
    header = (f"  {'target_type':22s} | {'location':42s} | "
              f"{'mileage_window':20s} | {'LRV4306 pre/work/post':25s} | {'LRV4313 pre/post':20s} | spatial")
    print(header)
    print("-" * 120)
    for _, r in df.iterrows():
        ms = f"{r['mileage_window_start_m']:.0f}" if pd.notna(r.get('mileage_window_start_m')) else 'N/A'
        me = f"{r['mileage_window_end_m']:.0f}" if pd.notna(r.get('mileage_window_end_m')) else 'N/A'
        pre4306 = int(r.get('campaign_pre30_LRV4306_passes', 0) or 0)
        work4306 = int(r.get('campaign_work_LRV4306_passes', 0) or 0)
        post4306 = int(r.get('campaign_post30_LRV4306_passes', 0) or 0)
        pre4313 = int(r.get('campaign_pre30_LRV4313_passes', 0) or 0)
        post4313 = int(r.get('campaign_post30_LRV4313_passes', 0) or 0)
        print(f"  {r['target_type']:22s} | {str(r['location_clean'])[:42]:42s} | "
              f"[{ms:>6s}, {me:>6s}]      | "
              f"pre={pre4306:3d}  work={work4306:3d}  post={post4306:3d}    | "
              f"pre={pre4313:3d}  post={post4313:3d}    | "
              f"{r['spatial_confidence']}")


# ═══════════════════════════════════════════════════════════════════
# 3. VIBRATION DATA CATALOG
# ═══════════════════════════════════════════════════════════════════

def load_region2_vibration_index() -> pd.DataFrame:
    """
    Build an index of all Region 2 vibration files with parsed metadata.

    Filename format: {file#}_{date}_{root}_{daily_pass}_{region}_{group}_{sensor}.mat

    Returns DataFrame with columns:
        filename, filepath, date, root_idx, daily_pass, region, group, sensor
    """
    files = sorted([f for f in os.listdir(ACCEL_DIR) if f.endswith('.mat')])

    records = []
    for f in files:
        parts = f.replace('.mat', '').split('_')
        if len(parts) < 7:
            continue
        if parts[4] != str(REGION):
            continue
        try:
            records.append({
                'filename': f,
                'filepath': str(ACCEL_DIR / f),
                'file_num': int(parts[0]),
                'date': parts[1],
                'root_idx': int(parts[2]),
                'daily_pass': int(parts[3]),
                'region': int(parts[4]),
                'group': int(parts[5]),      # 1=bogie(转向架), 2=car_body(车体)
                'sensor': int(parts[6]),     # 1-5
            })
        except (ValueError, IndexError):
            continue

    df = pd.DataFrame(records)
    df['date_dt'] = pd.to_datetime(df['date'], format='%Y%m%d', errors='coerce')
    return df


def print_vibration_summary(df: pd.DataFrame):
    """Print summary of Region 2 vibration data."""
    print(f"\n{'='*80}")
    print(f"Region 2 Vibration Files (LRV4306): {len(df)} total")
    print(f"{'='*80}")

    print(f"\n  Group 1 (bogie/转向架): {(df['group']==1).sum()} files")
    print(f"  Group 2 (car_body/车体): {(df['group']==2).sum()} files")

    print(f"\n  By sensor:")
    for s in sorted(df['sensor'].unique()):
        g1 = len(df[(df['sensor']==s) & (df['group']==1)])
        g2 = len(df[(df['sensor']==s) & (df['group']==2)])
        print(f"    Sensor {s}: {g1+g2:5d} (bogie={g1}, car_body={g2})")

    print(f"\n  Date range: {df['date'].min()} ~ {df['date'].max()}")
    print(f"  Unique dates: {df['date'].nunique()}")

    # Sample size quick check
    sizes = []
    for fp in df['filepath'].head(200):
        try:
            with h5py.File(fp, 'r') as f:
                sizes.append(f['save_var'].shape[1])
        except:
            pass
    if sizes:
        print(f"\n  Signal length: min={np.min(sizes)}, max={np.max(sizes)}, "
              f"mean={np.mean(sizes):.0f}, median={np.median(sizes):.0f}")


# ═══════════════════════════════════════════════════════════════════
# 4. VIBRATION DATA EXTRACTION
# ═══════════════════════════════════════════════════════════════════

def load_signal(filepath: str) -> np.ndarray:
    """Load a single accelerometer .mat file → 1D numpy array."""
    with h5py.File(filepath, 'r') as f:
        return f['save_var'][:].flatten()


def find_vibration_files(
    vib_index: pd.DataFrame,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    group: Optional[int] = None,
    sensor: Optional[int] = None,
    dates: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Filter vibration files by date, group, and sensor.

    Parameters
    ----------
    vib_index : DataFrame from load_region2_vibration_index()
    date_start, date_end : date strings like '2014-05-01'
    group : 1 (bogie) or 2 (car_body)
    sensor : 1-5
    dates : exact list of date strings like ['20140516', '20140523']

    Returns filtered DataFrame.
    """
    result = vib_index.copy()

    if dates is not None:
        result = result[result['date'].isin(dates)]
    else:
        if date_start:
            start_dt = pd.to_datetime(date_start)
            result = result[result['date_dt'] >= start_dt]
        if date_end:
            end_dt = pd.to_datetime(date_end)
            result = result[result['date_dt'] <= end_dt]

    if group is not None:
        result = result[result['group'] == group]
    if sensor is not None:
        result = result[result['sensor'] == sensor]

    return result.reset_index(drop=True)


def extract_campaign_signals(
    vib_index: pd.DataFrame,
    campaign_row: pd.Series,
    window_days: int = 30,
) -> Dict:
    """
    Extract vibration signals for a single campaign's pre/post windows.

    Parameters
    ----------
    vib_index : DataFrame from load_region2_vibration_index()
    campaign_row : one row from load_region2_campaigns()
    window_days : pre/post window size in days

    Returns dict with keys:
        pre_signals : list of (filename, signal_array, date, group, sensor)
        work_signals : list as above (during maintenance period)
        post_signals : list as above
        pre_dates : list of date strings in pre window
        work_dates : list of date strings in work window
        post_dates : list of date strings in post window
        campaign_info : dict of campaign metadata
    """
    from datetime import timedelta

    date_start = pd.to_datetime(campaign_row['date_start'])
    date_end = pd.to_datetime(campaign_row['date_end'])

    pre_end = date_start - timedelta(days=1)
    pre_start = pre_end - timedelta(days=window_days)
    post_start = date_end + timedelta(days=1)
    post_end = post_start + timedelta(days=window_days)

    # Find vibration dates in each window
    pre_dates = sorted(vib_index[
        (vib_index['date_dt'] >= pre_start) & (vib_index['date_dt'] <= pre_end)
    ]['date'].unique().tolist())

    work_dates = sorted(vib_index[
        (vib_index['date_dt'] >= date_start) & (vib_index['date_dt'] <= date_end)
    ]['date'].unique().tolist())

    post_dates = sorted(vib_index[
        (vib_index['date_dt'] >= post_start) & (vib_index['date_dt'] <= post_end)
    ]['date'].unique().tolist())

    def load_signals_for_dates(dates_list):
        result = []
        subset = vib_index[vib_index['date'].isin(dates_list)]
        for _, row in subset.iterrows():
            try:
                sig = load_signal(row['filepath'])
                result.append({
                    'filename': row['filename'],
                    'signal': sig,
                    'date': row['date'],
                    'group': row['group'],
                    'sensor': row['sensor'],
                })
            except Exception as e:
                warnings.warn(f"Failed to load {row['filename']}: {e}")
        return result

    return {
        'pre_signals': load_signals_for_dates(pre_dates),
        'work_signals': load_signals_for_dates(work_dates),
        'post_signals': load_signals_for_dates(post_dates),
        'pre_dates': pre_dates,
        'work_dates': work_dates,
        'post_dates': post_dates,
        'window_pre': (str(pre_start.date()), str(pre_end.date())),
        'window_work': (str(date_start.date()), str(date_end.date())),
        'window_post': (str(post_start.date()), str(post_end.date())),
        'campaign_info': {
            'target_type': campaign_row['target_type'],
            'location_clean': campaign_row['location_clean'],
            'mileage_start_m': campaign_row.get('mileage_window_start_m'),
            'mileage_end_m': campaign_row.get('mileage_window_end_m'),
            'candidate_region': campaign_row.get('candidate_region_from_geocode'),
            'spatial_confidence': campaign_row.get('spatial_confidence'),
        },
    }


# ═══════════════════════════════════════════════════════════════════
# 5. MAIN CATALOG PRINTER
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 100)
    print("REGION 2 DATA CATALOG")
    print("=" * 100)

    # Events
    events = load_region2_events()
    print_event_catalog(events)

    # Campaigns
    campaigns = load_region2_campaigns()
    print_campaign_catalog(campaigns)

    # Vibration
    vib = load_region2_vibration_index()
    print_vibration_summary(vib)

    return events, campaigns, vib


if __name__ == '__main__':
    main()
