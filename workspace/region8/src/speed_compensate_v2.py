"""
Speed compensation using GPS-derived speed.

Extracts per-pass average speed from GPS timestamps + haversine distance.
Compensates energy features using exponential model: a ∝ exp(k * v)
"""
import sys, warnings, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region8/src')))
from extract_cochlear_v3_region8_opt import (
    load_track, load_mat, haversine, gps_to_mileage, MEDFILT_KERNEL, MAX_TRACK_DIST_M
)

ROOT = Path("d:/RAILWAY")
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
K_EXP = 0.02  # Exponential speed coefficient (Tsunashima 2015, R²=0.999)


def extract_speeds(region=5):
    """Extract average speed (km/h) per pass from GPS data."""
    # Build GPS file index
    gps_files = defaultdict(dict)
    for f in sorted(os.listdir(GPS_DIR)):
        if not f.endswith('.mat'): continue
        parts = f.replace('.mat', '').replace('gps', '').split('_')
        if len(parts) >= 6 and parts[4] == str(region):
            gps_files[(parts[1], parts[2])][parts[5]] = str(GPS_DIR / f)

    # Build accel file index for pass_ids
    accel_files = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for f in sorted(os.listdir(ACCEL_DIR)):
        if not f.endswith('.mat'): continue
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 7 and parts[4] == str(region):
            accel_files[(parts[1], parts[2])][parts[3]][parts[5]][int(parts[6])] = str(ACCEL_DIR / f)

    track = load_track(region)
    speeds = {}

    for (ds, dp), groups in sorted(accel_files.items()):
        for grp, directions in groups.items():
            for direction in directions:
                pid = f'{ds}_{dp}_{grp}_{direction}'
                gp = gps_files.get((ds, dp), {}).get(direction)
                if gp is None:
                    continue
                try:
                    gps = load_mat(gp, is_gps=True)
                    lon = gps[:, 0].astype(np.float64)
                    lat = gps[:, 1].astype(np.float64)
                    ts_d = gps[:, 4].astype(np.float64)
                    v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
                    lat, lon, ts_d = lat[v], lon[v], ts_d[v]
                    if len(lat) < 10:
                        continue

                    # Cumulative distance along GPS track (meters)
                    cum_m = np.zeros(len(lat))
                    for j in range(1, len(lat)):
                        cum_m[j] = cum_m[j-1] + haversine(lat[j-1], lon[j-1], lat[j], lon[j])

                    # Time duration (hours)
                    dt_h = (ts_d[-1] - ts_d[0]) * 24.0
                    if dt_h <= 0 or dt_h > 2:
                        continue  # Unreasonable duration

                    speed_kmh = (cum_m[-1] / 1000.0) / dt_h
                    if 5 <= speed_kmh <= 100:  # Reasonable range for light rail
                        speeds[pid] = speed_kmh
                except Exception:
                    continue

    return speeds


def apply_speed_compensation(features_df, region=5):
    """Apply exponential speed compensation to energy features."""
    speeds = extract_speeds(region)
    if len(speeds) == 0:
        print(f"  WARNING: No speed data")
        return features_df

    # Filter valid speeds
    v_ref = np.median(list(speeds.values()))
    print(f"  Speed: {min(speeds.values()):.0f}-{max(speeds.values()):.0f} km/h, ref={v_ref:.0f} km/h")
    print(f"  GPS speeds available: {len(speeds)}/{features_df['pass_id'].nunique()} passes")

    df = features_df.copy()

    # Identify energy features (scale with speed)
    feat_cols = [c for c in df.columns
                 if c not in ('pass_id', 'center_pos', 'date_str', 'direction', '_key')
                 and df[c].dtype in ('float64', 'float32')]

    energy_kw = ['energy', 'rms', 'power', 'peak', 'env_mean', 'env_std', 'env_peak',
                 'ce', 'mod_depth', 'mod_burstiness']
    energy_cols = [c for c in feat_cols
                   if any(kw in c for kw in energy_kw) and 'centroid' not in c]

    print(f"  Energy features: {len(energy_cols)}/{len(feat_cols)}")

    # Apply compensation
    n_done = 0
    for pid in df['pass_id'].unique():
        if pid not in speeds:
            continue
        v = speeds[pid]
        factor = np.exp(K_EXP * v_ref) / np.exp(K_EXP * v)
        mask = df['pass_id'] == pid
        df.loc[mask, energy_cols] = df.loc[mask, energy_cols] * factor
        n_done += 1

    print(f"  Compensated: {n_done} passes")
    return df


if __name__ == '__main__':
    print("=" * 70)
    print("SPEED COMPENSATION (GPS-derived)")
    print("=" * 70)

    for region in [5, 8]:
        print(f"\nRegion {region}:")
        # Apply to RAW features (not normalized)
        path = ROOT / f"workspace/region{region}/data_processed/features_region{region}_cochlear_v3.parquet"
        df = pd.read_parquet(path)
        df_comp = apply_speed_compensation(df, region)
        out = ROOT / f"workspace/region{region}/data_processed/features_region{region}_cochlear_v3_spd.parquet"
        df_comp.to_parquet(out, index=False)
        print(f"  Saved: {out}")
