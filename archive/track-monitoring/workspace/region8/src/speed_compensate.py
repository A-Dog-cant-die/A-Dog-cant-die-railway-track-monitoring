"""
Speed compensation: normalize vibration energy by pass speed.

Physics: vibration energy ∝ exp(k * v), where k ≈ 0.02 (from Tsunashima 2015).
R² = 0.999 for exponential model.

Extracts per-pass average speed from GPS timestamps and mileage.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import medfilt

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region8/src')))
from extract_cochlear_v3_region8_opt import load_track, load_mat, haversine, gps_to_mileage, MEDFILT_KERNEL, MAX_TRACK_DIST_M

ROOT = Path("d:/RAILWAY")
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
K_EXP = 0.02  # Exponential speed coefficient


def get_pass_speeds(region=5):
    """Extract average speed per pass from GPS data.
    Returns: dict pass_id -> speed_kmh
    """
    from collections import defaultdict
    import os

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
            for direction, channels in directions.items():
                pid = f'{ds}_{dp}_{grp}_{direction}'
                gp = gps_files.get((ds, dp), {}).get(direction)
                if gp is None:
                    continue

                try:
                    gps = load_mat(gp, is_gps=True)
                    lon = gps[:, 0].astype(np.float64)
                    lat = gps[:, 1].astype(np.float64)
                    ts_d = gps[:, 4].astype(np.float64)

                    # Filter valid GPS
                    v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
                    lat, lon, ts_d = lat[v], lon[v], ts_d[v]
                    _, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
                    u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]

                    if len(lat) < 10:
                        continue

                    # Remove GPS jumps
                    ds_arr = np.array([haversine(lat[j-1], lon[j-1], lat[j], lon[j])
                                       for j in range(1, len(lat))])
                    jumps = np.where(ds_arr > 100)[0]
                    if len(jumps) > 0:
                        segs = []; st = 0
                        for j in jumps:
                            if j - st >= 10: segs.append((st, j)); st = j
                        if len(lat) - st >= 10: segs.append((st, len(lat)))
                        if segs:
                            best = max(segs, key=lambda s: s[1] - s[0])
                            lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]

                    if len(lat) < 10:
                        continue

                    # Compute cumulative distance and time
                    hav = np.zeros(len(lat))
                    for j in range(1, len(lat)):
                        hav[j] = hav[j-1] + haversine(lat[j-1], lon[j-1], lat[j], lon[j])
                    if len(hav) >= MEDFILT_KERNEL:
                        hav = medfilt(hav, MEDFILT_KERNEL)

                    # Filter non-monotonic
                    inc = np.diff(hav) > 0
                    if not np.all(inc):
                        lg = int(np.argmin(inc)) + 1 if not inc[0] else len(hav)
                        lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

                    if len(lat) < 10:
                        continue

                    # Get mileage range and compute speed
                    mile = gps_to_mileage(lat, lon, track)
                    d2t = haversine(lat, lon,
                                    np.interp(mile, track['mileage'], track['lat']),
                                    np.interp(mile, track['mileage'], track['lon']))
                    good = d2t < MAX_TRACK_DIST_M
                    if good.sum() < 10:
                        continue

                    ts_g = ts_d[good]
                    mile_g = mile[good]

                    # Speed = distance / time
                    dist_km = (mile_g[-1] - mile_g[0]) / 1000.0
                    time_h = (ts_g[-1] - ts_g[0]) * 24.0  # Convert days to hours
                    if time_h > 0.001:
                        speed_kmh = dist_km / time_h
                        speeds[pid] = speed_kmh

                except Exception:
                    continue

    return speeds


def apply_speed_compensation(features_df, region=5):
    """
    Apply exponential speed compensation to feature columns.

    feature_compensated = feature_raw * exp(k * v_ref) / exp(k * v_actual)

    Only compensates energy-related features (those with 'energy', 'rms', 'power',
    'peak', 'env' in name). Spectral shape features (centroid, spread, etc.) and
    correlation features are speed-independent — left unchanged.
    """
    speeds = get_pass_speeds(region)
    if len(speeds) == 0:
        print(f"  WARNING: No speed data for region {region}")
        return features_df

    # Filter valid speeds (10-80 km/h for light rail)
    valid_speeds = {pid: v for pid, v in speeds.items() if 10 <= v <= 80}
    if len(valid_speeds) == 0:
        print(f"  WARNING: No valid speed data for region {region}")
        return features_df

    v_vals = list(valid_speeds.values())
    v_ref = np.median(v_vals)
    print(f"  Speed range: {min(v_vals):.1f} - {max(v_vals):.1f} km/h, ref={v_ref:.1f} km/h")
    print(f"  Valid speeds: {len(valid_speeds)}/{features_df['pass_id'].nunique()} passes")

    df = features_df.copy()

    # Identify energy-related feature columns
    feat_cols = [c for c in df.columns
                 if c not in ('pass_id', 'center_pos', 'date_str', 'direction', '_key')
                 and df[c].dtype in ('float64', 'float32', 'int64', 'int32')]

    energy_keywords = ['energy', 'rms', 'power', 'peak', 'env_', 'mod_', 'ce', 'b0_', 'b1_', 'b2_', 'b3_']
    energy_cols = [c for c in feat_cols if any(kw in c for kw in energy_keywords)]
    print(f"  Energy cols for compensation: {len(energy_cols)}/{len(feat_cols)}")

    # Apply compensation per pass
    n_compensated = 0
    for pid in df['pass_id'].unique():
        if pid not in valid_speeds:
            continue
        v = valid_speeds[pid]
        factor = np.exp(K_EXP * v_ref) / np.exp(K_EXP * v)
        mask = df['pass_id'] == pid
        df.loc[mask, energy_cols] = df.loc[mask, energy_cols] * factor
        n_compensated += 1

    print(f"  Compensated: {n_compensated} passes")
    return df


# ── Main ──
if __name__ == '__main__':
    print("=" * 70)
    print("SPEED COMPENSATION")
    print("=" * 70)

    for region in [5, 8]:
        print(f"\nRegion {region}:")
        path = ROOT / f"workspace/region{region}/data_processed/features_region{region}_cochlear_v3.parquet"
        df = pd.read_parquet(path)
        df_comp = apply_speed_compensation(df, region)

        out = ROOT / f"workspace/region{region}/data_processed/features_region{region}_cochlear_v3_spd.parquet"
        df_comp.to_parquet(out, index=False)
        print(f"  Saved: {out}")
