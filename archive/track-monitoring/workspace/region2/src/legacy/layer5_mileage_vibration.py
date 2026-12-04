"""
Layer 5: Mileage-Vibration Correlation
=======================================
The final layer: map vibration energy onto track mileage, identify natural
hotspots WITHOUT using maintenance event labels.

Key challenge: GPS has ~2Hz sampling, vibration has 6400Hz.
Solution: interpolate GPS mileage → vibration sample indices.

Pipeline per pass:
1. Load GPS → Haversine → mileage per GPS sample
2. Median-filter mileage to remove backtrack noise
3. Load bogie S3 vibration signal
4. Linearly map GPS timestamps to vibration sample indices
5. Segment vibration into 50m mileage bins → compute RMS per bin
6. Aggregate across 50 passes → heatmap (mileage × date)

Memory: 50 passes × (GPS + vibration) ≈ 50 × (2kB + 2.3MB) ≈ 115 MB. Safe.
"""

import os
import sys
import warnings
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.signal import medfilt
from scipy.ndimage import uniform_filter1d
from scipy import stats as sp_stats
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(r"d:\RAILWAY")
ACCEL_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "accelerometer_data"
GPS_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "gps_data"
GT_DIR = ROOT / "railwaydata" / "data_files" / "ground_truth_rail_layout_GPS"
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 6400
R_EARTH = 6371000.0
REGION = 2
BIN_SIZE_M = 50  # 50m mileage bins

# ── Load ground truth ─────────────────────────────────────────────────

print("=" * 80)
print("LAYER 5: Mileage-Vibration Correlation")
print("=" * 80)

print("\n[1/6] Loading ground truth...")
gt_inbound = pd.read_csv(GT_DIR / "region2_inbound.csv", header=None)
gt_track = {
    'mileage': gt_inbound[0].values.astype(np.float64),
    'lat': gt_inbound[1].values.astype(np.float64),
    'lon': gt_inbound[2].values.astype(np.float64),
}
print(f"  Inbound track: {len(gt_track['mileage']):,} points, "
      f"mileage {gt_track['mileage'][0]:.0f}~{gt_track['mileage'][-1]:.0f}m")

# ── Helper functions ─────────────────────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def gps_to_mileage_fast(lat_arr, lon_arr, track, kernel_size=11):
    """
    Fast GPS→mileage projection with smoothing.
    Uses running-index optimization: nearest search starts from previous match.
    """
    n = len(lat_arr)
    mileages = np.zeros(n)
    dists = np.zeros(n)

    # Find first point with full search
    d = haversine_distance(lat_arr[0], lon_arr[0], track['lat'], track['lon'])
    idx = np.argmin(d)
    mileages[0] = track['mileage'][idx]
    dists[0] = d[idx]

    # Subsequent points: search within ±200 track points of previous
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
    if kernel_size > 1:
        mileages = medfilt(mileages, kernel_size=kernel_size)

    return mileages, dists


# ── Sample passes for mileage analysis ───────────────────────────────

print("\n[2/6] Selecting 50 passes for mileage-vibration analysis...")

# Build GPS and vibration file indices
gps_files = sorted(os.listdir(GPS_DIR))
r2_gps_map = {}  # (date_str, daily_pass) → filepath
for f in gps_files:
    parts = f.replace('.mat', '').split('_')
    if len(parts) >= 6:
        try:
            if int(parts[4]) == REGION:
                key = (parts[1], int(parts[3]))  # (date_str, daily_pass)
                r2_gps_map[key] = str(GPS_DIR / f)
        except ValueError:
            continue

accel_files = [f for f in os.listdir(ACCEL_DIR) if f.endswith('.mat')]
r2_accel_map = {}  # (date_str, daily_pass, group, sensor) → filepath
for f in accel_files:
    parts = f.replace('.mat', '').split('_')
    if len(parts) >= 7 and parts[4] == str(REGION):
        try:
            key = (parts[1], int(parts[3]), int(parts[5]), int(parts[6]))
            r2_accel_map[key] = str(ACCEL_DIR / f)
        except ValueError:
            continue

# Find passes where we have GPS + bogie S3
valid_passes = []
for (date_str, dp), gps_path in r2_gps_map.items():
    accel_key = (date_str, dp, 1, 3)  # group=1 (bogie), sensor=3 (vertical)
    if accel_key in r2_accel_map:
        valid_passes.append({
            'date_str': date_str,
            'daily_pass': dp,
            'gps_path': gps_path,
            'accel_path': r2_accel_map[accel_key],
        })

print(f"  Passes with GPS + Bogie S3: {len(valid_passes)}")

np.random.seed(42)
N_SAMPLE = min(50, len(valid_passes))
sampled = np.random.choice(len(valid_passes), size=N_SAMPLE, replace=False)
sampled_passes = [valid_passes[i] for i in sampled]

# ── Mileage-binned RMS per pass ──────────────────────────────────────

print("\n[3/6] Computing mileage-binned vibration (50 passes)...")

# Mileage bins
bin_edges = np.arange(0, 2900 + BIN_SIZE_M, BIN_SIZE_M)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

heatmap_data = []  # List of {date_str, mileage_bin, rms, n_samples}
mileage_profiles = {}  # Per-pass detailed profiles

for p in tqdm(sampled_passes, desc="Mileage mapping"):
    try:
        # Load GPS
        gps_mat = sio.loadmat(p['gps_path'])
        gps_data = gps_mat['save_var_gps']
        lon = gps_data[:, 0]
        lat = gps_data[:, 1]
        timestamp = gps_data[:, 4]

        if len(lat) < 10:
            continue

        # GPS → mileage
        mileages, dists = gps_to_mileage_fast(lat, lon, gt_track)

        # Filter: only use points with good track distance
        good_mask = dists < 30  # within 30m of track
        if np.sum(good_mask) < 10:
            continue
        mileages_good = mileages[good_mask]
        timestamps_good = timestamp[good_mask]

        # Load vibration
        with h5py.File(p['accel_path'], 'r') as f:
            vib = f['save_var'][:].flatten().astype(np.float64)

        if len(vib) < 1000:
            continue

        # Map GPS timestamp → vibration index
        # Assume GPS timestamps are linearly spaced across vibration signal
        # Normalize both to [0, 1]
        t_norm = (timestamps_good - timestamps_good[0]) / (timestamps_good[-1] - timestamps_good[0] + 1e-10)
        vib_indices = (t_norm * (len(vib) - 1)).astype(int)
        vib_indices = np.clip(vib_indices, 0, len(vib) - 1)

        # For each mileage bin, get RMS
        for i in range(len(bin_edges) - 1):
            lo, hi = bin_edges[i], bin_edges[i+1]
            # Find GPS points in this mileage bin
            in_bin = (mileages_good >= lo) & (mileages_good < hi)
            if np.sum(in_bin) < 2:
                continue

            # Get vibration samples between first and last GPS point in bin
            idx_start = vib_indices[in_bin][0]
            idx_end = vib_indices[in_bin][-1]
            if idx_end <= idx_start:
                continue
            vib_segment = vib[idx_start:idx_end]

            if len(vib_segment) > 100:
                rms = float(np.sqrt(np.mean(np.square(vib_segment - np.mean(vib_segment)))))
                heatmap_data.append({
                    'date_str': p['date_str'],
                    'daily_pass': p['daily_pass'],
                    'mileage_bin_m': float(bin_centers[i]),
                    'mileage_start_m': float(lo),
                    'mileage_end_m': float(hi),
                    'rms': rms,
                    'n_vib_samples': len(vib_segment),
                    'mean_dist_to_track_m': float(np.mean(dists_good[in_bin]) if 'dists_good' in dir() else np.mean(dists[good_mask][in_bin])),
                })

        # Store full profile for this pass
        mileage_profiles[(p['date_str'], p['daily_pass'])] = {
            'mileages': mileages_good,
            'timestamps': timestamps_good,
        }

    except Exception as e:
        continue

heatmap_df = pd.DataFrame(heatmap_data)
print(f"  Total mileage-bin records: {len(heatmap_df)}")
print(f"  Unique passes with data: {heatmap_df.groupby(['date_str','daily_pass']).ngroups}")

# ── Aggregate heatmap ────────────────────────────────────────────────

print("\n[4/6] Building vibration heatmap...")

# Per mileage bin: mean RMS, std RMS, n passes
mileage_agg = heatmap_df.groupby('mileage_bin_m').agg(
    mean_rms=('rms', 'mean'),
    median_rms=('rms', 'median'),
    std_rms=('rms', 'std'),
    p95_rms=('rms', lambda x: np.quantile(x, 0.95)),
    n_passes=('date_str', 'nunique'),
    n_records=('rms', 'count'),
).reset_index()

# Normalize: z-score per mileage bin relative to entire track
global_mean = mileage_agg['mean_rms'].mean()
global_std = mileage_agg['mean_rms'].std()
mileage_agg['z_score'] = (mileage_agg['mean_rms'] - global_mean) / global_std

# ── Find hotspots ────────────────────────────────────────────────────

print("\n[5/6] Identifying vibration hotspots...")

# A hotspot is a mileage bin with:
# - mean RMS > global_mean + 2σ (z > 2)
# - at least 5 passes contributing
hotspots = mileage_agg[
    (mileage_agg['z_score'] > 2.0) &
    (mileage_agg['n_passes'] >= 5)
].sort_values('z_score', ascending=False)

print(f"\n  Vibration hotspots (z > 2σ, ≥5 passes):")
if len(hotspots) > 0:
    for _, h in hotspots.iterrows():
        print(f"    {h['mileage_bin_m']:.0f}m: RMS={h['mean_rms']:.4f}g, "
              f"z={h['z_score']:.1f}, n={int(h['n_passes'])} passes")
else:
    print("    No hotspots exceeding 2σ threshold")

# Known infrastructure locations
known_points = [
    (416, "Mt. Washington Tunnel"),
    (988, "Panhandle Bridge Switches (inbound)"),
    (1968, "Panhandle Bridge Switches (outbound)"),
]

print(f"\n  Known infrastructure points:")
for m, desc in known_points:
    nearby = mileage_agg[np.abs(mileage_agg['mileage_bin_m'] - m) < 100]
    if len(nearby) > 0:
        avg_rms = nearby['mean_rms'].mean()
        z_avg = nearby['z_score'].mean()
        print(f"    {m}m ({desc}): nearby RMS={avg_rms:.4f}g, z={z_avg:.1f}")
    else:
        print(f"    {m}m ({desc}): no data in this area")

# ── Report ───────────────────────────────────────────────────────────

print("\n[6/6] Generating report...")

report = []
report.append("=" * 80)
report.append("REGION 2 MILEAGE-VIBRATION CORRELATION REPORT")
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append("=" * 80)

report.append(f"\n## 1. ANALYSIS PARAMETERS")
report.append(f"  Sampled passes: {N_SAMPLE}")
report.append(f"  Mileage bin size: {BIN_SIZE_M}m")
report.append(f"  Sensor: Bogie S3 (vertical)")
report.append(f"  Track: Inbound only")

report.append(f"\n## 2. GLOBAL STATISTICS")
report.append(f"  Mean track RMS: {global_mean:.4f}g")
report.append(f"  RMS std across track: {global_std:.4f}g")
report.append(f"  Mileage bins with data: {len(mileage_agg)}")

report.append(f"\n## 3. VIBRATION HOTSPOTS (z > 2σ)")
if len(hotspots) > 0:
    for _, h in hotspots.iterrows():
        report.append(f"  {h['mileage_bin_m']:.0f}m: z={h['z_score']:.1f}, "
                      f"RMS={h['mean_rms']:.4f}g, n={int(h['n_passes'])}")
else:
    report.append(f"  No hotspots above 2σ threshold")
    report.append(f"  Top 5 bins by RMS:")
    top5 = mileage_agg.nlargest(5, 'mean_rms')
    for _, h in top5.iterrows():
        report.append(f"    {h['mileage_bin_m']:.0f}m: RMS={h['mean_rms']:.4f}g, "
                      f"z={h['z_score']:.1f}")

report.append(f"\n## 4. KNOWN INFRASTRUCTURE POINTS")
for m, desc in known_points:
    nearby = mileage_agg[np.abs(mileage_agg['mileage_bin_m'] - m) < 100]
    if len(nearby) > 0:
        report.append(f"  {m}m {desc}: nearby RMS={nearby['mean_rms'].mean():.4f}g, "
                      f"z={nearby['z_score'].mean():.1f}")

report.append(f"\n## 5. IMPLICATIONS")
report.append(f"  - Hotspots identified purely from vibration data (no maintenance labels)")
report.append(f"  - Cross-reference with maintenance events to see if hotspots align with known faults")
report.append(f"  - Persistent high-RMS locations are candidates for proactive maintenance")

report_str = "\n".join(report)
print(f"\n{report_str}")

# ── Save ─────────────────────────────────────────────────────────────

heatmap_df.to_csv(OUT_DIR / "L5_mileage_rms_raw.csv", index=False, encoding='utf-8-sig')
mileage_agg.to_csv(OUT_DIR / "L5_mileage_rms_aggregated.csv", index=False, encoding='utf-8-sig')
hotspots.to_csv(OUT_DIR / "L5_hotspots.csv", index=False, encoding='utf-8-sig')
with open(OUT_DIR / "L5_mileage_vibration_report.txt", 'w', encoding='utf-8') as f:
    f.write(report_str)

print(f"\nOutputs saved to: {OUT_DIR}")
print("Done — Layer 5 complete. All 5 layers finished.")
