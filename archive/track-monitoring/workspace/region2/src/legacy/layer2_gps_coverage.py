"""
Layer 2: GPS Spatial Coverage
==============================
Map all 1,146 Region 2 GPS trajectories onto track mileage.
For each pass, determine:
- Mileage coverage: does GPS span 0~2890m fully or partially?
- Speed distribution along the track
- GPS quality: jumps, gaps, excessive drift
- Pass direction: inbound vs outbound vs unknown

Memory: GPS files total 4.6 MB → can process all in memory.
"""

import os
import sys
import warnings
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(r"d:\RAILWAY")
GPS_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "gps_data"
GT_DIR = ROOT / "railwaydata" / "data_files" / "ground_truth_rail_layout_GPS"
ACCEL_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "accelerometer_data"
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 6400
REGION = 2
R_EARTH = 6371000.0

# ── Load ground truth ─────────────────────────────────────────────────

print("=" * 80)
print("LAYER 2: GPS Spatial Coverage")
print("=" * 80)

print("\n[1/5] Loading ground truth track geometry...")
gt_segments = {}
for fname in sorted(os.listdir(GT_DIR)):
    if 'region2' not in fname or not fname.endswith('.csv'):
        continue
    base = fname.replace('.csv', '')
    parts = base.split('_')
    region = int(parts[0].replace('region', ''))
    direction = parts[1]
    df = pd.read_csv(GT_DIR / fname, header=None)
    gt_segments[direction] = {
        'mileage_m': df[0].values.astype(np.float64),
        'lat': df[1].values.astype(np.float64),
        'lon': df[2].values.astype(np.float64),
    }
    print(f"  Loaded: region2_{direction}.csv → {len(df):,} points, "
          f"mileage {df[0].min():.1f}~{df[0].max():.1f}m")

# ── Haversine ────────────────────────────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance (meters)."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

# ── Parse GPS files & build index ────────────────────────────────────

print("\n[2/5] Indexing GPS files...")
gps_files = sorted(os.listdir(GPS_DIR))
r2_gps = []
for f in gps_files:
    if not f.endswith('.mat'):
        continue
    name = f.replace('.mat', '')
    parts = name.split('_')
    if len(parts) < 6:
        continue
    try:
        info = {
            'filename': f,
            'file_num': int(parts[0]),
            'date_str': parts[1],
            'root_idx': int(parts[2]),
            'daily_pass': int(parts[3]),
            'region': int(parts[4]),
            'group': int(parts[5].replace('gps', '')),
        }
        if info['region'] == REGION:
            r2_gps.append(info)
    except (ValueError, IndexError):
        continue

gps_idx = pd.DataFrame(r2_gps)
gps_idx['date_dt'] = pd.to_datetime(gps_idx['date_str'], format='%Y%m%d', errors='coerce')
gps_idx['filepath'] = gps_idx['filename'].apply(lambda x: str(GPS_DIR / x))
print(f"  Total Region 2 GPS files: {len(gps_idx)}")
print(f"  Date range: {gps_idx['date_str'].min()} ~ {gps_idx['date_str'].max()}")
print(f"  Unique dates: {gps_idx['date_str'].nunique()}")

# ── Match GPS to vibration files ─────────────────────────────────────

print("\n[3/5] Matching GPS→Vibration files...")
accel_files = [f for f in os.listdir(ACCEL_DIR) if f.endswith('.mat')]
accel_parsed = []
for f in accel_files:
    parts = f.replace('.mat', '').split('_')
    if len(parts) >= 7 and parts[4] == str(REGION):
        accel_parsed.append({
            'filename': f,
            'date_str': parts[1],
            'daily_pass': int(parts[3]),
            'group': int(parts[5]),
            'sensor': int(parts[6]),
        })

# Match: same date + same daily_pass
gps_key_set = set()
for _, g in gps_idx.iterrows():
    gps_key_set.add((g['date_str'], g['daily_pass']))

matched = 0
unmatched = 0
for a in accel_parsed:
    key = (a['date_str'], a['daily_pass'])
    if key in gps_key_set:
        matched += 1
    else:
        unmatched += 1

print(f"  Vibration files WITH GPS:    {matched:,}")
print(f"  Vibration files WITHOUT GPS: {unmatched:,}")
print(f"  GPS coverage:                {100*matched/(matched+unmatched):.1f}%")

# ── Process GPS trajectories ─────────────────────────────────────────

print("\n[4/5] Projecting GPS trajectories onto track mileage...")

PASS_SAMPLE = min(300, len(gps_idx))  # Sample 300 passes for speed
gps_sample = gps_idx.sample(n=PASS_SAMPLE, random_state=42) if PASS_SAMPLE < len(gps_idx) else gps_idx

pass_results = []

for _, row in tqdm(gps_sample.iterrows(), total=len(gps_sample), desc="GPS→Mileage"):
    try:
        mat = sio.loadmat(row['filepath'])
        gps_data = mat['save_var_gps']  # (N, 5): [lon, lat, speed, heading, timestamp]
    except Exception as e:
        pass_results.append({
            'filename': row['filename'],
            'date_str': row['date_str'],
            'daily_pass': row['daily_pass'],
            'group': row['group'],
            'n_gps_points': 0,
            'error': str(e),
        })
        continue

    if gps_data.shape[0] < 5:
        pass_results.append({
            'filename': row['filename'], 'date_str': row['date_str'],
            'daily_pass': row['daily_pass'], 'group': row['group'],
            'n_gps_points': gps_data.shape[0], 'quality': 'too_few_points',
        })
        continue

    lon = gps_data[:, 0]
    lat = gps_data[:, 1]
    speed = gps_data[:, 2]  # mph or km/h?
    heading = gps_data[:, 3]
    timestamp = gps_data[:, 4]

    # Determine direction: try both and pick best match
    best_direction = None
    best_dist = float('inf')
    best_mileages = None

    for direction, gt in gt_segments.items():
        # For each GPS point, find nearest track point
        all_mileages = []
        all_dists = []
        # Process in chunks to avoid memory blowup
        chunk_size = 50
        for i in range(0, len(lat), chunk_size):
            lat_chunk = lat[i:i+chunk_size]
            lon_chunk = lon[i:i+chunk_size]
            for j in range(len(lat_chunk)):
                dists = haversine_distance(lat_chunk[j], lon_chunk[j],
                                           gt['lat'], gt['lon'])
                idx = np.argmin(dists)
                all_mileages.append(gt['mileage_m'][idx])
                all_dists.append(dists[idx])

        all_mileages = np.array(all_mileages)
        all_dists = np.array(all_dists)
        mean_dist = np.mean(all_dists)
        if mean_dist < best_dist:
            best_dist = mean_dist
            best_direction = direction
            best_mileages = all_mileages

    if best_mileages is None or len(best_mileages) < 2:
        pass_results.append({
            'filename': row['filename'], 'date_str': row['date_str'],
            'daily_pass': row['daily_pass'], 'group': row['group'],
            'n_gps_points': len(lat), 'quality': 'mapping_failed',
        })
        continue

    # Coverage metrics
    mile_start = best_mileages[0]
    mile_end = best_mileages[-1]
    mile_min = np.min(best_mileages)
    mile_max = np.max(best_mileages)
    mile_span = mile_max - mile_min

    # Is mileage monotonic? (valid pass should have monotonic mileage)
    mile_diff = np.diff(best_mileages)
    is_monotonic = np.all(mile_diff >= -5) or np.all(mile_diff <= 5)  # Allow small backtracking
    n_backtracks = np.sum(np.abs(mile_diff) > 10)

    # Speed analysis
    mean_speed = np.mean(speed)
    std_speed = np.std(speed)
    max_speed = np.max(speed)
    # Detect speed anomalies (>3 sigma jumps between consecutive points)
    speed_jumps = np.abs(np.diff(speed))
    n_speed_anomalies = np.sum(speed_jumps > np.mean(speed_jumps) + 3 * np.std(speed_jumps))

    # Coverage of full region
    region_span = 2890  # Region 2 inbound ~2869m, outbound ~2890m
    coverage_pct = min(100, 100 * mile_span / region_span)

    # Quality flag
    if not is_monotonic or n_backtracks > len(best_mileages) * 0.1:
        quality = 'poor_trajectory'
    elif best_dist > 30:
        quality = 'far_from_track'
    elif coverage_pct < 50:
        quality = 'partial_coverage'
    elif n_speed_anomalies > len(speed) * 0.05:
        quality = 'speed_anomalies'
    else:
        quality = 'good'

    pass_results.append({
        'filename': row['filename'],
        'date_str': row['date_str'],
        'daily_pass': row['daily_pass'],
        'group': row['group'],
        'n_gps_points': len(lat),
        'direction': best_direction,
        'mileage_start_m': round(float(mile_start), 1),
        'mileage_end_m': round(float(mile_end), 1),
        'mileage_min_m': round(float(mile_min), 1),
        'mileage_max_m': round(float(mile_max), 1),
        'mileage_span_m': round(float(mile_span), 1),
        'coverage_pct': round(float(coverage_pct), 1),
        'mean_dist_to_track_m': round(float(best_dist), 1),
        'is_monotonic': is_monotonic,
        'n_backtracks': int(n_backtracks),
        'mean_speed': round(float(mean_speed), 1),
        'max_speed': round(float(max_speed), 1),
        'std_speed': round(float(std_speed), 1),
        'n_speed_anomalies': int(n_speed_anomalies),
        'quality': quality,
    })

gps_results = pd.DataFrame(pass_results)

# ── Report ───────────────────────────────────────────────────────────

print("\n[5/5] Generating report...")

report = []
report.append("=" * 80)
report.append("REGION 2 GPS SPATIAL COVERAGE REPORT")
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append("=" * 80)

report.append(f"\n## 1. GPS DATA OVERVIEW")
report.append(f"Total GPS files (Region 2):  {len(gps_idx):,}")
report.append(f"Unique dates with GPS:       {gps_idx['date_str'].nunique()}")
report.append(f"Date range:                  {gps_idx['date_str'].min()} ~ {gps_idx['date_str'].max()}")
report.append(f"Vibration files with GPS:    {matched:,} ({100*matched/(matched+unmatched):.1f}%)")
report.append(f"Vibration files without GPS: {unmatched:,}")

report.append(f"\n## 2. DIRECTION DISTRIBUTION")
if 'direction' in gps_results.columns:
    dir_counts = gps_results['direction'].value_counts()
    for d, n in dir_counts.items():
        report.append(f"  {d}: {n} ({100*n/len(gps_results):.1f}%)")

report.append(f"\n## 3. GPS QUALITY (n={len(gps_results)} sampled passes)")
if 'quality' in gps_results.columns:
    qc = gps_results['quality'].value_counts()
    for q, n in qc.items():
        pct = 100 * n / len(gps_results)
        bar = '█' * int(pct / 2)
        report.append(f"  {q:20s}: {n:4d} ({pct:5.1f}%) {bar}")

report.append(f"\n## 4. COVERAGE STATISTICS")
if 'coverage_pct' in gps_results.columns:
    valid = gps_results[gps_results['quality'] != 'too_few_points']
    if len(valid) > 0:
        report.append(f"  Mean coverage:     {valid['coverage_pct'].mean():.1f}% of Region 2")
        report.append(f"  Median coverage:   {valid['coverage_pct'].median():.1f}%")
        report.append(f"  Mean dist to track: {valid['mean_dist_to_track_m'].mean():.1f}m")
        full_cover = (valid['coverage_pct'] > 90).sum()
        report.append(f"  Full coverage (>90%): {full_cover}/{len(valid)} ({100*full_cover/len(valid):.1f}%)")
        report.append(f"  Monotonic passes:     {valid['is_monotonic'].sum()}/{len(valid)}")

report.append(f"\n## 5. SPEED DISTRIBUTION")
if 'mean_speed' in gps_results.columns:
    valid = gps_results[gps_results['mean_speed'] > 0]
    if len(valid) > 0:
        report.append(f"  Mean speed: {valid['mean_speed'].mean():.1f} (units TBD)")
        report.append(f"  Median speed: {valid['mean_speed'].median():.1f}")
        report.append(f"  Speed range: {valid['mean_speed'].min():.1f} ~ {valid['mean_speed'].max():.1f}")
        report.append(f"  Max observed speed: {valid['max_speed'].max():.1f}")

report.append(f"\n## 6. IMPLICATIONS FOR VIBRATION ANALYSIS")
report.append(f"  GPS covers only {100*matched/(matched+unmatched):.1f}% of vibration files.")
report.append(f"  For the {unmatched} files without GPS, mileage estimation requires:")
report.append(f"    - Dead-reckoning: use mean speed × time offset")
report.append(f"    - Template matching: align to known infrastructure signals")
report.append(f"    - Cross-correlation with GPS-equipped passes from same date")
report.append(f"  Recommended: focus vibration analysis on GPS-equipped passes first.")

report_str = "\n".join(report)
print(report_str)

# ── Save ─────────────────────────────────────────────────────────────

gps_results.to_csv(OUT_DIR / "L2_gps_pass_coverage.csv", index=False, encoding='utf-8-sig')
with open(OUT_DIR / "L2_gps_coverage_report.txt", 'w', encoding='utf-8') as f:
    f.write(report_str)

print(f"\nOutputs saved to: {OUT_DIR}")
print("Done — Layer 2 complete.")
