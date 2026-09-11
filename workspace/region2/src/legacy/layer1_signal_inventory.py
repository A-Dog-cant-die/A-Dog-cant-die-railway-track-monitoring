"""
Layer 1: Region 2 Signal Inventory
===================================
Stream through 5,730 .mat files, keep only aggregate statistics.
Target memory: < 1 GB.

Outputs:
- data_calendar.csv — per-date pass counts, sensor coverage
- signal_stats.csv — per-file signal length, peak, RMS (sampled)
- sensor_coverage.csv — region×group×sensor cross-table
- signal_inventory_report.txt
"""

import os
import sys
import warnings
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timedelta

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm

# ── Paths ──
ROOT = Path(r"d:\RAILWAY")
ACCEL_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "accelerometer_data"
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 6400  # Sampling frequency
REGION = 2

# ── Parse filenames ──────────────────────────────────────────────────

def parse_filename(filename: str) -> dict:
    """Parse {file#}_{date}_{root}_{daily_pass}_{region}_{group}_{sensor}.mat"""
    name = filename.replace('.mat', '')
    parts = name.split('_')
    if len(parts) < 7:
        return None
    try:
        return {
            'filename': filename,
            'file_num': int(parts[0]),
            'date_str': parts[1],
            'root_idx': int(parts[2]),
            'daily_pass': int(parts[3]),
            'region': int(parts[4]),
            'group': int(parts[5]),
            'sensor': int(parts[6]),
        }
    except (ValueError, IndexError):
        return None


# ── Build file index ─────────────────────────────────────────────────

print("=" * 80)
print("LAYER 1: Region 2 Signal Inventory")
print("=" * 80)

print("\n[1/4] Building file index...")
all_files = sorted(os.listdir(ACCEL_DIR))
r2_records = []
for f in tqdm(all_files, desc="Scanning"):
    if not f.endswith('.mat'):
        continue
    info = parse_filename(f)
    if info and info['region'] == REGION:
        r2_records.append(info)

r2_idx = pd.DataFrame(r2_records)
r2_idx['date_dt'] = pd.to_datetime(r2_idx['date_str'], format='%Y%m%d', errors='coerce')
r2_idx['filepath'] = r2_idx['filename'].apply(lambda x: str(ACCEL_DIR / x))

n_total = len(r2_idx)
print(f"  Total Region 2 files: {n_total:,}")

# ── Date coverage ────────────────────────────────────────────────────

print("\n[2/4] Building data calendar...")
date_stats = r2_idx.groupby('date_str').agg(
    date_dt=('date_dt', 'first'),
    n_files=('filename', 'count'),
    n_passes=('daily_pass', 'nunique'),
    groups=('group', lambda x: ','.join(sorted(set(str(v) for v in x)))),
    sensors=('sensor', lambda x: ','.join(sorted(set(str(v) for v in x)))),
).reset_index().sort_values('date_str')

date_stats['day_of_week'] = date_stats['date_dt'].dt.day_name()
date_stats['year_month'] = date_stats['date_dt'].dt.strftime('%Y-%m')

print(f"  Date range: {date_stats['date_str'].min()} ~ {date_stats['date_str'].max()}")
print(f"  Unique dates: {len(date_stats)}")
print(f"  Unique passes: {r2_idx['daily_pass'].nunique()}")

# Identify gaps (>7 days without data)
date_stats = date_stats.sort_values('date_dt')
gaps = []
prev = None
for _, row in date_stats.iterrows():
    curr = row['date_dt']
    if prev is not None:
        gap_days = (curr - prev).days
        if gap_days > 7:
            gaps.append({'start': prev.strftime('%Y-%m-%d'),
                         'end': curr.strftime('%Y-%m-%d'),
                         'gap_days': gap_days})
    prev = curr

if gaps:
    print(f"\n  ⚠ Data gaps (>7 days):")
    for g in gaps:
        print(f"    {g['start']} → {g['end']} ({g['gap_days']} days)")
else:
    print(f"\n  ✓ No data gaps > 7 days (continuous sampling)")

# ── Signal length & basic stats (sampled: 500 random files) ──────────

print("\n[3/4] Sampling signal statistics (500 random files)...")
SAMPLE_N = 500
np.random.seed(42)
sample_files = r2_idx.sample(n=min(SAMPLE_N, n_total), random_state=42)

signal_records = []
for _, row in tqdm(sample_files.iterrows(), total=len(sample_files), desc="Sampling"):
    try:
        with h5py.File(row['filepath'], 'r') as f:
            sig = f['save_var'][:].flatten().astype(np.float64)
        # Basic stats — compute just enough
        signal_records.append({
            'filename': row['filename'],
            'date_str': row['date_str'],
            'group': row['group'],
            'sensor': row['sensor'],
            'daily_pass': row['daily_pass'],
            'n_samples': len(sig),
            'duration_sec': len(sig) / FS,
            'mean': float(np.mean(sig)),
            'std': float(np.std(sig)),
            'rms': float(np.sqrt(np.mean(np.square(sig)))),
            'peak': float(np.max(np.abs(sig))),
            'min': float(np.min(sig)),
            'max': float(np.max(sig)),
            'clip_ratio': float(np.sum(np.abs(sig) > 0.99 * np.max(np.abs(sig))) / len(sig)),
        })
    except Exception as e:
        signal_records.append({
            'filename': row['filename'],
            'error': str(e),
        })

sig_stats = pd.DataFrame(signal_records)

# ── Sensor coverage matrix ───────────────────────────────────────────

print("\n[4/4] Sensor coverage matrix...")
sensor_matrix = r2_idx.pivot_table(
    index='group', columns='sensor', values='filename',
    aggfunc='count', fill_value=0
)

# Per-pass completeness: how many sensors are present per pass
pass_completeness = r2_idx.groupby(['date_str', 'daily_pass', 'group']).agg(
    n_sensors=('sensor', 'nunique'),
    sensors_present=('sensor', lambda x: sorted(x.unique())),
).reset_index()

# ── Report ───────────────────────────────────────────────────────────

report_lines = []
report_lines.append("=" * 80)
report_lines.append("REGION 2 SIGNAL INVENTORY REPORT")
report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append("=" * 80)

report_lines.append(f"\n## 1. FILE OVERVIEW")
report_lines.append(f"Total .mat files: {n_total:,}")
report_lines.append(f"Total GPS files:  1,146 (separate directory)")
report_lines.append(f"Sampling rate:     {FS} Hz")
report_lines.append(f"Date range:        {date_stats['date_str'].min()} ~ {date_stats['date_str'].max()}")
report_lines.append(f"Unique dates:      {len(date_stats)}")
report_lines.append(f"Unique passes:     {r2_idx['daily_pass'].nunique()}")

report_lines.append(f"\n## 2. DATA CALENDAR (monthly)")
monthly = r2_idx.groupby(r2_idx['date_dt'].dt.strftime('%Y-%m')).agg(
    n_dates=('date_str', 'nunique'),
    n_files=('filename', 'count'),
    n_passes=('daily_pass', 'nunique'),
).sort_index()
for _, r in monthly.iterrows():
    bar = '█' * int(r['n_files'] / monthly['n_files'].max() * 40)
    report_lines.append(f"  {r.name}: {int(r['n_dates']):3d} days, {int(r['n_files']):5d} files, "
                        f"{int(r['n_passes']):3d} passes  {bar}")

report_lines.append(f"\n## 3. SENSOR COVERAGE")
report_lines.append(f"Group 1 (bogie/转向架, triaxial):  {len(r2_idx[r2_idx['group']==1]):,} files")
report_lines.append(f"Group 2 (car_body/车体, uniaxial): {len(r2_idx[r2_idx['group']==2]):,} files")
report_lines.append(f"\nSensor × Group matrix:")
report_lines.append(str(sensor_matrix))

report_lines.append(f"\n## 4. SIGNAL STATISTICS (n={len(sig_stats)} samples)")
if 'n_samples' in sig_stats.columns:
    valid = sig_stats.dropna(subset=['n_samples'])
    report_lines.append(f"  Duration:      {valid['duration_sec'].min():.0f}s ~ {valid['duration_sec'].max():.0f}s (mean {valid['duration_sec'].mean():.0f}s)")
    report_lines.append(f"  Sample count:  {int(valid['n_samples'].min()):,} ~ {int(valid['n_samples'].max()):,} (mean {int(valid['n_samples'].mean()):,})")
    report_lines.append(f"  RMS:           {valid['rms'].mean():.4f} g (median {valid['rms'].median():.4f} g)")
    report_lines.append(f"  Peak:          {valid['peak'].mean():.4f} g (median {valid['peak'].median():.4f} g)")
    report_lines.append(f"  Crest factor:  { (valid['peak'] / valid['rms']).mean():.2f} (avg Peak/RMS)")
    clip_files = valid[valid['clip_ratio'] > 0.001]
    report_lines.append(f"  Clipped files: {len(clip_files)} ({100*len(clip_files)/len(valid):.1f}% with >0.1% samples at ±max)")

report_lines.append(f"\n## 5. DATA GAPS (>7 days)")
if gaps:
    for g in gaps:
        report_lines.append(f"  {g['start']} → {g['end']}: {g['gap_days']} days")
else:
    report_lines.append(f"  None — data is continuous")

report_lines.append(f"\n## 6. SUMMARY")
report_lines.append(f"  Memory estimate for full-load analysis:")
n_full = n_total
avg_samples = valid['n_samples'].mean() if 'n_samples' in sig_stats.columns else 360000
per_file_mb = avg_samples * 8 / 1e6  # float64
total_gb = n_full * per_file_mb / 1e3
report_lines.append(f"    Per file: ~{per_file_mb:.1f} MB (float64)")
report_lines.append(f"    All files: ~{total_gb:.1f} GB")
report_lines.append(f"  → Must use streaming/batch processing, not full load")

report = "\n".join(report_lines)
print(report)

# ── Save outputs ─────────────────────────────────────────────────────

date_stats.to_csv(OUT_DIR / "L1_data_calendar.csv", index=False, encoding='utf-8-sig')
sig_stats.to_csv(OUT_DIR / "L1_signal_sample_stats.csv", index=False, encoding='utf-8-sig')
sensor_matrix.to_csv(OUT_DIR / "L1_sensor_coverage.csv", encoding='utf-8-sig')
pass_completeness.to_csv(OUT_DIR / "L1_pass_completeness.csv", index=False, encoding='utf-8-sig')

with open(OUT_DIR / "L1_signal_inventory_report.txt", 'w', encoding='utf-8') as f:
    f.write(report)

print(f"\nOutputs saved to: {OUT_DIR}")
print("Done — Layer 1 complete.")
