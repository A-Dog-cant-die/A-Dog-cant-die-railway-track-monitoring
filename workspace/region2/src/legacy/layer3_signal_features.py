"""
Layer 3: Vibration Signal Feature Analysis
===========================================
Deep dive into signal characteristics across groups, sensors, and passes.

Analyses:
1. RMS/peak/crest-factor/kurtosis distribution by group & sensor
2. Sensor cross-correlation within same pass (bogie sensors 1-5)
3. Bogie vs car-body comparison
4. Signal quality: dead channels, extreme values, stationarity
5. Short/long signal duration analysis

Strategy: sample 300 passes, load all 5 sensors × Group 1 + 5 sensors × Group 2
Memory: 300 × 10 × 360k samples × 8 bytes ≈ 8.6 GB → too much.
Instead: load 1 sensor at a time, compute features, discard signal.
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
from scipy import stats as sp_stats
from scipy.signal import welch, find_peaks
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(r"d:\RAILWAY")
ACCEL_DIR = ROOT / "railwaydata" / "data_files" / "LRV4306" / "accelerometer_data"
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 6400
REGION = 2

# ── Build file index ─────────────────────────────────────────────────

print("=" * 80)
print("LAYER 3: Vibration Signal Feature Analysis")
print("=" * 80)

print("\n[1/6] Building pass-sensor index...")
all_files = sorted(os.listdir(ACCEL_DIR))
r2_files = []
for f in all_files:
    if not f.endswith('.mat'):
        continue
    parts = f.replace('.mat', '').split('_')
    if len(parts) >= 7 and parts[4] == str(REGION):
        try:
            r2_files.append({
                'filename': f,
                'filepath': str(ACCEL_DIR / f),
                'date_str': parts[1],
                'root_idx': int(parts[2]),
                'daily_pass': int(parts[3]),
                'region': int(parts[4]),
                'group': int(parts[5]),
                'sensor': int(parts[6]),
            })
        except (ValueError, IndexError):
            continue

r2_df = pd.DataFrame(r2_files)
print(f"  Total: {len(r2_df):,} files")

# Group by (date_str, root_idx, daily_pass) = one "pass instance"
pass_keys = r2_df.groupby(['date_str', 'root_idx', 'daily_pass'])
n_passes = len(pass_keys)
print(f"  Unique passes: {n_passes:,}")

# ── Sample passes for deep analysis ──────────────────────────────────

print("\n[2/6] Selecting 300 random passes for deep analysis...")
np.random.seed(42)
pass_ids = list(pass_keys.groups.keys())
sampled_pass_ids = np.random.choice(
    len(pass_ids), size=min(300, len(pass_ids)), replace=False
)
sampled_passes = [pass_ids[i] for i in sampled_pass_ids]

# ── Feature extraction ──────────────────────────────────────────────

def compute_features(signal: np.ndarray, fs: float = FS) -> dict:
    """Extract comprehensive time/frequency features from a signal."""
    if len(signal) < 100:
        return {'n_samples': len(signal), 'error': 'too_short'}

    sig = signal.astype(np.float64)
    # Remove mean
    sig = sig - np.mean(sig)

    features = {'n_samples': len(sig), 'duration_sec': len(sig) / fs}

    # Time domain
    features['mean'] = float(np.mean(sig))
    features['std'] = float(np.std(sig))
    rms = float(np.sqrt(np.mean(np.square(sig))))
    features['rms'] = rms
    peak = float(np.max(np.abs(sig)))
    features['peak'] = peak
    features['peak_to_peak'] = float(np.max(sig) - np.min(sig))
    features['crest_factor'] = peak / rms if rms > 0 else 0.0
    features['skewness'] = float(sp_stats.skew(sig))
    features['kurtosis'] = float(sp_stats.kurtosis(sig, fisher=True))  # Excess kurtosis

    # Shape factors
    mean_abs = np.mean(np.abs(sig))
    features['shape_factor'] = rms / mean_abs if mean_abs > 0 else 0
    features['impulse_factor'] = peak / mean_abs if mean_abs > 0 else 0

    # Zero-crossing rate
    features['zero_crossing_rate'] = float(
        np.sum(np.abs(np.diff(np.signbit(sig)))) / len(sig)
    )

    # Clip detection
    clip_thresh = 0.999 * peak
    features['clip_ratio'] = float(np.sum(np.abs(sig) > clip_thresh) / len(sig))

    # Transient detection: moving RMS peaks
    win = int(0.5 * fs)  # 0.5s window
    if win > 10 and win < len(sig) // 4:
        squared = np.square(sig)
        kernel = np.ones(win) / win
        moving_rms = np.sqrt(np.convolve(squared, kernel, mode='same'))
        features['moving_rms_max'] = float(np.max(moving_rms))
        features['moving_rms_std'] = float(np.std(moving_rms))
        # Count significant transients (>3x global RMS)
        features['n_transients'] = int(np.sum(moving_rms > 3 * rms))
        features['transient_density'] = float(features['n_transients'] / len(sig))
    else:
        features['n_transients'] = 0
        features['transient_density'] = 0.0

    # Frequency domain (quick FFT)
    try:
        freqs, psd = welch(sig, fs=fs, nperseg=min(4096, len(sig)//4),
                          noverlap=min(2048, len(sig)//8))
        # Spectral centroid
        psd_sum = np.sum(psd)
        if psd_sum > 0:
            features['spectral_centroid_hz'] = float(np.sum(freqs * psd) / psd_sum)
            # Dominant frequency
            dom_idx = np.argmax(psd)
            features['dominant_freq_hz'] = float(freqs[dom_idx])
            features['dominant_power'] = float(psd[dom_idx])
            # Power in bands
            low_band = (freqs >= 10) & (freqs <= 100)
            mid_band = (freqs >= 100) & (freqs <= 500)
            high_band = (freqs >= 500) & (freqs <= 2000)
            total_power = psd_sum
            features['power_10_100hz'] = float(np.sum(psd[low_band]) / total_power) if total_power > 0 else 0
            features['power_100_500hz'] = float(np.sum(psd[mid_band]) / total_power) if total_power > 0 else 0
            features['power_500_2000hz'] = float(np.sum(psd[high_band]) / total_power) if total_power > 0 else 0
    except Exception:
        pass

    return features


print("\n[3/6] Computing features for sampled passes...")
feature_records = []

for date_str, root_idx, daily_pass in tqdm(sampled_passes, desc="Passes"):
    # Get all files for this pass
    pass_files = r2_df[
        (r2_df['date_str'] == date_str) &
        (r2_df['root_idx'] == root_idx) &
        (r2_df['daily_pass'] == daily_pass)
    ]

    pass_signals = {}
    for _, pf in pass_files.iterrows():
        try:
            with h5py.File(pf['filepath'], 'r') as f:
                sig = f['save_var'][:].flatten()
            pass_signals[(pf['group'], pf['sensor'])] = sig
        except Exception:
            continue

    # Compute features for each signal
    for (grp, sen), sig in pass_signals.items():
        feats = compute_features(sig)
        feats['date_str'] = date_str
        feats['root_idx'] = root_idx
        feats['daily_pass'] = daily_pass
        feats['group'] = grp
        feats['sensor'] = sen
        feats['filename'] = pass_files[
            (pass_files['group'] == grp) & (pass_files['sensor'] == sen)
        ]['filename'].values[0] if len(pass_files[
            (pass_files['group'] == grp) & (pass_files['sensor'] == sen)
        ]) > 0 else ''
        feature_records.append(feats)

    # Cross-sensor correlation (bogie group=1 only)
    bogie_signals = {s: pass_signals.get((1, s)) for s in range(1, 6)}
    if all(v is not None for v in bogie_signals.values()):
        # Trim to same length
        min_len = min(len(s) for s in bogie_signals.values())
        bogie_matrix = np.array([bogie_signals[s][:min_len] for s in range(1, 6)])
        corr = np.corrcoef(bogie_matrix)
        for i in range(5):
            for j in range(i+1, 5):
                record = {
                    'date_str': date_str,
                    'root_idx': root_idx,
                    'daily_pass': daily_pass,
                    'group': 1,
                    'sensor': f'{i+1}_{j+1}',
                    'feature_type': 'cross_correlation',
                    'rms': corr[i, j],
                    'filename': '',
                }
                feature_records.append(record)

feat_df = pd.DataFrame(feature_records)

# Separate correlation records
corr_df = feat_df[feat_df.get('feature_type') == 'cross_correlation'].copy()
sig_df = feat_df[feat_df.get('feature_type') != 'cross_correlation'].copy()

# ── Analysis ─────────────────────────────────────────────────────────

print("\n[4/6] Analyzing feature distributions...")

# 1. RMS by group and sensor
print("\n--- RMS by Group × Sensor ---")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = sig_df[(sig_df['group'] == grp) & (sig_df['sensor'].between(1, 5))]
    if len(subset) > 0:
        for sen in sorted(subset['sensor'].unique()):
            vals = subset[subset['sensor'] == sen]['rms'].dropna()
            if len(vals) > 0:
                print(f"  G{grp}({grp_name}) S{int(sen)}: RMS median={vals.median():.4f}g, "
                      f"mean={vals.mean():.4f}g, std={vals.std():.4f}g, "
                      f"p99={vals.quantile(0.99):.4f}g")

# 2. Crest factor distribution
print("\n--- Crest Factor Distribution ---")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = sig_df[(sig_df['group'] == grp) & (sig_df['sensor'] == 1)]
    cf = subset['crest_factor'].dropna()
    if len(cf) > 0:
        print(f"  G{grp}({grp_name}) Sensor1: CF median={cf.median():.1f}, "
              f"mean={cf.mean():.1f}, p95={cf.quantile(0.95):.1f}")

# 3. Kurtosis
print("\n--- Kurtosis (Excess) Distribution ---")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = sig_df[(sig_df['group'] == grp) & (sig_df['sensor'] == 1)]
    kt = subset['kurtosis'].dropna()
    if len(kt) > 0:
        print(f"  G{grp}({grp_name}) Sensor1: median={kt.median():.1f}, "
              f"mean={kt.mean():.1f}, p95={kt.quantile(0.95):.1f}")

# 4. Sensor cross-correlation
print("\n--- Bogie Sensor Cross-Correlation ---")
if len(corr_df) > 0:
    for sensor_pair in sorted(corr_df['sensor'].unique()):
        vals = corr_df[corr_df['sensor'] == sensor_pair]['rms'].dropna()
        if len(vals) > 0:
            print(f"  Sensors {sensor_pair}: mean corr={vals.mean():.3f}, "
                  f"median={vals.median():.3f}")

# 5. Signal duration issues
print("\n--- Signal Duration Analysis ---")
durations = sig_df[sig_df['sensor'] == 1]['duration_sec'].dropna()
print(f"  Mean: {durations.mean():.0f}s, Median: {durations.median():.0f}s")
print(f"  Range: {durations.min():.0f}s ~ {durations.max():.0f}s")
short = (durations < 10).sum()
zero_dur = (durations < 1).sum()
print(f"  <10s: {short} files ({100*short/len(durations):.1f}%)")
print(f"  <1s:  {zero_dur} files ({100*zero_dur/len(durations):.1f}%)")

# 6. Frequency content
print("\n--- Frequency Domain ---")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = sig_df[(sig_df['group'] == grp) & (sig_df['sensor'] == 1)]
    for band in ['spectral_centroid_hz', 'dominant_freq_hz']:
        vals = subset[band].dropna() if band in subset.columns else pd.Series()
        if len(vals) > 0:
            print(f"  G{grp}({grp_name}) {band}: median={vals.median():.1f}Hz, "
                  f"mean={vals.mean():.1f}Hz")

# 7. Clipping check
print("\n--- Clipping Detection ---")
clip_files = sig_df[sig_df['clip_ratio'] > 0.0001]
print(f"  Files with >0.01% clipped samples: {len(clip_files)}/{len(sig_df)}")

# ── Report ───────────────────────────────────────────────────────────

print("\n[5/6] Generating report...")
report = []
report.append("=" * 80)
report.append("REGION 2 VIBRATION SIGNAL FEATURE REPORT")
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append("=" * 80)

report.append(f"\n## 1. SAMPLE OVERVIEW")
report.append(f"  Sampled passes: {len(sampled_passes)}")
report.append(f"  Total feature records: {len(sig_df)}")
report.append(f"  Correlation records: {len(corr_df)}")

report.append(f"\n## 2. RMS BY GROUP & SENSOR")
for grp in [1, 2]:
    grp_name = "Bogie (转向架)" if grp == 1 else "Car Body (车体)"
    report.append(f"\n  ### {grp_name}")
    for sen in sorted(sig_df[sig_df['group']==grp]['sensor'].dropna().unique()):
        if sen > 5:
            continue
        vals = sig_df[(sig_df['group']==grp) & (sig_df['sensor']==sen)]['rms'].dropna()
        if len(vals) > 0:
            report.append(f"  Sensor {int(sen)}: {vals.median():.4f}g (med), "
                          f"{vals.mean():.4f}g (mean), "
                          f"p99={vals.quantile(0.99):.4f}g")

report.append(f"\n## 3. CREST FACTOR (Sensor 1)")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    vals = sig_df[(sig_df['group']==grp) & (sig_df['sensor']==1)]['crest_factor'].dropna()
    if len(vals) > 0:
        report.append(f"  {grp_name}: med={vals.median():.1f}, mean={vals.mean():.1f}, "
                      f"p95={vals.quantile(0.95):.1f}")

report.append(f"\n## 4. BOGIE SENSOR CROSS-CORRELATION")
for sp in sorted(corr_df['sensor'].unique()):
    vals = corr_df[corr_df['sensor']==sp]['rms'].dropna()
    if len(vals) > 0:
        report.append(f"  {sp}: r={vals.mean():.3f} ± {vals.std():.3f}")

report.append(f"\n## 5. FREQUENCY CONTENT")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = sig_df[(sig_df['group']==grp) & (sig_df['sensor']==1)]
    for band in ['spectral_centroid_hz', 'dominant_freq_hz']:
        if band in subset.columns:
            vals = subset[band].dropna()
            if len(vals) > 0:
                report.append(f"  {grp_name} {band}: {vals.median():.0f}Hz median")

report.append(f"\n## 6. SIGNAL QUALITY FLAGS")
report.append(f"  Clipped files (>0.01%): {len(clip_files)}")
durations = sig_df[sig_df['sensor']==1]['duration_sec'].dropna()
if len(durations) > 0:
    report.append(f"  Very short (<10s): {(durations<10).sum()}")
    report.append(f"  Near-zero (<1s): {(durations<1).sum()}")

report_str = "\n".join(report)
print(report_str)

# ── Save ─────────────────────────────────────────────────────────────
sig_df.to_csv(OUT_DIR / "L3_signal_features.csv", index=False, encoding='utf-8-sig')
corr_df.to_csv(OUT_DIR / "L3_sensor_correlations.csv", index=False, encoding='utf-8-sig')
with open(OUT_DIR / "L3_signal_feature_report.txt", 'w', encoding='utf-8') as f:
    f.write(report_str)

print(f"\n[6/6] Outputs saved to: {OUT_DIR}")
print("Done — Layer 3 complete.")
