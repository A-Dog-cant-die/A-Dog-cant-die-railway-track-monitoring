"""
Layer 4: Pass-to-Pass Variability Baseline
===========================================
Measure normal vibration variation to establish statistical thresholds
for "significant change" detection.

Analyses:
1. Same-day RMS variability: CV of RMS within same date → normal ops noise
2. Cross-date RMS trend: Is there slow degradation over time?
3. Per-sensor stability ranking: Which sensors are most stable?
4. Statistical thresholds: 2σ and 3σ bounds for anomaly detection

Uses Layer 3 feature CSV as input — no need to reload .mat files.
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(r"d:\RAILWAY")
OUT_DIR = ROOT / "workspace" / "region2" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load Layer 3 features ────────────────────────────────────────────

print("=" * 80)
print("LAYER 4: Pass-to-Pass Variability Baseline")
print("=" * 80)

print("\n[1/5] Loading Layer 3 features...")
feat_df = pd.read_csv(OUT_DIR / "L3_signal_features.csv")
corr_df = pd.read_csv(OUT_DIR / "L3_sensor_correlations.csv")

# Filter to actual signal features (not correlation records)
sig_df = feat_df[feat_df['n_samples'].notna() & (feat_df['n_samples'] > 1000)].copy()
sig_df['date_dt'] = pd.to_datetime(sig_df['date_str'], format='%Y%m%d', errors='coerce')

print(f"  Valid signal records: {len(sig_df)}")
print(f"  Unique dates: {sig_df['date_str'].nunique()}")
print(f"  Unique passes: {sig_df.groupby(['date_str','root_idx','daily_pass']).ngroups}")

# ── 1. Same-day variability ──────────────────────────────────────────

print("\n[2/5] Computing same-day variability...")

# For each (date, sensor, group), compute RMS stats across passes
same_day_stats = sig_df.groupby(['date_str', 'group', 'sensor']).agg(
    n_passes=('daily_pass', 'nunique'),
    rms_mean=('rms', 'mean'),
    rms_std=('rms', 'std'),
    rms_cv=('rms', lambda x: np.std(x) / np.mean(x) if np.mean(x) > 0 else 0),
    rms_min=('rms', 'min'),
    rms_max=('rms', 'max'),
    peak_mean=('peak', 'mean'),
    crest_factor_mean=('crest_factor', 'mean'),
    kurtosis_mean=('kurtosis', 'mean'),
).reset_index()

# Only consider dates with >=2 passes for CV calculation
multi_pass = same_day_stats[same_day_stats['n_passes'] >= 2]

print(f"\n--- Same-day RMS Coefficient of Variation (CV) ---")
for grp in [1, 2]:
    grp_name = "Bogie" if grp == 1 else "Car Body"
    subset = multi_pass[multi_pass['group'] == grp]
    for sen in [1, 3, 5]:
        vals = subset[subset['sensor'] == sen]['rms_cv'].dropna()
        if len(vals) > 0:
            print(f"  G{grp}({grp_name}) S{sen}: CV median={vals.median():.3f}, "
                  f"mean={vals.mean():.3f}, p95={vals.quantile(0.95):.3f} "
                  f"(n={len(vals)} dates)")

# Overall CV distribution
all_cv = multi_pass['rms_cv'].dropna()
print(f"\n  All sensors: CV median={all_cv.median():.3f}, "
      f"CV p95={all_cv.quantile(0.95):.3f}")
print(f"  → Same-day RMS variation is typically {all_cv.median()*100:.1f}% of mean")
print(f"  → For anomaly detection, use {all_cv.quantile(0.95)*100:.0f}% as upper bound")

# ── 2. Cross-date RMS trend ──────────────────────────────────────────

print("\n[3/5] Analyzing cross-date RMS trends...")

# Focus on bogie S3 (vertical axis) for trend analysis
bogie_s3 = sig_df[(sig_df['group'] == 1) & (sig_df['sensor'] == 3)].copy()

# Per-date aggregation
date_trend = bogie_s3.groupby('date_str').agg(
    date_dt=('date_dt', 'first'),
    n_passes=('daily_pass', 'nunique'),
    rms_mean=('rms', 'mean'),
    rms_std=('rms', 'std'),
    rms_median=('rms', 'median'),
    rms_p95=('rms', lambda x: np.quantile(x, 0.95)),
    peak_mean=('peak', 'mean'),
    crest_factor_mean=('crest_factor', 'mean'),
    kurtosis_mean=('kurtosis', 'mean'),
).reset_index().sort_values('date_dt')

# Detect trend: linear regression RMS vs date
if len(date_trend) >= 5:
    x = (date_trend['date_dt'] - date_trend['date_dt'].min()).dt.days.values
    y = date_trend['rms_mean'].values
    slope, intercept, r_value, p_value, std_err = sp_stats.linregress(x, y)
    trend_direction = "increasing ↑" if slope > 0 else "decreasing ↓"
    print(f"  Bogie S3 RMS trend: {trend_direction}")
    print(f"    Slope: {slope*365:.4f} g/year (annual change)")
    print(f"    R²: {r_value**2:.4f}, p={p_value:.4f}")
    if p_value < 0.05:
        print(f"    ⚠ Statistically significant trend detected")
    else:
        print(f"    Not statistically significant (p={p_value:.3f})")

# Month-over-month stability
date_trend['year_month'] = date_trend['date_dt'].dt.strftime('%Y-%m')
monthly = date_trend.groupby('year_month').agg(
    rms_mean=('rms_mean', 'mean'),
    n_dates=('date_str', 'nunique'),
).sort_index()

print(f"\n--- Monthly RMS (Bogie S3) ---")
for _, r in monthly.iterrows():
    bar = '█' * int(r['rms_mean'] / monthly['rms_mean'].max() * 30) if monthly['rms_mean'].max() > 0 else ''
    print(f"  {r.name}: {r['rms_mean']:.4f}g ({int(r['n_dates'])} dates) {bar}")

# ── 3. Sensor stability ranking ──────────────────────────────────────

print("\n[4/5] Ranking sensor stability...")

stability = same_day_stats.groupby(['group', 'sensor']).agg(
    n_dates=('date_str', 'nunique'),
    mean_rms=('rms_mean', 'mean'),
    cv_of_daily_means=('rms_mean', lambda x: np.std(x) / np.mean(x) if np.mean(x) > 0 else 0),
).reset_index()

stability['stability_score'] = 1 / (1 + stability['cv_of_daily_means'])
stability = stability.sort_values('stability_score', ascending=False)

print(f"\n  {'Group':6s} {'Sens':5s} {'Dates':6s} {'Mean RMS':10s} {'CV(Daily)':10s} {'Stability':10s}")
print(f"  {'-'*60}")
for _, r in stability.iterrows():
    grp_name = "Bogie" if r['group'] == 1 else "CarBody"
    print(f"  {grp_name:6s} {int(r['sensor']):5d} {int(r['n_dates']):6d} "
          f"{r['mean_rms']:10.4f} {r['cv_of_daily_means']:10.3f} {r['stability_score']:10.3f}")

# ── 4. Statistical thresholds for anomaly detection ──────────────────

print("\n[5/5] Computing anomaly detection thresholds...")

# For each (group, sensor), compute baseline distribution
thresholds = {}
for grp in [1, 2]:
    for sen in range(1, 6):
        vals = sig_df[(sig_df['group'] == grp) & (sig_df['sensor'] == sen)]['rms'].dropna()
        if len(vals) < 10:
            continue
        key = f"G{grp}_S{int(sen)}"
        thresholds[key] = {
            'mean': vals.mean(),
            'std': vals.std(),
            'median': vals.median(),
            'p95': vals.quantile(0.95),
            'p99': vals.quantile(0.99),
            'threshold_2sigma': vals.mean() + 2 * vals.std(),
            'threshold_3sigma': vals.mean() + 3 * vals.std(),
        }

print(f"\n  {'Channel':10s} {'Median':8s} {'P95':8s} {'P99':8s} {'2σ':8s} {'3σ':8s}")
print(f"  {'-'*60}")
for key, t in sorted(thresholds.items()):
    print(f"  {key:10s} {t['median']:8.4f} {t['p95']:8.4f} {t['p99']:8.4f} "
          f"{t['threshold_2sigma']:8.4f} {t['threshold_3sigma']:8.4f}")

# ── Report ───────────────────────────────────────────────────────────

report = []
report.append("=" * 80)
report.append("REGION 2 PASS-TO-PASS VARIABILITY REPORT")
report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report.append("=" * 80)

report.append(f"\n## 1. SAME-DAY VARIABILITY")
report.append(f"  Median CV (all channels): {all_cv.median():.3f} ({all_cv.median()*100:.1f}%)")
report.append(f"  P95 CV: {all_cv.quantile(0.95):.3f} ({all_cv.quantile(0.95)*100:.0f}%)")
report.append(f"  → Typical same-day RMS variation: {all_cv.median()*100:.1f}% of mean")
report.append(f"  → Anomaly threshold (P95): {all_cv.quantile(0.95)*100:.0f}% above daily mean")

report.append(f"\n## 2. CROSS-DATE TREND (Bogie S3 — vertical axis)")
if len(date_trend) >= 5:
    report.append(f"  Annual RMS change: {slope*365:.4f} g/year")
    report.append(f"  R²: {r_value**2:.4f}, p={p_value:.4f}")
    report.append(f"  Direction: {trend_direction}")
    report.append(f"  Significant: {'Yes ⚠' if p_value < 0.05 else 'No (natural fluctuation)'}")

report.append(f"\n## 3. MOST STABLE CHANNELS")
for _, r in stability.head(5).iterrows():
    grp_name = "Bogie" if r['group'] == 1 else "CarBody"
    report.append(f"  G{r['group']:.0f}({grp_name}) S{int(r['sensor'])}: "
                  f"CV(daily)={r['cv_of_daily_means']:.3f}")

report.append(f"\n## 4. ANOMALY DETECTION THRESHOLDS (Bogie primary channels)")
for key in ['G1_S1', 'G1_S2', 'G1_S3']:
    if key in thresholds:
        t = thresholds[key]
        report.append(f"  {key}: 2σ={t['threshold_2sigma']:.4f}g, "
                      f"3σ={t['threshold_3sigma']:.4f}g, "
                      f"P99={t['p99']:.4f}g")

report.append(f"\n## 5. IMPLICATIONS")
report.append(f"  - Same-day natural variation is {all_cv.median()*100:.0f}% — use as baseline for 'normal'")
report.append(f"  - A maintenance effect must exceed {all_cv.quantile(0.95)*100:.0f}% RMS change to be detectable")
report.append(f"  - Bogie S3 (vertical) is the primary target channel for fault detection")
report.append(f"  - Cross-date trend analysis will determine if there's gradual rail degradation")

report_str = "\n".join(report)
print(f"\n{report_str}")

# ── Save ─────────────────────────────────────────────────────────────

same_day_stats.to_csv(OUT_DIR / "L4_same_day_variability.csv", index=False, encoding='utf-8-sig')
date_trend.to_csv(OUT_DIR / "L4_date_trend.csv", index=False, encoding='utf-8-sig')
stability.to_csv(OUT_DIR / "L4_sensor_stability.csv", index=False, encoding='utf-8-sig')
pd.DataFrame(thresholds).T.to_csv(OUT_DIR / "L4_anomaly_thresholds.csv", encoding='utf-8-sig')
with open(OUT_DIR / "L4_variability_report.txt", 'w', encoding='utf-8') as f:
    f.write(report_str)

print(f"\nOutputs saved to: {OUT_DIR}")
print("Done — Layer 4 complete.")
