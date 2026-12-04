"""
Build improved labels for Region 5 tamping detection.
Addresses three issues in strict60:
  1. Temporal mixing (pre- vs post-maintenance)
  2. No degradation time control
  3. Includes time_diff_days for analysis

Output:
  - labels_strict60_filtered.csv: strict60 with time filtering
  - labels_pre_maintenance.csv: only maint AFTER pass (predictive)
  - labels_post_maintenance.csv: only maint BEFORE pass (degradation monitoring)
  - labels_degradation_levels.csv: graded by time since/before maintenance
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WS = Path("d:/RAILWAY/workspace/region5")
OUT_DIR = WS / "data_processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load original labels ──
labels = pd.read_csv(OUT_DIR / "labels_strict60_region5.csv")
print(f"Original labels: {len(labels)} rows")

# Parse dates
labels['pass_date'] = pd.to_datetime(labels['pass_id'].str[:8], format='%Y%m%d')
labels['maint_date'] = pd.to_datetime(labels['maintenance_date'])
labels['days_diff'] = (labels['maint_date'] - labels['pass_date']).dt.days

# ── Filter tamping only ──
tamping = labels[labels['maintenance_type'].str.contains('tamping', na=False)].copy()
print(f"Tamping-related: {len(tamping)}")

# ── Analysis ──
print(f"\n=== Temporal Distribution ===")
print(f"days_diff: min={tamping['days_diff'].min()}  median={tamping['days_diff'].median():.0f}  max={tamping['days_diff'].max()}")
print(f"Maint AFTER pass (pre-maintenance detection):  {(tamping['days_diff']>0).sum():>6}  ({((tamping['days_diff']>0).sum()/len(tamping)*100):.1f}%)")
print(f"Maint BEFORE pass (post-maintenance monitoring): {(tamping['days_diff']<0).sum():>6}  ({((tamping['days_diff']<0).sum()/len(tamping)*100):.1f}%)")
print(f"Same day:                                       {(tamping['days_diff']==0).sum():>6}")

# ── Vehicle info ──
print(f"\n=== Vehicle ===")
print("Vehicle: LRV4306 (Light Rail Vehicle)")
print("Axes: x (longitudinal), y (lateral/transverse), z (vertical)")
print("Sampling: 6400 Hz")
print(f"Region 5 passes: {tamping['pass_id'].nunique()}")
print(f"Maintenance events: {tamping['matched_event_id'].nunique()}")

# ═══════════════════════════════════════════════════════════════
# Scheme A: strict60_filtered — add time filter
# ═══════════════════════════════════════════════════════════════
print(f"\n=== Scheme A: strict60_filtered ===")

# Keep: maint AFTER pass by 0-60 days (pre-maintenance, degradation detected before fix)
# Keep: maint BEFORE pass by 30-365 days (post-maintenance, has had time to degrade)
pre_maint = tamping[(tamping['days_diff'] > 0) & (tamping['days_diff'] <= 60)]
post_maint = tamping[(tamping['days_diff'] < 0) & (tamping['days_diff'] >= -365)]

filtered = pd.concat([pre_maint, post_maint])
print(f"  Pre-maintenance (maint 1-60d after pass):  {len(pre_maint)}")
print(f"  Post-maintenance (maint 30-365d before pass): {len(post_maint)}")
print(f"  Total filtered: {len(filtered)}")

filtered.drop(columns=['pass_date','maint_date'], inplace=True)
filtered.to_csv(OUT_DIR / "labels_strict60_filtered.csv", index=False)

# ═══════════════════════════════════════════════════════════════
# Scheme B: Split pre vs post maintenance
# ═══════════════════════════════════════════════════════════════
print(f"\n=== Scheme B: Pre/Post Split ===")

# Pre-maintenance: pass BEFORE maintenance (days_diff > 0)
# Use cases: predictive maintenance — "can we detect where tamping is needed?"
pre = tamping[(tamping['days_diff'] > 0) & (tamping['days_diff'] <= 60)].copy()
pre['scenario'] = 'predictive'

# Post-maintenance: pass AFTER maintenance (days_diff < 0)
# Use cases: degradation monitoring — "has the tamped track degraded?"
post = tamping[(tamping['days_diff'] < 0) & (tamping['days_diff'] >= -365)].copy()
post['scenario'] = 'monitoring'

print(f"  Predictive (pre-maint): {len(pre)} rows, {pre['pass_id'].nunique()} passes")
print(f"  Monitoring (post-maint): {len(post)} rows, {post['pass_id'].nunique()} passes")

pre.drop(columns=['pass_date','maint_date'], inplace=True)
post.drop(columns=['pass_date','maint_date'], inplace=True)
pre.to_csv(OUT_DIR / "labels_pre_maintenance.csv", index=False)
post.to_csv(OUT_DIR / "labels_post_maintenance.csv", index=False)

# ═══════════════════════════════════════════════════════════════
# Scheme C: Degradation levels
# ═══════════════════════════════════════════════════════════════
print(f"\n=== Scheme C: Degradation Levels ===")

def classify_degradation(days_diff):
    """Classify degradation level based on time relative to maintenance."""
    if days_diff > 0:
        # Pre-maintenance: how close to maintenance date
        if days_diff <= 30:
            return 2  # Severe: maintenance needed within 30 days
        elif days_diff <= 60:
            return 1  # Moderate: maintenance scheduled within 60 days
        else:
            return 0  # Mild: far from maintenance
    else:
        # Post-maintenance: how long since maintenance
        abs_days = abs(days_diff)
        if abs_days >= 180:
            return 2  # Severe: >6 months since last tamping
        elif abs_days >= 90:
            return 1  # Moderate: 3-6 months since tamping
        else:
            return 0  # Mild: recently tamped (<3 months)

tamping['degradation_level'] = tamping['days_diff'].apply(classify_degradation)
level_counts = tamping['degradation_level'].value_counts().sort_index()
print(f"  Level 0 (mild):    {level_counts.get(0, 0)}")
print(f"  Level 1 (moderate): {level_counts.get(1, 0)}")
print(f"  Level 2 (severe):   {level_counts.get(2, 0)}")

graded = tamping.drop(columns=['pass_date','maint_date'])
graded.to_csv(OUT_DIR / "labels_degradation_levels.csv", index=False)

# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("LABEL FILES GENERATED:")
print(f"  1. {OUT_DIR / 'labels_strict60_filtered.csv'}")
print(f"     → strict60 with time filtering (pre 0-60d + post 30-365d)")
print(f"  2. {OUT_DIR / 'labels_pre_maintenance.csv'}")
print(f"     → Predictive maintenance scenario only")
print(f"  3. {OUT_DIR / 'labels_post_maintenance.csv'}")
print(f"     → Degradation monitoring scenario only")
print(f"  4. {OUT_DIR / 'labels_degradation_levels.csv'}")
print(f"     → Three-level degradation severity labels")
print(f"\nKey metadata columns added: days_diff, scenario, degradation_level")
print("DONE.")
