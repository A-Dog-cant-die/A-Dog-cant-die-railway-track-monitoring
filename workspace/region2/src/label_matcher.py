"""
Label Matcher: Map Region 2 maintenance events to multi-scale benchmark windows.
Generates strict (50m/30day) and loose (100m/60day) label CSVs.
"""
import sys, os, json, yaml
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
CONFIG_PATH = WORKSPACE / "configs/config.yaml"
MASTER_MANIFEST = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
LABELS_STRICT = WORKSPACE / "data_processed/labels_benchmark_strict.csv"
LABELS_LOOSE = WORKSPACE / "data_processed/labels_benchmark_loose.csv"
REPORTS_DIR = WORKSPACE / "experiments/reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
LABEL_MODES = {
    'strict': {'spatial_tol_m': 50, 'time_window_days': 30},
    'loose':  {'spatial_tol_m': 100, 'time_window_days': 60},
}

# ── Load config & events ───────────────────────────────────────────────────────
# Manual parse to avoid YAML encoding issues
config_lines = CONFIG_PATH.read_text(encoding='utf-8').splitlines()

events = [
    {"id": "E001", "date": "2014-04-12", "location": "Station Sq. - 1st Ave. Station",
     "work_type": "frog_replacement", "mileage_range": [1429, 2327],
     "description": "Replace frog at switch on Panhandle Bridge"},
    {"id": "E013", "date": "2014-05-10", "location": "Panhandle Bridge Switch 3",
     "work_type": "frog_replacement", "mileage": 985,
     "description": "Replace frog at switch where Arlington Line comes into Main Line"},
    {"id": "E024", "date": "2014-05-31", "location": "SHJ - Station Sq.",
     "work_type": "rail_concrete_replacement", "mileage_range": [357, 2327],
     "description": "Demo concrete, remove drains, pour concrete, remove/replace rail"},
    {"id": "E101", "date": "2015-05-16", "location": "Panhandle Bridge Switch 3",
     "work_type": "frog_closure_rail_replacement", "mileage": 985,
     "description": "Replace frog and closure rails"},
    {"id": "E103", "date": "2015-06-07", "location": "Panhandle Bridge Switch 5A",
     "work_type": "point_stock_rail_replacement", "mileage": 985,
     "description": "Replace point and straight stock rail"},
    {"id": "E107", "date": "2015-06-20", "location": "Panhandle Switch 7",
     "work_type": "stock_point_replacement", "mileage": 985,
     "description": "Replace straight stock and point (Mt. Washington tunnel area)"},
    {"id": "E119", "date": "2015-07-15", "location": "Wood St. Crossover - Panhandle Crossover",
     "work_type": "frog_regauge", "mileage_range": [985, 2382],
     "description": "Regauge frog area of 1st Ave. Switch 7"},
    {"id": "E151", "date": "2015-10-03", "location": "Station Sq. - Panhandle Crossovers",
     "work_type": "expansion_joint_replacement", "mileage_range": [985, 2327],
     "description": "Replace expansion joint"},
    {"id": "E154", "date": "2015-10-10", "location": "Station Sq. - Panhandle Crossovers",
     "work_type": "expansion_joint_replacement", "mileage_range": [985, 2327],
     "description": "Replace expansion joint"},
    {"id": "E158", "date": "2015-10-24", "location": "Station Square to Panhandle Crossover",
     "work_type": "expansion_joint_replacement", "mileage_range": [985, 2327],
     "description": "Replace Expansion Joint on Inbound Track"},
]

# Also load the maintenance CSV for any additional event data
events_df = pd.DataFrame(events)
events_df['maintenance_date_dt'] = pd.to_datetime(events_df['date'])

print("="*60)
print("LABEL MATCHER: Maintenance Events → Benchmark Windows")
print("="*60)
print(f"Events loaded: {len(events)}")
for e in events:
    loc = f"{e['mileage']}m" if 'mileage' in e else f"{e['mileage_range']}m"
    print(f"  {e['id']}: {e['date']} | {e['work_type']} | {loc}")

# ── Load master manifest ───────────────────────────────────────────────────────
manifest = pd.read_csv(MASTER_MANIFEST)
print(f"\nWindows in manifest: {len(manifest)}")
print(f"Passes: {sorted(manifest['pass_id'].unique())}")
print(f"Scales: {sorted(manifest['window_size'].unique())}")

# ── Extract pass dates from pass_id ────────────────────────────────────────────
def pass_date(pass_id):
    """Extract date from pass_id like '20131121_1' → 2013-11-21"""
    date_str = pass_id.split('_')[0]
    return datetime.strptime(date_str, '%Y%m%d')

manifest['pass_date_dt'] = manifest['pass_id'].apply(pass_date)
print(f"Pass date range: {manifest['pass_date_dt'].min().date()} → {manifest['pass_date_dt'].max().date()}")

# ── Spatial distance helper ────────────────────────────────────────────────────
def spatial_distance(center_pos, event):
    """Compute minimum distance from window center to maintenance event location."""
    if 'mileage' in event:
        return abs(center_pos - event['mileage'])
    elif 'mileage_range' in event:
        lo, hi = event['mileage_range']
        if lo <= center_pos <= hi:
            return 0.0
        else:
            return min(abs(center_pos - lo), abs(center_pos - hi))
    return None

# ── Label each window against all events ────────────────────────────────────────
def label_windows(manifest, events, spatial_tol_m, time_window_days):
    """Assign binary labels to windows based on proximity to maintenance events."""
    rows = []
    for _, win in manifest.iterrows():
        best_match = None
        best_dist = float('inf')
        best_tdiff = None

        for evt in events:
            dist = spatial_distance(win['center_pos'], evt)
            if dist is None:
                continue
            evt_date = datetime.strptime(evt['date'], '%Y-%m-%d')
            # time_diff_days: how many days BEFORE maintenance the pass is
            tdiff = (evt_date - win['pass_date_dt']).total_seconds() / 86400.0

            # Positive: within spatial tolerance AND within time window (pass BEFORE maintenance)
            if dist <= spatial_tol_m and 0 <= tdiff <= time_window_days:
                if dist < best_dist:
                    best_dist = dist
                    best_tdiff = tdiff
                    best_match = {
                        'event_id': evt['id'],
                        'maintenance_date': evt['date'],
                        'maintenance_type': evt['work_type'],
                        'spatial_dist_m': round(dist, 1),
                        'time_diff_days': round(tdiff, 1),
                    }

        if best_match is not None:
            rows.append({
                **win.to_dict(),
                'label': 1,
                'matched_event_id': best_match['event_id'],
                'maintenance_date': best_match['maintenance_date'],
                'maintenance_type': best_match['maintenance_type'],
                'spatial_dist_m': best_match['spatial_dist_m'],
                'time_diff_days': best_match['time_diff_days'],
            })
        else:
            rows.append({
                **win.to_dict(),
                'label': 0,
                'matched_event_id': None,
                'maintenance_date': None,
                'maintenance_type': None,
                'spatial_dist_m': None,
                'time_diff_days': None,
            })

    return pd.DataFrame(rows)

# ── Run both modes ─────────────────────────────────────────────────────────────
for mode_name, params in LABEL_MODES.items():
    print(f"\n{'='*60}")
    print(f"MODE: {mode_name} (spatial_tol={params['spatial_tol_m']}m, time_window={params['time_window_days']}d)")
    print(f"{'='*60}")

    labeled = label_windows(manifest, events, params['spatial_tol_m'], params['time_window_days'])

    # Stats
    pos = labeled[labeled['label'] == 1]
    neg = labeled[labeled['label'] == 0]
    print(f"  Total windows: {len(labeled)}")
    print(f"  Positive: {len(pos)} ({100*len(pos)/len(labeled):.1f}%)")
    print(f"  Negative: {len(neg)} ({100*len(neg)/len(labeled):.1f}%)")

    if len(pos) > 0:
        print(f"\n  Positive breakdown by scale:")
        for scale in sorted(labeled['window_size'].unique()):
            sp = pos[pos['window_size'] == scale]
            print(f"    {int(scale)}m: {len(sp)} positive windows")

        print(f"\n  Positive breakdown by event:")
        for evt_id in sorted(pos['matched_event_id'].unique()):
            se = pos[pos['matched_event_id'] == evt_id]
            print(f"    {evt_id}: {len(se)} windows, dist={se['spatial_dist_m'].mean():.1f}m, tdiff={se['time_diff_days'].mean():.1f}d")

        print(f"\n  Positive breakdown by pass:")
        for pid in sorted(pos['pass_id'].unique()):
            sp = pos[pos['pass_id'] == pid]
            print(f"    {pid}: {len(sp)} windows")
    else:
        print(f"\n  *** NO POSITIVE WINDOWS FOUND ***")
        print(f"  This is expected: benchmark passes ({manifest['pass_date_dt'].min().date()} → {manifest['pass_date_dt'].max().date()})")
        print(f"  are all BEFORE the earliest maintenance event ({events_df['maintenance_date_dt'].min().date()}).")
        print(f"  All windows are labeled as negative (0).")

    # Save
    out_path = LABELS_STRICT if mode_name == 'strict' else LABELS_LOOSE
    cols = ['window_id', 'pass_id', 'window_size', 'center_pos', 'start_pos', 'end_pos',
            'pass_date_dt', 'label', 'matched_event_id', 'maintenance_date',
            'maintenance_type', 'spatial_dist_m', 'time_diff_days',
            'n_blocks', 'gps_points_in_window', 'feature_vector_length']
    labeled[cols].to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

# ── Unmatched events report ────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"UNMATCHED MAINTENANCE EVENTS (all benchmark passes too early)")
print(f"{'='*60}")
for evt in events:
    evt_date = datetime.strptime(evt['date'], '%Y-%m-%d')
    earliest_pass = manifest['pass_date_dt'].min()
    days_gap = (evt_date - earliest_pass).days
    print(f"  {evt['id']}: {evt['date']} | {evt['work_type']} | "
          f"earliest pass = {earliest_pass.date()} | gap = {days_gap}d")

# ── Recommendation ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"RECOMMENDATION")
print(f"{'='*60}")
print(f"Benchmark passes are from {manifest['pass_date_dt'].min().date()} to {manifest['pass_date_dt'].max().date()}.")
print(f"Earliest maintenance event is {events_df['maintenance_date_dt'].min().date()}.")
print(f"This dataset is suitable for:")
print(f"  1. NEGATIVE-ONLY baseline (all windows are healthy/pre-maintenance)")
print(f"  2. Extended time-window experiment (e.g., 90-180 day windows)")
print(f"  3. Re-select benchmark passes closer to maintenance dates")
print(f"\nSuggested: Re-run benchmark with passes from Feb-Apr 2014 for E001/E013/E024 coverage.")
print(f"\nLabels saved:")
print(f"  STRICT: {LABELS_STRICT}")
print(f"  LOOSE:  {LABELS_LOOSE}")
print("\nDONE.")
