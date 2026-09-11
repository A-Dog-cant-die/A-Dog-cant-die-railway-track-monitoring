"""
Cross-Campaign Matching: Map ALL maintenance campaigns to existing benchmark features.
Strategy: spatial matching only (no time window restriction), mileage range overlap.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json, warnings
warnings.filterwarnings("ignore")

WORKSPACE = Path("d:/RAILWAY/workspace/region2")
DATA = WORKSPACE / "data_processed/features_new_benchmark_40/windows/250"

# Load feature metadata
meta = pd.read_parquet(DATA / "features_windows_250.parquet")
meta['_key'] = meta['pass_id'] + '_' + meta['center_pos'].round(1).astype(str)
meta['date'] = pd.to_datetime(meta['pass_id'].str[:8], format='%Y%m%d')

print("=" * 70)
print("CROSS-CAMPAIGN MATCHING: All campaigns vs existing 38-pass features")
print("=" * 70)

# Spatial coverage of existing features
print(f"\nExisting data: {len(meta)} windows, {meta['pass_id'].nunique()} passes")
print(f"Date range: {meta['date'].min().date()} to {meta['date'].max().date()}")
print(f"Position range: {meta['center_pos'].min():.0f}m to {meta['center_pos'].max():.0f}m")
print(f"Pass list: {sorted(meta['pass_id'].unique())}")

# Load campaigns
camp = pd.read_csv("d:/RAILWAY/railwaydata/three_type_location_campaigns.csv")
print(f"\nCampaigns: {len(camp)} total")

results = []

for _, row in camp.iterrows():
    location = row['location_clean']
    target = row['target_type']
    region = str(row['candidate_region_from_geocode'])
    n_events = int(row['n_events'])
    events = row['event_ids'].split(';')
    spatial_conf = row['spatial_confidence']

    if spatial_conf == 'low_exclude':
        continue

    # Get spatial range
    mile_start = row['mileage_window_start_m']
    mile_end = row['mileage_window_end_m']

    if pd.isna(mile_start) or pd.isna(mile_end):
        continue

    # Find windows within spatial range
    in_range = meta[(meta['center_pos'] >= mile_start) & (meta['center_pos'] <= mile_end)]
    n_windows = len(in_range)
    n_passes = in_range['pass_id'].nunique() if n_windows > 0 else 0
    n_dates = in_range['date'].nunique() if n_windows > 0 else 0

    # Get campaign date range
    date_start = pd.to_datetime(row['date_start']) if pd.notna(row['date_start']) else None
    date_end = pd.to_datetime(row['date_end']) if pd.notna(row['date_end']) else None

    # Count windows that are temporally "before" and "after" the work
    pre_windows = 0
    post_windows = 0
    if date_start is not None:
        pre_windows = len(in_range[in_range['date'] < date_start])
        post_windows = len(in_range[in_range['date'] > date_end]) if date_end is not None else 0

    results.append({
        'location': location,
        'target': target,
        'region': region,
        'n_events': n_events,
        'events': events,
        'spatial_conf': spatial_conf,
        'mile_range': f"{mile_start:.0f}-{mile_end:.0f}" if not pd.isna(mile_start) else "N/A",
        'n_windows_total': n_windows,
        'n_passes': n_passes,
        'n_dates': n_dates,
        'pre_windows': pre_windows,
        'post_windows': post_windows,
    })

# Sort and display
results_sorted = sorted(results, key=lambda x: (-x['n_passes'], -x['n_events']))

print(f"\n{'='*70}")
print("ALL CAMPAIGNS WITH SPATIAL OVERLAP (sorted by passes × events)")
print(f"{'='*70}")
print(f"{'Location':<35} {'Target':<20} {'R':<5} {'Evts':>4} {'Pass':>5} {'Win':>6} {'Pre':>5} {'Post':>5} {'Spatial'}")
print("-" * 110)

viable = []
for r in results_sorted:
    if r['n_passes'] >= 2 and r['n_windows_total'] >= 10:
        viable.append(r)
        marker = " <== VIABLE" if r['n_events'] >= 2 else ""
        print(f"{r['location']:<35} {r['target']:<20} {r['region']:<5} {r['n_events']:>4} {r['n_passes']:>5} {r['n_windows_total']:>6} {r['pre_windows']:>5} {r['post_windows']:>5} {r['spatial_conf']}{marker}")

print(f"\nViable (>=2 passes, >=10 windows): {len(viable)}")
print(f"Viable with >=2 events: {len([v for v in viable if v['n_events'] >= 2])}")

# ── Detailed breakdown of viable multi-event campaigns ──
print(f"\n{'='*70}")
print("VIABLE MULTI-EVENT CAMPAIGNS — DETAILED BREAKDOWN")
print(f"{'='*70}")

for r in [v for v in viable if v['n_events'] >= 2]:
    mile_start = float(r['mile_range'].split('-')[0])
    mile_end = float(r['mile_range'].split('-')[1])

    in_range = meta[(meta['center_pos'] >= mile_start) & (meta['center_pos'] <= mile_end)]
    pass_dates = sorted(in_range['date'].unique())
    passes = sorted(in_range['pass_id'].unique())

    print(f"\n--- {r['location']} ---")
    print(f"  Target: {r['target']}, Region: {r['region']}")
    print(f"  Events: {r['n_events']} ({', '.join(r['events'])})")
    print(f"  Mileage: {r['mile_range']}m")
    print(f"  Windows: {r['n_windows_total']} ({r['pre_windows']} pre-work, {r['post_windows']} post-work)")
    print(f"  Passes ({r['n_passes']}): {passes}")
    print(f"  Dates ({r['n_dates']}): {[str(d.date()) for d in pass_dates]}")

    # Check event dates
    events_df = pd.read_csv("d:/RAILWAY/railwaydata/maintenance_event_spatial_candidates_all.csv")
    for evt in r['events']:
        evt_info = events_df[events_df['event_id'] == evt]
        if len(evt_info) > 0:
            evt_date = evt_info['start_date_dt'].iloc[0]
            evt_work = evt_info['work_family'].iloc[0]
            print(f"    {evt}: {evt_date} ({evt_work})")

# ── Save ──
with open(WORKSPACE / "experiments/results/campaign_matching.json", 'w') as f:
    json.dump(results_sorted, f, indent=2, default=str)

print(f"\nDone. Results saved.")
