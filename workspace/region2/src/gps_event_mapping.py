"""
GPS-based cross-region event mapping.
For each event: region mileage → GPS lat/lon → Region 2 mileage → benchmark coverage check.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json, warnings
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")

# ── Load GPS ground truth for all regions ──
print("Loading GPS ground truth...")
region_gps = {}
for region in ['1', '2', '3', '5', '6', '7', '8']:
    inbound = pd.read_csv(f"d:/RAILWAY/railwaydata/data_files/ground_truth_rail_layout_GPS/region{region}_inbound.csv")
    outbound = pd.read_csv(f"d:/RAILWAY/railwaydata/data_files/ground_truth_rail_layout_GPS/region{region}_outbound.csv")
    # Columns: mileage, lat, lon
    region_gps[region] = {'inbound': inbound, 'outbound': outbound}
    print(f"  Region {region}: in={len(inbound)} pts [{inbound.iloc[:,0].min():.0f}-{inbound.iloc[:,0].max():.0f}]m, "
          f"out={len(outbound)} pts [{outbound.iloc[:,0].min():.0f}-{outbound.iloc[:,0].max():.0f}]m")

# Build KDTree for Region 2 (to map lat/lon → Region 2 mileage)
print("\nBuilding Region 2 KDTree...")
r2_in = region_gps['2']['inbound']
r2_out = region_gps['2']['outbound']
r2_in_coords = r2_in.iloc[:, 1:].values  # lat, lon
r2_out_coords = r2_out.iloc[:, 1:].values
tree_in = cKDTree(r2_in_coords)
tree_out = cKDTree(r2_out_coords)

# ── Load events ──
events = pd.read_csv("d:/RAILWAY/railwaydata/maintenance_event_spatial_candidates_all.csv")
print(f"\nEvents: {len(events)}")

# ── Load benchmark meta ──
WORKSPACE = Path("d:/RAILWAY/workspace/region2")
meta = pd.read_parquet(WORKSPACE / "data_processed/features_new_benchmark_40/windows/250/features_windows_250.parquet")
print(f"Benchmark: {len(meta)} windows, position [{meta['center_pos'].min():.0f}-{meta['center_pos'].max():.0f}]m")

# ── For each G1 rail_replacement event, map to Region 2 mileage ──
print(f"\n{'='*80}")
print("GPS-BASED EVENT → REGION 2 MILEAGE MAPPING")
print(f"{'='*80}")

g1_rail = events[(events['monitoring_grade'] == 'G1_high_direct_track_component') &
                 (events['work_family'] == 'rail_replacement')]
print(f"G1 rail_replacement events: {len(g1_rail)}")

mapped_events = []

for _, evt in g1_rail.iterrows():
    eid = evt['event_id']
    region_raw = str(evt['candidate_region_from_geocode'])
    # Handle multi-region (e.g. "6.0;5.0")
    regions = [r.strip() for r in region_raw.replace(';', ',').split(',') if r.strip()]

    mile_a = evt['endpoint_a_nearest_mileage_m']
    mile_b = evt['endpoint_b_nearest_mileage_m']
    dist_a = evt['endpoint_a_distance_to_track_m']
    dist_b = evt['endpoint_b_distance_to_track_m']

    lat, lon = None, None
    source_region = None

    for r in regions:
        if r not in region_gps:
            continue
        # Try to get GPS at endpoint_a mileage for this region
        for direction in ['inbound', 'outbound']:
            gps_df = region_gps[r][direction]
            mile_col = gps_df.columns[0]

            if pd.notna(mile_a):
                # Find nearest mileage point
                idx = (gps_df[mile_col] - mile_a).abs().idxmin()
                nearest_mile = gps_df.loc[idx, mile_col]
                if abs(nearest_mile - mile_a) < 50:  # within 50m
                    lat = gps_df.loc[idx, gps_df.columns[1]]
                    lon = gps_df.loc[idx, gps_df.columns[2]]
                    source_region = f"{r}_{direction}"
                    break
            if lat is not None:
                break
        if lat is not None:
            break

    if lat is None:
        continue

    # Now find nearest point on Region 2 track
    # Try both inbound and outbound
    d_in, idx_in = tree_in.query([lat, lon])
    d_out, idx_out = tree_out.query([lat, lon])

    if d_in < d_out:
        r2_mileage = r2_in.iloc[idx_in, 0]
        r2_distance = d_in
        r2_direction = 'inbound'
    else:
        r2_mileage = r2_out.iloc[idx_out, 0]
        r2_distance = d_out
        r2_direction = 'outbound'

    # Check if within benchmark coverage
    in_benchmark = (r2_mileage >= meta['center_pos'].min() - 100 and
                    r2_mileage <= meta['center_pos'].max() + 100)

    mapped_events.append({
        'event_id': eid,
        'source_region': source_region,
        'source_mileage': mile_a,
        'r2_mileage': float(r2_mileage),
        'r2_distance_deg': float(r2_distance),
        'r2_direction': r2_direction,
        'work_family': evt['work_family'],
        'maintenance_type': evt['maintenance_type_set'],
        'date': evt['start_date_dt'],
        'location': evt['location_clean'],
        'in_benchmark': in_benchmark,
    })

# ── Results ──
mapped = pd.DataFrame(mapped_events)
mapped['r2_distance_m'] = mapped['r2_distance_deg'] * 111000  # rough deg→m

print(f"\nMapped events: {len(mapped)}")
print(f"In benchmark coverage (R2 mile {meta['center_pos'].min():.0f}-{meta['center_pos'].max():.0f}):")
in_bench = mapped[mapped['in_benchmark']]
print(f"  {len(in_bench)} events")

# Group by location
print(f"\n{'='*80}")
print("EVENTS WITHIN BENCHMARK COVERAGE — BY CAMPAIGN")
print(f"{'='*80}")

for loc in sorted(in_bench['location'].unique()):
    sub = in_bench[in_bench['location'] == loc]
    eids = sorted(sub['event_id'].unique())
    r2_miles = sub['r2_mileage'].values
    dates = sorted(sub['date'].unique())
    print(f"\n{loc}: {len(sub)} events")
    print(f"  Events: {eids}")
    print(f"  R2 mileage: [{r2_miles.min():.0f}-{r2_miles.max():.0f}]")
    print(f"  Dates: {dates}")
    # Check if these events are ALREADY in our labels
    labels60 = pd.read_csv(WORKSPACE / "data_processed/labels_strict60.csv")
    used = set(labels60[labels60['maintenance_type'].notna()]['matched_event_id'].unique())
    new_events = [e for e in eids if e not in used]
    known_events = [e for e in eids if e in used]
    if known_events:
        print(f"  ALREADY LABELED: {known_events}")
    if new_events:
        print(f"  ** NEW EVENTS: {new_events} **")

# Also show events just outside the benchmark
print(f"\n{'='*80}")
print("EVENTS NEAR BENCHMARK (within 500m of coverage edge)")
print(f"{'='*80}")
near = mapped[(~mapped['in_benchmark']) &
              (mapped['r2_mileage'] >= meta['center_pos'].min() - 500) &
              (mapped['r2_mileage'] <= meta['center_pos'].max() + 500)]
for _, evt in near.iterrows():
    print(f"  {evt['event_id']}: R2 mile={evt['r2_mileage']:.0f}, location={evt['location'][:50]}, dist_track={evt['r2_distance_m']:.0f}m")

# ── Save ──
mapped.to_csv(WORKSPACE / "experiments/results/gps_mapped_events.csv", index=False)
print(f"\nSaved: gps_mapped_events.csv")
