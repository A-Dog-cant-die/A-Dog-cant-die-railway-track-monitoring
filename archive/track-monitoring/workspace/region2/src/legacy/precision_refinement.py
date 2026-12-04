"""
Precision Refinement for Region 2 Event Mileage Mapping
========================================================
Goal: Push beyond the coarse corridor/point dichotomy by extracting
every available spatial cue from the raw data.

Data sources for precision improvement:
1. maintenance_type_set — identifies specific infrastructure (switch #, frog, bridge)
2. Raw work description — often mentions exact switch numbers or locations
3. Endpoint GPS coordinates — both endpoints are geocoded with lat/lon
4. Campaign mileage windows — sometimes tighter than event-level windows
5. Ground truth rail layout — find nearest infrastructure points

Strategy for corridor events:
- If maintenance_type mentions "switch", "frog", "point" → must be at a turnout
- Map corridor endpoints individually, then check if work type constrains position
- Cross-reference with known turnout locations from ground truth
"""

import numpy as np
import pandas as pd
from pathlib import Path
import re
import sys

ROOT = Path(r"d:\RAILWAY")
sys.path.insert(0, str(ROOT / "workspace" / "src"))

from gps_mileage_mapper import (
    load_all_ground_truth, haversine_distance,
    parse_region_candidates, resolve_direction
)

EVENTS_PATH = ROOT / "railwaydata" / "maintenance_event_spatial_candidates_all.csv"
CAMPAIGNS_PATH = ROOT / "railwaydata" / "three_type_location_campaigns.csv"
MILEAGE_PATH = ROOT / "workspace" / "outputs" / "location_mileage_mapping.csv"

REGION = 2

# ─── Helpers ─────────────────────────────────────────────────────────

def _has_region(region_str, target):
    if pd.isna(region_str):
        return False
    for part in str(region_str).split(';'):
        try:
            if int(float(part.strip())) == target:
                return True
        except ValueError:
            pass
    return False


def extract_switch_numbers(text: str) -> list:
    """Extract switch/point numbers from maintenance descriptions."""
    if pd.isna(text):
        return []
    text = str(text).lower()
    found = []
    # Patterns: "Switch 3", "Switch 5A", "Switch 17", "point on Switch 15"
    for pat in [r'switch\s*(\d+[a-z]?)', r'point\s*(\d+[a-z]?)']:
        matches = re.findall(pat, text)
        found.extend(matches)
    return list(set(found))


def extract_infrastructure_hints(row: pd.Series) -> dict:
    """Extract all spatial hints from a maintenance event row."""
    hints = {
        'switch_numbers': [],
        'is_frog_work': False,
        'is_point_work': False,
        'is_bridge_work': False,
        'is_tunnel_work': False,
        'is_rail_replacement': False,
        'location_type': row.get('location_parse_type', 'unknown'),
        'raw_description': '',
    }

    # Check maintenance_type_set
    mt = str(row.get('maintenance_type_set', '')).lower()
    hints['is_frog_work'] = 'frog' in mt
    hints['is_point_work'] = 'point' in mt or 'stock' in mt
    hints['is_bridge_work'] = 'bridge' in mt or 'structure' in mt
    hints['is_tunnel_work'] = 'tunnel' in mt
    hints['is_rail_replacement'] = 'rail' in mt

    # Check work_family
    wf = str(row.get('work_family', '')).lower()
    if 'turnout' in wf or 'switch' in wf:
        hints['is_switch_related'] = True

    # Extract switch numbers from all text fields
    for field in ['Type of Work', 'maintenance_type_set', 'location_clean',
                  'type_of_work_examples', 'work_norm']:
        if field in row.index:
            switches = extract_switch_numbers(str(row[field]))
            hints['switch_numbers'].extend(switches)
    hints['switch_numbers'] = list(set(hints['switch_numbers']))

    # Store raw description
    hints['raw_description'] = str(row.get('Type of Work', ''))

    return hints


# ─── Main Analysis ───────────────────────────────────────────────────

def analyze_region2_precision():
    """Full precision analysis for Region 2 events."""

    # Load data
    events = pd.read_csv(EVENTS_PATH)
    mask = events['candidate_region_from_geocode'].apply(lambda x: _has_region(x, REGION))
    r2 = events[mask].copy()

    campaigns = pd.read_csv(CAMPAIGNS_PATH)
    camp_mask = campaigns['candidate_region_from_geocode'].apply(lambda x: _has_region(x, REGION))
    r2_camp = campaigns[camp_mask].copy()

    mile = pd.read_csv(MILEAGE_PATH)

    # ── MERGE mileage into events ──
    r2 = r2.merge(
        mile[['location_clean', 'endpoint_a_mileage_m', 'endpoint_b_mileage_m',
               'mileage_start_m', 'mileage_end_m', 'endpoint_a_direction',
               'endpoint_a_distance_to_track_m']],
        on='location_clean', how='left', suffixes=('', '_mileage')
    )

    # Load ground truth for endpoint refinement
    segments = load_all_ground_truth()

    # ── Known infrastructure locations in Region 2 ──
    # Derived from single_location events that are precisely mapped
    KNOWN_TURNOUTS = {
        '3': 987.55,    # Panhandle Bridge Switch 3 (E013, E101)
        '5a': 987.55,   # Panhandle Bridge Switch 5A (E103)
        '5b': 1968.39,  # Panhandle Br. Switch 5B (E091)
        '7': 987.55,    # Panhandle Switch 7 (E107)
        '7a': 1968.39,  # Panhandle Br. Switch 7A (E092)
    }

    print("=" * 110)
    print("REGION 2 — MAXIMUM PRECISION EVENT MAPPING")
    print("=" * 110)

    results = []

    for _, row in r2.sort_values('start_date_dt').iterrows():
        eid = row['event_id']
        loc = row['location_clean']
        lp_type = row.get('location_parse_type', 'unknown')
        hints = extract_infrastructure_hints(row)

        # Current mapping (from merged mileage data)
        ms = row.get('mileage_start_m')
        me = row.get('mileage_end_m')

        # ── Endpoint GPS → precise mileage ──
        ep_a_lat = row.get('endpoint_a_lat')
        ep_a_lon = row.get('endpoint_a_lon')
        ep_b_lat = row.get('endpoint_b_lat')
        ep_b_lon = row.get('endpoint_b_lon')

        candidates = parse_region_candidates(str(row.get('candidate_region_from_geocode', '')))
        primary_dir = resolve_direction(str(row.get('direction_norm', 'both')), [])

        ep_a_mileage = None
        ep_b_mileage = None
        ep_a_dist = None
        ep_b_dist = None

        if pd.notna(ep_a_lat) and pd.notna(ep_a_lon):
            ep_a_mileage, ep_a_dist = _best_mileage(ep_a_lat, ep_a_lon, candidates, primary_dir, segments)
        if pd.notna(ep_b_lat) and pd.notna(ep_b_lon):
            ep_b_mileage, ep_b_dist = _best_mileage(ep_b_lat, ep_b_lon, candidates, primary_dir, segments)

        # ── Campaign-level window ──
        camp_window = None
        camp_row = r2_camp[r2_camp['event_ids'].str.contains(eid, na=False)]
        if len(camp_row) > 0:
            cw_start = camp_row.iloc[0].get('mileage_window_start_m')
            cw_end = camp_row.iloc[0].get('mileage_window_end_m')
            if pd.notna(cw_start) and pd.notna(cw_end):
                camp_window = (cw_start, cw_end)

        # ── Precision assessment ──
        precision_level = "UNKNOWN"
        refined_mileage = None
        refined_range = None
        precision_notes = []

        if lp_type == 'single_location':
            if pd.notna(ms):
                precision_level = "POINT"
                refined_mileage = ms
                precision_notes.append(f"single_location → {ms:.0f}m, dist_to_track={ep_a_dist:.1f}m" if ep_a_dist else f"single_location → {ms:.0f}m")
            else:
                precision_level = "POINT_ESTIMATED"
                if ep_a_mileage:
                    refined_mileage = ep_a_mileage
                    precision_notes.append(f"estimated from endpoint GPS, dist={ep_a_dist:.1f}m")

        elif lp_type in ('corridor_dash', 'corridor_to', 'corridor_between'):
            # Can we narrow the corridor using infrastructure hints?
            narrowed = False

            # Strategy 1: If specific switch number is mentioned → look up exact position
            switch_nums = hints.get('switch_numbers', [])
            if switch_nums:
                for sn in switch_nums:
                    sn_lower = sn.lower().strip()
                    if sn_lower in KNOWN_TURNOUTS:
                        turnout_m = KNOWN_TURNOUTS[sn_lower]
                        # Verify turnout is within or near the corridor
                        if pd.notna(ms) and pd.notna(me):
                            if ms - 50 <= turnout_m <= me + 50:
                                refined_mileage = turnout_m
                                refined_range = None
                                precision_level = "POINT_VIA_SWITCH_NUMBER"
                                precision_notes.append(
                                    f"Switch {sn} → known location at {turnout_m:.0f}m "
                                    f"(corridor was [{ms:.0f}, {me:.0f}]m, width={me-ms:.0f}m)")
                                narrowed = True
                                break
                        else:
                            # Corridor has no mileage, but we know the switch location
                            refined_mileage = turnout_m
                            refined_range = None
                            precision_level = "POINT_VIA_SWITCH_NUMBER"
                            precision_notes.append(
                                f"Switch {sn} → known location at {turnout_m:.0f}m "
                                f"(corridor had no mileage data)")
                            narrowed = True
                            break

            # Strategy 2: If it mentions frog/point/switch but no specific number
            if not narrowed and (hints.get('is_frog_work') or hints.get('is_point_work') or hints.get('is_switch_related')):
                # Check which known turnout falls within the corridor
                candidates_in_range = []
                for sn, sw_m in KNOWN_TURNOUTS.items():
                    if pd.notna(ms) and pd.notna(me):
                        if ms - 100 <= sw_m <= me + 100:
                            candidates_in_range.append((sn, sw_m))

                if len(candidates_in_range) == 1:
                    sn, sw_m = candidates_in_range[0]
                    refined_mileage = sw_m
                    precision_level = "POINT_VIA_INFRASTRUCTURE"
                    precision_notes.append(
                        f"switch/frog/point work → only turnout in range: Switch {sn} at {sw_m:.0f}m "
                        f"(corridor [{ms:.0f}, {me:.0f}]m)")
                    narrowed = True
                elif len(candidates_in_range) > 1:
                    # Check if all candidate turnouts are at the SAME mileage
                    unique_mileages = set(m for _, m in candidates_in_range)
                    if len(unique_mileages) == 1:
                        sw_m = list(unique_mileages)[0]
                        sn_list = [sn for sn, _ in candidates_in_range]
                        refined_mileage = sw_m
                        precision_level = "POINT_VIA_INFRASTRUCTURE"
                        precision_notes.append(
                            f"switch/frog/point work → all {len(candidates_in_range)} candidate "
                            f"turnouts ({','.join(sn_list)}) at same location {sw_m:.0f}m "
                            f"(corridor [{ms:.0f}, {me:.0f}]m, width={me-ms:.0f}m)")
                        narrowed = True
                    else:
                        precision_notes.append(
                            f"multiple possible turnout locations in range: "
                            f"{[(sn, f'{m:.0f}m') for sn, m in candidates_in_range]} — need manual disambiguation")

            # Strategy 3: If bridge work and Panhandle → constrain to bridge limits
            if not narrowed and hints.get('is_bridge_work'):
                if 'panhandle' in str(loc).lower() or 'bridge' in str(loc).lower():
                    # Panhandle Bridge switches are at 988m (inbound) and 1968m (outbound)
                    if pd.notna(ms) and pd.notna(me):
                        # Check which side of the bridge
                        direction = str(row.get('direction_norm', '')).lower()
                        if 'inbound' in direction:
                            candidates = [m for m in [987.55] if ms <= m <= me]
                        elif 'outbound' in direction:
                            candidates = [m for m in [1968.39] if ms <= m <= me]
                        else:
                            candidates = [m for m in [987.55, 1968.39] if ms <= m <= me]
                        if len(candidates) == 1:
                            refined_mileage = candidates[0]
                            precision_level = "POINT_VIA_INFRASTRUCTURE"
                            precision_notes.append(
                                f"Panhandle Bridge work, {direction} → {candidates[0]:.0f}m")
                            narrowed = True

            # Strategy 4: Use campaign window if tighter
            if not narrowed and camp_window:
                cw_start, cw_end = camp_window
                if pd.notna(ms) and pd.notna(me):
                    if cw_start >= ms and cw_end <= me and (cw_end - cw_start) < (me - ms):
                        refined_range = (cw_start, cw_end)
                        precision_level = "RANGE_TIGHTENED"
                        improvement = (me - ms) - (cw_end - cw_start)
                        precision_notes.append(
                            f"campaign window [{cw_start:.0f}, {cw_end:.0f}]m "
                            f"tightens event window by {improvement:.0f}m "
                            f"(was [{ms:.0f}, {me:.0f}]m)")

            # Strategy 5: Map both endpoints precisely
            if not narrowed and precision_level == "UNKNOWN":
                if ep_a_mileage is not None and ep_b_mileage is not None:
                    refined_range = (min(ep_a_mileage, ep_b_mileage),
                                     max(ep_a_mileage, ep_b_mileage))
                    precision_level = "RANGE_FROM_ENDPOINTS"
                    precision_notes.append(
                        f"from endpoint GPS: A={ep_a_mileage:.0f}m (dist={ep_a_dist:.1f}m), "
                        f"B={ep_b_mileage:.0f}m (dist={ep_b_dist:.1f}m)")
                elif ep_a_mileage is not None:
                    refined_range = (ep_a_mileage, ep_a_mileage)
                    precision_level = "POINT_FROM_SINGLE_ENDPOINT"
                    precision_notes.append(f"single endpoint: {ep_a_mileage:.0f}m (dist={ep_a_dist:.1f}m)")

            # Fallback: keep original corridor
            if precision_level == "UNKNOWN":
                precision_level = "CORRIDOR_UNCERTAIN"
                refined_range = (ms, me) if (pd.notna(ms) and pd.notna(me)) else None
                if pd.notna(ms) and pd.notna(me):
                    corridor_width = me - ms
                    precision_notes.append(
                        f"corridor [{ms:.0f}, {me:.0f}]m, width={corridor_width:.0f}m — "
                        f"cannot narrow further without additional data")
                else:
                    precision_notes.append("no mileage data available")

        # ── Vibration data feasibility ──
        if precision_level.startswith("POINT"):
            vib_feasibility = "HIGH — single point, can extract exact mileage segment"
        elif precision_level == "RANGE_TIGHTENED":
            w = refined_range[1] - refined_range[0] if refined_range else 9999
            vib_feasibility = f"MEDIUM — range narrowed to {w:.0f}m"
        elif precision_level == "RANGE_FROM_ENDPOINTS":
            w = refined_range[1] - refined_range[0] if refined_range else 9999
            vib_feasibility = f"MEDIUM — range from GPS endpoints, width={w:.0f}m"
        else:
            w = (me - ms) if (pd.notna(ms) and pd.notna(me)) else 9999
            vib_feasibility = f"LOW — corridor {w:.0f}m wide, need manual narrowing"

        results.append({
            'event_id': eid,
            'start_date': str(row.get('start_date', '')),
            'direction': str(row.get('direction_norm', '')),
            'location': loc,
            'work_family': row.get('work_family', ''),
            'maintenance_type': row.get('maintenance_type_set', ''),
            'location_parse_type': lp_type,
            'original_mileage_start': ms,
            'original_mileage_end': me,
            'original_corridor_width_m': (me - ms) if (pd.notna(ms) and pd.notna(me)) else None,
            'endpoint_a_mileage': ep_a_mileage,
            'endpoint_b_mileage': ep_b_mileage,
            'endpoint_a_dist_m': ep_a_dist,
            'endpoint_b_dist_m': ep_b_dist,
            'campaign_mileage_start': camp_window[0] if camp_window else None,
            'campaign_mileage_end': camp_window[1] if camp_window else None,
            'switch_hints': ';'.join(hints['switch_numbers']) if hints['switch_numbers'] else '',
            'infra_flags': ','.join([k for k in ['is_frog_work','is_point_work','is_bridge_work',
                                                  'is_tunnel_work','is_switch_related']
                                     if hints.get(k)]),
            'precision_level': precision_level,
            'refined_mileage_m': refined_mileage,
            'refined_range_start_m': refined_range[0] if refined_range else None,
            'refined_range_end_m': refined_range[1] if refined_range else None,
            'vibration_feasibility': vib_feasibility,
            'precision_notes': ' | '.join(precision_notes),
            'raw_work_description': hints['raw_description'][:200],
        })

    results_df = pd.DataFrame(results)

    # ── Print detailed report ──
    print("\n" + "=" * 110)
    print("PRECISION REFINEMENT RESULTS")
    print("=" * 110)

    for level in ['POINT', 'POINT_VIA_SWITCH_NUMBER', 'POINT_VIA_INFRASTRUCTURE',
                   'POINT_FROM_SINGLE_ENDPOINT',
                   'RANGE_TIGHTENED', 'RANGE_FROM_ENDPOINTS', 'CORRIDOR_UNCERTAIN']:
        subset = results_df[results_df['precision_level'] == level]
        if len(subset) == 0:
            continue

        print(f"\n{'─'*110}")
        print(f"  [{level}] — {len(subset)} events")
        print(f"{'─'*110}")

        for _, r in subset.iterrows():
            # Original mapping
            if pd.notna(r['original_mileage_start']):
                orig = f"[{r['original_mileage_start']:.0f}, {r['original_mileage_end']:.0f}]m"
            else:
                orig = "N/A"

            # Refined mapping
            if pd.notna(r['refined_mileage_m']):
                refined = f"→ ★ {r['refined_mileage_m']:.0f}m"
            elif pd.notna(r['refined_range_start_m']):
                refined = (f"→ [{r['refined_range_start_m']:.0f}, "
                          f"{r['refined_range_end_m']:.0f}]m")
            else:
                refined = "→ (no refinement)"

            print(f"  {r['event_id']:6s} | {r['start_date']:12s} | {r['direction']:10s} | "
                  f"orig={orig:>20s} {refined:>30s}")
            print(f"         | work: {str(r['work_family'])[:40]} | type: {str(r['maintenance_type'])[:50]}")
            if r['switch_hints']:
                print(f"         | switch #: {r['switch_hints']}")
            if r['infra_flags']:
                print(f"         | infra: {r['infra_flags']}")
            print(f"         | {r['precision_notes']}")
            print(f"         | vibration feasibility: {r['vibration_feasibility']}")

    # ── Summary statistics ──
    print(f"\n{'='*110}")
    print("SUMMARY")
    print(f"{'='*110}")

    for level in ['POINT', 'POINT_VIA_SWITCH_NUMBER', 'POINT_VIA_INFRASTRUCTURE',
                   'POINT_FROM_SINGLE_ENDPOINT',
                   'RANGE_TIGHTENED', 'RANGE_FROM_ENDPOINTS', 'CORRIDOR_UNCERTAIN']:
        n = len(results_df[results_df['precision_level'] == level])
        if n > 0:
            print(f"  {level:30s}: {n:2d} events")

    n_point = len(results_df[results_df['precision_level'].str.startswith('POINT')])
    n_range = len(results_df) - n_point
    print(f"\n  → {n_point}/{len(results_df)} events have POINT-level precision")
    print(f"  → {n_range}/{len(results_df)} events remain as range")

    # Save
    out_path = ROOT / "workspace" / "region2" / "outputs" / "precision_refined_mapping.csv"
    results_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"\nSaved to: {out_path}")

    return results_df


def _best_mileage(lat, lon, candidate_regions, direction, segments):
    """Find best mileage for a GPS point across candidate regions/directions."""
    best_mileage = None
    best_dist = float('inf')

    dirs = [direction] if direction != 'both' else ['inbound', 'outbound']
    for r in candidate_regions:
        for d in dirs:
            key = (r, d)
            if key not in segments:
                continue
            seg = segments[key]
            dists = haversine_distance(lat, lon, seg.lat, seg.lon)
            idx = np.argmin(dists)
            if dists[idx] < best_dist:
                best_dist = dists[idx]
                best_mileage = float(seg.mileage_m[idx])

    if best_mileage is not None:
        return best_mileage, best_dist
    return None, None


if __name__ == '__main__':
    analyze_region2_precision()
