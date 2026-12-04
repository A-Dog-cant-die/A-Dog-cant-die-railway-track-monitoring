"""
GPS → Track Mileage Mapper

Maps maintenance event GPS coordinates to precise track mileage positions
using the ground-truth rail layout GPS data (foot-by-foot resolution).

The ground truth data is organized by (region, direction) with columns:
    [mileage_m, lat, lon]

For each maintenance event endpoint, we find the nearest point on the correct
(region, direction) track segment and return the corresponding mileage.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict

try:
    from .config import GROUND_TRUTH_DIR
except ImportError:
    from pathlib import Path as _Path
    GROUND_TRUTH_DIR = _Path(r"d:\RAILWAY\railwaydata\data_files\ground_truth_rail_layout_GPS")

# ---------------------------------------------------------------------------
# Ground truth track geometry
# ---------------------------------------------------------------------------

@dataclass
class TrackSegment:
    """A segment of track with GPS coordinates and mileage."""
    region: int
    direction: str       # 'inbound' or 'outbound'
    mileage_m: np.ndarray  # shape (N,)
    lat: np.ndarray        # shape (N,)
    lon: np.ndarray        # shape (N,)

    def find_nearest_mileage(self, lat_query: float, lon_query: float) -> Tuple[float, float]:
        """
        Find mileage of the nearest point on this track segment.

        Returns (mileage_m, distance_m) where distance is the great-circle
        distance from query point to the nearest track point.
        """
        # Haversine distances for accuracy over ~50 km
        distances = haversine_distance(lat_query, lon_query, self.lat, self.lon)
        idx = np.argmin(distances)
        return float(self.mileage_m[idx]), float(distances[idx])


def haversine_distance(lat1: float, lon1: float,
                       lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """
    Vectorized Haversine distance between a single point and an array of points.

    Returns distance in meters.
    """
    R = 6371000.0  # Earth radius in meters
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def load_all_ground_truth(gt_dir: Optional[Path] = None) -> Dict[Tuple[int, str], TrackSegment]:
    """
    Load all ground truth track geometry files.

    Returns dict mapping (region, direction) → TrackSegment.
    """
    if gt_dir is None:
        gt_dir = GROUND_TRUTH_DIR

    segments = {}
    for fname in sorted(os.listdir(gt_dir)):
        if not fname.endswith('.csv'):
            continue
        # Parse: region{N}_{direction}.csv
        base = fname.replace('.csv', '')
        parts = base.split('_')
        region = int(parts[0].replace('region', ''))
        direction = parts[1]  # 'inbound' or 'outbound'

        df = pd.read_csv(gt_dir / fname, header=None)
        seg = TrackSegment(
            region=region,
            direction=direction,
            mileage_m=df[0].values.astype(np.float64),
            lat=df[1].values.astype(np.float64),
            lon=df[2].values.astype(np.float64),
        )
        segments[(region, direction)] = seg

    return segments


# ---------------------------------------------------------------------------
# Maintenance event GPS → Mileage mapping
# ---------------------------------------------------------------------------

def parse_region_candidates(region_str: str) -> List[int]:
    """Parse candidate region string like '6.0;5.0' into list of ints."""
    if pd.isna(region_str) or not str(region_str).strip():
        return []
    parts = str(region_str).split(';')
    regions = []
    for p in parts:
        p = p.strip()
        if p:
            try:
                regions.append(int(float(p)))
            except ValueError:
                pass
    return regions


def resolve_direction(direction_norm: str, candidate_dirs: List[str]) -> str:
    """
    Resolve direction string to 'inbound' or 'outbound'.

    'both' means we should check both directions.
    """
    d = str(direction_norm).strip().lower()
    if d in ('inbound', 'outbound'):
        return d
    if d == 'both':
        return 'both'
    # Default: try to match
    if 'inbound' in d:
        return 'inbound'
    if 'outbound' in d:
        return 'outbound'
    return 'both'


def map_location_to_mileage(
    lat: float, lon: float,
    candidate_regions: List[int],
    direction: str,
    segments: Dict[Tuple[int, str], TrackSegment],
) -> Optional[Dict]:
    """
    Map a single GPS coordinate to its nearest track mileage.

    Tries each candidate (region, direction) combination and returns
    the best match.

    Returns dict with region, direction, mileage_m, distance_to_track_m
    or None if no suitable track segment found.
    """
    best_result = None
    best_distance = float('inf')

    dirs_to_try = [direction] if direction != 'both' else ['inbound', 'outbound']

    for region in candidate_regions:
        for d in dirs_to_try:
            key = (region, d)
            if key not in segments:
                continue
            seg = segments[key]
            mileage, dist = seg.find_nearest_mileage(lat, lon)

            if dist < best_distance:
                best_distance = dist
                best_result = {
                    'region': region,
                    'direction': d,
                    'mileage_m': round(mileage, 2),
                    'distance_to_track_m': round(dist, 2),
                }

    return best_result


def map_all_locations(
    locations_df: pd.DataFrame,
    segments: Dict[Tuple[int, str], TrackSegment],
) -> pd.DataFrame:
    """
    Map all maintenance locations to precise track mileage.

    Parameters
    ----------
    locations_df : from location_spatial_mapping_candidates.csv
    segments : loaded ground truth track geometry

    Returns DataFrame with each location's endpoint mileage mapping.
    """
    results = []

    for _, row in locations_df.iterrows():
        location = row['location_clean']
        candidate_str = row.get('candidate_region_from_geocode', '')
        candidates = parse_region_candidates(candidate_str)

        if not candidates:
            results.append({
                'location_clean': location,
                'spatial_mapping_quality': row.get('spatial_mapping_quality', 'unknown'),
                'candidate_regions': '',
                'endpoint_a_region': None, 'endpoint_a_direction': None,
                'endpoint_a_mileage_m': None, 'endpoint_a_distance_to_track_m': None,
                'endpoint_b_region': None, 'endpoint_b_direction': None,
                'endpoint_b_mileage_m': None, 'endpoint_b_distance_to_track_m': None,
                'mileage_window_m': None,
            })
            continue

        directions_str = str(row.get('directions', 'both'))
        primary_dir = resolve_direction(directions_str, ['inbound', 'outbound'])

        # Endpoint A
        lat_a = row.get('endpoint_a_lat')
        lon_a = row.get('endpoint_a_lon')
        result_a = None
        if pd.notna(lat_a) and pd.notna(lon_a):
            result_a = map_location_to_mileage(lat_a, lon_a, candidates, primary_dir, segments)

        # Endpoint B
        lat_b = row.get('endpoint_b_lat')
        lon_b = row.get('endpoint_b_lon')
        result_b = None
        if pd.notna(lat_b) and pd.notna(lon_b):
            result_b = map_location_to_mileage(lat_b, lon_b, candidates, primary_dir, segments)

        # Build mileage window
        ma = result_a['mileage_m'] if result_a else None
        mb = result_b['mileage_m'] if result_b else None
        if ma is not None and mb is not None:
            window = (min(ma, mb), max(ma, mb))
        elif ma is not None:
            window = (ma, ma)
        elif mb is not None:
            window = (mb, mb)
        else:
            window = None

        results.append({
            'location_clean': location,
            'spatial_mapping_quality': row.get('spatial_mapping_quality', 'unknown'),
            'candidate_regions': candidate_str,
            'endpoint_a_region': result_a['region'] if result_a else None,
            'endpoint_a_direction': result_a['direction'] if result_a else None,
            'endpoint_a_mileage_m': result_a['mileage_m'] if result_a else None,
            'endpoint_a_distance_to_track_m': result_a['distance_to_track_m'] if result_a else None,
            'endpoint_b_region': result_b['region'] if result_b else None,
            'endpoint_b_direction': result_b['direction'] if result_b else None,
            'endpoint_b_mileage_m': result_b['mileage_m'] if result_b else None,
            'endpoint_b_distance_to_track_m': result_b['distance_to_track_m'] if result_b else None,
            'mileage_start_m': window[0] if window else None,
            'mileage_end_m': window[1] if window else None,
        })

    return pd.DataFrame(results)


def merge_to_events(
    events_df: pd.DataFrame,
    location_mileage_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge computed mileage mapping back to individual maintenance events.

    Adds columns: precise mileage for each event based on its location.
    """
    # Use location_clean to join
    merged = events_df.merge(
        location_mileage_df,
        on='location_clean',
        how='left',
        suffixes=('', '_computed'),
    )
    return merged


def build_campaign_mileage_windows(
    campaigns_df: pd.DataFrame,
    location_mileage_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build/refine mileage windows for each campaign using computed GPS→mileage mapping.

    For campaigns that already have mileage_window_start_m/end_m:
        - Keep existing if spatial_confidence='high'
        - Fill/replace with computed values if missing or low confidence
    """
    result = campaigns_df.copy()

    # Merge in computed mileage
    result = result.merge(
        location_mileage_df[['location_clean', 'mileage_start_m', 'mileage_end_m',
                             'endpoint_a_distance_to_track_m', 'endpoint_b_distance_to_track_m']],
        on='location_clean',
        how='left',
        suffixes=('', '_computed'),
    )

    # For rows missing mileage or low confidence, use computed values
    missing_mask = result['mileage_window_start_m'].isna()
    low_conf_mask = result['spatial_confidence'].isin(['low_exclude', 'unknown', 'manual_location_review'])

    for col in ['mileage_window_start_m', 'mileage_window_end_m']:
        computed_col = col.replace('mileage_window', 'mileage') + '_computed'
        if col == 'mileage_window_start_m':
            computed_col = 'mileage_start_m_computed'
        fill_mask = missing_mask | low_conf_mask
        if computed_col in result.columns:
            result.loc[fill_mask, col] = result.loc[fill_mask, computed_col]

    return result


# ---------------------------------------------------------------------------
# Summary & diagnostics
# ---------------------------------------------------------------------------

def mileage_mapping_summary(df: pd.DataFrame) -> str:
    """Generate a summary of the GPS→mileage mapping quality."""
    lines = []
    lines.append("=" * 70)
    lines.append("GPS → Track Mileage Mapping Summary")
    lines.append("=" * 70)

    n_total = len(df)
    n_a = df['endpoint_a_mileage_m'].notna().sum()
    n_b = df['endpoint_b_mileage_m'].notna().sum()
    n_window = df['mileage_start_m'].notna().sum()

    lines.append(f"Total locations: {n_total}")
    lines.append(f"Endpoint A mapped: {n_a}/{n_total} ({100*n_a/n_total:.1f}%)")
    lines.append(f"Endpoint B mapped: {n_b}/{n_total} ({100*n_b/n_total:.1f}%)")
    lines.append(f"Mileage windows: {n_window}/{n_total} ({100*n_window/n_total:.1f}%)")

    lines.append("")
    lines.append("--- Distance to track (endpoint A) ---")
    dist_a = df['endpoint_a_distance_to_track_m'].dropna()
    if len(dist_a) > 0:
        lines.append(f"  Mean: {dist_a.mean():.1f} m")
        lines.append(f"  Median: {dist_a.median():.1f} m")
        lines.append(f"  Max: {dist_a.max():.1f} m")
        far = (dist_a > 100).sum()
        lines.append(f"  >100m from track: {far}/{len(dist_a)} ({100*far/len(dist_a):.1f}%)")

    lines.append("")
    lines.append("--- By spatial_mapping_quality ---")
    for q in sorted(df['spatial_mapping_quality'].unique()):
        subset = df[df['spatial_mapping_quality'] == q]
        n = len(subset)
        has_win = subset['mileage_start_m'].notna().sum()
        lines.append(f"  {q}: {has_win}/{n} with mileage window")

    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main():
    """Run GPS→mileage mapping for all maintenance events."""
    print("Loading ground truth track geometry...")
    segments = load_all_ground_truth()
    print(f"Loaded {len(segments)} track segments: "
          f"{sorted(segments.keys())}")

    # Missing region 4
    available_regions = sorted(set(r for r, d in segments.keys()))
    print(f"Available regions: {available_regions}")
    print(f"Note: Region 4 not present in ground truth data")

    # Load location spatial mapping
    locations_path = Path(r"d:\RAILWAY\railwaydata\location_spatial_mapping_candidates.csv")
    locations_df = pd.read_csv(locations_path)
    print(f"\nLoaded {len(locations_df)} locations")

    # Map all locations
    print("\nMapping GPS coordinates to track mileage...")
    location_mileage_df = map_all_locations(locations_df, segments)

    # Summary
    print(mileage_mapping_summary(location_mileage_df))

    # Save results
    output_path = Path(r"d:\RAILWAY\workspace\outputs\location_mileage_mapping.csv")
    location_mileage_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\nSaved mapping to: {output_path}")

    # Now merge to individual events
    events_path = Path(r"d:\RAILWAY\railwaydata\maintenance_event_spatial_candidates_all.csv")
    events_df = pd.read_csv(events_path)

    # Merge mileage to events
    events_with_mileage = merge_to_events(events_df, location_mileage_df)

    # Save events with mileage
    events_output = Path(r"d:\RAILWAY\workspace\outputs\events_with_precise_mileage.csv")
    events_with_mileage.to_csv(events_output, index=False, encoding='utf-8-sig')
    print(f"Saved events with mileage to: {events_output}")

    # Build campaign-level mileage windows
    campaigns_path = Path(r"d:\RAILWAY\railwaydata\three_type_location_campaigns.csv")
    campaigns_df = pd.read_csv(campaigns_path)

    campaigns_with_mileage = build_campaign_mileage_windows(campaigns_df, location_mileage_df)

    campaigns_output = Path(r"d:\RAILWAY\workspace\outputs\campaigns_with_mileage.csv")
    campaigns_with_mileage.to_csv(campaigns_output, index=False, encoding='utf-8-sig')
    print(f"Saved campaigns with mileage to: {campaigns_output}")

    return location_mileage_df, events_with_mileage, campaigns_with_mileage


if __name__ == '__main__':
    main()
