"""
Region 8 Windows + Labels — minimal clone of Region 5 repro_pipeline_region5.py.
Only difference: parts[4]=='8', load_track(8).
"""
import sys, os, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt
import scipy.io as sio
import h5py

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WS = ROOT / "workspace/region8"
(WS / "data_processed").mkdir(parents=True, exist_ok=True)

ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
CAMPAIGNS = ROOT / "railwaydata/three_type_location_campaigns.csv"
EVENTS_CSV = ROOT / "railwaydata/maintenance_event_spatial_candidates_all.csv"

REGION = 8
R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
WINDOW_M, BLOCK_M = 250, 25

# ── Helpers ──
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    try:
        mat = sio.loadmat(str(fp)); d = mat.get(key)
        if d is None: d = mat.get('save_var' if is_gps else 'save_var_gps')
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get('save_var' if is_gps else 'save_var_gps')
            return d[:]

def load_track(region=8):
    """Load inbound track only (same as Region 5)."""
    gt = pd.read_csv(GT_DIR / f"region{region}_inbound.csv", header=None)
    return {'mileage': gt[0].values.astype(np.float64),
            'lat': gt[1].values.astype(np.float64),
            'lon': gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr, lon_arr, track):
    n = len(lat_arr); m = np.zeros(n); sw = 200; li = 0
    for i in range(n):
        if i == 0:
            d = haversine(lat_arr[i], lon_arr[i], track['lat'], track['lon'])
            li = int(np.argmin(d))
        else:
            lo = max(0, li - sw); hi = min(len(track['mileage']), li + sw)
            d = haversine(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            li = lo + int(np.argmin(d))
        m[i] = track['mileage'][li]
    return m

# ═══════════════════════════════════════════════════════════════════
# Step 1: Build manifest (exact clone of Region 5)
# ═══════════════════════════════════════════════════════════════════
print("=" * 70)
print(f"STEP 1: Region {REGION} Pass Manifest")
print("=" * 70)

region_str = str(REGION)

accel_passes = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for f in sorted(os.listdir(ACCEL_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat', '').split('_')
    if len(parts) >= 7 and parts[4] == region_str:
        date_str, dp, grp, direction, ch = parts[1], parts[2], parts[3], parts[5], int(parts[6])
        accel_passes[(date_str, dp)][grp][direction][ch] = str(ACCEL_DIR / f)

gps_passes = defaultdict(dict)
for f in sorted(os.listdir(GPS_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat', '').replace('gps', '').split('_')
    if len(parts) >= 6 and parts[4] == region_str:
        date_str, dp, direction = parts[1], parts[2], parts[5]
        gps_passes[(date_str, dp)][direction] = str(GPS_DIR / f)

valid_passes = []
for (date_str, dp), groups in sorted(accel_passes.items()):
    for grp, directions in groups.items():
        for direction, channels in directions.items():
            gps_path = gps_passes.get((date_str, dp), {}).get(direction)
            if gps_path:
                valid_passes.append({
                    'pass_id': f'{date_str}_{dp}_{grp}_{direction}',
                    'date_str': date_str, 'direction': direction,
                    'gps_path': gps_path, 'channels': channels,
                })

# Fallback: closest GPS direction
for (date_str, dp), groups in sorted(accel_passes.items()):
    for grp, directions in groups.items():
        for direction, channels in directions.items():
            pid = f'{date_str}_{dp}_{grp}_{direction}'
            if any(p['pass_id'] == pid for p in valid_passes): continue
            gps_dirs = gps_passes.get((date_str, dp), {})
            if gps_dirs:
                valid_passes.append({
                    'pass_id': pid, 'date_str': date_str, 'direction': direction,
                    'gps_path': list(gps_dirs.values())[0], 'channels': channels,
                })

print(f"Valid passes: {len(valid_passes)}")
dates = set(p['date_str'] for p in valid_passes)
print(f"Unique dates: {len(dates)}, range: {min(dates)}-{max(dates)}")

# ═══════════════════════════════════════════════════════════════════
# Step 2: GPS → windows (exact clone of Region 5)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"STEP 2: GPS → Mileage → Windows")
print(f"{'='*70}")

track = load_track(REGION)
print(f"Track: {len(track['mileage'])} pts, {track['mileage'][0]:.0f}-{track['mileage'][-1]:.0f}m")

all_windows = []
n_failed = 0

for i, p in enumerate(valid_passes):
    if (i+1) % 50 == 0:
        print(f"  [{i+1}/{len(valid_passes)}] windows={len(all_windows)}, failed={n_failed}")
    try:
        # Load & clean GPS
        gps = load_mat(p['gps_path'], is_gps=True)
        lon = gps[:, 0].astype(np.float64); lat = gps[:, 1].astype(np.float64)
        ts_d = gps[:, 4].astype(np.float64)

        v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
        lat, lon, ts_d = lat[v], lon[v], ts_d[v]
        _, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
        u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]

        # GPS jumps
        if len(lat) > 1:
            ds = np.zeros(len(lat))
            for j in range(1, len(lat)): ds[j] = haversine(lat[j-1], lon[j-1], lat[j], lon[j])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
                segs = []; st = 0
                for j in jumps:
                    if j - st >= 10: segs.append((st, j)); st = j
                if len(lat) - st >= 10: segs.append((st, len(lat)))
                if segs:
                    best = max(segs, key=lambda s: s[1] - s[0])
                    lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]

        if len(lat) < 10: raise ValueError(f"Too few GPS points: {len(lat)}")

        # Chainage
        hav = np.zeros(len(lat))
        for j in range(1, len(lat)): hav[j] = hav[j-1] + haversine(lat[j-1], lon[j-1], lat[j], lon[j])
        if len(hav) >= MEDFILT_KERNEL: hav = medfilt(hav, MEDFILT_KERNEL)
        inc = np.diff(hav) > 0
        if not np.all(inc):
            lg = int(np.argmin(inc)) + 1 if not inc[0] else len(hav)
            lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

        # Map to track mileage (inbound only, same as Region 5)
        mile = gps_to_mileage(lat, lon, track)
        d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                        np.interp(mile, track['mileage'], track['lon']))
        good = d2t < MAX_TRACK_DIST_M
        if good.sum() < 10: raise ValueError(f"GPS too far: {good.sum()} pts")
        mile_g = mile[good]

        # Create windows (exact same logic as Region 5)
        gs = int(np.floor(mile_g.min())); ge = int(np.ceil(mile_g.max()))
        window_centers = np.arange(gs + WINDOW_M//2, ge - WINDOW_M//2, BLOCK_M)

        for center_pos in window_centers:
            w_start = center_pos - WINDOW_M/2
            w_end = center_pos + WINDOW_M/2
            w_mask = (mile_g >= w_start) & (mile_g < w_end)
            if w_mask.sum() >= 2:
                all_windows.append({
                    'pass_id': p['pass_id'],
                    'date_str': p['date_str'],
                    'center_pos': float(center_pos),
                    'direction': p['direction'],
                    'window_start': round(w_start, 1),
                    'window_end': round(w_end, 1),
                })
    except Exception as e:
        n_failed += 1

windows_df = pd.DataFrame(all_windows)
print(f"\nDone: {len(windows_df)} windows, {n_failed} failed")
print(f"Direction 1: {(windows_df['direction']=='1').sum()}")
print(f"Direction 2: {(windows_df['direction']=='2').sum()}")
print(f"Unique passes: {windows_df['pass_id'].nunique()}")

# ═══════════════════════════════════════════════════════════════════
# Step 3: Save windows
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"STEP 3: Save Windows")
print(f"{'='*70}")
win_path = WS / "data_processed/windows_region8.parquet"
windows_df.to_parquet(win_path, index=False)
print(f"Saved: {win_path} ({len(windows_df)} windows)")

# ═══════════════════════════════════════════════════════════════════
# Step 4: Build tamping labels
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"STEP 4: Build Tamping Labels")
print(f"{'='*70}")

campaigns = pd.read_csv(CAMPAIGNS)
events = pd.read_csv(EVENTS_CSV)

r8_tamping = campaigns[
    (campaigns['target_type'] == 'tamping') &
    (campaigns['candidate_region_from_geocode'].astype(str).str.contains('8', na=False)) &
    (campaigns['spatial_confidence'] == 'high')
]

all_event_ids = set()
for _, row in r8_tamping.iterrows():
    if pd.notna(row['event_ids']):
        for eid in str(row['event_ids']).split(';'):
            all_event_ids.add(eid.strip())

print(f"Campaigns: {len(r8_tamping)}, Event IDs: {len(all_event_ids)}")

r8_events = events[events['event_id'].isin(all_event_ids)]
print(f"Event records: {len(r8_events)}")

labels = []
for _, ev in r8_events.iterrows():
    if pd.isna(ev['start_date']): continue
    maint_date = pd.Timestamp(ev['start_date'])
    wf = ev['work_family'] if pd.notna(ev['work_family']) else 'tamping'
    mt = ev.get('maintenance_type_set', 'tamping')
    if pd.isna(mt): mt = 'tamping'

    cm = r8_tamping[r8_tamping['event_ids'].astype(str).str.contains(ev['event_id'], na=False)]
    if len(cm) > 0:
        ms, me = float(cm.iloc[0]['mileage_window_start_m']), float(cm.iloc[0]['mileage_window_end_m'])
    else:
        ms = ev.get('endpoint_a_nearest_mileage_m', np.nan)
        me = ev.get('endpoint_b_nearest_mileage_m', np.nan)
        if pd.isna(ms) or pd.isna(me): continue
        ms, me = float(ms), float(me)
    if ms > me: ms, me = me, ms

    dir_norm = ev.get('direction_norm', 'both')
    if pd.isna(dir_norm): dir_norm = 'both'

    for _, wr in windows_df.iterrows():
        wc = wr['center_pos']
        if not (ms - 30 <= wc <= me + 30): continue
        wdate = pd.Timestamp(wr['date_str'])
        days_diff = (wdate - maint_date).days
        if abs(days_diff) > 60: continue
        if dir_norm == 'inbound' and wr['direction'] != '1': continue
        if dir_norm == 'outbound' and wr['direction'] != '2': continue

        labels.append({
            'pass_id': wr['pass_id'], 'center_pos': wr['center_pos'],
            'work_family': wf, 'maintenance_type': mt,
            'matched_event_id': ev['event_id'],
            'maintenance_date': str(maint_date.date()), 'days_diff': days_diff,
        })

labels_df = pd.DataFrame(labels)
print(f"Labels: {len(labels_df)}")
if len(labels_df) > 0:
    print(f"Passes with tamping: {labels_df['pass_id'].nunique()}")
    print(f"Events: {labels_df['matched_event_id'].nunique()}")
    for eid, grp in labels_df.groupby('matched_event_id'):
        print(f"  {eid}: {len(grp)} labels, {grp['pass_id'].nunique()} passes")
    lab_path = WS / "data_processed/labels_strict60_region8.csv"
    labels_df.to_csv(lab_path, index=False)
    print(f"Saved: {lab_path}")

print(f"\n{'='*70}")
print("REGION 8 DATA PIPELINE COMPLETE")
print(f"Windows: {len(windows_df)}, Labels: {len(labels_df)}")
print(f"{'='*70}")
