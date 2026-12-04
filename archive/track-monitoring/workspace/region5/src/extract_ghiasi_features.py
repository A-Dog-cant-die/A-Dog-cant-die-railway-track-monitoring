"""
Augment existing energy features with Ghiasi 2025 statistical features.
Reads existing windows, loads raw data per pass, computes 8 stats per axis per window.
"""
import sys, os, time, warnings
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
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"

FS, R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6400, 6371000.0, 30.0, 11

# ── Helpers ──
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    try:
        d = sio.loadmat(str(fp)).get(key)
        if d is None: d = sio.loadmat(str(fp)).get('save_var' if is_gps else 'save_var_gps')
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get('save_var' if is_gps else 'save_var_gps')
            return d[:]

def load_track(region=5):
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
            lo = max(0, li-sw); hi = min(len(track['mileage']), li+sw)
            d = haversine(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            li = lo + int(np.argmin(d))
        m[i] = track['mileage'][li]
    return m

def extract_stats(signal):
    """Ghiasi 2025 8 statistical features."""
    rms = np.sqrt(np.mean(signal**2))
    std = np.std(signal)
    mean_v = np.mean(signal)
    skew = np.mean((signal - mean_v)**3) / (std**3) if std > 0 else 0.0
    peak = np.max(np.abs(signal))
    crest = peak / rms if rms > 0 else 0.0
    mean_abs = np.mean(np.abs(signal))
    clearance = peak / (mean_abs**2) if mean_abs > 0 else 0.0
    impulse = peak / mean_abs if mean_abs > 0 else 0.0
    return [rms, std, mean_v, skew, peak, crest, clearance, impulse]

# ── Load existing windows ──
windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_energy.parquet")
print(f"Existing: {len(windows_df)} windows, {len(features_df)} feature records")

# ── Build pass→windows mapping ──
pass_windows = defaultdict(list)
for i, row in windows_df.iterrows():
    pass_windows[row['pass_id']].append((i, row['window_start'], row['window_end']))
unique_passes = sorted(pass_windows.keys())
print(f"Unique passes: {len(unique_passes)}")

# ── Build accel/GPS manifest (reuse from pipeline) ──
print("Building file manifest...")
accel_files = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for f in sorted(os.listdir(ACCEL_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').split('_')
    if len(parts) >= 7 and parts[4] == '5':
        accel_files[(parts[1], parts[2])][parts[3]][parts[5]][int(parts[6])] = str(ACCEL_DIR / f)

gps_files = defaultdict(dict)
for f in sorted(os.listdir(GPS_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').replace('gps','').split('_')
    if len(parts) >= 6 and parts[4] == '5':
        gps_files[(parts[1], parts[2])][parts[5]] = str(GPS_DIR / f)

# Build lookup: pass_id → file paths
pass_id_lookup = {}
for p in unique_passes:
    parts = p.split('_')
    date_str, dp, grp, direction = parts[0], parts[1], parts[2], parts[3]
    gps_path = gps_files.get((date_str, dp), {}).get(direction)
    channels = accel_files.get((date_str, dp), {}).get(grp, {}).get(direction, {})
    if gps_path and len(channels) >= 3:
        pass_id_lookup[p] = {'gps_path': gps_path, 'channels': dict(sorted(channels.items())[:3])}

print(f"Passes with full data: {len(pass_id_lookup)}")

# ── Process passes and extract stats ──
track = load_track(5)
STAT_NAMES = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
AXIS_NAMES = ['x', 'y', 'z']
all_stat_features = []  # list of dicts (one per window)
n_failed = 0

t0 = time.time()
for pi, p in enumerate(unique_passes):
    if p not in pass_id_lookup:
        # Fill with zeros for missing passes
        for wi, ws, we in pass_windows[p]:
            all_stat_features.append({'_idx': wi})
        continue

    try:
        info = pass_id_lookup[p]
        # Load & clean GPS
        gps = load_mat(info['gps_path'], is_gps=True)
        lon = gps[:,0].astype(np.float64); lat = gps[:,1].astype(np.float64)
        ts_d = gps[:,4].astype(np.float64)
        v = ~(np.isnan(lat)|np.isnan(lon)|np.isnan(ts_d))
        lat, lon, ts_d = lat[v], lon[v], ts_d[v]
        _, u = np.unique(np.column_stack([lat,lon,ts_d]), axis=0, return_index=True)
        u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
        if len(lat) > 1:
            ds = np.array([haversine(lat[j-1],lon[j-1],lat[j],lon[j]) for j in range(1,len(lat))])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
                segs = []; st = 0
                for j in jumps:
                    if j-st >= 10: segs.append((st,j)); st = j
                if len(lat)-st >= 10: segs.append((st, len(lat)))
                if segs:
                    best = max(segs, key=lambda s: s[1]-s[0])
                    lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]
        if len(lat) < 10: raise ValueError("too few GPS")

        hav = np.zeros(len(lat))
        for j in range(1, len(lat)): hav[j] = hav[j-1] + haversine(lat[j-1],lon[j-1],lat[j],lon[j])
        if len(hav) >= MEDFILT_KERNEL: hav = medfilt(hav, MEDFILT_KERNEL)
        inc = np.diff(hav) > 0
        if not np.all(inc):
            lg = int(np.argmin(inc))+1 if not inc[0] else len(hav)
            lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

        mile = gps_to_mileage(lat, lon, track)
        d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                        np.interp(mile, track['mileage'], track['lon']))
        good = d2t < MAX_TRACK_DIST_M
        if good.sum() < 10: raise ValueError("GPS too far")
        ts_g, mile_g = ts_d[good], mile[good]

        # Load 3-axis accel
        axis_data = {}
        for ai, ch in enumerate(sorted(info['channels'].keys())):
            axis_data[ai] = load_mat(info['channels'][ch], is_gps=False).flatten().astype(np.float64)
        min_len = min(len(v) for v in axis_data.values())

        # Map GPS time → accel index
        t_sec = (ts_g - ts_g[0]) * 86400.0
        t_norm = t_sec / (t_sec[-1] + 1e-10)
        vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)
        sort_idx = np.argsort(mile_g)
        m_sorted = mile_g[sort_idx]; v_sorted = vib_idx[sort_idx]

        # For each window, extract accel segment and compute stats
        for wi, ws, we in pass_windows[p]:
            feats = {'_idx': wi}
            for ai, aname in enumerate(AXIS_NAMES):
                v_data = axis_data.get(ai)
                if v_data is None:
                    feats.update({f'{aname}_{s}': 0.0 for s in STAT_NAMES})
                    continue
                # Find accel index range for this window
                mask = (m_sorted >= ws) & (m_sorted < we)
                if mask.sum() < 2:
                    feats.update({f'{aname}_{s}': 0.0 for s in STAT_NAMES})
                else:
                    i0 = max(0, int(v_sorted[mask].min()) - 5)
                    i1 = min(len(v_data), int(v_sorted[mask].max()) + 5)
                    seg = v_data[i0:i1]
                    if len(seg) > 10:
                        stats = extract_stats(seg)
                    else:
                        stats = [0.0] * 8
                    for sname, sv in zip(STAT_NAMES, stats):
                        feats[f'{aname}_{sname}'] = float(sv)
            all_stat_features.append(feats)

    except Exception as e:
        n_failed += 1
        for wi, ws, we in pass_windows[p]:
            all_stat_features.append({'_idx': wi})
        if n_failed <= 5:
            print(f"  FAIL {p}: {e}")

    if (pi + 1) % 50 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (pi+1) * (len(unique_passes) - pi - 1)
        print(f"  [{pi+1}/{len(unique_passes)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s")

print(f"\nTotal: {len(all_stat_features)} stat records, {n_failed} failed passes, {time.time()-t0:.0f}s")

# ── Build stats dataframe ──
stats_df = pd.DataFrame(all_stat_features)
stats_df = stats_df.set_index('_idx').sort_index()
stats_df = stats_df.reindex(range(len(windows_df))).fillna(0.0)

print(f"Stats shape: {stats_df.shape}")
print(f"Stats cols: {list(stats_df.columns)}")

# ── Merge with existing energy features ──
# Ensure alignment: both indexed by window order
features_df_reset = features_df.reset_index(drop=True)
combined = pd.concat([features_df_reset, stats_df.reset_index(drop=True)], axis=1)

# Remove duplicate columns if any
combined = combined.loc[:, ~combined.columns.duplicated()]

print(f"Combined shape: {combined.shape}")
print(f"Energy cols: {len([c for c in combined.columns if c.startswith('b')])}")
print(f"Stat cols: {len([c for c in combined.columns if any(c.endswith(s) for s in STAT_NAMES)])}")

# Save
combined.to_parquet(WORKSPACE / "data_processed/features_region5_combined.parquet")
print(f"Saved: features_region5_combined.parquet")
