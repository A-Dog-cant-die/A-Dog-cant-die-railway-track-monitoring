"""
Region 5 Cochlear front-end extraction — per-window Gammatone cochleogram.
Quick validation: process 100 passes, compute per-window cochlear features.
"""
import sys, os, time, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import compute_cochlear_features, COCHLEAR_FEATURE_NAMES, N_COCHLEAR_FEATURES

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"

R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
COCH_FS = 1600  # Downsample to this rate for cochlear processing
N_PASSES = 100

# ── Helpers ──
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi=np.radians(lat2-lat1); dlam=np.radians(lon2-lon1)
    a=np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))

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
            'lat': gt[1].values.astype(np.float64), 'lon': gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr, lon_arr, track):
    n=len(lat_arr); m=np.zeros(n); sw=200; li=0
    for i in range(n):
        if i==0:
            d=haversine(lat_arr[i],lon_arr[i],track['lat'],track['lon']); li=int(np.argmin(d))
        else:
            lo=max(0,li-sw); hi=min(len(track['mileage']),li+sw)
            d=haversine(lat_arr[i],lon_arr[i],track['lat'][lo:hi],track['lon'][lo:hi]); li=lo+int(np.argmin(d))
        m[i]=track['mileage'][li]
    return m

# ── Load windows ──
windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
print(f"Total windows: {len(windows_df)}")

# ── Build manifest ──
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

# ── Select passes ──
all_passes = sorted(windows_df['pass_id'].unique())
target_passes = all_passes[:N_PASSES]
print(f"Processing {len(target_passes)} passes")

# Build pass lookup
pass_lookup = {}
for p in target_passes:
    parts = p.split('_')
    date_str, dp, grp, direction = parts[0], parts[1], parts[2], parts[3]
    gps_path = gps_files.get((date_str, dp), {}).get(direction)
    channels = accel_files.get((date_str, dp), {}).get(grp, {}).get(direction, {})
    if gps_path and len(channels) >= 3:
        pass_lookup[p] = {'gps_path': gps_path, 'channels': dict(sorted(channels.items())[:3])}

print(f"Passes with full data: {len(pass_lookup)}")

# ── Extract ──
track = load_track(5)
AXIS_NAMES = ['x', 'y', 'z']
all_coch_features = []
n_failed = 0
t0 = time.time()

for pi, p in enumerate(target_passes):
    if p not in pass_lookup:
        for _ in windows_df[windows_df['pass_id']==p].iterrows():
            all_coch_features.append({'_idx': 0})
        continue

    p_windows = windows_df[windows_df['pass_id']==p]
    if len(p_windows) == 0:
        continue

    try:
        info = pass_lookup[p]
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

        # For each window, extract accel segment and compute cochlear features
        for wi_idx, (_, w_row) in enumerate(p_windows.iterrows()):
            ws, we = w_row['window_start'], w_row['window_end']
            feats = {'pass_id': p, 'center_pos': w_row['center_pos']}

            for ai, aname in enumerate(AXIS_NAMES):
                v_data = axis_data.get(ai)
                if v_data is None:
                    for fn in COCHLEAR_FEATURE_NAMES:
                        feats[f'{aname}_{fn}'] = 0.0
                    continue

                # Find accel range for this window
                mask = (m_sorted >= ws) & (m_sorted < we)
                if mask.sum() < 2:
                    for fn in COCHLEAR_FEATURE_NAMES:
                        feats[f'{aname}_{fn}'] = 0.0
                else:
                    i0 = max(0, int(v_sorted[mask].min()) - 10)
                    i1 = min(len(v_data), int(v_sorted[mask].max()) + 10)
                    seg = v_data[i0:i1]

                    # Downsample for cochlear processing
                    if len(seg) > COCH_FS * 5:  # at least 5 seconds
                        ds_factor = max(1, 6400 // COCH_FS)
                        seg_ds = decimate(seg.astype(np.float64), ds_factor, ftype='fir')
                    else:
                        seg_ds = seg

                    if len(seg_ds) >= 64:
                        coch_feats = compute_cochlear_features(seg_ds, fs=COCH_FS)
                        for fn in COCHLEAR_FEATURE_NAMES:
                            val = float(coch_feats.get(fn, 0.0))
                            feats[f'{aname}_{fn}'] = val if not np.isnan(val) and not np.isinf(val) else 0.0
                    else:
                        for fn in COCHLEAR_FEATURE_NAMES:
                            feats[f'{aname}_{fn}'] = 0.0

            all_coch_features.append(feats)

    except Exception as e:
        n_failed += 1
        for _, w_row in p_windows.iterrows():
            all_coch_features.append({'pass_id': p, 'center_pos': w_row['center_pos']})
        if n_failed <= 3:
            print(f"  FAIL {p}: {e}")

    if (pi + 1) % 20 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (pi+1) * (len(target_passes) - pi - 1)
        print(f"  [{pi+1}/{len(target_passes)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s, "
              f"features={len(all_coch_features)}")

print(f"\nTotal: {len(all_coch_features)} coch records, {n_failed} failed, {time.time()-t0:.0f}s")

# ── Build dataframe ──
coch_df = pd.DataFrame(all_coch_features)
# Fill missing with 0
for fn in COCHLEAR_FEATURE_NAMES:
    for aname in AXIS_NAMES:
        col = f'{aname}_{fn}'
        if col not in coch_df.columns:
            coch_df[col] = 0.0
        coch_df[col] = coch_df[col].fillna(0.0)

coch_cols = [f'{a}_{fn}' for a in AXIS_NAMES for fn in COCHLEAR_FEATURE_NAMES]
coch_df = coch_df[['pass_id', 'center_pos'] + coch_cols]

print(f"Cochlear shape: {coch_df.shape}, cols={len(coch_cols)} ({N_COCHLEAR_FEATURES}/axis × 3 axes)")

# ── Merge with existing features ──
features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_combined.parquet")
merged = features_df.merge(coch_df, on=['pass_id', 'center_pos'], how='left')
for col in coch_cols:
    merged[col] = merged[col].fillna(0.0)

print(f"Merged shape: {merged.shape}")

# Save
merged.to_parquet(WORKSPACE / "data_processed/features_region5_cochlear.parquet")
print("Saved: features_region5_cochlear.parquet")
