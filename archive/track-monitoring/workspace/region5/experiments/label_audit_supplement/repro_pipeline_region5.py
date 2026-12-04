"""
Region 5 reproduction — efficient pipeline.
Uses GPS timestamps → accel index mapping (same approach as feature_extraction_40.py).
"""
import sys, os, json, time, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import medfilt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score, roc_auc_score
import h5py, scipy.io as sio

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path(r"d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
(WORKSPACE / "data_processed").mkdir(parents=True, exist_ok=True)
(WORKSPACE / "experiments/results").mkdir(parents=True, exist_ok=True)

ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
EVENTS_CSV = ROOT / "railwaydata/maintenance_event_spatial_candidates_all.csv"

FS = 6400
BLOCK_M = 25
WINDOW_M = 250
MEDFILT_KERNEL = 11
R_EARTH = 6371000.0
MAX_TRACK_DIST_M = 30.0

# ── Helpers ─────────────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    try:
        mat = sio.loadmat(str(fp))
        d = mat.get(key)
        if d is None: d = mat.get('save_var' if is_gps else 'save_var_gps')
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

# ── Step 1: Build Region 5 pass manifest ──────────────────────────────────
print("=" * 70)
print("STEP 1: Build Region 5 Pass Manifest")
print("=" * 70)

# Build accel pass manifest (all accel files for region 5)
accel_passes = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # (date, dp) -> {group: {dir: {ch: path}}}
for f in sorted(os.listdir(ACCEL_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').split('_')
    if len(parts) >= 7 and parts[4] == '5':
        date_str, dp, grp, direction, ch = parts[1], parts[2], parts[3], parts[5], int(parts[6])
        accel_passes[(date_str, dp)][grp][direction][ch] = str(ACCEL_DIR / f)

# GPS manifest
gps_passes = defaultdict(dict)  # (date, dp) -> {direction: path}
for f in sorted(os.listdir(GPS_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').replace('gps','').split('_')
    if len(parts) >= 6 and parts[4] == '5':
        date_str, dp, direction = parts[1], parts[2], parts[5]
        gps_passes[(date_str, dp)][direction] = str(GPS_DIR / f)

# Match: for each accel pass, find GPS with matching (date, dp, direction)
valid_passes = []
for (date_str, dp), groups in sorted(accel_passes.items()):
    for grp, directions in groups.items():
        for direction, channels in directions.items():
            gps_path = gps_passes.get((date_str, dp), {}).get(direction)
            if gps_path:
                valid_passes.append({
                    'pass_id': f'{date_str}_{dp}_{grp}_{direction}',
                    'date_str': date_str,
                    'daily_pass': dp,
                    'group': grp,
                    'direction': direction,
                    'gps_path': gps_path,
                    'channels': channels,
                    'n_channels': len(channels),
                })

# Also add passes with closest-direction GPS match
for (date_str, dp), groups in sorted(accel_passes.items()):
    for grp, directions in groups.items():
        for direction, channels in directions.items():
            pid = f'{date_str}_{dp}_{grp}_{direction}'
            if any(p['pass_id'] == pid for p in valid_passes):
                continue
            gps_dirs = gps_passes.get((date_str, dp), {})
            if gps_dirs:
                # Use any available direction GPS
                gps_path = list(gps_dirs.values())[0]
                valid_passes.append({
                    'pass_id': pid,
                    'date_str': date_str,
                    'daily_pass': dp,
                    'group': grp,
                    'direction': direction,
                    'gps_path': gps_path,
                    'channels': channels,
                    'n_channels': len(channels),
                })

print(f"Region 5 valid passes (LRV4306): {len(valid_passes)}")
print(f"Date range: {min(p['date_str'] for p in valid_passes)} to {max(p['date_str'] for p in valid_passes)}")

# ── Step 2: Process passes ────────────────────────────────────────────────
print(f"\n{'='*70}")
print("STEP 2: GPS → Mileage + Feature Extraction (ALL passes)")
print("=" * 70)

track = load_track(5)
# Process ALL passes
process_passes = valid_passes
N_PASSES = len(process_passes)
print(f"Processing all {N_PASSES} passes")

all_feature_records = []
all_windows = []
n_failed = 0

for i, p in enumerate(process_passes):
    if i % 10 == 0:
        print(f"  Processing pass {i+1}/{N_PASSES}: {p['pass_id']}")
    try:
        # ── Load & clean GPS ──
        gps = load_mat(p['gps_path'], is_gps=True)
        lon = gps[:,0].astype(np.float64); lat = gps[:,1].astype(np.float64)
        ts_d = gps[:,4].astype(np.float64)  # MATLAB datenum

        # Remove NaN
        v = ~(np.isnan(lat)|np.isnan(lon)|np.isnan(ts_d))
        lat, lon, ts_d = lat[v], lon[v], ts_d[v]

        # Remove duplicates
        _, u = np.unique(np.column_stack([lat,lon,ts_d]), axis=0, return_index=True)
        u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]

        # Remove GPS jumps (>100m between consecutive points)
        if len(lat) > 1:
            ds = np.zeros(len(lat))
            for j in range(1, len(lat)): ds[j] = haversine(lat[j-1],lon[j-1],lat[j],lon[j])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
                segs = []; st = 0
                for j in jumps:
                    if j-st >= 10: segs.append((st,j)); st = j
                if len(lat)-st >= 10: segs.append((st, len(lat)))
                if segs:
                    best = max(segs, key=lambda s: s[1]-s[0])
                    lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]

        if len(lat) < 10: raise ValueError(f"Too few GPS points: {len(lat)}")

        # Chainage (cumulative distance along GPS track)
        hav = np.zeros(len(lat))
        for j in range(1, len(lat)): hav[j] = hav[j-1] + haversine(lat[j-1],lon[j-1],lat[j],lon[j])
        if len(hav) >= MEDFILT_KERNEL: hav = medfilt(hav, MEDFILT_KERNEL)

        # Trim backtrack
        inc = np.diff(hav) > 0
        if not np.all(inc):
            lg = int(np.argmin(inc))+1 if not inc[0] else len(hav)
            lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

        # Project to track mileage
        mile = gps_to_mileage(lat, lon, track)
        d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                        np.interp(mile, track['mileage'], track['lon']))
        good = d2t < MAX_TRACK_DIST_M
        if good.sum() < 10: raise ValueError(f"GPS too far: {good.sum()} pts")
        lat_g, lon_g = lat[good], lon[good]
        ts_g, mile_g = ts_d[good], mile[good]

        # ── Create spatial grid ──
        gs = int(np.floor(mile_g.min())); ge = int(np.ceil(mile_g.max()))

        # ── Load 3-axis accel ──
        axis_data = {}
        for axis_idx, ch in enumerate(sorted(p['channels'].keys())[:3]):
            fp = p['channels'][ch]
            raw = load_mat(fp, is_gps=False).flatten().astype(np.float64)
            axis_data[axis_idx] = raw

        if len(axis_data) < 3: raise ValueError("Need 3 channels")
        min_len = min(len(v) for v in axis_data.values())

        # Map GPS time → accel index
        t_sec = (ts_g - ts_g[0]) * 86400.0
        t_norm = t_sec / (t_sec[-1] + 1e-10)
        vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)

        # Sort by mileage for fast spatial lookup
        sort_idx = np.argsort(mile_g)
        m_sorted = mile_g[sort_idx]
        v_sorted = vib_idx[sort_idx]

        # ── Extract features: for each 25m block, find accel range and compute energy ──
        window_centers = np.arange(gs + WINDOW_M//2, ge - WINDOW_M//2, BLOCK_M)
        n_blocks = WINDOW_M // BLOCK_M

        for center_pos in window_centers:
            w_start = center_pos - WINDOW_M/2
            w_end = center_pos + WINDOW_M/2

            # Find GPS points within this window (for validity check)
            w_gps_mask = (m_sorted >= w_start) & (m_sorted < w_end)

            feats = {'pass_id': p['pass_id'], 'center_pos': float(center_pos),
                     'date_str': p['date_str'], 'direction': p['direction']}
            valid_window = True

            for axis_idx, axis_name in enumerate(['x', 'y', 'z']):
                v_data = axis_data[axis_idx]

                for b in range(n_blocks):
                    b_start = w_start + b * BLOCK_M
                    b_end = b_start + BLOCK_M

                    # Find GPS points in this block → accel index range
                    b_mask = (m_sorted >= b_start) & (m_sorted < b_end)
                    n_gps = b_mask.sum()

                    if n_gps < 1:
                        # Expand search slightly for edge cases
                        b_mask = (m_sorted >= b_start - 5) & (m_sorted < b_end + 5)
                        n_gps = b_mask.sum()

                    if n_gps < 1:
                        feats[f'b{b}_{axis_name}_energy'] = 0.0
                        if axis_idx == 0:
                            valid_window = False
                    else:
                        i_start = max(0, int(v_sorted[b_mask].min()) - 10)
                        i_end = min(len(v_data), int(v_sorted[b_mask].max()) + 10)
                        seg = v_data[i_start:i_end]
                        if len(seg) > 0:
                            feats[f'b{b}_{axis_name}_energy'] = float(np.mean(seg.astype(np.float64) ** 2))
                        else:
                            feats[f'b{b}_{axis_name}_energy'] = 0.0

            if valid_window:
                all_windows.append({'pass_id': p['pass_id'], 'date_str': p['date_str'],
                                    'center_pos': float(center_pos), 'direction': p['direction'],
                                    'window_start': float(w_start), 'window_end': float(w_end)})
                all_feature_records.append(feats)

    except Exception as e:
        n_failed += 1
        if n_failed <= 3:
            print(f"  WARNING {p['pass_id']}: {e}")

features_df = pd.DataFrame(all_feature_records)
windows_df = pd.DataFrame(all_windows)

print(f"\nFeatures: {len(features_df)} records, {sum(1 for c in features_df.columns if c.startswith('b'))} feature cols")
print(f"Windows: {len(windows_df)}, Failed passes: {n_failed}")
print(f"Position range: [{windows_df['center_pos'].min():.0f}, {windows_df['center_pos'].max():.0f}]m")

# Save
features_df.to_parquet(WORKSPACE / "data_processed/features_region5_energy.parquet")
windows_df.to_parquet(WORKSPACE / "data_processed/windows_region5.parquet")

# ── Step 3: Label windows with maintenance events ─────────────────────────
print(f"\n{'='*70}")
print("STEP 3: Label Windows with Maintenance Events")
print("=" * 70)

events = pd.read_csv(EVENTS_CSV)
r5_events = events[events['candidate_region_from_geocode'].astype(str).str.contains('5', na=False)]
print(f"Region 5 events: {len(r5_events)}")

# Build event spatial ranges with mild tolerance
SPATIAL_TOL_M = 75  # generous tolerance for event location uncertainty
TIME_WINDOW_DAYS = 60

event_ranges = []
for _, evt in r5_events.iterrows():
    evt_date = pd.Timestamp(evt['start_date_dt'])
    mile_a = evt['endpoint_a_nearest_mileage_m']
    mile_b = evt['endpoint_b_nearest_mileage_m']
    if pd.isna(mile_a) or pd.isna(evt_date):
        continue
    evt_mile_min = min(mile_a, mile_b) - SPATIAL_TOL_M if pd.notna(mile_b) else mile_a - SPATIAL_TOL_M
    evt_mile_max = max(mile_a, mile_b) + SPATIAL_TOL_M if pd.notna(mile_b) else mile_a + SPATIAL_TOL_M
    event_ranges.append({
        'event_id': evt['event_id'], 'date': evt_date,
        'mile_min': evt_mile_min, 'mile_max': evt_mile_max,
        'work_family': evt['work_family'],
        'maintenance_type': evt['maintenance_type_set'],
        'monitoring_grade': evt['monitoring_grade'],
    })

labels = []
for _, w in windows_df.iterrows():
    w_date = pd.Timestamp(w['date_str'])
    for evt in event_ranges:
        if w['window_start'] <= evt['mile_max'] and w['window_end'] >= evt['mile_min']:
            days_diff = abs((w_date - evt['date']).days)
            if days_diff <= TIME_WINDOW_DAYS:
                labels.append({
                    'pass_id': w['pass_id'], 'center_pos': w['center_pos'],
                    'work_family': evt['work_family'],
                    'maintenance_type': evt['maintenance_type'],
                    'matched_event_id': evt['event_id'],
                    'maintenance_date': str(evt['date'].date()),
                })

labels_df = pd.DataFrame(labels) if labels else pd.DataFrame()
if len(labels_df) > 0:
    labels_df = labels_df.drop_duplicates(subset=['pass_id', 'center_pos'])
print(f"Labeled windows: {len(labels_df)}")
if len(labels_df) > 0:
    print(f"By type: {labels_df['maintenance_type'].value_counts().to_dict()}")

labels_df.to_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv", index=False)

# ── Step 4: Train & Evaluate ──────────────────────────────────────────────
print(f"\n{'='*70}")
print("STEP 4: LOPO Evaluation")
print("=" * 70)

feat_cols = [c for c in features_df.columns if c.startswith('b')]
if len(feat_cols) == 0 or len(labels_df) == 0:
    print("ERROR: No features or labels!")
    exit(1)

# Build key mapping
feat_keys = features_df[['pass_id', 'center_pos']].copy()
feat_keys['_key'] = feat_keys['pass_id'] + '_' + feat_keys['center_pos'].round(1).astype(str)
key2idx = {k: i for i, k in enumerate(feat_keys['_key'].values)}

# Focus on tamping
target = 'tamping'
tamp_labels = labels_df[labels_df['maintenance_type'].str.contains(target, na=False)]
label_keys = tamp_labels[['pass_id', 'center_pos']].copy()
label_keys['_key'] = label_keys['pass_id'] + '_' + label_keys['center_pos'].round(1).astype(str)

pos_key_set = set(label_keys['_key']) & set(key2idx.keys())
print(f"\nTarget: {target}")
print(f"Positive windows: {len(pos_key_set)}")

if len(pos_key_set) < 3:
    print("Too few positives. Using ALL fault types...")
    label_keys = labels_df[['pass_id', 'center_pos']].copy()
    label_keys['_key'] = label_keys['pass_id'] + '_' + label_keys['center_pos'].round(1).astype(str)
    pos_key_set = set(label_keys['_key']) & set(key2idx.keys())
    print(f"All fault windows: {len(pos_key_set)}")

pos_idx = np.array([key2idx[k] for k in pos_key_set if k in key2idx], dtype=int)

# Subsample negatives (max 10000, ratio ~2:1)
all_keys = list(feat_keys['_key'])
neg_pool = [k for k in all_keys if k not in pos_key_set]
MAX_NEG = 10000
neg_idx = np.array([key2idx[k] for k in neg_pool[:MAX_NEG]], dtype=int)

# Build full dataset
X_all = features_df[feat_cols].values.astype(np.float32)
all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_ids_all = feat_keys['pass_id'].values[all_idx]
all_unique_passes = np.unique(pass_ids_all)

# Select passes with most positives for evaluation (limit folds)
pos_per_pass = {p: (pass_ids_all == p).sum() for p in all_unique_passes}
passes_with_pos = sorted([p for p, c in pos_per_pass.items()
                          if c >= 5 and c < len(pass_ids_all) * 0.5],
                         key=lambda p: -pos_per_pass[p])
MAX_FOLDS = 60
fold_passes = passes_with_pos[:MAX_FOLDS]
print(f"Dataset: {len(all_idx)} samples ({len(pos_idx)}+, {len(neg_idx)}-), "
      f"{len(all_unique_passes)} passes, using {len(fold_passes)} folds")

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all[all_idx])

# PCA top-50 (keep all 30 since we only have 30)
from sklearn.decomposition import PCA
pca = PCA(n_components=min(50, len(feat_cols)), random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA: {X_pca.shape[1]} components")

results = {'knn': [], 'lr': [], 'svm': []}
for fi, tp in enumerate(fold_passes):
    test_mask = pass_ids_all == tp
    train_mask = ~test_mask
    if test_mask.sum() < 2 or y_all[train_mask].sum() < 1:
        continue

    X_tr, y_tr = X_pca[train_mask], y_all[train_mask]
    X_te, y_te = X_pca[test_mask], y_all[test_mask]
    has_both = len(np.unique(y_te)) > 1

    # kNN
    knn = KNeighborsClassifier(n_neighbors=min(5, len(y_tr)-1))
    knn.fit(X_tr, y_tr)
    pred_knn = knn.predict_proba(X_te)[:, 1]
    results['knn'].append({'pr': average_precision_score(y_te, pred_knn),
                           'roc': roc_auc_score(y_te, pred_knn) if has_both else np.nan,
                           'test_pass': tp, 'n_test': len(y_te), 'n_pos': int(y_te.sum())})

    # LR
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(X_tr, y_tr)
    pred_lr = lr.predict_proba(X_te)[:, 1]
    results['lr'].append({'pr': average_precision_score(y_te, pred_lr),
                          'roc': roc_auc_score(y_te, pred_lr) if has_both else np.nan,
                          'test_pass': tp, 'n_test': len(y_te), 'n_pos': int(y_te.sum())})

    # Linear SVM (much faster than RBF)
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    svm = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, dual=False, random_state=42),
                                  cv=3)
    svm.fit(X_tr, y_tr)
    pred_svm = svm.predict_proba(X_te)[:, 1]
    results['svm'].append({'pr': average_precision_score(y_te, pred_svm),
                           'roc': roc_auc_score(y_te, pred_svm) if has_both else np.nan,
                           'test_pass': tp, 'n_test': len(y_te), 'n_pos': int(y_te.sum())})

    if (fi + 1) % 10 == 0:
        print(f"  Fold {fi+1}/{len(fold_passes)}: {tp} "
              f"kNN_PR={results['knn'][-1]['pr']:.3f} "
              f"LR_PR={results['lr'][-1]['pr']:.3f}")

print(f"\n{'='*70}")
print("RESULTS: Region 5 LOPO (Alisjahbana 2024 pipeline)")
print(f"{'='*70}")
print(f"Target: {target}, Folds: {len(results['knn'])}")
print(f"{'Model':<10} {'Mean PR-AUC':>12} {'Mean ROC-AUC':>13} {'Std PR':>10}")
print("-" * 50)
for model in ['knn', 'lr', 'svm']:
    if results[model]:
        prs = [r['pr'] for r in results[model]]
        rocs = [r['roc'] for r in results[model] if not np.isnan(r['roc'])]
        print(f"{model.upper():<10} {np.mean(prs):>12.4f} "
              f"{np.mean(rocs) if rocs else np.nan:>13.4f} {np.std(prs):>10.4f}")

# Save
with open(WORKSPACE / "experiments/results/lopo_results_region5.json", 'w') as f:
    json.dump({m: results[m] for m in results}, f, indent=2, default=str)

print(f"\nDone. Results saved to workspace/region5/")
