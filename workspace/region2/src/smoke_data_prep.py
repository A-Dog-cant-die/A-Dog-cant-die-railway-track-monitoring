"""
Smoke-run: single-pass data_prep pipeline validation.
Tests: GPS→chainage, spatial interp, 25m block energy, 250m sliding windows, HDF5 output.
"""
import os, sys, logging, hashlib
from pathlib import Path
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.interpolate import interp1d
from scipy.signal import medfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(r"d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region2"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
CONFIG_PATH = WORKSPACE / "configs/config.yaml"
MANIFEST_PATH = WORKSPACE / "data_processed/data_manifest.csv"
OUT_H5 = WORKSPACE / "data_processed/windows_smoke.h5"
OUT_MANIFEST = WORKSPACE / "data_processed/manifest_windows_smoke.csv"
PLOTS_DIR = WORKSPACE / "experiments/plots_smoke"
LOG_DIR = WORKSPACE / "experiments/logs"

# ── Parameters from user spec ──────────────────────────────────────────────────
MAX_PASSES = 1
MIN_GPS_POINTS = 100
AVERAGING_WINDOW_M = 25
PRIMARY_TRACK_PORTION_M = 250
SLIDING_STEP_M = 25
FS = 6400
MEDFILT_KERNEL = 11
MAX_TRACK_DIST_M = 30.0
EXCLUDE_PASSES = {"20140124_2"}
R_EARTH = 6371000.0

for d in [OUT_H5.parent, PLOTS_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = LOG_DIR / "data_prep_errors.log"
logging.basicConfig(filename=str(LOG_PATH), level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("smoke")
log.info("="*60)
log.info("SMOKE DATA_PREP START")
log.info("="*60)

# ── Helpers ────────────────────────────────────────────────────────────────────
def haversine_distance(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    alt = 'save_var' if is_gps else 'save_var_gps'
    try:
        mat = sio.loadmat(str(fp))
        d = mat.get(key)
        if d is None: d = mat.get(alt)
        if d is None: raise ValueError(f"Neither {key} nor {alt} in {fp.name}")
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get(alt)
            if d is None: raise ValueError(f"Neither {key} nor {alt} in {fp.name}")
            return d[:]

def datenum_to_seconds(dn):
    return (dn - dn[0]) * 86400.0

# ── Step 1: Pick candidate pass ────────────────────────────────────────────────
print("="*60)
print("STEP 1: Selecting candidate pass")
print("="*60)

manifest = pd.read_csv(MANIFEST_PATH)
gps_candidates = manifest[
    (manifest['file_type'] == 'gps') &
    (manifest['gps_present'] == True) &
    (manifest['gps_point_count'] >= MIN_GPS_POINTS) &
    (~manifest['pass_id'].isin(EXCLUDE_PASSES))
].sort_values(['date_str', 'daily_pass'])

# Find passes that also have Bogie S3 accel data
accel_bogie_s3 = manifest[
    (manifest['file_type'] == 'accelerometer') &
    (manifest['group'] == 1) &
    (manifest['sensor'] == 3) &
    (~manifest['pass_id'].isin(EXCLUDE_PASSES))
]
valid_pass_ids = set(gps_candidates['pass_id']) & set(accel_bogie_s3['pass_id'])
print(f"Passes with GPS>={MIN_GPS_POINTS} + Bogie S3: {len(valid_pass_ids)}")

# Pick the earliest pass by date
candidates_sorted = sorted(valid_pass_ids)
selected_pass = candidates_sorted[0]
print(f"Selected pass: {selected_pass}")

# Get file paths
gps_row = gps_candidates[gps_candidates['pass_id'] == selected_pass].iloc[0]
accel_row = accel_bogie_s3[accel_bogie_s3['pass_id'] == selected_pass].iloc[0]

gps_file = GPS_DIR / gps_row['filename']
accel_file = ACCEL_DIR / accel_row['filename']

print(f"  GPS file:    {gps_row['filename']} ({gps_row['gps_point_count']} pts)")
print(f"  Accel file:  {accel_row['filename']} ({accel_row['n_samples']} samples)")

# ── Step 2: Load data ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2: Loading data")
print("="*60)

gps_data = load_mat(gps_file, is_gps=True)
print(f"  GPS shape: {gps_data.shape}")

accel_data = load_mat(accel_file, is_gps=False)
accel_data = accel_data.flatten().astype(np.float64)
print(f"  Accel shape: {accel_data.shape} ({len(accel_data)/FS/60:.1f} min)")

# ── Step 3: GPS cleaning & chainage projection ─────────────────────────────────
print("\n" + "="*60)
print("STEP 3: GPS cleaning & chainage (cumulative Haversine)")
print("="*60)

# Extract GPS columns
lon = gps_data[:, 0].astype(np.float64)
lat = gps_data[:, 1].astype(np.float64)
alt = gps_data[:, 2].astype(np.float64)
speed_col = gps_data[:, 3].astype(np.float64)
ts_datenum = gps_data[:, 4].astype(np.float64)

# 3a. Filter NaN
valid = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_datenum))
lat, lon, ts_datenum = lat[valid], lon[valid], ts_datenum[valid]
print(f"  After NaN filter: {len(lat)} points")

# 3b. Remove duplicates
_, uniq = np.unique(np.column_stack([lat, lon, ts_datenum]), axis=0, return_index=True)
uniq = np.sort(uniq)
lat, lon, ts_datenum = lat[uniq], lon[uniq], ts_datenum[uniq]
print(f"  After dedup: {len(lat)} points")

# 3c. Detect jumps >100m (Haversine between consecutive points)
dists_consec = haversine_distance(lat[:-1], lon[:-1], lat[1:], lon[1:])
jump_idx = np.where(dists_consec > 100)[0]
if len(jump_idx) > 0:
    print(f"  WARNING: Jumps >100m detected at indices: {jump_idx}")
    log.warning(f"Jumps >100m at GPS indices: {jump_idx}")
    # Use first continuous segment
    good_segments = []
    start = 0
    for j in jump_idx:
        if j - start >= 10:
            good_segments.append((start, j+1))
        start = j + 1
    if len(lat) - start >= 10:
        good_segments.append((start, len(lat)))
    if good_segments:
        # Take longest segment
        best = max(good_segments, key=lambda s: s[1]-s[0])
        lat, lon, ts_datenum = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_datenum[best[0]:best[1]]
        print(f"  → Keeping longest continuous segment: indices [{best[0]}:{best[1]}] ({len(lat)} pts)")
else:
    print(f"  OK: No jumps >100m detected")

# 3d. Smooth with median filter (for mileage calculation)
# Apply medfilt directly to computed chainage later — smoother
# We need chainage first: cumulative Haversine distance
hav_dists = np.zeros(len(lat))
for i in range(1, len(lat)):
    hav_dists[i] = hav_dists[i-1] + haversine_distance(
        lat[i-1], lon[i-1], lat[i], lon[i]
    )

# Smooth chainage with medfilt
if MEDFILT_KERNEL > 1 and len(hav_dists) >= MEDFILT_KERNEL:
    chainage_raw = hav_dists.copy()
    hav_dists = medfilt(hav_dists, kernel_size=MEDFILT_KERNEL)

# 3e. Enforce monotonicity
increasing = np.diff(hav_dists) > 0
if not np.all(increasing):
    last_good = int(np.argmin(increasing)) + 1 if not increasing[0] else len(hav_dists)
    lat, lon, ts_datenum = lat[:last_good], lon[:last_good], ts_datenum[:last_good]
    hav_dists = hav_dists[:last_good]
    print(f"  Trimmed non-monotonic tail → {len(lat)} pts")

start_s, end_s = hav_dists[0], hav_dists[-1]
print(f"  Chainage range: {start_s:.1f} m → {end_s:.1f} m (length={end_s-start_s:.1f} m)")
print(f"  GPS points: {len(lat)}")

# ── Step 4: Load ground truth track, project GPS to track mileage ──────────────
print("\n" + "="*60)
print("STEP 4: Project to track centerline mileage")
print("="*60)

gt = pd.read_csv(GT_DIR / "region2_inbound.csv", header=None)
track = {'mileage': gt[0].values, 'lat': gt[1].values, 'lon': gt[2].values}

# Project each GPS point to nearest track point (simple nearest-neighbour)
n = len(lat)
mileages = np.zeros(n)
dists_track = np.zeros(n)
search_window = 200
last_idx = 0
for i in range(n):
    if i == 0:
        d = haversine_distance(lat[i], lon[i], track['lat'], track['lon'])
        last_idx = int(np.argmin(d))
    else:
        lo = max(0, last_idx - search_window)
        hi = min(len(track['mileage']), last_idx + search_window)
        d = haversine_distance(lat[i], lon[i], track['lat'][lo:hi], track['lon'][lo:hi])
        last_idx = lo + int(np.argmin(d))
    mileages[i] = track['mileage'][last_idx]
    dists_track[i] = d[last_idx - lo] if i > 0 else d[last_idx]

# Filter points too far from track
good_track = dists_track < MAX_TRACK_DIST_M
print(f"  Points within {MAX_TRACK_DIST_M}m of track: {good_track.sum()}/{len(lat)}")

if good_track.sum() < 10:
    print("ERROR: Too few GPS points near track centerline!")
    log.error("Too few GPS points near track centerline")
    sys.exit(1)

lat_g = lat[good_track]; lon_g = lon[good_track]
ts_g = ts_datenum[good_track]; mileage_g = mileages[good_track]
chainage_g = hav_dists[good_track]

start_s = mileage_g[0]; end_s = mileage_g[-1]
print(f"  Track mileage range: {start_s:.1f} m → {end_s:.1f} m")

# ── Step 5: Spatial interpolation ──────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 5: Spatial interpolation — time→position")
print("="*60)

# GPS timestamps relative to first GPS point
t_gps_sec = datenum_to_seconds(ts_g)
# Normalise time for index mapping
t_norm = t_gps_sec / (t_gps_sec[-1] + 1e-10)
vib_indices = (t_norm * (len(accel_data) - 1)).astype(np.int64)
vib_indices = np.clip(vib_indices, 0, len(accel_data) - 1)

# Build interp: mileage → vibration index (for spatial interpolation)
# Drop duplicate mileages
_, uniq_m = np.unique(mileage_g, return_index=True)
m_u = mileage_g[uniq_m]; v_u = vib_indices[uniq_m]; c_u = chainage_g[uniq_m]

print(f"  Unique mileages for interpolation: {len(m_u)}")

# Create position grid at 1m resolution
grid_start = int(np.floor(m_u.min()))
grid_end = int(np.ceil(m_u.max()))
grid = np.arange(grid_start, grid_end + 1, 1, dtype=np.float64)
print(f"  Interpolation grid: {grid_start} → {grid_end} m ({len(grid)} points)")

try:
    vib_interp = interp1d(m_u, v_u, kind='linear', bounds_error=False, fill_value='extrapolate')
except ValueError as e:
    print(f"ERROR: interp1d failed: {e}")
    log.error(f"interp1d failed: {e}")
    sys.exit(1)

# Get vibration samples at each grid position
vib_at_grid = vib_interp(grid)
vib_at_grid = np.clip(vib_at_grid, 0, len(accel_data) - 1)

# Extract raw accel values at each grid position (±2.5m window for RMS)
# For the full accel(s) curve, we take the raw sample at the interpolated index
accel_at_grid = np.zeros(len(grid))
for i, idx in enumerate(vib_at_grid.astype(int)):
    lo = max(0, idx - 2)
    hi = min(len(accel_data), idx + 3)
    accel_at_grid[i] = np.mean(accel_data[lo:hi])  # local mean for smoother curve

print(f"  Interpolated accel(s) range: [{accel_at_grid.min():.4f}, {accel_at_grid.max():.4f}] g")
nan_count = np.isnan(accel_at_grid).sum()
print(f"  NaN count in accel(s): {nan_count}")

if nan_count == len(accel_at_grid):
    print("ERROR: All accel(s) values are NaN!")
    log.error("All accel(s) values are NaN")
    sys.exit(1)

# ── Step 6: 25m block signal energy & 250m sliding windows ─────────────────────
print("\n" + "="*60)
print("STEP 6: 25m block energy + 250m sliding windows")
print("="*60)

# Compute 25m non-overlapping block signal energies: mean(acc²)
block_size = AVERAGING_WINDOW_M  # 25m
n_blocks = len(grid) // block_size
block_energies = np.zeros(n_blocks)
block_positions = np.zeros(n_blocks)

for b in range(n_blocks):
    lo = b * block_size
    hi = lo + block_size
    segment = accel_at_grid[lo:hi]
    # Remove NaN
    seg = segment[~np.isnan(segment)]
    if len(seg) > 0:
        block_energies[b] = np.mean(seg ** 2)
    else:
        block_energies[b] = 0.0
    block_positions[b] = grid[lo] + block_size / 2

print(f"  Total blocks: {n_blocks}")
print(f"  Block energy range: [{block_energies.min():.6f}, {block_energies.max():.6f}]")

# Sliding windows: 250m window, 25m step
window_size = PRIMARY_TRACK_PORTION_M // AVERAGING_WINDOW_M  # 250/25 = 10 blocks
step_blocks = SLIDING_STEP_M // AVERAGING_WINDOW_M  # 25/25 = 1 block

windows = []
for w_start in range(0, n_blocks - window_size + 1, step_blocks):
    w_end = w_start + window_size
    feature_vector = block_energies[w_start:w_end].copy()
    # Pad if shorter than window_size (shouldn't happen with step=1)
    if len(feature_vector) < window_size:
        pad_len = window_size - len(feature_vector)
        feature_vector = np.concatenate([feature_vector, np.repeat(feature_vector[-1], pad_len)])

    windows.append({
        'window_id': f"{selected_pass}_w{w_start:04d}",
        'pass_id': selected_pass,
        'vehicle_id': 'LRV4306',
        'start_pos': float(block_positions[w_start] - AVERAGING_WINDOW_M/2),
        'end_pos': float(block_positions[w_end - 1] + AVERAGING_WINDOW_M/2),
        'positions_array': block_positions[w_start:w_end].tolist(),
        'energy_vector': feature_vector.tolist(),
        'energy_vector_length': len(feature_vector),
        'feature_vector_pca': None,  # placeholder
        'label': None,
        'n_blocks': window_size,
        'notes': '',
    })

print(f"  Windows generated: {len(windows)}")
print(f"  Energy vector length per window: {windows[0]['energy_vector_length'] if windows else 0}")
print(f"  First window: {windows[0]['start_pos']:.1f} → {windows[0]['end_pos']:.1f} m")
print(f"  Last window:  {windows[-1]['start_pos']:.1f} → {windows[-1]['end_pos']:.1f} m")

# Check for NaN in feature vectors
nan_windows = sum(1 for w in windows if np.any(np.isnan(w['energy_vector'])))
print(f"  Windows with NaN in energy vector: {nan_windows}")

# ── Step 7: Save HDF5 ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 7: Saving outputs")
print("="*60)

with h5py.File(str(OUT_H5), 'w') as h5f:
    h5f.attrs['pass_id'] = selected_pass
    h5f.attrs['vehicle_id'] = 'LRV4306'
    h5f.attrs['averaging_window_m'] = AVERAGING_WINDOW_M
    h5f.attrs['primary_track_portion_m'] = PRIMARY_TRACK_PORTION_M
    h5f.attrs['sliding_step_m'] = SLIDING_STEP_M
    h5f.attrs['n_windows'] = len(windows)
    h5f.attrs['created'] = datetime.now().isoformat()
    h5f.attrs['source_gps_file'] = gps_row['filename']
    h5f.attrs['source_accel_file'] = accel_row['filename']

    skip_keys = {'positions_array', 'energy_vector'}
    for i, w in enumerate(windows):
        grp = h5f.create_group(f"window_{i:04d}")
        for k, v in w.items():
            if k in skip_keys:
                continue
            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], float):
                grp.create_dataset(k, data=np.array(v, dtype=np.float64))
            elif isinstance(v, (int, float, np.integer, np.floating)):
                grp.attrs[k] = float(v) if isinstance(v, (np.floating, float)) else int(v)
            elif isinstance(v, str):
                grp.attrs[k] = v
            elif v is None:
                grp.attrs[k] = 'null'
        # positions_array and energy_vector as datasets
        grp.create_dataset('positions_array', data=np.array(w['positions_array'], dtype=np.float64))
        grp.create_dataset('energy_vector', data=np.array(w['energy_vector'], dtype=np.float64))

print(f"  HDF5 saved: {OUT_H5}")
print(f"  Groups: {len(list(h5py.File(str(OUT_H5),'r').keys()))}")
h5py.File(str(OUT_H5), 'r').close()

# Manifest CSV
manifest_windows = pd.DataFrame([{
    'window_id': w['window_id'],
    'pass_id': w['pass_id'],
    'vehicle_id': w['vehicle_id'],
    'start_pos': w['start_pos'],
    'end_pos': w['end_pos'],
    'n_samples_pos': w['n_blocks'],
    'energy_vector_length': w['energy_vector_length'],
    'has_nan': int(np.any(np.isnan(w['energy_vector']))),
    'notes': '',
} for w in windows])

manifest_windows.to_csv(OUT_MANIFEST, index=False)
print(f"  Manifest CSV saved: {OUT_MANIFEST}")

# ── Step 8: Debug plots ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 8: Generating debug plots")
print("="*60)

# 8a. accel_vs_position.png
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(grid, accel_at_grid, linewidth=0.5, color='steelblue', alpha=0.8)
ax.set_xlabel('Position (m, track mileage)')
ax.set_ylabel('Acceleration (g)')
ax.set_title(f'Accel vs Position — Pass {selected_pass} (S3, Bogie, z-axis)')
ax.grid(True, alpha=0.3)
# Mark window boundaries
for w in windows:
    ax.axvspan(w['start_pos'], w['end_pos'], alpha=0.05, color='red')
if windows:
    # Highlight first window
    ax.axvspan(windows[0]['start_pos'], windows[0]['end_pos'], alpha=0.15, color='orange',
               label=f'First 250m window ({windows[0]["start_pos"]:.0f}-{windows[0]["end_pos"]:.0f}m)')
ax.legend(loc='upper right')
fig.tight_layout()
p1 = PLOTS_DIR / "accel_vs_position.png"
fig.savefig(str(p1), dpi=150)
plt.close(fig)
print(f"  Saved: {p1}")

# 8b. energy_profile.png
fig, ax = plt.subplots(figsize=(14, 5))
bar_width = block_size * 0.85
ax.bar(block_positions, block_energies, width=bar_width, color='coral', edgecolor='darkred', linewidth=0.3, alpha=0.85)
ax.set_xlabel('Position (m, track mileage)')
ax.set_ylabel('Signal Energy = mean(acc²) [g²]')
ax.set_title(f'25m Block Signal Energy Profile — Pass {selected_pass}')
ax.grid(True, axis='y', alpha=0.3)
# Overlay windows
for j, w in enumerate(windows):
    color = 'blue' if j == 0 else ('green' if j == len(windows)-1 else 'gray')
    alpha = 0.3 if j == 0 else 0.15
    ax.axvspan(w['start_pos'], w['end_pos'], alpha=alpha, color=color)
    if j == 0:
        ax.axvline(w['start_pos'], color='blue', linewidth=1, linestyle='--', alpha=0.7)
        ax.axvline(w['end_pos'], color='blue', linewidth=1, linestyle='--', alpha=0.7)
ax.axvspan(windows[0]['start_pos'], windows[0]['end_pos'], alpha=0.1, color='blue',
           label=f'Window 1 ({windows[0]["start_pos"]:.0f}-{windows[0]["end_pos"]:.0f}m)')
ax.legend(loc='upper right')
fig.tight_layout()
p2 = PLOTS_DIR / "energy_profile.png"
fig.savefig(str(p2), dpi=150)
plt.close(fig)
print(f"  Saved: {p2}")

# 8c. gps_track_map.png
fig, ax = plt.subplots(figsize=(10, 8))
# Plot track centerline
ax.plot(track['lon'], track['lat'], 'k-', linewidth=1.5, alpha=0.6, label='Track centerline (Region 2 inbound)')
# Plot GPS points colored by chainage
sc = ax.scatter(lon_g, lat_g, c=chainage_g, cmap='plasma', s=15, alpha=0.7, edgecolors='none')
cbar = plt.colorbar(sc, ax=ax, label='Chainage (m)')
# Mark start/end
ax.scatter(lon_g[0], lat_g[0], color='green', s=100, marker='o', edgecolors='black', linewidth=1, zorder=5, label=f'Start ({start_s:.0f}m)')
ax.scatter(lon_g[-1], lat_g[-1], color='red', s=100, marker='s', edgecolors='black', linewidth=1, zorder=5, label=f'End ({end_s:.0f}m)')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title(f'GPS Track Map — Pass {selected_pass} ({len(lon_g)} points)')
ax.legend(loc='best')
ax.grid(True, alpha=0.2)
fig.tight_layout()
p3 = PLOTS_DIR / "gps_track_map.png"
fig.savefig(str(p3), dpi=150)
plt.close(fig)
print(f"  Saved: {p3}")

# ── Step 9: Final report ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("SMOKE RUN — FINAL REPORT")
print("="*60)
print(f"Pass ID:              {selected_pass}")
print(f"GPS file:             {gps_row['filename']}")
print(f"Accel file:           {accel_row['filename']}")
print(f"GPS points:           {len(lat_g)} (original: {gps_row['gps_point_count']})")
print(f"Accel samples:        {len(accel_data):,}")
print(f"Start position (s):   {start_s:.1f} m")
print(f"End position (s):     {end_s:.1f} m")
print(f"Chainage length:      {end_s - start_s:.1f} m")
print(f"Interpolation grid:   {len(grid)} points @ 1m")
print(f"25m blocks:           {n_blocks}")
print(f"250m windows:         {len(windows)}")
print(f"Energy vector length: {windows[0]['energy_vector_length'] if windows else 0} (expected 10)")
print(f"Energy vector NaN:    {nan_windows} windows")
print(f"Region 2 range check: {902} ≤ pos ≤ {2828}? "
      f"{'YES' if start_s >= 900 and end_s <= 2830 else f'PARTIAL (start={start_s:.0f}, end={end_s:.0f})'}")

legal_vector = windows[0]['energy_vector_length'] == 10 if windows else False
no_nan = nan_windows == 0
in_region = start_s >= 900 and end_s <= 2830
all_ok = legal_vector and no_nan and in_region
print(f"\nALL CHECKS PASSED: {'YES' if all_ok else 'NO — see details below'}")

print(f"\nOutput files:")
print(f"  HDF5:            {OUT_H5}")
print(f"  Manifest CSV:    {OUT_MANIFEST}")
print(f"  Plot 1:          {p1}")
print(f"  Plot 2:          {p2}")
print(f"  Plot 3:          {p3}")
if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
    print(f"  Error log:       {LOG_PATH}")

print(f"\nManifest CSV preview:")
print(manifest_windows.head(20).to_csv(index=False))

print("\nDONE.")
