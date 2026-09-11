"""
Multi-scale window generation benchmark — Region 2, 10 passes, 3 scales.
Generates: 25m block signal energy → sliding windows at 250m/125m/50m.
Tri-axial (S1=x, S2=y, S3=z) feature vectors.
"""
import os, sys, json, time, logging, traceback
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.interpolate import interp1d
from scipy.signal import medfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(r"d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region2"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
MANIFEST_PATH = WORKSPACE / "data_processed/data_manifest.csv"
PER_PASS_OUT = WORKSPACE / "data_processed/windows_benchmark_multiscale"
MASTER_MANIFEST_OUT = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
LOGS_DIR = WORKSPACE / "experiments/logs"
PLOTS_DIR = WORKSPACE / "experiments/plots_benchmark_multiscale"
REPORTS_DIR = WORKSPACE / "experiments/reports"
SUMMARY_JSON = REPORTS_DIR / "data_prep_benchmark_multiscale_summary.json"
README_PATH = WORKSPACE / "README.md"

# ── Parameters ─────────────────────────────────────────────────────────────────
MAX_PASSES = 100  # allow custom pass lists up to 100
MIN_GPS_POINTS = 100
AVERAGING_WINDOW_M = 25
PRIMARY_WINDOWS_M = [250, 125, 50]
SLIDING_STEP_M = 25
MIN_GPS_PER_WINDOW = 5
FS = 6400
MEDFILT_KERNEL = 11
MAX_TRACK_DIST_M = 30.0
EXCLUDE_PASSES = {"20140124_1", "20140124_2"}
R_EARTH = 6371000.0

for d in [PER_PASS_OUT, LOGS_DIR, PLOTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Logging ────────────────────────────────────────────────────────────────────
MASTER_LOG = LOGS_DIR / "data_prep_errors_multiscale.log"
logging.basicConfig(filename=str(MASTER_LOG), level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("benchmark")
log.info("="*60)
log.info(f"MULTI-SCALE BENCHMARK START — {datetime.now().isoformat()}")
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
        if d is None: raise ValueError(f"Neither {key} nor {alt}")
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get(alt)
            if d is None: raise ValueError(f"Neither {key} nor {alt}")
            return d[:]

def load_track():
    gt = pd.read_csv(GT_DIR / "region2_inbound.csv", header=None)
    return {'mileage': gt[0].values, 'lat': gt[1].values, 'lon': gt[2].values}

def gps_to_mileage(lat_arr, lon_arr, track):
    n = len(lat_arr)
    m = np.zeros(n)
    search_window = 200
    last_idx = 0
    for i in range(n):
        if i == 0:
            d = haversine_distance(lat_arr[i], lon_arr[i], track['lat'], track['lon'])
            last_idx = int(np.argmin(d))
        else:
            lo = max(0, last_idx - search_window)
            hi = min(len(track['mileage']), last_idx + search_window)
            d = haversine_distance(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            local_idx = int(np.argmin(d))
            last_idx = lo + local_idx
        m[i] = track['mileage'][last_idx]
    return m

# ── Step 1: Candidate selection ────────────────────────────────────────────────
print("="*60)
print("MULTI-SCALE BENCHMARK: 10 passes, 3 scales (250m/125m/50m)")
print("="*60)

manifest = pd.read_csv(MANIFEST_PATH)
EXCLUDE_PASSES.update(set(
    manifest[manifest['pass_id'].str.startswith('20140124', na=False)]['pass_id'].unique()
))

gps_candidates = manifest[
    (manifest['file_type'] == 'gps') &
    (manifest['gps_present'] == True) &
    (manifest['gps_point_count'] >= MIN_GPS_POINTS) &
    (~manifest['pass_id'].isin(EXCLUDE_PASSES))
]

accel = manifest[(manifest['file_type'] == 'accelerometer') & (manifest['group'] == 1)]
s1_passes = set(accel[accel['sensor'] == 1]['pass_id'])
s2_passes = set(accel[accel['sensor'] == 2]['pass_id'])
s3_passes = set(accel[accel['sensor'] == 3]['pass_id'])

valid = sorted(set(gps_candidates['pass_id']) & s1_passes & s2_passes & s3_passes)

# Support custom pass list via env var or file
CUSTOM_PASS_FILE = WORKSPACE / "data_processed/benchmark_pass_list.txt"
if CUSTOM_PASS_FILE.exists():
    custom_passes = [l.strip().split('#')[0].strip() for l in CUSTOM_PASS_FILE.read_text(encoding='utf-8').splitlines() if l.strip() and not l.strip().startswith('#')]
    queue = [p for p in custom_passes if p in valid]
    print(f"Using custom pass list: {len(queue)} passes from {CUSTOM_PASS_FILE}")
else:
    queue = valid[:MAX_PASSES]
print(f"Queue size: {len(queue)} passes")
print(f"Pass IDs: {queue}")
print(f"Estimate: ~30-60s per pass → {len(queue)*30}-{len(queue)*60}s total")

track = load_track()

# ── Per-pass processing ────────────────────────────────────────────────────────
all_manifest_rows = []
pass_timings = []
failed_passes = []
skipped_passes = []
scale_counts = defaultdict(int)
low_gps_counts = defaultdict(int)

for pass_idx, pass_id in enumerate(queue):
    t0 = time.time()
    pass_log_path = LOGS_DIR / f"{pass_id}_error.log"
    pass_log = logging.getLogger(f"pass_{pass_id}")
    pass_log.setLevel(logging.WARNING)
    fh = logging.FileHandler(str(pass_log_path), encoding='utf-8')
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    pass_log.addHandler(fh)

    ws_counts = {}
    try:
        # ── Load GPS ────────────────────────────────────────────────────────
        gps_row = gps_candidates[gps_candidates['pass_id'] == pass_id].iloc[0]
        gps_file = GPS_DIR / gps_row['filename']
        gps_data = load_mat(gps_file, is_gps=True)
        lon = gps_data[:, 0].astype(np.float64)
        lat = gps_data[:, 1].astype(np.float64)
        ts_datenum = gps_data[:, 4].astype(np.float64)

        # ── GPS cleaning ────────────────────────────────────────────────────
        valid_mask = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_datenum))
        lat, lon, ts_datenum = lat[valid_mask], lon[valid_mask], ts_datenum[valid_mask]
        _, uniq = np.unique(np.column_stack([lat, lon, ts_datenum]), axis=0, return_index=True)
        uniq = np.sort(uniq); lat, lon, ts_datenum = lat[uniq], lon[uniq], ts_datenum[uniq]

        # Drop jumps >100m (keep longest continuous segment)
        if len(lat) > 1:
            ds = np.zeros(len(lat))
            for i in range(1, len(lat)):
                ds[i] = haversine_distance(lat[i-1], lon[i-1], lat[i], lon[i])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
                segments = []
                start = 0
                for j in jumps:
                    if j - start >= 10: segments.append((start, j))
                    start = j
                if len(lat) - start >= 10: segments.append((start, len(lat)))
                if segments:
                    best = max(segments, key=lambda s: s[1]-s[0])
                    lat, lon, ts_datenum = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_datenum[best[0]:best[1]]

        if len(lat) < 10:
            skipped_passes.append(pass_id)
            pass_log.warning(f"Skipped: only {len(lat)} valid GPS points after cleaning")
            print(f"  [{pass_idx+1}/{len(queue)}] {pass_id} SKIPPED (GPS points={len(lat)} < 10)")
            fh.close(); pass_log.removeHandler(fh); continue

        # ── Chainage (cumulative Haversine) ─────────────────────────────────
        hav_dists = np.zeros(len(lat))
        for i in range(1, len(lat)):
            hav_dists[i] = hav_dists[i-1] + haversine_distance(lat[i-1], lon[i-1], lat[i], lon[i])
        if len(hav_dists) >= MEDFILT_KERNEL:
            hav_dists = medfilt(hav_dists, kernel_size=MEDFILT_KERNEL)
        # Monotonic
        inc = np.diff(hav_dists) > 0
        if not np.all(inc):
            last_good = int(np.argmin(inc)) + 1 if not inc[0] else len(hav_dists)
            lat, lon, ts_datenum = lat[:last_good], lon[:last_good], hav_dists[:last_good]
            hav_dists = hav_dists[:last_good]

        # ── Project to track mileage ────────────────────────────────────────
        mileages = gps_to_mileage(lat, lon, track)
        dists_to_track = haversine_distance(lat, lon,
                                            np.interp(mileages, track['mileage'], track['lat']),
                                            np.interp(mileages, track['mileage'], track['lon']))
        good = dists_to_track < MAX_TRACK_DIST_M
        if good.sum() < 10:
            skipped_passes.append(pass_id)
            pass_log.warning(f"Skipped: only {good.sum()} points within {MAX_TRACK_DIST_M}m of track")
            print(f"  [{pass_idx+1}/{len(queue)}] {pass_id} SKIPPED (track dist)")
            fh.close(); pass_log.removeHandler(fh); continue

        lat_g, lon_g = lat[good], lon[good]
        ts_g, mile_g, hav_g = ts_datenum[good], mileages[good], hav_dists[good]

        # ── Spatial interpolation grid ──────────────────────────────────────
        grid_start = int(np.floor(mile_g.min()))
        grid_end = int(np.ceil(mile_g.max()))
        grid = np.arange(grid_start, grid_end + 1, 1, dtype=np.float64)

        # ── Load 3-axis accel data ──────────────────────────────────────────
        axis_data = {}
        axis_labels = {1: 'x', 2: 'y', 3: 'z'}
        for sensor_id in [1, 2, 3]:
            s_row = accel[(accel['pass_id'] == pass_id) & (accel['sensor'] == sensor_id)]
            if len(s_row) == 0:
                raise FileNotFoundError(f"No accel file for sensor {sensor_id}")
            s_row = s_row.iloc[0]
            fp = ACCEL_DIR / s_row['filename']
            raw = load_mat(fp, is_gps=False)
            axis_data[sensor_id] = raw.flatten().astype(np.float64)

        # ── Interpolate each axis to position grid ──────────────────────────
        t_sec = (ts_g - ts_g[0]) * 86400.0
        t_norm = t_sec / (t_sec[-1] + 1e-10)
        vib_indices = (t_norm * (min(len(a) for a in axis_data.values()) - 1)).astype(np.int64)
        vib_indices = np.clip(vib_indices, 0, min(len(a) for a in axis_data.values()) - 1)

        _, uniq_m = np.unique(mile_g, return_index=True)
        m_u = mile_g[uniq_m]; v_u = vib_indices[uniq_m]; ts_u = ts_g[uniq_m]

        if len(m_u) < 4:
            skipped_passes.append(pass_id)
            pass_log.warning("Skipped: <4 unique mileages after dedup")
            print(f"  [{pass_idx+1}/{len(queue)}] {pass_id} SKIPPED (unique mileages)")
            fh.close(); pass_log.removeHandler(fh); continue

        # Interpolate accel for each axis
        accel_grid = {}
        for sensor_id in [1, 2, 3]:
            v_data = axis_data[sensor_id]
            # Map GPS time → vibration sample, then interpolate mileage → accel sample
            # We interpolate GPS timestamps to vibration indices, then grab accel values
            vib_interp = interp1d(m_u, v_u, kind='linear', bounds_error=False, fill_value='extrapolate')
            vib_at_grid = vib_interp(grid)
            vib_at_grid = np.clip(vib_at_grid, 0, len(v_data) - 1).astype(int)

            acc_g = np.zeros(len(grid))
            for i, idx in enumerate(vib_at_grid):
                lo = max(0, idx - 2)
                hi = min(len(v_data), idx + 3)
                acc_g[i] = np.mean(v_data[lo:hi])
            accel_grid[sensor_id] = acc_g

        # ── 25m block energies (per axis) ───────────────────────────────────
        block_size = AVERAGING_WINDOW_M
        n_blocks = len(grid) // block_size
        block_positions = np.zeros(n_blocks)
        block_energies = {1: np.zeros(n_blocks), 2: np.zeros(n_blocks), 3: np.zeros(n_blocks)}

        for b in range(n_blocks):
            lo = b * block_size; hi = lo + block_size
            block_positions[b] = grid[lo] + block_size / 2
            for s in [1, 2, 3]:
                seg = accel_grid[s][lo:hi]
                seg_clean = seg[~np.isnan(seg)]
                block_energies[s][b] = np.nanmean(seg_clean ** 2) if len(seg_clean) > 0 else 0.0

        # ── Count GPS points per 25m block ──────────────────────────────────
        gps_per_block = np.zeros(n_blocks, dtype=int)
        for b in range(n_blocks):
            lo_pos = grid[b * block_size]
            hi_pos = grid[min((b+1)*block_size - 1, len(grid)-1)]
            gps_per_block[b] = np.sum((mile_g >= lo_pos) & (mile_g <= hi_pos))

        # ── Sliding windows at 3 scales ────────────────────────────────────
        windows = []
        for win_size in PRIMARY_WINDOWS_M:
            n_blocks_per_win = win_size // block_size
            step_blocks = SLIDING_STEP_M // block_size
            for w_start in range(0, n_blocks - n_blocks_per_win + 1, step_blocks):
                w_end = w_start + n_blocks_per_win

                # Per-axis energy vector
                energy_vectors = {}
                for s in [1, 2, 3]:
                    ev = block_energies[s][w_start:w_end].copy()
                    # Replace NaN with 0
                    ev[np.isnan(ev)] = 0.0
                    energy_vectors[s] = ev

                # Tri-axial concat: [x_energies..., y_energies..., z_energies...]
                feature_vector = np.concatenate([
                    energy_vectors[1], energy_vectors[2], energy_vectors[3]
                ])

                # GPS points in window
                gps_in_win = int(np.sum(gps_per_block[w_start:w_end]))
                low_gps = gps_in_win < MIN_GPS_PER_WINDOW

                windows.append({
                    'window_id': f"{pass_id}_w{win_size:04d}_{w_start:04d}",
                    'pass_id': pass_id,
                    'vehicle_id': 'LRV4306',
                    'window_size': win_size,
                    'start_pos': float(block_positions[w_start] - block_size/2),
                    'end_pos': float(block_positions[w_end - 1] + block_size/2),
                    'center_pos': float((block_positions[w_start] + block_positions[w_end - 1]) / 2),
                    'n_blocks': n_blocks_per_win,
                    'gps_points_in_window': gps_in_win,
                    'has_low_gps': low_gps,
                    'feature_vector': feature_vector,
                    'feature_vector_length': len(feature_vector),
                    'energy_vectors': {s: energy_vectors[s] for s in [1, 2, 3]},
                    'notes': 'low_gps' if low_gps else '',
                })

                scale_counts[win_size] += 1
                if low_gps:
                    low_gps_counts[win_size] += 1

        ws_counts = {ws: sum(1 for w in windows if w['window_size'] == ws) for ws in PRIMARY_WINDOWS_M}

        # ── Save per-pass HDF5 ──────────────────────────────────────────────
        h5_path = PER_PASS_OUT / f"{pass_id}.h5"
        with h5py.File(str(h5_path), 'w') as h5f:
            h5f.attrs['pass_id'] = pass_id
            h5f.attrs['vehicle_id'] = 'LRV4306'
            h5f.attrs['grid_start'] = grid_start
            h5f.attrs['grid_end'] = grid_end
            h5f.attrs['n_blocks'] = n_blocks
            h5f.attrs['n_windows'] = len(windows)
            h5f.attrs['created'] = datetime.now().isoformat()
            h5f.attrs['scales'] = json.dumps(PRIMARY_WINDOWS_M)
            for i, w in enumerate(windows):
                grp = h5f.create_group(f"window_{i:04d}")
                grp.attrs['window_id'] = w['window_id']
                grp.attrs['window_size'] = w['window_size']
                grp.attrs['start_pos'] = w['start_pos']
                grp.attrs['end_pos'] = w['end_pos']
                grp.attrs['center_pos'] = w['center_pos']
                grp.attrs['n_blocks'] = w['n_blocks']
                grp.attrs['gps_points_in_window'] = w['gps_points_in_window']
                grp.attrs['has_low_gps'] = w['has_low_gps']
                grp.attrs['feature_vector_length'] = w['feature_vector_length']
                grp.attrs['notes'] = w['notes']
                grp.create_dataset('feature_vector', data=w['feature_vector'].astype(np.float64))
                for s in [1, 2, 3]:
                    grp.create_dataset(f'energy_vector_{axis_labels[s]}',
                                       data=w['energy_vectors'][s].astype(np.float64))

        # ── Append to master manifest rows ──────────────────────────────────
        for w in windows:
            all_manifest_rows.append({
                'window_id': w['window_id'],
                'pass_id': w['pass_id'],
                'vehicle_id': w['vehicle_id'],
                'window_size': w['window_size'],
                'start_pos': w['start_pos'],
                'end_pos': w['end_pos'],
                'center_pos': w['center_pos'],
                'n_blocks': w['n_blocks'],
                'gps_points_in_window': w['gps_points_in_window'],
                'feature_vector_length': w['feature_vector_length'],
                'notes': w['notes'],
            })

        # ── Diagnostic plots ────────────────────────────────────────────────
        # --- Plot 1: accel_vs_position ---
        fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
        colors_axis = {1: 'steelblue', 2: 'darkorange', 3: 'seagreen'}
        for si, s in enumerate([1, 2, 3]):
            ax = axes[si]
            ax.plot(grid, accel_grid[s], linewidth=0.3, color=colors_axis[s], alpha=0.85)
            ax.set_ylabel(f'Accel {axis_labels[s]} (g)')
            ax.grid(True, alpha=0.2)
            # Highlight first 250m window
            w250 = [w for w in windows if w['window_size'] == 250]
            if w250:
                ax.axvspan(w250[0]['start_pos'], w250[0]['end_pos'], alpha=0.08, color='red')
        axes[0].set_title(f'Tri-axial Accel vs Position — Pass {pass_id}')
        axes[-1].set_xlabel('Track Mileage (m)')
        fig.tight_layout()
        p1 = PLOTS_DIR / f"{pass_id}_accel_vs_position.png"
        fig.savefig(str(p1), dpi=150)
        plt.close(fig)

        # --- Plot 2: energy_profile_multiscale ---
        fig, ax = plt.subplots(figsize=(16, 5))
        bar_w = block_size * 0.8
        # Use z-axis energy for bar chart (most informative)
        ax.bar(block_positions, block_energies[3], width=bar_w,
               color='coral', edgecolor='darkred', linewidth=0.2, alpha=0.7, label='25m energy (z-axis)')
        # Overlay windows from each scale
        scale_colors = {250: ('blue', 0.12), 125: ('green', 0.10), 50: ('purple', 0.08)}
        for ws in PRIMARY_WINDOWS_M:
            ws_windows = [w for w in windows if w['window_size'] == ws]
            color, alpha = scale_colors[ws]
            for j, w in enumerate(ws_windows):
                if j % max(1, len(ws_windows)//3) == 0:  # show ~3 per scale
                    ax.axvspan(w['start_pos'], w['end_pos'], alpha=alpha, color=color)
        # Custom legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='coral', alpha=0.7, label='25m block energy (z)')]
        for ws in PRIMARY_WINDOWS_M:
            color, alpha = scale_colors[ws]
            legend_elements.append(Patch(facecolor=color, alpha=alpha+0.1, label=f'{ws}m window'))
        ax.legend(handles=legend_elements, loc='upper right')
        ax.set_xlabel('Track Mileage (m)')
        ax.set_ylabel('Signal Energy (g²)')
        ax.set_title(f'Multi-scale Energy Profile — Pass {pass_id}')
        ax.grid(True, axis='y', alpha=0.2)
        fig.tight_layout()
        p2 = PLOTS_DIR / f"{pass_id}_energy_profile_multiscale.png"
        fig.savefig(str(p2), dpi=150)
        plt.close(fig)

        # --- Plot 3: windows_map ---
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(track['lon'], track['lat'], 'k-', linewidth=1.2, alpha=0.5, label='Track centerline')
        sc = ax.scatter(lon_g, lat_g, c=mile_g, cmap='plasma', s=10, alpha=0.6)
        cbar = plt.colorbar(sc, ax=ax, label='Mileage (m)')
        # Window centers by scale
        scale_markers = {250: ('o', 40), 125: ('s', 25), 50: ('^', 15)}
        for ws in PRIMARY_WINDOWS_M:
            ws_w = [w for w in windows if w['window_size'] == ws]
            centers = np.array([w['center_pos'] for w in ws_w])
            # Interpolate lat/lon at center positions
            clat = np.interp(centers, mile_g, lat_g)
            clon = np.interp(centers, mile_g, lon_g)
            marker, size = scale_markers[ws]
            ax.scatter(clon, clat, marker=marker, s=size, alpha=0.5,
                       label=f'{ws}m windows ({len(ws_w)})', edgecolors='black', linewidth=0.3)
        ax.scatter(lon_g[0], lat_g[0], color='green', s=80, marker='o', edgecolors='black',
                   linewidth=1, zorder=5, label='Start')
        ax.scatter(lon_g[-1], lat_g[-1], color='red', s=80, marker='s', edgecolors='black',
                   linewidth=1, zorder=5, label='End')
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        ax.set_title(f'Windows Map — Pass {pass_id}')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        p3 = PLOTS_DIR / f"{pass_id}_windows_map.png"
        fig.savefig(str(p3), dpi=150)
        plt.close(fig)

        # ── Timing ──────────────────────────────────────────────────────────
        elapsed = time.time() - t0
        pass_timings.append(elapsed)
        print(f"  [{pass_idx+1}/{len(queue)}] {pass_id} DONE  time={elapsed:.1f}s  "
              f"windows=[250:{ws_counts.get(250,0)}, 125:{ws_counts.get(125,0)}, 50:{ws_counts.get(50,0)}]")

    except Exception as e:
        elapsed = time.time() - t0
        err_msg = f"{type(e).__name__}: {str(e)[:200]}"
        failed_passes.append({'pass_id': pass_id, 'error': err_msg})
        pass_log.error(f"FAILED: {err_msg}\n{traceback.format_exc()}")
        log.error(f"FAILED {pass_id}: {err_msg}")
        print(f"  [{pass_idx+1}/{len(queue)}] {pass_id} FAILED ({elapsed:.1f}s): {err_msg}")
        all_manifest_rows.append({
            'window_id': f"{pass_id}_FAILED",
            'pass_id': pass_id, 'vehicle_id': 'LRV4306',
            'window_size': 0, 'start_pos': 0, 'end_pos': 0, 'center_pos': 0,
            'n_blocks': 0, 'gps_points_in_window': 0, 'feature_vector_length': 0,
            'notes': f'failed: {err_msg}',
        })
    finally:
        fh.close()
        try: pass_log.removeHandler(fh)
        except: pass

# ── Save master manifest ───────────────────────────────────────────────────────
master_df = pd.DataFrame(all_manifest_rows)
master_df.to_csv(MASTER_MANIFEST_OUT, index=False)
print(f"\nMaster manifest saved: {MASTER_MANIFEST_OUT} ({len(master_df)} rows)")

# ── Summary JSON ───────────────────────────────────────────────────────────────
processed = len(queue) - len(failed_passes) - len(skipped_passes)
timings_arr = np.array(pass_timings) if pass_timings else np.array([0])

summary = {
    "benchmark": "multi_scale_windows",
    "timestamp": datetime.now().isoformat(),
    "parameters": {
        "max_passes": MAX_PASSES,
        "scales_m": PRIMARY_WINDOWS_M,
        "averaging_window_m": AVERAGING_WINDOW_M,
        "sliding_step_m": SLIDING_STEP_M,
        "sampling_rate_hz": FS,
        "min_gps_points": MIN_GPS_POINTS,
        "min_gps_per_window": MIN_GPS_PER_WINDOW,
    },
    "results": {
        "processed_pass_count": processed,
        "skipped_pass_count": len(skipped_passes),
        "failed_passes": [fp['pass_id'] for fp in failed_passes],
        "failed_pass_details": failed_passes,
        "total_windows_generated": {str(k): v for k, v in sorted(scale_counts.items())},
        "avg_windows_per_pass": {str(k): round(v / max(processed, 1), 1) for k, v in sorted(scale_counts.items())},
        "windows_with_low_gps_count": {str(k): v for k, v in sorted(low_gps_counts.items())},
        "avg_time_per_pass_seconds": round(float(np.mean(timings_arr)), 2),
        "std_time_per_pass_seconds": round(float(np.std(timings_arr)), 2),
    },
    "top5_passes_by_windows": sorted(
        [{'pass_id': pid, 'windows_count': sum(1 for r in all_manifest_rows if r['pass_id'] == pid and r['window_size'] > 0)}
         for pid in set(r['pass_id'] for r in all_manifest_rows if r['window_size'] > 0)],
        key=lambda x: x['windows_count'], reverse=True
    )[:5],
    "outputs": {
        "master_manifest": str(MASTER_MANIFEST_OUT),
        "per_pass_dir": str(PER_PASS_OUT),
        "plots_dir": str(PLOTS_DIR),
        "summary_json": str(SUMMARY_JSON),
    }
}

SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(SUMMARY_JSON, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"Summary JSON saved: {SUMMARY_JSON}")

# ── Update README ──────────────────────────────────────────────────────────────
readme_entry = f"""
### Multi-Scale Benchmark ({datetime.now().strftime('%Y-%m-%d %H:%M')})

| Metric | Value |
|--------|-------|
| Passes processed | {processed} |
| Skipped | {len(skipped_passes)} |
| Failed | {len(failed_passes)} |
| Scales | {PRIMARY_WINDOWS_M} |
| Total windows | {sum(scale_counts.values())} |
| Avg time/pass | {summary['results']['avg_time_per_pass_seconds']}s |

**Windows per scale:** {dict(scale_counts)}
**Low-GPS windows:** {dict(low_gps_counts)}

Outputs:
- Master manifest: `data_processed/manifest_windows_benchmark_multiscale.csv`
- Per-pass HDF5: `data_processed/windows_benchmark_multiscale/`
- Plots: `experiments/plots_benchmark_multiscale/`
- Summary: `experiments/reports/data_prep_benchmark_multiscale_summary.json`
"""
if README_PATH.exists():
    existing = README_PATH.read_text(encoding='utf-8')
    README_PATH.write_text(existing + readme_entry, encoding='utf-8')
    print(f"README updated: {README_PATH}")

# ── Final stdout ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("BENCHMARK COMPLETE")
print("="*60)
print(f"Processed: {processed}  |  Skipped: {len(skipped_passes)}  |  Failed: {len(failed_passes)}")
print(f"Total windows: {sum(scale_counts.values())}  |  Breakdown: {dict(scale_counts)}")
print(f"Avg time/pass: {summary['results']['avg_time_per_pass_seconds']}s  |  Std: {summary['results']['std_time_per_pass_seconds']}s")
if failed_passes:
    print(f"FAILED PASSES: {[fp['pass_id'] for fp in failed_passes]}")

print(f"\nMaster manifest preview (first 30):")
print(master_df.head(30).to_csv(index=False))

print(f"\nOutput files:")
print(f"  {MASTER_MANIFEST_OUT}")
print(f"  {SUMMARY_JSON}")
print(f"  {PER_PASS_OUT}/")
print(f"  {PLOTS_DIR}/")
if MASTER_LOG.exists():
    print(f"  {MASTER_LOG}")

log.info(f"BENCHMARK COMPLETE: {processed} processed, {len(skipped_passes)} skipped, {len(failed_passes)} failed")
print("\nDONE.")
