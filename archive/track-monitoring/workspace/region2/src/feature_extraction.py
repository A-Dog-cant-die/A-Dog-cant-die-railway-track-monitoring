"""
Extended Feature Extraction: PSD, DWT, envelope, stats per 25m block.
Aggregates to window-level at 250/125/50m scales.
"""
import sys, os, json, time, traceback, logging, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import h5py
import scipy.io as sio
from scipy.interpolate import interp1d
from scipy.signal import medfilt, welch, hilbert
from scipy.stats import skew, kurtosis
import pywt

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(r"d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region2"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
DATA_MANIFEST = WORKSPACE / "data_processed/data_manifest.csv"
BENCHMARK_MANIFEST = WORKSPACE / "data_processed/manifest_windows_new_benchmark.csv"
PER_PASS_DIR = WORKSPACE / "data_processed/windows_benchmark_multiscale"
OUT_DIR = WORKSPACE / "data_processed/features_new_benchmark"
REPORTS_DIR = WORKSPACE / "experiments/reports"
PLOTS_DIR = WORKSPACE / "experiments/plots_benchmark_multiscale"
LOG_DIR = WORKSPACE / "experiments/logs"

for d in [OUT_DIR/"per_block", OUT_DIR/"windows/250", OUT_DIR/"windows/125", OUT_DIR/"windows/50",
          OUT_DIR/"stats", REPORTS_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
FS = 6400
BLOCK_SIZE_M = 25
SCALES = [250, 125, 50]
SLIDING_STEP_M = 25
MEDFILT_KERNEL = 11
MAX_TRACK_DIST_M = 30.0
R_EARTH = 6371000.0
MIN_SAMPLES_PSD = 512
MIN_SAMPLES_DWT = 256

# PSD
PSD_NPERSEG = 1024
PSD_NOVERLAP = 512
PSD_NFFT = 2048
PSD_BANDS = [(0, 50), (50, 200), (200, 1000)]
PSD_BAND_NAMES = ['0-50Hz', '50-200Hz', '200-1000Hz']

# DWT
DWT_WAVELET = 'db4'
DWT_LEVEL = 3

# ── Helpers ────────────────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    alt = 'save_var' if is_gps else 'save_var_gps'
    try:
        mat = sio.loadmat(str(fp))
        d = mat.get(key);
        if d is None: d = mat.get(alt)
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key);
            if d is None: d = f.get(alt)
            return d[:]

def load_track():
    gt = pd.read_csv(GT_DIR/"region2_inbound.csv", header=None)
    return {'mileage': gt[0].values, 'lat': gt[1].values, 'lon': gt[2].values}

def gps_to_mileage(lat_arr, lon_arr, track):
    n = len(lat_arr); m = np.zeros(n); sw = 200; li = 0
    for i in range(n):
        if i == 0:
            d = haversine(lat_arr[i], lon_arr[i], track['lat'], track['lon']); li = int(np.argmin(d))
        else:
            lo = max(0, li-sw); hi = min(len(track['mileage']), li+sw)
            d = haversine(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            li = lo + int(np.argmin(d))
        m[i] = track['mileage'][li]
    return m

def compute_block_features(raw_segment, fs=FS):
    """Compute all features for a single 25m block of raw acceleration data."""
    n = len(raw_segment)
    feats = {}
    feats['n_samples'] = n
    feats['low_samples'] = n < MIN_SAMPLES_PSD

    # Remove mean
    x = raw_segment - np.mean(raw_segment)

    # ── Statistical features ──
    feats['mean'] = float(np.mean(raw_segment))
    feats['std'] = float(np.std(x))
    feats['rms'] = float(np.sqrt(np.mean(x**2)))
    feats['peak'] = float(np.max(np.abs(x)))
    feats['peak_to_peak'] = float(np.max(x) - np.min(x))
    feats['energy'] = float(np.mean(x**2))
    feats['skewness'] = float(skew(x)) if n > 8 else 0.0
    feats['kurtosis'] = float(kurtosis(x)) if n > 8 else 0.0
    feats['zero_crossing_rate'] = float(np.sum(np.diff(np.signbit(x))) / n) if n > 1 else 0.0
    feats['crest_factor'] = float(np.max(np.abs(x)) / (feats['rms'] + 1e-10))

    # ── PSD band energies ──
    if n >= MIN_SAMPLES_PSD:
        f_psd, psd = welch(x, fs=fs, nperseg=min(PSD_NPERSEG, n//2),
                           noverlap=min(PSD_NOVERLAP, n//4),
                           nfft=min(PSD_NFFT, n))
        for (flo, fhi), bname in zip(PSD_BANDS, PSD_BAND_NAMES):
            mask = (f_psd >= flo) & (f_psd < fhi)
            band_e = np.trapz(psd[mask], f_psd[mask]) if mask.sum() > 0 else 0.0
            feats[f'psd_{bname}'] = float(np.log1p(band_e))
        feats['psd_total'] = float(np.log1p(np.trapz(psd, f_psd)))
    else:
        for bname in PSD_BAND_NAMES:
            feats[f'psd_{bname}'] = 0.0
        feats['psd_total'] = 0.0

    # ── DWT detail energies ──
    if n >= MIN_SAMPLES_DWT:
        try:
            coeffs = pywt.wavedec(x, DWT_WAVELET, level=DWT_LEVEL)
            for lvl in range(1, DWT_LEVEL+1):
                cd = coeffs[lvl] if lvl <= len(coeffs)-1 else np.array([0])
                feats[f'dwt_level{lvl}_energy'] = float(np.log1p(np.sum(cd**2)))
            ca = coeffs[0]
            feats['dwt_approx_energy'] = float(np.log1p(np.sum(ca**2)))
        except Exception:
            for lvl in range(1, DWT_LEVEL+1):
                feats[f'dwt_level{lvl}_energy'] = 0.0
            feats['dwt_approx_energy'] = 0.0
    else:
        for lvl in range(1, DWT_LEVEL+1):
            feats[f'dwt_level{lvl}_energy'] = 0.0
        feats['dwt_approx_energy'] = 0.0

    # ── Envelope ──
    if n >= MIN_SAMPLES_PSD:
        analytic = hilbert(x)
        envelope = np.abs(analytic)
        feats['envelope_rms'] = float(np.sqrt(np.mean(envelope**2)))
        feats['envelope_peak'] = float(np.max(envelope))
    else:
        feats['envelope_rms'] = 0.0
        feats['envelope_peak'] = 0.0

    return feats

# ── Feature name order (for consistent vector layout) ──────────────────────────
STAT_FEATURES = ['mean', 'std', 'rms', 'peak', 'peak_to_peak', 'energy',
                 'skewness', 'kurtosis', 'zero_crossing_rate', 'crest_factor']
PSD_FEATURES = ['psd_0-50Hz', 'psd_50-200Hz', 'psd_200-1000Hz', 'psd_total']
DWT_FEATURES = ['dwt_level1_energy', 'dwt_level2_energy', 'dwt_level3_energy', 'dwt_approx_energy']
ENV_FEATURES = ['envelope_rms', 'envelope_peak']
AXES = ['x', 'y', 'z']
SENSOR_TO_AXIS = {1: 'x', 2: 'y', 3: 'z'}

def feature_vector_per_axis():
    return STAT_FEATURES + PSD_FEATURES + DWT_FEATURES + ENV_FEATURES

FEATURE_NAMES = feature_vector_per_axis()  # per-axis features
N_FEATURES_PER_AXIS = len(FEATURE_NAMES)

# ── Main pipeline ──────────────────────────────────────────────────────────────
print("="*60)
print("EXTENDED FEATURE EXTRACTION: PSD + DWT + Envelope + Stats")
print("="*60)

track = load_track()
manifest = pd.read_csv(DATA_MANIFEST)
benchmark = pd.read_csv(BENCHMARK_MANIFEST)
pass_ids = sorted(benchmark['pass_id'].unique())
print(f"Passes to process: {len(pass_ids)}")
print(f"Features per axis: {N_FEATURES_PER_AXIS}")
print(f"Total feature dim (tri-axial concat): {N_FEATURES_PER_AXIS * 3}")

accel_df = manifest[(manifest['file_type']=='accelerometer') & (manifest['group']==1)]
gps_df = manifest[(manifest['file_type']=='gps') & (manifest['gps_present']==True)]

per_pass_stats = {}
master_log = LOG_DIR / "feature_extraction_errors.log"
log = logging.getLogger("feat_extract")
log.setLevel(logging.WARNING)
fh = logging.FileHandler(str(master_log), encoding='utf-8')
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(fh)

all_block_rows = []
all_window_rows = {scale: [] for scale in SCALES}
total_time = 0
n_failed = 0

for pass_idx, pass_id in enumerate(pass_ids):
    t0 = time.time()
    try:
        # ── Load GPS ────────────────────────────────────────────────────────
        gps_row = gps_df[gps_df['pass_id']==pass_id]
        if len(gps_row)==0: raise FileNotFoundError("No GPS")
        gps_row = gps_row.iloc[0]
        gps_data = load_mat(GPS_DIR/gps_row['filename'], is_gps=True)
        lon = gps_data[:,0].astype(np.float64); lat = gps_data[:,1].astype(np.float64)
        ts_d = gps_data[:,4].astype(np.float64)

        # ── GPS clean ────────────────────────────────────────────────────────
        v = ~(np.isnan(lat)|np.isnan(lon)|np.isnan(ts_d))
        lat, lon, ts_d = lat[v], lon[v], ts_d[v]
        _, u = np.unique(np.column_stack([lat,lon,ts_d]), axis=0, return_index=True)
        u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
        if len(lat) > 1:
            ds = np.zeros(len(lat))
            for i in range(1,len(lat)): ds[i] = haversine(lat[i-1],lon[i-1],lat[i],lon[i])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
                segs = []; st = 0
                for j in jumps:
                    if j-st >= 10: segs.append((st,j)); st = j
                if len(lat)-st >= 10: segs.append((st, len(lat)))
                if segs:
                    best = max(segs, key=lambda s: s[1]-s[0])
                    lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]

        # Chainage
        hav = np.zeros(len(lat))
        for i in range(1,len(lat)): hav[i] = hav[i-1] + haversine(lat[i-1],lon[i-1],lat[i],lon[i])
        if len(hav) >= MEDFILT_KERNEL: hav = medfilt(hav, MEDFILT_KERNEL)
        inc = np.diff(hav) > 0
        if not np.all(inc):
            lg = int(np.argmin(inc))+1 if not inc[0] else len(hav)
            lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

        # Track projection
        mile = gps_to_mileage(lat, lon, track)
        d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                        np.interp(mile, track['mileage'], track['lon']))
        good = d2t < MAX_TRACK_DIST_M
        if good.sum() < 10: raise ValueError("GPS too far from track")
        lat_g, lon_g = lat[good], lon[good]
        ts_g, mile_g = ts_d[good], mile[good]

        # Grid
        gs = int(np.floor(mile_g.min())); ge = int(np.ceil(mile_g.max()))
        grid = np.arange(gs, ge+1, 1, dtype=np.float64)
        n_blocks = len(grid) // BLOCK_SIZE_M

        # ── Load 3-axis accel ────────────────────────────────────────────────
        axis_raw = {}
        for s in [1,2,3]:
            s_row = accel_df[(accel_df['pass_id']==pass_id)&(accel_df['sensor']==s)]
            if len(s_row)==0: raise FileNotFoundError(f"No accel sensor {s}")
            fp = ACCEL_DIR / s_row.iloc[0]['filename']
            axis_raw[s] = load_mat(fp, is_gps=False).flatten().astype(np.float64)

        min_len = min(len(v) for v in axis_raw.values())
        t_sec = (ts_g - ts_g[0])*86400.0; t_norm = t_sec/(t_sec[-1]+1e-10)
        vib_idx = (t_norm*(min_len-1)).astype(np.int64)
        vib_idx = np.clip(vib_idx, 0, min_len-1)

        _, um = np.unique(mile_g, return_index=True)
        m_u = mile_g[um]; v_u = vib_idx[um]

        if len(m_u) < 4: raise ValueError("Too few unique mileages")

        # Interpolate accel for each axis to 1m grid
        accel_grid = {}
        for s in [1,2,3]:
            v_data = axis_raw[s]
            vi = interp1d(m_u, v_u, kind='linear', bounds_error=False, fill_value='extrapolate')
            vag = vi(grid); vag = np.clip(vag, 0, len(v_data)-1).astype(int)
            ag = np.zeros(len(grid))
            for i, idx in enumerate(vag):
                lo = max(0, idx-2); hi = min(len(v_data), idx+3)
                ag[i] = np.mean(v_data[lo:hi])
            accel_grid[s] = ag

        # ── Per-block feature extraction ──────────────────────────────────────
        block_feats = []
        block_positions = []
        for b in range(n_blocks):
            lo = b*BLOCK_SIZE_M; hi = lo+BLOCK_SIZE_M
            mid = grid[lo] + BLOCK_SIZE_M/2
            block_positions.append(mid)

            blk = {'block_idx': b, 'pass_id': pass_id, 'position_m': float(mid),
                   'start_pos': float(grid[lo]), 'end_pos': float(grid[min(hi, len(grid)-1)])}

            for s in [1,2,3]:
                seg = accel_grid[s][lo:hi]
                seg_clean = seg[~np.isnan(seg)]

                if len(seg_clean) > 4:
                    # Need raw samples from the original data for PSD/DWT
                    # Get vib indices at grid start/end and extract raw segment
                    idx_start = int(vag[lo]); idx_end = int(vag[min(hi-1, len(grid)-1)])
                    idx_start, idx_end = min(idx_start, idx_end), max(idx_start, idx_end)
                    raw_seg = axis_raw[s][idx_start:idx_end+1]
                    if len(raw_seg) >= BLOCK_SIZE_M * (FS/5):  # at least ~1/5 expected samples
                        raw_seg = raw_seg[:min(len(raw_seg), BLOCK_SIZE_M*FS//2)]  # cap
                else:
                    raw_seg = np.array([])

                ax = SENSOR_TO_AXIS[s]
                if len(raw_seg) >= 32:
                    feats = compute_block_features(raw_seg, FS)
                else:
                    feats = compute_block_features(np.zeros(100), FS)
                    feats['low_samples'] = True
                    for k in feats: feats[k] = 0.0 if isinstance(feats[k], float) else feats[k]

                for fname, fval in feats.items():
                    blk[f'{ax}_{fname}'] = fval

            block_feats.append(blk)

        # Save per-block
        block_df = pd.DataFrame(block_feats)
        block_df.to_parquet(OUT_DIR/"per_block"/f"{pass_id}_blocks.parquet", index=False)

        # ── Window aggregation ────────────────────────────────────────────────
        for scale in SCALES:
            n_blk_per_win = scale // BLOCK_SIZE_M
            step_blk = SLIDING_STEP_M // BLOCK_SIZE_M
            for w_start in range(0, n_blocks - n_blk_per_win + 1, step_blk):
                w_end = w_start + n_blk_per_win
                win_feats = block_feats[w_start:w_end]

                wrow = {
                    'window_id': f"{pass_id}_feat_{scale:04d}_{w_start:04d}",
                    'pass_id': pass_id, 'window_size': scale,
                    'start_pos': win_feats[0]['start_pos'],
                    'end_pos': win_feats[-1]['end_pos'],
                    'center_pos': float((win_feats[0]['position_m'] + win_feats[-1]['position_m'])/2),
                    'n_blocks': n_blk_per_win,
                    'low_samples': any(bf.get('x_low_samples',False) or bf.get('y_low_samples',False) or bf.get('z_low_samples',False) for bf in win_feats),
                }

                # Sequence concat: [x_features..., y_features..., z_features...] per block
                seq_parts = []
                for bf in win_feats:
                    for ax in ['x','y','z']:
                        for fn in FEATURE_NAMES:
                            seq_parts.append(float(bf.get(f'{ax}_{fn}', 0.0)))
                wrow['feature_vector_seq'] = np.array(seq_parts, dtype=np.float32)
                wrow['feature_vector_dim'] = len(seq_parts)

                # Summary: mean, std, max, median per feature across blocks
                summary_parts = []
                for fn in FEATURE_NAMES:
                    for ax in ['x','y','z']:
                        vals = [float(bf.get(f'{ax}_{fn}', 0.0)) for bf in win_feats]
                        summary_parts.extend([np.mean(vals), np.std(vals), np.max(vals), np.median(vals)])
                wrow['feature_vector_summary'] = np.array(summary_parts, dtype=np.float32)
                wrow['summary_dim'] = len(summary_parts)

                all_window_rows[scale].append(wrow)

        elapsed = time.time()-t0; total_time += elapsed
        print(f"  [{pass_idx+1}/{len(pass_ids)}] {pass_id} DONE  time={elapsed:.1f}s  blocks={n_blocks}  "
              f"windows=[250:{sum(1 for w in all_window_rows[250] if w['pass_id']==pass_id)}, "
              f"125:{sum(1 for w in all_window_rows[125] if w['pass_id']==pass_id)}, "
              f"50:{sum(1 for w in all_window_rows[50] if w['pass_id']==pass_id)}]")

        # Per-pass stats
        pp = {}
        for fn in FEATURE_NAMES:
            vals = [bf.get(f'x_{fn}',0) for bf in block_feats] + \
                   [bf.get(f'y_{fn}',0) for bf in block_feats] + \
                   [bf.get(f'z_{fn}',0) for bf in block_feats]
            pp[f'{fn}_mean'] = float(np.mean(vals)); pp[f'{fn}_std'] = float(np.std(vals))
        per_pass_stats[pass_id] = pp

    except Exception as e:
        n_failed += 1
        elapsed = time.time()-t0
        log.error(f"FAILED {pass_id}: {type(e).__name__}: {str(e)[:200]}\n{traceback.format_exc()}")
        print(f"  [{pass_idx+1}/{len(pass_ids)}] {pass_id} FAILED ({elapsed:.1f}s): {type(e).__name__}: {str(e)[:100]}")

# ── Save window-level parquets ─────────────────────────────────────────────────
window_counts = {}
for scale in SCALES:
    rows = all_window_rows[scale]
    df = pd.DataFrame([{k:v for k,v in r.items() if k not in ('feature_vector_seq','feature_vector_summary')}
                       for r in rows])
    # Save feature vectors separately as numpy
    seq_arr = np.stack([r['feature_vector_seq'] for r in rows])
    summ_arr = np.stack([r['feature_vector_summary'] for r in rows])
    np.savez_compressed(OUT_DIR/f"windows/{scale}/feature_vectors_seq.npz", vectors=seq_arr)
    np.savez_compressed(OUT_DIR/f"windows/{scale}/feature_vectors_summary.npz", vectors=summ_arr)
    df.to_parquet(OUT_DIR/f"windows/{scale}/features_windows_{scale}.parquet", index=False)
    window_counts[scale] = len(df)
    print(f"\nScale {scale}m: {len(df)} windows saved to {OUT_DIR}/windows/{scale}/")

# ── Per-pass stats ─────────────────────────────────────────────────────────────
with open(OUT_DIR/"stats/per_pass_feature_stats.json", 'w') as f:
    json.dump(per_pass_stats, f, indent=2, default=str)

# ── Summary ────────────────────────────────────────────────────────────────────
low_sample_counts = {}
for scale in SCALES:
    df = pd.read_parquet(OUT_DIR/f"windows/{scale}/features_windows_{scale}.parquet")
    low_sample_counts[scale] = int(df['low_samples'].sum())

summary = {
    'timestamp': datetime.now().isoformat(),
    'parameters': {
        'fs_hz': FS, 'block_size_m': BLOCK_SIZE_M, 'scales': SCALES,
        'psd': {'nperseg': PSD_NPERSEG, 'bands': [[f,s] for f,s in PSD_BANDS]},
        'dwt': {'wavelet': DWT_WAVELET, 'level': DWT_LEVEL},
        'features_per_axis': FEATURE_NAMES,
        'n_features_per_axis': N_FEATURES_PER_AXIS,
        'total_features_seq': N_FEATURES_PER_AXIS * 3 * (max(SCALES)//BLOCK_SIZE_M),
        'total_features_summary': N_FEATURES_PER_AXIS * 3 * 4,  # mean/std/max/median
        'min_samples_psd': MIN_SAMPLES_PSD,
    },
    'results': {
        'passes_processed': len(pass_ids) - n_failed,
        'passes_failed': n_failed,
        'total_time_s': round(total_time, 1),
        'avg_time_per_pass_s': round(total_time/max(1,len(pass_ids)-n_failed), 1),
        'windows_per_scale': {str(k): v for k,v in window_counts.items()},
        'windows_with_low_samples': {str(k): v for k,v in low_sample_counts.items()},
        'total_windows': sum(window_counts.values()),
    },
    'output_paths': {
        'per_block': str(OUT_DIR/"per_block"),
        'windows_250': str(OUT_DIR/"windows/250"),
        'windows_125': str(OUT_DIR/"windows/125"),
        'windows_50': str(OUT_DIR/"windows/50"),
        'stats': str(OUT_DIR/"stats/per_pass_feature_stats.json"),
        'summary': str(REPORTS_DIR/"feature_extraction_summary_new_benchmark.json"),
    }
}

with open(REPORTS_DIR/"feature_extraction_summary_new_benchmark.json", 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

print(f"\n{'='*60}")
print(f"FEATURE EXTRACTION COMPLETE")
print(f"Processed: {len(pass_ids)-n_failed}/{len(pass_ids)} | Failed: {n_failed}")
print(f"Total time: {total_time:.1f}s | Avg: {total_time/max(1,len(pass_ids)-n_failed):.1f}s/pass")
print(f"Windows: {sum(window_counts.values())} (250m:{window_counts.get(250,0)}, 125m:{window_counts.get(125,0)}, 50m:{window_counts.get(50,0)})")
print(f"Low-sample windows: {low_sample_counts}")
print(f"Summary saved: {REPORTS_DIR}/feature_extraction_summary_new_benchmark.json")
print("\nDONE.")
