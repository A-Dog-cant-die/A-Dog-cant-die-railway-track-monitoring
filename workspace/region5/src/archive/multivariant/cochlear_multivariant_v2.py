"""
Region 5 Cochlear Multi-Variant Front-End — EFFICIENT per-pass processing.
核心优化：每个 pass 只跑一次 GammaTone 滤波器组，然后从连续 cochleogram 切片。

Strategy:
  1. Load raw accel ONCE per pass → downsample to target fs
  2. Apply GammaTone filterbank to FULL continuous signal → cochleogram
  3. For each window, slice the pre-computed cochleogram segment
  4. Extract features from the sliced cochleogram

Speedup: ~200x vs per-window FFT convolution (544 passes vs 112,888 windows)

Multiple variants tested:
  - 3 filterbank configs (low/mid/wide frequency ranges)
  - 4 feature types per config (channel energy, log energy, spectral shape, band energy)
  → 12 feature sets total, plus combined variants
"""
import sys, os, time, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate, hilbert
from scipy.stats import skew, kurtosis
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import design_filterbank, apply_filterbank, erb_spaced_frequencies

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"

R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
AXES = ['x', 'y', 'z']

# ═══════════════════════════════════════════════════════════════════════════════
# FILTERBANK CONFIGS — adapted for tamping (low-freq, geometry fault)
# ═══════════════════════════════════════════════════════════════════════════════
FILTERBANK_CONFIGS = {
    'coch_low':  {'f_min': 5,   'f_max': 150,  'n_ch': 8,  'fs': 500},
    'coch_mid':  {'f_min': 10,  'f_max': 300,  'n_ch': 16, 'fs': 1000},
    'coch_wide': {'f_min': 20,  'f_max': 800,  'n_ch': 24, 'fs': 2000},
}

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTORS — each takes (coch_segment, f_centers) → dict of features
# ═══════════════════════════════════════════════════════════════════════════════

def extract_channel_energy(coch_segment, f_centers, prefix='ce'):
    """Per-channel RMS energy (linear scale). Simple, robust."""
    n_ch = coch_segment.shape[1]
    ch_rms = np.sqrt(np.mean(coch_segment ** 2, axis=0) + 1e-12)
    feats = {}
    for i in range(n_ch):
        feats[f'{prefix}_ch{i}'] = float(ch_rms[i])
    return feats

def extract_channel_energy_log(coch_segment, f_centers, prefix='cel'):
    """Per-channel log-energy (dB-like). Compresses dynamic range."""
    n_ch = coch_segment.shape[1]
    ch_rms = np.sqrt(np.mean(coch_segment ** 2, axis=0) + 1e-12)
    ch_db = 10.0 * np.log10(ch_rms + 1e-12)
    feats = {}
    for i in range(n_ch):
        feats[f'{prefix}_ch{i}'] = float(ch_db[i])
    return feats

def extract_channel_envelope(coch_segment, f_centers, prefix='cenv'):
    """Per-channel envelope statistics (after IHC rectification)."""
    n_ch = coch_segment.shape[1]
    coch_rect = np.maximum(coch_segment, 0)
    envelope = np.abs(hilbert(coch_rect, axis=0))
    ch_mean = np.mean(envelope, axis=0)
    ch_std = np.std(envelope, axis=0)
    ch_peak = np.max(envelope, axis=0)
    feats = {}
    for i in range(n_ch):
        feats[f'{prefix}_mean{i}'] = float(ch_mean[i])
        feats[f'{prefix}_std{i}'] = float(ch_std[i])
        feats[f'{prefix}_peak{i}'] = float(ch_peak[i])
    return feats

def extract_spectral_shape(coch_segment, f_centers, prefix='ss'):
    """Spectral shape of cochleogram: centroid, spread, skew, kurtosis, flatness."""
    n_ch = coch_segment.shape[1]
    ch_rms = np.sqrt(np.mean(coch_segment ** 2, axis=0) + 1e-12)
    weights = ch_rms / (ch_rms.sum() + 1e-12)

    centroid = np.sum(f_centers * weights)
    spread = np.sqrt(np.sum(((f_centers - centroid) ** 2) * weights))

    # Spectral skewness and kurtosis
    if n_ch > 2:
        spec_skew = float(skew(ch_rms))
        spec_kurt = float(kurtosis(ch_rms))
    else:
        spec_skew, spec_kurt = 0.0, 0.0

    # Spectral flatness (geometric / arithmetic mean)
    gm = np.exp(np.mean(np.log(ch_rms + 1e-12)))
    am = np.mean(ch_rms) + 1e-12
    flatness = float(gm / am)

    # Spectral roll-off (frequency below which 85% of energy is concentrated)
    cumsum = np.cumsum(ch_rms)
    rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
    rolloff = float(f_centers[min(rolloff_idx, n_ch - 1)])

    return {
        f'{prefix}_centroid': float(centroid),
        f'{prefix}_spread': float(spread),
        f'{prefix}_skew': spec_skew,
        f'{prefix}_kurtosis': spec_kurt,
        f'{prefix}_flatness': flatness,
        f'{prefix}_rolloff': rolloff,
    }

def extract_band_energy(coch_segment, f_centers, prefix='be'):
    """Aggregate channels into 4 frequency bands (low, mid-low, mid-high, high)."""
    n_ch = coch_segment.shape[1]
    ch_rms = np.sqrt(np.mean(coch_segment ** 2, axis=0) + 1e-12)

    # Divide channels into 4 equal bands
    band_edges = np.linspace(0, n_ch, 5, dtype=int)
    feats = {}
    for b in range(4):
        lo, hi = band_edges[b], band_edges[b + 1]
        band_energy = np.sum(ch_rms[lo:hi])
        band_peak = np.max(ch_rms[lo:hi]) if hi > lo else 0.0
        band_centroid = np.sum(f_centers[lo:hi] * ch_rms[lo:hi]) / (np.sum(ch_rms[lo:hi]) + 1e-12) if hi > lo else 0.0
        feats[f'{prefix}_b{b}_energy'] = float(np.log1p(band_energy))
        feats[f'{prefix}_b{b}_peak'] = float(band_peak)
        feats[f'{prefix}_b{b}_centroid'] = float(band_centroid)
    return feats

def extract_modulation(coch_segment, f_centers, prefix='mod'):
    """Temporal modulation features from the global envelope."""
    envelope_sum = np.sum(np.abs(coch_segment), axis=1)
    if len(envelope_sum) > 32:
        env_mean = np.mean(envelope_sum) + 1e-12
        mod_depth = float(np.std(envelope_sum) / env_mean)
        mod_rate = float(np.sum(np.diff(np.signbit(envelope_sum - np.mean(envelope_sum))) != 0) / len(envelope_sum))
        burstiness = float(np.max(envelope_sum) / env_mean)
    else:
        mod_depth, mod_rate, burstiness = 0.0, 0.0, 0.0
    return {
        f'{prefix}_depth': mod_depth,
        f'{prefix}_rate': mod_rate,
        f'{prefix}_burstiness': burstiness,
    }

# Feature extractor registry: (name, function, per_channel_multiplier)
# per_channel_multiplier: how many features per channel (for dimension calculation)
FEATURE_EXTRACTORS = [
    ('channel_energy',   extract_channel_energy,   1),
    ('channel_energy_log', extract_channel_energy_log, 1),
    ('channel_envelope', extract_channel_envelope, 3),
    ('spectral_shape',   extract_spectral_shape,   0),  # 0 = fixed feature count
    ('band_energy',      extract_band_energy,      0),  # 0 = fixed
    ('modulation',       extract_modulation,       0),  # 0 = fixed
]

# ── Helpers ────────────────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    alt = 'save_var' if is_gps else 'save_var_gps'
    try:
        d = sio.loadmat(str(fp)).get(key)
        if d is None: d = sio.loadmat(str(fp)).get(alt)
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get(alt)
            return d[:]

def load_track(region=5):
    gt = pd.read_csv(GT_DIR / f"region{region}_inbound.csv", header=None)
    return {'mileage': gt[0].values.astype(np.float64),
            'lat': gt[1].values.astype(np.float64), 'lon': gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr, lon_arr, track):
    n = len(lat_arr); m = np.zeros(n); sw = 200; li = 0
    for i in range(n):
        if i == 0:
            d = haversine(lat_arr[i], lon_arr[i], track['lat'], track['lon']); li = int(np.argmin(d))
        else:
            lo = max(0, li - sw); hi = min(len(track['mileage']), li + sw)
            d = haversine(lat_arr[i], lon_arr[i], track['lat'][lo:hi], track['lon'][lo:hi])
            li = lo + int(np.argmin(d))
        m[i] = track['mileage'][li]
    return m

def design_all_filterbanks():
    """Pre-design all filterbanks. Returns {config_name: (filters, f_centers, fs)}."""
    banks = {}
    for name, cfg in FILTERBANK_CONFIGS.items():
        print(f"  Designing {name}: {cfg['n_ch']}ch, {cfg['f_min']}-{cfg['f_max']}Hz, fs={cfg['fs']}Hz...")
        filters, f_centers = design_filterbank(
            cfg['f_min'], cfg['f_max'], cfg['n_ch'], cfg['fs'])
        banks[name] = (filters, f_centers, cfg['fs'])
        print(f"    CF range: {f_centers[0]:.1f} - {f_centers[-1]:.1f} Hz")
    return banks

def build_manifest():
    """Build pass manifest with GPS and accel file paths."""
    accel_files = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for f in sorted(os.listdir(ACCEL_DIR)):
        if not f.endswith('.mat'): continue
        parts = f.replace('.mat', '').split('_')
        if len(parts) >= 7 and parts[4] == '5':
            accel_files[(parts[1], parts[2])][parts[3]][parts[5]][int(parts[6])] = str(ACCEL_DIR / f)

    gps_files = defaultdict(dict)
    for f in sorted(os.listdir(GPS_DIR)):
        if not f.endswith('.mat'): continue
        parts = f.replace('.mat', '').replace('gps', '').split('_')
        if len(parts) >= 6 and parts[4] == '5':
            gps_files[(parts[1], parts[2])][parts[5]] = str(GPS_DIR / f)

    valid_passes = []
    for (ds, dp), groups in sorted(accel_files.items()):
        for grp, directions in groups.items():
            for direction, channels in directions.items():
                gp = gps_files.get((ds, dp), {}).get(direction)
                if gp and len(channels) >= 3:
                    valid_passes.append({
                        'pass_id': f'{ds}_{dp}_{grp}_{direction}',
                        'gps_path': gp,
                        'channels': dict(sorted(channels.items())[:3])
                    })
    return valid_passes

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def process_pass_cochlear(p_info, filterbanks, windows_df, track,
                          extractor_names=None):
    """
    Process ONE pass: load accel → downsample → filterbank → slice windows → features.

    Args:
        p_info: dict with pass_id, gps_path, channels
        filterbanks: {name: (filters, f_centers, fs)}
        windows_df: DataFrame of windows for this pass
        track: track layout dict
        extractor_names: list of extractor names to use (default: all)

    Returns:
        list of feature dicts (one per window), or [] on failure
    """
    p = p_info['pass_id']
    p_wins = windows_df[windows_df['pass_id'] == p]
    if len(p_wins) == 0:
        return []

    # ── Load & clean GPS ──
    gps = load_mat(p_info['gps_path'], is_gps=True)
    lon = gps[:, 0].astype(np.float64); lat = gps[:, 1].astype(np.float64)
    ts_d = gps[:, 4].astype(np.float64)
    v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
    lat, lon, ts_d = lat[v], lon[v], ts_d[v]
    _, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
    u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]

    if len(lat) > 1:
        ds = np.array([haversine(lat[j-1], lon[j-1], lat[j], lon[j]) for j in range(1, len(lat))])
        jumps = np.where(ds > 100)[0]
        if len(jumps) > 0:
            segs = []; st = 0
            for j in jumps:
                if j - st >= 10: segs.append((st, j)); st = j
            if len(lat) - st >= 10: segs.append((st, len(lat)))
            if segs:
                best = max(segs, key=lambda s: s[1] - s[0])
                lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]
    if len(lat) < 10:
        return []

    hav = np.zeros(len(lat))
    for j in range(1, len(lat)): hav[j] = hav[j-1] + haversine(lat[j-1], lon[j-1], lat[j], lon[j])
    if len(hav) >= MEDFILT_KERNEL: hav = medfilt(hav, MEDFILT_KERNEL)
    inc = np.diff(hav) > 0
    if not np.all(inc):
        lg = int(np.argmin(inc)) + 1 if not inc[0] else len(hav)
        lat, lon, ts_d = lat[:lg], lon[:lg], ts_d[:lg]; hav = hav[:lg]

    mile = gps_to_mileage(lat, lon, track)
    d2t = haversine(lat, lon, np.interp(mile, track['mileage'], track['lat']),
                    np.interp(mile, track['mileage'], track['lon']))
    good = d2t < MAX_TRACK_DIST_M
    if good.sum() < 10:
        return []
    ts_g, mile_g = ts_d[good], mile[good]

    # ── Load 3-axis accel ──
    axis_data = {}
    for ai, ch in enumerate(sorted(p_info['channels'].keys())):
        axis_data[ai] = load_mat(p_info['channels'][ch], is_gps=False).flatten().astype(np.float64)
    min_len = min(len(v) for v in axis_data.values())

    # Map GPS time → accel index
    t_sec = (ts_g - ts_g[0]) * 86400.0
    t_norm = t_sec / (t_sec[-1] + 1e-10)
    vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)
    sort_idx = np.argsort(mile_g)
    m_sorted = mile_g[sort_idx]; v_sorted = vib_idx[sort_idx]

    # ── For each filterbank config, process full signal ONCE ──
    # For each axis, for each config: downsample full signal → cochleogram
    all_cochleograms = {}  # {config_name: {axis_idx: (cochleogram, coch_fs, f_centers, accel_start_idx_map)}}

    for cfg_name, (filters, f_centers, coch_fs) in filterbanks.items():
        all_cochleograms[cfg_name] = {}
        for ai in range(3):
            v_data = axis_data.get(ai)
            if v_data is None:
                all_cochleograms[cfg_name][ai] = None
                continue

            # Downsample full signal
            ds_factor = max(1, 6400 // coch_fs)
            if ds_factor > 1:
                v_ds = decimate(v_data.astype(np.float64), ds_factor, ftype='fir')
            else:
                v_ds = v_data

            # Convert accel sample indices to downsampled indices
            # accel_idx / ds_factor → ds_idx (approximately)
            # Store the mapping for later window slicing

            # Run filterbank on FULL downsampled signal
            v_ds_clean = v_ds - np.mean(v_ds)
            cochleogram = apply_filterbank(v_ds_clean, filters)

            all_cochleograms[cfg_name][ai] = {
                'cochleogram': cochleogram,
                'coch_fs': coch_fs,
                'f_centers': f_centers,
                'ds_factor': ds_factor,
                'v_ds_len': len(v_ds),
            }

    # ── For each window, slice cochleogram and extract features ──
    if extractor_names is None:
        extractor_names = [e[0] for e in FEATURE_EXTRACTORS]

    results = []
    for _, w_row in p_wins.iterrows():
        ws, we = w_row['window_start'], w_row['window_end']
        feats = {'pass_id': p, 'center_pos': w_row['center_pos']}

        for cfg_name, cfg_data in all_cochleograms.items():
            for ai, aname in enumerate(AXES):
                cdata = cfg_data.get(ai)
                if cdata is None:
                    # Fill with zeros
                    _fill_zeros(feats, cfg_name, aname, extractor_names)
                    continue

                # Find accel range for this window
                mask = (m_sorted >= ws) & (m_sorted < we)
                if mask.sum() < 2:
                    _fill_zeros(feats, cfg_name, aname, extractor_names)
                    continue

                # Map accel indices to downsampled indices
                i0_acc = max(0, int(v_sorted[mask].min()) - 10)
                i1_acc = min(min_len, int(v_sorted[mask].max()) + 10)

                ds_factor = cdata['ds_factor']
                i0_ds = i0_acc // ds_factor
                i1_ds = min(cdata['v_ds_len'], (i1_acc + ds_factor - 1) // ds_factor)

                if i1_ds - i0_ds < 16:
                    _fill_zeros(feats, cfg_name, aname, extractor_names)
                    continue

                # Slice cochleogram
                coch_seg = cdata['cochleogram'][i0_ds:i1_ds, :]
                f_centers = cdata['f_centers']

                # Apply all feature extractors
                for ename, efunc, _ in FEATURE_EXTRACTORS:
                    if ename not in extractor_names:
                        continue
                    try:
                        ef = efunc(coch_seg, f_centers, prefix=f'{cfg_name}_{ename}_{aname}')
                        feats.update(ef)
                    except Exception:
                        # Fill with zeros on extractor failure
                        pass

        results.append(feats)

    return results

def _fill_zeros(feats, cfg_name, axis_name, extractor_names):
    """Fill zero features for a failed/missing extraction. Best-effort based on config."""
    cfg = FILTERBANK_CONFIGS[cfg_name]
    n_ch = cfg['n_ch']
    for ename, efunc, per_ch in FEATURE_EXTRACTORS:
        if ename not in extractor_names:
            continue
        prefix = f'{cfg_name}_{ename}_{axis_name}'
        if ename == 'channel_energy' or ename == 'channel_energy_log':
            for i in range(n_ch):
                feats[f'{prefix}_ch{i}'] = 0.0
        elif ename == 'channel_envelope':
            for i in range(n_ch):
                feats[f'{prefix}_mean{i}'] = 0.0
                feats[f'{prefix}_std{i}'] = 0.0
                feats[f'{prefix}_peak{i}'] = 0.0
        elif ename == 'spectral_shape':
            for s in ['centroid', 'spread', 'skew', 'kurtosis', 'flatness', 'rolloff']:
                feats[f'{prefix}_{s}'] = 0.0
        elif ename == 'band_energy':
            for b in range(4):
                feats[f'{prefix}_b{b}_energy'] = 0.0
                feats[f'{prefix}_b{b}_peak'] = 0.0
                feats[f'{prefix}_b{b}_centroid'] = 0.0
        elif ename == 'modulation':
            for s in ['depth', 'rate', 'burstiness']:
                feats[f'{prefix}_{s}'] = 0.0

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("COCHLEAR MULTI-VARIANT FRONT-END — Region 5 Tamping")
    print("Strategy: per-pass continuous → slice windows from cochleogram")
    print("=" * 70)

    # ── Design filterbanks ──
    print("\n[1/4] Designing GammaTone filterbanks...")
    t0 = time.time()
    filterbanks = design_all_filterbanks()
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── Load data ──
    print("\n[2/4] Loading window metadata and building manifest...")
    windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
    print(f"  Total windows: {len(windows_df)}")

    valid_passes = build_manifest()
    print(f"  Valid passes: {len(valid_passes)}")

    # Filter to passes that have windows
    window_pass_ids = set(windows_df['pass_id'].unique())
    process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]
    print(f"  Passes to process: {len(process_passes)}")

    track = load_track(5)

    # ── Select extractors ──
    extractor_names = [e[0] for e in FEATURE_EXTRACTORS]
    print(f"\n  Feature extractors: {extractor_names}")
    print(f"  Filterbank configs: {list(FILTERBANK_CONFIGS.keys())}")

    # ── Process all passes ──
    print(f"\n[3/4] Processing {len(process_passes)} passes (per-pass continuous cochleogram)...")
    all_features = []
    n_failed = 0
    t_start = time.time()

    for pi, p_info in enumerate(process_passes):
        try:
            feats = process_pass_cochlear(
                p_info, filterbanks, windows_df, track, extractor_names)
            all_features.extend(feats)
        except Exception as e:
            n_failed += 1
            if n_failed <= 5:
                print(f"  FAIL [{pi+1}] {p_info['pass_id']}: {type(e).__name__}: {str(e)[:120]}")

        if (pi + 1) % 50 == 0:
            elapsed = time.time() - t_start
            rate = (pi + 1) / elapsed
            eta = (len(process_passes) - pi - 1) / rate
            print(f"  [{pi+1}/{len(process_passes)}] {elapsed:.0f}s elapsed, "
                  f"{rate:.1f} pass/s, ETA {eta:.0f}s, "
                  f"features={len(all_features)}")

    total_time = time.time() - t_start
    print(f"\n  Done: {len(all_features)} records, {n_failed} failed, {total_time:.0f}s "
          f"({total_time/60:.1f} min)")

    # ── Build DataFrame ──
    print(f"\n[4/4] Building feature DataFrame...")
    coch_df = pd.DataFrame(all_features)

    # Fill NaN with 0
    for col in coch_df.columns:
        if col not in ('pass_id', 'center_pos') and coch_df[col].dtype in ('float64', 'float32'):
            coch_df[col] = coch_df[col].fillna(0.0)

    print(f"  Shape: {coch_df.shape}")
    feat_cols = [c for c in coch_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"  Feature columns: {len(feat_cols)}")

    # ── Merge with existing features ──
    features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_combined.parquet")
    merged = features_df.merge(coch_df, on=['pass_id', 'center_pos'], how='inner')
    print(f"  Merged shape: {merged.shape}")

    # Save
    out_path = WORKSPACE / "data_processed/features_region5_cochlear_multivariant.parquet"
    merged.to_parquet(out_path)
    print(f"\n  Saved: {out_path}")

    # ── Summary ──
    print(f"\n{'=' * 70}")
    print("EXTRACTION COMPLETE")
    print(f"Passes: {len(process_passes)-n_failed}/{len(process_passes)} successful")
    print(f"Time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Features: {len(feat_cols)} cochlear columns")
    print(f"Output: {out_path.name}")
    print(f"{'=' * 70}")
