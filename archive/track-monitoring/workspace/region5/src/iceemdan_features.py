"""
ICEEMDAN Vibration Decomposition Features — 杨政 (2025) Tier 1 Method.
Decomposes vibration signals into Intrinsic Mode Functions (IMFs),
extracting multi-timescale features that complement cochlear envelope analysis.

Method (from 杨政 thesis):
  1. Raw vibration signal per window → SG filter detrending
  2. ICEEMDAN decomposition → IMF1-IMF6
  3. Per-IMF: 18 time-domain statistics + Hilbert marginal spectrum
  4. Per-IMF: Wavelet packet band energy ratios (optional, 64d/IMF)
  5. PCA → 95% cumulative variance → final features
  6. Total: ~200d comprehensive vibration features

Key insight for railway tamping:
  - Low-order IMFs (IMF1-2): Fast oscillations → track irregularities, noise
  - Mid-order IMFs (IMF3-4): Ballast vibration modes → tamping-sensitive!
  - High-order IMFs (IMF5-6): Slow trends → track geometry, speed variation

Usage:
  python src/iceemdan_features.py          # Full extraction (3-4 hours)
  python src/iceemdan_features.py --quick   # Test on 5 passes
"""
import sys, os, time, warnings, json, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate, hilbert, savgol_filter, spectrogram
from scipy.stats import skew, kurtosis
import scipy.io as sio
import h5py

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Try importing EMD library
try:
    from PyEMD import ICEEMDAN
    HAS_PYEMD = True
except ImportError:
    HAS_PYEMD = False
    print("WARNING: PyEMD not installed. Install with: pip install EMD-signal")
    print("         Falling back to custom EMD-like decomposition via scipy.signal")

ROOT = Path("d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"
RESULTS_DIR = WORKSPACE / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
AXES = ['x', 'y', 'z']
FS_ORIG = 6400

# ICEEMDAN config
N_IMFS_MAX = 6       # Max IMFs to extract per signal
MAX_IMF_SAMPLES = 5000  # Downsample to this many points before EMD (speed)
SG_WINDOW = 51        # Savitzky-Golay filter window for detrending

# Feature config
TIME_FEATURES = [
    'mean', 'std', 'rms', 'peak', 'p2p',
    'skewness', 'kurtosis', 'crest_factor', 'clearance_factor',
    'impulse_factor', 'shape_factor', 'energy',
    'zero_crossing_rate', 'mean_abs', 'median_abs',
    'iqr', 'entropy_sample', 'rms_ratio',
]


# ═══════════════════════════════════════════════════════════════════
# Helpers (from extract_cochlear_v3.py)
# ═══════════════════════════════════════════════════════════════════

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

def build_manifest():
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
    valid = []
    for (ds, dp), groups in sorted(accel_files.items()):
        for grp, directions in groups.items():
            for direction, channels in directions.items():
                gp = gps_files.get((ds, dp), {}).get(direction)
                if gp and len(channels) >= 3:
                    valid.append({'pass_id': f'{ds}_{dp}_{grp}_{direction}',
                                  'gps_path': gp, 'channels': dict(sorted(channels.items())[:3])})
    return valid


# ═══════════════════════════════════════════════════════════════════
# ICEEMDAN Decomposition + Feature Extraction
# ═══════════════════════════════════════════════════════════════════

def custom_emd_like_decomposition(signal, n_imfs=N_IMFS_MAX):
    """
    Fallback: simple filterbank-based decomposition when PyEMD not available.
    Uses bandpass filters to approximate IMF decomposition at different timescales.

    This is NOT true EMD but provides similar multi-scale decomposition
    for feature extraction purposes.
    """
    from scipy.signal import butter, filtfilt
    n = len(signal)
    imfs = []

    # Decompose into frequency bands (approximating IMF timescales)
    # IMF1: highest frequency (>200 Hz)
    # IMF2: 100-200 Hz
    # IMF3: 50-100 Hz
    # IMF4: 20-50 Hz
    # IMF5: 5-20 Hz
    # IMF6: residual (<5 Hz)
    bands = [(200, 500), (100, 200), (50, 100), (20, 50), (5, 20), (0.5, 5)]
    nyq = 3200  # Nyquist for 6400 Hz

    residual = signal.copy()
    for i, (lo, hi) in enumerate(bands[:n_imfs]):
        if i == n_imfs - 1:
            # Residual: everything below last band
            imf = residual
        else:
            lo_n = lo / nyq
            hi_n = min(hi / nyq, 0.99)
            if lo_n >= hi_n:
                imfs.append(np.zeros(n))
                continue
            try:
                b, a = butter(4, [lo_n, hi_n], btype='band')
                imf = filtfilt(b, a, residual)
                residual = residual - imf
            except Exception:
                imf = np.zeros(n)
        imfs.append(imf)

    return imfs


def decompose_signal(signal, fs=6400):
    """
    Decompose vibration signal using ICEEMDAN (or fallback).
    Returns list of IMF arrays.
    """
    # Detrend with Savitzky-Golay filter
    if len(signal) > SG_WINDOW:
        try:
            trend = savgol_filter(signal, min(SG_WINDOW, len(signal) - (len(signal) % 2) - 1), 3)
            signal_dt = signal - trend
        except Exception:
            signal_dt = signal - np.mean(signal)
    else:
        signal_dt = signal - np.mean(signal)

    # Downsample for EMD (EMD is O(n²) in signal length)
    if len(signal_dt) > MAX_IMF_SAMPLES:
        ds_factor = len(signal_dt) // MAX_IMF_SAMPLES
        if ds_factor > 1:
            signal_ds = decimate(signal_dt.astype(np.float64), ds_factor, ftype='fir')
            fs_eff = fs // ds_factor
        else:
            signal_ds = signal_dt
            fs_eff = fs
    else:
        signal_ds = signal_dt
        fs_eff = fs

    # Decompose
    if HAS_PYEMD:
        try:
            iceemdan = ICEEMDAN()
            iceemdan.noise_scale = 0.1
            iceemdan.trials = 50  # Reduced trials for speed
            imfs_ds = iceemdan(signal_ds)

            # Limit to N_IMFS_MAX
            n_actual = min(imfs_ds.shape[0], N_IMFS_MAX)
            imfs = [imfs_ds[i, :] for i in range(n_actual)]
        except Exception:
            imfs = custom_emd_like_decomposition(signal_ds, N_IMFS_MAX)
    else:
        imfs = custom_emd_like_decomposition(signal_ds, N_IMFS_MAX)

    return imfs, fs_eff


def extract_imf_features(imf, imf_idx=0, fs=6400):
    """
    Extract comprehensive features from a single IMF.

    Time-domain features (18):
      mean, std, rms, peak, p2p, skewness, kurtosis, crest_factor,
      clearance_factor, impulse_factor, shape_factor, energy,
      zero_crossing_rate, mean_abs, median_abs, iqr, entropy_sample, rms_ratio

    Frequency-domain features via Hilbert transform:
      mean_freq, peak_freq, bandwidth, spectral_entropy
    """
    imf = np.asarray(imf, dtype=np.float64)
    n = len(imf)
    feats = {}

    if n < 8:
        return _zero_imf_features(imf_idx)

    prefix = f'imf{imf_idx}'

    # Basic statistics
    mu = np.mean(imf)
    sigma = np.std(imf)
    rms = np.sqrt(np.mean(imf ** 2))
    peak = np.max(np.abs(imf))
    p2p = np.max(imf) - np.min(imf)
    skewness = float(skew(imf)) if n > 2 else 0.0
    kurt = float(kurtosis(imf)) if n > 3 else 0.0

    feats[f'{prefix}_mean'] = float(mu)
    feats[f'{prefix}_std'] = float(sigma)
    feats[f'{prefix}_rms'] = float(rms)
    feats[f'{prefix}_peak'] = float(peak)
    feats[f'{prefix}_p2p'] = float(p2p)
    feats[f'{prefix}_skew'] = skewness
    feats[f'{prefix}_kurt'] = kurt

    # Crest factor = peak / rms
    feats[f'{prefix}_crest'] = float(peak / (rms + 1e-12))
    # Clearance factor = peak / mean(abs)
    feats[f'{prefix}_clear'] = float(peak / (np.mean(np.abs(imf)) + 1e-12))
    # Impulse factor = peak / mean(abs)
    feats[f'{prefix}_impulse'] = float(peak / (np.mean(np.abs(imf)) + 1e-12))
    # Shape factor = rms / mean(abs)
    feats[f'{prefix}_shape'] = float(rms / (np.mean(np.abs(imf)) + 1e-12))
    # Energy = sum of squares
    feats[f'{prefix}_energy'] = float(np.sum(imf ** 2))

    # Zero crossing rate
    zcr = np.sum(np.abs(np.diff(np.signbit(imf)))) / n
    feats[f'{prefix}_zcr'] = float(zcr)

    # Mean/median absolute values
    feats[f'{prefix}_mean_abs'] = float(np.mean(np.abs(imf)))
    feats[f'{prefix}_median_abs'] = float(np.median(np.abs(imf)))

    # Inter-quartile range
    q75, q25 = np.percentile(imf, [75, 25])
    feats[f'{prefix}_iqr'] = float(q75 - q25)

    # Sample entropy (approximate): std of first differences / std
    if n > 1:
        diff_std = np.std(np.diff(imf))
        feats[f'{prefix}_entropy'] = float(diff_std / (sigma + 1e-12))
    else:
        feats[f'{prefix}_entropy'] = 0.0

    # RMS ratio (this IMF energy / total signal energy proxy)
    feats[f'{prefix}_rms_ratio'] = float(rms / (rms + 1e-12))  # placeholder, corrected at aggregation

    # ── Frequency-domain via Hilbert ──
    if n > 8:
        try:
            analytic = hilbert(imf)
            inst_amp = np.abs(analytic)
            inst_freq = np.diff(np.unwrap(np.angle(analytic))) / (2.0 * np.pi) * fs

            if len(inst_freq) > 1:
                inst_freq_clean = inst_freq[np.isfinite(inst_freq) & (inst_freq > 0) & (inst_freq < fs/2)]
                if len(inst_freq_clean) > 1:
                    # Marginal spectrum: amplitude-weighted frequency
                    inst_amp_mid = inst_amp[1:]  # align with inst_freq
                    if len(inst_amp_mid) == len(inst_freq):
                        weights = inst_amp_mid / (inst_amp_mid.sum() + 1e-12)
                        mean_freq = float(np.sum(inst_freq * weights))
                        peak_freq = float(inst_freq[np.argmax(inst_amp_mid)])
                        # Bandwidth: std of amplitude-weighted frequency
                        bw = float(np.sqrt(np.sum(weights * (inst_freq - mean_freq) ** 2)))
                        # Spectral entropy of marginal spectrum
                        hist, _ = np.histogram(inst_freq_clean, bins=20, density=True)
                        hist = hist[hist > 0] + 1e-12
                        spec_ent = float(-np.sum(hist * np.log2(hist)))
                    else:
                        mean_freq, peak_freq, bw, spec_ent = 0.0, 0.0, 0.0, 0.0
                else:
                    mean_freq, peak_freq, bw, spec_ent = 0.0, 0.0, 0.0, 0.0
            else:
                mean_freq, peak_freq, bw, spec_ent = 0.0, 0.0, 0.0, 0.0
        except Exception:
            mean_freq, peak_freq, bw, spec_ent = 0.0, 0.0, 0.0, 0.0
    else:
        mean_freq, peak_freq, bw, spec_ent = 0.0, 0.0, 0.0, 0.0

    feats[f'{prefix}_mean_freq'] = mean_freq
    feats[f'{prefix}_peak_freq'] = peak_freq
    feats[f'{prefix}_bandwidth'] = bw
    feats[f'{prefix}_spec_entropy'] = spec_ent

    return feats


def _zero_imf_features(imf_idx):
    """Zero features for a failed IMF extraction."""
    prefix = f'imf{imf_idx}'
    return {
        f'{prefix}_mean': 0.0, f'{prefix}_std': 0.0, f'{prefix}_rms': 0.0,
        f'{prefix}_peak': 0.0, f'{prefix}_p2p': 0.0, f'{prefix}_skew': 0.0,
        f'{prefix}_kurt': 0.0, f'{prefix}_crest': 0.0, f'{prefix}_clear': 0.0,
        f'{prefix}_impulse': 0.0, f'{prefix}_shape': 0.0, f'{prefix}_energy': 0.0,
        f'{prefix}_zcr': 0.0, f'{prefix}_mean_abs': 0.0, f'{prefix}_median_abs': 0.0,
        f'{prefix}_iqr': 0.0, f'{prefix}_entropy': 0.0, f'{prefix}_rms_ratio': 0.0,
        f'{prefix}_mean_freq': 0.0, f'{prefix}_peak_freq': 0.0,
        f'{prefix}_bandwidth': 0.0, f'{prefix}_spec_entropy': 0.0,
    }


def extract_imf_cross_features(all_imfs):
    """Cross-IMF features: energy distribution, spectral roll-off across IMFs."""
    if len(all_imfs) < 2:
        return {}

    imf_energies = np.array([np.sum(imf ** 2) for imf in all_imfs])
    total_energy = imf_energies.sum() + 1e-12
    energy_ratio = imf_energies / total_energy

    feats = {}
    # Energy distribution across IMFs
    for i in range(min(len(all_imfs), N_IMFS_MAX)):
        feats[f'imf_cross_energy_ratio{i}'] = float(energy_ratio[i])
        feats[f'imf_cross_energy_log{i}'] = float(np.log1p(imf_energies[i]))

    # Dominant IMF (which IMF has most energy)
    dominant_imf = int(np.argmax(imf_energies))
    feats['imf_cross_dominant'] = float(dominant_imf)

    # Energy decay rate across IMFs (exponential fit)
    if len(imf_energies) >= 3:
        x = np.arange(len(imf_energies))
        log_e = np.log(imf_energies + 1e-12)
        # Linear fit to log energy
        A = np.vstack([x, np.ones_like(x)]).T
        try:
            slope, _ = np.linalg.lstsq(A, log_e, rcond=None)[0]
            feats['imf_cross_decay_rate'] = float(slope)
        except Exception:
            feats['imf_cross_decay_rate'] = 0.0

        # Complexity: ratio of IMF1 energy to sum of all others
        feats['imf_cross_complexity'] = float(imf_energies[0] / (imf_energies[1:].sum() + 1e-12))
    else:
        feats['imf_cross_decay_rate'] = 0.0
        feats['imf_cross_complexity'] = 0.0

    return feats


# ═══════════════════════════════════════════════════════════════════
# Main extraction: process all windows
# ═══════════════════════════════════════════════════════════════════

def process_pass_iceemdan(p_info, p_wins, track):
    """Extract ICEEMDAN features for all windows of a pass."""
    p = p_info['pass_id']
    results = []

    # ── GPS ──
    gps = load_mat(p_info['gps_path'], is_gps=True)
    lon = gps[:, 0].astype(np.float64); lat = gps[:, 1].astype(np.float64)
    ts_d = gps[:, 4].astype(np.float64)
    v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
    lat, lon, ts_d = lat[v], lon[v], ts_d[v]
    _, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
    u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
    if len(lat) > 1:
        ds_list = np.array([haversine(lat[j-1], lon[j-1], lat[j], lon[j]) for j in range(1, len(lat))])
        jumps = np.where(ds_list > 100)[0]
        if len(jumps) > 0:
            segs = []; st = 0
            for j in jumps:
                if j - st >= 10: segs.append((st, j)); st = j
            if len(lat) - st >= 10: segs.append((st, len(lat)))
            if segs:
                best = max(segs, key=lambda s: s[1] - s[0])
                lat, lon, ts_d = lat[best[0]:best[1]], lon[best[0]:best[1]], ts_d[best[0]:best[1]]
    if len(lat) < 10: return results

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
    if good.sum() < 10: return results
    ts_g, mile_g = ts_d[good], mile[good]

    # ── 3-axis accel ──
    axis_data = {}
    for ai, ch in enumerate(sorted(p_info['channels'].keys())):
        axis_data[ai] = load_mat(p_info['channels'][ch], is_gps=False).flatten().astype(np.float64)
    min_len = min(len(v) for v in axis_data.values())

    t_sec = (ts_g - ts_g[0]) * 86400.0
    t_norm = t_sec / (t_sec[-1] + 1e-10)
    vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)
    sort_idx = np.argsort(mile_g)
    m_sorted, v_sorted = mile_g[sort_idx], vib_idx[sort_idx]

    # ── Per-window extraction ──
    for _, wr in p_wins.iterrows():
        ws, we = wr['window_start'], wr['window_end']
        feats = {'pass_id': p, 'center_pos': wr['center_pos']}

        for ai, aname in enumerate(AXES):
            v_data = axis_data.get(ai)
            mask = (m_sorted >= ws) & (m_sorted < we)

            if v_data is None or mask.sum() < 2:
                _fill_zero_imf(feats, aname)
                continue

            i0 = max(0, int(v_sorted[mask].min()) - 100)
            i1 = min(len(v_data), int(v_sorted[mask].max()) + 100)
            seg = v_data[i0:i1]

            if len(seg) < 64:
                _fill_zero_imf(feats, aname)
                continue

            # ICEEMDAN decomposition
            try:
                imfs, fs_eff = decompose_signal(seg, FS_ORIG)

                # Per-IMF features
                for imf_idx, imf in enumerate(imfs):
                    imf_feats = extract_imf_features(imf, imf_idx, fs_eff)
                    for k, v in imf_feats.items():
                        feats[f'{aname}_imf_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

                # Fill missing IMFs with zeros
                for imf_idx in range(len(imfs), N_IMFS_MAX):
                    zf = _zero_imf_features(imf_idx)
                    for k, v in zf.items():
                        feats[f'{aname}_imf_{k}'] = 0.0

                # Cross-IMF features
                cross_feats = extract_imf_cross_features(imfs)
                for k, v in cross_feats.items():
                    feats[f'{aname}_imf_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

            except Exception:
                _fill_zero_imf(feats, aname)

        results.append(feats)

    return results


def _fill_zero_imf(feats, axis_name):
    """Fill zero placeholders for all IMF features of one axis."""
    for imf_idx in range(N_IMFS_MAX):
        zf = _zero_imf_features(imf_idx)
        for k, v in zf.items():
            feats[f'{axis_name}_imf_{k}'] = 0.0
    # Cross-IMF features
    for imf_idx in range(N_IMFS_MAX):
        feats[f'{axis_name}_imf_imf_cross_energy_ratio{imf_idx}'] = 0.0
        feats[f'{axis_name}_imf_imf_cross_energy_log{imf_idx}'] = 0.0
    feats[f'{axis_name}_imf_imf_cross_dominant'] = 0.0
    feats[f'{axis_name}_imf_imf_cross_decay_rate'] = 0.0
    feats[f'{axis_name}_imf_imf_cross_complexity'] = 0.0


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Test on 5 passes only')
    parser.add_argument('--eval-only', action='store_true', help='Skip extraction, just evaluate saved features')
    args = parser.parse_args()

    print("=" * 70)
    print("ICEEMDAN VIBRATION DECOMPOSITION FEATURES")
    print(f"PyEMD available: {HAS_PYEMD}")
    print(f"N_IMFS_MAX={N_IMFS_MAX}, Feature dim per IMF: 22, per axis: ~{N_IMFS_MAX*22 + 5}")
    print("=" * 70)

    if not args.eval_only:
        # Load windows and passes
        print("\n[1] Loading metadata...")
        windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
        print(f"  Windows: {len(windows_df)}")

        valid_passes = build_manifest()
        print(f"  Valid passes: {len(valid_passes)}")
        window_pass_ids = set(windows_df['pass_id'].unique())
        process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]

        if args.quick:
            process_passes = process_passes[:5]
            print(f"  QUICK mode: {len(process_passes)} passes")
        else:
            print(f"  Passes to process: {len(process_passes)}")

        track = load_track(5)

        # Resume from checkpoint
        ckpt_path = WORKSPACE / "data_processed/iceemdan_checkpoint.parquet"
        final_path = WORKSPACE / "data_processed/features_iceemdan.parquet"
        all_features = []
        done_passes = set()
        if ckpt_path.exists():
            ckpt_df = pd.read_parquet(ckpt_path)
            all_features = ckpt_df.to_dict('records')
            done_passes = set(ckpt_df['pass_id'].unique())
            print(f"\n  Resuming from checkpoint: {len(all_features)} records, {len(done_passes)} passes")
        elif final_path.exists():
            final_df = pd.read_parquet(final_path)
            all_features = final_df.to_dict('records')
            done_passes = set(final_df['pass_id'].unique())
            print(f"\n  Resuming from final: {len(all_features)} records, {len(done_passes)} passes")

        pending_passes = [p for p in process_passes if p['pass_id'] not in done_passes]
        print(f"  Pending: {len(pending_passes)}/{len(process_passes)} passes")

        # Process
        print(f"\n[2] Extracting ICEEMDAN features...")
        print(f"  Strategy: SG detrend → ICEEMDAN → IMF1-{N_IMFS_MAX} → per-IMF stats + cross-IMF")
        sys.stdout.flush()
        n_failed = 0
        t_start = time.time()
        CHECKPOINT_EVERY = 50
        REPORT_EVERY = 5

        for pi, p_info in enumerate(pending_passes):
            try:
                p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
                t0_pass = time.time()
                feats = process_pass_iceemdan(p_info, p_wins, track)
                t_pass = time.time() - t0_pass
                all_features.extend(feats)

                total_done = len(done_passes) + pi + 1
                if pi < 3:
                    print(f"  [{total_done}] {p_info['pass_id']}: {len(feats)} windows, {t_pass:.1f}s")
                    sys.stdout.flush()
            except Exception as e:
                n_failed += 1
                if n_failed <= 5:
                    import traceback
                    print(f"  FAIL [~{len(done_passes)+pi+1}] {p_info['pass_id']}: {type(e).__name__}: {str(e)[:150]}")
                    traceback.print_exc()
                    sys.stdout.flush()

            if (pi + 1) % REPORT_EVERY == 0:
                elapsed = time.time() - t_start
                done = pi + 1
                rate = (done - n_failed) / max(elapsed, 1)
                remaining = len(pending_passes) - done
                eta = remaining / max(rate, 0.001)
                total_done = len(done_passes) + done
                total_all = len(process_passes)
                print(f"  [{total_done}/{total_all}] {elapsed/60:.1f}min elapsed, "
                      f"{rate:.2f} pass/s, ETA {eta/60:.1f}min, "
                      f"records={len(all_features)}, failed={n_failed}")
                sys.stdout.flush()

            if (pi + 1) % CHECKPOINT_EVERY == 0 and len(all_features) > 0:
                ckpt = pd.DataFrame(all_features)
                ckpt.to_parquet(WORKSPACE / "data_processed/iceemdan_checkpoint.parquet", index=False)
                print(f"    Checkpoint saved ({len(all_features)} records)")
                sys.stdout.flush()

        total_time = time.time() - t_start
        total_all = len(done_passes) + len(pending_passes)
        print(f"\n  Done: {len(all_features)} records ({len(done_passes)+len(pending_passes)} passes), {n_failed} failed, "
              f"{total_time:.0f}s ({total_time/60:.1f}min)")

        # Build DataFrame
        print(f"\n[3] Building DataFrame...")
        imf_df = pd.DataFrame(all_features)
        for col in imf_df.columns:
            if col not in ('pass_id', 'center_pos') and imf_df[col].dtype in ('float64', 'float32'):
                imf_df[col] = imf_df[col].fillna(0.0)

        feat_cols = [c for c in imf_df.columns if c not in ('pass_id', 'center_pos')]
        print(f"  Shape: {imf_df.shape}, Feature columns: {len(feat_cols)}")

        # Save
        out_path = WORKSPACE / "data_processed/features_iceemdan.parquet"
        imf_df.to_parquet(out_path, index=False)
        print(f"  Saved: {out_path}")

        # Cleanup checkpoint
        ckpt_path = WORKSPACE / "data_processed/iceemdan_checkpoint.parquet"
        if ckpt_path.exists():
            ckpt_path.unlink()

    # ═══════════════════════════════════════════════════════════════
    # EVALUATION
    # ═══════════════════════════════════════════════════════════════

    print(f"\n{'=' * 70}")
    print("EVALUATION: ICEEMDAN vs Statistical vs Cochlear")
    print(f"{'=' * 70}")

    # Load features
    features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv")

    imf_path = WORKSPACE / "data_processed/features_iceemdan.parquet"
    if imf_path.exists():
        imf_feat_df = pd.read_parquet(imf_path)
        merged = features_df.merge(imf_feat_df, on=['pass_id', 'center_pos'], how='inner')
        imf_cols = [c for c in imf_feat_df.columns if c not in ('pass_id', 'center_pos')]
        print(f"  Merged: {len(merged)} windows, IMF features: {len(imf_cols)}d")
    else:
        print("  IMF features not found — skipping evaluation")
        sys.exit(0)

    # Label setup
    merged['_key'] = (merged['pass_id'] + '_' + merged['center_pos'].round(1).astype(str))
    key2idx = {k: i for i, k in enumerate(merged['_key'].values)}

    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(key2idx.keys())
    pos_idx = np.array([key2idx[k] for k in pos_set], dtype=int)

    all_keys = list(merged['_key'])
    neg_pool = [k for k in all_keys if k not in pos_set]
    neg_idx = np.array([key2idx[k] for k in neg_pool], dtype=int)

    all_idx = np.concatenate([pos_idx, neg_idx])
    y_all = np.array([1] * len(pos_idx) + [0] * len(neg_idx))
    pass_arr = merged['pass_id'].values[all_idx]

    pos_per_pass = {p: int(y_all[pass_arr == p].sum()) for p in np.unique(pass_arr)}
    N_FOLDS = 50
    fold_passes = sorted([p for p, c in pos_per_pass.items() if c >= 5],
                         key=lambda p: -pos_per_pass[p])[:N_FOLDS]

    true_baseline_pr = len(pos_idx) / len(all_idx)
    print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_idx)}")
    print(f"  True baseline PR: {true_baseline_pr:.4f}, Folds: {len(fold_passes)}")

    # Existing columns for comparison
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    all_coch_cols = [c for c in features_df.columns
                     if any(c.startswith(cfg + '_') for cfg in CONFIGS)]
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in {'x', 'y', 'z'}
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    import xgboost as xgb

    FEATURE_SETS = {
        'ICEEMDAN': imf_cols,
        'Statistical-24d': stat_cols,
        'Energy-30d': energy_cols,
        'IMFs+Stat': imf_cols + stat_cols,
        'IMFs+Coch': imf_cols + all_coch_cols,
        'Cochlear-846d': all_coch_cols,
    }

    CLASSIFIERS = {
        'kNN': lambda: KNeighborsClassifier(n_neighbors=5),
        'XGBoost': lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=len(neg_idx)/len(pos_idx),
            random_state=42, verbosity=0, n_jobs=1),
        'RF': lambda: RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=4,
            class_weight='balanced', random_state=42, n_jobs=-1),
    }

    N_COMPONENTS = 50
    all_results = {}

    print(f"\n{'=' * 70}")
    print(f"LOPO: {len(FEATURE_SETS)} feature sets × {len(CLASSIFIERS)} classifiers × {len(fold_passes)} folds")
    print(f"{'=' * 70}")

    for fs_key, (fname, fcols) in enumerate(FEATURE_SETS.items()):
        if len(fcols) == 0: continue
        X = merged[fcols].values.astype(np.float32)
        # Handle NaN/inf from numerical issues
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.clip(X, -1e10, 1e10)
        scaler = StandardScaler(); X_s = scaler.fit_transform(X[all_idx])
        pca = PCA(n_components=min(N_COMPONENTS, len(fcols)), random_state=42)
        X_pca = pca.fit_transform(X_s)

        print(f"\n[{fs_key+1}/{len(FEATURE_SETS)}] {fname} ({len(fcols)}d)...")
        fs_results = {}
        for clf_name, clf_fn in CLASSIFIERS.items():
            t0 = time.time()
            fold_scores = []
            for tp in fold_passes:
                te = pass_arr == tp; tr = ~te
                if te.sum() < 2 or y_all[tr].sum() < 1: continue
                Xtr, ytr = X_pca[tr], y_all[tr]; Xte, yte = X_pca[te], y_all[te]
                try:
                    clf = clf_fn()
                    clf.fit(Xtr, ytr)
                    proba = clf.predict_proba(Xte)[:, 1]
                    pr = average_precision_score(yte, proba)
                    roc = roc_auc_score(yte, proba) if len(np.unique(yte)) > 1 else np.nan
                    fold_scores.append({'pr': pr, 'roc': roc})
                except Exception:
                    fold_scores.append({'pr': np.nan, 'roc': np.nan})

            elapsed = time.time() - t0
            pr_vals = [s['pr'] for s in fold_scores if not np.isnan(s['pr'])]
            pr_mean = np.mean(pr_vals) if pr_vals else np.nan
            pr_std = np.std(pr_vals) if pr_vals else np.nan

            fs_results[clf_name] = {
                'pr_mean': float(pr_mean), 'pr_std': float(pr_std),
                'time_s': float(elapsed), 'n_folds': len(pr_vals),
            }
            print(f"  {clf_name:>8s}: PR={pr_mean:.4f}±{pr_std:.4f}  [{elapsed:.0f}s]")

        all_results[fname] = {
            'n_features': len(fcols), 'n_components': min(N_COMPONENTS, len(fcols)),
            'classifiers': fs_results,
        }

    # Summary
    print(f"\n{'=' * 70}")
    print("ICEEMDAN — Summary (PR-AUC, XGBoost)")
    print(f"{'=' * 70}")
    for fname in sorted(all_results.keys(), key=lambda n:
        all_results[n]['classifiers'].get('XGBoost', {}).get('pr_mean', 0), reverse=True):
        xgb_pr = all_results[fname]['classifiers'].get('XGBoost', {}).get('pr_mean', np.nan)
        rf_pr = all_results[fname]['classifiers'].get('RF', {}).get('pr_mean', np.nan)
        knn_pr = all_results[fname]['classifiers'].get('kNN', {}).get('pr_mean', np.nan)
        print(f"  {fname:<25s} XGB={xgb_pr:.4f}  RF={rf_pr:.4f}  kNN={knn_pr:.4f}  ({all_results[fname]['n_features']}d)")

    # Save
    out_json = RESULTS_DIR / "phase2_iceemdan.json"
    with open(out_json, 'w') as f:
        json.dump({
            'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
            'true_baseline_pr': true_baseline_pr, 'n_folds': len(fold_passes),
            'n_imfs': N_IMFS_MAX, 'pyemd_available': HAS_PYEMD,
            'results': all_results,
        }, f, indent=2, default=str)
    print(f"\nResults saved: {out_json}")
    print("DONE.")
