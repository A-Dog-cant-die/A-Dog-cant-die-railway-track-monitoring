"""
Phase 1d: Time-Frequency Baselines — STFT, Wavelet (CWT), MFCC.
Compares classic T-F methods against cochlear front-end.
Uses same LOPO folds + classifiers as Phase 1a for fair comparison.

Feature sets produced:
  - STFT-192d: 64 mel bins × 3 axes (mean energy per bin)
  - Wavelet-120d: 40 CWT scales × 3 axes (mean energy per scale)
  - MFCC-117d: 13 MFCCs + delta + delta-delta × 3 axes
  - TFall-429d: concatenation of all three

Pipeline per window: raw accel segment → T-F transform → aggregate stats → feature vector
"""
import sys, os, time, warnings, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate, stft, cwt, morlet2, spectrogram
from scipy.fft import fft, fftfreq
import scipy.io as sio
import h5py
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
import xgboost as xgb

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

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

# ── T-F Configs ──
STFT_CONFIG = {'nperseg': 256, 'noverlap': 128, 'n_mel': 64, 'f_max': 1000}
WAVELET_CONFIG = {'n_scales': 40, 'f_min': 5, 'f_max': 1000}
MFCC_CONFIG = {'n_mfcc': 13, 'n_mels': 40, 'f_min': 20, 'f_max': 2000}


# ═══════════════════════════════════════════════════════════════════
# Helpers (adapted from extract_cochlear_v3.py)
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
# T-F Feature Extractors
# ═══════════════════════════════════════════════════════════════════

def extract_stft(segment, fs=6400):
    """STFT with mel-scale binning → mean/std energy per mel band."""
    cfg = STFT_CONFIG
    f, t, Zxx = stft(segment, fs=fs, nperseg=cfg['nperseg'],
                     noverlap=cfg['noverlap'], boundary=None)
    power = np.abs(Zxx) ** 2

    # Mel-scale binning
    n_mel = cfg['n_mel']
    f_max = min(cfg['f_max'], fs / 2)
    mel_edges = np.linspace(0, f_max, n_mel + 1)

    feats = {}
    for i in range(n_mel):
        mask = (f >= mel_edges[i]) & (f < mel_edges[i + 1])
        if mask.sum() > 0:
            band_power = power[mask, :].mean(axis=0)
            feats[f'mel{i}_mean'] = float(np.mean(band_power))
            feats[f'mel{i}_std'] = float(np.std(band_power))
        else:
            feats[f'mel{i}_mean'] = 0.0
            feats[f'mel{i}_std'] = 0.0

    # Global spectral stats
    total_power = power.sum(axis=0) + 1e-12
    feats['stft_total_mean'] = float(np.mean(total_power))
    feats['stft_total_std'] = float(np.std(total_power))
    feats['stft_flux'] = float(np.mean(np.abs(np.diff(power.mean(axis=0)))))
    feats['stft_entropy'] = float(-np.sum((total_power/total_power.sum()) *
                                   np.log2(total_power/total_power.sum() + 1e-12)))

    return feats  # 64*2 + 4 = 132d


def extract_wavelet(segment, fs=6400):
    """Continuous Wavelet Transform (Morlet) → per-scale mean/std energy."""
    cfg = WAVELET_CONFIG
    # Design scales for target frequency range
    f_min = cfg['f_min']
    f_max = min(cfg['f_max'], fs / 2)
    scales = np.logspace(np.log10(fs / (2 * f_max)), np.log10(fs / (2 * f_min)), cfg['n_scales'])
    # Morlet wavelet widths
    widths = scales * fs / (2 * np.pi)

    # CWT (on downsampled signal for speed)
    ds_factor = max(1, fs // 1000)
    if ds_factor > 1 and len(segment) > ds_factor * 16:
        seg = decimate(segment.astype(np.float64), ds_factor, ftype='fir')
    else:
        seg = segment
    fs_eff = fs // ds_factor

    # Use scipy CWT
    try:
        cwt_matrix = cwt(seg, morlet2, widths)
        power = np.abs(cwt_matrix) ** 2

        feats = {}
        for i in range(min(cfg['n_scales'], power.shape[0])):
            scale_power = power[i, :]
            feats[f'cwt{i}_mean'] = float(np.mean(scale_power))
            feats[f'cwt{i}_std'] = float(np.std(scale_power))

        # Global wavelet stats
        total = power.sum(axis=0) + 1e-12
        feats['cwt_entropy'] = float(-np.sum((total/total.sum()) *
                                       np.log2(total/total.sum() + 1e-12)))
        feats['cwt_peak_scale'] = float(np.argmax(power.mean(axis=1)))
    except Exception:
        feats = {}
        for i in range(cfg['n_scales']):
            feats[f'cwt{i}_mean'] = 0.0
            feats[f'cwt{i}_std'] = 0.0
        feats['cwt_entropy'] = 0.0
        feats['cwt_peak_scale'] = 0.0

    return feats  # 40*2 + 2 = 82d


def extract_mfcc(segment, fs=6400):
    """MFCC approximation using FFT + mel filterbank + DCT."""
    cfg = MFCC_CONFIG
    n_mfcc = cfg['n_mfcc']
    n_mels = cfg['n_mels']
    f_min = cfg['f_min']
    f_max = min(cfg['f_max'], fs / 2)

    # Downsample for efficiency
    ds_factor = max(1, fs // 2000)
    if ds_factor > 1 and len(segment) > ds_factor * 16:
        seg = decimate(segment.astype(np.float64), ds_factor, ftype='fir')
    else:
        seg = segment
    fs_eff = fs // ds_factor

    # Frame-based processing
    frame_len = int(0.025 * fs_eff)  # 25ms
    hop_len = int(0.010 * fs_eff)    # 10ms
    if frame_len < 16 or len(seg) < frame_len:
        frame_len = min(256, len(seg))
        hop_len = frame_len // 2

    n_frames = max(1, (len(seg) - frame_len) // hop_len + 1)

    # Mel filterbank
    mel_edges_hz = np.linspace(f_min, f_max, n_mels + 2)
    mel_edges_bin = np.floor(mel_edges_hz * frame_len / fs_eff).astype(int)
    mel_edges_bin = np.clip(mel_edges_bin, 0, frame_len // 2)

    all_mfccs = []
    for fi in range(n_frames):
        start = fi * hop_len
        frame = seg[start:start + frame_len]
        if len(frame) < frame_len:
            frame = np.pad(frame, (0, frame_len - len(frame)))

        # FFT power spectrum
        spec = np.abs(fft(frame * np.hanning(frame_len)))[:frame_len//2 + 1] ** 2

        # Mel filterbank energy
        mel_energies = np.zeros(n_mels)
        for j in range(n_mels):
            lo, hi = mel_edges_bin[j], mel_edges_bin[j + 2]
            if hi > lo:
                mel_energies[j] = np.sum(spec[lo:hi])

        # Log + DCT
        log_mel = np.log10(mel_energies + 1e-12)
        mfcc = np.zeros(n_mfcc)
        for k in range(n_mfcc):
            mfcc[k] = np.sum(log_mel * np.cos(np.pi * k * (np.arange(n_mels) + 0.5) / n_mels))

        all_mfccs.append(mfcc)

    all_mfccs = np.array(all_mfccs)  # (n_frames, n_mfcc)

    # Per-coefficient stats + deltas
    feats = {}
    for i in range(n_mfcc):
        coeffs = all_mfccs[:, i]
        feats[f'mfcc{i}_mean'] = float(np.mean(coeffs))
        feats[f'mfcc{i}_std'] = float(np.std(coeffs))
        if len(coeffs) > 1:
            delta = np.diff(coeffs)
            feats[f'mfcc{i}_dmean'] = float(np.mean(delta))
            feats[f'mfcc{i}_dstd'] = float(np.std(delta))

    return feats  # 13*4 = 52d (coeffs 0-12 are 13, but std is all we need for 13 coefs... actually 13*4=52d per axis)


# ═══════════════════════════════════════════════════════════════════
# Main extraction: process all windows
# ═══════════════════════════════════════════════════════════════════

def process_pass_tf(p_info, p_wins, track):
    """Extract STFT + Wavelet + MFCC features for all windows of a pass."""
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

    # GPS → accel index mapping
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
                _fill_zero_tf(feats, aname)
                continue

            i0 = max(0, int(v_sorted[mask].min()) - 50)
            i1 = min(len(v_data), int(v_sorted[mask].max()) + 50)
            seg = v_data[i0:i1]

            if len(seg) < 64:
                _fill_zero_tf(feats, aname)
                continue

            # Extract all 3 T-F representations
            try:
                stft_f = extract_stft(seg)
                for k, v in stft_f.items():
                    feats[f'{aname}_stft_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

                wav_f = extract_wavelet(seg)
                for k, v in wav_f.items():
                    feats[f'{aname}_wav_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

                mfcc_f = extract_mfcc(seg)
                for k, v in mfcc_f.items():
                    feats[f'{aname}_mfcc_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0
            except Exception:
                _fill_zero_tf(feats, aname)

        results.append(feats)

    return results


def _fill_zero_tf(feats, axis_name):
    """Fill zero placeholders for one axis when extraction fails."""
    n_mel = STFT_CONFIG['n_mel']
    for i in range(n_mel):
        feats[f'{axis_name}_stft_mel{i}_mean'] = 0.0
        feats[f'{axis_name}_stft_mel{i}_std'] = 0.0
    for s in ['total_mean', 'total_std', 'flux', 'entropy']:
        feats[f'{axis_name}_stft_stft_{s}'] = 0.0

    n_scales = WAVELET_CONFIG['n_scales']
    for i in range(n_scales):
        feats[f'{axis_name}_wav_cwt{i}_mean'] = 0.0
        feats[f'{axis_name}_wav_cwt{i}_std'] = 0.0
    feats[f'{axis_name}_wav_cwt_entropy'] = 0.0
    feats[f'{axis_name}_wav_cwt_peak_scale'] = 0.0

    n_mfcc = MFCC_CONFIG['n_mfcc']
    for i in range(n_mfcc):
        feats[f'{axis_name}_mfcc_mfcc{i}_mean'] = 0.0
        feats[f'{axis_name}_mfcc_mfcc{i}_std'] = 0.0
        feats[f'{axis_name}_mfcc_mfcc{i}_dmean'] = 0.0
        feats[f'{axis_name}_mfcc_mfcc{i}_dstd'] = 0.0


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("PHASE 1d: TIME-FREQUENCY BASELINES")
    print("STFT (mel-scale) + Wavelet (CWT Morlet) + MFCC")
    print("=" * 70)

    # Load windows and passes
    print("\n[1] Loading window metadata...")
    windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
    print(f"  Windows: {len(windows_df)}")

    valid_passes = build_manifest()
    print(f"  Valid passes: {len(valid_passes)}")
    window_pass_ids = set(windows_df['pass_id'].unique())
    process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]
    print(f"  Passes to process: {len(process_passes)}")

    track = load_track(5)

    # Feature dimensions
    print(f"\n  Feature dimensions per axis:")
    print(f"    STFT:   ~132d (64 mel bins × 2 stats + 4 global)")
    print(f"    Wavelet: ~82d (40 scales × 2 stats + 2 global)")
    print(f"    MFCC:   ~52d  (13 coeffs × 4 stats)")
    print(f"    Total:  ~266d × 3 axes = ~798d")

    # Check for existing checkpoint
    ckpt_path = WORKSPACE / "data_processed/tf_baseline_checkpoint.parquet"
    resume_from = 0
    all_features = []

    if ckpt_path.exists():
        print(f"\n  Resuming from checkpoint: {ckpt_path}")
        ckpt_df = pd.read_parquet(ckpt_path)
        all_features = ckpt_df.to_dict('records')
        done_passes = set(ckpt_df['pass_id'].unique())
        resume_from = sum(1 for p in process_passes if p['pass_id'] in done_passes)
        print(f"  Already processed: {resume_from}/{len(process_passes)}")

    # Process
    print(f"\n[2] Extracting T-F features (passes {resume_from+1}→{len(process_passes)})...")
    sys.stdout.flush()
    n_failed = 0
    t_start = time.time()
    CHECKPOINT_EVERY = 50
    REPORT_EVERY = 10

    for pi in range(resume_from, len(process_passes)):
        p_info = process_passes[pi]
        try:
            p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
            t0_pass = time.time()
            feats = process_pass_tf(p_info, p_wins, track)
            t_pass = time.time() - t0_pass
            all_features.extend(feats)

            if pi < 3:
                print(f"  [{pi+1}] {p_info['pass_id']}: {len(feats)} windows, {t_pass:.1f}s")
                sys.stdout.flush()
        except Exception as e:
            n_failed += 1
            if n_failed <= 5:
                import traceback
                print(f"  FAIL [{pi+1}] {p_info['pass_id']}: {type(e).__name__}: {str(e)[:150]}")
                traceback.print_exc()
                sys.stdout.flush()

        if (pi + 1) % REPORT_EVERY == 0:
            elapsed = time.time() - t_start
            done = pi + 1 - resume_from
            rate = (done - n_failed) / max(elapsed, 1)
            remaining = len(process_passes) - pi - 1
            eta = remaining / max(rate, 0.001)
            print(f"  [{pi+1}/{len(process_passes)}] {elapsed/60:.1f}min elapsed, "
                  f"{rate:.2f} pass/s, ETA {eta/60:.1f}min, "
                  f"records={len(all_features)}, failed={n_failed}")
            sys.stdout.flush()

        if (pi + 1) % CHECKPOINT_EVERY == 0 and len(all_features) > 0:
            t_ckpt = time.time()
            ckpt = pd.DataFrame(all_features)
            ckpt.to_parquet(ckpt_path, index=False)
            print(f"    Checkpoint saved ({time.time()-t_ckpt:.1f}s)")
            sys.stdout.flush()

    total_time = time.time() - t_start
    print(f"\n  Done: {len(all_features)} records, {n_failed} failed, "
          f"{total_time:.0f}s ({total_time/60:.1f}min)")

    # Build DataFrame
    print(f"\n[3] Building feature DataFrame...")
    tf_df = pd.DataFrame(all_features)
    for col in tf_df.columns:
        if col not in ('pass_id', 'center_pos') and tf_df[col].dtype in ('float64', 'float32'):
            tf_df[col] = tf_df[col].fillna(0.0)

    feat_cols = [c for c in tf_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"  Shape: {tf_df.shape}, Feature columns: {len(feat_cols)}")

    # Save
    out_path = WORKSPACE / "data_processed/features_tf_baseline.parquet"
    tf_df.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path}")

    # Cleanup checkpoint
    if ckpt_path.exists():
        ckpt_path.unlink()

    # ═══════════════════════════════════════════════════════════════
    # EVALUATION
    # ═══════════════════════════════════════════════════════════════

    print(f"\n{'=' * 70}")
    print("EVALUATION: T-F Baselines vs Cochlear (Phase 1a reference)")
    print(f"{'=' * 70}")

    # Merge with existing features for comparison
    features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv")

    merged = features_df.merge(tf_df, on=['pass_id', 'center_pos'], how='inner')
    print(f"  Merged: {len(merged)} windows")

    # Label setup (same as Phase 1a)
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

    # Feature sets for comparison
    # Get existing cochlear columns
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    all_coch_cols = [c for c in features_df.columns
                     if any(c.startswith(cfg + '_') for cfg in CONFIGS)]

    # Energy + Statistical (reuse from Phase 1a)
    energy_cols = sorted([c for c in features_df.columns if c.startswith('b')])
    stat_keywords = ['rms', 'std', 'mean', 'skew', 'peak', 'crest_factor', 'clearance_factor', 'impulse_factor']
    stat_cols = sorted([c for c in features_df.columns
                        if c.split('_')[0] in {'x', 'y', 'z'}
                        and any(c.endswith(kw) for kw in stat_keywords)
                        and not c.startswith('b')])

    # T-F feature subsets
    stft_cols = [c for c in feat_cols if '_stft_' in c]
    wav_cols = [c for c in feat_cols if '_wav_' in c]
    mfcc_cols = [c for c in feat_cols if '_mfcc_' in c]

    FEATURE_SETS = {
        'STFT': stft_cols,
        'Wavelet': wav_cols,
        'MFCC': mfcc_cols,
        'TF-All': stft_cols + wav_cols + mfcc_cols,
        'Cochlear-846d': all_coch_cols,
        'Coch+TF': all_coch_cols + stft_cols + wav_cols + mfcc_cols,
    }

    # Classifiers (same as Phase 1a)
    CLASSIFIERS = {
        'kNN': lambda: KNeighborsClassifier(n_neighbors=5),
        'LR': lambda: LogisticRegression(C=1.0, max_iter=2000),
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
            roc_vals = [s['roc'] for s in fold_scores if not np.isnan(s['roc'])]
            roc_mean = np.mean(roc_vals) if roc_vals else np.nan

            fs_results[clf_name] = {
                'pr_mean': float(pr_mean), 'pr_std': float(pr_std),
                'roc_mean': float(roc_mean), 'time_s': float(elapsed),
                'n_folds': len(pr_vals),
            }
            print(f"  {clf_name:>8s}: PR={pr_mean:.4f}±{pr_std:.4f}  ROC={roc_mean:.4f}  [{elapsed:.0f}s]")

        all_results[fname] = {
            'n_features': len(fcols),
            'n_components': min(N_COMPONENTS, len(fcols)),
            'classifiers': fs_results,
        }

    # ── Summary ──
    print(f"\n{'=' * 70}")
    print("T-F BASELINES — Summary (PR-AUC, XGBoost)")
    print(f"{'=' * 70}")

    for fname in sorted(all_results.keys(), key=lambda n:
        all_results[n]['classifiers'].get('XGBoost', {}).get('pr_mean', 0), reverse=True):
        xgb_pr = all_results[fname]['classifiers'].get('XGBoost', {}).get('pr_mean', np.nan)
        rf_pr = all_results[fname]['classifiers'].get('RF', {}).get('pr_mean', np.nan)
        knn_pr = all_results[fname]['classifiers'].get('kNN', {}).get('pr_mean', np.nan)
        print(f"  {fname:<25s} XGB={xgb_pr:.4f}  RF={rf_pr:.4f}  kNN={knn_pr:.4f}  ({all_results[fname]['n_features']}d)")

    # Save
    out_json = RESULTS_DIR / "phase1d_tf_baselines.json"
    with open(out_json, 'w') as f:
        json.dump({
            'config': {'stft': STFT_CONFIG, 'wavelet': WAVELET_CONFIG, 'mfcc': MFCC_CONFIG},
            'n_positives': len(pos_idx), 'n_negatives': len(neg_idx),
            'true_baseline_pr': true_baseline_pr, 'n_folds': len(fold_passes),
            'results': all_results,
        }, f, indent=2, default=str)
    print(f"\nResults saved: {out_json}")
    print("DONE.")
