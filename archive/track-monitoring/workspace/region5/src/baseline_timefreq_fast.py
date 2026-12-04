"""
Phase 1d (FAST): Time-Frequency Baselines — Per-Pass Continuous Processing.
Same strategy as extract_cochlear_v3.py: decimate → transform ONCE per pass, then slice windows.
~20-30x faster than per-window raw signal processing.

Expected runtime: ~30-60 min for 541 passes.

Feature sets:
  - STFT: Mel-scale spectrogram bin energies (64 bins × 3 axes = 192d)
  - Wavelet: Discrete Wavelet Transform detail/approx energy per level (8 levels × 3 axes = 72d)
  - MFCC: MFCC-like via FFT mel binning → DCT → statistical summary (39d × 3 axes = 117d)
"""
import sys, os, time, warnings, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate, stft, spectrogram
from scipy.fft import fft, fftfreq
from scipy.stats import skew, kurtosis
import pywt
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
RESULTS_DIR = WORKSPACE / "experiments/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
AXES = ['x', 'y', 'z']
FS_ORIG = 6400
TARGET_FS = 500  # Downsampled rate for T-F transforms (same as coch_low)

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
# Fast T-F Transforms (per-pass, then slice windows)
# ═══════════════════════════════════════════════════════════════════

def compute_stft_features(segment, fs, n_mel=32):
    """Mel-scale spectrogram → per-bin mean/std energy. Fast FFT-based."""
    nperseg = min(256, len(segment) // 2)
    noverlap = nperseg // 2
    if nperseg < 16:
        return {f'mel{i}_mean': 0.0 for i in range(n_mel)}

    f, t, Zxx = spectrogram(segment, fs=fs, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(Zxx)

    # Mel binning
    f_max = fs / 2
    mel_edges = np.logspace(np.log10(5), np.log10(f_max), n_mel + 1)

    feats = {}
    for i in range(n_mel):
        mask = (f >= mel_edges[i]) & (f < mel_edges[i + 1])
        if mask.sum() > 0:
            band = power[mask, :]
            feats[f'mel{i}_mean'] = float(np.mean(band))
            feats[f'mel{i}_std'] = float(np.std(band))
        else:
            feats[f'mel{i}_mean'] = 0.0
            feats[f'mel{i}_std'] = 0.0

    return feats


def compute_dwt_features(segment, fs, wavelet='db4', n_levels=6):
    """Discrete Wavelet Transform → detail/approx energy per level. Fast!"""
    try:
        coeffs = pywt.wavedec(segment, wavelet, level=min(n_levels, pywt.dwt_max_level(len(segment), pywt.Wavelet(wavelet))))
    except Exception:
        coeffs = [segment] + [np.zeros(1)] * n_levels

    feats = {}
    # Energy per detail level + approximation
    for level, coeff in enumerate(coeffs):
        name = f'apprx' if level == 0 else f'detail{level-1}'
        c = np.asarray(coeff)
        feats[f'dwt_{name}_energy'] = float(np.log1p(np.sum(c ** 2)))
        feats[f'dwt_{name}_std'] = float(np.std(c)) if len(c) > 1 else 0.0
        feats[f'dwt_{name}_max'] = float(np.max(np.abs(c)))

    return feats


def compute_mfcc_like_features(segment, fs, n_mels=26, n_mfcc=13):
    """Fast MFCC-like: mel filterbank energy → log → DCT → per-coefficient stats."""
    nperseg = min(256, len(segment) // 2)
    noverlap = nperseg // 2
    if nperseg < 16:
        return {f'mfcc{i}_stat': 0.0 for i in range(n_mfcc)}

    # Spectrogram frames
    f, t, Zxx = spectrogram(segment, fs=fs, nperseg=nperseg, noverlap=noverlap, window='hann')
    power = np.abs(Zxx) ** 2  # (freq, frames)

    # Mel filterbank
    f_max = fs / 2
    mel_centers = np.logspace(np.log10(20), np.log10(f_max), n_mels)
    mel_centers_bin = np.floor(mel_centers * nperseg / fs).astype(int)
    mel_centers_bin = np.clip(mel_centers_bin, 0, nperseg // 2)

    # Filterbank energies per frame
    n_frames = power.shape[1]
    mel_energies = np.zeros((n_mels, n_frames))
    for j in range(n_mels):
        lo = max(0, mel_centers_bin[j] - 2)
        hi = min(power.shape[0], mel_centers_bin[j] + 2)
        if hi > lo:
            mel_energies[j, :] = power[lo:hi, :].mean(axis=0)

    # Log + DCT
    log_mel = np.log10(mel_energies + 1e-12)
    mfcc_frames = np.zeros((n_mfcc, n_frames))
    for k in range(n_mfcc):
        mfcc_frames[k, :] = np.sum(log_mel * np.cos(np.pi * k * (np.arange(n_mels)[:, None] + 0.5) / n_mels), axis=0)

    # Statistical summary per MFCC coefficient
    feats = {}
    for i in range(n_mfcc):
        coeffs = mfcc_frames[i, :]
        feats[f'mfcc{i}_mean'] = float(np.mean(coeffs))
        feats[f'mfcc{i}_std'] = float(np.std(coeffs))
        if len(coeffs) > 1:
            feats[f'mfcc{i}_delta_mean'] = float(np.mean(np.diff(coeffs)))

    # Global MFCC statistics
    all_coeffs = mfcc_frames.flatten()
    feats['mfcc_global_mean'] = float(np.mean(all_coeffs))
    feats['mfcc_global_std'] = float(np.std(all_coeffs))
    feats['mfcc_global_skew'] = float(skew(all_coeffs)) if len(all_coeffs) > 2 else 0.0

    return feats


# ═══════════════════════════════════════════════════════════════════
# Per-Pass Processing (decimate ONCE, then slice)
# ═══════════════════════════════════════════════════════════════════

def process_pass_tf_fast(p_info, p_wins, track):
    """Per-pass continuous: decimate once, slice per window, extract T-F."""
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

    # ── Decimate ONCE per axis (same strategy as cochlear v3) ──
    ds_factor = max(1, FS_ORIG // TARGET_FS)
    ds_data = {}
    for ai in range(3):
        v_data = axis_data.get(ai)
        if v_data is None:
            ds_data[ai] = None
            continue
        if ds_factor > 1 and len(v_data) > ds_factor * 16:
            v_ds = decimate(v_data.astype(np.float64), ds_factor, ftype='fir')
            v_ds = v_ds - np.mean(v_ds)
        else:
            v_ds = v_data - np.mean(v_data)
        ds_data[ai] = (v_ds, len(v_ds))

    # ── Per-window slicing + T-F extraction ──
    for _, wr in p_wins.iterrows():
        ws, we = wr['window_start'], wr['window_end']
        feats = {'pass_id': p, 'center_pos': wr['center_pos']}

        for ai, aname in enumerate(AXES):
            dsd = ds_data.get(ai)
            if dsd is None:
                _fill_tf_zero(feats, aname)
                continue

            v_ds, ds_len = dsd
            mask = (m_sorted >= ws) & (m_sorted < we)
            if mask.sum() < 2:
                _fill_tf_zero(feats, aname)
                continue

            i0 = max(0, int(v_sorted[mask].min() // ds_factor) - 4)
            i1 = min(ds_len, int(v_sorted[mask].max() // ds_factor) + 4)

            if i1 - i0 < 16:
                _fill_tf_zero(feats, aname)
                continue

            seg = v_ds[i0:i1]  # Already decimated!

            # Extract all 3 T-F representations
            try:
                stft_f = compute_stft_features(seg, TARGET_FS)
                for k, v in stft_f.items():
                    feats[f'{aname}_stft_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

                dwt_f = compute_dwt_features(seg, TARGET_FS)
                for k, v in dwt_f.items():
                    feats[f'{aname}_dwt_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0

                mfcc_f = compute_mfcc_like_features(seg, TARGET_FS)
                for k, v in mfcc_f.items():
                    feats[f'{aname}_mfcc_{k}'] = float(v) if not (np.isnan(float(v)) or np.isinf(float(v))) else 0.0
            except Exception:
                _fill_tf_zero(feats, aname)

        results.append(feats)

    return results


def _fill_tf_zero(feats, axis_name):
    """Zero fill for a failed axis."""
    for i in range(32):
        feats[f'{axis_name}_stft_mel{i}_mean'] = 0.0
        feats[f'{axis_name}_stft_mel{i}_std'] = 0.0
    for level in range(7):
        for s in ['energy', 'std', 'max']:
            name = f'apprx' if level == 0 else f'detail{level-1}'
            feats[f'{axis_name}_dwt_dwt_{name}_{s}'] = 0.0
    for i in range(13):
        feats[f'{axis_name}_mfcc_mfcc{i}_mean'] = 0.0
        feats[f'{axis_name}_mfcc_mfcc{i}_std'] = 0.0
        feats[f'{axis_name}_mfcc_mfcc{i}_delta_mean'] = 0.0
    feats[f'{axis_name}_mfcc_mfcc_global_mean'] = 0.0
    feats[f'{axis_name}_mfcc_mfcc_global_std'] = 0.0
    feats[f'{axis_name}_mfcc_mfcc_global_skew'] = 0.0


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("PHASE 1d (FAST): TIME-FREQUENCY BASELINES")
    print("Per-pass continuous: decimate ONCE → slice windows → T-F")
    print(f"Target FS: {TARGET_FS} Hz (from {FS_ORIG} Hz)")
    print("=" * 70)

    print("\n[1] Loading metadata...")
    windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
    print(f"  Windows: {len(windows_df)}")

    valid_passes = build_manifest()
    window_pass_ids = set(windows_df['pass_id'].unique())
    process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]
    print(f"  Valid passes: {len(valid_passes)}, To process: {len(process_passes)}")

    track = load_track(5)

    # Feature dimensions
    print(f"\n  Feature dimensions per axis (~500 Hz signal):")
    print(f"    STFT:  ~64d (32 mel bins × 2 stats)")
    print(f"    DWT:   ~21d (7 levels × 3 stats)")
    print(f"    MFCC:  ~42d (13 coeffs × 3 stats + 3 global)")
    print(f"    Total: ~127d × 3 axes = ~381d")

    ckpt_path = WORKSPACE / "data_processed/tf_fast_checkpoint.parquet"
    resume_from = 0
    all_features = []

    if ckpt_path.exists():
        ckpt_df = pd.read_parquet(ckpt_path)
        all_features = ckpt_df.to_dict('records')
        done_passes = set(ckpt_df['pass_id'].unique())
        resume_from = sum(1 for p in process_passes if p['pass_id'] in done_passes)
        print(f"\n  Resuming from {resume_from}/{len(process_passes)}")

    # Process
    print(f"\n[2] Extracting T-F features ({len(process_passes)} passes)...")
    sys.stdout.flush()
    n_failed = 0
    t_start = time.time()

    for pi in range(resume_from, len(process_passes)):
        p_info = process_passes[pi]
        try:
            p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
            t0 = time.time()
            feats = process_pass_tf_fast(p_info, p_wins, track)
            elapsed = time.time() - t0
            all_features.extend(feats)
            if pi < 3:
                print(f"  [{pi+1}] {p_info['pass_id']}: {len(feats)}w, {elapsed:.1f}s")
                sys.stdout.flush()
        except Exception as e:
            n_failed += 1
            if n_failed <= 5:
                import traceback
                print(f"  FAIL [{pi+1}]: {type(e).__name__}: {e}")
                traceback.print_exc()

        if (pi + 1) % 20 == 0:
            elapsed_total = time.time() - t_start
            done = pi + 1 - resume_from
            rate = (done - n_failed) / max(elapsed_total, 1)
            eta = (len(process_passes) - pi - 1) / max(rate, 0.001)
            print(f"  [{pi+1}/{len(process_passes)}] {elapsed_total/60:.1f}min, "
                  f"rate={rate:.2f}/s, ETA {eta/60:.1f}min, "
                  f"records={len(all_features)}, fail={n_failed}")
            sys.stdout.flush()

        if (pi + 1) % 100 == 0 and len(all_features) > 0:
            pd.DataFrame(all_features).to_parquet(ckpt_path, index=False)
            print(f"    Checkpoint saved")
            sys.stdout.flush()

    # Save
    print(f"\n[3] Saving...")
    tf_df = pd.DataFrame(all_features)
    feat_cols = [c for c in tf_df.columns if c not in ('pass_id', 'center_pos')]
    for col in feat_cols:
        if tf_df[col].dtype in ('float64', 'float32'):
            tf_df[col] = tf_df[col].fillna(0.0).clip(-1e10, 1e10)

    out_path = WORKSPACE / "data_processed/features_tf_fast.parquet"
    tf_df.to_parquet(out_path, index=False)
    print(f"  Shape: {tf_df.shape}, Features: {len(feat_cols)}d")
    print(f"  Saved: {out_path}")

    if ckpt_path.exists():
        ckpt_path.unlink()

    total_t = time.time() - t_start
    print(f"  Total time: {total_t/60:.1f} min")

    # ═══════════════════════════════════════════════════════════════
    # EVALUATION
    # ═══════════════════════════════════════════════════════════════
    print(f"\n{'=' * 70}")
    print("EVALUATION")
    print(f"{'=' * 70}")

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    import xgboost as xgb

    features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_cochlear_v3.parquet")
    labels_df = pd.read_csv(WORKSPACE / "data_processed/labels_strict60_region5.csv")

    merged = features_df.merge(tf_df, on=['pass_id', 'center_pos'], how='inner')
    print(f"  Merged: {len(merged)} windows")

    merged['_key'] = merged['pass_id'] + '_' + merged['center_pos'].round(1).astype(str)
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

    print(f"  Positives: {len(pos_idx)}, Negatives: {len(neg_idx)}, Folds: {len(fold_passes)}")

    # Feature sets
    CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
    all_coch = [c for c in features_df.columns if any(c.startswith(cfg + '_') for cfg in CONFIGS)]
    stft_c = [c for c in feat_cols if '_stft_' in c]
    dwt_c = [c for c in feat_cols if '_dwt_' in c]
    mfcc_c = [c for c in feat_cols if '_mfcc_' in c]

    FS = {
        'STFT': stft_c, 'DWT': dwt_c, 'MFCC': mfcc_c,
        'TF-All': stft_c + dwt_c + mfcc_c,
        'Cochlear-846d': all_coch,
        'Coch+TF': all_coch + stft_c + dwt_c + mfcc_c,
    }

    CLASSIFIERS = {
        'kNN': lambda: KNeighborsClassifier(n_neighbors=5),
        'XGBoost': lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=len(neg_idx)/max(len(pos_idx),1),
            random_state=42, verbosity=0, n_jobs=1),
        'RF': lambda: RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=4,
            class_weight='balanced', random_state=42, n_jobs=-1),
    }

    all_results = {}
    for fname, fcols in FS.items():
        if not fcols: continue
        X = np.nan_to_num(merged[fcols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X = np.clip(X, -1e10, 1e10)
        scaler = StandardScaler(); X_s = scaler.fit_transform(X[all_idx])
        pca = PCA(n_components=min(50, len(fcols)), random_state=42); X_pca = pca.fit_transform(X_s)

        print(f"\n  {fname} ({len(fcols)}d):")
        fs_res = {}
        for cn, cfn in CLASSIFIERS.items():
            t0 = time.time()
            scores = []
            for tp in fold_passes:
                te = pass_arr == tp; tr = ~te
                if te.sum() < 2 or y_all[tr].sum() < 1: continue
                Xtr, ytr = X_pca[tr], y_all[tr]; Xte, yte = X_pca[te], y_all[te]
                try:
                    clf = cfn(); clf.fit(Xtr, ytr)
                    proba = clf.predict_proba(Xte)[:, 1]
                    scores.append({'pr': average_precision_score(yte, proba)})
                except Exception: scores.append({'pr': np.nan})
            prs = [s['pr'] for s in scores if not np.isnan(s['pr'])]
            fs_res[cn] = {'pr_mean': float(np.mean(prs)) if prs else np.nan,
                          'pr_std': float(np.std(prs)) if prs else np.nan,
                          'time_s': float(time.time()-t0)}
            print(f"    {cn:>8s}: PR={fs_res[cn]['pr_mean']:.4f}±{fs_res[cn]['pr_std']:.4f}")
        all_results[fname] = {'n_features': len(fcols), 'classifiers': fs_res}

    print(f"\nSummary (XGBoost):")
    for n in sorted(all_results, key=lambda n: all_results[n]['classifiers'].get('XGBoost',{}).get('pr_mean',0), reverse=True):
        print(f"  {n:<20s} {all_results[n]['classifiers'].get('XGBoost',{}).get('pr_mean',0):.4f}  ({all_results[n]['n_features']}d)")

    json.dump({'n_pos': len(pos_idx), 'n_neg': len(neg_idx), 'n_folds': len(fold_passes), 'results': all_results},
              open(RESULTS_DIR / "phase1d_tf_fast.json", 'w'), indent=2, default=str)
    print(f"\nSaved: phase1d_tf_fast.json\nDONE.")
