"""
Fast CWT (Morlet) feature extraction — same per-pass pipeline as baseline_timefreq_fast.py.
Uses FFT-based CWT for speed (~100x faster than scipy time-domain cwt).

Feature set:
  - 40 log-spaced scales (5–500 Hz) × mean/std energy × 3 axes = 240d
  - Global stats (centroid, entropy, peak scale, flux) per axis = 12d
  - Total: ~252d
"""
import sys, os, time, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate
from scipy.fft import fft, ifft, fftfreq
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

R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
AXES = ['x', 'y', 'z']
FS_ORIG = 6400
TARGET_FS = 500

# CWT config
N_SCALES = 40
F_MIN = 5.0    # Hz
F_MAX = 500.0  # Hz (Nyquist at target_fs)
W0 = 6.0       # Morlet center frequency (standard)

# ── Helpers ──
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
# FFT-based CWT (Morlet)
# ═══════════════════════════════════════════════════════════════════

def morlet_ft(s, omega, w0=W0):
    """Morlet wavelet in frequency domain (Fourier transform)."""
    # psi_hat(s*w) = pi^(-1/4) * H(w) * exp(-(s*w - w0)^2 / 2)
    # where H(w) is Heaviside step
    sw = s * omega
    result = np.zeros_like(sw, dtype=np.complex128)
    pos = sw > 0
    result[pos] = np.pi**(-0.25) * np.exp(-0.5 * (sw[pos] - w0)**2)
    return result

def cwt_fft(signal, scales, fs):
    """Fast CWT using FFT-based convolution. Returns (n_scales, n_samples) real array."""
    n = len(signal)
    signal_ft = fft(signal)
    omega = 2.0 * np.pi * fftfreq(n, 1.0/fs)

    coeffs = np.zeros((len(scales), n), dtype=np.float64)
    for i, s in enumerate(scales):
        psi_hat = morlet_ft(s, omega)
        # Skip DC correction for speed
        cwt_ft = signal_ft * np.conj(psi_hat) * np.sqrt(2*np.pi*s)
        c_t = ifft(cwt_ft).real
        coeffs[i, :] = c_t
    return coeffs


def extract_cwt_features(segment, fs):
    """Extract CWT-based features for one axis segment."""
    n = len(segment)
    if n < 64:
        return {}

    # Design scales
    scales = np.logspace(np.log10(fs / (2*np.pi*F_MAX)), np.log10(fs / (2*np.pi*F_MIN)), N_SCALES)

    try:
        cwt_power = np.abs(cwt_fft(segment, scales, fs)) ** 2  # (n_scales, n_samples)
    except Exception:
        return {}

    feats = {}
    # Per-scale energy statistics
    for i in range(N_SCALES):
        scale_power = cwt_power[i, :]
        feats[f'cwt_scale{i}_mean'] = float(np.mean(scale_power))
        feats[f'cwt_scale{i}_std'] = float(np.std(scale_power))

    # Global CWT features
    total_per_scale = cwt_power.mean(axis=1)  # mean power per scale
    total_per_scale += 1e-12
    scale_weights = total_per_scale / total_per_scale.sum()

    # Spectral centroid (in scale index)
    centroid = np.sum(np.arange(N_SCALES) * scale_weights)
    feats['cwt_centroid'] = float(centroid)

    # Spectral entropy
    feats['cwt_entropy'] = float(-np.sum(scale_weights * np.log2(scale_weights + 1e-12)))

    # Peak scale
    feats['cwt_peak_scale'] = float(np.argmax(total_per_scale))

    # Temporal flux (frame-to-frame energy change)
    if cwt_power.shape[1] > 1:
        temp_profile = cwt_power.sum(axis=0)
        feats['cwt_flux'] = float(np.mean(np.abs(np.diff(temp_profile))))

    return feats


def process_pass_cwt(p_info, p_wins, track):
    """Per-pass: decimate ONCE, then slice per window, compute CWT."""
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

    # ── Decimate ONCE per axis ──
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

    # ── Per-window CWT extraction ──
    for _, wr in p_wins.iterrows():
        ws, we = wr['window_start'], wr['window_end']
        feats = {'pass_id': p, 'center_pos': wr['center_pos']}

        for ai, aname in enumerate(AXES):
            dsd = ds_data.get(ai)
            if dsd is None:
                continue  # missing axis → skip (dict will lack keys)

            v_ds, ds_len = dsd
            mask = (m_sorted >= ws) & (m_sorted < we)
            if mask.sum() < 2:
                continue

            i0 = max(0, int(v_sorted[mask].min() // ds_factor) - 4)
            i1 = min(ds_len, int(v_sorted[mask].max() // ds_factor) + 4)
            if i1 - i0 < 64:
                continue

            seg = v_ds[i0:i1]

            try:
                cwt_f = extract_cwt_features(seg, TARGET_FS)
                for k, v in cwt_f.items():
                    val = float(v)
                    feats[f'{aname}_cwt_{k}'] = val if not (np.isnan(val) or np.isinf(val)) else 0.0
            except Exception:
                pass  # skip failed CWT

        results.append(feats)

    return results


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("FAST CWT (MORLET) FEATURE EXTRACTION")
    print(f"FFT-based CWT, {N_SCALES} scales ({F_MIN}-{F_MAX} Hz), target_fs={TARGET_FS} Hz")
    print("=" * 70)

    print("\n[1] Loading metadata...")
    windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
    print(f"  Windows: {len(windows_df)}")

    valid_passes = build_manifest()
    window_pass_ids = set(windows_df['pass_id'].unique())
    process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]
    print(f"  Valid: {len(valid_passes)}, To process: {len(process_passes)}")

    track = load_track(5)
    print(f"  Track: {len(track['mileage'])} pts")

    # Expected dim: N_SCALES*2 per-axis scale stats + 4 global = ~84d per axis, ~252d total
    print(f"\n  Expected features: {N_SCALES} scales × 2 stats × 3 axes + global = ~{N_SCALES*2*3 + 12}d per window")

    ckpt_path = WORKSPACE / "data_processed/cwt_fast_checkpoint.parquet"
    resume_from = 0
    all_features = []

    if ckpt_path.exists():
        ckpt_df = pd.read_parquet(ckpt_path)
        all_features = ckpt_df.to_dict('records')
        done_passes = set(ckpt_df['pass_id'].unique())
        resume_from = sum(1 for p in process_passes if p['pass_id'] in done_passes)
        print(f"\n  Resuming from {resume_from}/{len(process_passes)}")

    print(f"\n[2] Extracting CWT features ({resume_from+1}→{len(process_passes)} passes)...")
    sys.stdout.flush()
    n_failed = 0
    t_start = time.time()

    for pi in range(resume_from, len(process_passes)):
        p_info = process_passes[pi]
        try:
            p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
            t0 = time.time()
            feats = process_pass_cwt(p_info, p_wins, track)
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
            remaining = len(process_passes) - pi - 1
            eta = remaining / max(rate, 0.001)
            print(f"  [{pi+1}/{len(process_passes)}] {elapsed_total/60:.1f}min, "
                  f"rate={rate:.2f}/s, ETA {eta/60:.1f}min, "
                  f"records={len(all_features)}, fail={n_failed}")
            sys.stdout.flush()

        if (pi + 1) % 100 == 0 and len(all_features) > 0:
            pd.DataFrame(all_features).to_parquet(ckpt_path, index=False)
            print(f"    Checkpoint saved")
            sys.stdout.flush()

    total_t = time.time() - t_start
    print(f"\n  Done: {len(all_features)} records, {n_failed} failed, {total_t/60:.1f}min")

    # Save
    print(f"\n[3] Saving...")
    cwt_df = pd.DataFrame(all_features)
    feat_cols = [c for c in cwt_df.columns if c not in ('pass_id', 'center_pos')]
    for col in feat_cols:
        if cwt_df[col].dtype in ('float64', 'float32'):
            cwt_df[col] = cwt_df[col].fillna(0.0).clip(-1e10, 1e10)

    out_path = WORKSPACE / "data_processed/features_cwt.parquet"
    cwt_df.to_parquet(out_path, index=False)
    print(f"  Shape: {cwt_df.shape}, Features: {len(feat_cols)}d")
    print(f"  Saved: {out_path}")

    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"\n{'='*70}")
    print("CWT EXTRACTION COMPLETE")
    print(f"{'='*70}")
