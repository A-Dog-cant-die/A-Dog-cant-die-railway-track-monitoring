"""
Region 5 Cochlear Multi-Variant Front-End v3 — PER-PASS continuous processing.
核心优化: 每个pass只做一次降采样+滤波器组+包络, 然后切片→提取特征.

接入方式 (6种):
  1. ch_energy     — 每通道RMS能量 (最基础)
  2. ch_envelope   — 每通道包络统计 (mean/std/peak, 模拟IHC)
  3. spectral_shape — 频谱形状 (centroid/spread/skew/kurtosis/flatness/rolloff/entropy)
  4. band_energy   — 4频段聚合能量
  5. modulation    — 时间调制特征 (depth/rate/burstiness)
  6. inter_ch_corr — 通道间相关性 (耦合)

滤波器组配置 (3种, 针对捣固低频特性):
  - coch_low:  8ch,   5-150Hz,  fs=500Hz   (超低频)
  - coch_mid:  16ch, 10-300Hz,  fs=1000Hz  (低中频)
  - coch_wide: 24ch, 20-800Hz,  fs=2000Hz  (宽带)

总计: 3 configs × 6 extractors × 3 axes = 54 组特征
预计维度: ~800d per window
预计耗时: 2-4小时 (本地CPU, 544 passes × 112,888 windows)
"""
import sys, os, time, warnings, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate, hilbert
from scipy.stats import skew, kurtosis
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import design_filterbank, apply_filterbank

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

# ═══════════════════════════════════════════════════════════════════
# 滤波器组配置
# ═══════════════════════════════════════════════════════════════════
FILTERBANK_CONFIGS = {
    'coch_low':  {'f_min': 5,   'f_max': 150,  'n_ch': 8,  'fs': 500},
    'coch_mid':  {'f_min': 10,  'f_max': 300,  'n_ch': 16, 'fs': 1000},
    'coch_wide': {'f_min': 20,  'f_max': 800,  'n_ch': 24, 'fs': 2000},
}

# ═══════════════════════════════════════════════════════════════════
# 6种特征提取器
# ═══════════════════════════════════════════════════════════════════

def extract_ch_energy(coch_seg, env_seg, f_centers, n_ch):
    """每通道RMS能量"""
    ch_rms = np.sqrt(np.mean(coch_seg ** 2, axis=0) + 1e-12)
    return {f'ce{i}': float(ch_rms[i]) for i in range(n_ch)}

def extract_ch_envelope(coch_seg, env_seg, f_centers, n_ch):
    """每通道包络统计 (IHC输出)"""
    feats = {}
    for i in range(n_ch):
        ev = env_seg[:, i]
        feats[f'env_mean{i}'] = float(np.mean(ev))
        feats[f'env_std{i}'] = float(np.std(ev))
        feats[f'env_peak{i}'] = float(np.max(ev))
    return feats

def extract_spectral_shape(coch_seg, env_seg, f_centers, n_ch):
    """频谱形状特征"""
    ch_rms = np.sqrt(np.mean(coch_seg ** 2, axis=0) + 1e-12)
    w = ch_rms / (ch_rms.sum() + 1e-12)
    centroid = np.sum(f_centers * w)
    spread = np.sqrt(np.sum(((f_centers - centroid) ** 2) * w))
    ch_db = 10.0 * np.log10(ch_rms + 1e-12)
    # Spectral flatness
    gm = np.exp(np.mean(np.log(ch_rms + 1e-12)))
    am = np.mean(ch_rms) + 1e-12
    # Spectral rolloff
    cumsum = np.cumsum(ch_rms)
    rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
    # Spectral entropy
    went = ch_rms / (ch_rms.sum() + 1e-12)
    entropy = -np.sum(went * np.log2(went + 1e-12))
    return {
        'centroid': float(centroid),
        'spread': float(spread),
        'skew': float(skew(ch_db)) if n_ch > 2 else 0.0,
        'kurtosis': float(kurtosis(ch_db)) if n_ch > 3 else 0.0,
        'flatness': float(gm / am),
        'rolloff': float(f_centers[min(rolloff_idx, n_ch - 1)]),
        'entropy': float(entropy),
    }

def extract_band_energy(coch_seg, env_seg, f_centers, n_ch):
    """4频段聚合能量"""
    ch_rms = np.sqrt(np.mean(coch_seg ** 2, axis=0) + 1e-12)
    edges = np.linspace(0, n_ch, 5, dtype=int)
    feats = {}
    for b in range(4):
        lo, hi = edges[b], edges[b + 1]
        be = ch_rms[lo:hi]
        feats[f'b{b}_energy'] = float(np.log1p(np.sum(be)))
        feats[f'b{b}_peak'] = float(np.max(be)) if hi > lo else 0.0
        feats[f'b{b}_centroid'] = float(np.sum(f_centers[lo:hi] * be) / (np.sum(be) + 1e-12)) if hi > lo else 0.0
    return feats

def extract_modulation(coch_seg, env_seg, f_centers, n_ch):
    """时间调制特征"""
    env_sum = np.sum(env_seg, axis=1)
    env_mean = np.mean(env_sum) + 1e-12
    if len(env_sum) > 32:
        depth = float(np.std(env_sum) / env_mean)
        rate = float(np.sum(np.diff(np.signbit(env_sum - np.mean(env_sum))) != 0) / len(env_sum))
        burst = float(np.max(env_sum) / env_mean)
    else:
        depth, rate, burst = 0.0, 0.0, 0.0
    return {'mod_depth': depth, 'mod_rate': rate, 'mod_burstiness': burst}

def extract_inter_ch_corr(coch_seg, env_seg, f_centers, n_ch):
    """通道间相关性 (cochlear coupling)"""
    feats = {}
    if n_ch >= 4:
        for i in range(0, n_ch - 1, 2):
            if np.std(env_seg[:, i]) > 1e-10 and np.std(env_seg[:, i+1]) > 1e-10:
                c = np.corrcoef(env_seg[:, i], env_seg[:, i+1])[0, 1]
                feats[f'corr_{i}_{i+1}'] = float(c) if not np.isnan(c) else 0.0
            else:
                feats[f'corr_{i}_{i+1}'] = 0.0
    return feats

# 注册表: (名称, 函数, 每通道倍数, 固定维度)
EXTRACTORS = [
    ('ch_energy',     extract_ch_energy,     1, 0),
    ('ch_envelope',   extract_ch_envelope,   3, 0),
    ('spectral_shape', extract_spectral_shape, 0, 7),
    ('band_energy',   extract_band_energy,   0, 12),
    ('modulation',    extract_modulation,    0, 3),
    ('inter_ch_corr', extract_inter_ch_corr, 0, 0),  # dynamic: n_ch//2
]

def feature_dim_for_config(cfg_name):
    """计算某个config × 所有extractor的特征维度"""
    cfg = FILTERBANK_CONFIGS[cfg_name]
    n_ch = cfg['n_ch']
    total = 0
    for ename, efunc, per_ch, fixed in EXTRACTORS:
        if ename == 'inter_ch_corr':
            total += n_ch // 2
        elif per_ch > 0:
            total += n_ch * per_ch
        else:
            total += fixed
    return total

# ═══════════════════════════════════════════════════════════════════
# Helpers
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

def design_all_filterbanks():
    banks = {}
    for name, cfg in FILTERBANK_CONFIGS.items():
        filters, f_centers = design_filterbank(cfg['f_min'], cfg['f_max'], cfg['n_ch'], cfg['fs'])
        banks[name] = (filters, f_centers, cfg['fs'])
        print(f"  {name}: {cfg['n_ch']}ch, {cfg['f_min']}-{cfg['f_max']}Hz, "
              f"fs={cfg['fs']}Hz, CF=[{f_centers[0]:.1f}..{f_centers[-1]:.1f}]Hz")
    return banks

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
# Core: per-pass processing
# ═══════════════════════════════════════════════════════════════════

def process_pass(p_info, filterbanks, p_wins, track):
    """
    处理单个pass: 降采样→滤波器组→包络→切片→提取特征.
    返回: list of feature dicts
    """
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

    # ── Per-config: 降采样+滤波器组+包络 (全信号, 只做一次!) ──
    coch_data = {}  # {cfg_name: {axis_idx: {coch, env, f_centers, ds_factor, ds_len}}}
    for cfg_name, (filters, f_centers, coch_fs) in filterbanks.items():
        coch_data[cfg_name] = {}
        for ai in range(3):
            v_data = axis_data.get(ai)
            if v_data is None:
                coch_data[cfg_name][ai] = None
                continue
            # 降采样
            ds_factor = max(1, 6400 // coch_fs)
            if ds_factor > 1:
                v_ds = decimate(v_data.astype(np.float64), ds_factor, ftype='fir')
            else:
                v_ds = v_data.copy()
            # 滤波器组
            v_clean = v_ds - np.mean(v_ds)
            coch = apply_filterbank(v_clean, filters)
            # 包络 (IHC)
            coch_rect = np.maximum(coch, 0)
            env = np.abs(hilbert(coch_rect, axis=0))
            coch_data[cfg_name][ai] = {
                'coch': coch, 'env': env, 'f_centers': f_centers,
                'ds_factor': ds_factor, 'ds_len': len(v_ds),
            }

    # ── 每个window切片提取特征 ──
    for _, wr in p_wins.iterrows():
        ws, we = wr['window_start'], wr['window_end']
        feats = {'pass_id': p, 'center_pos': wr['center_pos']}

        for cfg_name in FILTERBANK_CONFIGS:
            cfg = FILTERBANK_CONFIGS[cfg_name]
            n_ch = cfg['n_ch']
            for ai, aname in enumerate(AXES):
                cdata = coch_data[cfg_name].get(ai)
                if cdata is None:
                    _fill_zeros(feats, cfg_name, aname, n_ch)
                    continue

                mask = (m_sorted >= ws) & (m_sorted < we)
                if mask.sum() < 2:
                    _fill_zeros(feats, cfg_name, aname, n_ch)
                    continue

                i0_acc = max(0, int(v_sorted[mask].min()) - 10)
                i1_acc = min(min_len, int(v_sorted[mask].max()) + 10)
                df = cdata['ds_factor']
                i0_ds = i0_acc // df
                i1_ds = min(cdata['ds_len'], (i1_acc + df - 1) // df)

                if i1_ds - i0_ds < 16:
                    _fill_zeros(feats, cfg_name, aname, n_ch)
                    continue

                coch_seg = cdata['coch'][i0_ds:i1_ds, :]
                env_seg = cdata['env'][i0_ds:i1_ds, :]
                fcs = cdata['f_centers']

                # 6种提取器
                for ename, efunc, per_ch, fixed in EXTRACTORS:
                    prefix = f'{cfg_name}_{ename}_{aname}'
                    try:
                        ef = efunc(coch_seg, env_seg, fcs, n_ch)
                        for k, v in ef.items():
                            feats[f'{prefix}_{k}'] = float(v) if not np.isnan(float(v)) and not np.isinf(float(v)) else 0.0
                    except Exception:
                        pass  # 提取器失败时跳过, fill_zeros已预填

        results.append(feats)

    return results

def _fill_zeros(feats, cfg_name, axis_name, n_ch):
    """预填零值 (确保column一致性)"""
    for ename, efunc, per_ch, fixed in EXTRACTORS:
        prefix = f'{cfg_name}_{ename}_{axis_name}'
        if ename == 'ch_energy':
            for i in range(n_ch): feats[f'{prefix}_ce{i}'] = 0.0
        elif ename == 'ch_envelope':
            for i in range(n_ch):
                feats[f'{prefix}_env_mean{i}'] = 0.0
                feats[f'{prefix}_env_std{i}'] = 0.0
                feats[f'{prefix}_env_peak{i}'] = 0.0
        elif ename == 'spectral_shape':
            for s in ['centroid', 'spread', 'skew', 'kurtosis', 'flatness', 'rolloff', 'entropy']:
                feats[f'{prefix}_{s}'] = 0.0
        elif ename == 'band_energy':
            for b in range(4):
                feats[f'{prefix}_b{b}_energy'] = 0.0
                feats[f'{prefix}_b{b}_peak'] = 0.0
                feats[f'{prefix}_b{b}_centroid'] = 0.0
        elif ename == 'modulation':
            for s in ['mod_depth', 'mod_rate', 'mod_burstiness']:
                feats[f'{prefix}_{s}'] = 0.0
        elif ename == 'inter_ch_corr':
            for i in range(0, n_ch - 1, 2):
                feats[f'{prefix}_corr_{i}_{i+1}'] = 0.0

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 70)
    print("COCHLEAR MULTI-VARIANT FRONT-END v3 — Per-Pass Continuous")
    print("=" * 70)

    # [1] Filterbanks
    print("\n[1/5] Designing GammaTone filterbanks...")
    t0 = time.time()
    filterbanks = design_all_filterbanks()
    print(f"  Done ({time.time()-t0:.1f}s)")

    # Feature dimensions
    print("\n  Feature dimensions per config per axis:")
    for cfg_name in FILTERBANK_CONFIGS:
        d = feature_dim_for_config(cfg_name)
        print(f"    {cfg_name}: {d}d × 3 axes = {d*3}d")
    total_d = sum(feature_dim_for_config(c) * 3 for c in FILTERBANK_CONFIGS)
    print(f"    TOTAL: {total_d}d")

    # [2] Load metadata
    print("\n[2/5] Loading window metadata...")
    windows_df = pd.read_parquet(WORKSPACE / "data_processed/windows_region5.parquet")
    print(f"  Windows: {len(windows_df)}")

    valid_passes = build_manifest()
    print(f"  Valid passes: {len(valid_passes)}")
    window_pass_ids = set(windows_df['pass_id'].unique())
    process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]
    print(f"  Passes to process: {len(process_passes)}")

    track = load_track(5)

    # [3] Process
    print(f"\n[3/5] Processing passes (per-pass continuous cochleogram)...")
    print(f"  Strategy: decimate → filterbank → hilbert ONCE per pass, then slice windows")
    sys.stdout.flush()
    all_features = []
    n_failed = 0
    t_start = time.time()
    t_pass_start = time.time()
    REPORT_EVERY = 10
    CHECKPOINT_EVERY = 100
    checkpoint_path = WORKSPACE / "data_processed/cochlear_v3_checkpoint.parquet"

    for pi, p_info in enumerate(process_passes):
        try:
            p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
            t0_pass = time.time()
            feats = process_pass(p_info, filterbanks, p_wins, track)
            t_pass = time.time() - t0_pass
            all_features.extend(feats)

            # Per-pass timing (first 5 passes for diagnostics)
            if pi < 5:
                print(f"  [{pi+1}] {p_info['pass_id']}: {len(feats)} windows, {t_pass:.1f}s")
                sys.stdout.flush()
        except Exception as e:
            n_failed += 1
            t_pass = time.time() - t0_pass
            if n_failed <= 5:
                print(f"  FAIL [{pi+1}] {p_info['pass_id']}: {type(e).__name__}: {str(e)[:150]} ({t_pass:.1f}s)")
                sys.stdout.flush()
                traceback.print_exc()

        # Progress report
        if (pi + 1) % REPORT_EVERY == 0:
            elapsed = time.time() - t_start
            rate = (pi + 1 - n_failed) / max(elapsed, 1)
            eta = (len(process_passes) - pi - 1) / max(rate, 0.001)
            mem_mb = len(all_features) * 850 * 8 / 1e6  # rough estimate
            print(f"  [{pi+1}/{len(process_passes)}] {elapsed/60:.1f}min elapsed, "
                  f"{rate:.2f} pass/s, ETA {eta/60:.1f}min, "
                  f"records={len(all_features)}, failed={n_failed}")
            sys.stdout.flush()

        # Save checkpoint
        if (pi + 1) % CHECKPOINT_EVERY == 0 and len(all_features) > 0:
            t_ckpt = time.time()
            ckpt = pd.DataFrame(all_features)
            ckpt.to_parquet(checkpoint_path, index=False)
            print(f"    Checkpoint saved ({time.time()-t_ckpt:.1f}s)")
            sys.stdout.flush()

    total_time = time.time() - t_start
    print(f"\n  Done: {len(all_features)} records, {n_failed} failed, "
          f"{total_time:.0f}s ({total_time/60:.1f}min)")

    # [4] Build DataFrame
    print(f"\n[4/5] Building feature DataFrame...")
    coch_df = pd.DataFrame(all_features)
    for col in coch_df.columns:
        if col not in ('pass_id', 'center_pos') and coch_df[col].dtype in ('float64', 'float32'):
            coch_df[col] = coch_df[col].fillna(0.0)

    feat_cols = [c for c in coch_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"  Shape: {coch_df.shape}, Feature columns: {len(feat_cols)}")

    # Merge with existing
    features_df = pd.read_parquet(WORKSPACE / "data_processed/features_region5_combined.parquet")
    merged = features_df.merge(coch_df, on=['pass_id', 'center_pos'], how='inner')
    print(f"  Merged: {len(merged)} windows")

    # [5] Save
    print(f"\n[5/5] Saving...")
    out_path = WORKSPACE / "data_processed/features_region5_cochlear_v3.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path}")

    # Cleanup checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\n{'=' * 70}")
    print("EXTRACTION COMPLETE")
    print(f"Passes: {len(process_passes)-n_failed}/{len(process_passes)}")
    print(f"Time: {total_time/60:.1f} min")
    print(f"Features: {len(feat_cols)} cochlear columns")
    print(f"{'=' * 70}")
