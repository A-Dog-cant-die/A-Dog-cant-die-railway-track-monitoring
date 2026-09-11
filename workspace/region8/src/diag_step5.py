"""Diagnostic: time each substep of process_pass Step 5."""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, 'd:/RAILWAY/workspace/region8/src')
from extract_cochlear_v3_region8_opt import (
    load_mat, load_track, haversine, medfilt, gps_to_mileage,
    design_all_filterbanks, apply_filterbank, EXTRACTORS,
    AXES, FILTERBANK_CONFIGS, MAX_TRACK_DIST_M, MEDFILT_KERNEL, PAD_SECONDS, _fill_zeros
)
from scipy.signal import decimate, hilbert

WS = Path('d:/RAILWAY/workspace/region8')
windows_df = pd.read_parquet(WS / 'data_processed/windows_region8.parquet')

ckpt = pd.read_parquet(WS / 'data_processed/cochlear_v3_checkpoint_r8.parquet')
done = set(ckpt['pass_id'].unique())
from extract_cochlear_v3_region8_opt import build_manifest
valid = build_manifest()
window_ids = set(windows_df['pass_id'].unique())
all_passes = [p for p in valid if p['pass_id'] in window_ids]
remaining = [p for p in all_passes if p['pass_id'] not in done]
p_info = remaining[0]
p = p_info['pass_id']
p_wins = windows_df[windows_df['pass_id'] == p]
print(f'Pass: {p}, {len(p_wins)} windows')

# Steps 1-4 (same as process_pass)
axis_data = {}
for ai, ch in enumerate(sorted(p_info['channels'].keys())):
    axis_data[ai] = load_mat(p_info['channels'][ch], is_gps=False).flatten().astype(np.float64)
min_len = min(len(v) for v in axis_data.values())

gps = load_mat(p_info['gps_path'], is_gps=True)
lon = gps[:, 0].astype(np.float64); lat = gps[:, 1].astype(np.float64)
ts_d = gps[:, 4].astype(np.float64)
v = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(ts_d))
lat, lon, ts_d = lat[v], lon[v], ts_d[v]
_, u = np.unique(np.column_stack([lat, lon, ts_d]), axis=0, return_index=True)
u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
track = load_track(8)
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
ts_g, mile_g = ts_d[good], mile[good]
t_sec = (ts_g - ts_g[0]) * 86400.0
t_norm = t_sec / (t_sec[-1] + 1e-10)
vib_idx = np.clip((t_norm * (min_len - 1)).astype(np.int64), 0, min_len - 1)
sort_idx = np.argsort(mile_g)
m_sorted, v_sorted = mile_g[sort_idx], vib_idx[sort_idx]

pad_samp = int(PAD_SECONDS * 6400)
global_min, global_max = min_len, 0
for _, wr in p_wins.iterrows():
    ws, we = wr['window_start'], wr['window_end']
    mask = (m_sorted >= ws) & (m_sorted < we)
    if mask.sum() < 2: continue
    i0 = int(v_sorted[mask].min())
    i1 = int(v_sorted[mask].max())
    global_min = min(global_min, max(0, i0 - pad_samp))
    global_max = max(global_max, min(min_len, i1 + pad_samp))
for ai in list(axis_data.keys()):
    axis_data[ai] = axis_data[ai][global_min:global_max]
cropped_len = min(len(v) for v in axis_data.values())

filterbanks = design_all_filterbanks()
coch_data = {}
t0 = time.time()
for cfg_name, (filters, f_centers, coch_fs) in filterbanks.items():
    coch_data[cfg_name] = {}
    for ai in range(3):
        v_data = axis_data.get(ai)
        if v_data is None: continue
        ds_factor = max(1, 6400 // coch_fs)
        if ds_factor > 1:
            v_ds = decimate(v_data.astype(np.float64), ds_factor, ftype='fir')
        else:
            v_ds = v_data.copy()
        v_clean = v_ds - np.mean(v_ds)
        coch = apply_filterbank(v_clean, filters)
        coch_rect = np.maximum(coch, 0)
        env = np.abs(hilbert(coch_rect, axis=0))
        coch_data[cfg_name][ai] = {
            'coch': coch, 'env': env, 'f_centers': f_centers,
            'ds_factor': ds_factor, 'ds_len': len(v_ds),
        }
print(f'Steps 1-4 done in {time.time()-t0:.1f}s (includes Step4 only)')

# ── Step 5: TIMED ──
t0 = time.time()
results = []
t_mask = 0.0; t_slice = 0.0; t_extract = 0.0; t_fill = 0.0
counts = {'ok': 0, 'nocdata': 0, 'nomask': 0, 'short': 0}

for wi, (_, wr) in enumerate(p_wins.iterrows()):
    ws, we = wr['window_start'], wr['window_end']
    feats = {'pass_id': p, 'center_pos': wr['center_pos']}
    for cfg_name in FILTERBANK_CONFIGS:
        cfg = FILTERBANK_CONFIGS[cfg_name]; n_ch = cfg['n_ch']
        for ai, aname in enumerate(AXES):
            cdata = coch_data[cfg_name].get(ai)
            if cdata is None:
                counts['nocdata'] += 1
                t1 = time.time(); _fill_zeros(feats, cfg_name, aname, n_ch); t_fill += time.time()-t1
                continue

            t1 = time.time()
            mask = (m_sorted >= ws) & (m_sorted < we)
            t_mask += time.time() - t1

            if mask.sum() < 2:
                counts['nomask'] += 1
                t1 = time.time(); _fill_zeros(feats, cfg_name, aname, n_ch); t_fill += time.time()-t1
                continue

            t1 = time.time()
            i0_acc = max(0, int(v_sorted[mask].min()) - global_min - 10)
            i1_acc = min(cropped_len, int(v_sorted[mask].max()) - global_min + 10)
            df = cdata['ds_factor']
            i0_ds = i0_acc // df
            i1_ds = min(cdata['ds_len'], (i1_acc + df - 1) // df)
            if i1_ds - i0_ds < 16:
                counts['short'] += 1
                t1 = time.time(); _fill_zeros(feats, cfg_name, aname, n_ch); t_fill += time.time()-t1
                continue
            coch_seg = cdata['coch'][i0_ds:i1_ds, :]
            env_seg = cdata['env'][i0_ds:i1_ds, :]
            t_slice += time.time() - t1

            t1 = time.time()
            fcs = cdata['f_centers']
            for ename, efunc, per_ch, fixed in EXTRACTORS:
                prefix = f'{cfg_name}_{ename}_{aname}'
                try:
                    ef = efunc(coch_seg, env_seg, fcs, n_ch)
                    for k, v in ef.items():
                        feats[f'{prefix}_{k}'] = float(v) if not np.isnan(float(v)) and not np.isinf(float(v)) else 0.0
                except Exception:
                    pass
            t_extract += time.time() - t1
            counts['ok'] += 1

    results.append(feats)
    if wi < 3:
        print(f'  Window {wi}: {len(feats)} features')

t_total = time.time() - t0
print(f'\nStep5: {t_total:.1f}s total for {len(results)} windows')
print(f'  mask: {t_mask:.1f}s')
print(f'  slice: {t_slice:.1f}s')
print(f'  extract: {t_extract:.1f}s')
print(f'  fill_zeros: {t_fill:.1f}s')
print(f'  counts: {counts}')
if len(results) > 0:
    print(f'  Per window: {t_total/len(results)*1000:.0f}ms')
    n_ok = counts['ok']
    if n_ok > 0:
        print(f'  Per extractor call: {t_extract/n_ok*1000:.1f}ms')
