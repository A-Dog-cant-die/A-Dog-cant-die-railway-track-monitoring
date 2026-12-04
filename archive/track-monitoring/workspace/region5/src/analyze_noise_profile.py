"""
Noise-aware feature engineering — Step 1: characterize per-region noise.

Key idea (user's framing): each region has its OWN noise. Identify it per region,
then engineer noise-robust features — NOT transfer a model across regions.

Definitions:
  - noise(f)  = pass-to-pass std of feature f at FIXED healthy locations (median
                across locations). Same physical location, same track state, so the
                cross-pass spread is measurement/speed/environment noise.
  - signal(f) = |mean(f) over tamped windows - mean(f) over healthy windows|.
  - SNR(f)    = signal(f) / noise(f).  >1 => tamping change beats pass noise.

Output per region (R5, R8):
  - noise profile: which features are noise-dominated
  - SNR ranking: which features carry reliable signal despite noise
  - overlap of "reliable" (high-SNR) features between R5 and R8
"""
import os, sys, warnings, time
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path('d:/RAILWAY')

def feat_cols(df):
    return [c for c in df.columns
            if c not in ('pass_id', 'center_pos', 'date_str', 'direction', '_key')
            and df[c].dtype in ('float64', 'float32')]

def classify_feat(name):
    if any(k in name for k in ['centroid','spread','skew','kurt','flatness','slope','rolloff']):
        return 'spectral_shape'
    if 'corr_' in name: return 'inter_ch_corr'
    if 'mod_' in name: return 'modulation'
    if any(k in name for k in ['b0_','b1_','b2_','b3_']): return 'band_energy'
    if 'env_' in name: return 'ch_envelope'
    if any(k in name for k in ['ce_','energy','rms','power']): return 'ch_energy'
    return 'other'

def characterize(feat_df, labels_df, region_name):
    df = feat_df.copy()
    df['_loc'] = df['center_pos'].round(1)
    cols = feat_cols(df)

    # tamped locations (ever tamped) vs healthy (never tamped)
    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)]
    tamped_locs = set(tgt['center_pos'].round(1))
    df['_tamped_loc'] = df['_loc'].isin(tamped_locs)
    healthy = df[~df['_tamped_loc']]
    tamped = df[df['_tamped_loc']]

    n_healthy_loc = healthy['_loc'].nunique()
    n_tamped_loc = tamped['_loc'].nunique()
    print(f"\n[{region_name}] 位置总数={df['_loc'].nunique()}, "
          f"捣固位置={n_tamped_loc}, 健康位置={n_healthy_loc}", flush=True)

    # ---- noise: cross-pass std at fixed healthy locations ----
    # keep locations with >=5 passes for a stable std estimate
    pass_cnt = healthy.groupby('_loc')['pass_id'].nunique()
    good_locs = pass_cnt[pass_cnt >= 5].index
    h = healthy[healthy['_loc'].isin(good_locs)]
    loc_std = h.groupby('_loc')[cols].std(ddof=0)   # (n_loc, n_feat)
    noise = loc_std.median(axis=0)                   # median std across locations
    print(f"  健康位置(>=5 pass)用于噪音估计: {len(good_locs)} 个", flush=True)

    # ---- signal: mean separation tamped vs healthy ----
    m_tamp = tamped[cols].mean(axis=0)
    m_health = healthy[cols].mean(axis=0)
    signal = (m_tamp - m_health).abs()

    # ---- SNR ----
    snr = signal / (noise + 1e-9)

    res = pd.DataFrame({'noise': noise, 'signal': signal, 'snr': snr}, index=cols)
    res['group'] = [classify_feat(c) for c in cols]
    return res, snr, noise

def report(res, snr, region_name):
    # noise-dominated (low SNR)
    low = res.sort_values('snr')
    high = res.sort_values('snr', ascending=False)
    print(f"\n  --- [{region_name}] 噪音主导特征 (SNR 最低 10 个) ---")
    for name, row in low.head(10).iterrows():
        print(f"    {name:<40s} noise={row['noise']:8.2e} signal={row['signal']:8.2e} SNR={row['snr']:7.3f}")
    print(f"  --- [{region_name}] 可靠信号特征 (SNR 最高 10 个) ---")
    for name, row in high.head(10).iterrows():
        print(f"    {name:<40s} noise={row['noise']:8.2e} signal={row['signal']:8.2e} SNR={row['snr']:7.3f}")

    # SNR by feature group
    grp = res.groupby('group').agg(n=('snr', 'size'),
                                   median_snr=('snr', 'median'),
                                   median_noise=('noise', 'median'))
    print(f"  --- [{region_name}] 按特征组的中位 SNR 和噪音 ---")
    print(grp.round(3).to_string())

if __name__ == '__main__':
    t0 = time.time()
    print("Loading...", flush=True)
    r5_f = pd.read_parquet(ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3.parquet')
    r8_f = pd.read_parquet(ROOT / 'workspace/region8/data_processed/features_region8_cochlear_v3.parquet')
    r5_l = pd.read_csv(ROOT / 'workspace/region5/data_processed/labels_strict60_region5.csv')
    r8_l = pd.read_csv(ROOT / 'workspace/region8/data_processed/labels_strict60_region8.csv')

    common = sorted(set(feat_cols(r5_f)) & set(feat_cols(r8_f)))
    r5_f = r5_f[['pass_id','center_pos','date_str','direction'] + common]
    r8_f = r8_f[['pass_id','center_pos','date_str','direction'] + common]
    print(f"Common features: {len(common)}", flush=True)

    res5, snr5, noise5 = characterize(r5_f, r5_l, 'R5')
    res8, snr8, noise8 = characterize(r8_f, r8_l, 'R8')

    # Cross-region comparison
    print("\n" + "="*70, flush=True)
    print("R5 vs R8 噪音/SNR 对比", flush=True)
    print("="*70, flush=True)
    r, p = spearmanr(snr5, snr8)
    print(f"SNR 秩相关 R5 vs R8: r={r:.4f} (p={p:.2e})", flush=True)
    rn, pn = spearmanr(noise5, noise8)
    print(f"噪音(noise)秩相关 R5 vs R8: r={rn:.4f} (p={pn:.2e})", flush=True)

    # reliable features (SNR > median) overlap
    med5 = snr5.median(); med8 = snr8.median()
    rel5 = set(snr5[snr5 > med5].index); rel8 = set(snr8[snr8 > med8].index)
    print(f"高SNR(>中位)特征: R5={len(rel5)}, R8={len(rel8)}, 重叠={len(rel5 & rel8)}", flush=True)

    # top-50 SNR overlap
    top5 = set(snr5.sort_values(ascending=False).head(50).index)
    top8 = set(snr8.sort_values(ascending=False).head(50).index)
    print(f"Top-50 SNR 特征重叠: {len(top5 & top8)}/50", flush=True)

    # save
    out = ROOT / 'workspace/region5/experiments/results/noise_profile.json'
    import json
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        'R5': {c: {'noise': float(res5.loc[c,'noise']), 'signal': float(res5.loc[c,'signal']),
                   'snr': float(res5.loc[c,'snr']), 'group': res5.loc[c,'group']} for c in common},
        'R8': {c: {'noise': float(res8.loc[c,'noise']), 'signal': float(res8.loc[c,'signal']),
                   'snr': float(res8.loc[c,'snr']), 'group': res8.loc[c,'group']} for c in common},
        'snr_rank_corr': float(r), 'noise_rank_corr': float(rn),
    }, open(out, 'w'), indent=2)
    print(f"\nSaved: {out.name}  ({time.time()-t0:.0f}s)", flush=True)
