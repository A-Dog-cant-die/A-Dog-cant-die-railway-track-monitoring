"""
First-principles noise module for railway in-service vibration.

Physics: band energy E_band ~ |track roughness|^2 * |speed transfer|^2 * |sensor gain|^2
          =  signal  *  pass_gain  *  loc_gain   (multiplicative)

Noise module removes the two multiplicative gains (self-calibrating, per-region):
  1. log transform          -> multiplicative becomes additive
  2. pass-gain removal      -> subtract per-pass median (speed/wheel/load factor)
  3. location-gain removal  -> subtract per-location median (sensor/bed factor)

After removal, the residual is the track-condition signal (what tamping changes).
This is NOT cross-region transfer: the gains are re-estimated from each region's
own data, so the same module self-calibrates to R5, R8, etc.

Feature-type awareness:
  - energy-like (ch_energy/ch_envelope/band_energy/modulation): multiplicative, log + 2-way polish
  - scale-invariant (spectral_shape/inter_ch_corr): already gain-free, only 2-way centering
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']

def classify_feat(name):
    if any(k in name for k in ['centroid','spread','skew','kurt','flatness','slope','rolloff']):
        return 'spectral_shape'
    if 'corr_' in name: return 'inter_ch_corr'
    if 'mod_' in name: return 'modulation'
    if any(k in name for k in ['b0_','b1_','b2_','b3_']): return 'band_energy'
    if 'env_' in name: return 'ch_envelope'
    if any(k in name for k in ['ce_','energy','rms','power']): return 'ch_energy'
    return 'other'

def noise_normalize(df, feat_cols, verbose=False):
    """Apply the first-principles noise module to feature columns.
    Returns a DataFrame copy with noise-normalized feature columns (same index).
    """
    out = df.copy()
    energy_groups = {'ch_energy', 'ch_envelope', 'band_energy', 'modulation'}
    scale_groups = {'spectral_shape', 'inter_ch_corr'}

    pass_ids = df['pass_id'].values
    locs = df['center_pos'].round(1).values

    # Build per-column type
    types = {c: classify_feat(c) for c in feat_cols}
    energy_cols = [c for c in feat_cols if types[c] in energy_groups]
    scale_cols = [c for c in feat_cols if types[c] in scale_groups]

    # ── 1. energy-like: log -> 2-way median polish ──
    if energy_cols:
        X = np.log1p(np.maximum(out[energy_cols].values.astype(np.float64), 0.0))
        X = X - _group_median(X, pass_ids)   # pass gain (speed/load)
        X = X - _group_median(X, locs)       # location gain (sensor/bed)
        out[energy_cols] = X

    # ── 2. scale-invariant: 2-way centering only (already gain-free) ──
    if scale_cols:
        X = out[scale_cols].values.astype(np.float64)
        X = X - _group_median(X, pass_ids)
        X = X - _group_median(X, locs)
        out[scale_cols] = X

    if verbose:
        print(f"  noise module: {len(energy_cols)} energy-like (log+2way), "
              f"{len(scale_cols)} scale-invariant (2way)", flush=True)
    return out

def _group_median(X, group_ids):
    """Subtract per-group median of each column. Returns X - group_median."""
    df = pd.DataFrame(X)
    g = pd.Series(group_ids, index=df.index)
    med = df.groupby(g).transform('median')
    return med.values

def cochlear_cols(df):
    return sorted([c for c in df.columns if any(c.startswith(cfg + '_') for cfg in CONFIGS)
                   and df[c].dtype in ('float64','float32')])
