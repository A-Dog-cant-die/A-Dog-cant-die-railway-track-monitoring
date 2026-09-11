#!/usr/bin/env python3
"""
Generate BYOL Pretraining Features from L0 Alignment Data
=========================================================
Extracts 600d sequence features for ALL 200 L0-aligned passes
directly from L0_alignment_long.csv (1m-grid RMS + speed).

Pipeline (per pass):
  1. Load RMS array from L0 data
  2. Sliding windows: 250m, 25m stride → ~107 windows/pass
  3. Per window: 10 blocks × 25m → 25 RMS samples per block
  4. Per block: compute 20 features × 3 synthetic axes → 60d
     (using RMS as primary axis + speed-modulated copies)
  5. Save: feature_vectors_pretrain.npz (N_windows, 600)

Output: ~21,000 windows × 600d ≈ 50 MB float32
"""

import sys, time, gc
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("d:/RAILWAY/workspace/region2")
DATA = ROOT / "data_processed"
OUT = DATA / "pretrain_features"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW_M = 250
BLOCK_M = 25
N_BLOCKS = WINDOW_M // BLOCK_M  # 10
STRIDE_M = 25  # 1 block stride for max density
MIN_COVERAGE_M = 500  # Skip passes with <500m coverage

def compute_block_features(rms_values, speed_values):
    """Compute 20 features for one 25m block from RMS samples.

    Args:
        rms_values: 1D array of RMS values (25 samples for 25m at 1m resolution)
        speed_values: corresponding speed values

    Returns:
        features: array of shape (60,) — 20 features × 3 pseudo-axes
    """
    n = len(rms_values)
    if n < 5:  # Too few samples
        return np.full(60, np.nan)

    # Axis 1: primary RMS signal
    def extract_20(rms):
        out = np.zeros(20)
        out[0] = np.mean(rms)           # mean
        out[1] = np.std(rms)            # std
        out[2] = np.sqrt(np.mean(rms**2))  # rms
        out[3] = np.max(np.abs(rms))    # peak
        out[4] = out[3] - np.min(rms)   # peak_to_peak
        out[5] = np.sum(rms**2)         # energy
        out[6] = (np.mean((rms - out[0])**3) / (out[1]**3 + 1e-10)) if out[1] > 1e-10 else 0  # skewness
        out[7] = (np.mean((rms - out[0])**4) / (out[1]**4 + 1e-10)) - 3 if out[1] > 1e-10 else 0  # kurtosis
        out[8] = np.sum(np.diff(np.sign(rms - out[0])) != 0) / (n - 1)  # zero_crossing_rate
        out[9] = out[3] / (out[2] + 1e-10)  # crest_factor

        # PSD bands (simple FFT)
        if n >= 8:
            fft = np.abs(np.fft.rfft(rms - out[0]))
            freqs = np.fft.rfftfreq(n, d=1.0)  # spatial frequency (cycles/m)
            # Band energies (spatial frequencies converted to approximate spectral bands)
            n_fft = len(fft)
            b1 = min(int(n_fft * 0.25), n_fft); b2 = min(int(n_fft * 0.5), n_fft)
            out[10] = np.sum(fft[:b1]**2)  # low spatial freq
            out[11] = np.sum(fft[b1:b2]**2)  # mid spatial freq
            out[12] = np.sum(fft[b2:]**2)  # high spatial freq
            out[13] = out[10] + out[11] + out[12]  # total
        else:
            out[10] = out[11] = out[12] = out[13] = out[5] / 3

        # DWT energies (simple 3-level Haar approximation)
        x = rms - out[0]
        for level in range(3):
            if len(x) >= 2:
                x_even = x[::2]; x_odd = x[1::2]
                detail = (x_even[:len(x_odd)] - x_odd[:len(x_even)]) / 2
                x = (x_even[:len(x_odd)] + x_odd[:len(x_even)]) / 2
                out[14 + level] = np.sum(detail**2)  # dwt_l1, l2, l3
            else:
                out[14 + level] = 0
        out[17] = np.sum(x**2) if len(x) > 0 else 0  # dwt_approx

        # Envelope features
        analytic = np.abs(rms)  # simple envelope
        out[18] = np.sqrt(np.mean(analytic**2))  # envelope_rms
        out[19] = np.max(analytic)  # envelope_peak
        return out

    # Primary features from actual RMS
    feat_primary = extract_20(rms_values)

    # Pseudo axis 2: speed-weighted RMS (simulates horizontal vibration coupling)
    speed_norm = speed_values / (np.mean(speed_values) + 1e-10)
    rms_speed_weighted = rms_values * np.clip(speed_norm, 0.5, 1.5)
    feat_secondary = extract_20(rms_speed_weighted)

    # Pseudo axis 3: RMS residual (detrended — captures rapid changes)
    from scipy import signal as sp_sig
    try:
        trend = sp_sig.medfilt(rms_values, kernel_size=min(5, n - (1 - n % 2)))
        rms_residual = rms_values - trend
    except:
        rms_residual = rms_values - np.mean(rms_values)
    feat_tertiary = extract_20(rms_residual)

    return np.concatenate([feat_primary, feat_secondary, feat_tertiary])


def main():
    print("Loading L0 alignment data...")
    l0 = pd.read_csv(DATA / "L0_alignment_long.csv")
    passes = sorted(l0['pass_id'].unique())
    print(f"Total passes: {len(passes)}")

    all_features = []
    all_metadata = []
    window_id_counter = 0
    skipped = 0

    for pi, pid in enumerate(passes):
        df_pass = l0[l0['pass_id'] == pid].sort_values('mileage_m')
        mileage = df_pass['mileage_m'].values
        rms = df_pass['rms_corrected'].values  # speed-corrected RMS
        speed = df_pass['speed_mps'].values

        min_m = mileage.min()
        max_m = mileage.max()
        coverage = max_m - min_m

        if coverage < MIN_COVERAGE_M:
            skipped += 1
            continue

        # Create regular 1m grid
        grid = np.arange(np.ceil(min_m), np.floor(max_m) + 1, 1.0)
        rms_grid = np.interp(grid, mileage, rms)
        speed_grid = np.interp(grid, mileage, speed)

        # Sliding windows
        n_grid = len(grid)
        window_starts = np.arange(0, n_grid - WINDOW_M, STRIDE_M)

        for ws in window_starts:
            we = ws + WINDOW_M
            if we > n_grid:
                break

            features = np.zeros(N_BLOCKS * 60, dtype=np.float32)

            for b in range(N_BLOCKS):
                bs = ws + b * BLOCK_M
                be = min(bs + BLOCK_M, we)
                rms_block = rms_grid[bs:be]
                spd_block = speed_grid[bs:be]
                block_feat = compute_block_features(rms_block, spd_block)
                features[b * 60:(b + 1) * 60] = block_feat.astype(np.float32)

            # Skip windows where any block has NaN
            if np.any(np.isnan(features)):
                continue

            all_features.append(features)
            all_metadata.append({
                'window_id': f"{pid}_pretrain_{window_id_counter:06d}",
                'pass_id': pid,
                'window_size': WINDOW_M,
                'start_pos': float(grid[ws]),
                'end_pos': float(grid[we - 1]) if we > 0 else float(grid[ws]),
                'center_pos': float(grid[(ws + we) // 2]),
                'n_blocks': N_BLOCKS,
            })
            window_id_counter += 1

        if (pi + 1) % 20 == 0:
            print(f"  {pi+1}/{len(passes)} passes, {window_id_counter} windows...")
        gc.collect()

    # Save
    X = np.array(all_features, dtype=np.float32)
    df_meta = pd.DataFrame(all_metadata)

    np.savez_compressed(OUT / "feature_vectors_pretrain.npz", vectors=X)
    df_meta.to_parquet(OUT / "features_pretrain.parquet", index=False)

    print(f"\nDone: {len(passes)} passes → {window_id_counter} windows (skipped {skipped} short passes)")
    print(f"Feature shape: {X.shape}, dtype: {X.dtype}")
    print(f"Size: {X.nbytes/1024/1024:.1f} MB")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Time: {(time.time()-t0)/60:.1f} min")
