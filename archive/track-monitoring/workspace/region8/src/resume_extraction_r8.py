"""
Resume R8 extraction from checkpoint (pass 200).
"""
import sys, os, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

# Import process_pass from optimized script
sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region8/src")))
from extract_cochlear_v3_region8_opt import (
    process_pass, design_all_filterbanks, build_manifest, load_track,
    FILTERBANK_CONFIGS, feature_dim_for_config
)

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WS = ROOT / "workspace/region8"

print("=" * 70)
print("REGION 8 EXTRACTION — RESUME FROM CHECKPOINT")
print("=" * 70)

# Load checkpoint
ckpt_path = WS / "data_processed/cochlear_v3_checkpoint_r8.parquet"
ckpt_df = pd.read_parquet(ckpt_path)
done_passes = set(ckpt_df['pass_id'].unique())
print(f"Checkpoint: {len(ckpt_df)} records, {len(done_passes)} passes")

# Load all windows and manifest
windows_df = pd.read_parquet(WS / "data_processed/windows_region8.parquet")
valid_passes = build_manifest()
window_pass_ids = set(windows_df['pass_id'].unique())
all_process_passes = [p for p in valid_passes if p['pass_id'] in window_pass_ids]

# Find remaining passes
remaining = [p for p in all_process_passes if p['pass_id'] not in done_passes]
print(f"Total passes: {len(all_process_passes)}, Done: {len(done_passes)}, Remaining: {len(remaining)}")

if len(remaining) == 0:
    print("All passes already processed!")
    # Save final output
    feat_cols = [c for c in ckpt_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"Shape: {ckpt_df.shape}, Feature cols: {len(feat_cols)}")
    out_path = WS / "data_processed/features_region8_cochlear_v3.parquet"
    ckpt_df.to_parquet(out_path, index=False)
    print(f"Saved: {out_path}")
    sys.exit(0)

# Filterbanks
print("\n[1] Designing filterbanks...")
filterbanks = design_all_filterbanks()
total_d = sum(feature_dim_for_config(c) * 3 for c in FILTERBANK_CONFIGS)
print(f"  Total: {total_d}d")

# Track
track = load_track(8)
print(f"  Track: {len(track['mileage'])} pts")

# Process remaining passes
print(f"\n[2] Processing {len(remaining)} remaining passes...")
all_features = list(ckpt_df.to_dict('records'))  # Start with checkpoint data
n_failed = 0
t_start = time.time()
REPORT_EVERY = 5
CHECKPOINT_EVERY = 20  # Frequent checkpoints for safety

for pi, p_info in enumerate(remaining):
    try:
        p_wins = windows_df[windows_df['pass_id'] == p_info['pass_id']]
        feats = process_pass(p_info, filterbanks, p_wins, track)
        all_features.extend(feats)
        if pi < 3:
            print(f"  [{pi+1}/{len(remaining)}] {p_info['pass_id']}: {len(feats)} windows")
            sys.stdout.flush()
    except Exception as e:
        n_failed += 1
        if n_failed <= 5:
            print(f"  FAIL [{pi+1}] {p_info['pass_id']}: {type(e).__name__}: {str(e)[:150]}")
            sys.stdout.flush()

    if (pi + 1) % REPORT_EVERY == 0:
        elapsed = time.time() - t_start
        rate = (pi + 1 - n_failed) / max(elapsed, 1)
        eta = (len(remaining) - pi - 1) / max(rate, 0.001)
        total_done = len(done_passes) + pi + 1
        print(f"  [{total_done}/{len(all_process_passes)}] +{elapsed/60:.1f}min, "
              f"ETA {eta/60:.1f}min, records={len(all_features)}, failed={n_failed}")
        sys.stdout.flush()

    if (pi + 1) % CHECKPOINT_EVERY == 0 and len(all_features) > len(ckpt_df):
        # Save updated checkpoint
        new_ckpt = WS / f"data_processed/cochlear_v3_checkpoint_r8_resume.parquet"
        pd.DataFrame(all_features).to_parquet(new_ckpt, index=False)
        print(f"    Resume checkpoint: {len(all_features)} records ({total_done} passes)")
        sys.stdout.flush()

total_time = time.time() - t_start
total_done = len(done_passes) + len(remaining) - n_failed
print(f"\n  Done: {len(all_features)} records, {total_done} passes, "
      f"{n_failed} failed, +{total_time/60:.1f}min")

# Final save
print(f"\n[3] Saving...")
final_df = pd.DataFrame(all_features)
for col in final_df.columns:
    if col not in ('pass_id', 'center_pos') and final_df[col].dtype in ('float64', 'float32'):
        final_df[col] = final_df[col].fillna(0.0)
feat_cols = [c for c in final_df.columns if c not in ('pass_id', 'center_pos')]
print(f"  Shape: {final_df.shape}, Feature cols: {len(feat_cols)}")
out_path = WS / "data_processed/features_region8_cochlear_v3.parquet"
final_df.to_parquet(out_path, index=False)
print(f"  Saved: {out_path}")
# Clean up checkpoints
for cp in WS.glob("data_processed/cochlear_v3_checkpoint_r8*.parquet"):
    cp.unlink()
print(f"\n{'='*70}")
print("REGION 8 EXTRACTION COMPLETE")
print(f"{'='*70}")
