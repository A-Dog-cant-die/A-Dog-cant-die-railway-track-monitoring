"""
Region 8 batch extraction — process passes via isolated subprocesses.
Each pass runs in its own Python process with a timeout; hangs are skipped.

Strategy: use subprocess.run() with timeout to call extract_one_pass.py.
This is the most robust approach — if a pass hangs, its subprocess is killed.
"""
import sys, os, time, warnings, subprocess, shutil, tempfile
from pathlib import Path
import pandas as pd

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WS = ROOT / "workspace/region8"
CKPT_PATH = WS / "data_processed/cochlear_v3_checkpoint_r8.parquet"
FINAL_PATH = WS / "data_processed/features_region8_cochlear_v3.parquet"
WORKER_SCRIPT = WS / "src/extract_one_pass.py"
PYTHON_EXE = "D:/anaconda/envs/myenv/python.exe"
TIMEOUT_PER_PASS = 600  # 10 minutes
TMP_DIR = WS / "data_processed/tmp_batch"

print("=" * 70)
print("REGION 8 BATCH EXTRACTION (subprocess isolation)")
print("=" * 70)

# Load checkpoint
ckpt_df = pd.read_parquet(CKPT_PATH)
done_passes = set(ckpt_df['pass_id'].unique())
all_records = list(ckpt_df.to_dict('records'))
print(f"Checkpoint: {len(all_records)} records, {len(done_passes)} passes")

# Find remaining passes
windows_df = pd.read_parquet(WS / 'data_processed/windows_region8.parquet')
sys.path.insert(0, str(WS / "src"))
from extract_cochlear_v3_region8_opt import build_manifest

# Filter passes that exist in manifest
manifest = build_manifest()
manifest_map = {p['pass_id']: p for p in manifest}
window_ids = set(windows_df['pass_id'].unique())
remaining_ids = sorted([
    pid for pid in window_ids
    if pid not in done_passes and pid in manifest_map
])
print(f"Remaining: {len(remaining_ids)} passes")
print(f"Timeout: {TIMEOUT_PER_PASS}s/pass")
print()

if len(remaining_ids) == 0:
    print("All passes already processed! Saving final...")
    pd.DataFrame(all_records).to_parquet(FINAL_PATH, index=False)
    print(f"Saved: {FINAL_PATH}")
    sys.exit(0)

# Prepare tmp dir
TMP_DIR.mkdir(parents=True, exist_ok=True)

total_done = len(done_passes)
n_failed = 0
n_processed = 0
t_start = time.time()
CHECKPOINT_EVERY = 10

for i, pid in enumerate(remaining_ids):
    tmp_out = TMP_DIR / f"{pid}.parquet"
    tag = f"[{i+1}/{len(remaining_ids)}]"

    t_pass = time.time()
    try:
        result = subprocess.run(
            [PYTHON_EXE, str(WORKER_SCRIPT), pid, str(tmp_out)],
            capture_output=True, text=True,
            timeout=TIMEOUT_PER_PASS,
            cwd=str(WS)
        )
        elapsed = time.time() - t_pass

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        if result.returncode == 0 and stdout.startswith('OK:'):
            n_records = int(stdout.split(':')[1])
            # Read temp parquet and append records
            pass_df = pd.read_parquet(tmp_out)
            all_records.extend(pass_df.to_dict('records'))
            n_processed += 1
            if n_processed <= 3 or n_processed % 20 == 0:
                rate = (total_done + n_processed) / max(time.time() - t_start, 1) * 60
                eta = (len(remaining_ids) - i - 1 - n_failed) / max(rate / 60, 0.001)
                print(f"  {tag} {pid}: {n_records} windows, {elapsed:.0f}s "
                      f"({n_processed} ok, {n_failed} fail, ETA {eta/60:.0f}min)")
        elif stdout.startswith('EMPTY:'):
            n_failed += 1
            print(f"  {tag} {pid}: EMPTY ({elapsed:.0f}s)")
        else:
            n_failed += 1
            err_msg = stdout[:120] if stdout else (stderr[:120] if stderr else 'unknown')
            print(f"  {tag} {pid}: FAILED ({elapsed:.0f}s) — {err_msg}")
    except subprocess.TimeoutExpired:
        n_failed += 1
        print(f"  {tag} {pid}: TIMEOUT >{TIMEOUT_PER_PASS}s")
    except Exception as e:
        n_failed += 1
        print(f"  {tag} {pid}: ERROR — {type(e).__name__}: {str(e)[:150]}")

    # Clean up temp file
    if tmp_out.exists():
        tmp_out.unlink()

    # Periodic checkpoint
    if (i + 1) % CHECKPOINT_EVERY == 0 and n_processed > 0:
        batch_ckpt = WS / "data_processed/cochlear_v3_checkpoint_r8_batch.parquet"
        pd.DataFrame(all_records).to_parquet(batch_ckpt, index=False)
        current_total = total_done + n_processed
        print(f"    [checkpoint: {len(all_records)} records, {current_total} passes]")

    sys.stdout.flush()

# Cleanup tmp dir
shutil.rmtree(TMP_DIR, ignore_errors=True)

total_time = time.time() - t_start
total_pass_done = total_done + n_processed
print(f"\n{'='*70}")
print(f"BATCH EXTRACTION COMPLETE")
print(f"  Processed: {n_processed} passes")
print(f"  Failed/Skipped: {n_failed} passes")
print(f"  Total passes: {total_pass_done}")
print(f"  Total records: {len(all_records)}")
print(f"  Time: {total_time/60:.1f}min")
print(f"{'='*70}")

# Save final
if len(all_records) > 0:
    print(f"\nSaving final output...")
    final_df = pd.DataFrame(all_records)
    for col in final_df.columns:
        if col not in ('pass_id', 'center_pos') and final_df[col].dtype in ('float64', 'float32'):
            final_df[col] = final_df[col].fillna(0.0)
    feat_cols = [c for c in final_df.columns if c not in ('pass_id', 'center_pos')]
    print(f"  Shape: {final_df.shape}, Feature cols: {len(feat_cols)}")
    final_df.to_parquet(FINAL_PATH, index=False)
    print(f"  Saved: {FINAL_PATH}")

# Remove intermediate checkpoints
for cp in WS.glob("data_processed/cochlear_v3_checkpoint_r8*.parquet"):
    if cp != FINAL_PATH:
        cp.unlink()
print("Done.")
