"""Diagnose hang: process first 10 windows of problematic pass with per-window timing."""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, 'd:/RAILWAY/workspace/region8/src')
from extract_cochlear_v3_region8_opt import process_pass, design_all_filterbanks, build_manifest, load_track

WS = Path('d:/RAILWAY/workspace/region8')
windows_df = pd.read_parquet(WS / 'data_processed/windows_region8.parquet')
valid = build_manifest()

# Test problematic pass
test_id = '20150507_8_1_1'
p_info = [p for p in valid if p['pass_id'] == test_id][0]
p_wins_full = windows_df[windows_df['pass_id'] == test_id]

# Test with first 5 windows only
for n_test in [5, 10, 20, 50]:
    p_wins = p_wins_full.head(n_test)
    print(f'\nTesting {test_id} with {n_test} windows...', end=' ', flush=True)
    filterbanks = design_all_filterbanks()
    track = load_track(8)

    t0 = time.time()
    try:
        feats = process_pass(p_info, filterbanks, p_wins, track)
        print(f'OK: {len(feats)} records in {time.time()-t0:.1f}s', flush=True)
    except Exception as e:
        print(f'FAILED after {time.time()-t0:.1f}s: {type(e).__name__}: {e}', flush=True)
        import traceback
        traceback.print_exc()
        break  # Stop if it fails with 5 windows
