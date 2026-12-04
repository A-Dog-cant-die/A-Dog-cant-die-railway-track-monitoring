"""
Worker: process a single Region 8 pass and write results to a temp parquet.
Called by extract_r8_batch.py via subprocess for isolation.

Usage: python extract_one_pass.py <pass_id> <output_path>
"""
import sys, warnings, traceback
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

if __name__ != '__main__':
    sys.exit(0)

if len(sys.argv) != 3:
    print(f"Usage: python extract_one_pass.py <pass_id> <output_path>")
    sys.exit(1)

pass_id = sys.argv[1]
output_path = Path(sys.argv[2])

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region8/src')))
from extract_cochlear_v3_region8_opt import (
    process_pass, design_all_filterbanks, build_manifest, load_track
)

WS = Path('d:/RAILWAY/workspace/region8')

try:
    # Build manifest and find pass
    valid = build_manifest()
    windows_df = pd.read_parquet(WS / 'data_processed/windows_region8.parquet')
    p_info_list = [p for p in valid if p['pass_id'] == pass_id]
    if not p_info_list:
        output_path.write_text('ERROR: not in manifest')
        sys.exit(1)

    p_info = p_info_list[0]
    p_wins = windows_df[windows_df['pass_id'] == pass_id]

    filterbanks = design_all_filterbanks()
    track = load_track(8)

    feats = process_pass(p_info, filterbanks, p_wins, track)

    if len(feats) > 0:
        df = pd.DataFrame(feats)
        # Fill NaN
        for col in df.columns:
            if col not in ('pass_id', 'center_pos') and df[col].dtype in ('float64', 'float32'):
                df[col] = df[col].fillna(0.0)
        df.to_parquet(output_path, index=False)
        print(f'OK:{len(feats)}')
    else:
        output_path.write_text('EMPTY:0')
        print('EMPTY:0')
except Exception as e:
    output_path.write_text(f'ERROR:{type(e).__name__}:{str(e)[:200]}')
    print(f'ERROR:{type(e).__name__}:{str(e)[:200]}')
    traceback.print_exc()
    sys.exit(1)
