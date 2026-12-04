"""Profile process_pass for 50 vs 100 windows to find superlinear scaling."""
import sys, time, warnings, cProfile, pstats, io
from pathlib import Path
import pandas as pd
warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, 'd:/RAILWAY/workspace/region8/src')
from extract_cochlear_v3_region8_opt import process_pass, design_all_filterbanks, build_manifest, load_track

WS = Path('d:/RAILWAY/workspace/region8')
windows_df = pd.read_parquet(WS / 'data_processed/windows_region8.parquet')
valid = build_manifest()

test_id = '20150507_8_1_1'
p_info = [p for p in valid if p['pass_id'] == test_id][0]
p_wins_full = windows_df[windows_df['pass_id'] == test_id]
filterbanks = design_all_filterbanks()
track = load_track(8)

for n_test in [50, 100]:
    p_wins = p_wins_full.head(n_test)
    profiler = cProfile.Profile()
    t0 = time.time()
    profiler.enable()
    feats = process_pass(p_info, filterbanks, p_wins, track)
    profiler.disable()
    elapsed = time.time() - t0
    print(f'\n{"="*60}')
    print(f'{n_test} windows: {len(feats)} records in {elapsed:.1f}s')
    print(f'{"="*60}')

    # Print top 20 functions by cumulative time
    s = io.StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
    ps.print_stats(20)
    print(s.getvalue())
