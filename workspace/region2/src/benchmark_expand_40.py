"""
Expand Region 2 benchmark from 20→40 passes (strict60: 50m spatial, 60d time).
Orchestrates: pass selection → window generation → label mapping → report.
"""
import sys, os, json, time, logging, traceback, subprocess, shutil
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
DATA_MANIFEST = WORKSPACE / "data_processed/data_manifest.csv"
EXISTING_MANIFEST_WINDOWS = WORKSPACE / "data_processed/manifest_windows_new_benchmark.csv"
EXISTING_PASS_LIST = WORKSPACE / "data_processed/new_benchmark_pass_list.csv"
CUSTOM_PASS_FILE = WORKSPACE / "data_processed/benchmark_pass_list.txt"
BENCHMARK_SCRIPT = WORKSPACE / "src/benchmark_multiscale.py"

# Outputs
PASS_LIST_40 = WORKSPACE / "data_processed/new_benchmark_40_pass_list.csv"
MANIFEST_40 = WORKSPACE / "data_processed/manifest_windows_new40.csv"
LABELS_40 = WORKSPACE / "data_processed/labels_strict60.csv"
REPORT_40 = WORKSPACE / "experiments/reports/time_balance_report_40.json"

for d in [WORKSPACE / "experiments/reports", WORKSPACE / "experiments/logs"]:
    d.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
TARGET_PASS_COUNT = 40
STRICT_SPATIAL_TOL_M = 50
STRICT_TIME_WINDOW_DAYS = 60
MATCHING_TIME_WINDOW_DAYS = 30
EXPANDED_TIME_WINDOW_DAYS = 120
PER_EVENT_MIN_POSITIVE = 1
MATCHED_NEGATIVES_PER_POSITIVE = 1
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# ── Events (FIXED — from label_fix.py results) ────────────────────────────────
# E024 narrowed from [357,2327] → [1429,2327]
# E119 narrowed from range → point at 985m
EVENTS = [
    {"id":"E001","date":"2014-04-12","mileage_range":[1429,2327],"work_type":"frog_replacement"},
    {"id":"E013","date":"2014-05-10","mileage":985,"work_type":"frog_replacement"},
    {"id":"E024","date":"2014-05-31","mileage_range":[1429,2327],"work_type":"rail_concrete_replacement"},
    {"id":"E101","date":"2015-05-16","mileage":985,"work_type":"frog_closure_rail_replacement"},
    {"id":"E103","date":"2015-06-07","mileage":985,"work_type":"point_stock_rail_replacement"},
    {"id":"E107","date":"2015-06-20","mileage":985,"work_type":"stock_point_replacement"},
    {"id":"E119","date":"2015-07-15","mileage":985,"work_type":"frog_regauge"},
    {"id":"E151","date":"2015-10-03","mileage_range":[985,2327],"work_type":"expansion_joint_replacement"},
    {"id":"E154","date":"2015-10-10","mileage_range":[985,2327],"work_type":"expansion_joint_replacement"},
    {"id":"E158","date":"2015-10-24","mileage_range":[985,2327],"work_type":"expansion_joint_replacement"},
]

EXCLUDE_PASSES = {"20140124_2", "20140124_1"}

def pass_date(pid):
    return datetime.strptime(pid.split('_')[0], '%Y%m%d')

def event_date_str(evt):
    return datetime.strptime(evt['date'], '%Y-%m-%d')

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: Pass Classification & Selection
# ═══════════════════════════════════════════════════════════════════════════════
print("="*70)
print("PHASE 1: Pass Classification & Selection (target=40, strict60)")
print("="*70)

# Load all tri-axial passes
manifest = pd.read_csv(DATA_MANIFEST)
accel = manifest[(manifest['file_type']=='accelerometer') & (manifest['group']==1)]
gps_ok = manifest[(manifest['file_type']=='gps') & (manifest['gps_present']==True) & (manifest['gps_point_count']>=100)]

s1 = set(accel[accel['sensor']==1]['pass_id'])
s2 = set(accel[accel['sensor']==2]['pass_id'])
s3 = set(accel[accel['sensor']==3]['pass_id'])
all_passes = sorted((s1 & s2 & s3 & set(gps_ok['pass_id'])) - EXCLUDE_PASSES)
print(f"Available tri-axial passes: {len(all_passes)} (after exclusions)")

# Time-only heuristic: classify each pass as positive/negative per event
# Positive = pass_date within [event_date - 60d, event_date] (time-only, spatial checked later)
positive_by_event = defaultdict(list)  # event_id → [(pass_id, days_before), ...]
all_positive_set = set()
pass_to_best_event = {}  # pass_id → (event_id, days_before)

for pid in all_passes:
    pdt = pass_date(pid)
    best_event = None
    best_days = 999
    for evt in EVENTS:
        edt = event_date_str(evt)
        tdiff = (edt - pdt).days
        if 0 <= tdiff <= STRICT_TIME_WINDOW_DAYS:
            positive_by_event[evt['id']].append((pid, tdiff))
            all_positive_set.add(pid)
            if tdiff < best_days:
                best_days = tdiff
                best_event = evt['id']
    if best_event:
        pass_to_best_event[pid] = (best_event, best_days)

negative_passes_all = sorted(set(all_passes) - all_positive_set)

print(f"\nTime-heuristic classification (≤{STRICT_TIME_WINDOW_DAYS}d before event):")
print(f"  Positive passes: {len(all_positive_set)}")
print(f"  Negative passes: {len(negative_passes_all)}")
for evt_id in sorted(positive_by_event):
    passes = positive_by_event[evt_id]
    print(f"  {evt_id} ({EVENTS[[e['id'] for e in EVENTS].index(evt_id)]['date']}): "
          f"{len(passes)} candidates, e.g. {passes[:3]}")

# ── Step 1: Select ≥1 positive per event (closest to event date) ──────────────
# A pass can serve multiple events; store event_ids as a list
selected_pos = {}  # pass_id → {event_ids: [...], days_before: {evt_id: days}}
event_to_pos_pass = {}  # event_id → pass_id (primary)
decision_log = []

for evt in EVENTS:
    evt_id = evt['id']
    candidates = sorted(positive_by_event.get(evt_id, []), key=lambda x: x[1])
    if not candidates:
        decision_log.append(f"{evt_id}: NO candidates within {STRICT_TIME_WINDOW_DAYS}d — event may be uncovered")
        print(f"  WARNING: {evt_id} has NO positive candidates within {STRICT_TIME_WINDOW_DAYS}d!")
        continue

    # Pick the closest (smallest days_before)
    best_pid, best_td = candidates[0]

    if best_pid not in selected_pos:
        selected_pos[best_pid] = {'event_ids': [evt_id], 'days_before': {evt_id: best_td}}
    else:
        selected_pos[best_pid]['event_ids'].append(evt_id)
        selected_pos[best_pid]['days_before'][evt_id] = best_td

    event_to_pos_pass[evt_id] = best_pid
    decision_log.append(f"{evt_id}: selected {best_pid} ({best_td}d before) from {len(candidates)} candidates")

    # Also try to pick a second positive if available and useful for diversity
    if len(candidates) >= 2 and PER_EVENT_MIN_POSITIVE >= 2:
        second_pid, second_td = candidates[1]
        if second_pid not in selected_pos:
            selected_pos[second_pid] = {'event_ids': [evt_id], 'days_before': {evt_id: second_td}}
        else:
            if evt_id not in selected_pos[second_pid]['event_ids']:
                selected_pos[second_pid]['event_ids'].append(evt_id)
                selected_pos[second_pid]['days_before'][evt_id] = second_td
        decision_log.append(f"{evt_id}: also selected {second_pid} ({second_td}d before) as 2nd positive")

print(f"\nSelected positive passes: {len(selected_pos)}")
for pid in sorted(selected_pos):
    info = selected_pos[pid]
    evt_list = ','.join(info['event_ids'])
    days_list = ','.join(f"{info['days_before'][e]}d" for e in info['event_ids'])
    print(f"  {pid} ({pass_date(pid).date()}): {days_list} before [{evt_list}]")

# ── Step 2: Match negatives within ±30d of each positive ─────────────────────
selected_neg = {}  # pass_id → {matched_positive, days_diff, match_type}
unmatched_positives = []

for pos_pid, pos_info in selected_pos.items():
    pdt = pass_date(pos_pid)
    best_neg = None
    best_diff = MATCHING_TIME_WINDOW_DAYS + 1

    for neg_pid in negative_passes_all:
        if neg_pid in selected_neg:
            continue
        ndt = pass_date(neg_pid)
        diff = abs((ndt - pdt).days)
        if diff <= best_diff and diff > 0:  # require different day
            best_neg = neg_pid
            best_diff = diff

    if best_neg is not None:
        selected_neg[best_neg] = {
            'matched_positive': pos_pid,
            'days_diff': best_diff,
            'match_type': 'close' if best_diff <= MATCHING_TIME_WINDOW_DAYS else 'expanded',
        }
        decision_log.append(f"NEG for {pos_pid}: {best_neg} ({best_diff}d apart, {selected_neg[best_neg]['match_type']})")
    else:
        # Expand search to ±120d
        for neg_pid in negative_passes_all:
            if neg_pid in selected_neg:
                continue
            ndt = pass_date(neg_pid)
            diff = abs((ndt - pdt).days)
            if diff <= EXPANDED_TIME_WINDOW_DAYS and diff > 0:
                if best_neg is None or diff < abs((pass_date(best_neg) - pdt).days):
                    best_neg = neg_pid
                    best_diff = diff
        if best_neg is not None:
            selected_neg[best_neg] = {
                'matched_positive': pos_pid,
                'days_diff': best_diff,
                'match_type': f'expanded_{EXPANDED_TIME_WINDOW_DAYS}d',
            }
            decision_log.append(f"NEG(expanded) for {pos_pid}: {best_neg} ({best_diff}d apart)")
        else:
            unmatched_positives.append(pos_pid)
            decision_log.append(f"UNMATCHED: {pos_pid} has NO negative within ±{EXPANDED_TIME_WINDOW_DAYS}d")

print(f"\nMatched negatives: {len(selected_neg)}")
for neg_pid in sorted(selected_neg):
    info = selected_neg[neg_pid]
    ndt = pass_date(neg_pid)
    print(f"  {neg_pid} ({ndt.date()}): matched to {info['matched_positive']} "
          f"({info['days_diff']}d apart, {info['match_type']})")

if unmatched_positives:
    print(f"\nUNMATCHED POSITIVES (no negative within ±{EXPANDED_TIME_WINDOW_DAYS}d):")
    for pid in unmatched_positives:
        print(f"  {pid} ({pass_date(pid).date()})")

# ── Step 3: Fill to target 40 with year/month-balanced negatives ─────────────
selected_all = set(selected_pos.keys()) | set(selected_neg.keys())
slots_remaining = TARGET_PASS_COUNT - len(selected_all)

print(f"\nCurrent: {len(selected_pos)} pos + {len(selected_neg)} neg = {len(selected_all)} total")
print(f"Slots remaining to reach {TARGET_PASS_COUNT}: {slots_remaining}")

if slots_remaining > 0:
    # Compute year/month distribution of current selection
    current_years = Counter()
    current_months = Counter()
    for pid in selected_all:
        dt = pass_date(pid)
        current_years[dt.year] += 1
        current_months[dt.strftime('%Y-%m')] += 1

    # Score all remaining negative passes with diversity-first strategy
    candidates = []
    for neg_pid in negative_passes_all:
        if neg_pid in selected_all:
            continue
        ndt = pass_date(neg_pid)
        ny = ndt.year
        nm = ndt.strftime('%Y-%m')

        score = 0.0
        # Strongly prefer under-represented months (month with fewest passes)
        min_month_count = min(current_months.values()) if current_months else 0
        month_count = current_months.get(nm, 0)
        score += (min_month_count - month_count) * 15

        # Strongly penalize months already heavily represented (cap at ~5 per month)
        if month_count >= 5:
            score -= (month_count - 4) * 20

        # Prefer proximity to existing selected passes (for temporal coherence)
        min_dist = 999
        for sel_pid in selected_all:
            sdt = pass_date(sel_pid)
            diff = abs((ndt - sdt).days)
            if diff < min_dist:
                min_dist = diff
        if min_dist < 90:
            score += (90 - min_dist) / 30

        # Small boost for diversity of years
        if ny not in current_years:
            score += 20

        # Random tiebreaker
        score += np.random.uniform(0, 0.3)
        candidates.append((neg_pid, ndt, score, ny, nm))

    candidates.sort(key=lambda x: -x[2])

    added_count = 0
    for neg_pid, ndt, score, ny, nm in candidates:
        if added_count >= slots_remaining:
            break
        # Skip if this month already has too many (cap at 6 per month for filler)
        if current_months.get(nm, 0) >= 6:
            continue
        selected_neg[neg_pid] = {
            'matched_positive': 'filler',
            'days_diff': None,
            'match_type': 'filler_year_month_balance',
        }
        selected_all.add(neg_pid)
        current_years[ny] += 1
        current_months[nm] += 1
        decision_log.append(f"FILLER: {neg_pid} ({ndt.date()}) year={ny} month={nm} score={score:.1f}")
        added_count += 1

    print(f"Added {added_count} filler negatives for year/month balance")
    if added_count < slots_remaining:
        print(f"  WARNING: Only {added_count}/{slots_remaining} fillers added (monthly cap reached)")

# ── Step 4: Build output pass list CSV ────────────────────────────────────────
pass_rows = []
for pid in sorted(selected_pos):
    info = selected_pos[pid]
    pdt = pass_date(pid)
    evt_str = ','.join(info['event_ids'])
    days_str = ','.join(f"{info['days_before'][e]}d" for e in info['event_ids'])
    pass_rows.append({
        'pass_id': pid,
        'pass_date': pdt.strftime('%Y-%m-%d'),
        'role': 'positive',
        'event_id': evt_str,
        'days_before_event': days_str,
        'year_month': pdt.strftime('%Y-%m'),
        'notes': f"covers {evt_str}",
    })

for pid in sorted(selected_neg):
    info = selected_neg[pid]
    pdt = pass_date(pid)
    pass_rows.append({
        'pass_id': pid,
        'pass_date': pdt.strftime('%Y-%m-%d'),
        'role': 'negative',
        'event_id': '',
        'days_before_event': '',
        'year_month': pdt.strftime('%Y-%m'),
        'notes': f"matched={info['matched_positive']} type={info['match_type']} diff={info.get('days_diff','')}",
    })

pass_df = pd.DataFrame(pass_rows)
pass_df.to_csv(PASS_LIST_40, index=False)
print(f"\nPass list saved: {PASS_LIST_40} ({len(pass_df)} passes)")

# Write benchmark_pass_list.txt for benchmark_multiscale.py
with open(CUSTOM_PASS_FILE, 'w', encoding='utf-8') as f:
    f.write(f"# 40-pass time-balanced benchmark — generated {datetime.now().isoformat()}\n")
    f.write(f"# strict60: spatial={STRICT_SPATIAL_TOL_M}m, time={STRICT_TIME_WINDOW_DAYS}d\n")
    for pid in sorted(selected_all):
        role = 'positive' if pid in selected_pos else 'negative'
        f.write(f"{pid}  # {role}\n")
print(f"Benchmark pass list written: {CUSTOM_PASS_FILE}")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: Window Generation (via benchmark_multiscale.py)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 2: Window Generation")
print("="*70)

# Check which passes already have windows in existing manifests
existing_pass_ids_in_windows = set()
all_existing_windows = []

# Check both manifest sources
for mf_path in [EXISTING_MANIFEST_WINDOWS, WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"]:
    if mf_path.exists():
        ew = pd.read_csv(mf_path)
        ew_valid = ew[ew['window_size'] > 0]
        existing_pass_ids_in_windows |= set(ew_valid['pass_id'].unique())
        all_existing_windows.append(ew_valid)

print(f"Existing windows cover {len(existing_pass_ids_in_windows)} passes")

new_passes_needing_windows = selected_all - existing_pass_ids_in_windows
reuse_passes = selected_all & existing_pass_ids_in_windows
print(f"Passes needing window generation: {len(new_passes_needing_windows)}")
print(f"Passes reusing existing windows: {len(reuse_passes)}")

if new_passes_needing_windows:
    # Backup existing benchmark manifest before running subprocess
    MANIFEST_BACKUP = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale_BACKUP.csv"
    if MASTER_MANIFEST_BENCHMARK.exists():
        shutil.copy(str(MASTER_MANIFEST_BENCHMARK), str(MANIFEST_BACKUP))
        print(f"Backed up existing manifest: {MANIFEST_BACKUP}")

    # Write a temporary pass list with ONLY new passes
    NEW_PASS_FILE = WORKSPACE / "data_processed/benchmark_pass_list_new_only.txt"
    with open(NEW_PASS_FILE, 'w', encoding='utf-8') as f:
        f.write(f"# New passes only — generated {datetime.now().isoformat()}\n")
        for pid in sorted(new_passes_needing_windows):
            role = 'positive' if pid in selected_pos else 'negative'
            f.write(f"{pid}  # {role}\n")

    # Temporarily replace the custom pass file
    ORIG_PASS_FILE_BACKUP = WORKSPACE / "data_processed/benchmark_pass_list_orig.txt"
    if CUSTOM_PASS_FILE.exists():
        shutil.copy(str(CUSTOM_PASS_FILE), str(ORIG_PASS_FILE_BACKUP))
    shutil.copy(str(NEW_PASS_FILE), str(CUSTOM_PASS_FILE))

    n_new = len(new_passes_needing_windows)
    print(f"\nRunning benchmark_multiscale.py on {n_new} new passes...")
    print(f"Estimated time: ~{n_new * 30}-{n_new * 60}s")
    print("-"*50)

    try:
        t_start = time.time()
        result = subprocess.run(
            [sys.executable, str(BENCHMARK_SCRIPT)],
            cwd=str(WORKSPACE),
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=7200  # 2 hours max
        )
        elapsed = time.time() - t_start
        print(f"Benchmark completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")

        # Show last portion of output
        out_lines = result.stdout.splitlines()
        for line in out_lines[-50:]:
            print(line)

        if result.returncode != 0:
            print(f"\nWARNING: benchmark_multiscale.py exited with code {result.returncode}")
            if result.stderr:
                err_lines = result.stderr.splitlines()
                for line in err_lines[-30:]:
                    print(f"  STDERR: {line}")
    finally:
        # Restore original pass file (the 40-pass list)
        shutil.copy(str(CUSTOM_PASS_FILE), str(WORKSPACE / "data_processed/benchmark_pass_list_new_only_done.txt"))
        if ORIG_PASS_FILE_BACKUP.exists():
            shutil.copy(str(ORIG_PASS_FILE_BACKUP), str(CUSTOM_PASS_FILE))
            ORIG_PASS_FILE_BACKUP.unlink()
else:
    print("All passes already have windows — skipping window generation.")

# Re-write the 40-pass list (in case subprocess overwrote it)
with open(CUSTOM_PASS_FILE, 'w', encoding='utf-8') as f:
    f.write(f"# 40-pass time-balanced benchmark — generated {datetime.now().isoformat()}\n")
    f.write(f"# strict60: spatial={STRICT_SPATIAL_TOL_M}m, time={STRICT_TIME_WINDOW_DAYS}d\n")
    for pid in sorted(selected_all):
        role = 'positive' if pid in selected_pos else 'negative'
        f.write(f"{pid}  # {role}\n")

# Collect windows from ALL sources (backup + current + existing)
all_window_dfs = []
seen_passes = set()
MASTER_MANIFEST_BENCHMARK = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
MANIFEST_BACKUP = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale_BACKUP.csv"

# 1. From backup (preserved from previous runs)
if MANIFEST_BACKUP.exists():
    bk = pd.read_csv(MANIFEST_BACKUP)
    bk = bk[bk['window_size'] > 0]
    all_window_dfs.append(bk)
    seen_passes |= set(bk['pass_id'].unique())
    print(f"Backup manifest: {len(bk)} windows from {bk['pass_id'].nunique()} passes")

# 2. From current benchmark manifest (newly generated)
if MASTER_MANIFEST_BENCHMARK.exists():
    bm = pd.read_csv(MASTER_MANIFEST_BENCHMARK)
    bm = bm[bm['window_size'] > 0]
    # Filter out passes already in backup
    bm_new = bm[~bm['pass_id'].isin(seen_passes)]
    if len(bm_new) > 0:
        all_window_dfs.append(bm_new)
        seen_passes |= set(bm_new['pass_id'].unique())
    print(f"Current benchmark manifest: {len(bm)} windows from {bm['pass_id'].nunique()} passes "
          f"({len(bm_new)} new windows)")

# 3. From existing new_benchmark manifest
if EXISTING_MANIFEST_WINDOWS.exists():
    ew = pd.read_csv(EXISTING_MANIFEST_WINDOWS)
    ew = ew[ew['window_size'] > 0]
    ew_new = ew[~ew['pass_id'].isin(seen_passes)]
    if len(ew_new) > 0:
        all_window_dfs.append(ew_new)
        seen_passes |= set(ew_new['pass_id'].unique())
    print(f"Existing manifest: {len(ew)} windows from {ew['pass_id'].nunique()} passes "
          f"({len(ew_new)} new windows)")

# Merge and deduplicate
if len(all_window_dfs) > 1:
    full_manifest = pd.concat(all_window_dfs, ignore_index=True).drop_duplicates(subset=['window_id'])
elif len(all_window_dfs) == 1:
    full_manifest = all_window_dfs[0]
else:
    print("ERROR: No window data found!")
    sys.exit(1)

print(f"Combined manifest: {len(full_manifest)} windows from {full_manifest['pass_id'].nunique()} passes")

# Subset to selected 40 passes
manifest_40 = full_manifest[full_manifest['pass_id'].isin(selected_all)].copy()
manifest_40.to_csv(MANIFEST_40, index=False)
print(f"Manifest (40-pass subset): {MANIFEST_40} — {len(manifest_40)} windows from {manifest_40['pass_id'].nunique()} passes")

if manifest_40['pass_id'].nunique() < len(selected_all):
    missing = selected_all - set(manifest_40['pass_id'].unique())
    print(f"WARNING: {len(missing)} passes have NO windows in manifest: {sorted(missing)[:10]}...")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3: Label Generation (strict60 — spatial + temporal validation)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 3: Label Generation (strict60)")
print("="*70)

def spatial_distance_to_event(window_center, window_start, window_end, evt):
    """Compute minimum distance from window to event location."""
    if 'mileage_range' in evt:
        r_start, r_end = evt['mileage_range']
        # Check if window overlaps event range
        if window_end < r_start - STRICT_SPATIAL_TOL_M:
            return r_start - window_end  # window is before range
        elif window_start > r_end + STRICT_SPATIAL_TOL_M:
            return window_start - r_end  # window is after range
        else:
            # Window overlaps or is close to range
            if window_end < r_start:
                return r_start - window_end
            elif window_start > r_end:
                return window_start - r_end
            else:
                return 0.0  # window overlaps range
    elif 'mileage' in evt:
        point = evt['mileage']
        if window_center < point:
            return point - window_end
        else:
            return window_start - point
    else:
        return 999999.0

# Generate labels (a window can be positive for multiple events)
label_rows = []
label_stats = {'positive': 0, 'negative': 0, 'per_event': defaultdict(int)}

for _, row in manifest_40.iterrows():
    wid = row['window_id']
    pid = row['pass_id']
    ws = row['window_size']
    center = row['center_pos']
    start = row['start_pos']
    end = row['end_pos']

    pdt = pass_date(pid)

    # Find ALL matching events (not just the first/best)
    matching_events = []
    for evt in EVENTS:
        edt = event_date_str(evt)
        tdiff = (edt - pdt).days
        if 0 <= tdiff <= STRICT_TIME_WINDOW_DAYS:
            sdist = spatial_distance_to_event(center, start, end, evt)
            if sdist <= STRICT_SPATIAL_TOL_M:
                matching_events.append({
                    'event': evt,
                    'spatial_dist': sdist,
                    'time_diff': tdiff,
                })

    if matching_events:
        # Sort by time_diff (closest in time first), then spatial_dist
        matching_events.sort(key=lambda x: (x['time_diff'], x['spatial_dist']))
        best = matching_events[0]
        all_ids = ','.join(me['event']['id'] for me in matching_events)

        label_rows.append({
            'window_id': wid,
            'pass_id': pid,
            'window_size': ws,
            'center_pos': center,
            'start_pos': start,
            'end_pos': end,
            'label': 1,
            'matched_event_id': best['event']['id'],
            'all_matched_events': all_ids,
            'maintenance_date': best['event']['date'],
            'maintenance_type': best['event']['work_type'],
            'spatial_dist_m': round(best['spatial_dist'], 1),
            'time_diff_days': best['time_diff'],
        })
        label_stats['positive'] += 1
        for me in matching_events:
            label_stats['per_event'][me['event']['id']] += 1
    else:
        label_rows.append({
            'window_id': wid,
            'pass_id': pid,
            'window_size': ws,
            'center_pos': center,
            'start_pos': start,
            'end_pos': end,
            'label': 0,
            'matched_event_id': '',
            'all_matched_events': '',
            'maintenance_date': '',
            'maintenance_type': '',
            'spatial_dist_m': '',
            'time_diff_days': '',
        })
        label_stats['negative'] += 1

labels_df = pd.DataFrame(label_rows)
labels_df.to_csv(LABELS_40, index=False)

total = label_stats['positive'] + label_stats['negative']
print(f"Total windows labeled: {total}")
print(f"  Positive: {label_stats['positive']} ({100*label_stats['positive']/total:.1f}%)")
print(f"  Negative: {label_stats['negative']} ({100*label_stats['negative']/total:.1f}%)")
print(f"  Per event:")
for evt_id in sorted(label_stats['per_event']):
    print(f"    {evt_id}: {label_stats['per_event'][evt_id]} positive windows")

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4: Temporal Balance Report
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 4: Temporal Balance Report")
print("="*70)

years = Counter()
months = Counter()
pos_years = Counter()
pos_months = Counter()
neg_years = Counter()
neg_months = Counter()
pos_pass_years = Counter()
neg_pass_years = Counter()

for pid in selected_all:
    pdt = pass_date(pid)
    ym = pdt.strftime('%Y-%m')
    y = pdt.year
    role = 'positive' if pid in selected_pos else 'negative'

    years[y] += 1
    months[ym] += 1
    if role == 'positive':
        pos_years[y] += 1
        pos_months[ym] += 1
        pos_pass_years[y] += 1
    else:
        neg_years[y] += 1
        neg_months[ym] += 1
        neg_pass_years[y] += 1

# Event coverage (based on actual labels + multi-event pass assignment)
event_coverage = {}
for evt in EVENTS:
    evt_id = evt['id']
    evt_pos_windows = label_stats['per_event'].get(evt_id, 0)
    evt_pos_passes = sum(1 for pid, info in selected_pos.items() if evt_id in info['event_ids'])
    candidates_available = len(positive_by_event.get(evt_id, []))
    event_coverage[evt_id] = {
        'positive_windows': evt_pos_windows,
        'positive_passes_selected': evt_pos_passes,
        'positive_passes_available': candidates_available,
        'covered': evt_pos_passes >= PER_EVENT_MIN_POSITIVE and evt_pos_windows > 0,
    }

# Suggested split: stratified by year-month, 60/20/20, ensure each split has ≥1 positive
all_sorted = sorted(selected_all)
by_month = defaultdict(list)
for pid in all_sorted:
    by_month[pass_date(pid).strftime('%Y-%m')].append(pid)

train, val, test = [], [], []
for ym in sorted(by_month):
    passes = sorted(by_month[ym])
    n = len(passes)
    if n >= 3:
        k_train = max(1, int(n * 0.6))
        k_val = max(1, int(n * 0.2))
        train.extend(passes[:k_train])
        val.extend(passes[k_train:k_train + k_val])
        test.extend(passes[k_train + k_val:])
    elif n == 2:
        train.append(passes[0])
        val.append(passes[1])
    else:
        train.append(passes[0])

# Ensure test has at least 1 positive pass (swap from val if needed)
test_pos = [p for p in test if p in selected_pos]
if not test_pos:
    # Find a positive pass in val and swap with a negative in test
    val_pos = [p for p in val if p in selected_pos]
    test_neg = [p for p in test if p not in selected_pos]
    if val_pos and test_neg:
        val.remove(val_pos[0])
        test.remove(test_neg[0])
        val.append(test_neg[0])
        test.append(val_pos[0])
        print(f"  Swapped {val_pos[0]} (pos) from val→test, {test_neg[0]} (neg) from test→val")

def split_stats(split_pids):
    pos = sum(1 for p in split_pids if p in selected_pos)
    neg = len(split_pids) - pos
    yrs = Counter(pass_date(p).year for p in split_pids)
    return {
        'n': len(split_pids), 'positive': pos, 'negative': neg,
        'years': {str(k): v for k, v in sorted(yrs.items())},
    }

# Year balance check
year_balance_ok = True
year_balance_issues = []
for y in sorted(years):
    p_count = pos_pass_years.get(y, 0)
    n_count = neg_pass_years.get(y, 0)
    if p_count > 0 and n_count == 0:
        year_balance_issues.append(f"Year {y}: {p_count} positive but 0 negative passes")
        year_balance_ok = False
    if n_count > 0 and p_count == 0:
        year_balance_issues.append(f"Year {y}: {n_count} negative but 0 positive passes")
        # This is less severe but worth noting

report = {
    'generated': datetime.now().isoformat(),
    'parameters': {
        'target_pass_count': TARGET_PASS_COUNT,
        'spatial_tol_m': STRICT_SPATIAL_TOL_M,
        'time_window_days': STRICT_TIME_WINDOW_DAYS,
        'matching_time_window_days': MATCHING_TIME_WINDOW_DAYS,
        'expanded_time_window_days': EXPANDED_TIME_WINDOW_DAYS,
        'per_event_min_positive': PER_EVENT_MIN_POSITIVE,
    },
    'pass_selection': {
        'total_passes_selected': len(selected_all),
        'positive_passes': len(selected_pos),
        'negative_passes': len(selected_neg),
        'pass_ids': sorted(selected_all),
        'positive_pass_ids': sorted(selected_pos),
        'negative_pass_ids': sorted(selected_neg),
    },
    'temporal_balance': {
        'per_year': {str(y): {
            'total': years[y],
            'positive': pos_pass_years.get(y, 0),
            'negative': neg_pass_years.get(y, 0),
        } for y in sorted(years)},
        'per_month': {ym: {
            'total': months[ym],
            'positive': pos_months.get(ym, 0),
            'negative': neg_months.get(ym, 0),
        } for ym in sorted(months)},
        'year_balance_check': 'PASS' if year_balance_ok else 'WARN',
        'year_balance_issues': year_balance_issues,
    },
    'label_statistics': {
        'total_windows': total,
        'positive_windows': label_stats['positive'],
        'negative_windows': label_stats['negative'],
        'positive_ratio': round(label_stats['positive'] / max(total, 1), 4),
        'per_event_positive_windows': {k: v for k, v in sorted(label_stats['per_event'].items())},
    },
    'event_coverage': event_coverage,
    'unmatched_positives': unmatched_positives,
    'decision_log': decision_log,
    'suggested_split': {
        'train': split_stats(train),
        'val': split_stats(val),
        'test': split_stats(test),
    },
}

with open(REPORT_40, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)
print(f"\nTime balance report saved: {REPORT_40}")

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("BENCHMARK EXPANSION COMPLETE")
print("="*70)
print(f"Selected: {len(selected_pos)} positive + {len(selected_neg)} negative = {len(selected_all)} total passes")
print(f"Windows:  {total} ({label_stats['positive']} positive, {label_stats['negative']} negative)")
print(f"Positive ratio: {100*label_stats['positive']/max(total,1):.1f}%")
print(f"\nYear distribution:")
for y in sorted(report['temporal_balance']['per_year']):
    info = report['temporal_balance']['per_year'][y]
    bar = '+' * info['positive'] + '-' * info['negative']
    print(f"  {y}: {bar} ({info['positive']} pos, {info['negative']} neg)")

print(f"\nMonthly distribution:")
for ym in sorted(report['temporal_balance']['per_month']):
    info = report['temporal_balance']['per_month'][ym]
    bar = '+' * info['positive'] + '-' * info['negative']
    print(f"  {ym}: {bar} ({info['positive']} pos, {info['negative']} neg)")

print(f"\nEvent coverage:")
for evt_id, info in sorted(report['event_coverage'].items()):
    status = 'OK' if info['covered'] else 'MISSING'
    print(f"  {evt_id}: {info['positive_passes_selected']}/{info['positive_passes_available']} passes "
          f"({info['positive_windows']} windows) — {status}")

if year_balance_issues:
    print(f"\nYear balance WARNINGS:")
    for issue in year_balance_issues:
        print(f"  - {issue}")

if unmatched_positives:
    print(f"\nUNMATCHED POSITIVES:")
    for pid in unmatched_positives:
        print(f"  - {pid} ({pass_date(pid).date()})")

print(f"\nSuggested split:")
for sn in ['train', 'val', 'test']:
    s = report['suggested_split'][sn]
    print(f"  {sn}: {s['n']} passes (pos={s['positive']}, neg={s['negative']}) years={s['years']}")

print(f"\nOutput files:")
print(f"  Pass list:     {PASS_LIST_40}")
print(f"  Manifest:      {MANIFEST_40}")
print(f"  Labels:        {LABELS_40}")
print(f"  Report:        {REPORT_40}")

print("\nDONE. Review the report and pass list before proceeding to feature extraction.")
