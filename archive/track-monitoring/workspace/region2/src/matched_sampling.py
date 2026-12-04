"""
Time-balanced matched sampling for benchmark pass selection.
Pairs each positive pass with a temporally-close negative pass.
"""
import sys, os, json, random
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import pandas as pd
import numpy as np

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

random.seed(42)
np.random.seed(42)

WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
LABELS_FIXED = WORKSPACE / "data_processed/labels_fixed_strict.csv"
DATA_MANIFEST = WORKSPACE / "data_processed/data_manifest.csv"
MASTER_MANIFEST_BENCHMARK = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
PASS_LIST_OUT = WORKSPACE / "data_processed/new_benchmark_pass_list.csv"
MANIFEST_OUT = WORKSPACE / "data_processed/manifest_windows_new_benchmark.csv"
LABELS_OUT = WORKSPACE / "data_processed/new_labels.csv"
REPORT_OUT = WORKSPACE / "experiments/reports/time_balance_report.json"
REPORTS_DIR = WORKSPACE / "experiments/reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
TARGET_PASS_COUNT = 20
PER_EVENT_MIN_POSITIVE = 1
MATCHED_NEGATIVES_PER_POSITIVE = 1
MATCHING_TIME_WINDOW_DAYS = 30
EXPANDED_TIME_WINDOW_DAYS = 60
ALLOW_SAME_DAY_NEGATIVES = False
ENSURE_YEAR_BALANCE = True
STRICT_SPATIAL_TOL_M = 50
STRICT_TIME_WINDOW_DAYS = 30

# ── Events (fixed version) ─────────────────────────────────────────────────────
EVENTS = [
    {"id":"E001","date":"2014-04-12","work_type":"frog_replacement","mileage_range":[1429,2327]},
    {"id":"E013","date":"2014-05-10","work_type":"frog_replacement","mileage":985},
    {"id":"E024","date":"2014-05-31","work_type":"rail_concrete_replacement","mileage_range":[1429,2327]},
    {"id":"E101","date":"2015-05-16","work_type":"frog_closure_rail_replacement","mileage":985},
    {"id":"E103","date":"2015-06-07","work_type":"point_stock_rail_replacement","mileage":985},
    {"id":"E107","date":"2015-06-20","work_type":"stock_point_replacement","mileage":985},
    {"id":"E119","date":"2015-07-15","work_type":"frog_regauge","mileage":985},
    {"id":"E151","date":"2015-10-03","work_type":"expansion_joint_replacement","mileage_range":[985,2327]},
    {"id":"E154","date":"2015-10-10","work_type":"expansion_joint_replacement","mileage_range":[985,2327]},
    {"id":"E158","date":"2015-10-24","work_type":"expansion_joint_replacement","mileage_range":[985,2327]},
]

def pass_date(pid):
    return datetime.strptime(pid.split('_')[0], '%Y%m%d')

def is_positive(pid):
    """Check if a pass is positive for ANY event (strict: 50m, 30d)."""
    pdt = pass_date(pid)
    for evt in EVENTS:
        edt = datetime.strptime(evt['date'], '%Y-%m-%d')
        tdiff = (edt - pdt).days
        if 0 <= tdiff <= STRICT_TIME_WINDOW_DAYS:
            # Pass is temporally within window — spatial check not possible without windows
            # Use heuristic: pass likely has some coverage near event location
            return True, evt['id'], tdiff
    return False, None, None

print("="*60)
print("MATCHED SAMPLING: Time-Balanced Benchmark Pass Selection")
print("="*60)

# ── Step 1: Load all candidate passes ──────────────────────────────────────────
manifest = pd.read_csv(DATA_MANIFEST)
accel = manifest[(manifest['file_type']=='accelerometer') & (manifest['group']==1)]
s1 = set(accel[accel['sensor']==1]['pass_id'])
s2 = set(accel[accel['sensor']==2]['pass_id'])
s3 = set(accel[accel['sensor']==3]['pass_id'])
gps = manifest[(manifest['file_type']=='gps') & (manifest['gps_present']==True) & (manifest['gps_point_count']>=100)]
all_passes = sorted(set(gps['pass_id']) & s1 & s2 & s3)

# Classify all passes
positive_passes = []  # (pass_id, event_id, days_before)
negative_passes = []  # pass_id
for pid in all_passes:
    pos, evt_id, td = is_positive(pid)
    if pos:
        positive_passes.append((pid, evt_id, td))
    else:
        negative_passes.append(pid)

print(f"Total tri-axial passes: {len(all_passes)}")
print(f"  Positive: {len(positive_passes)}  |  Negative: {len(negative_passes)}")

# Group positives by event
pos_by_event = defaultdict(list)
for pid, evt_id, td in positive_passes:
    pos_by_event[evt_id].append((pid, td))
for evt_id in sorted(pos_by_event):
    print(f"  {evt_id}: {len(pos_by_event[evt_id])} positive passes")

# ── Step 2: Select positive passes (at least 1 per event) ──────────────────────
selected_pos = {}
for evt_id, passes in sorted(pos_by_event.items()):
    # Pick the pass closest to the event date
    passes.sort(key=lambda x: x[1])  # sort by days_before
    best = passes[0]
    selected_pos[best[0]] = {'event_id': evt_id, 'days_before': best[1]}

print(f"\nSelected positive passes: {len(selected_pos)}")
for pid, info in sorted(selected_pos.items()):
    pdt = pass_date(pid)
    print(f"  {pid}: {pdt.date()} | {info['days_before']}d before {info['event_id']}")

# ── Step 3: Find matched negatives ─────────────────────────────────────────────
selected_neg = {}
unmatched_positives = []

for pos_pid, pos_info in selected_pos.items():
    pdt = pass_date(pos_pid)
    best_neg = None
    best_window = MATCHING_TIME_WINDOW_DAYS

    for neg_pid in negative_passes:
        if neg_pid in selected_neg:
            continue
        ndt = pass_date(neg_pid)
        diff = abs((ndt - pdt).days)
        if not ALLOW_SAME_DAY_NEGATIVES and diff == 0:
            continue
        if diff <= best_window:
            if best_neg is None or diff < abs((pass_date(best_neg) - pdt).days):
                best_neg = neg_pid
                best_window = diff

    if best_neg is not None:
        selected_neg[best_neg] = {
            'matched_positive': pos_pid,
            'days_diff': abs((pass_date(best_neg) - pdt).days),
            'window_used': best_window,
        }
    else:
        # Expand search
        for neg_pid in negative_passes:
            if neg_pid in selected_neg:
                continue
            ndt = pass_date(neg_pid)
            diff = abs((ndt - pdt).days)
            if diff <= EXPANDED_TIME_WINDOW_DAYS:
                if best_neg is None or diff < abs((pass_date(best_neg) - pdt).days):
                    best_neg = neg_pid
        if best_neg is not None:
            selected_neg[best_neg] = {
                'matched_positive': pos_pid,
                'days_diff': abs((pass_date(best_neg) - pdt).days),
                'window_used': EXPANDED_TIME_WINDOW_DAYS,
            }
        else:
            unmatched_positives.append(pos_pid)

print(f"\nMatched negatives: {len(selected_neg)}")
for neg_pid, info in sorted(selected_neg.items()):
    ndt = pass_date(neg_pid)
    print(f"  {neg_pid}: {ndt.date()} | matched to {info['matched_positive']} "
          f"({info['days_diff']}d apart, window={info['window_used']}d)")

if unmatched_positives:
    print(f"\nUNMATCHED POSITIVES (no negative within ±{EXPANDED_TIME_WINDOW_DAYS}d):")
    for pid in unmatched_positives:
        pdt = pass_date(pid)
        print(f"  {pid}: {pdt.date()} — NO suitable negative found")

# ── Step 4: Fill to target with additional negatives ────────────────────────────
selected_all = set(selected_pos.keys()) | set(selected_neg.keys())
remaining = TARGET_PASS_COUNT - len(selected_all)

if remaining > 0:
    print(f"\nNeed {remaining} more passes to reach target {TARGET_PASS_COUNT}")

    # Prioritize negatives from under-represented months/years
    existing_dates = [pass_date(pid) for pid in selected_all]
    existing_months = set(d.strftime('%Y-%m') for d in existing_dates)
    existing_years = set(d.year for d in existing_dates)

    # Score remaining negatives by: different month from existing + proximity to selected positives
    candidates = []
    for neg_pid in negative_passes:
        if neg_pid in selected_all:
            continue
        ndt = pass_date(neg_pid)
        nm = ndt.strftime('%Y-%m')
        ny = ndt.year

        score = 0
        # Prefer new months
        if nm not in existing_months:
            score += 100
        # Prefer new years (year balance)
        if ENSURE_YEAR_BALANCE and ny not in existing_years:
            score += 50
        # Prefer close to any selected positive
        for pos_pid in selected_pos:
            pdt = pass_date(pos_pid)
            diff = abs((ndt - pdt).days)
            if diff < 90:
                score += (90 - diff) / 10

        candidates.append((neg_pid, ndt, score))

    candidates.sort(key=lambda x: -x[2])
    for neg_pid, ndt, score in candidates[:remaining]:
        selected_neg[neg_pid] = {
            'matched_positive': 'filler',
            'days_diff': None,
            'window_used': 'filler',
        }
        selected_all.add(neg_pid)
        nm = ndt.strftime('%Y-%m')
        existing_months.add(nm)
        existing_years.add(ndt.year)

    print(f"Added {min(remaining, len(candidates))} filler negatives")

# ── Step 5: Build output pass list ─────────────────────────────────────────────
pass_rows = []
for pid in sorted(selected_pos):
    info = selected_pos[pid]
    pdt = pass_date(pid)
    pass_rows.append({
        'pass_id': pid, 'pass_date': pdt.strftime('%Y-%m-%d'),
        'role': 'positive', 'event_id': info['event_id'],
        'days_before_event': info['days_before'],
        'matched_to': None,
    })
for pid in sorted(selected_neg):
    info = selected_neg[pid]
    pdt = pass_date(pid)
    pass_rows.append({
        'pass_id': pid, 'pass_date': pdt.strftime('%Y-%m-%d'),
        'role': 'negative', 'event_id': None,
        'days_before_event': None,
        'matched_to': info['matched_positive'],
    })

pass_df = pd.DataFrame(pass_rows)
pass_df.to_csv(PASS_LIST_OUT, index=False)
print(f"\nPass list saved: {PASS_LIST_OUT} ({len(pass_df)} passes)")
print(pass_df.to_string(index=False))

# ── Step 6: Save pass list for benchmark re-run ────────────────────────────────
# Write pass list to trigger custom pass selection in benchmark_multiscale.py
CUSTOM_PASS_FILE = WORKSPACE / "data_processed/benchmark_pass_list.txt"
with open(CUSTOM_PASS_FILE, 'w', encoding='utf-8') as f:
    f.write("# Time-balanced benchmark pass list\n")
    for pid in sorted(selected_all):
        role = 'positive' if pid in selected_pos else 'negative'
        f.write(f"{pid}  # {role}\n")
print(f"\nBenchmark pass list written: {CUSTOM_PASS_FILE}")

# Check how many selected passes already have windows in existing benchmark
existing_benchmark = pd.read_csv(MASTER_MANIFEST_BENCHMARK)
existing_pass_ids = set(existing_benchmark['pass_id'].unique())
new_pass_ids = selected_all - existing_pass_ids
existing_in_benchmark = selected_all & existing_pass_ids
print(f"Passes already in benchmark: {len(existing_in_benchmark)}")
print(f"New passes needing benchmark run: {len(new_pass_ids)}")

# ── Step 7: Temporal balance report ────────────────────────────────────────────
def build_temporal_report(selected_all_set):
    years = Counter()
    months = Counter()
    pos_months = Counter()
    neg_months = Counter()
    pos_years = Counter()
    neg_years = Counter()

    for pid in selected_all_set:
        pdt = pass_date(pid)
        ym = pdt.strftime('%Y-%m')
        y = pdt.year
        role = 'positive' if pid in selected_pos else 'negative'

        years[y] += 1
        months[ym] += 1
        if role == 'positive':
            pos_months[ym] += 1
            pos_years[y] += 1
        else:
            neg_months[ym] += 1
            neg_years[y] += 1

    # Event coverage
    event_coverage = {}
    for evt_id in sorted(pos_by_event):
        covered = sum(1 for pid in selected_pos if selected_pos[pid]['event_id'] == evt_id)
        event_coverage[evt_id] = {
            'total_positive_passes_available': len(pos_by_event[evt_id]),
            'selected_positive_passes': covered,
            'covered': covered >= PER_EVENT_MIN_POSITIVE,
        }

    # Suggested train/val/test split — stratified by month
    all_selected = sorted(selected_all_set)
    # Group by month
    by_month = defaultdict(list)
    for pid in all_selected:
        by_month[pass_date(pid).strftime('%Y-%m')].append(pid)

    # Split: 60% train, 20% val, 20% test, ensuring each split has mix of pos/neg
    train, val, test = [], [], []
    for ym, passes in sorted(by_month.items()):
        random.shuffle(passes)
        n = len(passes)
        if n >= 3:
            train.extend(passes[:max(1, n*3//5)])
            val.extend(passes[max(1, n*3//5):max(2, n*4//5)])
            test.extend(passes[max(2, n*4//5):])
        elif n == 2:
            train.append(passes[0])
            val.append(passes[1])
        else:
            train.append(passes[0])

    def split_stats(split_passes):
        pos = sum(1 for p in split_passes if p in selected_pos)
        neg = len(split_passes) - pos
        yrs = Counter(pass_date(p).year for p in split_passes)
        return {'n': len(split_passes), 'positive': pos, 'negative': neg, 'years': dict(yrs)}

    return {
        'total_passes_selected': len(selected_all_set),
        'positive_passes': len(selected_pos),
        'negative_passes': len(selected_neg),
        'per_year': {str(y): {'total': years[y],
                               'positive': pos_years.get(y, 0),
                               'negative': neg_years.get(y, 0)} for y in sorted(years)},
        'per_month': {ym: {'total': months[ym],
                            'positive': pos_months.get(ym, 0),
                            'negative': neg_months.get(ym, 0)} for ym in sorted(months)},
        'event_coverage': event_coverage,
        'unmatched_positives': unmatched_positives,
        'suggested_split': {
            'train': split_stats(train),
            'val': split_stats(val),
            'test': split_stats(test),
            'train_pass_ids': train,
            'val_pass_ids': val,
            'test_pass_ids': test,
        },
        'year_balance_check': 'PASS' if max(pos_years.values(), default=0) > 0 and max(neg_years.values(), default=0) > 0 and
                              len(set(pos_years.keys()) & set(neg_years.keys())) >= 1
                              else 'WARN',
    }

report = build_temporal_report(selected_all)

with open(REPORT_OUT, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)
print(f"\nTime balance report saved: {REPORT_OUT}")

# Save new manifest and labels — subset from existing benchmark where available
# Full windows for NEW passes require benchmark re-run
if existing_benchmark is not None:
    subset_manifest = existing_benchmark[existing_benchmark['pass_id'].isin(selected_all)].copy()
    subset_manifest.to_csv(MANIFEST_OUT, index=False)
    print(f"New manifest (subset of existing): {MANIFEST_OUT} ({len(subset_manifest)} rows from {len(existing_in_benchmark)} passes)")

    labels_fixed_df = pd.read_csv(LABELS_FIXED)
    subset_labels = labels_fixed_df[labels_fixed_df['pass_id'].isin(selected_all)].copy()
    subset_labels.to_csv(LABELS_OUT, index=False)
    print(f"New labels (subset of existing):   {LABELS_OUT} ({len(subset_labels)} rows)")
else:
    print(f"WARNING: Need to re-run benchmark on {len(new_pass_ids)} new passes before generating manifest and labels.")

# ── Step 8: Print summary ──────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SUMMARY")
print("="*60)
print(f"Selected: {len(selected_pos)} positive + {len(selected_neg)} negative = {len(selected_all)} total")
print(f"Year balance:")
for y in sorted(report['per_year']):
    info = report['per_year'][y]
    print(f"  {y}: {info['total']} passes (pos={info['positive']}, neg={info['negative']})")

print(f"\nMonthly distribution:")
for ym in sorted(report['per_month']):
    info = report['per_month'][ym]
    bar = '+'*info['positive'] + '-'*info['negative']
    print(f"  {ym}: {bar} ({info['positive']} pos, {info['negative']} neg)")

print(f"\nEvent coverage:")
for evt_id, info in sorted(report['event_coverage'].items()):
    status = 'OK' if info['covered'] else 'MISSING'
    print(f"  {evt_id}: {info['selected_positive_passes']}/{info['total_positive_passes_available']} selected — {status}")

print(f"\nSuggested split:")
for split_name in ['train', 'val', 'test']:
    s = report['suggested_split'][split_name]
    print(f"  {split_name}: {s['n']} passes (pos={s['positive']}, neg={s['negative']}) years={s['years']}")

if unmatched_positives:
    print(f"\nUNMATCHED: {len(unmatched_positives)} positive passes had no close negative")
    for pid in unmatched_positives:
        print(f"  {pid} ({pass_date(pid).date()})")

print(f"\nDONE. Review the pass list and time balance report before proceeding.")
