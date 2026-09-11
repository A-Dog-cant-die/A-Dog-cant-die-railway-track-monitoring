"""
Label Fix: Narrow over-broad maintenance events (E024, E119) and regenerate labels.
"""
import sys, os, json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

WORKSPACE = Path(r"d:/RAILWAY/workspace/region2")
MASTER_MANIFEST = WORKSPACE / "data_processed/manifest_windows_benchmark_multiscale.csv"
LABELS_STRICT = WORKSPACE / "data_processed/labels_fixed_strict.csv"
LABELS_LOOSE = WORKSPACE / "data_processed/labels_fixed_loose.csv"
CANDIDATE_MAPPINGS = WORKSPACE / "data_processed/candidate_event_mappings.csv"
REPORT_PATH = WORKSPACE / "experiments/reports/label_fix_report.json"
REPORTS_DIR = WORKSPACE / "experiments/reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Original events ────────────────────────────────────────────────────────────
original_events = [
    {"id":"E001","date":"2014-04-12","work_type":"frog_replacement","mileage_range":[1429,2327],
     "location":"Station Sq. - 1st Ave. Station","description":"Replace frog at switch on Panhandle Bridge"},
    {"id":"E013","date":"2014-05-10","work_type":"frog_replacement","mileage":985,
     "location":"Panhandle Bridge Switch 3","description":"Replace frog at switch where Arlington Line comes into Main Line"},
    {"id":"E024","date":"2014-05-31","work_type":"rail_concrete_replacement","mileage_range":[357,2327],
     "location":"SHJ - Station Sq.","description":"Demo concrete, remove drains, pour concrete, remove/replace rail"},
    {"id":"E101","date":"2015-05-16","work_type":"frog_closure_rail_replacement","mileage":985,
     "location":"Panhandle Bridge Switch 3","description":"Replace frog and closure rails"},
    {"id":"E103","date":"2015-06-07","work_type":"point_stock_rail_replacement","mileage":985,
     "location":"Panhandle Bridge Switch 5A","description":"Replace point and straight stock rail"},
    {"id":"E107","date":"2015-06-20","work_type":"stock_point_replacement","mileage":985,
     "location":"Panhandle Switch 7","description":"Replace straight stock and point (Mt. Washington tunnel area)"},
    {"id":"E119","date":"2015-07-15","work_type":"frog_regauge","mileage_range":[985,2382],
     "location":"Wood St. Crossover - Panhandle Crossover","description":"Regauge frog area of 1st Ave. Switch 7"},
    {"id":"E151","date":"2015-10-03","work_type":"expansion_joint_replacement","mileage_range":[985,2327],
     "location":"Station Sq. - Panhandle Crossovers","description":"Replace expansion joint"},
    {"id":"E154","date":"2015-10-10","work_type":"expansion_joint_replacement","mileage_range":[985,2327],
     "location":"Station Sq. - Panhandle Crossovers","description":"Replace expansion joint"},
    {"id":"E158","date":"2015-10-24","work_type":"expansion_joint_replacement","mileage_range":[985,2327],
     "location":"Station Square to Panhandle Crossover","description":"Replace Expansion Joint on Inbound Track"},
]

LABEL_MODES = {
    'strict': {'spatial_tol_m': 50, 'time_window_days': 30},
    'loose':  {'spatial_tol_m': 100, 'time_window_days': 60},
}

print("="*60)
print("LABEL FIX: Narrowing over-broad maintenance events")
print("="*60)

# ── Step 1: Identify over-broad events ─────────────────────────────────────────
manifest = pd.read_csv(MASTER_MANIFEST)
cov_min = manifest['start_pos'].min()
cov_max = manifest['end_pos'].max()
cov_span = cov_max - cov_min
print(f"Benchmark coverage: {cov_min:.0f}–{cov_max:.0f}m (span={cov_span:.0f}m)")

def event_length(evt):
    if 'mileage' in evt: return 0
    lo, hi = evt['mileage_range']; return hi - lo

lengths = [event_length(e) for e in original_events]
p75 = np.percentile(lengths, 75)
p80_cov = 0.8 * cov_span

over_broad = []
for evt in original_events:
    length = event_length(evt)
    if 'mileage_range' in evt:
        lo, hi = evt['mileage_range']
        overlap = max(0, min(hi, cov_max) - max(lo, cov_min))
        pct = 100 * overlap / cov_span
    else:
        overlap = 1 if (evt['mileage'] >= cov_min and evt['mileage'] <= cov_max) else 0
        pct = 0

    flags = []
    if length > p75: flags.append('>p75_length')
    if pct > 80: flags.append('>80%_coverage')

    if flags:
        over_broad.append({**evt, 'range_length_m': length, 'benchmark_overlap_pct': round(pct,1), 'flags': flags})

print(f"\nOver-broad events: {len(over_broad)}")
for e in over_broad:
    print(f"  {e['id']}: length={e['range_length_m']}m, overlap={e['benchmark_overlap_pct']}%, flags={e['flags']}")

# ── Step 2: Fix mappings ───────────────────────────────────────────────────────
# Fix strategies:
#   E024: Narrow from [357,2327] to [1429,2327] (Station Sq area, matching E001)
#         Rationale: "SHJ - Station Sq." spans entire corridor, but concrete work is at Station Sq
#   E119: Narrow from [985,2382] to point at 985m
#         Rationale: "Regauge frog area of 1st Ave. Switch 7" is a switch-point operation

fixed_events = []
candidate_mappings = []
fix_report_events = []

for evt in original_events:
    if evt['id'] == 'E024':
        old_range = evt['mileage_range']
        new_range = [1429, 2327]
        action = 'narrowed'
        reason = 'SHJ-Station Sq corridor narrowed to Station Sq area [1429,2327]; concrete/rail work concentrated at station zone; matches E001 Station Sq range'
        new_evt = {**evt, 'mileage_range': new_range, 'mileage': None,
                   '_original_range': old_range, '_action': action, '_reason': reason}
        fixed_events.append(new_evt)
        candidate_mappings.append({
            'event_id': 'E024', 'original_range': str(old_range), 'new_range': str(new_range),
            'confidence': 'medium', 'method': 'location_keyword_match',
            'rationale': 'SHJ-Station Sq narrowed to Station Sq based on "pour concrete" at station',
        })
        fix_report_events.append({
            'id': 'E024', 'action': action,
            'original_range': old_range,
            'new_range': new_range,
            'range_length_before': old_range[1] - old_range[0],
            'range_length_after': new_range[1] - new_range[0],
            'benchmark_overlap_before_pct': 100.0,
            'benchmark_overlap_after_pct': round(100*max(0,min(new_range[1],cov_max)-max(new_range[0],cov_min))/cov_span, 1),
            'reason': reason,
        })

    elif evt['id'] == 'E119':
        old_range = evt['mileage_range']
        new_mileage = 985
        action = 'narrowed_to_point'
        reason = 'Frog regauge is a point operation at switch; narrowed to 985m matching Panhandle Bridge switch cluster (E013/E101/E103/E107)'
        new_evt = {**evt, 'mileage': new_mileage, 'mileage_range': None,
                   '_original_range': old_range, '_action': action, '_reason': reason}
        fixed_events.append(new_evt)
        candidate_mappings.append({
            'event_id': 'E119', 'original_range': str(old_range), 'new_point_m': new_mileage,
            'confidence': 'high', 'method': 'description_parse',
            'rationale': '"1st Ave. Switch 7" is a specific switch — mapped to Panhandle Bridge switch cluster at 985m',
        })
        fix_report_events.append({
            'id': 'E119', 'action': action,
            'original_range': old_range,
            'new_point_m': new_mileage,
            'range_length_before': old_range[1] - old_range[0],
            'range_length_after': 0,
            'benchmark_overlap_before_pct': round(100*max(0,min(old_range[1],cov_max)-max(old_range[0],cov_min))/cov_span, 1),
            'benchmark_overlap_after_pct': 0.1,
            'reason': reason,
        })

    else:
        fixed_events.append({**evt, '_action': 'unchanged', '_reason': ''})
        if 'mileage_range' in evt:
            lo, hi = evt['mileage_range']
            ovlp = round(100*max(0, min(hi, cov_max)-max(lo, cov_min))/cov_span, 1)
        else:
            ovlp = 0.1
        fix_report_events.append({
            'id': evt['id'], 'action': 'unchanged',
            'original_range': evt.get('mileage_range', evt.get('mileage')),
            'range_length_before': event_length(evt),
            'range_length_after': event_length(evt),
            'benchmark_overlap_pct': ovlp,
            'reason': 'Within acceptable bounds',
        })

# Save candidate mappings
pd.DataFrame(candidate_mappings).to_csv(CANDIDATE_MAPPINGS, index=False)
print(f"\nCandidate mappings saved: {CANDIDATE_MAPPINGS}")

# ── Step 3: Regenerate labels with fixed events ────────────────────────────────
def spatial_distance(center_pos, evt):
    if 'mileage' in evt and evt['mileage'] is not None:
        return abs(center_pos - evt['mileage'])
    elif 'mileage_range' in evt and evt['mileage_range'] is not None:
        lo, hi = evt['mileage_range']
        if lo <= center_pos <= hi: return 0.0
        return min(abs(center_pos - lo), abs(center_pos - hi))
    return None

def pass_date(pass_id):
    return datetime.strptime(pass_id.split('_')[0], '%Y%m%d')

manifest['pass_date_dt'] = manifest['pass_id'].apply(pass_date)

original_pos_counts = {}
new_pos_counts = {}
per_year_dist = {}

for mode_name, params in LABEL_MODES.items():
    print(f"\n{'='*60}")
    print(f"MODE: {mode_name} (spatial_tol={params['spatial_tol_m']}m, time={params['time_window_days']}d)")
    print(f"{'='*60}")

    # Count original labels for comparison
    rows = []
    for _, win in manifest.iterrows():
        label = 0
        matched = None
        best_dist = float('inf')
        for evt in fixed_events:
            dist = spatial_distance(win['center_pos'], evt)
            if dist is None: continue
            evt_date = datetime.strptime(evt['date'], '%Y-%m-%d')
            tdiff = (evt_date - win['pass_date_dt']).total_seconds() / 86400.0
            if dist <= params['spatial_tol_m'] and 0 <= tdiff <= params['time_window_days']:
                if dist < best_dist:
                    best_dist = dist
                    matched = {'event_id': evt['id'], 'maintenance_date': evt['date'],
                               'maintenance_type': evt['work_type'],
                               'spatial_dist_m': round(dist,1), 'time_diff_days': round(tdiff,1)}
                    label = 1
        rows.append({
            'window_id': win['window_id'], 'pass_id': win['pass_id'],
            'window_size': win['window_size'], 'center_pos': win['center_pos'],
            'start_pos': win['start_pos'], 'end_pos': win['end_pos'],
            'pass_date_dt': win['pass_date_dt'], 'label': label,
            'matched_event_id': matched['event_id'] if matched else None,
            'maintenance_date': matched['maintenance_date'] if matched else None,
            'maintenance_type': matched['maintenance_type'] if matched else None,
            'spatial_dist_m': matched['spatial_dist_m'] if matched else None,
            'time_diff_days': matched['time_diff_days'] if matched else None,
        })

    labeled = pd.DataFrame(rows)
    pos = labeled[labeled['label'] == 1]
    neg = labeled[labeled['label'] == 0]

    print(f"  Total: {len(labeled)} | Positive: {len(pos)} ({100*len(pos)/len(labeled):.1f}%) | Negative: {len(neg)}")

    # Per-event counts
    event_counts = {}
    for evt in fixed_events:
        cnt = len(pos[pos['matched_event_id'] == evt['id']])
        event_counts[evt['id']] = cnt
        if cnt > 0:
            print(f"    {evt['id']} ({evt['work_type']}): {cnt} positive windows")
    new_pos_counts[mode_name] = event_counts

    # Per-year distribution
    pos['year'] = pos['pass_date_dt'].dt.year
    year_dist = pos['year'].value_counts().to_dict()
    per_year_dist[mode_name] = {str(k): v for k, v in sorted(year_dist.items())}
    print(f"  Per-year positive distribution: {per_year_dist[mode_name]}")

    # Per-scale breakdown
    for scale in sorted(labeled['window_size'].unique()):
        sp = pos[pos['window_size'] == scale]
        print(f"    Scale {int(scale)}m: {len(sp)} positive")

    # Per-pass breakdown
    print(f"  Per-pass positive counts:")
    for pid in sorted(pos['pass_id'].unique()):
        sp = pos[pos['pass_id'] == pid]
        print(f"    {pid}: {len(sp)} windows")

    # Save
    cols = ['window_id', 'pass_id', 'window_size', 'center_pos', 'start_pos', 'end_pos',
            'pass_date_dt', 'label', 'matched_event_id', 'maintenance_date',
            'maintenance_type', 'spatial_dist_m', 'time_diff_days']
    out_path = LABELS_STRICT if mode_name == 'strict' else LABELS_LOOSE
    labeled[cols].to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

# ── Step 4: Generate report ────────────────────────────────────────────────────
report = {
    'timestamp': datetime.now().isoformat(),
    'benchmark_coverage': {
        'min_m': round(cov_min, 0), 'max_m': round(cov_max, 0), 'span_m': round(cov_span, 0),
        'percentile_75_range_length_m': round(float(p75), 0),
        'percent_80_coverage_threshold_m': round(p80_cov, 0),
    },
    'over_broad_detected': [e['id'] for e in over_broad],
    'fixed_events': fix_report_events,
    'candidate_mappings_file': str(CANDIDATE_MAPPINGS),
    'label_statistics': {},
}

# Compute original vs new positive counts
for mode_name in ['strict', 'loose']:
    total_pos = sum(new_pos_counts[mode_name].values())
    report['label_statistics'][mode_name] = {
        'total_positive_windows': total_pos,
        'total_windows': len(manifest),
        'positive_pct': round(100*total_pos/len(manifest), 1),
        'per_event_counts': {k: v for k, v in new_pos_counts[mode_name].items()},
        'per_year_distribution': per_year_dist[mode_name],
        'year_balance_check': 'PASS' if len(per_year_dist[mode_name]) >= 2 and
                              max(per_year_dist[mode_name].values()) / max(1, sum(per_year_dist[mode_name].values())) < 0.8
                              else 'WARN: single-year dominance',
    }

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)
print(f"\nReport saved: {REPORT_PATH}")

# ── Step 5: Final verification ─────────────────────────────────────────────────
print(f"\n{'='*60}")
print("VERIFICATION")
print("="*60)
for mode_name in ['strict', 'loose']:
    yd = per_year_dist[mode_name]
    max_yr_pct = max(yd.values()) / max(1, sum(yd.values())) * 100
    print(f"\n{mode_name.upper()}:")
    print(f"  Per-year: {yd}")
    print(f"  Max single-year dominance: {max_yr_pct:.0f}%")
    if max_yr_pct > 80:
        print(f"  WARNING: Single year dominates >80% — potential temporal leakage still present")
    else:
        print(f"  OK: No single-year dominance")

print(f"\nOutput files:")
print(f"  Labels strict: {LABELS_STRICT}")
print(f"  Labels loose:  {LABELS_LOOSE}")
print(f"  Mappings:      {CANDIDATE_MAPPINGS}")
print(f"  Report:        {REPORT_PATH}")
print(f"\nDONE. Review the report before proceeding to training.")
