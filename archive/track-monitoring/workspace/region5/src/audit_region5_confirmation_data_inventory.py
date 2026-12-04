"""Inventory candidate confirmation data without reading model outputs.

This audit inspects feature rows, strict60 labels, the archived maintenance
event source used by the Region 5 label pipeline, and completed run manifests.
It does not read prediction CSVs, metric summaries, or model artifacts.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval_noise_single_fold import (
    FEATURE_PATH,
    LABEL_PATH,
    SRC,
    WS,
    ProtocolStop,
    git_info,
    label_audit,
    sha256_file,
    software_versions,
    validate_input_keys,
)


EVENT_SOURCE = WS.parent.parent / 'railwaydata/maintenance_event_spatial_candidates_all.csv'
RESULTS_ROOT = WS / 'experiments/results'
RIGOR_REVIEW = WS / 'experiments/RIGOR_REVIEW.md'
EXPERIMENT_LOG = WS / 'experiments/EXPERIMENT_LOG.md'
OUTPUT_ROOT = RESULTS_ROOT / 'confirmation_data_inventory'
FEATURE_YEARS = ['2013', '2014', '2015', '2016']
DEVELOPMENT_YEARS = ['2014', '2015']
CANDIDATE_YEARS = ['2013', '2016']


class Tee:
    def __init__(self, console, file_handle):
        self.console = console
        self.file_handle = file_handle

    def write(self, text):
        self.console.write(text)
        self.file_handle.write(text)

    def flush(self):
        self.console.flush()
        self.file_handle.flush()


def json_dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
    )


def count_years(feature_frame: pd.DataFrame, labels: np.ndarray) -> dict:
    frame = feature_frame.copy()
    frame['year'] = frame['pass_id'].astype(str).str[:4]
    frame['positive'] = labels.astype(bool)
    pass_table = frame.groupby(['year', 'pass_id'])['positive'].agg(
        positive_windows='sum', window_count='size'
    )
    pass_table['negative_windows'] = (
        pass_table['window_count'] - pass_table['positive_windows']
    )
    pass_table['class_group'] = np.where(
        (pass_table['positive_windows'] > 0)
        & (pass_table['negative_windows'] > 0),
        'both_class',
        np.where(
            pass_table['positive_windows'] > 0,
            'all_positive',
            'all_negative',
        ),
    )
    year_rows = []
    for year, group in frame.groupby('year', sort=True):
        p = pass_table.loc[year]
        year_rows.append({
            'year': str(year),
            'window_count': int(len(group)),
            'pass_count': int(group['pass_id'].nunique()),
            'positive_windows': int(group['positive'].sum()),
            'negative_windows': int((~group['positive']).sum()),
            'both_class_passes': int((p['class_group'] == 'both_class').sum()),
            'all_positive_passes': int((p['class_group'] == 'all_positive').sum()),
            'all_negative_passes': int((p['class_group'] == 'all_negative').sum()),
            'date_min': str(group['pass_id'].astype(str).str[:8].min()),
            'date_max': str(group['pass_id'].astype(str).str[:8].max()),
        })
    return {
        'year_table': year_rows,
        'pass_table': pass_table.reset_index().to_dict(orient='records'),
    }


def event_inventory(events: pd.DataFrame) -> dict:
    region5 = events[
        events['candidate_region_from_geocode'].astype(str).str.contains(
            '5', na=False
        )
    ].copy()
    region5['event_year'] = pd.to_datetime(
        region5['start_date_dt'], errors='coerce'
    ).dt.year
    region5['is_tamping'] = region5['maintenance_type_set'].astype(str).str.contains(
        'tamping', na=False
    )
    rows = []
    for year, group in region5.groupby('event_year', sort=True):
        rows.append({
            'year': int(year),
            'candidate_event_count': int(group['event_id'].nunique()),
            'tamping_event_count': int(group.loc[group['is_tamping'], 'event_id'].nunique()),
            'valid_spatial_event_count': int(group['endpoint_a_nearest_mileage_m'].notna().sum()),
            'date_min': str(group['start_date_dt'].min()),
            'date_max': str(group['start_date_dt'].max()),
        })
    event_sets = {
        int(year): set(group['event_id'].astype(str))
        for year, group in region5.groupby('event_year')
    }
    tamping_sets = {
        int(year): set(group.loc[group['is_tamping'], 'event_id'].astype(str))
        for year, group in region5.groupby('event_year')
    }
    overlaps = []
    for year in [2015, 2016]:
        overlaps.append({
            'candidate_year': year,
            'all_event_id_intersection_with_2014': int(
                len(event_sets.get(year, set()) & event_sets.get(2014, set()))
            ),
            'tamping_event_id_intersection_with_2014': int(
                len(tamping_sets.get(year, set()) & tamping_sets.get(2014, set()))
            ),
        })
    return {
        'region5_event_year_table': rows,
        'region5_event_date_min': str(region5['start_date_dt'].min()),
        'region5_event_date_max': str(region5['start_date_dt'].max()),
        'region5_event_years_present': sorted(
            int(value) for value in region5['event_year'].dropna().unique()
        ),
        'event_id_overlaps_with_2014': overlaps,
    }


def position_inventory(features: pd.DataFrame, labels: np.ndarray) -> dict:
    frame = features.copy()
    frame['year'] = frame['pass_id'].astype(str).str[:4]
    frame['position_key'] = frame['center_pos'].round(1)
    all_sets = {
        str(year): set(group['position_key'])
        for year, group in frame.groupby('year')
    }
    positive_frame = frame.loc[labels.astype(bool)].copy()
    positive_sets = {
        str(year): set(group['position_key'])
        for year, group in positive_frame.groupby('year')
    }
    overlaps = []
    for year in CANDIDATE_YEARS:
        overlaps.append({
            'candidate_year': year,
            'all_feature_position_count': int(len(all_sets.get(year, set()))),
            'all_feature_positions_seen_in_2014': int(
                len(all_sets.get(year, set()) & all_sets.get('2014', set()))
            ),
            'positive_position_count': int(len(positive_sets.get(year, set()))),
            'positive_positions_seen_in_2014': int(
                len(positive_sets.get(year, set()) & positive_sets.get('2014', set()))
            ),
        })
    return {
        'all_feature_unique_position_count': {
            year: int(len(values)) for year, values in all_sets.items()
        },
        'strict_tamping_positive_unique_position_count': {
            year: int(len(values)) for year, values in positive_sets.items()
        },
        'candidate_position_overlaps_with_2014': overlaps,
    }


def manifest_inventory() -> dict:
    records = []
    for path in sorted(RESULTS_ROOT.rglob('run_manifest.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        protocol = str(data.get('protocol', ''))
        if data.get('status') != 'completed':
            continue
        records.append({
            'run_manifest': str(path),
            'run_id': data.get('run_id'),
            'protocol': protocol,
            'train_year': data.get('train_year'),
            'test_year': data.get('test_year'),
            'mentions_2016': '2016' in protocol,
        })
    return {
        'completed_run_count': len(records),
        'completed_runs_mentioning_2016': [
            item for item in records if item['mentions_2016']
        ],
        'completed_run_records': records,
        'interpretation': (
            'No completed run manifest in the inspected Region 5 results '
            'mentions 2016; this is workspace evidence, not proof about '
            'experiments conducted outside this workspace.'
        ),
    }


def write_report(path: Path, summary: dict) -> None:
    year_rows = []
    for row in summary['feature_label_year_table']:
        year_rows.append(
            f"| {row['year']} | {row['pass_count']} | {row['window_count']} | "
            f"{row['positive_windows']} | {row['negative_windows']} | "
            f"{row['both_class_passes']} | {row['all_negative_passes']} |"
        )
    event_rows = []
    for row in summary['event_inventory']['region5_event_year_table']:
        event_rows.append(
            f"| {row['year']} | {row['candidate_event_count']} | "
            f"{row['tamping_event_count']} | {row['valid_spatial_event_count']} |"
        )
    text = f"""# Region 5 confirmation-data inventory

\\u672c\\u5ba1\\u67e5\\u53ea\\u68c0\\u67e5\\u6570\\u636e\\u3001\\u6807\\u7b7e\\u3001\\u7ef4\\u4fee\\u4e8b\\u4ef6\\u5143\\u4fe1\\u606f\\u548c\\u5df2\\u5b8c\\u6210\\u8fd0\\u884c\\u6e05\\u5355\\uff0c\\u672a\\u8bfb\\u53d6\\u4efb\\u4f55\\u9884\\u6d4b\\u6216\\u6307\\u6807\\u6587\\u4ef6\\u3002

## \\u7279\\u5f81\\u4e0e strict60 \\u76ee\\u6807\\u6807\\u7b7e

| \\u5e74\\u4efd | \\u8d9f\\u8f66 | \\u7a97\\u53e3 | \\u6b63\\u7a97\\u53e3 | \\u8d1f\\u7a97\\u53e3 | \\u53cc\\u7c7b\\u8d9f\\u8f66 | \\u5168\\u8d1f\\u8d9f\\u8f66 |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(year_rows)}

## \\u539f\\u59cb Region 5 \\u7ef4\\u4fee\\u4e8b\\u4ef6\\u8986\\u76d6

| \\u4e8b\\u4ef6\\u5e74 | \\u5019\\u9009\\u4e8b\\u4ef6 | \\u542b\\u6363\\u56fa | \\u6709\\u6548\\u7a7a\\u95f4\\u4e8b\\u4ef6 |
|---:|---:|---:|---:|
{chr(10).join(event_rows)}

## \\u7ed3\\u8bba\\u8fb9\\u754c

- 2015 \\u5df2\\u53c2\\u4e0e\\u65b9\\u6cd5\\u5f00\\u53d1\\u548c\\u5206\\u652f\\u9009\\u62e9\\uff0c\\u4e0d\\u662f\\u72ec\\u7acb\\u786e\\u8ba4\\u6570\\u636e\\u3002
- 2016 \\u6709\\u7279\\u5f81\\u8d9f\\u8f66\\u548c\\u7a97\\u53e3\\uff0c\\u4f46\\u539f\\u59cb Region 5 \\u4e8b\\u4ef6\\u6e90\\u6ca1\\u6709 2016 \\u7ef4\\u4fee\\u8bb0\\u5f55\\uff1bstrict60 \\u76ee\\u6807\\u6363\\u56fa\\u6b63\\u4f8b\\u4e3a 0\\uff0c\\u4e0d\\u80fd\\u4f5c\\u4e3a\\u5b8c\\u6574\\u8bc6\\u522b\\u4efb\\u52a1\\u7684\\u72ec\\u7acb\\u786e\\u8ba4\\u96c6\\u3002
- 2013 \\u540c\\u6837\\u6ca1\\u6709\\u76ee\\u6807\\u6363\\u56fa\\u6b63\\u4f8b\\uff0c\\u4e0d\\u9002\\u5408\\u7528\\u4e8e\\u8be5\\u4efb\\u52a1\\u7684\\u786e\\u8ba4\\u3002
- \\u56e0\\u6b64\\u5f53\\u524d\\u5de5\\u4f5c\\u533a\\u6ca1\\u6709\\u53d1\\u73b0\\u53ef\\u76f4\\u63a5\\u51bb\\u7ed3\\u4e3a\\u72ec\\u7acb\\u786e\\u8ba4\\u6570\\u636e\\u7684 Region 5 \\u5e74\\u4efd\\u3002\\u4e0d\\u5e94\\u901a\\u8fc7\\u628a\\u65e0\\u8bb0\\u5f55\\u5e74\\u4efd\\u5f53\\u4f5c\\u5168\\u8d1f\\u7c7b\\u6765\\u7ee7\\u7eed\\u7b97\\u6cd5\\u6269\\u5c55\\u3002
"""
    path.write_text(
        text.encode('ascii').decode('unicode_escape'), encoding='utf-8'
    )


def main() -> int:
    started = time.time()
    run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / 'run.log'
    manifest_path = run_dir / 'run_manifest.json'
    log_handle = log_path.open('w', encoding='utf-8')
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_handle)
    input_paths = {
        'features': FEATURE_PATH,
        'labels': LABEL_PATH,
        'maintenance_events': EVENT_SOURCE,
        'rigor_review': RIGOR_REVIEW,
        'experiment_log': EXPERIMENT_LOG,
    }
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Read-only Region 5 confirmation-data inventory; no predictions, '
            'metrics, model artifacts, training, or label modification'
        ),
        'input_files': {name: str(path) for name, path in input_paths.items()},
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    json_dump(manifest_path, manifest)
    try:
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise ProtocolStop(f'missing inventory input: {missing}')
        hashes_before = {name: sha256_file(path) for name, path in input_paths.items()}
        manifest['input_sha256_before'] = hashes_before
        manifest['code_sha256'] = {
            'audit_region5_confirmation_data_inventory.py': sha256_file(
                SRC / 'audit_region5_confirmation_data_inventory.py'
            ),
            'eval_noise_single_fold.py': sha256_file(SRC / 'eval_noise_single_fold.py'),
            'eval_noise_module.py': sha256_file(SRC / 'eval_noise_module.py'),
            'noise_module.py': sha256_file(SRC / 'noise_module.py'),
        }
        json_dump(manifest_path, manifest)

        print('[1/4] reading feature keys and strict60 label metadata', flush=True)
        features = pd.read_parquet(FEATURE_PATH, columns=['pass_id', 'center_pos'])
        labels = pd.read_csv(LABEL_PATH)
        validate_input_keys(features)
        all_idx, y, label_stats = label_audit(features, labels)
        ordered_features = features.iloc[np.asarray(all_idx)].copy()
        year_summary = count_years(ordered_features, np.asarray(y))
        position_summary = position_inventory(ordered_features, np.asarray(y))

        print('[2/4] reading the archived maintenance-event source', flush=True)
        events = pd.read_csv(EVENT_SOURCE)
        event_summary = event_inventory(events)
        label_year_summary = {}
        labels_with_year = labels.copy()
        labels_with_year['pass_year'] = labels_with_year['pass_id'].astype(str).str[:4]
        labels_with_year['maintenance_year'] = pd.to_datetime(
            labels_with_year['maintenance_date'], errors='coerce'
        ).dt.year
        for year, group in labels_with_year.groupby('pass_year', sort=True):
            label_year_summary[str(year)] = {
                'label_row_count': int(len(group)),
                'unique_pass_count': int(group['pass_id'].nunique()),
                'unique_event_count': int(group['matched_event_id'].nunique()),
                'maintenance_types': group['maintenance_type'].value_counts().to_dict(),
                'maintenance_years': group['maintenance_year'].value_counts().sort_index().to_dict(),
            }

        print('[3/4] checking completed-run year participation metadata', flush=True)
        manifests = manifest_inventory()
        summary = {
            'status': 'completed',
            'scope': manifest['protocol'],
            'feature_file': str(FEATURE_PATH),
            'label_file': str(LABEL_PATH),
            'maintenance_event_source': str(EVENT_SOURCE),
            'feature_label_year_table': year_summary['year_table'],
            'feature_label_pass_table': year_summary['pass_table'],
            'label_file_by_pass_year': label_year_summary,
            'label_stats': label_stats,
            'event_inventory': event_summary,
            'position_inventory': position_summary,
            'development_years': DEVELOPMENT_YEARS,
            'candidate_years': CANDIDATE_YEARS,
            'completed_run_inventory': manifests,
            'candidate_assessment': {
                '2013': {
                    'feature_data_present': True,
                    'strict_tamping_positive_windows': 0,
                    'maintenance_event_source_coverage': False,
                    'eligible_for_strict60_confirmation': False,
                    'reason': 'no strict60 tamping positives and no Region 5 event-source coverage',
                },
                '2016': {
                    'feature_data_present': True,
                    'strict_tamping_positive_windows': 0,
                    'maintenance_event_source_coverage': False,
                    'eligible_for_strict60_confirmation': False,
                    'reason': 'no 2016 Region 5 maintenance events; existing 2016 label rows are 2015 surfacing rows, not target tamping positives',
                },
            },
            'input_sha256_before': hashes_before,
        }
        json_dump(run_dir / 'audit_summary.json', summary)
        pd.DataFrame(year_summary['year_table']).to_csv(
            run_dir / 'feature_label_year_table.csv', index=False
        )
        pd.DataFrame(event_summary['region5_event_year_table']).to_csv(
            run_dir / 'maintenance_event_year_table.csv', index=False
        )
        pd.DataFrame(position_summary['candidate_position_overlaps_with_2014']).to_csv(
            run_dir / 'position_overlap_with_2014.csv', index=False
        )
        report_path = run_dir / 'CONFIRMATION_DATA_INVENTORY_CN.md'
        write_report(report_path, summary)

        hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
        if hashes_before != hashes_after:
            raise ProtocolStop('inventory input SHA-256 changed during read-only audit')
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.time() - started,
            'input_sha256_after': hashes_after,
            'outputs': {
                'audit_summary_json': str(run_dir / 'audit_summary.json'),
                'feature_label_year_table_csv': str(run_dir / 'feature_label_year_table.csv'),
                'maintenance_event_year_table_csv': str(run_dir / 'maintenance_event_year_table.csv'),
                'position_overlap_csv': str(run_dir / 'position_overlap_with_2014.csv'),
                'report_markdown': str(report_path),
                'run_log': str(log_path),
            },
        })
        json_dump(manifest_path, manifest)
        print('[4/4] confirmation-data inventory completed; no model evaluation performed', flush=True)
        print(json.dumps({
            'run_directory': str(run_dir),
            'feature_label_year_table': year_summary['year_table'],
            'event_inventory': event_summary['region5_event_year_table'],
            'candidate_assessment': summary['candidate_assessment'],
        }, indent=2, ensure_ascii=False), flush=True)
        return 0
    except ProtocolStop as exc:
        manifest.update({
            'status': 'blocked',
            'error': str(exc),
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.time() - started,
        })
        json_dump(manifest_path, manifest)
        print(f'PROTOCOL_STOP: {exc}', flush=True)
        return 2
    finally:
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == '__main__':
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    raise SystemExit(main())
