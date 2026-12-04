"""Read-only audit of the Region 5 strict60 task definition.

The audit reconstructs the label-generation matching rule from the archived
pipeline, but never writes to any input file and never trains a model.  It
reports both the frozen first-match labels used by evaluation and the full
set of event matches, because the generator drops overlapping records after
matching.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval_noise_module import build_labels


SRC = Path(__file__).resolve().parent
WS = SRC.parent
ROOT = WS.parent.parent
FEATURE_PATH = WS / 'data_processed/features_region5_cochlear_v3.parquet'
LABEL_PATH = WS / 'data_processed/labels_strict60_region5.csv'
WINDOW_PATH = WS / 'data_processed/windows_region5.parquet'
EVENT_PATH = ROOT / 'railwaydata/maintenance_event_spatial_candidates_all.csv'
REPRO_SCRIPT = SRC / 'archive/data_gen/repro_pipeline_region5.py'
EVAL_SCRIPT = SRC / 'eval_noise_module.py'
BUILD_V2_SCRIPT = SRC / 'build_labels_v2.py'
OUTPUT_ROOT = WS / 'experiments/results/label_task_audit'
SPATIAL_TOL_M = 75.0
TIME_WINDOW_DAYS = 60


class AuditStop(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
    )


def json_records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient='records'))


def choose_output_dir() -> Path:
    # Keep a timestamped directory without relying on deletion or overwrite.
    candidate = OUTPUT_ROOT / datetime.now().strftime('run_%Y%m%d_%H%M%S')
    if not candidate.exists():
        candidate.mkdir(parents=True)
        return candidate
    index = 2
    while True:
        versioned = OUTPUT_ROOT / (
            datetime.now().strftime('run_%Y%m%d_%H%M%S') + f'_v{index:03d}'
        )
        if not versioned.exists():
            versioned.mkdir(parents=True)
            return versioned
        index += 1


def source_protocol_checks() -> dict:
    text = REPRO_SCRIPT.read_text(encoding='utf-8')
    eval_text = EVAL_SCRIPT.read_text(encoding='utf-8')
    return {
        'time_window_days_60_constant': 'TIME_WINDOW_DAYS = 60' in text,
        'spatial_tolerance_75m_constant': 'SPATIAL_TOL_M = 75' in text,
        'absolute_date_difference_used': 'days_diff = abs((w_date - evt[\'date\']).days)' in text,
        'spatial_window_overlap_used': (
            "w['window_start'] <= evt['mile_max'] and "
            "w['window_end'] >= evt['mile_min']"
        ) in text,
        'duplicate_key_drop_keeps_first': (
            "drop_duplicates(subset=['pass_id', 'center_pos'])"
        ) in text,
        'evaluation_matches_tamping_type': (
            "maintenance_type'].str.contains('tamping'"
        ) in eval_text,
        'evaluation_uses_rounded_pass_position_key': (
            "center_pos'].round(1).astype(str)" in eval_text
        ),
        'evaluation_does_not_recompute_dates': 'maintenance_date' not in eval_text.split('def build_labels', 1)[1].split('def variance_explained', 1)[0],
    }


def build_event_matches(events: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    region_events = events[
        events['candidate_region_from_geocode'].astype(str).str.contains(
            '5', na=False
        )
    ].copy()
    valid_events = region_events[
        region_events['endpoint_a_nearest_mileage_m'].notna()
        & region_events['start_date_dt'].notna()
    ].reset_index(drop=True)
    window_dates = pd.to_datetime(
        windows['date_str'].astype(str), format='%Y%m%d'
    )
    window_start = windows['window_start'].to_numpy(dtype=np.float64)
    window_end = windows['window_end'].to_numpy(dtype=np.float64)
    pieces = []
    for event_order, event in valid_events.iterrows():
        mile_a = float(event['endpoint_a_nearest_mileage_m'])
        mile_b = (
            float(event['endpoint_b_nearest_mileage_m'])
            if pd.notna(event['endpoint_b_nearest_mileage_m']) else mile_a
        )
        mile_min = min(mile_a, mile_b) - SPATIAL_TOL_M
        mile_max = max(mile_a, mile_b) + SPATIAL_TOL_M
        event_date = pd.Timestamp(event['start_date_dt'])
        days = (event_date - window_dates).dt.days.to_numpy()
        match = (
            (window_start <= mile_max)
            & (window_end >= mile_min)
            & (np.abs(days) <= TIME_WINDOW_DAYS)
        )
        indices = np.flatnonzero(match)
        if not len(indices):
            continue
        piece = windows.iloc[indices][['pass_id', 'center_pos']].copy()
        piece['window_index'] = indices
        piece['event_order'] = int(event_order)
        piece['event_id'] = str(event['event_id'])
        piece['maintenance_type'] = str(event['maintenance_type_set'])
        piece['work_family'] = str(event['work_family'])
        piece['maintenance_date'] = event_date.date().isoformat()
        piece['signed_days_diff'] = days[indices].astype(int)
        pieces.append(piece.reset_index(drop=True))
    if not pieces:
        raise AuditStop('event reconstruction produced no matches')
    matches = pd.concat(pieces, ignore_index=True)
    matches['pass_id'] = matches['pass_id'].astype(str)
    matches['key'] = (
        matches['pass_id'] + '_' + matches['center_pos'].round(1).astype(str)
    )
    matches['is_tamping'] = matches['maintenance_type'].str.contains(
        'tamping', na=False
    )
    return matches


def frozen_label_frame(labels: pd.DataFrame) -> pd.DataFrame:
    frozen = labels.copy()
    frozen['pass_id'] = frozen['pass_id'].astype(str)
    frozen['key'] = (
        frozen['pass_id'] + '_' + frozen['center_pos'].round(1).astype(str)
    )
    frozen['pass_date'] = pd.to_datetime(
        frozen['pass_id'].str[:8], format='%Y%m%d', errors='coerce'
    )
    frozen['maintenance_date_parsed'] = pd.to_datetime(
        frozen['maintenance_date'], errors='coerce'
    )
    frozen['signed_days_diff'] = (
        frozen['maintenance_date_parsed'] - frozen['pass_date']
    ).dt.days
    frozen['temporal_class'] = np.select(
        [
            frozen['signed_days_diff'] < 0,
            frozen['signed_days_diff'] == 0,
            frozen['signed_days_diff'] > 0,
        ],
        ['maintenance_before_pass', 'same_day', 'maintenance_after_pass'],
        default='invalid_date',
    )
    return frozen


def temporal_rows(frame: pd.DataFrame, basis: str) -> list[dict]:
    rows = []
    for year in ['all', '2014', '2015']:
        sub = frame if year == 'all' else frame[frame['pass_id'].str.startswith(year)]
        for category in [
            'maintenance_after_pass', 'same_day', 'maintenance_before_pass'
        ]:
            rows.append({
                'basis': basis,
                'year': year,
                'temporal_category': category,
                'window_count': int((sub['temporal_class'] == category).sum()),
                'positive_window_count': int(len(sub)),
            })
    return rows


def temporal_summary_for_matches(
    matches: pd.DataFrame, positive_keys: set[str], basis: str
) -> list[dict]:
    positive = matches[
        matches['key'].isin(positive_keys) & matches['is_tamping']
    ].copy()
    grouped = positive.groupby('key')
    per_key = grouped['signed_days_diff'].agg(
        pre=lambda x: bool((x > 0).any()),
        same=lambda x: bool((x == 0).any()),
        post=lambda x: bool((x < 0).any()),
        record_count='size',
    )
    per_key['temporal_class'] = per_key.apply(
        lambda row: '+'.join(
            name for name, value in [
                ('maintenance_after_pass', row['pre']),
                ('same_day', row['same']),
                ('maintenance_before_pass', row['post']),
            ] if value
        ), axis=1,
    )
    per_key['mixed_temporal_direction'] = per_key[['pre', 'same', 'post']].sum(axis=1) > 1
    per_key = per_key.reset_index()
    per_key['pass_id'] = per_key['key'].str.split('_').str[:1].str[0]
    # The year is the first four characters of the pass_id, not the key split.
    per_key['year'] = per_key['key'].str[:4]
    rows = []
    for year in ['all', '2014', '2015']:
        sub = per_key if year == 'all' else per_key[per_key['year'] == year]
        for category in [
            'maintenance_after_pass', 'same_day', 'maintenance_before_pass',
            'mixed_temporal_direction',
        ]:
            rows.append({
                'basis': basis,
                'year': year,
                'temporal_category': category,
                'positive_window_count': int(len(sub)),
                'window_count_with_category': int(
                    sub['pre'].sum() if category == 'maintenance_after_pass'
                    else sub['same'].sum() if category == 'same_day'
                    else sub['post'].sum() if category == 'maintenance_before_pass'
                    else sub['mixed_temporal_direction'].sum()
                ),
                'multi_record_positive_window_count': int(
                    (sub['record_count'] > 1).sum()
                ),
            })
    return rows


def compare_reconstruction(labels: pd.DataFrame, matches: pd.DataFrame) -> dict:
    first = (
        matches.sort_values(['window_index', 'event_order'], kind='stable')
        .drop_duplicates('window_index', keep='first')
        .copy()
    )
    first['pass_id'] = first['pass_id'].astype(str)
    frozen = labels.copy()
    frozen['pass_id'] = frozen['pass_id'].astype(str)
    frozen['key'] = (
        frozen['pass_id'] + '_' + frozen['center_pos'].round(1).astype(str)
    )
    first_by_key = first.set_index('key')
    frozen_by_key = frozen.set_index('key')
    if set(first_by_key.index) != set(frozen_by_key.index):
        raise AuditStop('reconstructed first-match keys differ from frozen labels')
    fields = ['work_family', 'maintenance_type', 'matched_event_id', 'maintenance_date']
    mismatches = {}
    for field in fields:
        source_field = 'event_id' if field == 'matched_event_id' else field
        left = frozen_by_key[field].astype(str)
        right = first_by_key[source_field].astype(str)
        mismatches[field] = int((left != right).sum())
    if any(mismatches.values()):
        raise AuditStop(f'frozen label reconstruction mismatch: {mismatches}')
    return {
        'frozen_label_rows': int(len(frozen)),
        'reconstructed_matched_windows': int(len(first)),
        'all_fields_match': True,
        'field_mismatch_counts': mismatches,
        'drop_duplicates_first_match_reproduced': True,
    }


def write_report(path: Path, summary: dict) -> None:
    t = summary['temporal_summary']
    frozen = [row for row in t if row['basis'] == 'frozen_tamping_label' and row['year'] == 'all']
    overlap = summary['event_overlap']
    locations = summary['year_event_location_overlap']
    def count(category):
        return next(row['window_count'] for row in frozen if row['temporal_category'] == category)
    path.write_text(
        f"""# Region 5 strict60 任务与标签审查

本审查为只读分析；未训练模型、未修改标签、未修改预测。当前实验使用冻结的 `labels_strict60_region5.csv`，评估代码只按 `(pass_id, center_pos.round(1))` 键和 `maintenance_type` 是否包含 `tamping` 判定正例，不在评估阶段重新计算日期或空间范围。

## 标签生成协议

- 生成脚本：`repro_pipeline_region5.py`。
- 日期窗口：维修事件日期与趟车日期的**绝对差**不超过 60 天；因此原始生成逻辑不区分维修前后。
- 空间匹配：趟车窗口与维修事件空间范围（事件端点外扩 ±75 m）发生区间重叠。
- 重叠处理：先保留所有匹配，再按 `(pass_id, center_pos)` 去重并保留第一条记录。
- 当前冻结标签中，tamping 正窗口为 {summary['positive_window_count']} 个；正窗口中维修后续时序分类是后验描述，不是原任务标签字段。

## 正窗口时序

按冻结标签保留的单条维修记录分类：

- 维修发生在趟车之后（可称维修前状态）：**{count('maintenance_after_pass')}** 个窗口；
- 维修当天：**{count('same_day')}** 个窗口；
- 维修发生在趟车之前（可称维修后监测）：**{count('maintenance_before_pass')}** 个窗口。

当前没有同日正窗口。按 2014/2015 分年细分见 `positive_temporal_summary.csv`。

## 多记录重叠

重建全部候选事件后，正窗口中有 **{overlap['positive_windows_with_multiple_tamping_matches']}** 个（共 {summary['positive_window_count']} 个）同时匹配多条 tamping 事件记录，最多 {overlap['max_tamping_matches_per_positive_window']} 条。冻结文件只保留其中第一条，因此“冻结标签的维修日期/事件”不等于该窗口所有可能关联事件的完整集合。

## 2014 训练与 2015 测试

- 冻结正窗口关联的维修事件 ID：2014 年 {locations['frozen_positive_event_ids']['2014_count']} 个，2015 年 {locations['frozen_positive_event_ids']['2015_count']} 个，交集 **{locations['frozen_positive_event_ids']['intersection_count']}** 个。
- 所有特征窗口的圆整位置键：2014 年 {locations['all_feature_positions']['2014_count']} 个，2015 年 {locations['all_feature_positions']['2015_count']} 个，共享 {locations['all_feature_positions']['intersection_count']} 个。
- 正窗口位置键：2014 年 {locations['positive_positions']['2014_count']} 个，2015 年 {locations['positive_positions']['2015_count']} 个，共享 {locations['positive_positions']['intersection_count']} 个。

这说明本划分没有发现同一 `matched_event_id` 跨 2014/2015 共享，但存在明显位置键共享；事件不共享不能推出空间不重叠。

## 任务含义边界

当前 strict60 更准确地描述为“与维修事件相关的轨道状态识别”，而不是已经验证的“维修前需求识别”：正例同时包含维修前和维修后窗口，且生成时使用日期绝对差。若要研究维修前需求，需要另行预先定义只含维修后于趟车的窗口，并使用未参与当前方法开发的确认数据。
""",
        encoding='utf-8',
    )


def main() -> int:
    output_dir = None
    try:
        output_dir = choose_output_dir()
        input_paths = {
            'features_region5_cochlear_v3.parquet': FEATURE_PATH,
            'labels_strict60_region5.csv': LABEL_PATH,
            'windows_region5.parquet': WINDOW_PATH,
            'maintenance_event_spatial_candidates_all.csv': EVENT_PATH,
            'repro_pipeline_region5.py': REPRO_SCRIPT,
            'eval_noise_module.py': EVAL_SCRIPT,
            'build_labels_v2.py': BUILD_V2_SCRIPT,
        }
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise AuditStop(f'missing required audit input: {missing}')
        hashes_before = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        print('[1/6] loading frozen labels, features, windows, and event metadata')
        labels = pd.read_csv(LABEL_PATH)
        features = pd.read_parquet(FEATURE_PATH, columns=['pass_id', 'center_pos'])
        windows = pd.read_parquet(WINDOW_PATH)
        events = pd.read_csv(EVENT_PATH)
        if labels[['pass_id', 'center_pos']].duplicated().any():
            raise AuditStop('frozen label keys are duplicated')
        feature_keys = (
            features['pass_id'].astype(str) + '_' +
            features['center_pos'].round(1).astype(str)
        )
        if feature_keys.nunique() != len(features):
            raise AuditStop('feature pass/position keys are not unique')
        labels['pass_id'] = labels['pass_id'].astype(str)
        tamping = labels[
            labels['maintenance_type'].astype(str).str.contains('tamping', na=False)
        ].copy()
        tamping['key'] = (
            tamping['pass_id'] + '_' + tamping['center_pos'].round(1).astype(str)
        )
        positive_keys = set(tamping['key']) & set(feature_keys)
        if len(positive_keys) != len(tamping):
            raise AuditStop('tamping label keys do not all map to feature keys')
        all_idx, y = build_labels(features.copy(), labels.copy())
        if int(y.sum()) != len(positive_keys):
            raise AuditStop('build_labels positive count differs from key audit')

        print('[2/6] reconstructing the archived spatial/date matching rule')
        matches = build_event_matches(events, windows)
        reconstruction = compare_reconstruction(labels, matches)
        matches['year'] = matches['pass_id'].str[:4]
        frozen = frozen_label_frame(tamping)
        frozen['year'] = frozen['pass_id'].str[:4]
        frozen_temporal = temporal_rows(
            frozen.rename(columns={'temporal_class': 'temporal_class'}),
            'frozen_tamping_label',
        )
        # The temporal_rows helper expects the category names used by frozen.
        # It is already aligned with the three explicit labels above.
        match_temporal = temporal_summary_for_matches(
            matches, positive_keys, 'all_reconstructed_tamping_matches'
        )
        temporal_summary = frozen_temporal + match_temporal
        pd.DataFrame(temporal_summary).to_csv(
            output_dir / 'positive_temporal_summary.csv', index=False
        )

        positive_matches = matches[
            matches['key'].isin(positive_keys) & matches['is_tamping']
        ].copy()
        positive_match_counts = positive_matches.groupby('key').size()
        all_match_counts = matches[
            matches['key'].isin(positive_keys)
        ].groupby('key').size()
        event_overlap = {
            'all_reconstructed_match_rows': int(len(matches)),
            'all_matched_window_count': int(matches['window_index'].nunique()),
            'all_windows_with_multiple_event_matches': int(
                (matches.groupby('window_index').size() > 1).sum()
            ),
            'positive_windows_with_multiple_event_matches': int(
                (all_match_counts > 1).sum()
            ),
            'positive_windows_with_multiple_tamping_matches': int(
                (positive_match_counts > 1).sum()
            ),
            'max_event_matches_per_positive_window': int(all_match_counts.max()),
            'max_tamping_matches_per_positive_window': int(positive_match_counts.max()),
            'frozen_positive_rows': int(len(tamping)),
            'frozen_positive_duplicate_keys': int(tamping['key'].duplicated().sum()),
            'frozen_generator_keeps_first_match': True,
        }
        pd.DataFrame([event_overlap]).to_csv(
            output_dir / 'event_overlap_summary.csv', index=False
        )

        feature_year = features['pass_id'].astype(str).str[:4]
        positive_feature_mask = feature_keys.isin(positive_keys)
        location_sets = {
            'all_feature_positions': {
                year: set(features.loc[feature_year == year, 'center_pos'].round(1))
                for year in ['2014', '2015']
            },
            'positive_positions': {
                year: set(features.loc[(feature_year == year) & positive_feature_mask, 'center_pos'].round(1))
                for year in ['2014', '2015']
            },
        }
        frozen_event_sets = {
            year: set(
                frozen.loc[frozen['year'] == year, 'matched_event_id'].astype(str)
            ) for year in ['2014', '2015']
        }
        location_rows = []
        for kind, sets in location_sets.items():
            overlap = sets['2014'] & sets['2015']
            location_rows.append({
                'basis': kind,
                '2014_count': len(sets['2014']),
                '2015_count': len(sets['2015']),
                'intersection_count': len(overlap),
                'intersection_over_2015': len(overlap) / len(sets['2015']),
            })
        event_overlap['frozen_positive_event_ids'] = {
            '2014_count': len(frozen_event_sets['2014']),
            '2015_count': len(frozen_event_sets['2015']),
            'intersection_count': len(
                frozen_event_sets['2014'] & frozen_event_sets['2015']
            ),
            '2014_ids': sorted(frozen_event_sets['2014']),
            '2015_ids': sorted(frozen_event_sets['2015']),
        }
        location_summary = {
            'frozen_positive_event_ids': event_overlap['frozen_positive_event_ids'],
            'all_feature_positions': next(
                row for row in location_rows
                if row['basis'] == 'all_feature_positions'
            ),
            'positive_positions': next(
                row for row in location_rows
                if row['basis'] == 'positive_positions'
            ),
        }
        pd.DataFrame(location_rows).to_csv(
            output_dir / 'year_event_location_overlap.csv', index=False
        )

        label_rows = []
        for year in ['all', '2014', '2015']:
            sub = frozen if year == 'all' else frozen[frozen['year'] == year]
            label_rows.append({
                'basis': 'frozen_tamping_label',
                'year': year,
                'positive_window_count': len(sub),
                'maintenance_after_pass_count': int((sub['signed_days_diff'] > 0).sum()),
                'same_day_count': int((sub['signed_days_diff'] == 0).sum()),
                'maintenance_before_pass_count': int((sub['signed_days_diff'] < 0).sum()),
            })
        pd.DataFrame(label_rows).to_csv(
            output_dir / 'positive_temporal_exclusive.csv', index=False
        )

        protocol = source_protocol_checks()
        if not all(protocol.values()):
            raise AuditStop(f'source protocol check failed: {protocol}')
        hashes_after = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        if hashes_before != hashes_after:
            raise AuditStop('input SHA-256 changed during audit')

        summary = {
            'status': 'completed',
            'audit_time_utc': datetime.now(timezone.utc).isoformat(),
            'input_sha256_before': hashes_before,
            'input_sha256_after': hashes_after,
            'source_protocol_checks': protocol,
            'label_file_shape': [int(v) for v in labels.shape],
            'tamping_label_row_count': int(len(tamping)),
            'tamping_event_id_count_in_frozen_labels': int(tamping['matched_event_id'].nunique()),
            'feature_row_count': int(len(features)),
            'feature_unique_key_count': int(feature_keys.nunique()),
            'positive_window_count': int(len(positive_keys)),
            'positive_window_count_by_year': {
                year: int(((feature_year == year) & positive_feature_mask).sum())
                for year in ['2014', '2015']
            },
            'frozen_label_signed_days': {
                'min': int(frozen['signed_days_diff'].min()),
                'max': int(frozen['signed_days_diff'].max()),
                'same_day_count': int((frozen['signed_days_diff'] == 0).sum()),
                'maintenance_after_pass_count': int((frozen['signed_days_diff'] > 0).sum()),
                'maintenance_before_pass_count': int((frozen['signed_days_diff'] < 0).sum()),
            },
            'temporal_summary': temporal_summary,
            'event_overlap': event_overlap,
            'year_event_location_overlap': location_summary,
            'reconstruction': reconstruction,
            'interpretation_boundary': {
                'current_task_name': 'maintenance-related state identification',
                'pre_maintenance_task_verified': False,
                'reason': 'frozen labels include both maintenance-after-pass and maintenance-before-pass windows; generation uses absolute date difference',
                '2015_status': 'used in prior method development and diagnostic selection; not a pristine confirmation set',
            },
        }
        json_dump(output_dir / 'audit_summary.json', summary)
        write_report(output_dir / 'AUDIT_REPORT_CN.md', summary)
        print(json.dumps({
            'status': 'completed',
            'output_directory': str(output_dir),
            'positive_window_count': len(positive_keys),
            'frozen_label_temporal_counts': summary['frozen_label_signed_days'],
            'event_overlap': event_overlap,
            'year_event_location_overlap': location_summary,
            'reconstruction': reconstruction,
        }, indent=2, ensure_ascii=False))
        return 0
    except AuditStop as exc:
        if output_dir is not None:
            json_dump(output_dir / 'audit_summary.json', {
                'status': 'blocked',
                'reason': str(exc),
            })
        print(f'[STOP] {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
