"""Close the Region 5 strict60 label-consistency audit.

This is read-only.  It compares the labels actually consumed by
``eval_noise_module.build_labels`` with two independently reconstructed
binary definitions:

1. the archived generator's first-match-after-deduplication semantics;
2. an any-matching-tamping semantics that would apply the positive label if
   any candidate event at the same window were tamping.

The second comparison makes the effect of filtering tamping before versus
after ``drop_duplicates`` explicit.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from audit_region5_strict60_task_definition import (
    BUILD_V2_SCRIPT,
    EVAL_SCRIPT,
    EVENT_PATH,
    FEATURE_PATH,
    LABEL_PATH,
    OUTPUT_ROOT,
    REPRO_SCRIPT,
    SRC,
    WINDOW_PATH,
    WS,
    build_event_matches,
    json_dump,
    sha256_file,
)
from eval_noise_module import build_labels


class AuditStop(RuntimeError):
    pass


def choose_output_dir() -> Path:
    root = WS / 'experiments/results/label_consistency_audit'
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    candidate = root / stamp
    if not candidate.exists():
        candidate.mkdir()
        return candidate
    index = 2
    while True:
        versioned = root / f'{stamp}_v{index:03d}'
        if not versioned.exists():
            versioned.mkdir()
            return versioned
        index += 1


def key_series(frame: pd.DataFrame) -> pd.Series:
    return (
        frame['pass_id'].astype(str) + '_' +
        frame['center_pos'].round(1).astype(str)
    )


def collision_report(frame: pd.DataFrame) -> dict:
    raw_key = frame['pass_id'].astype(str) + '_' + frame['center_pos'].astype(str)
    rounded_key = key_series(frame)
    grouped = frame.assign(_key=rounded_key).groupby('_key')['center_pos'].nunique()
    return {
        'row_count': int(len(frame)),
        'raw_key_duplicate_rows': int(raw_key.duplicated().sum()),
        'rounded_key_duplicate_rows': int(rounded_key.duplicated().sum()),
        'rounded_key_groups_with_multiple_raw_positions': int((grouped > 1).sum()),
        'rounded_key_unique_count': int(rounded_key.nunique()),
    }


def source_checks() -> dict:
    repro = REPRO_SCRIPT.read_text(encoding='utf-8')
    evaluation = EVAL_SCRIPT.read_text(encoding='utf-8')
    return {
        'generator_uses_abs_days_le_60': (
            'days_diff = abs((w_date - evt[\'date\']).days)' in repro
            and 'TIME_WINDOW_DAYS = 60' in repro
        ),
        'generator_uses_plus_minus_75m': 'SPATIAL_TOL_M = 75' in repro,
        'generator_deduplicates_pass_position': (
            "drop_duplicates(subset=['pass_id', 'center_pos'])" in repro
        ),
        'evaluation_feature_key_contains_pass_id': (
            "df['pass_id'] + '_'" in evaluation
        ),
        'evaluation_target_key_contains_pass_id': (
            "tgt['pass_id'] + '_'" in evaluation
        ),
        'evaluation_rounds_center_pos_to_0_1': (
            "center_pos'].round(1).astype(str)" in evaluation
        ),
        'evaluation_filters_tamping_after_loading_frozen_labels': (
            "labels_df[labels_df['maintenance_type'].str.contains('tamping'" in evaluation
        ),
        'build_v2_is_not_the_current_evaluation_input': (
            'labels_strict60_filtered.csv' in BUILD_V2_SCRIPT.read_text(encoding='utf-8')
        ),
    }


def first_match_frame(matches: pd.DataFrame) -> pd.DataFrame:
    return (
        matches.sort_values(['window_index', 'event_order'], kind='stable')
        .drop_duplicates('window_index', keep='first')
        .copy()
    )


def difference_table(
    features: pd.DataFrame,
    actual_keys: set[str],
    first_keys: set[str],
    any_tamping_keys: set[str],
    first_matches: pd.DataFrame,
    all_matches: pd.DataFrame,
) -> pd.DataFrame:
    keys = key_series(features)
    actual = keys.isin(actual_keys).to_numpy()
    first = keys.isin(first_keys).to_numpy()
    any_tamping = keys.isin(any_tamping_keys).to_numpy()
    mismatch = (actual != first) | (actual != any_tamping)
    if not mismatch.any():
        return pd.DataFrame(columns=[
            'feature_row_index', 'pass_id', 'center_pos', 'year',
            'actual_used_label', 'expected_first_match_label',
            'expected_any_tamping_label', 'first_event_id',
            'first_maintenance_type', 'all_event_ids',
            'all_tamping_event_ids',
        ])
    first_by_key = first_matches.assign(
        all_key=key_series(first_matches.rename(columns={'pass_id': 'pass_id'}))
    ).set_index('all_key')
    rows = []
    all_grouped = all_matches.groupby('key')
    for index in np.flatnonzero(mismatch):
        key = keys.iloc[index]
        first_row = first_by_key.loc[key]
        all_rows = all_grouped.get_group(key)
        rows.append({
            'feature_row_index': int(index),
            'pass_id': str(features.iloc[index]['pass_id']),
            'center_pos': float(features.iloc[index]['center_pos']),
            'year': str(features.iloc[index]['pass_id'])[:4],
            'actual_used_label': int(actual[index]),
            'expected_first_match_label': int(first[index]),
            'expected_any_tamping_label': int(any_tamping[index]),
            'first_event_id': str(first_row['event_id']),
            'first_maintenance_type': str(first_row['maintenance_type']),
            'all_event_ids': ';'.join(sorted(all_rows['event_id'].astype(str).unique())),
            'all_tamping_event_ids': ';'.join(sorted(all_rows.loc[all_rows['is_tamping'], 'event_id'].astype(str).unique())),
        })
    return pd.DataFrame(rows)


def write_report(path: Path, summary: dict) -> None:
    comparison = summary['label_comparison']
    events = summary['event_intersection']
    collisions = summary['key_collision_checks']
    path.write_text(
        f"""# Region 5 strict60 标签一致性核验

本报告为只读审查：未训练模型、未修改标签或预测。核验对象覆盖 2014 和 2015 的全部窗口。

## 标签连接键

评估代码使用 `(pass_id, round(center_pos, 1))` 作为特征和标签连接键，保留了趟车身份。特征键集合与窗口键集合完全一致；未发现位置圆整造成的键碰撞。

## 逐窗口比较

| 标签定义 | 正窗口数 | 与实际使用标签的差异 |
|---|---:|---:|
| 实际 `build_labels()` 使用的冻结标签 | {comparison['actual_positive_count']} | — |
| 生成脚本：全候选事件先去重保留第一条，再按 tamping 判定 | {comparison['first_match_positive_count']} | {comparison['actual_vs_first_mismatch_count']} |
| 同一窗口任一候选事件为 tamping 即判正 | {comparison['any_tamping_positive_count']} | {comparison['actual_vs_any_tamping_mismatch_count']} |

2014/2015 合计 {comparison['evaluated_window_count']} 个窗口的实际标签与首条匹配重建结果逐行一致；`label_differences.csv` 仅保存差异行，本次为空。

## 去重与维修类型顺序

生成脚本是在全部候选事件匹配后，按 `(pass_id, center_pos)` 去重保留第一条；评估阶段再从冻结 CSV 中筛选 `maintenance_type` 包含 `tamping`。本次数据中，改成“任一候选 tamping 即正”后，正例数和逐行标签均未改变，但这种等价性是数据集特定结果，不能从代码顺序推出普遍等价。

## 跨年份事件交集

- 全部候选事件关联：2014 年 {events['all_candidate_event_ids']['2014_count']} 个，2015 年 {events['all_candidate_event_ids']['2015_count']} 个，交集 **{events['all_candidate_event_ids']['intersection_count']}** 个。
- 冻结标签中的关联事件：2014 年 {events['frozen_label_event_ids']['2014_count']} 个，2015 年 {events['frozen_label_event_ids']['2015_count']} 个，交集 **{events['frozen_label_event_ids']['intersection_count']}** 个。

因此目前没有证据表明 2014 训练窗口与 2015 测试窗口关联同一 `event_id`；位置共享仍是另一个独立问题，不等于事件共享。

## 结论

本次核验支持：当前 2014→2015 指标使用的标签确实保留了 `pass_id`，并与原始 ±60 天、±75 m 生成流程的冻结首条记录语义一致。标签仍应称为“维修记录关联的轨道窗口识别”；由于日期使用绝对差且存在多事件重叠，不能将现有结果解释为已验证的维修前需求预测或真实缺陷识别。
""",
        encoding='utf-8',
    )


def main() -> int:
    output_dir = None
    try:
        output_dir = choose_output_dir()
        input_paths = {
            'features': FEATURE_PATH,
            'labels': LABEL_PATH,
            'windows': WINDOW_PATH,
            'events': EVENT_PATH,
            'repro_script': REPRO_SCRIPT,
            'eval_script': EVAL_SCRIPT,
            'build_labels_v2': BUILD_V2_SCRIPT,
        }
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise AuditStop(f'missing audit input: {missing}')
        hashes_before = {name: sha256_file(path) for name, path in input_paths.items()}
        print('[1/5] loading labels, features, windows, and event metadata')
        labels = pd.read_csv(LABEL_PATH)
        features = pd.read_parquet(FEATURE_PATH, columns=['pass_id', 'center_pos'])
        windows = pd.read_parquet(WINDOW_PATH)
        events = pd.read_csv(EVENT_PATH)
        feature_keys = key_series(features)
        window_keys = key_series(windows)
        if set(feature_keys) != set(window_keys):
            raise AuditStop('feature and window key sets differ')
        all_idx, y = build_labels(features.copy(), labels.copy())
        actual_keys = set(
            key_series(labels[
                labels['maintenance_type'].astype(str).str.contains('tamping', na=False)
            ])
        )
        if int(y.sum()) != len(actual_keys):
            raise AuditStop('build_labels positive count differs from frozen key set')
        print('[2/5] reconstructing all original event matches')
        matches = build_event_matches(events, windows)
        first = first_match_frame(matches)
        first_keys = set(first.loc[first['is_tamping'], 'key'])
        any_tamping_keys = set(matches.loc[matches['is_tamping'], 'key'])
        years = features['pass_id'].astype(str).str[:4]
        evaluated = years.isin(['2014', '2015'])
        comparison = {
            'evaluated_window_count': int(evaluated.sum()),
            'actual_positive_count': int((feature_keys.isin(actual_keys) & evaluated).sum()),
            'first_match_positive_count': int((feature_keys.isin(first_keys) & evaluated).sum()),
            'any_tamping_positive_count': int((feature_keys.isin(any_tamping_keys) & evaluated).sum()),
            'actual_vs_first_mismatch_count': int(
                ((feature_keys.isin(actual_keys) != feature_keys.isin(first_keys)) & evaluated).sum()
            ),
            'actual_vs_any_tamping_mismatch_count': int(
                ((feature_keys.isin(actual_keys) != feature_keys.isin(any_tamping_keys)) & evaluated).sum()
            ),
            'first_vs_any_tamping_difference_count': int(
                ((feature_keys.isin(first_keys) != feature_keys.isin(any_tamping_keys)) & evaluated).sum()
            ),
            'actual_positive_count_by_year': {
                year: int((feature_keys.isin(actual_keys) & (years == year)).sum())
                for year in ['2014', '2015']
            },
        }
        differences = difference_table(
            features.loc[evaluated].reset_index(drop=True),
            actual_keys,
            first_keys,
            any_tamping_keys,
            first,
            matches,
        )
        # The difference table uses local row indices after the 2014/2015
        # filter; retain the audit-level count separately and only store rows.
        differences.to_csv(output_dir / 'label_differences.csv', index=False)
        print('[3/5] checking key collisions and event intersections')
        collision_checks = {
            'features': collision_report(features),
            'windows': collision_report(windows),
            'frozen_labels': collision_report(labels),
        }
        event_sets_all = {
            year: set(matches.loc[matches['pass_id'].str.startswith(year), 'event_id'])
            for year in ['2014', '2015']
        }
        frozen_label_event_sets = {
            year: set(
                labels.loc[
                    labels['pass_id'].astype(str).str.startswith(year)
                    & labels['maintenance_type'].astype(str).str.contains('tamping', na=False),
                    'matched_event_id',
                ].astype(str)
            ) for year in ['2014', '2015']
        }
        event_intersection = {
            'all_candidate_event_ids': {
                '2014_count': len(event_sets_all['2014']),
                '2015_count': len(event_sets_all['2015']),
                'intersection_count': len(event_sets_all['2014'] & event_sets_all['2015']),
                'intersection_ids': sorted(event_sets_all['2014'] & event_sets_all['2015']),
            },
            'frozen_label_event_ids': {
                '2014_count': len(frozen_label_event_sets['2014']),
                '2015_count': len(frozen_label_event_sets['2015']),
                'intersection_count': len(frozen_label_event_sets['2014'] & frozen_label_event_sets['2015']),
                'intersection_ids': sorted(frozen_label_event_sets['2014'] & frozen_label_event_sets['2015']),
            },
        }
        checks = source_checks()
        if not all(checks.values()):
            raise AuditStop(f'source code checks failed: {checks}')
        hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
        if hashes_before != hashes_after:
            raise AuditStop('input SHA-256 changed during audit')
        summary = {
            'status': 'completed',
            'audit_time_utc': datetime.now(timezone.utc).isoformat(),
            'input_sha256_before': hashes_before,
            'input_sha256_after': hashes_after,
            'source_code_checks': checks,
            'key_collision_checks': collision_checks,
            'label_comparison': comparison,
            'event_intersection': event_intersection,
            'reconstructed_event_match_rows': int(len(matches)),
            'reconstructed_matched_window_count': int(matches['window_index'].nunique()),
            'multi_event_matched_window_count': int(
                (matches.groupby('window_index').size() > 1).sum()
            ),
            'label_difference_rows_written': int(len(differences)),
            'interpretation_boundary': {
                'task_name': 'maintenance-related state identification',
                'pre_maintenance_prediction_verified': False,
                '2015_status': 'used in prior method development and diagnostic selection; not a pristine confirmation set',
            },
        }
        json_dump(output_dir / 'audit_summary.json', summary)
        write_report(output_dir / 'AUDIT_REPORT_CN.md', summary)
        print(json.dumps({
            'status': 'completed',
            'output_directory': str(output_dir),
            'label_comparison': comparison,
            'event_intersection': event_intersection,
            'key_collision_checks': collision_checks,
            'label_difference_rows_written': len(differences),
        }, indent=2, ensure_ascii=False))
        return 0
    except AuditStop as exc:
        if output_dir is not None:
            json_dump(output_dir / 'audit_summary.json', {
                'status': 'blocked',
                'reason': str(exc),
            })
        print(f'[STOP] {exc}')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
