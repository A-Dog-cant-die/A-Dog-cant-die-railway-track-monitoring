"""Audit AP aggregation for the existing Region 5 2014->2015 predictions.

Read-only with respect to the experiment inputs: this script never retrains,
changes labels, changes probabilities, filters to a preferred result, or
performs significance testing.  It recomputes all groups and AP values from
``test_window_predictions.csv``; ``per_pass_metrics.csv`` is used only as a
cross-check.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


SRC = Path(__file__).resolve().parent
WS = SRC.parent
RUN_DIR = (
    WS / 'experiments/results/e8_region5_cross_year/run_20260912_110320'
)
EXPECTED_ROWS = 47613
EXPECTED_PASSES = 221
EXPECTED_BOTH_CLASS_PASSES = 154
EXPECTED_A_AP = {
    'raw': 0.4942599192094487,
    'normalized': 0.462989573738669,
}
EXPECTED_C_AP = {
    'raw': 0.5675302984621079,
    'normalized': 0.6811319087415221,
}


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


def choose_output_dir() -> Path:
    base = RUN_DIR / 'audit_ap_aggregation'
    if not base.exists():
        base.mkdir(parents=True)
        return base
    index = 2
    while True:
        candidate = RUN_DIR / f'audit_ap_aggregation_v{index:03d}'
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
        index += 1


def metric_pair(frame: pd.DataFrame) -> dict:
    return {
        'raw': float(
            average_precision_score(frame['label'], frame['raw_probability'])
        ),
        'normalized': float(
            average_precision_score(
                frame['label'], frame['normalized_probability']
            )
        ),
    }


def compare_expected(actual: dict, expected: dict) -> dict:
    result = {}
    for branch in ['raw', 'normalized']:
        difference = actual[branch] - expected[branch]
        result[branch] = {
            'actual': actual[branch],
            'expected': expected[branch],
            'difference': difference,
            'match_rtol_0_atol_1e-12': bool(
                np.isclose(
                    actual[branch], expected[branch], rtol=0.0, atol=1e-12
                )
            ),
        }
    return result


def sign_text(value: float) -> str:
    if value > 0:
        return '正向（归一化 AP 高于 Raw）'
    if value < 0:
        return '负向（归一化 AP 低于 Raw）'
    return '持平'


def json_records(frame: pd.DataFrame) -> list[dict]:
    """Convert tabular records while representing empty-group NaN as null."""
    return json.loads(frame.to_json(orient='records'))


def composition_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name, mask in [
        ('both_class', predictions['pass_class'] == 'both_class'),
        ('all_positive', predictions['pass_class'] == 'all_positive'),
        ('all_negative', predictions['pass_class'] == 'all_negative'),
    ]:
        frame = predictions.loc[mask]
        rows.append({
            'pass_group': group_name,
            'pass_count': int(frame['pass_id'].nunique()),
            'window_count': int(len(frame)),
            'positive_windows': int(frame['label'].sum()),
            'negative_windows': int((frame['label'] == 0).sum()),
            'positive_rate': float(frame['label'].mean()) if len(frame) else None,
        })
    return pd.DataFrame(rows)


def aggregation_table(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    all_frame = predictions
    both_frame = predictions[predictions['pass_class'] == 'both_class'].copy()
    a_metrics = metric_pair(all_frame)
    b_metrics = metric_pair(both_frame)

    per_pass = []
    for pass_id, frame in both_frame.groupby('pass_id', sort=True):
        metrics = metric_pair(frame)
        per_pass.append(metrics)
    if len(per_pass) != EXPECTED_BOTH_CLASS_PASSES:
        raise AuditStop(
            f'B/C double-class pass count changed during aggregation: {len(per_pass)}'
        )
    c_metrics = {
        'raw': float(np.mean([row['raw'] for row in per_pass])),
        'normalized': float(np.mean([row['normalized'] for row in per_pass])),
    }

    rows = []
    for key, label, frame, metrics, method in [
        ('A', '全部221趟·全部窗口合并', all_frame, a_metrics, 'pooled_window_AP'),
        ('B', '双类154趟·全部窗口合并', both_frame, b_metrics, 'pooled_window_AP'),
        ('C', '双类154趟·逐趟AP等权均值', both_frame, c_metrics, 'mean_of_per_pass_AP'),
    ]:
        rows.append({
            'aggregation': key,
            'description_cn': label,
            'aggregation_method': method,
            'pass_count': int(frame['pass_id'].nunique()),
            'window_count': int(len(frame)),
            'positive_windows': int(frame['label'].sum()),
            'negative_windows': int((frame['label'] == 0).sum()),
            'positive_rate': float(frame['label'].mean()),
            'raw_ap': metrics['raw'],
            'normalized_ap': metrics['normalized'],
            'delta_normalized_minus_raw': metrics['normalized'] - metrics['raw'],
            'direction': sign_text(metrics['normalized'] - metrics['raw']),
        })
    return pd.DataFrame(rows), {
        'A': a_metrics,
        'B': b_metrics,
        'C': c_metrics,
        'per_pass_count_for_C': len(per_pass),
    }


def cross_check_per_pass_file(
    predictions: pd.DataFrame, per_pass_path: Path
) -> dict:
    supplied = pd.read_csv(per_pass_path)
    expected_ids = set(predictions['pass_id'].astype(str).unique())
    supplied_ids = set(supplied['pass_id'].astype(str))
    result = {
        'rows': int(len(supplied)),
        'pass_set_match': supplied_ids == expected_ids,
        'both_class_metric_rows_match': True,
        'max_abs_difference': 0.0,
    }
    if supplied_ids != expected_ids:
        result['both_class_metric_rows_match'] = False
        return result

    for pass_id, frame in predictions.groupby('pass_id', sort=True):
        labels = frame['label'].to_numpy()
        supplied_row = supplied[supplied['pass_id'].astype(str) == str(pass_id)]
        if len(supplied_row) != 1:
            result['both_class_metric_rows_match'] = False
            continue
        supplied_row = supplied_row.iloc[0]
        if np.unique(labels).size != 2:
            continue
        recomputed = metric_pair(frame)
        for field, value in [
            ('raw_ap', recomputed['raw']),
            ('normalized_ap', recomputed['normalized']),
        ]:
            difference = abs(float(supplied_row[field]) - value)
            result['max_abs_difference'] = max(
                result['max_abs_difference'], difference
            )
            if not np.isclose(
                float(supplied_row[field]), value, rtol=0.0, atol=1e-12
            ):
                result['both_class_metric_rows_match'] = False
    return result


def write_report(
    path: Path,
    manifest: dict,
    comparison: pd.DataFrame,
    composition: pd.DataFrame,
    verification: dict,
) -> None:
    rows = comparison.set_index('aggregation')
    a = rows.loc['A']
    b = rows.loc['B']
    c = rows.loc['C']
    report = f"""# 2014→2015 AP 汇总口径审计

本审计只读取已有预测 CSV，未训练模型、未修改标签或预测、未进行显著性检验。

## A/B/C 对照

| 口径 | 纳入趟车 | 窗口数 | 正例/负例 | 正例比例 | Raw AP | Normalized AP | 差值（Normalized−Raw） |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 全部趟车合并 | {int(a['pass_count'])} | {int(a['window_count'])} | {int(a['positive_windows'])}/{int(a['negative_windows'])} | {a['positive_rate']:.12f} | {a['raw_ap']:.15f} | {a['normalized_ap']:.15f} | {a['delta_normalized_minus_raw']:+.15f} |
| B 双类趟车合并 | {int(b['pass_count'])} | {int(b['window_count'])} | {int(b['positive_windows'])}/{int(b['negative_windows'])} | {b['positive_rate']:.12f} | {b['raw_ap']:.15f} | {b['normalized_ap']:.15f} | {b['delta_normalized_minus_raw']:+.15f} |
| C 双类趟车逐趟等权 | {int(c['pass_count'])} | {int(c['window_count'])} | {int(c['positive_windows'])}/{int(c['negative_windows'])} | {c['positive_rate']:.12f} | {c['raw_ap']:.15f} | {c['normalized_ap']:.15f} | {c['delta_normalized_minus_raw']:+.15f} |

## 结论边界

1. A 的归一化收益方向为：**{a['direction']}**。
2. B 的归一化收益方向为：**{b['direction']}**。A→B 同时移除了 67 个单一类别趟车，因此这是样本范围变化，不是单纯汇总方式变化。
3. B 与 C 使用相同的 {int(b['pass_count'])} 趟和 {int(b['window_count'])} 个窗口。B 的方向为 **{b['direction']}**，C 的方向为 **{c['direction']}**；B→C 只改变合并排序与逐趟等权平均的汇总方式。
4. 因此，本次数据中样本范围变化对方向的影响，以及同一样本范围下汇总方式对方向的影响，分别由 A→B 和 B→C 描述。AP 差异不作简单可加的因果分解。
5. 全部 221 趟、47,613 个窗口的 A 仍是本次跨年份实验的主指标；B、C 仅作诊断，不能替换主指标。
6. 未据此解释为概率校准错误、环境噪音机制或其他具体原因，也未进行逐趟排名归一化、阈值调整或测试标签驱动的预测修改。

## 样本构成

{composition.to_markdown(index=False)}

## 验收

- 输入窗口、趟车、标签和概率核验：通过。
- A/C 已在 `rtol=0、atol=1e-12` 下复现已知值：通过。
- B/C 窗口集合相同：通过。
- 三组样本构成之和等于全体：通过。
- 输入文件审计前后 SHA-256 不变：通过。
- `per_pass_metrics.csv` 仅作交叉核对，最大 AP 差异：`{verification['per_pass_cross_check']['max_abs_difference']:.3e}`。
"""
    path.write_text(report, encoding='utf-8')


def main() -> int:
    output_dir = None
    try:
        output_dir = choose_output_dir()
        input_paths = {
            'test_window_predictions.csv': RUN_DIR / 'test_window_predictions.csv',
            'summary.json': RUN_DIR / 'summary.json',
            'run_manifest.json': RUN_DIR / 'run_manifest.json',
            'per_pass_metrics.csv': RUN_DIR / 'per_pass_metrics.csv',
        }
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise AuditStop(f'missing audit input: {missing}')
        hashes_before = {
            name: sha256_file(path) for name, path in input_paths.items()
        }

        predictions = pd.read_csv(input_paths['test_window_predictions.csv'])
        summary = json.loads(input_paths['summary.json'].read_text(encoding='utf-8'))
        run_manifest = json.loads(
            input_paths['run_manifest.json'].read_text(encoding='utf-8')
        )
        expected_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'normalized_probability',
        ]
        if list(predictions.columns) != expected_columns:
            raise AuditStop('prediction columns do not match the fixed protocol')
        if len(predictions) != EXPECTED_ROWS:
            raise AuditStop(f'expected {EXPECTED_ROWS} rows, found {len(predictions)}')
        if not predictions['feature_row_index'].is_unique:
            raise AuditStop('feature_row_index is not unique')
        if predictions[['pass_id', 'center_pos']].duplicated().any():
            raise AuditStop('(pass_id, center_pos) is not unique')
        if set(predictions['label'].unique()) - {0, 1}:
            raise AuditStop('labels are not restricted to {0, 1}')
        probabilities = predictions[
            ['raw_probability', 'normalized_probability']
        ].to_numpy()
        if not np.isfinite(probabilities).all():
            raise AuditStop('predictions contain non-finite values')
        if ((probabilities < 0.0) | (probabilities > 1.0)).any():
            raise AuditStop('predictions are outside [0, 1]')
        if not predictions['pass_id'].astype(str).str.startswith('2015').all():
            raise AuditStop('test predictions contain a non-2015 pass_id')
        if predictions['pass_id'].nunique() != EXPECTED_PASSES:
            raise AuditStop(
                f'expected {EXPECTED_PASSES} passes, found '
                f'{predictions["pass_id"].nunique()}'
            )

        grouped = predictions.groupby('pass_id')['label']
        pass_class = grouped.transform(
            lambda values: (
                'both_class' if values.nunique() == 2
                else 'all_positive' if int(values.iloc[0]) == 1
                else 'all_negative'
            )
        )
        predictions = predictions.copy()
        predictions['pass_class'] = pass_class.to_numpy()
        pass_counts = predictions.groupby('pass_id')['pass_class'].first()
        both_count = int((pass_counts == 'both_class').sum())
        single_count = int((pass_counts != 'both_class').sum())
        if both_count != EXPECTED_BOTH_CLASS_PASSES or single_count != 67:
            raise AuditStop(
                f'pass composition mismatch: both={both_count}, '
                f'single={single_count}; expected both=154, single=67'
            )

        composition = composition_table(predictions)
        comparison, metrics = aggregation_table(predictions)
        composition_totals = {
            'pass_count': int(composition['pass_count'].sum()),
            'window_count': int(composition['window_count'].sum()),
            'positive_windows': int(composition['positive_windows'].sum()),
            'negative_windows': int(composition['negative_windows'].sum()),
        }
        if composition_totals != {
            'pass_count': EXPECTED_PASSES,
            'window_count': EXPECTED_ROWS,
            'positive_windows': int(predictions['label'].sum()),
            'negative_windows': int((predictions['label'] == 0).sum()),
        }:
            raise AuditStop('pass-group composition does not sum to all predictions')

        expected_a_check = compare_expected(metrics['A'], EXPECTED_A_AP)
        expected_c_check = compare_expected(metrics['C'], EXPECTED_C_AP)
        if not all(
            item['match_rtol_0_atol_1e-12']
            for item in expected_a_check.values()
        ):
            raise AuditStop('A does not reproduce the known pooled AP values')
        if not all(
            item['match_rtol_0_atol_1e-12']
            for item in expected_c_check.values()
        ):
            raise AuditStop('C does not reproduce the known mean per-pass AP values')

        both = predictions[predictions['pass_class'] == 'both_class']
        if set(both['feature_row_index']) != set(
            predictions.loc[predictions['pass_class'] == 'both_class', 'feature_row_index']
        ):
            raise AuditStop('B/C window sets are not identical')

        per_pass_cross_check = cross_check_per_pass_file(
            predictions, input_paths['per_pass_metrics.csv']
        )
        if not per_pass_cross_check['pass_set_match']:
            raise AuditStop('per_pass_metrics.csv pass set mismatch')
        if not per_pass_cross_check['both_class_metric_rows_match']:
            raise AuditStop('per_pass_metrics.csv cross-check mismatch')

        hashes_after = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        if hashes_before != hashes_after:
            raise AuditStop('input SHA-256 changed during audit')

        verification = {
            'prediction_columns': True,
            'window_count': len(predictions) == EXPECTED_ROWS,
            'pass_count': predictions['pass_id'].nunique() == EXPECTED_PASSES,
            'feature_row_index_unique': True,
            'pass_center_pos_unique': True,
            'labels_binary': True,
            'probabilities_finite_and_bounded': True,
            'all_test_passes_2015': True,
            'both_class_pass_count': both_count,
            'single_class_pass_count': single_count,
            'A_known_values': expected_a_check,
            'C_known_values': expected_c_check,
            'B_C_same_window_set': True,
            'composition_sums_to_all': True,
            'per_pass_cross_check': per_pass_cross_check,
            'input_hashes_unchanged': True,
        }
        audit_summary = {
            'status': 'completed',
            'audit_started_utc': datetime.now(timezone.utc).isoformat(),
            'source_run_directory': str(RUN_DIR),
            'source_manifest_status': run_manifest.get('status'),
            'input_sha256_before': hashes_before,
            'input_sha256_after': hashes_after,
            'known_values': {
                'A': EXPECTED_A_AP,
                'C': EXPECTED_C_AP,
            },
            'verification': verification,
            'pass_group_composition': json_records(composition),
            'aggregation_results': json_records(comparison),
            'metric_details': metrics,
            'interpretation': {
                'A_vs_B': 'sample_scope_change_only',
                'B_vs_C': 'aggregation_method_change_only',
                'main_metric': 'A_all_windows_pooled_AP',
                'causal_decomposition': 'not performed',
                'significance_test': 'not performed',
            },
            'script_sha256': sha256_file(SRC / Path(__file__).name),
        }
        comparison.to_csv(
            output_dir / 'aggregation_comparison.csv', index=False,
            float_format='%.17g',
        )
        composition.to_csv(
            output_dir / 'pass_group_composition.csv', index=False,
            float_format='%.17g',
        )
        json_dump(output_dir / 'audit_summary.json', audit_summary)
        write_report(
            output_dir / 'AUDIT_REPORT_CN.md',
            run_manifest,
            comparison,
            composition,
            verification,
        )
        print(json.dumps({
            'status': 'completed',
            'output_directory': str(output_dir),
            'aggregation_comparison': json_records(comparison),
            'pass_group_composition': json_records(composition),
            'verification': verification,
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
