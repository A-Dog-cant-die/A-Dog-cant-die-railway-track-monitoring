"""Evaluate Region 5 2014-to-2015 temporal generalization.

This is a single, directional split:

* every selected 2014 window is training data;
* every selected 2015 window is test data;
* Raw and fold-isolated noise normalization use the same rows, labels, and
  feature order;
* the normalizer is fitted only on 2014, while each 2015 pass is calibrated
  from its own unlabeled windows during one whole-test transform;
* predictions are written and then re-read from CSV before metrics are
  accepted.

This script deliberately does not run the reverse split, add seeds, search
models, or modify the fixed E8 outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_noise_single_fold import (
    FEATURE_PATH,
    LABEL_PATH,
    SRC,
    WS,
    ProtocolStop,
    branch_metrics,
    clean_features,
    fit_predict,
    git_info,
    label_audit,
    sha256_file,
    software_versions,
    validate_input_keys,
)
from noise_module import NoiseNormalizer, cochlear_cols


TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_cross_year'
CLIP_LIMIT = 1e8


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


def frame_digest(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--run-dir', type=Path, default=None,
        help='new independent output directory; it must not already exist',
    )
    return parser.parse_args()


def choose_year_split(feat_df, all_idx, y):
    pass_ids = feat_df['pass_id'].astype(str).to_numpy()[all_idx]
    years = np.asarray([value[:4] for value in pass_ids], dtype=object)
    if not np.asarray([value.isdigit() and len(value) == 4 for value in years]).all():
        raise ProtocolStop('pass_id values do not expose a four-digit year prefix')

    train_mask = years == TRAIN_YEAR
    test_mask = years == TEST_YEAR
    if not train_mask.any() or not test_mask.any():
        raise ProtocolStop('2014 or 2015 has no selected windows')

    train_idx = all_idx[train_mask]
    test_idx = all_idx[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]
    train_passes = set(pass_ids[train_mask].tolist())
    test_passes = set(pass_ids[test_mask].tolist())
    if train_passes & test_passes:
        raise ProtocolStop('2014 and 2015 pass_id sets overlap')

    # Every selected feature row must be assigned to exactly one side or to an
    # explicitly recorded excluded year; label_audit has already checked that
    # all feature rows are represented exactly once.
    excluded = years[~(train_mask | test_mask)]
    return {
        'train_idx': train_idx,
        'test_idx': test_idx,
        'y_train': y_train,
        'y_test': y_test,
        'train_passes': sorted(train_passes),
        'test_passes': sorted(test_passes),
        'selected_year_counts': {
            TRAIN_YEAR: int(train_mask.sum()),
            TEST_YEAR: int(test_mask.sum()),
        },
        'excluded_year_counts': {
            str(year): int((excluded == year).sum())
            for year in sorted(np.unique(excluded))
        },
    }


def assert_frame_unchanged(before: pd.DataFrame, after: pd.DataFrame, name: str):
    try:
        pd.testing.assert_frame_equal(before, after)
    except AssertionError as exc:
        raise ProtocolStop(f'{name} changed during transform: {exc}') from exc


def validate_saved_predictions(
    prediction_path: Path,
    expected_idx: np.ndarray,
    expected_frame: pd.DataFrame,
    expected_labels: np.ndarray,
    expected_metrics: dict,
) -> tuple[pd.DataFrame, dict]:
    saved = pd.read_csv(prediction_path)
    expected_columns = [
        'feature_row_index', 'pass_id', 'center_pos', 'label',
        'raw_probability', 'normalized_probability',
    ]
    if list(saved.columns) != expected_columns:
        raise ProtocolStop('saved prediction columns changed')
    if len(saved) != len(expected_idx):
        raise ProtocolStop('saved prediction row count changed')
    if not saved['feature_row_index'].is_unique:
        raise ProtocolStop('saved feature_row_index values are not unique')
    if not np.array_equal(saved['feature_row_index'].to_numpy(), expected_idx):
        raise ProtocolStop('saved feature_row_index order changed')
    if not np.array_equal(saved['label'].to_numpy(), expected_labels):
        raise ProtocolStop('saved labels changed')
    if not np.array_equal(
        saved['pass_id'].astype(str).to_numpy(),
        expected_frame['pass_id'].astype(str).to_numpy(),
    ):
        raise ProtocolStop('saved pass_id order changed')
    if not np.array_equal(
        saved['center_pos'].to_numpy(dtype=np.float64),
        expected_frame['center_pos'].to_numpy(dtype=np.float64),
    ):
        raise ProtocolStop('saved center_pos order changed')

    probabilities = saved[['raw_probability', 'normalized_probability']].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('saved probabilities contain non-finite values')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('saved probabilities are outside [0, 1]')

    recomputed = {
        'raw_average_precision': float(
            average_precision_score(saved['label'], saved['raw_probability'])
        ),
        'raw_roc_auc': float(
            roc_auc_score(saved['label'], saved['raw_probability'])
        ),
        'normalized_average_precision': float(
            average_precision_score(
                saved['label'], saved['normalized_probability']
            )
        ),
        'normalized_roc_auc': float(
            roc_auc_score(saved['label'], saved['normalized_probability'])
        ),
    }
    for key, value in expected_metrics.items():
        if not np.isclose(value, recomputed[key], rtol=0.0, atol=1e-12):
            raise ProtocolStop(
                f'{key} mismatch after CSV reload: '
                f'expected={value!r} recomputed={recomputed[key]!r}'
            )
    return saved, {
        'row_count': int(len(saved)),
        'positive_windows': int(saved['label'].sum()),
        'negative_windows': int((saved['label'] == 0).sum()),
        'probabilities_finite_and_bounded': True,
        'metrics_match_atol_1e-12': True,
        'recomputed': recomputed,
    }


def per_pass_table(saved: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pass_id, group in saved.groupby('pass_id', sort=True):
        y = group['label'].to_numpy(dtype=np.int8)
        both_labels = np.unique(y).size == 2
        row = {
            'pass_id': str(pass_id),
            'year': str(pass_id)[:4],
            'window_count': int(len(group)),
            'positive_windows': int(y.sum()),
            'negative_windows': int((y == 0).sum()),
            'positive_rate': float(y.mean()),
            'metric_status': 'both_labels' if both_labels else 'single_class',
            'raw_ap': None,
            'normalized_ap': None,
            'delta_ap_normalized_minus_raw': None,
            'raw_roc_auc': None,
            'normalized_roc_auc': None,
            'delta_roc_auc_normalized_minus_raw': None,
        }
        if both_labels:
            raw_ap = float(average_precision_score(y, group['raw_probability']))
            norm_ap = float(
                average_precision_score(y, group['normalized_probability'])
            )
            raw_roc = float(roc_auc_score(y, group['raw_probability']))
            norm_roc = float(roc_auc_score(y, group['normalized_probability']))
            row.update({
                'raw_ap': raw_ap,
                'normalized_ap': norm_ap,
                'delta_ap_normalized_minus_raw': norm_ap - raw_ap,
                'raw_roc_auc': raw_roc,
                'normalized_roc_auc': norm_roc,
                'delta_roc_auc_normalized_minus_raw': norm_roc - raw_roc,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(path: Path, manifest: dict, summary: dict) -> None:
    raw = summary['global_metrics']['raw']
    norm = summary['global_metrics']['normalized']
    delta = summary['global_metrics']['paired_difference_normalized_minus_raw']
    coverage = summary['location_coverage']
    lines = [
        '# Region 5 2014→2015 配对评估',
        '',
        '本报告只记录单向跨年份测试，不包含反向划分、额外种子、调参或模型搜索。',
        '',
        f"- 状态：{manifest['status']}",
        f"- 训练：2014 全部纳入窗口（{summary['train_window_count']} 个）",
        f"- 测试：2015 全部纳入窗口（{summary['test_window_count']} 个）",
        f"- 特征数：{summary['feature_count']}",
        f"- 测试趟车：{summary['test_pass_count']}",
        '',
        '| 指标 | Raw | 折内归一化 | 差值（归一化−Raw） |',
        '|---|---:|---:|---:|',
        f"| AP | {raw['average_precision']:.12f} | {norm['average_precision']:.12f} | {delta['average_precision']:+.12f} |",
        f"| ROC-AUC | {raw['roc_auc']:.12f} | {norm['roc_auc']:.12f} | {delta['roc_auc']:+.12f} |",
        '',
        f"- 测试正例比例：{summary['test_positive_rate']:.12f}",
        f"- 逐趟可计算指标：{summary['per_pass_metric_eligible_count']}；单一类别趟车：{summary['per_pass_single_class_count']}",
        f"- 2014 位置覆盖率：{coverage['train']['location_coverage']:.12f}",
        f"- 2015 位置覆盖率：{coverage['test']['location_coverage']:.12f}",
        f"- 2015 未见位置数：{coverage['test']['unseen_location_count']}",
        '',
        '解释边界：这是 2014 训练、2015 测试的跨年份结果；未核验事件与空间重叠，不能称为全新事件泛化或提前预警。',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    started = time.time()
    args = parse_args()
    run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    run_dir = args.run_dir or (OUTPUT_ROOT / run_id)
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / 'run.log'
    manifest_path = run_dir / 'run_manifest.json'
    log_handle = log_path.open('w', encoding='utf-8')
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_handle)

    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Region 5 directional temporal split: all 2014 windows train, '
            'all 2015 windows test; full negatives; Raw vs fold-isolated '
            'whole-pass unlabeled calibration'
        ),
        'train_year': TRAIN_YEAR,
        'test_year': TEST_YEAR,
        'input_files': {
            'features': str(FEATURE_PATH),
            'labels': str(LABEL_PATH),
        },
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    json_dump(manifest_path, manifest)

    try:
        required = [
            FEATURE_PATH, LABEL_PATH, SRC / 'eval_noise_module.py',
            SRC / 'noise_module.py', SRC / 'eval_noise_single_fold.py',
            SRC / 'eval_noise_region5_cross_year.py',
        ]
        for path in required:
            if not path.exists():
                raise ProtocolStop(f'missing required file: {path}')

        manifest['input_sha256'] = {
            'features_region5_cochlear_v3.parquet': sha256_file(FEATURE_PATH),
            'labels_strict60_region5.csv': sha256_file(LABEL_PATH),
        }
        manifest['code_sha256'] = {
            path.name: sha256_file(path)
            for path in [
                SRC / 'eval_noise_region5_cross_year.py',
                SRC / 'eval_noise_single_fold.py',
                SRC / 'eval_noise_module.py',
                SRC / 'noise_module.py',
            ]
        }

        print('[1/7] loading Region 5 inputs', flush=True)
        feat_df = pd.read_parquet(FEATURE_PATH)
        labels_df = pd.read_csv(LABEL_PATH)
        validate_input_keys(feat_df)
        cols = cochlear_cols(feat_df)
        if len(cols) != 846:
            raise ProtocolStop(f'expected 846 cochlear features, found {len(cols)}')

        all_idx, y, label_stats = label_audit(feat_df, labels_df)
        split = choose_year_split(feat_df, all_idx, y)
        train_idx = split['train_idx']
        test_idx = split['test_idx']
        y_train = split['y_train']
        y_test = split['y_test']
        frame_cols = ['pass_id', 'center_pos', *cols]
        train_frame = feat_df.iloc[train_idx][frame_cols].copy()
        test_frame = feat_df.iloc[test_idx][frame_cols].copy()
        if not train_frame.index.is_unique or not test_frame.index.is_unique:
            raise ProtocolStop('train/test feature indices are not unique')
        print(
            f"[2/7] fixed split: train_year={TRAIN_YEAR} "
            f"train={len(train_frame)} test_year={TEST_YEAR} "
            f"test={len(test_frame)} test_pos_rate={y_test.mean():.12f}",
            flush=True,
        )

        raw_train, raw_train_cleaning = clean_features(train_frame, cols)
        raw_test, raw_test_cleaning = clean_features(test_frame, cols)
        print('[3/7] fitting Raw branch', flush=True)
        raw_probability, model_params = fit_predict(raw_train, y_train, raw_test)
        raw_result = branch_metrics(y_test, raw_probability)

        print('[4/7] fitting 2014-only normalization branch', flush=True)
        normalizer = NoiseNormalizer().fit(train_frame, cols)
        location_state_before = normalizer.location_medians_.copy(deep=True)
        location_digest_before = frame_digest(location_state_before)
        normalized_train_frame, train_report = normalizer.transform(
            train_frame, return_report=True
        )
        normalized_test_frame, test_report = normalizer.transform(
            test_frame, return_report=True
        )
        assert_frame_unchanged(
            location_state_before, normalizer.location_medians_,
            'normalizer location statistics',
        )
        location_digest_after = frame_digest(normalizer.location_medians_)
        if location_digest_before != location_digest_after:
            raise ProtocolStop('normalizer location digest changed during transform')
        if not normalized_train_frame.index.equals(train_frame.index):
            raise ProtocolStop('normalized train index changed')
        if not normalized_test_frame.index.equals(test_frame.index):
            raise ProtocolStop('normalized test index changed')
        norm_train, norm_train_cleaning = clean_features(normalized_train_frame, cols)
        norm_test, norm_test_cleaning = clean_features(normalized_test_frame, cols)
        norm_probability, _ = fit_predict(norm_train, y_train, norm_test)
        norm_result = branch_metrics(y_test, norm_probability)

        predictions = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': test_frame['pass_id'].astype(str).to_numpy(),
            'center_pos': test_frame['center_pos'].to_numpy(),
            'label': y_test,
            'raw_probability': raw_probability,
            'normalized_probability': norm_probability,
        })
        prediction_path = run_dir / 'test_window_predictions.csv'
        predictions.to_csv(prediction_path, index=False)
        expected_metrics = {
            'raw_average_precision': raw_result['average_precision'],
            'raw_roc_auc': raw_result['roc_auc'],
            'normalized_average_precision': norm_result['average_precision'],
            'normalized_roc_auc': norm_result['roc_auc'],
        }
        print('[5/7] reloading prediction CSV and recomputing metrics', flush=True)
        saved, csv_recheck = validate_saved_predictions(
            prediction_path, test_idx, test_frame, y_test, expected_metrics
        )
        per_pass = per_pass_table(saved)
        per_pass_path = run_dir / 'per_pass_metrics.csv'
        per_pass.to_csv(per_pass_path, index=False)

        per_pass_eligible = per_pass[per_pass['metric_status'] == 'both_labels']
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'feature_count': int(len(cols)),
            'feature_columns': cols,
            'train_window_count': int(len(train_idx)),
            'test_window_count': int(len(test_idx)),
            'train_pass_count': int(len(split['train_passes'])),
            'test_pass_count': int(len(split['test_passes'])),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'excluded_year_counts': split['excluded_year_counts'],
            'label_stats_all_years': label_stats,
            'model_parameters': model_params,
            'global_metrics': {
                'raw': raw_result,
                'normalized': norm_result,
                'paired_difference_normalized_minus_raw': {
                    'average_precision': norm_result['average_precision'] - raw_result['average_precision'],
                    'roc_auc': norm_result['roc_auc'] - raw_result['roc_auc'],
                },
            },
            'per_pass_metric_eligible_count': int(len(per_pass_eligible)),
            'per_pass_single_class_count': int(
                (per_pass['metric_status'] == 'single_class').sum()
            ),
            'per_pass_ap_mean': {
                'raw': float(per_pass_eligible['raw_ap'].mean()),
                'normalized': float(per_pass_eligible['normalized_ap'].mean()),
                'delta_normalized_minus_raw': float(
                    per_pass_eligible['delta_ap_normalized_minus_raw'].mean()
                ),
            },
            'location_coverage': {
                'train': train_report,
                'test': test_report,
            },
            'location_state_frozen': True,
            'feature_cleaning': {
                'raw_train': raw_train_cleaning,
                'raw_test': raw_test_cleaning,
                'normalized_train': norm_train_cleaning,
                'normalized_test': norm_test_cleaning,
            },
            'csv_recheck': csv_recheck,
            'prediction_csv': str(prediction_path),
            'per_pass_metrics_csv': str(per_pass_path),
        }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'cross_year_report_zh.md'
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': float(time.time() - started),
            'data': {
                'feature_shape': [int(v) for v in feat_df.shape],
                'label_stats': label_stats,
                'selected_year_counts': split['selected_year_counts'],
                'excluded_year_counts': split['excluded_year_counts'],
                'train_passes': split['train_passes'],
                'test_passes': split['test_passes'],
                'train_test_pass_overlap': False,
            },
            'outputs': {
                'prediction_csv': str(prediction_path),
                'per_pass_metrics_csv': str(per_pass_path),
                'summary_json': str(summary_path),
                'report_markdown': str(report_path),
                'run_log': str(log_path),
            },
        })
        json_dump(manifest_path, manifest)
        write_report(report_path, manifest, summary)
        print('[6/7] outputs saved and independently verified', flush=True)
        print(json.dumps({
            'raw': raw_result,
            'normalized': norm_result,
            'delta_normalized_minus_raw': summary['global_metrics']['paired_difference_normalized_minus_raw'],
            'test_window_count': len(test_idx),
            'test_pass_count': len(split['test_passes']),
            'per_pass_metric_eligible_count': len(per_pass_eligible),
            'per_pass_single_class_count': int((per_pass['metric_status'] == 'single_class').sum()),
            'train_location_coverage': train_report['location_coverage'],
            'test_location_coverage': test_report['location_coverage'],
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[7/7] cross-year paired evaluation completed; stopping at review node', flush=True)
        return 0

    except ProtocolStop as exc:
        manifest.update({
            'status': 'protocol_blocked',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': float(time.time() - started),
            'reason': str(exc),
        })
        json_dump(manifest_path, manifest)
        print(f'[STOP] {exc}', flush=True)
        print(f'[MANIFEST] {manifest_path}', flush=True)
        return 2
    finally:
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == '__main__':
    raise SystemExit(main())
