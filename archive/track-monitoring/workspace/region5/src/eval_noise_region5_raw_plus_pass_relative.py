"""Evaluate Raw features plus pass-relative features for Region 5.

The existing Raw, pretransform-only, pass-only, and full-normalization
predictions are reused from the verified 2014->2015 runs.  Only the new
1692-dimensional Raw+Pass-relative branch is trained.  The relative half is
``T(x) - pass_median(T(x))`` with the previously audited feature-type
transform T; no location correction is used.
"""
from __future__ import annotations

import json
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
    clean_features,
    fit_predict,
    git_info,
    label_audit,
    sha256_file,
    software_versions,
    validate_input_keys,
)
from eval_noise_region5_pretransform_only import (
    ranking_diagnostics,
    validate_prediction_table,
)
from noise_module import _group_median, classify_feat, cochlear_cols


SOURCE_RUN_DIR = (
    WS / 'experiments/results/e8_region5_pretransform_only/run_20260912_115146'
)
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_raw_plus_pass_relative'
TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
RAW_FEATURE_COUNT = 846
COMBINED_FEATURE_COUNT = 1692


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


def transformed_frame(frame: pd.DataFrame, feat_cols: list[str]):
    """Return T(x): energy log1p, scale-invariant features unchanged."""
    out = frame.copy(deep=True)
    energy_groups = {'ch_energy', 'ch_envelope', 'band_energy', 'modulation'}
    scale_groups = {'spectral_shape', 'inter_ch_corr'}
    types = {col: classify_feat(col) for col in feat_cols}
    energy_cols = [col for col in feat_cols if types[col] in energy_groups]
    scale_cols = [col for col in feat_cols if types[col] in scale_groups]
    if energy_cols:
        out[energy_cols] = np.log1p(
            np.maximum(
                frame[energy_cols].to_numpy(dtype=np.float64), 0.0
            )
        )
    # Scale-invariant features retain their original values in T(x).
    return out, {
        'energy_feature_count': len(energy_cols),
        'scale_feature_count': len(scale_cols),
        'feature_count': len(feat_cols),
    }


def relative_frame(frame: pd.DataFrame, feat_cols: list[str]):
    transformed, protocol = transformed_frame(frame, feat_cols)
    relative = transformed.copy(deep=True)
    pass_ids = frame['pass_id'].to_numpy()
    values = transformed[feat_cols].to_numpy(dtype=np.float64)
    pass_medians = _group_median(values, pass_ids)
    relative[feat_cols] = values - pass_medians
    protocol.update({
        'pass_centering_applied': True,
        'location_statistics_estimated': False,
        'location_statistics_applied': False,
        'pass_count': int(frame['pass_id'].nunique()),
    })
    return relative, protocol


def reload_and_recompute(path: Path, expected: pd.DataFrame):
    saved = pd.read_csv(path)
    if list(saved.columns) != list(expected.columns):
        raise ProtocolStop('saved combined prediction columns changed')
    if len(saved) != len(expected):
        raise ProtocolStop('saved combined prediction row count changed')
    for column in ['feature_row_index', 'label']:
        if not np.array_equal(saved[column].to_numpy(), expected[column].to_numpy()):
            raise ProtocolStop(f'saved combined {column} changed')
    for column in ['pass_id', 'center_pos']:
        if not np.array_equal(
            saved[column].astype(str).to_numpy(),
            expected[column].astype(str).to_numpy(),
        ):
            raise ProtocolStop(f'saved combined {column} changed')
    branches = {
        'raw': 'raw_probability',
        'pretransform_only': 'pretransform_only_probability',
        'pass_only': 'pass_only_probability',
        'normalized': 'normalized_probability',
        'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
    }
    probabilities = saved[list(branches.values())].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('saved combined probabilities are non-finite')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('saved combined probabilities are outside [0, 1]')
    metrics = {}
    for branch, column in branches.items():
        metrics[branch] = {
            'average_precision': float(
                average_precision_score(saved['label'], saved[column])
            ),
            'roc_auc': float(roc_auc_score(saved['label'], saved[column])),
        }
    return saved, metrics


def check_known_diagnostics(diagnostics: pd.DataFrame) -> None:
    expected = {
        'both_class_passes': {
            'raw': 0.397895327920098,
            'pretransform_only': 0.40472343101644365,
            'pass_only': 0.3397101868193982,
            'normalized': 0.31592142011215407,
        },
        'all_negative_passes': {
            'raw': 0.2158888506627927,
            'pretransform_only': 0.25390923714670555,
            'pass_only': 0.392941627389865,
            'normalized': 0.40940528351831446,
        },
    }
    for group, branches in expected.items():
        for branch, expected_value in branches.items():
            actual = float(
                diagnostics.loc[
                    (diagnostics['negative_group'] == group)
                    & (diagnostics['branch'] == branch),
                    'negative_score_higher_rate_tie_half',
                ].iloc[0]
            )
            if not np.isclose(actual, expected_value, rtol=0.0, atol=1e-12):
                raise ProtocolStop(
                    f'known ranking diagnostic changed for {group}/{branch}: '
                    f'{actual!r} vs {expected_value!r}'
                )


def write_report(path: Path, summary: dict, diagnostics: pd.DataFrame) -> None:
    metrics = summary['global_metrics']
    deltas = summary['deltas_minus_raw']
    diag = diagnostics.pivot(
        index='negative_group', columns='branch',
        values='negative_score_higher_rate_tie_half',
    )
    # Use Unicode escapes in the source so the report remains readable on Windows.
    path.write_text(
        f"""# Region 5 Raw + Pass-relative

\\u672c\\u5206\\u652f\\u4fdd\\u7559 846 \\u7ef4 Raw \\u7279\\u5f81\\uff0c\\u5e76\\u62fc\\u63a5 846 \\u7ef4 `T(x)-pass_median(T(x))`\\uff1b\\u4e0d\\u4f7f\\u7528\\u4f4d\\u7f6e\\u4fee\\u6b63\\u3002`T` \\u6cbf\\u7528\\u5df2\\u6838\\u9a8c\\u7684\\u80fd\\u91cf\\u7c7b `log1p` \\u4e0e\\u5c3a\\u5ea6\\u7c7b\\u539f\\u503c\\u5904\\u7406\\u3002

## \\u5168\\u90e8 221 \\u8d9f\\u5408\\u5e76

| \\u5206\\u652f | \\u7ef4\\u5ea6 | AP | ROC-AUC | \\u76f8\\u5bf9 Raw AP |
|---|---:|---:|---:|---:|
| Raw | 846 | {metrics['raw']['average_precision']:.15f} | {metrics['raw']['roc_auc']:.15f} | 0 |
| Pretransform-only | 846 | {metrics['pretransform_only']['average_precision']:.15f} | {metrics['pretransform_only']['roc_auc']:.15f} | {deltas['pretransform_only']['average_precision']:+.15f} |
| Pass-only | 846 | {metrics['pass_only']['average_precision']:.15f} | {metrics['pass_only']['roc_auc']:.15f} | {deltas['pass_only']['average_precision']:+.15f} |
| \\u5b8c\\u6574\\u5f52\\u4e00\\u5316 | 846 | {metrics['normalized']['average_precision']:.15f} | {metrics['normalized']['roc_auc']:.15f} | {deltas['normalized']['average_precision']:+.15f} |
| Raw + Pass-relative | 1692 | {metrics['raw_plus_pass_relative']['average_precision']:.15f} | {metrics['raw_plus_pass_relative']['roc_auc']:.15f} | {deltas['raw_plus_pass_relative']['average_precision']:+.15f} |

## \\u6392\\u5e8f\\u8bca\\u65ad

\\u540c\\u5206\\u8ba1\\u534a\\uff0c\\u6570\\u503c\\u8d8a\\u4f4e\\u8d8a\\u597d\\uff1b\\u53cc\\u7c7b\\u8d9f\\u8f66\\u4f7f\\u7528\\u540c\\u4e00 154 \\u8d9f\\u4e2d\\u7684\\u6b63\\u7a97\\u53e3\\uff0c\\u5168\\u8d1f\\u8d9f\\u8f66\\u4f7f\\u7528\\u5168\\u90e8\\u6b63\\u7a97\\u53e3\\u3002

| \\u8d1f\\u7a97\\u53e3\\u6765\\u6e90 | Raw | Pretransform-only | Pass-only | \\u5b8c\\u6574\\u5f52\\u4e00\\u5316 | Raw + Pass-relative |
|---|---:|---:|---:|---:|---:|
| \\u53cc\\u7c7b\\u8d9f\\u8f66 | {diag.loc['both_class_passes', 'raw']:.12f} | {diag.loc['both_class_passes', 'pretransform_only']:.12f} | {diag.loc['both_class_passes', 'pass_only']:.12f} | {diag.loc['both_class_passes', 'normalized']:.12f} | {diag.loc['both_class_passes', 'raw_plus_pass_relative']:.12f} |
| \\u5168\\u8d1f\\u8d9f\\u8f66 | {diag.loc['all_negative_passes', 'raw']:.12f} | {diag.loc['all_negative_passes', 'pretransform_only']:.12f} | {diag.loc['all_negative_passes', 'pass_only']:.12f} | {diag.loc['all_negative_passes', 'normalized']:.12f} | {diag.loc['all_negative_passes', 'raw_plus_pass_relative']:.12f} |

\\u672c\\u5b9e\\u9a8c\\u4ecd\\u662f\\u6574\\u8d9f\\u6570\\u636e\\u53ef\\u7528\\u540e\\u7684\\u5206\\u6790\\uff1b\\u8d9f\\u5185\\u4e2d\\u4f4d\\u6570\\u4e0d\\u4ee3\\u8868\\u5728\\u7ebf\\u5b9e\\u65f6\\u68c0\\u6d4b\\u30022015 \\u5e74\\u5df2\\u53c2\\u4e0e\\u65b9\\u6cd5\\u5f00\\u53d1\\u548c\\u8bca\\u65ad\\uff0c\\u4e0d\\u662f\\u672a\\u89e6\\u78b0\\u7684\\u786e\\u8ba4\\u96c6\\u3002""",
        encoding='utf-8',
    )
    report_text = path.read_text(encoding='utf-8')
    path.write_text(report_text.encode('ascii').decode('unicode_escape'), encoding='utf-8')
    return
    path.write_text(
        f"""# Region 5 Raw + Pass-relative

本分支保留 846 维 Raw 特征，并拼接 846 维 `T(x)-pass_median(T(x))`；不使用位置修正。`T` 沿用已核验的能量类 `log1p` 与尺度类原值处理。

## 全部 221 趟合并

| 分支 | 维度 | AP | ROC-AUC | 相对 Raw AP |
|---|---:|---:|---:|---:|
| Raw | 846 | {metrics['raw']['average_precision']:.15f} | {metrics['raw']['roc_auc']:.15f} | 0 |
| Pretransform-only | 846 | {metrics['pretransform_only']['average_precision']:.15f} | {metrics['pretransform_only']['roc_auc']:.15f} | {deltas['pretransform_only']['average_precision']:+.15f} |
| Pass-only | 846 | {metrics['pass_only']['average_precision']:.15f} | {metrics['pass_only']['roc_auc']:.15f} | {deltas['pass_only']['average_precision']:+.15f} |
| 完整归一化 | 846 | {metrics['normalized']['average_precision']:.15f} | {metrics['normalized']['roc_auc']:.15f} | {deltas['normalized']['average_precision']:+.15f} |
| Raw + Pass-relative | 1692 | {metrics['raw_plus_pass_relative']['average_precision']:.15f} | {metrics['raw_plus_pass_relative']['roc_auc']:.15f} | {deltas['raw_plus_pass_relative']['average_precision']:+.15f} |

## 排序诊断

同分计半，数值越低越好；双类趟车使用同一 154 趟中的正窗口，全负趟车使用全部正窗口。

| 负窗口来源 | Raw | Pretransform-only | Pass-only | 完整归一化 | Raw + Pass-relative |
|---|---:|---:|---:|---:|---:|
| 双类趟车 | {diag.loc['both_class_passes', 'raw']:.12f} | {diag.loc['both_class_passes', 'pretransform_only']:.12f} | {diag.loc['both_class_passes', 'pass_only']:.12f} | {diag.loc['both_class_passes', 'normalized']:.12f} | {diag.loc['both_class_passes', 'raw_plus_pass_relative']:.12f} |
| 全负趟车 | {diag.loc['all_negative_passes', 'raw']:.12f} | {diag.loc['all_negative_passes', 'pretransform_only']:.12f} | {diag.loc['all_negative_passes', 'pass_only']:.12f} | {diag.loc['all_negative_passes', 'normalized']:.12f} | {diag.loc['all_negative_passes', 'raw_plus_pass_relative']:.12f} |

本实验仍是整趟数据可用后的分析；趟内中位数不代表在线实时检测。2015 年已参与方法开发和诊断，不是未触碰的确认集。
""",
        encoding='utf-8',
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
        'source_predictions': SOURCE_RUN_DIR / 'test_window_predictions_pretransform_only.csv',
        'source_summary': SOURCE_RUN_DIR / 'summary.json',
        'source_manifest': SOURCE_RUN_DIR / 'run_manifest.json',
        'features': FEATURE_PATH,
        'labels': LABEL_PATH,
    }
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Region 5 2014->2015 Raw plus pass-relative features; '
            '1692 dimensions; full negatives; seed 42; no location correction'
        ),
        'development_boundary': (
            '2015 was used in prior method development and diagnostic selection; '
            'this split is not a pristine confirmation set'
        ),
        'source_run_directory': str(SOURCE_RUN_DIR),
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    json_dump(manifest_path, manifest)
    try:
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise ProtocolStop(f'missing input: {missing}')
        hashes_before = {name: sha256_file(path) for name, path in input_paths.items()}
        manifest['input_sha256_before'] = hashes_before
        manifest['code_sha256'] = {
            name: sha256_file(SRC / name)
            for name in [
                'eval_noise_region5_raw_plus_pass_relative.py',
                'eval_noise_region5_pretransform_only.py',
                'eval_noise_single_fold.py',
                'eval_noise_module.py',
                'noise_module.py',
            ]
        }
        json_dump(manifest_path, manifest)

        print('[1/7] loading source predictions and current inputs', flush=True)
        source = pd.read_csv(input_paths['source_predictions'])
        features = pd.read_parquet(FEATURE_PATH)
        labels = pd.read_csv(LABEL_PATH)
        validate_input_keys(features)
        cols = cochlear_cols(features)
        if len(cols) != RAW_FEATURE_COUNT:
            raise ProtocolStop(f'expected 846 features, found {len(cols)}')
        all_idx, y, label_stats = label_audit(features, labels)
        pass_ids = features['pass_id'].astype(str).to_numpy()[all_idx]
        years = np.asarray([value[:4] for value in pass_ids], dtype=object)
        train_mask = years == TRAIN_YEAR
        test_mask = years == TEST_YEAR
        train_idx = all_idx[train_mask]
        test_idx = all_idx[test_mask]
        y_train = y[train_mask]
        y_test = y[test_mask]
        frame_cols = ['pass_id', 'center_pos', *cols]
        train_frame = features.iloc[train_idx][frame_cols].copy()
        test_frame = features.iloc[test_idx][frame_cols].copy()
        expected_source_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'normalized_probability',
            'pass_only_probability', 'pretransform_only_probability',
        ]
        validate_prediction_table(
            source, test_idx, test_frame, y_test,
            expected_source_columns,
            [
                'raw_probability', 'normalized_probability',
                'pass_only_probability', 'pretransform_only_probability',
            ],
        )
        print(
            f'[2/7] fixed split: train={len(train_idx)} test={len(test_idx)} '
            f'test_passes={source["pass_id"].nunique()}', flush=True,
        )

        print('[3/7] constructing Raw + pass-relative features', flush=True)
        raw_train, raw_train_cleaning = clean_features(train_frame, cols)
        raw_test, raw_test_cleaning = clean_features(test_frame, cols)
        rel_train_frame, rel_protocol = relative_frame(train_frame, cols)
        rel_test_frame, rel_test_protocol = relative_frame(test_frame, cols)
        if not rel_train_frame.index.equals(train_frame.index) or not rel_test_frame.index.equals(test_frame.index):
            raise ProtocolStop('relative transform changed row indices')
        rel_train, rel_train_cleaning = clean_features(rel_train_frame, cols)
        rel_test, rel_test_cleaning = clean_features(rel_test_frame, cols)
        combined_train = np.concatenate([raw_train, rel_train], axis=1)
        combined_test = np.concatenate([raw_test, rel_test], axis=1)
        if combined_train.shape[1] != COMBINED_FEATURE_COUNT or combined_test.shape[1] != COMBINED_FEATURE_COUNT:
            raise ProtocolStop('combined feature dimension is not 1692')
        print('[4/7] fitting the single Raw + Pass-relative model', flush=True)
        probability, model_params = fit_predict(
            combined_train, y_train, combined_test
        )

        combined = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': test_frame['pass_id'].astype(str).to_numpy(),
            'center_pos': test_frame['center_pos'].to_numpy(),
            'label': y_test,
            'raw_probability': source['raw_probability'].to_numpy(),
            'normalized_probability': source['normalized_probability'].to_numpy(),
            'pass_only_probability': source['pass_only_probability'].to_numpy(),
            'pretransform_only_probability': source['pretransform_only_probability'].to_numpy(),
            'raw_plus_pass_relative_probability': probability,
        })
        prediction_path = run_dir / 'test_window_predictions_raw_plus_pass_relative.csv'
        combined.to_csv(prediction_path, index=False)
        print('[5/7] reloading predictions and recomputing all branch metrics', flush=True)
        reloaded, metrics = reload_and_recompute(prediction_path, combined)
        branches = {
            'raw': 'raw_probability',
            'pretransform_only': 'pretransform_only_probability',
            'pass_only': 'pass_only_probability',
            'normalized': 'normalized_probability',
            'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
        }
        diagnostics = ranking_diagnostics(reloaded, branches)
        check_known_diagnostics(diagnostics)
        diagnostics_path = run_dir / 'ranking_diagnostics.csv'
        diagnostics.to_csv(diagnostics_path, index=False, float_format='%.17g')
        raw_ap = metrics['raw']['average_precision']
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'development_boundary': manifest['development_boundary'],
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'raw_feature_count': RAW_FEATURE_COUNT,
            'relative_feature_count': RAW_FEATURE_COUNT,
            'combined_feature_count': COMBINED_FEATURE_COUNT,
            'train_window_count': len(train_idx),
            'test_window_count': len(test_idx),
            'test_pass_count': int(source['pass_id'].nunique()),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'label_stats_all_years': label_stats,
            'model_parameters': model_params,
            'relative_feature_protocol': {
                'train': rel_protocol,
                'test': rel_test_protocol,
                'formula': 'T(x_ij) - median_k_in_same_pass(T(x_ik))',
                'location_correction_applied': False,
                'whole_pass_unlabeled_calibration': True,
            },
            'feature_cleaning': {
                'raw_train': raw_train_cleaning,
                'raw_test': raw_test_cleaning,
                'relative_train': rel_train_cleaning,
                'relative_test': rel_test_cleaning,
            },
            'global_metrics': metrics,
            'deltas_minus_raw': {
                branch: {
                    'average_precision': metrics[branch]['average_precision'] - raw_ap,
                    'roc_auc': metrics[branch]['roc_auc'] - metrics['raw']['roc_auc'],
                }
                for branch in [
                    'pretransform_only', 'pass_only', 'normalized',
                    'raw_plus_pass_relative',
                ]
            },
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'csv_recheck': {
                'metrics_match_atol_1e-12': True,
                'probabilities_finite_and_bounded': True,
            },
            'prediction_csv': str(prediction_path),
            'ranking_diagnostics_csv': str(diagnostics_path),
        }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'RAW_PLUS_PASS_RELATIVE_REPORT_CN.md'
        write_report(report_path, summary, diagnostics)
        hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
        if hashes_before != hashes_after:
            raise ProtocolStop('input SHA-256 changed during run')
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': float(time.time() - started),
            'input_sha256_after': hashes_after,
            'outputs': {
                'prediction_csv': str(prediction_path),
                'summary_json': str(summary_path),
                'ranking_diagnostics_csv': str(diagnostics_path),
                'report_markdown': str(report_path),
                'run_log': str(log_path),
            },
        })
        json_dump(manifest_path, manifest)
        print('[6/7] outputs saved and independently reloaded', flush=True)
        print(json.dumps({
            'global_metrics': metrics,
            'deltas_minus_raw': summary['deltas_minus_raw'],
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[7/7] Raw + Pass-relative experiment completed; stopping at review node', flush=True)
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
        return 2
    finally:
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == '__main__':
    raise SystemExit(main())
