"""Run the single pass-only normalization ablation for Region 5.

The existing Raw and full-normalization predictions from the verified
2014->2015 run are read and reused.  Only the pass-only branch is trained:
feature-type handling and energy ``log1p`` are retained, followed by pass
median centering, with no location statistics estimated or applied.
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
    package_version,
    sha256_file,
    software_versions,
    validate_input_keys,
)
from noise_module import _group_median, classify_feat, cochlear_cols


SOURCE_RUN_DIR = (
    WS / 'experiments/results/e8_region5_cross_year/run_20260912_110320'
)
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_pass_only'
TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
EXPECTED_FEATURE_COUNT = 846
EXPECTED_ROWS = 47613
EXPECTED_PASSES = 221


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


def pass_only_transform(frame: pd.DataFrame, feat_cols: list[str]):
    """Apply the existing feature-type logic and pass centering only."""
    out = frame.copy(deep=True)
    energy_groups = {'ch_energy', 'ch_envelope', 'band_energy', 'modulation'}
    scale_groups = {'spectral_shape', 'inter_ch_corr'}
    types = {col: classify_feat(col) for col in feat_cols}
    energy_cols = [col for col in feat_cols if types[col] in energy_groups]
    scale_cols = [col for col in feat_cols if types[col] in scale_groups]
    pass_ids = frame['pass_id'].to_numpy()

    if energy_cols:
        values = np.log1p(
            np.maximum(
                frame[energy_cols].to_numpy(dtype=np.float64), 0.0
            )
        )
        values -= _group_median(values, pass_ids)
        out[energy_cols] = values
    if scale_cols:
        values = frame[scale_cols].to_numpy(dtype=np.float64)
        values -= _group_median(values, pass_ids)
        out[scale_cols] = values
    return out, {
        'energy_feature_count': len(energy_cols),
        'scale_feature_count': len(scale_cols),
        'location_statistics_estimated': False,
        'location_statistics_applied': False,
        'pass_count': int(frame['pass_id'].nunique()),
    }


def validate_source_predictions(
    saved: pd.DataFrame,
    expected_idx: np.ndarray,
    expected_frame: pd.DataFrame,
    expected_labels: np.ndarray,
) -> None:
    expected_columns = [
        'feature_row_index', 'pass_id', 'center_pos', 'label',
        'raw_probability', 'normalized_probability',
    ]
    if list(saved.columns) != expected_columns:
        raise ProtocolStop('source prediction columns changed')
    if len(saved) != EXPECTED_ROWS:
        raise ProtocolStop(f'expected {EXPECTED_ROWS} source rows, found {len(saved)}')
    if not saved['feature_row_index'].is_unique:
        raise ProtocolStop('source feature_row_index is not unique')
    if not np.array_equal(saved['feature_row_index'].to_numpy(), expected_idx):
        raise ProtocolStop('source feature_row_index does not match current inputs')
    if not np.array_equal(saved['label'].to_numpy(), expected_labels):
        raise ProtocolStop('source labels do not match current inputs')
    if not np.array_equal(
        saved['pass_id'].astype(str).to_numpy(),
        expected_frame['pass_id'].astype(str).to_numpy(),
    ):
        raise ProtocolStop('source pass_id order does not match current inputs')
    if not np.array_equal(
        saved['center_pos'].to_numpy(dtype=np.float64),
        expected_frame['center_pos'].to_numpy(dtype=np.float64),
    ):
        raise ProtocolStop('source center_pos order does not match current inputs')
    probabilities = saved[
        ['raw_probability', 'normalized_probability']
    ].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('source probabilities contain non-finite values')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('source probabilities are outside [0, 1]')
    if not saved['pass_id'].astype(str).str.startswith(TEST_YEAR).all():
        raise ProtocolStop('source predictions contain a non-2015 pass')
    if saved['pass_id'].nunique() != EXPECTED_PASSES:
        raise ProtocolStop('source prediction pass count is not 221')


def reload_and_check_predictions(
    path: Path,
    expected: pd.DataFrame,
    expected_metrics: dict,
) -> tuple[pd.DataFrame, dict]:
    saved = pd.read_csv(path)
    if list(saved.columns) != list(expected.columns):
        raise ProtocolStop('saved pass-only prediction columns changed')
    if len(saved) != len(expected):
        raise ProtocolStop('saved pass-only prediction row count changed')
    for column in ['feature_row_index', 'label']:
        if not np.array_equal(saved[column].to_numpy(), expected[column].to_numpy()):
            raise ProtocolStop(f'saved pass-only {column} changed')
    for column in ['pass_id']:
        if not np.array_equal(saved[column].astype(str), expected[column].astype(str)):
            raise ProtocolStop(f'saved pass-only {column} changed')
    probabilities = saved[
        ['raw_probability', 'normalized_probability', 'pass_only_probability']
    ].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('saved pass-only probabilities are non-finite')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('saved pass-only probabilities are outside [0, 1]')
    recomputed = {
        'raw_average_precision': float(
            average_precision_score(saved['label'], saved['raw_probability'])
        ),
        'normalized_average_precision': float(
            average_precision_score(
                saved['label'], saved['normalized_probability']
            )
        ),
        'pass_only_average_precision': float(
            average_precision_score(
                saved['label'], saved['pass_only_probability']
            )
        ),
        'raw_roc_auc': float(
            roc_auc_score(saved['label'], saved['raw_probability'])
        ),
        'normalized_roc_auc': float(
            roc_auc_score(saved['label'], saved['normalized_probability'])
        ),
        'pass_only_roc_auc': float(
            roc_auc_score(saved['label'], saved['pass_only_probability'])
        ),
    }
    for key, value in expected_metrics.items():
        if not np.isclose(value, recomputed[key], rtol=0.0, atol=1e-12):
            raise ProtocolStop(
                f'{key} mismatch after saved-CSV reload: '
                f'expected={value!r}, recomputed={recomputed[key]!r}'
            )
    return saved, {
        'row_count': int(len(saved)),
        'probabilities_finite_and_bounded': True,
        'metrics_match_rtol_0_atol_1e-12': True,
        'recomputed_metrics': recomputed,
    }


def pairwise_negative_error_rate(
    negative_scores: np.ndarray, positive_scores: np.ndarray
) -> float:
    """P(score(negative) > score(positive)), ties counted as one half."""
    positive_scores = np.sort(np.asarray(positive_scores, dtype=np.float64))
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    left = np.searchsorted(positive_scores, negative_scores, side='left')
    right = np.searchsorted(positive_scores, negative_scores, side='right')
    return float(
        np.mean((left + 0.5 * (right - left)) / len(positive_scores))
    )


def ranking_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby('pass_id')['label'].agg(['nunique', 'sum'])
    both_passes = set(grouped.index[grouped['nunique'].to_numpy() == 2])
    all_negative_passes = set(grouped.index[grouped['sum'].to_numpy() == 0])
    global_positive = frame.loc[frame['label'] == 1]
    rows = []
    for group_name, passes, positive_source in [
        ('both_class_passes', both_passes, 'same_154_passes'),
        ('all_negative_passes', all_negative_passes, 'all_positive_windows'),
    ]:
        negative = frame[
            frame['pass_id'].isin(passes) & (frame['label'] == 0)
        ]
        positive = (
            frame[frame['pass_id'].isin(passes) & (frame['label'] == 1)]
            if group_name == 'both_class_passes'
            else global_positive
        )
        for branch, column in [
            ('raw', 'raw_probability'),
            ('normalized', 'normalized_probability'),
            ('pass_only', 'pass_only_probability'),
        ]:
            rows.append({
                'negative_group': group_name,
                'positive_source': positive_source,
                'negative_pass_count': len(passes),
                'negative_window_count': len(negative),
                'positive_window_count': len(positive),
                'branch': branch,
                'negative_score_higher_rate_tie_half': pairwise_negative_error_rate(
                    negative[column].to_numpy(), positive[column].to_numpy()
                ),
            })
    return pd.DataFrame(rows)


def write_report(path: Path, summary: dict, diagnostics: pd.DataFrame) -> None:
    global_metrics = summary['global_metrics']
    diag = diagnostics.pivot(
        index='negative_group', columns='branch',
        values='negative_score_higher_rate_tie_half',
    )
    path.write_text(
        f"""# Region 5 pass-only 消融

本次只训练 pass-only 分支。Raw 与完整归一化预测来自已复核的
2014→2015 运行；本分支保留特征类型处理和能量类 `log1p`，仅按每趟
自身窗口的中位数居中，不估计或应用位置修正。

## 全部 221 趟合并 AP

| 分支 | AP | ROC-AUC | 相对 Raw AP 差值 |
|---|---:|---:|---:|
| Raw | {global_metrics['raw']['average_precision']:.15f} | {global_metrics['raw']['roc_auc']:.15f} | 0 |
| 完整归一化 | {global_metrics['normalized']['average_precision']:.15f} | {global_metrics['normalized']['roc_auc']:.15f} | {global_metrics['delta_normalized_minus_raw']['average_precision']:+.15f} |
| Pass-only | {global_metrics['pass_only']['average_precision']:.15f} | {global_metrics['pass_only']['roc_auc']:.15f} | {global_metrics['delta_pass_only_minus_raw']['average_precision']:+.15f} |

## 负窗口高于正窗口的比例

同分计半；数值越低越好。双类趟车使用同一 154 趟中的正窗口；全负趟车使用全部正窗口。

| 负窗口来源 | Raw | 完整归一化 | Pass-only |
|---|---:|---:|---:|
| 双类趟车 | {diag.loc['both_class_passes', 'raw']:.12f} | {diag.loc['both_class_passes', 'normalized']:.12f} | {diag.loc['both_class_passes', 'pass_only']:.12f} |
| 全负趟车 | {diag.loc['all_negative_passes', 'raw']:.12f} | {diag.loc['all_negative_passes', 'normalized']:.12f} | {diag.loc['all_negative_passes', 'pass_only']:.12f} |

该排序诊断不是固定阈值误报率，也不是 AP 的可加分解。它只能判断本消融中排序恶化是否已经在位置修正之前出现。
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
    source_prediction_path = SOURCE_RUN_DIR / 'test_window_predictions.csv'
    input_paths = {
        'source_predictions': source_prediction_path,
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
            'Region 5 2014->2015 pass-only ablation; full negatives; '
            '846 features; seed 42; Raw and full-normalized predictions '
            'reused from verified source run'
        ),
        'source_run_directory': str(SOURCE_RUN_DIR),
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    json_dump(manifest_path, manifest)

    try:
        for path in input_paths.values():
            if not path.exists():
                raise ProtocolStop(f'missing required input: {path}')
        source_manifest = json.loads(
            input_paths['source_manifest'].read_text(encoding='utf-8')
        )
        source_summary = json.loads(
            input_paths['source_summary'].read_text(encoding='utf-8')
        )
        if source_manifest.get('status') != 'completed':
            raise ProtocolStop('source cross-year run is not completed')
        hashes_before = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        manifest['input_sha256_before'] = hashes_before
        manifest['code_sha256'] = {
            path.name: sha256_file(path)
            for path in [
                SRC / 'eval_noise_region5_pass_only.py',
                SRC / 'eval_noise_single_fold.py',
                SRC / 'eval_noise_module.py',
                SRC / 'noise_module.py',
            ]
        }
        json_dump(manifest_path, manifest)

        print('[1/7] loading and validating existing cross-year predictions', flush=True)
        saved_source = pd.read_csv(source_prediction_path)
        feat_df = pd.read_parquet(FEATURE_PATH)
        labels_df = pd.read_csv(LABEL_PATH)
        validate_input_keys(feat_df)
        cols = cochlear_cols(feat_df)
        if len(cols) != EXPECTED_FEATURE_COUNT:
            raise ProtocolStop(f'expected 846 features, found {len(cols)}')
        all_idx, y, label_stats = label_audit(feat_df, labels_df)
        pass_ids = feat_df['pass_id'].astype(str).to_numpy()[all_idx]
        years = np.asarray([value[:4] for value in pass_ids], dtype=object)
        train_mask = years == TRAIN_YEAR
        test_mask = years == TEST_YEAR
        train_idx = all_idx[train_mask]
        test_idx = all_idx[test_mask]
        y_train = y[train_mask]
        y_test = y[test_mask]
        frame_cols = ['pass_id', 'center_pos', *cols]
        train_frame = feat_df.iloc[train_idx][frame_cols].copy()
        test_frame = feat_df.iloc[test_idx][frame_cols].copy()
        validate_source_predictions(saved_source, test_idx, test_frame, y_test)
        if not np.isclose(
            source_summary['global_metrics']['raw']['average_precision'],
            average_precision_score(saved_source['label'], saved_source['raw_probability']),
            rtol=0.0, atol=1e-12,
        ):
            raise ProtocolStop('source Raw AP does not match source summary')
        if not np.isclose(
            source_summary['global_metrics']['normalized']['average_precision'],
            average_precision_score(saved_source['label'], saved_source['normalized_probability']),
            rtol=0.0, atol=1e-12,
        ):
            raise ProtocolStop('source normalized AP does not match source summary')
        print(
            f'[2/7] fixed source rows: train={len(train_idx)} test={len(test_idx)} '
            f'test_passes={saved_source["pass_id"].nunique()}', flush=True,
        )

        print('[3/7] applying pass-only transformation without location statistics', flush=True)
        pass_train_frame, pass_protocol = pass_only_transform(train_frame, cols)
        pass_test_frame, pass_test_protocol = pass_only_transform(test_frame, cols)
        if pass_protocol['location_statistics_estimated'] or pass_test_protocol['location_statistics_applied']:
            raise ProtocolStop('pass-only branch unexpectedly used location statistics')
        if not pass_train_frame.index.equals(train_frame.index) or not pass_test_frame.index.equals(test_frame.index):
            raise ProtocolStop('pass-only transform changed row indices')
        print('[4/7] fitting the single pass-only model', flush=True)
        pass_train, pass_train_cleaning = clean_features(pass_train_frame, cols)
        pass_test, pass_test_cleaning = clean_features(pass_test_frame, cols)
        pass_probability, model_params = fit_predict(pass_train, y_train, pass_test)
        pass_result = branch_metrics(y_test, pass_probability)

        combined = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': test_frame['pass_id'].astype(str).to_numpy(),
            'center_pos': test_frame['center_pos'].to_numpy(),
            'label': y_test,
            'raw_probability': saved_source['raw_probability'].to_numpy(),
            'normalized_probability': saved_source['normalized_probability'].to_numpy(),
            'pass_only_probability': pass_probability,
        })
        prediction_path = run_dir / 'test_window_predictions_pass_only.csv'
        combined.to_csv(prediction_path, index=False)
        expected_metrics = {
            'raw_average_precision': float(average_precision_score(combined['label'], combined['raw_probability'])),
            'normalized_average_precision': float(average_precision_score(combined['label'], combined['normalized_probability'])),
            'pass_only_average_precision': pass_result['average_precision'],
            'raw_roc_auc': float(roc_auc_score(combined['label'], combined['raw_probability'])),
            'normalized_roc_auc': float(roc_auc_score(combined['label'], combined['normalized_probability'])),
            'pass_only_roc_auc': pass_result['roc_auc'],
        }
        print('[5/7] reloading pass-only prediction CSV and recomputing metrics', flush=True)
        reloaded, csv_recheck = reload_and_check_predictions(
            prediction_path, combined, expected_metrics
        )
        diagnostics = ranking_diagnostics(reloaded)
        known_diagnostic = {
            'both_class_passes': {
                'raw': 0.397895327920098,
                'normalized': 0.31592142011215407,
            },
            'all_negative_passes': {
                'raw': 0.2158888506627927,
                'normalized': 0.40940528351831446,
            },
        }
        diagnostic_checks = {}
        for group_name, values in known_diagnostic.items():
            diagnostic_checks[group_name] = {}
            for branch, expected in values.items():
                actual = float(
                    diagnostics.loc[
                        (diagnostics['negative_group'] == group_name)
                        & (diagnostics['branch'] == branch),
                        'negative_score_higher_rate_tie_half',
                    ].iloc[0]
                )
                diagnostic_checks[group_name][branch] = {
                    'actual': actual,
                    'expected': expected,
                    'match_rtol_0_atol_1e-12': bool(
                        np.isclose(actual, expected, rtol=0.0, atol=1e-12)
                    ),
                }
        if not all(
            item['match_rtol_0_atol_1e-12']
            for group in diagnostic_checks.values()
            for item in group.values()
        ):
            raise ProtocolStop('existing Raw/full-normalized ranking diagnostic did not reproduce')
        diagnostics_path = run_dir / 'ranking_diagnostics.csv'
        diagnostics.to_csv(diagnostics_path, index=False, float_format='%.17g')

        raw_ap = expected_metrics['raw_average_precision']
        norm_ap = expected_metrics['normalized_average_precision']
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'source_run_directory': str(SOURCE_RUN_DIR),
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'feature_count': len(cols),
            'train_window_count': len(train_idx),
            'test_window_count': len(test_idx),
            'test_pass_count': int(saved_source['pass_id'].nunique()),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'label_stats_all_years': label_stats,
            'model_parameters': model_params,
            'global_metrics': {
                'raw': {
                    'average_precision': raw_ap,
                    'roc_auc': expected_metrics['raw_roc_auc'],
                },
                'normalized': {
                    'average_precision': norm_ap,
                    'roc_auc': expected_metrics['normalized_roc_auc'],
                },
                'pass_only': pass_result,
                'delta_normalized_minus_raw': {
                    'average_precision': norm_ap - raw_ap,
                    'roc_auc': expected_metrics['normalized_roc_auc'] - expected_metrics['raw_roc_auc'],
                },
                'delta_pass_only_minus_raw': {
                    'average_precision': pass_result['average_precision'] - raw_ap,
                    'roc_auc': pass_result['roc_auc'] - expected_metrics['raw_roc_auc'],
                },
                'delta_pass_only_minus_normalized': {
                    'average_precision': pass_result['average_precision'] - norm_ap,
                    'roc_auc': pass_result['roc_auc'] - expected_metrics['normalized_roc_auc'],
                },
            },
            'pass_only_protocol': {
                'train': pass_protocol,
                'test': pass_test_protocol,
                'location_statistics_estimated': False,
                'location_statistics_applied': False,
            },
            'feature_cleaning': {
                'pass_only_train': pass_train_cleaning,
                'pass_only_test': pass_test_cleaning,
            },
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'known_ranking_diagnostic_checks': diagnostic_checks,
            'csv_recheck': csv_recheck,
            'prediction_csv': str(prediction_path),
            'ranking_diagnostics_csv': str(diagnostics_path),
        }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'PASS_ONLY_REPORT_CN.md'
        write_report(report_path, summary, diagnostics)
        hashes_after = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        if hashes_before != hashes_after:
            raise ProtocolStop('source/input SHA-256 changed during pass-only run')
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
        print('[6/7] saved and reloaded pass-only outputs', flush=True)
        print(json.dumps({
            'raw': summary['global_metrics']['raw'],
            'normalized': summary['global_metrics']['normalized'],
            'pass_only': summary['global_metrics']['pass_only'],
            'delta_pass_only_minus_raw': summary['global_metrics']['delta_pass_only_minus_raw'],
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[7/7] pass-only ablation completed; stopping at review node', flush=True)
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
