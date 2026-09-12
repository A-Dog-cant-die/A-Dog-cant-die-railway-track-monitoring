"""Control ablation: feature-type pretransform without centering.

Raw, full normalization, and pass-only probabilities are reused from the
verified 2014->2015 runs.  This script trains only one new model using the
same feature-type handling and energy ``log1p`` as pass-only, but without pass
median centering and without location correction.
"""
from __future__ import annotations

import hashlib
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
from noise_module import classify_feat, cochlear_cols


SOURCE_RUN_DIR = (
    WS / 'experiments/results/e8_region5_cross_year/run_20260912_110320'
)
PASS_ONLY_RUN_DIR = (
    WS / 'experiments/results/e8_region5_pass_only/run_20260912_114337'
)
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_pretransform_only'
TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
EXPECTED_ROWS = 47613
EXPECTED_PASSES = 221
EXPECTED_FEATURE_COUNT = 846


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


def pretransform_only(frame: pd.DataFrame, feat_cols: list[str]):
    """Keep feature-type handling and log1p; do not center by pass/location."""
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
    # Scale-invariant feature groups retain their existing values.  The
    # explicit copy above protects the caller and documents the branch.
    return out, {
        'energy_feature_count': len(energy_cols),
        'scale_feature_count': len(scale_cols),
        'pass_centering_applied': False,
        'location_statistics_estimated': False,
        'location_statistics_applied': False,
    }


def validate_prediction_table(
    table: pd.DataFrame,
    expected_idx: np.ndarray,
    expected_frame: pd.DataFrame,
    expected_labels: np.ndarray,
    expected_columns: list[str],
    probability_columns: list[str],
) -> None:
    if list(table.columns) != expected_columns:
        raise ProtocolStop('source prediction columns do not match protocol')
    if len(table) != EXPECTED_ROWS:
        raise ProtocolStop(f'expected {EXPECTED_ROWS} prediction rows, found {len(table)}')
    if not table['feature_row_index'].is_unique:
        raise ProtocolStop('prediction feature_row_index is not unique')
    if not np.array_equal(table['feature_row_index'].to_numpy(), expected_idx):
        raise ProtocolStop('prediction feature_row_index differs from current inputs')
    if not np.array_equal(table['label'].to_numpy(), expected_labels):
        raise ProtocolStop('prediction labels differ from current inputs')
    if not np.array_equal(
        table['pass_id'].astype(str).to_numpy(),
        expected_frame['pass_id'].astype(str).to_numpy(),
    ):
        raise ProtocolStop('prediction pass_id order differs from current inputs')
    if not np.array_equal(
        table['center_pos'].to_numpy(dtype=np.float64),
        expected_frame['center_pos'].to_numpy(dtype=np.float64),
    ):
        raise ProtocolStop('prediction center_pos order differs from current inputs')
    probabilities = table[probability_columns].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('prediction probabilities contain non-finite values')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('prediction probabilities are outside [0, 1]')
    if not table['pass_id'].astype(str).str.startswith(TEST_YEAR).all():
        raise ProtocolStop('prediction table contains a non-2015 pass')
    if table['pass_id'].nunique() != EXPECTED_PASSES:
        raise ProtocolStop('prediction table does not contain 221 test passes')


def pairwise_negative_error_rate(
    negative_scores: np.ndarray, positive_scores: np.ndarray
) -> float:
    positive_scores = np.sort(np.asarray(positive_scores, dtype=np.float64))
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    left = np.searchsorted(positive_scores, negative_scores, side='left')
    right = np.searchsorted(positive_scores, negative_scores, side='right')
    return float(
        np.mean((left + 0.5 * (right - left)) / len(positive_scores))
    )


def ranking_diagnostics(frame: pd.DataFrame, branches: dict[str, str]) -> pd.DataFrame:
    grouped = frame.groupby('pass_id')['label'].agg(['nunique', 'sum'])
    both_passes = set(grouped.index[grouped['nunique'].to_numpy() == 2])
    all_negative_passes = set(grouped.index[grouped['sum'].to_numpy() == 0])
    global_positive = frame[frame['label'] == 1]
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
        for branch, column in branches.items():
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


def check_known_diagnostics(diagnostics: pd.DataFrame) -> dict:
    expected = {
        'both_class_passes': {
            'raw': 0.397895327920098,
            'normalized': 0.31592142011215407,
            'pass_only': 0.3397101868193982,
        },
        'all_negative_passes': {
            'raw': 0.2158888506627927,
            'normalized': 0.40940528351831446,
            'pass_only': 0.392941627389865,
        },
    }
    checks = {}
    for group, branch_values in expected.items():
        checks[group] = {}
        for branch, value in branch_values.items():
            actual = float(
                diagnostics.loc[
                    (diagnostics['negative_group'] == group)
                    & (diagnostics['branch'] == branch),
                    'negative_score_higher_rate_tie_half',
                ].iloc[0]
            )
            checks[group][branch] = {
                'actual': actual,
                'expected': value,
                'match_rtol_0_atol_1e-12': bool(
                    np.isclose(actual, value, rtol=0.0, atol=1e-12)
                ),
            }
    return checks


def reload_and_recompute(path: Path, expected: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    saved = pd.read_csv(path)
    if list(saved.columns) != list(expected.columns):
        raise ProtocolStop('saved pretransform prediction columns changed')
    if len(saved) != len(expected):
        raise ProtocolStop('saved pretransform prediction row count changed')
    for column in ['feature_row_index', 'label']:
        if not np.array_equal(saved[column].to_numpy(), expected[column].to_numpy()):
            raise ProtocolStop(f'saved pretransform {column} changed')
    if not np.array_equal(saved['pass_id'].astype(str), expected['pass_id'].astype(str)):
        raise ProtocolStop('saved pretransform pass_id changed')
    prob_cols = [
        'raw_probability', 'normalized_probability',
        'pass_only_probability', 'pretransform_only_probability',
    ]
    probabilities = saved[prob_cols].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('saved pretransform probabilities are non-finite')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('saved pretransform probabilities are outside [0, 1]')
    recomputed = {}
    for branch, column in [
        ('raw', 'raw_probability'),
        ('normalized', 'normalized_probability'),
        ('pass_only', 'pass_only_probability'),
        ('pretransform_only', 'pretransform_only_probability'),
    ]:
        recomputed[f'{branch}_average_precision'] = float(
            average_precision_score(saved['label'], saved[column])
        )
        recomputed[f'{branch}_roc_auc'] = float(
            roc_auc_score(saved['label'], saved[column])
        )
    return saved, {
        'row_count': len(saved),
        'probabilities_finite_and_bounded': True,
        'recomputed_metrics': recomputed,
    }


def write_report(path: Path, summary: dict, diagnostics: pd.DataFrame) -> None:
    metrics = summary['global_metrics']
    diag = diagnostics.pivot(
        index='negative_group', columns='branch',
        values='negative_score_higher_rate_tie_half',
    )
    path.write_text(
        f"""# Region 5 2014→2015 前置变换对照

代码核对确认 Raw 与 Pass-only 的前置处理不一致：Raw 直接进入非有限值清理与裁剪；Pass-only 先保留能量类 `log1p`，再进行 pass 居中。本轮新增的 Pretransform-only 保留 `log1p`，取消 pass 居中和位置修正。

2015 年数据已经参与前一轮方法诊断和本轮分支选择，因此不再是未触碰的确认集。

## 全部 221 趟合并

| 分支 | AP | ROC-AUC | 相对 Raw AP |
|---|---:|---:|---:|
| Raw | {metrics['raw']['average_precision']:.15f} | {metrics['raw']['roc_auc']:.15f} | 0 |
| Pretransform-only | {metrics['pretransform_only']['average_precision']:.15f} | {metrics['pretransform_only']['roc_auc']:.15f} | {summary['deltas_minus_raw']['pretransform_only']['average_precision']:+.15f} |
| Pass-only | {metrics['pass_only']['average_precision']:.15f} | {metrics['pass_only']['roc_auc']:.15f} | {summary['deltas_minus_raw']['pass_only']['average_precision']:+.15f} |
| 完整归一化 | {metrics['normalized']['average_precision']:.15f} | {metrics['normalized']['roc_auc']:.15f} | {summary['deltas_minus_raw']['normalized']['average_precision']:+.15f} |

## 排序诊断

同分计半，数值越低越好；双类趟车使用同一 154 趟中的正窗口，全负趟车使用全部正窗口。

| 负窗口来源 | Raw | Pretransform-only | Pass-only | 完整归一化 |
|---|---:|---:|---:|---:|
| 双类趟车 | {diag.loc['both_class_passes', 'raw']:.12f} | {diag.loc['both_class_passes', 'pretransform_only']:.12f} | {diag.loc['both_class_passes', 'pass_only']:.12f} | {diag.loc['both_class_passes', 'normalized']:.12f} |
| 全负趟车 | {diag.loc['all_negative_passes', 'raw']:.12f} | {diag.loc['all_negative_passes', 'pretransform_only']:.12f} | {diag.loc['all_negative_passes', 'pass_only']:.12f} | {diag.loc['all_negative_passes', 'normalized']:.12f} |

这仍是排序诊断，不是固定阈值误报率，也不是 AP 的可加因果分解。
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
        'cross_year_predictions': SOURCE_RUN_DIR / 'test_window_predictions.csv',
        'pass_only_predictions': PASS_ONLY_RUN_DIR / 'test_window_predictions_pass_only.csv',
        'cross_year_summary': SOURCE_RUN_DIR / 'summary.json',
        'cross_year_manifest': SOURCE_RUN_DIR / 'run_manifest.json',
        'pass_only_summary': PASS_ONLY_RUN_DIR / 'summary.json',
        'features': FEATURE_PATH,
        'labels': LABEL_PATH,
    }
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Region 5 2014->2015 pretransform-only control: preserve feature '
            'type handling and energy log1p; no pass centering; no location '
            'correction; reuse verified Raw/full/pass-only predictions'
        ),
        'development_boundary': (
            '2015 was used in prior method diagnosis and branch selection; '
            'this split is not a pristine confirmation set'
        ),
        'source_run_directories': {
            'cross_year': str(SOURCE_RUN_DIR),
            'pass_only': str(PASS_ONLY_RUN_DIR),
        },
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    json_dump(manifest_path, manifest)

    try:
        missing = [str(path) for path in input_paths.values() if not path.exists()]
        if missing:
            raise ProtocolStop(f'missing required input: {missing}')
        hashes_before = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        manifest['input_sha256_before'] = hashes_before
        manifest['code_sha256'] = {
            path.name: sha256_file(path)
            for path in [
                SRC / 'eval_noise_region5_pretransform_only.py',
                SRC / 'eval_noise_region5_pass_only.py',
                SRC / 'eval_noise_single_fold.py',
                SRC / 'eval_noise_module.py',
                SRC / 'noise_module.py',
            ]
        }
        json_dump(manifest_path, manifest)

        print('[1/7] loading source predictions and current inputs', flush=True)
        cross_pred = pd.read_csv(input_paths['cross_year_predictions'])
        pass_pred = pd.read_csv(input_paths['pass_only_predictions'])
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
        base_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'normalized_probability',
        ]
        validate_prediction_table(
            cross_pred, test_idx, test_frame, y_test,
            base_columns, ['raw_probability', 'normalized_probability'],
        )
        pass_columns = base_columns + ['pass_only_probability']
        validate_prediction_table(
            pass_pred, test_idx, test_frame, y_test,
            pass_columns,
            ['raw_probability', 'normalized_probability', 'pass_only_probability'],
        )
        if not np.array_equal(
            cross_pred[['raw_probability', 'normalized_probability']].to_numpy(),
            pass_pred[['raw_probability', 'normalized_probability']].to_numpy(),
        ):
            raise ProtocolStop('Raw/full probabilities differ between source runs')
        print(
            f'[2/7] fixed source rows: train={len(train_idx)} test={len(test_idx)} '
            f'test_passes={cross_pred["pass_id"].nunique()}', flush=True,
        )

        print('[3/7] applying pretransform-only branch', flush=True)
        pre_train_frame, pre_protocol = pretransform_only(train_frame, cols)
        pre_test_frame, pre_test_protocol = pretransform_only(test_frame, cols)
        if pre_protocol['pass_centering_applied'] or pre_test_protocol['location_statistics_applied']:
            raise ProtocolStop('pretransform-only branch applied forbidden centering')
        if not pre_train_frame.index.equals(train_frame.index) or not pre_test_frame.index.equals(test_frame.index):
            raise ProtocolStop('pretransform-only transform changed row indices')
        print('[4/7] fitting the single pretransform-only model', flush=True)
        pre_train, pre_train_cleaning = clean_features(pre_train_frame, cols)
        pre_test, pre_test_cleaning = clean_features(pre_test_frame, cols)
        pre_probability, model_params = fit_predict(pre_train, y_train, pre_test)

        combined = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': test_frame['pass_id'].astype(str).to_numpy(),
            'center_pos': test_frame['center_pos'].to_numpy(),
            'label': y_test,
            'raw_probability': cross_pred['raw_probability'].to_numpy(),
            'normalized_probability': cross_pred['normalized_probability'].to_numpy(),
            'pass_only_probability': pass_pred['pass_only_probability'].to_numpy(),
            'pretransform_only_probability': pre_probability,
        })
        prediction_path = run_dir / 'test_window_predictions_pretransform_only.csv'
        combined.to_csv(prediction_path, index=False)
        print('[5/7] reloading new prediction CSV and recomputing metrics', flush=True)
        reloaded, csv_recheck = reload_and_recompute(prediction_path, combined)
        branches = {
            'raw': 'raw_probability',
            'pretransform_only': 'pretransform_only_probability',
            'pass_only': 'pass_only_probability',
            'normalized': 'normalized_probability',
        }
        diagnostics = ranking_diagnostics(reloaded, branches)
        diagnostic_checks = check_known_diagnostics(diagnostics)
        if not all(
            item['match_rtol_0_atol_1e-12']
            for group in diagnostic_checks.values()
            for item in group.values()
        ):
            raise ProtocolStop('existing ranking diagnostics did not reproduce')
        diagnostics_path = run_dir / 'ranking_diagnostics.csv'
        diagnostics.to_csv(diagnostics_path, index=False, float_format='%.17g')

        recomputed = csv_recheck['recomputed_metrics']
        global_metrics = {}
        for branch in branches:
            global_metrics[branch] = {
                'average_precision': recomputed[f'{branch}_average_precision'],
                'roc_auc': recomputed[f'{branch}_roc_auc'],
            }
        raw_ap = global_metrics['raw']['average_precision']
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'development_boundary': manifest['development_boundary'],
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'feature_count': len(cols),
            'train_window_count': len(train_idx),
            'test_window_count': len(test_idx),
            'test_pass_count': int(cross_pred['pass_id'].nunique()),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'label_stats_all_years': label_stats,
            'model_parameters': model_params,
            'global_metrics': global_metrics,
            'deltas_minus_raw': {
                branch: {
                    'average_precision': global_metrics[branch]['average_precision'] - raw_ap,
                    'roc_auc': global_metrics[branch]['roc_auc'] - global_metrics['raw']['roc_auc'],
                }
                for branch in ['pretransform_only', 'pass_only', 'normalized']
            },
            'pretransform_only_protocol': {
                'train': pre_protocol,
                'test': pre_test_protocol,
                'pass_centering_applied': False,
                'location_statistics_estimated': False,
                'location_statistics_applied': False,
            },
            'feature_cleaning': {
                'pretransform_only_train': pre_train_cleaning,
                'pretransform_only_test': pre_test_cleaning,
            },
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'known_ranking_diagnostic_checks': diagnostic_checks,
            'csv_recheck': csv_recheck,
            'prediction_csv': str(prediction_path),
            'ranking_diagnostics_csv': str(diagnostics_path),
        }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'PRETRANSFORM_ONLY_REPORT_CN.md'
        write_report(report_path, summary, diagnostics)
        hashes_after = {
            name: sha256_file(path) for name, path in input_paths.items()
        }
        if hashes_before != hashes_after:
            raise ProtocolStop('source/input SHA-256 changed during run')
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
            'global_metrics': global_metrics,
            'deltas_minus_raw': summary['deltas_minus_raw'],
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[7/7] pretransform-only control completed; stopping at review node', flush=True)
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
