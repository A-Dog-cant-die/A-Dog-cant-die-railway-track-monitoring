"""Audit a frozen Region 5 position-history baseline.

The baseline uses only 2014 training labels grouped by round(center_pos, 1):
the score for a seen 2015 position is its 2014 positive-label proportion, and
the score for an unseen position is the global 2014 positive proportion.
No model is trained and no 2015 label is used to construct a score.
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
from sklearn.metrics import average_precision_score, roc_auc_score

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
from noise_module import cochlear_cols


REFERENCE_RUN_DIR = (
    WS / 'experiments/results/e8_region5_raw_relative_seed_stability/run_20260912_132311'
)
REFERENCE_PREDICTION = REFERENCE_RUN_DIR / 'predictions/seed_42.csv'
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_position_history_baseline'
TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
EXPECTED_TEST_ROWS = 47613
EXPECTED_TEST_PASSES = 221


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
    both_passes = set(grouped.index[grouped['nunique'] == 2])
    all_negative_passes = set(grouped.index[grouped['sum'] == 0])
    all_positive = frame[frame['label'] == 1]
    rows = []
    for group_name, passes, positive_source in [
        ('both_class_passes', both_passes, 'same_154_passes'),
        ('all_negative_passes', all_negative_passes, 'all_positive_windows'),
    ]:
        negative = frame[
            frame['pass_id'].isin(passes) & (frame['label'] == 0)
        ]
        positive = (
            frame[
                frame['pass_id'].isin(passes) & (frame['label'] == 1)
            ]
            if group_name == 'both_class_passes'
            else all_positive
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


def metrics(frame: pd.DataFrame, branches: dict[str, str]) -> dict:
    return {
        branch: {
            'average_precision': float(
                average_precision_score(frame['label'], frame[column])
            ),
            'roc_auc': float(roc_auc_score(frame['label'], frame[column])),
        }
        for branch, column in branches.items()
    }


def validate_saved_predictions(path: Path, expected: pd.DataFrame):
    saved = pd.read_csv(path)
    if list(saved.columns) != list(expected.columns):
        raise ProtocolStop('saved baseline prediction columns changed')
    if len(saved) != len(expected):
        raise ProtocolStop('saved baseline prediction row count changed')
    for column in ['feature_row_index', 'label']:
        if not np.array_equal(saved[column].to_numpy(), expected[column].to_numpy()):
            raise ProtocolStop(f'saved baseline {column} changed')
    for column in ['pass_id', 'center_pos', 'position_key']:
        if not np.array_equal(
            saved[column].astype(str).to_numpy(),
            expected[column].astype(str).to_numpy(),
        ):
            raise ProtocolStop(f'saved baseline {column} changed')
    probability_columns = [
        'position_history_probability',
        'raw_probability',
        'raw_plus_pass_relative_probability',
    ]
    probability_values = saved[probability_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probability_values).all():
        raise ProtocolStop('saved probabilities contain non-finite values')
    if ((probability_values < 0.0) | (probability_values > 1.0)).any():
        raise ProtocolStop('saved probabilities are outside [0, 1]')
    return saved, metrics(
        saved,
        {
            'position_history': 'position_history_probability',
            'raw': 'raw_probability',
            'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
        },
    )


def write_report(path: Path, summary: dict, coverage: pd.DataFrame) -> None:
    metric_rows = []
    for branch, values in summary['global_metrics'].items():
        metric_rows.append(
            f"| {branch} | {values['average_precision']:.15f} | "
            f"{values['roc_auc']:.15f} | "
            f"{summary['deltas_minus_position_history'][branch]['average_precision']:+.15f} |"
        )
    coverage_rows = []
    for _, row in coverage.iterrows():
        coverage_rows.append(
            f"| {row['coverage_group']} | {int(row['unique_position_count'])} | "
            f"{int(row['window_count'])} | {int(row['positive_windows'])} | "
            f"{int(row['negative_windows'])} | {row['positive_rate']:.15f} |"
        )
    text = f"""# Region 5 position-history baseline

\\u8bc4\\u5206\\u4ec5\\u4f7f\\u7528 2014 \\u8bad\\u7ec3\\u7a97\\u53e3\\uff0c\\u6309 `round(center_pos, 1)` \\u8ba1\\u7b97\\u4f4d\\u7f6e\\u6b63\\u4f8b\\u6bd4\\u4f8b\\u3002\\u672a\\u89c1\\u4f4d\\u7f6e\\u4f7f\\u7528 2014 \\u5168\\u4f53\\u6b63\\u4f8b\\u6bd4\\u4f8b\\u3002\\u4e0d\\u4f7f\\u7528 2015 \\u6807\\u7b7e\\u6784\\u9020\\u8bc4\\u5206\\u3002

| \\u5206\\u652f | AP | ROC-AUC | \\u76f8\\u5bf9\\u4f4d\\u7f6e\\u5386\\u53f2 AP |
|---|---:|---:|---:|
{chr(10).join(metric_rows)}

## \\u4f4d\\u7f6e\\u8986\\u76d6

| \\u5206\\u7ec4 | \\u4f4d\\u7f6e\\u6570 | \\u7a97\\u53e3\\u6570 | \\u6b63\\u7a97\\u53e3 | \\u8d1f\\u7a97\\u53e3 | \\u6b63\\u4f8b\\u6bd4 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(coverage_rows)}

## \\u89e3\\u91ca\\u8fb9\\u754c

\\u8be5\\u5206\\u6570\\u662f\\u8bad\\u7ec3\\u671f\\u4f4d\\u7f6e\\u5173\\u8054\\u9891\\u7387\\uff0c\\u4e0d\\u662f\\u6821\\u51c6\\u540e\\u7684\\u7ef4\\u4fee\\u6982\\u7387\\u3002\\u672c\\u8f6e\\u4e0d\\u5c06\\u4f4d\\u7f6e\\u5206\\u6570\\u62fc\\u5165\\u4efb\\u4f55\\u632f\\u52a8\\u6a21\\u578b\\u3002"""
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
        'reference_predictions': REFERENCE_PREDICTION,
        'reference_manifest': REFERENCE_RUN_DIR / 'run_manifest.json',
        'reference_summary': REFERENCE_RUN_DIR / 'summary.json',
    }
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Region 5 2014->2015 position-history baseline; position key '
            'round(center_pos, 1); seen positions use 2014 positive proportion; '
            'unseen positions use global 2014 positive proportion'
        ),
        'no_training': True,
        'development_boundary': (
            '2015 was used in prior method development and diagnostic selection; '
            'this split is not a pristine confirmation set'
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
            raise ProtocolStop(f'missing input: {missing}')
        hashes_before = {name: sha256_file(path) for name, path in input_paths.items()}
        manifest['input_sha256_before'] = hashes_before
        manifest['code_sha256'] = {
            name: sha256_file(SRC / name)
            for name in [
                'audit_region5_position_history_baseline.py',
                'eval_noise_single_fold.py',
                'eval_noise_module.py',
                'noise_module.py',
            ]
        }
        json_dump(manifest_path, manifest)

        print('[1/6] loading Region 5 inputs and seed-42 reference', flush=True)
        features = pd.read_parquet(FEATURE_PATH)
        labels = pd.read_csv(LABEL_PATH)
        validate_input_keys(features)
        cols = cochlear_cols(features)
        if len(cols) != 846:
            raise ProtocolStop(f'expected 846 feature columns, found {len(cols)}')
        all_idx, y, label_stats = label_audit(features, labels)
        pass_ids = features['pass_id'].astype(str).to_numpy()[all_idx]
        years = np.asarray([value[:4] for value in pass_ids], dtype=object)
        train_mask = years == TRAIN_YEAR
        test_mask = years == TEST_YEAR
        train_idx = all_idx[train_mask]
        test_idx = all_idx[test_mask]
        y_train = y[train_mask]
        y_test = y[test_mask]
        if len(test_idx) != EXPECTED_TEST_ROWS:
            raise ProtocolStop(f'expected {EXPECTED_TEST_ROWS} test rows, found {len(test_idx)}')
        if len(np.unique(pass_ids[test_mask])) != EXPECTED_TEST_PASSES:
            raise ProtocolStop('unexpected 2015 test pass count')
        if label_stats['negative_sampling_triggered']:
            raise ProtocolStop('negative sampling was triggered')

        reference = pd.read_csv(REFERENCE_PREDICTION)
        reference_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'raw_plus_pass_relative_probability',
        ]
        if not set(reference_columns).issubset(reference.columns):
            raise ProtocolStop('reference prediction columns are incomplete')
        reference = reference[reference_columns].copy()
        expected_keys = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': features.iloc[test_idx]['pass_id'].astype(str).to_numpy(),
            'center_pos': features.iloc[test_idx]['center_pos'].to_numpy(),
            'label': y_test,
        })
        for column in ['feature_row_index', 'label']:
            if not np.array_equal(reference[column].to_numpy(), expected_keys[column].to_numpy()):
                raise ProtocolStop(f'reference {column} differs from current inputs')
        for column in ['pass_id', 'center_pos']:
            if not np.array_equal(reference[column].astype(str).to_numpy(), expected_keys[column].astype(str).to_numpy()):
                raise ProtocolStop(f'reference {column} differs from current inputs')
        print(
            f'[2/6] fixed split: train={len(train_idx)} test={len(test_idx)} '
            f'test_passes={len(np.unique(pass_ids[test_mask]))}', flush=True,
        )

        print('[3/6] constructing position-history scores from 2014 labels', flush=True)
        train_positions = features.iloc[train_idx]['center_pos'].round(1).to_numpy()
        test_positions = features.iloc[test_idx]['center_pos'].round(1).to_numpy()
        train_stats = pd.DataFrame({
            'position_key': train_positions,
            'label': y_train,
        }).groupby('position_key', sort=True)['label'].agg(['sum', 'count'])
        position_rate = train_stats['sum'] / train_stats['count']
        global_rate = float(y_train.mean())
        test_score = pd.Series(test_positions).map(position_rate)
        seen = test_score.notna().to_numpy()
        test_score = test_score.fillna(global_rate).to_numpy(dtype=np.float64)
        if not np.isfinite(test_score).all():
            raise ProtocolStop('position-history score contains non-finite values')
        if not np.array_equal(
            test_score[~seen], np.full((~seen).sum(), global_rate)
        ):
            raise ProtocolStop('unseen positions were not assigned global training rate')

        expected = expected_keys.copy()
        expected['position_key'] = test_positions
        expected['position_seen_in_train'] = seen
        expected['position_history_probability'] = test_score
        expected['raw_probability'] = reference['raw_probability'].to_numpy()
        expected['raw_plus_pass_relative_probability'] = reference['raw_plus_pass_relative_probability'].to_numpy()
        expected = expected[
            [
                'feature_row_index', 'pass_id', 'center_pos', 'position_key',
                'position_seen_in_train', 'label',
                'position_history_probability', 'raw_probability',
                'raw_plus_pass_relative_probability',
            ]
        ]
        prediction_path = run_dir / 'position_history_baseline_predictions.csv'
        expected.to_csv(prediction_path, index=False)
        print('[4/6] reloading all-window scores and recomputing metrics', flush=True)
        saved, global_metrics = validate_saved_predictions(prediction_path, expected)
        branches = {
            'position_history': 'position_history_probability',
            'raw': 'raw_probability',
            'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
        }
        diagnostics = ranking_diagnostics(saved, branches)
        diagnostics.to_csv(run_dir / 'ranking_diagnostics.csv', index=False, float_format='%.17g')
        coverage_rows = []
        for group_name, mask in [
            ('seen_in_2014', saved['position_seen_in_train'].astype(bool).to_numpy()),
            ('unseen_in_2014', ~saved['position_seen_in_train'].astype(bool).to_numpy()),
        ]:
            subset = saved.loc[mask]
            coverage_rows.append({
                'coverage_group': group_name,
                'unique_position_count': int(subset['position_key'].nunique()),
                'window_count': int(len(subset)),
                'positive_windows': int(subset['label'].sum()),
                'negative_windows': int((subset['label'] == 0).sum()),
                'positive_rate': float(subset['label'].mean()) if len(subset) else np.nan,
            })
        coverage = pd.DataFrame(coverage_rows)
        coverage.to_csv(run_dir / 'position_coverage.csv', index=False, float_format='%.17g')

        print('[5/6] checking input hashes and writing summary', flush=True)
        hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
        if hashes_before != hashes_after:
            raise ProtocolStop('input SHA-256 changed during baseline audit')
        position_ap = global_metrics['position_history']['average_precision']
        position_roc = global_metrics['position_history']['roc_auc']
        deltas = {
            branch: {
                'average_precision': values['average_precision'] - position_ap,
                'roc_auc': values['roc_auc'] - position_roc,
            }
            for branch, values in global_metrics.items()
        }
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'development_boundary': manifest['development_boundary'],
            'no_training': True,
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'position_key_rule': 'round(center_pos, 1)',
            'train_window_count': int(len(train_idx)),
            'test_window_count': int(len(test_idx)),
            'test_pass_count': int(len(np.unique(pass_ids[test_mask]))),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'train_global_positive_rate': global_rate,
            'train_unique_position_count': int(len(position_rate)),
            'test_unique_position_count': int(len(np.unique(test_positions))),
            'test_seen_position_count': int(np.unique(test_positions[seen]).size),
            'test_unseen_position_count': int(np.unique(test_positions[~seen]).size),
            'unseen_score_rule': 'global 2014 training positive rate',
            'label_stats': label_stats,
            'global_metrics': global_metrics,
            'deltas_minus_position_history': deltas,
            'ranking_diagnostics': diagnostics.to_dict(orient='records'),
            'coverage': coverage.to_dict(orient='records'),
            'csv_recheck': {
                'metrics_recomputed_from_saved_csv': True,
                'probabilities_finite_and_bounded': True,
                'rows_and_keys_match_before_save': True,
            },
            'input_sha256_before': hashes_before,
            'input_sha256_after': hashes_after,
        }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'POSITION_HISTORY_BASELINE_REPORT_CN.md'
        write_report(report_path, summary, coverage)
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.time() - started,
            'input_sha256_after': hashes_after,
            'outputs': {
                'prediction_csv': str(prediction_path),
                'summary_json': str(summary_path),
                'coverage_csv': str(run_dir / 'position_coverage.csv'),
                'ranking_diagnostics_csv': str(run_dir / 'ranking_diagnostics.csv'),
                'report_markdown': str(report_path),
                'run_log': str(log_path),
            },
        })
        json_dump(manifest_path, manifest)
        print('[6/6] position-history baseline completed; stopping at review node', flush=True)
        print(json.dumps({
            'run_directory': str(run_dir),
            'global_metrics': global_metrics,
            'deltas_minus_position_history': deltas,
            'coverage': coverage.to_dict(orient='records'),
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
