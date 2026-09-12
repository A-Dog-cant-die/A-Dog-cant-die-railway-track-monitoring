"""Run the fixed 25-fold Region 5 E8 Raw/normalization comparison.

The fold list is read from the completed single-fold run manifest.  This file
does not regenerate or reorder candidate folds.  Each fold creates a fresh
NoiseNormalizer, StandardScaler, and XGBoost model for both branches, writes
its prediction CSV and metrics JSON, then reloads both artifacts before the
fold is accepted.

The script supports a one-fold preflight and resume so that the first fixed
fold can be checked against the already independently verified single-fold
artifact before the remaining folds are started:

    python eval_noise_region5_lopo.py --max-folds 1 --run-dir <new-dir>
    python eval_noise_region5_lopo.py --run-dir <same-dir>
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval_noise_single_fold import (
    FEATURE_PATH,
    LABEL_PATH,
    OUTPUT_ROOT,
    ProtocolStop,
    SRC,
    WS,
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
from noise_module import NoiseNormalizer, cochlear_cols


LOPO_OUTPUT_ROOT = WS / 'experiments/results/e8_region5_lopo'
EXPECTED_FOLDS = 25
CLIP_LIMIT = 1e8


def json_dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
    )


def json_load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--single-manifest', type=Path, default=None,
        help='completed single-fold run_manifest.json used to freeze candidates',
    )
    parser.add_argument(
        '--run-dir', type=Path, default=None,
        help='output directory; reuse it to resume a partial run',
    )
    parser.add_argument(
        '--max-folds', type=int, default=EXPECTED_FOLDS,
        help='number of fixed folds to process in this invocation (default: 25)',
    )
    return parser.parse_args()


def find_single_manifest() -> Path:
    candidates = []
    for path in sorted(
        (WS / 'experiments/results/e8_single_fold').glob('run_*/run_manifest.json'),
        reverse=True,
    ):
        try:
            if json_load(path).get('status') == 'completed':
                candidates.append(path)
        except (OSError, json.JSONDecodeError):
            continue
    if len(candidates) != 1:
        raise ProtocolStop(
            'expected exactly one completed single-fold manifest; '
            f'found {len(candidates)}; pass --single-manifest explicitly'
        )
    return candidates[0]


def frame_digest(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    import hashlib
    return hashlib.sha256(values.tobytes()).hexdigest()


def metric_values(payload: dict) -> dict:
    return {
        'raw_average_precision': float(payload['raw']['average_precision']),
        'raw_roc_auc': float(payload['raw']['roc_auc']),
        'normalized_average_precision': float(payload['normalized']['average_precision']),
        'normalized_roc_auc': float(payload['normalized']['roc_auc']),
    }


def assert_metric_match(actual: dict, expected: dict, context: str) -> None:
    for key in expected:
        if not np.isclose(actual[key], expected[key], rtol=0.0, atol=1e-12):
            raise ProtocolStop(
                f'{context}: {key} mismatch: actual={actual[key]!r}, '
                f'expected={expected[key]!r}'
            )


def verify_prediction_csv(
    prediction_path: Path,
    expected_row_indices: np.ndarray,
    expected_frame: pd.DataFrame,
    expected_labels: np.ndarray,
    expected_metrics: dict,
) -> dict:
    """Reload and validate one saved prediction CSV independently."""
    saved = pd.read_csv(prediction_path)
    expected_columns = [
        'feature_row_index', 'pass_id', 'center_pos', 'label',
        'raw_probability', 'normalized_probability',
    ]
    if list(saved.columns) != expected_columns:
        raise ProtocolStop(f'{prediction_path.name}: prediction columns mismatch')
    if len(saved) != len(expected_row_indices):
        raise ProtocolStop(f'{prediction_path.name}: prediction row count mismatch')
    if not saved['feature_row_index'].is_unique:
        raise ProtocolStop(f'{prediction_path.name}: duplicate window identifiers')
    if not np.array_equal(saved['feature_row_index'].to_numpy(), expected_row_indices):
        raise ProtocolStop(f'{prediction_path.name}: window identifiers changed')
    if not np.array_equal(saved['label'].to_numpy(), expected_labels):
        raise ProtocolStop(f'{prediction_path.name}: labels changed')
    if not np.array_equal(
        saved['pass_id'].astype(str).to_numpy(),
        expected_frame['pass_id'].astype(str).to_numpy(),
    ):
        raise ProtocolStop(f'{prediction_path.name}: pass_id order changed')
    if not np.array_equal(
        saved['center_pos'].to_numpy(dtype=np.float64),
        expected_frame['center_pos'].to_numpy(dtype=np.float64),
    ):
        raise ProtocolStop(f'{prediction_path.name}: center_pos order changed')

    probabilities = saved[['raw_probability', 'normalized_probability']].to_numpy()
    if not np.isfinite(probabilities).all():
        raise ProtocolStop(f'{prediction_path.name}: non-finite probability')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop(f'{prediction_path.name}: probability outside [0, 1]')

    recalculated = {
        'raw_average_precision': float(
            __import__('sklearn.metrics', fromlist=['average_precision_score'])
            .average_precision_score(saved['label'], saved['raw_probability'])
        ),
        'raw_roc_auc': float(
            __import__('sklearn.metrics', fromlist=['roc_auc_score'])
            .roc_auc_score(saved['label'], saved['raw_probability'])
        ),
        'normalized_average_precision': float(
            __import__('sklearn.metrics', fromlist=['average_precision_score'])
            .average_precision_score(saved['label'], saved['normalized_probability'])
        ),
        'normalized_roc_auc': float(
            __import__('sklearn.metrics', fromlist=['roc_auc_score'])
            .roc_auc_score(saved['label'], saved['normalized_probability'])
        ),
    }
    assert_metric_match(recalculated, expected_metrics, prediction_path.name)
    return {
        'row_count': int(len(saved)),
        'label_positive_count': int(saved['label'].sum()),
        'label_negative_count': int((saved['label'] == 0).sum()),
        'probabilities_finite': True,
        'metrics_match_atol_1e-12': True,
        'recalculated_metrics': recalculated,
    }


def verify_metrics_json(metrics_path: Path, expected_metrics: dict) -> dict:
    payload = json_load(metrics_path)
    if payload.get('status') != 'completed':
        raise ProtocolStop(f'{metrics_path.name}: status is not completed')
    assert_metric_match(metric_values(payload), expected_metrics, metrics_path.name)
    return payload


def fold_row(payload: dict) -> dict:
    row = {
        'fold_index': payload['fold_index'],
        'test_pass_id': payload['test_pass_id'],
        'train_window_count': payload['train_window_count'],
        'test_window_count': payload['test_window_count'],
        'train_positive_windows': payload['train_positive_windows'],
        'train_negative_windows': payload['train_negative_windows'],
        'test_positive_windows': payload['test_positive_windows'],
        'test_negative_windows': payload['test_negative_windows'],
        'test_positive_rate': payload['test_positive_rate'],
        'raw_ap': payload['raw']['average_precision'],
        'normalized_ap': payload['normalized']['average_precision'],
        'delta_ap_normalized_minus_raw': payload[
            'paired_difference_normalized_minus_raw'
        ]['average_precision'],
        'raw_roc_auc': payload['raw']['roc_auc'],
        'normalized_roc_auc': payload['normalized']['roc_auc'],
        'delta_roc_auc_normalized_minus_raw': payload[
            'paired_difference_normalized_minus_raw'
        ]['roc_auc'],
        'train_location_coverage': payload['location_coverage']['train'][
            'location_coverage'
        ],
        'test_location_coverage': payload['location_coverage']['test'][
            'location_coverage'
        ],
        'train_unseen_location_count': payload['location_coverage']['train'][
            'unseen_location_count'
        ],
        'test_unseen_location_count': payload['location_coverage']['test'][
            'unseen_location_count'
        ],
        'location_state_frozen': payload['location_state_frozen'],
        'csv_recheck_passed': payload['csv_recheck']['metrics_match_atol_1e-12'],
    }
    for branch in ['raw_train', 'raw_test', 'normalized_train', 'normalized_test']:
        cleaning = payload['feature_cleaning'][branch]
        row[f'{branch}_nonfinite_values_replaced'] = cleaning[
            'nonfinite_values_replaced'
        ]
        row[f'{branch}_finite_values_clipped'] = cleaning[
            'finite_values_clipped'
        ]
    row['elapsed_seconds'] = payload['elapsed_seconds']
    return row


def write_fold_table(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).sort_values('fold_index').to_csv(path, index=False)


def write_summary(rows: list[dict], path: Path, status: str, manifest: dict) -> None:
    if not rows:
        return
    table = pd.DataFrame(rows).sort_values('fold_index')
    deltas_ap = table['delta_ap_normalized_minus_raw']
    deltas_roc = table['delta_roc_auc_normalized_minus_raw']
    summary = {
        'status': status,
        'protocol': manifest['protocol'],
        'completed_fold_count': int(len(table)),
        'target_fold_count': EXPECTED_FOLDS,
        'test_passes_in_order': table['test_pass_id'].tolist(),
        'primary_metric': 'mean of per-fold average_precision values',
        'raw_mean_ap': float(table['raw_ap'].mean()),
        'normalized_mean_ap': float(table['normalized_ap'].mean()),
        'mean_delta_ap_normalized_minus_raw': float(deltas_ap.mean()),
        'raw_mean_roc_auc': float(table['raw_roc_auc'].mean()),
        'normalized_mean_roc_auc': float(table['normalized_roc_auc'].mean()),
        'mean_delta_roc_auc_normalized_minus_raw': float(deltas_roc.mean()),
        'ap_fold_counts': {
            'improved': int((deltas_ap > 0.0).sum()),
            'tie': int((deltas_ap == 0.0).sum()),
            'declined': int((deltas_ap < 0.0).sum()),
        },
        'roc_auc_fold_counts': {
            'improved': int((deltas_roc > 0.0).sum()),
            'tie': int((deltas_roc == 0.0).sum()),
            'declined': int((deltas_roc < 0.0).sum()),
        },
        'statistical_significance_test': 'not performed by protocol',
        'fold_table': str(path.parent / 'per_fold_metrics.csv'),
    }
    json_dump(path, summary)


def load_and_validate_protocol(single_manifest_path: Path):
    single_manifest = json_load(single_manifest_path)
    if single_manifest.get('status') != 'completed':
        raise ProtocolStop('single-fold manifest is not completed')
    single_metrics_path = Path(single_manifest['metrics_json'])
    single_metrics = json_load(single_metrics_path)
    if single_metrics.get('status') != 'completed':
        raise ProtocolStop('single-fold metrics are not completed')

    current_input_hashes = {
        'features_region5_cochlear_v3.parquet': sha256_file(FEATURE_PATH),
        'labels_strict60_region5.csv': sha256_file(LABEL_PATH),
    }
    if current_input_hashes != single_manifest['input_sha256']:
        raise ProtocolStop('input SHA-256 does not match the verified single-fold run')
    for filename in ['eval_noise_module.py', 'noise_module.py']:
        current = sha256_file(SRC / filename)
        expected = single_manifest['code_sha256'][filename]
        if current != expected:
            raise ProtocolStop(f'{filename} SHA-256 changed since single-fold run')

    candidates = [str(p) for p in single_manifest['data']['candidate_passes']]
    if len(candidates) != EXPECTED_FOLDS or len(set(candidates)) != EXPECTED_FOLDS:
        raise ProtocolStop('single-fold manifest does not contain exactly 25 unique candidates')
    return single_manifest, single_metrics, candidates, current_input_hashes


def process_fold(
    fold_index: int,
    test_pass: str,
    feat_df: pd.DataFrame,
    all_idx: np.ndarray,
    y: np.ndarray,
    cols: list[str],
    run_dir: Path,
    single_metrics: dict,
) -> dict:
    started = time.time()
    pass_keys = feat_df['pass_id'].astype(str).to_numpy()[all_idx]
    test_mask = pass_keys == test_pass
    test_idx = all_idx[test_mask]
    train_idx = all_idx[~test_mask]
    y_test = y[test_mask]
    y_train = y[~test_mask]

    all_test_rows = np.flatnonzero(feat_df['pass_id'].astype(str).to_numpy() == test_pass)
    if set(test_idx.tolist()) != set(all_test_rows.tolist()):
        raise ProtocolStop(f'fold {fold_index}: test pass is not complete')
    train_passes = set(feat_df['pass_id'].astype(str).to_numpy()[train_idx].tolist())
    if test_pass in train_passes:
        raise ProtocolStop(f'fold {fold_index}: train/test pass overlap')
    if y_test.sum() <= 0 or (y_test == 0).sum() <= 0:
        raise ProtocolStop(f'fold {fold_index}: test pass does not contain both labels')

    frame_cols = ['pass_id', 'center_pos', *cols]
    train_frame = feat_df.iloc[train_idx][frame_cols].copy()
    test_frame = feat_df.iloc[test_idx][frame_cols].copy()

    raw_train, raw_train_cleaning = clean_features(train_frame, cols)
    raw_test, raw_test_cleaning = clean_features(test_frame, cols)
    raw_probability, model_params = fit_predict(raw_train, y_train, raw_test)
    raw_result = branch_metrics(y_test, raw_probability)

    normalizer = NoiseNormalizer().fit(train_frame, cols)
    location_state_before = normalizer.location_medians_.copy(deep=True)
    location_digest_before = frame_digest(location_state_before)
    normalized_train_frame, train_report = normalizer.transform(
        train_frame, return_report=True
    )
    normalized_test_frame, test_report = normalizer.transform(
        test_frame, return_report=True
    )
    try:
        pd.testing.assert_frame_equal(
            normalizer.location_medians_, location_state_before
        )
    except AssertionError as exc:
        raise ProtocolStop(
            f'fold {fold_index}: location statistics changed during transform: {exc}'
        ) from exc
    location_digest_after = frame_digest(normalizer.location_medians_)
    if location_digest_before != location_digest_after:
        raise ProtocolStop(f'fold {fold_index}: location digest changed')
    if not normalized_train_frame.index.equals(train_frame.index):
        raise ProtocolStop(f'fold {fold_index}: training index changed')
    if not normalized_test_frame.index.equals(test_frame.index):
        raise ProtocolStop(f'fold {fold_index}: testing index changed')

    norm_train, norm_train_cleaning = clean_features(normalized_train_frame, cols)
    norm_test, norm_test_cleaning = clean_features(normalized_test_frame, cols)
    norm_probability, _ = fit_predict(norm_train, y_train, norm_test)
    norm_result = branch_metrics(y_test, norm_probability)

    predictions = pd.DataFrame({
        'feature_row_index': test_idx,
        'pass_id': test_frame['pass_id'].to_numpy(),
        'center_pos': test_frame['center_pos'].to_numpy(),
        'label': y_test,
        'raw_probability': raw_probability,
        'normalized_probability': norm_probability,
    })
    if not np.isfinite(
        predictions[['raw_probability', 'normalized_probability']].to_numpy()
    ).all():
        raise ProtocolStop(f'fold {fold_index}: non-finite predictions')

    prediction_dir = run_dir / 'predictions'
    metrics_dir = run_dir / 'fold_metrics'
    prediction_dir.mkdir(exist_ok=True)
    metrics_dir.mkdir(exist_ok=True)
    prediction_path = prediction_dir / f'fold_{fold_index:02d}_{test_pass}_predictions.csv'
    metrics_path = metrics_dir / f'fold_{fold_index:02d}_{test_pass}_metrics.json'
    predictions.to_csv(prediction_path, index=False)

    expected_metrics = {
        'raw_average_precision': raw_result['average_precision'],
        'raw_roc_auc': raw_result['roc_auc'],
        'normalized_average_precision': norm_result['average_precision'],
        'normalized_roc_auc': norm_result['roc_auc'],
    }
    csv_recheck = verify_prediction_csv(
        prediction_path, test_idx, test_frame, y_test, expected_metrics
    )

    payload = {
        'status': 'completed',
        'fold_index': fold_index,
        'test_pass_id': test_pass,
        'train_window_count': int(len(train_idx)),
        'test_window_count': int(len(test_idx)),
        'train_positive_windows': int(y_train.sum()),
        'train_negative_windows': int((y_train == 0).sum()),
        'test_positive_windows': int(y_test.sum()),
        'test_negative_windows': int((y_test == 0).sum()),
        'test_positive_rate': float(y_test.mean()),
        'feature_count': len(cols),
        'raw': raw_result,
        'normalized': norm_result,
        'paired_difference_normalized_minus_raw': {
            'average_precision': norm_result['average_precision'] - raw_result['average_precision'],
            'roc_auc': norm_result['roc_auc'] - raw_result['roc_auc'],
        },
        'model_parameters': model_params,
        'location_state_frozen': True,
        'location_state_digest_before': location_digest_before,
        'location_state_digest_after': location_digest_after,
        'normalizer_fit_location_count': int(normalizer.fit_location_count_),
        'location_coverage': {
            'train': train_report,
            'test': test_report,
        },
        'feature_cleaning': {
            'raw_train': raw_train_cleaning,
            'raw_test': raw_test_cleaning,
            'normalized_train': norm_train_cleaning,
            'normalized_test': norm_test_cleaning,
        },
        'prediction_csv': str(prediction_path),
        'csv_recheck': csv_recheck,
        'elapsed_seconds': float(time.time() - started),
    }
    json_dump(metrics_path, payload)
    disk_payload = verify_metrics_json(metrics_path, expected_metrics)

    if fold_index == 1:
        assert_metric_match(
            expected_metrics,
            {
                'raw_average_precision': single_metrics['raw']['average_precision'],
                'raw_roc_auc': single_metrics['raw']['roc_auc'],
                'normalized_average_precision': single_metrics['normalized']['average_precision'],
                'normalized_roc_auc': single_metrics['normalized']['roc_auc'],
            },
            'fixed first-fold regression',
        )
        if disk_payload['test_pass_id'] != single_metrics['test_pass_id']:
            raise ProtocolStop('fixed first-fold test_pass_id differs from single-fold run')

    del (
        train_frame, test_frame, raw_train, raw_test, norm_train, norm_test,
        normalized_train_frame, normalized_test_frame, predictions,
        raw_probability, norm_probability, normalizer,
    )
    gc.collect()
    return payload


def main() -> int:
    args = parse_args()
    if args.max_folds < 1 or args.max_folds > EXPECTED_FOLDS:
        raise SystemExit('--max-folds must be between 1 and 25')

    started = time.time()
    single_manifest_path = args.single_manifest or find_single_manifest()
    single_manifest_path = single_manifest_path.resolve()
    single_manifest, single_metrics, candidate_passes, input_hashes = (
        load_and_validate_protocol(single_manifest_path)
    )

    if args.run_dir is None:
        run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')
        run_dir = LOPO_OUTPUT_ROOT / run_id
    else:
        run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / 'run_manifest.json'
    log_path = run_dir / 'run.log'

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, value):
            for stream in self.streams:
                stream.write(value)
                stream.flush()

        def flush(self):
            for stream in self.streams:
                stream.flush()

    log_handle = log_path.open('a', encoding='utf-8')
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(original_stdout, log_handle)
    sys.stderr = _Tee(original_stderr, log_handle)

    manifest = {
        'status': 'started',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': 'Region 5 fixed 25-fold LOPO, full negatives, Raw vs fold-isolated normalization',
        'target_fold_count': EXPECTED_FOLDS,
        'single_fold_manifest': str(single_manifest_path),
        'single_fold_manifest_sha256': sha256_file(single_manifest_path),
        'fixed_candidate_passes': candidate_passes,
        'input_files': {
            'features': str(FEATURE_PATH),
            'labels': str(LABEL_PATH),
        },
        'input_sha256': input_hashes,
        'code_sha256': {
            'eval_noise_region5_lopo.py': sha256_file(SRC / 'eval_noise_region5_lopo.py'),
            'eval_noise_single_fold.py': sha256_file(SRC / 'eval_noise_single_fold.py'),
            'eval_noise_module.py': sha256_file(SRC / 'eval_noise_module.py'),
            'noise_module.py': sha256_file(SRC / 'noise_module.py'),
        },
        'software_versions': software_versions(),
        'git': git_info(),
        'output_directory': str(run_dir),
        'log_file': str(log_path),
    }
    if manifest_path.exists():
        old = json_load(manifest_path)
        for key in ['fixed_candidate_passes', 'input_sha256', 'target_fold_count']:
            if old.get(key) != manifest[key]:
                raise ProtocolStop(f'resume manifest mismatch for {key}')
        manifest.update(old)
        manifest['status'] = 'resuming'
    json_dump(manifest_path, manifest)

    try:
        print(f'[1/4] loading Region 5 data; output={run_dir}', flush=True)
        feat_df = pd.read_parquet(FEATURE_PATH)
        labels_df = pd.read_csv(LABEL_PATH)
        validate_input_keys(feat_df)
        cols = cochlear_cols(feat_df)
        if cols != single_manifest['data']['feature_columns'] or len(cols) != 846:
            raise ProtocolStop('feature columns do not match the verified single-fold run')
        all_idx, y, label_stats = label_audit(feat_df, labels_df)
        if label_stats != single_manifest['data']['label_stats']:
            raise ProtocolStop('label statistics do not match the verified single-fold run')

        pass_keys = feat_df['pass_id'].astype(str).to_numpy()[all_idx]
        for test_pass in candidate_passes:
            mask = pass_keys == test_pass
            if mask.sum() == 0 or y[mask].sum() <= 0 or (y[mask] == 0).sum() <= 0:
                raise ProtocolStop(
                    f'candidate pass {test_pass} no longer has both labels'
                )
        manifest['data'] = {
            'feature_shape': [int(v) for v in feat_df.shape],
            'feature_count': len(cols),
            'label_stats': label_stats,
            'candidate_count': len(candidate_passes),
            'candidate_passes': candidate_passes,
        }
        json_dump(manifest_path, manifest)

        fold_rows = []
        for fold_index, test_pass in enumerate(candidate_passes, start=1):
            metrics_dir = run_dir / 'fold_metrics'
            prediction_dir = run_dir / 'predictions'
            metrics_path = metrics_dir / f'fold_{fold_index:02d}_{test_pass}_metrics.json'
            prediction_path = prediction_dir / f'fold_{fold_index:02d}_{test_pass}_predictions.csv'
            if metrics_path.exists() and prediction_path.exists():
                payload = verify_metrics_json(metrics_path, metric_values(json_load(metrics_path)))
                expected_frame = feat_df.iloc[all_idx[pass_keys == test_pass]][
                    ['pass_id', 'center_pos']
                ]
                expected_labels = y[pass_keys == test_pass]
                csv_recheck = verify_prediction_csv(
                    prediction_path,
                    all_idx[pass_keys == test_pass],
                    expected_frame,
                    expected_labels,
                    metric_values(payload),
                )
                payload['csv_recheck'] = csv_recheck
                if fold_index == 1:
                    assert_metric_match(
                        metric_values(payload),
                        {
                            'raw_average_precision': single_metrics['raw']['average_precision'],
                            'raw_roc_auc': single_metrics['raw']['roc_auc'],
                            'normalized_average_precision': single_metrics['normalized']['average_precision'],
                            'normalized_roc_auc': single_metrics['normalized']['roc_auc'],
                        },
                        'fixed first-fold regression on resume',
                    )
                    if payload['test_pass_id'] != single_metrics['test_pass_id']:
                        raise ProtocolStop(
                            'fixed first-fold test_pass_id differs from single-fold run'
                        )
                print(f'[2/4] fold {fold_index:02d}/25 already verified: {test_pass}', flush=True)
            elif fold_index > args.max_folds:
                break
            else:
                print(f'[2/4] running fold {fold_index:02d}/25: {test_pass}', flush=True)
                payload = process_fold(
                    fold_index, test_pass, feat_df, all_idx, y, cols,
                    run_dir, single_metrics,
                )
                print(
                    f"    Raw AP={payload['raw']['average_precision']:.10f} "
                    f"Norm AP={payload['normalized']['average_precision']:.10f} "
                    f"Δ={payload['paired_difference_normalized_minus_raw']['average_precision']:+.10f}",
                    flush=True,
                )
            fold_rows.append(fold_row(payload))
            write_fold_table(fold_rows, run_dir / 'per_fold_metrics.csv')
            write_summary(fold_rows, run_dir / 'summary.json', 'partial', manifest)
            manifest['completed_fold_count'] = len(fold_rows)
            manifest['last_completed_fold'] = fold_index
            json_dump(manifest_path, manifest)
            if len(fold_rows) >= args.max_folds and args.max_folds < EXPECTED_FOLDS:
                break

        completed_count = len(fold_rows)
        if completed_count < EXPECTED_FOLDS:
            manifest.update({
                'status': 'partial',
                'completed_fold_count': completed_count,
                'finished_utc': datetime.now(timezone.utc).isoformat(),
            })
            json_dump(manifest_path, manifest)
            write_summary(fold_rows, run_dir / 'summary.json', 'partial', manifest)
            print(f'[3/4] preflight stopped after {completed_count} fold(s)', flush=True)
            log_handle.close()
            sys.stdout, sys.stderr = original_stdout, original_stderr
            return 0

        write_fold_table(fold_rows, run_dir / 'per_fold_metrics.csv')
        write_summary(fold_rows, run_dir / 'summary.json', 'completed', manifest)
        manifest.update({
            'status': 'completed',
            'completed_fold_count': completed_count,
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': float(time.time() - started),
            'outputs': {
                'per_fold_metrics': str(run_dir / 'per_fold_metrics.csv'),
                'summary': str(run_dir / 'summary.json'),
                'fold_metrics_directory': str(run_dir / 'fold_metrics'),
                'predictions_directory': str(run_dir / 'predictions'),
            },
        })
        json_dump(manifest_path, manifest)
        summary = json_load(run_dir / 'summary.json')
        print('[3/4] completed fixed 25-fold evaluation', flush=True)
        print(json.dumps({
            'raw_mean_ap': summary['raw_mean_ap'],
            'normalized_mean_ap': summary['normalized_mean_ap'],
            'mean_delta_ap': summary['mean_delta_ap_normalized_minus_raw'],
            'ap_fold_counts': summary['ap_fold_counts'],
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[4/4] stopped after E8; no E8b, Region 8, significance test, or tuning', flush=True)
        log_handle.close()
        sys.stdout, sys.stderr = original_stdout, original_stderr
        return 0

    except ProtocolStop as exc:
        manifest.update({
            'status': 'protocol_blocked',
            'reason': str(exc),
            'finished_utc': datetime.now(timezone.utc).isoformat(),
        })
        json_dump(manifest_path, manifest)
        print(f'[STOP] {exc}', flush=True)
        print(f'[MANIFEST] {manifest_path}', flush=True)
        log_handle.close()
        sys.stdout, sys.stderr = original_stdout, original_stderr
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
