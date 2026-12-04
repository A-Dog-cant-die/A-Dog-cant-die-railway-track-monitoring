"""Run one fixed Region 5 E8 Raw vs fold-isolated noise-normalized fold.

Protocol
--------
* Reuse ``eval_noise_module.build_labels`` and ``cochlear_cols``.
* Use the original E8 candidate rule: the first of the top 25 passes with
  both positive and negative evaluation windows is the fixed test pass.
* Require the full-negative condition.  If ``build_labels`` samples negative
  windows, stop rather than silently changing protocol.
* Fit ``NoiseNormalizer`` on training rows only.  Transform training and the
  complete test pass separately, retaining both reports immediately.
* Fit an independent StandardScaler and XGBoost model for Raw and Norm.

This is an interface-integration check, not a replacement for E8/E8b.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SRC = Path(__file__).resolve().parent
WS = SRC.parent
FEATURE_PATH = WS / 'data_processed/features_region5_cochlear_v3.parquet'
LABEL_PATH = WS / 'data_processed/labels_strict60_region5.csv'
OUTPUT_ROOT = WS / 'experiments/results/e8_single_fold'

SEED = 42
MIN_POSITIVE_WINDOWS = 5
N_CANDIDATE_FOLDS = 25
CLIP_LIMIT = 1e8

from eval_noise_module import build_labels  # noqa: E402
from noise_module import NoiseNormalizer, cochlear_cols  # noqa: E402


class ProtocolStop(RuntimeError):
    """A data/protocol condition that must stop this single-fold run."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def git_info() -> dict:
    info = {}
    for args, key in [
        (['rev-parse', 'HEAD'], 'head'),
        (['status', '--short'], 'status_short'),
    ]:
        try:
            result = subprocess.run(
                ['git', *args], cwd=WS.parent, check=True,
                capture_output=True, text=True,
            )
            info[key] = result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            info[key] = None
    return info


def package_version(package: str, module) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(module, '__version__', 'unknown'))


def software_versions() -> dict:
    return {
        'python': platform.python_version(),
        'numpy': package_version('numpy', np),
        'pandas': package_version('pandas', pd),
        'scikit_learn': package_version('scikit-learn', sklearn),
        'xgboost': package_version('xgboost', xgb),
    }


def validate_input_keys(feat_df: pd.DataFrame) -> None:
    if feat_df['pass_id'].isna().any():
        raise ProtocolStop('features contain missing pass_id values')
    positions = pd.to_numeric(feat_df['center_pos'], errors='coerce')
    if (~np.isfinite(positions.to_numpy(dtype=np.float64))).any():
        raise ProtocolStop(
            'features contain missing, non-numeric, or non-finite center_pos values'
        )


def label_audit(feat_df: pd.DataFrame, labels_df: pd.DataFrame):
    """Build labels using the existing E8 function and verify full negatives."""
    all_idx, y = build_labels(feat_df, labels_df)
    all_idx = np.asarray(all_idx, dtype=np.intp)
    y = np.asarray(y, dtype=np.int8)

    feature_keys = (
        feat_df['pass_id'].astype(str) + '_' +
        feat_df['center_pos'].round(1).astype(str)
    )
    if feature_keys.nunique() != len(feature_keys):
        raise ProtocolStop('feature pass_id/center_pos keys are not unique')

    labels_tamping = labels_df[
        labels_df['maintenance_type'].astype(str).str.contains('tamping', na=False)
    ].copy()
    label_keys = (
        labels_tamping['pass_id'].astype(str) + '_' +
        labels_tamping['center_pos'].round(1).astype(str)
    )
    positive_set = set(label_keys) & set(feature_keys)
    full_negative_count = len(set(feature_keys) - positive_set)
    selected_negative_count = int((y == 0).sum())
    sampling_triggered = selected_negative_count < full_negative_count

    if sampling_triggered:
        raise ProtocolStop(
            'build_labels activated negative sampling: '
            f'full_negatives={full_negative_count}, '
            f'selected_negatives={selected_negative_count}'
        )
    if selected_negative_count != full_negative_count:
        raise ProtocolStop(
            'label count mismatch: build_labels did not return all negatives'
        )
    if len(all_idx) != len(feat_df) or set(all_idx.tolist()) != set(range(len(feat_df))):
        raise ProtocolStop(
            'full-negative label mapping does not cover exactly all feature rows'
        )
    if len(np.unique(all_idx)) != len(all_idx):
        raise ProtocolStop('label mapping contains duplicate feature rows')

    return all_idx, y, {
        'positive_windows': int((y == 1).sum()),
        'negative_windows': selected_negative_count,
        'full_negative_windows': full_negative_count,
        'negative_sampling_triggered': bool(sampling_triggered),
        'tamping_label_keys_in_features': int(len(positive_set)),
    }


def choose_test_pass(feat_df: pd.DataFrame, all_idx: np.ndarray, y: np.ndarray):
    pass_arr = feat_df['pass_id'].to_numpy()[all_idx]
    positive_by_pass = {
        p: int(y[pass_arr == p].sum()) for p in np.unique(pass_arr)
    }
    candidates = sorted(
        [p for p, count in positive_by_pass.items()
         if count >= MIN_POSITIVE_WINDOWS],
        key=lambda p: -positive_by_pass[p],
    )[:N_CANDIDATE_FOLDS]

    selected = None
    candidate_stats = []
    for p in candidates:
        mask = pass_arr == p
        stats = {
            'pass_id': str(p),
            'positive_windows': int(y[mask].sum()),
            'negative_windows': int((y[mask] == 0).sum()),
            'total_windows': int(mask.sum()),
        }
        candidate_stats.append(stats)
        if stats['positive_windows'] > 0 and stats['negative_windows'] > 0 and selected is None:
            selected = p

    if selected is None:
        raise ProtocolStop(
            'none of the first 25 E8 candidate passes contains both positive and negative windows'
        )
    return selected, candidates, candidate_stats


def clean_features(frame: pd.DataFrame, cols: list[str]):
    """Match E8 order: float32 conversion -> nonfinite replacement -> clipping."""
    values = frame[cols].to_numpy(dtype=np.float32)
    nonfinite = ~np.isfinite(values)
    before_clip = np.isfinite(values) & ((values < -CLIP_LIMIT) | (values > CLIP_LIMIT))
    clean = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, -CLIP_LIMIT, CLIP_LIMIT)
    return clean, {
        'rows': int(values.shape[0]),
        'features': int(values.shape[1]),
        'nonfinite_values_replaced': int(nonfinite.sum()),
        'finite_values_clipped': int(before_clip.sum()),
    }


def fit_predict(x_train, y_train, x_test):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)
    scale_pos_weight = (
        (len(y_train) - int(y_train.sum())) /
        max(int(y_train.sum()), 1)
    )
    params = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.1,
        'scale_pos_weight': scale_pos_weight,
        'random_state': SEED,
        'verbosity': 0,
        'n_jobs': -1,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(train_scaled, y_train)
    probability = model.predict_proba(test_scaled)[:, 1]
    if not np.isfinite(probability).all():
        raise ProtocolStop('classifier produced non-finite prediction probabilities')
    return probability, params


def branch_metrics(y_test: np.ndarray, probability: np.ndarray) -> dict:
    return {
        'average_precision': float(average_precision_score(y_test, probability)),
        'roc_auc': float(roc_auc_score(y_test, probability)),
        'prediction_count': int(len(probability)),
        'prediction_min': float(np.min(probability)),
        'prediction_max': float(np.max(probability)),
    }


def main() -> int:
    started = time.time()
    run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': 'E8 single fixed fold, full negatives, Raw vs fold-isolated normalization',
        'input_files': {
            'features': str(FEATURE_PATH),
            'labels': str(LABEL_PATH),
        },
        'output_directory': str(run_dir),
        'software_versions': software_versions(),
        'git': git_info(),
    }
    manifest_path = run_dir / 'run_manifest.json'

    try:
        for path in [FEATURE_PATH, LABEL_PATH, SRC / 'eval_noise_module.py', SRC / 'noise_module.py']:
            if not path.exists():
                raise ProtocolStop(f'missing required file: {path}')

        manifest['input_sha256'] = {
            'features_region5_cochlear_v3.parquet': sha256_file(FEATURE_PATH),
            'labels_strict60_region5.csv': sha256_file(LABEL_PATH),
        }
        manifest['code_sha256'] = {
            'eval_noise_single_fold.py': sha256_file(SRC / 'eval_noise_single_fold.py'),
            'eval_noise_module.py': sha256_file(SRC / 'eval_noise_module.py'),
            'noise_module.py': sha256_file(SRC / 'noise_module.py'),
        }

        print('[1/6] loading Region 5 inputs', flush=True)
        feat_df = pd.read_parquet(FEATURE_PATH)
        labels_df = pd.read_csv(LABEL_PATH)
        validate_input_keys(feat_df)
        cols = cochlear_cols(feat_df)
        if not cols:
            raise ProtocolStop('cochlear_cols returned no features')

        all_idx, y, label_stats = label_audit(feat_df, labels_df)
        test_pass, candidates, candidate_stats = choose_test_pass(feat_df, all_idx, y)
        pass_arr = feat_df['pass_id'].to_numpy()[all_idx]
        test_mask = pass_arr == test_pass
        train_idx = all_idx[~test_mask]
        test_idx = all_idx[test_mask]
        y_train = y[~test_mask]
        y_test = y[test_mask]

        all_test_rows = np.flatnonzero(feat_df['pass_id'].to_numpy() == test_pass)
        if set(test_idx.tolist()) != set(all_test_rows.tolist()):
            raise ProtocolStop(
                'selected test pass is not represented by all of its feature windows'
            )
        train_passes = set(feat_df['pass_id'].to_numpy()[train_idx].tolist())
        if str(test_pass) in {str(p) for p in train_passes}:
            raise ProtocolStop('training and testing pass_id sets overlap')
        if y_test.sum() <= 0 or (y_test == 0).sum() <= 0:
            raise ProtocolStop('selected test pass does not contain both labels')

        manifest['data'] = {
            'feature_shape': [int(v) for v in feat_df.shape],
            'feature_columns': cols,
            'label_stats': label_stats,
            'candidate_pass_count': len(candidates),
            'candidate_passes': [str(p) for p in candidates],
            'candidate_stats': candidate_stats,
            'test_pass_id': str(test_pass),
            'train_pass_count': int(len(train_passes)),
            'train_window_count': int(len(train_idx)),
            'test_window_count': int(len(test_idx)),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'train_test_pass_overlap': False,
        }

        frame_cols = ['pass_id', 'center_pos', *cols]
        train_frame = feat_df.iloc[train_idx][frame_cols].copy()
        test_frame = feat_df.iloc[test_idx][frame_cols].copy()
        print(
            f"[2/6] fixed test pass={test_pass}; "
            f"train={len(train_frame)} test={len(test_frame)} "
            f"test_pos_rate={y_test.mean():.6f}", flush=True,
        )

        raw_train, raw_train_cleaning = clean_features(train_frame, cols)
        raw_test, raw_test_cleaning = clean_features(test_frame, cols)
        print('[3/6] fitting Raw branch', flush=True)
        raw_probability, model_params = fit_predict(raw_train, y_train, raw_test)
        raw_result = branch_metrics(y_test, raw_probability)

        print('[4/6] fitting fold-isolated normalization branch', flush=True)
        normalizer = NoiseNormalizer().fit(train_frame, cols)
        location_state_before_test = normalizer.location_medians_.copy(deep=True)
        normalized_train_frame, train_report = normalizer.transform(
            train_frame, return_report=True
        )
        normalized_test_frame, test_report = normalizer.transform(
            test_frame, return_report=True
        )
        try:
            pd.testing.assert_frame_equal(
                normalizer.location_medians_, location_state_before_test
            )
        except AssertionError as exc:
            raise ProtocolStop(
                f'normalizer location statistics changed during transform: {exc}'
            ) from exc
        if not normalized_train_frame.index.equals(train_frame.index):
            raise ProtocolStop('normalized training row index changed')
        if not normalized_test_frame.index.equals(test_frame.index):
            raise ProtocolStop('normalized testing row index changed')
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
        if not np.isfinite(predictions[['raw_probability', 'normalized_probability']].to_numpy()).all():
            raise ProtocolStop('saved prediction table contains non-finite probabilities')
        predictions_path = run_dir / 'test_window_predictions.csv'
        predictions.to_csv(predictions_path, index=False)

        saved_predictions = pd.read_csv(predictions_path)
        if list(saved_predictions.columns) != list(predictions.columns):
            raise ProtocolStop('prediction CSV columns changed after serialization')
        if len(saved_predictions) != len(predictions):
            raise ProtocolStop('prediction CSV row count changed after serialization')
        if not np.array_equal(
            saved_predictions['feature_row_index'].to_numpy(),
            predictions['feature_row_index'].to_numpy(),
        ):
            raise ProtocolStop('prediction CSV window identifiers changed after serialization')
        if not np.array_equal(
            saved_predictions['label'].to_numpy(), predictions['label'].to_numpy()
        ):
            raise ProtocolStop('prediction CSV labels changed after serialization')
        if not np.isfinite(
            saved_predictions[['raw_probability', 'normalized_probability']].to_numpy()
        ).all():
            raise ProtocolStop('prediction CSV contains non-finite probabilities')

        recomputed = {
            'raw_average_precision': float(average_precision_score(
                saved_predictions['label'], saved_predictions['raw_probability'])),
            'raw_roc_auc': float(roc_auc_score(
                saved_predictions['label'], saved_predictions['raw_probability'])),
            'normalized_average_precision': float(average_precision_score(
                saved_predictions['label'], saved_predictions['normalized_probability'])),
            'normalized_roc_auc': float(roc_auc_score(
                saved_predictions['label'], saved_predictions['normalized_probability'])),
        }
        expected_metrics = {
            'raw_average_precision': raw_result['average_precision'],
            'raw_roc_auc': raw_result['roc_auc'],
            'normalized_average_precision': norm_result['average_precision'],
            'normalized_roc_auc': norm_result['roc_auc'],
        }
        if not all(
            np.isclose(recomputed[key], expected_metrics[key], atol=1e-12, rtol=0.0)
            for key in expected_metrics
        ):
            raise ProtocolStop('metrics recomputed from prediction CSV do not match branch metrics')

        metrics = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'test_pass_id': str(test_pass),
            'train_positive_windows': int(y_train.sum()),
            'train_negative_windows': int((y_train == 0).sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'feature_count': len(cols),
            'feature_columns': cols,
            'model_parameters': model_params,
            'raw': raw_result,
            'normalized': norm_result,
            'paired_difference_normalized_minus_raw': {
                'average_precision': norm_result['average_precision'] - raw_result['average_precision'],
                'roc_auc': norm_result['roc_auc'] - raw_result['roc_auc'],
            },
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
            'recomputed_from_saved_csv': recomputed,
            'prediction_csv': str(predictions_path),
            'elapsed_seconds': float(time.time() - started),
        }
        metrics_path = run_dir / 'single_fold_metrics.json'
        json_dump(metrics_path, metrics)
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'metrics_json': str(metrics_path),
            'predictions_csv': str(predictions_path),
            'normalization_reports': {
                'train': train_report,
                'test': test_report,
            },
        })
        json_dump(manifest_path, manifest)

        print('[5/6] saved independent outputs', flush=True)
        print(json.dumps({
            'test_pass_id': str(test_pass),
            'raw': raw_result,
            'normalized': norm_result,
            'delta_normalized_minus_raw': metrics['paired_difference_normalized_minus_raw'],
            'train_location_coverage': train_report['location_coverage'],
            'test_location_coverage': test_report['location_coverage'],
            'output_directory': str(run_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        print('[6/6] single-fold integration completed; no E8/E8b rerun started', flush=True)
        return 0

    except ProtocolStop as exc:
        manifest.update({
            'status': 'protocol_blocked',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'reason': str(exc),
        })
        json_dump(manifest_path, manifest)
        print(f'[STOP] {exc}', flush=True)
        print(f'[MANIFEST] {manifest_path}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
