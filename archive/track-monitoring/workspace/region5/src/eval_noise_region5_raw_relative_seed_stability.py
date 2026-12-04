"""Seed stability for the fixed Region 5 2014->2015 Raw comparison.

This script adds only seeds 123 and 456 for the two frozen branches:
Raw (846 features) and Raw + Pass-relative (1692 features).  Seed 42 is
reused from the independently verified run and is never retrained here.
The data split, labels, feature construction, classifier parameters, and
evaluation rows are fixed.  Each prediction file is reloaded before metrics
and ranking diagnostics are recorded.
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
import sklearn
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from eval_noise_region5_raw_plus_pass_relative import relative_frame
from eval_noise_single_fold import (
    FEATURE_PATH,
    LABEL_PATH,
    SRC,
    WS,
    ProtocolStop,
    clean_features,
    git_info,
    label_audit,
    sha256_file,
    software_versions,
    validate_input_keys,
)
from noise_module import cochlear_cols


SEED42_RUN_DIR = (
    WS / 'experiments/results/e8_region5_raw_plus_pass_relative/run_20260912_122826'
)
OUTPUT_ROOT = WS / 'experiments/results/e8_region5_raw_relative_seed_stability'
TRAIN_YEAR = '2014'
TEST_YEAR = '2015'
ALL_SEEDS = [42, 123, 456]
NEW_SEEDS = [123, 456]
RAW_FEATURE_COUNT = 846
COMBINED_FEATURE_COUNT = 1692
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


def fit_predict_seed(x_train, y_train, x_test, seed: int):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)
    positive_count = int(y_train.sum())
    scale_pos_weight = (len(y_train) - positive_count) / max(positive_count, 1)
    params = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.1,
        'scale_pos_weight': scale_pos_weight,
        'random_state': int(seed),
        'verbosity': 0,
        'n_jobs': -1,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(train_scaled, y_train)
    probability = model.predict_proba(test_scaled)[:, 1]
    if not np.isfinite(probability).all():
        raise ProtocolStop(f'non-finite probabilities for seed={seed}')
    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ProtocolStop(f'probabilities outside [0, 1] for seed={seed}')
    return probability, params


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
            frame[
                frame['pass_id'].isin(passes) & (frame['label'] == 1)
            ]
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


def validate_and_metrics(path: Path, expected: pd.DataFrame):
    saved = pd.read_csv(path)
    if list(saved.columns) != list(expected.columns):
        if set(expected.columns).issubset(saved.columns):
            saved = saved[expected.columns].copy()
    if list(saved.columns) != list(expected.columns):
        raise ProtocolStop('saved prediction columns changed')
    if len(saved) != len(expected):
        raise ProtocolStop('saved prediction row count changed')
    for column in ['feature_row_index', 'label']:
        if not np.array_equal(saved[column].to_numpy(), expected[column].to_numpy()):
            raise ProtocolStop(f'saved {column} changed')
    for column in ['pass_id', 'center_pos']:
        if not np.array_equal(
            saved[column].astype(str).to_numpy(),
            expected[column].astype(str).to_numpy(),
        ):
            raise ProtocolStop(f'saved {column} changed')
    probability_columns = [
        'raw_probability', 'raw_plus_pass_relative_probability'
    ]
    probabilities = saved[probability_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise ProtocolStop('saved probabilities are non-finite')
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ProtocolStop('saved probabilities are outside [0, 1]')
    metrics = {}
    for branch, column in {
        'raw': 'raw_probability',
        'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
    }.items():
        metrics[branch] = {
            'average_precision': float(
                average_precision_score(saved['label'], saved[column])
            ),
            'roc_auc': float(roc_auc_score(saved['label'], saved[column])),
        }
    return saved, metrics


def per_pass_metrics(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for pass_id, group in frame.groupby('pass_id', sort=True):
        positive_count = int(group['label'].sum())
        negative_count = int((group['label'] == 0).sum())
        both_class = positive_count > 0 and negative_count > 0
        if both_class:
            raw_ap = float(average_precision_score(group['label'], group['raw_probability']))
            relative_ap = float(average_precision_score(group['label'], group['raw_plus_pass_relative_probability']))
            raw_roc = float(roc_auc_score(group['label'], group['raw_probability']))
            relative_roc = float(roc_auc_score(group['label'], group['raw_plus_pass_relative_probability']))
        else:
            raw_ap = relative_ap = raw_roc = relative_roc = np.nan
        rows.append({
            'seed': int(seed),
            'pass_id': str(pass_id),
            'date': str(pass_id)[:8],
            'window_count': int(len(group)),
            'positive_windows': positive_count,
            'negative_windows': negative_count,
            'both_class': bool(both_class),
            'raw_ap': raw_ap,
            'raw_plus_pass_relative_ap': relative_ap,
            'ap_delta': relative_ap - raw_ap if both_class else np.nan,
            'raw_roc_auc': raw_roc,
            'raw_plus_pass_relative_roc_auc': relative_roc,
            'roc_auc_delta': relative_roc - raw_roc if both_class else np.nan,
        })
    return pd.DataFrame(rows)


def per_date_metrics(pass_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if pass_metrics.empty:
        return pd.DataFrame()
    seed = int(pass_metrics['seed'].iloc[0])
    for date, group in pass_metrics.groupby('date', sort=True):
        eligible = group[group['both_class']]
        deltas = eligible['ap_delta'].dropna()
        rows.append({
            'seed': seed,
            'date': str(date),
            'pass_count': int(len(group)),
            'both_class_pass_count': int(len(eligible)),
            'window_count': int(group['window_count'].sum()),
            'positive_windows': int(group['positive_windows'].sum()),
            'negative_windows': int(group['negative_windows'].sum()),
            'mean_both_class_raw_ap': float(eligible['raw_ap'].mean()) if len(eligible) else np.nan,
            'mean_both_class_relative_ap': float(eligible['raw_plus_pass_relative_ap'].mean()) if len(eligible) else np.nan,
            'mean_both_class_ap_delta': float(deltas.mean()) if len(deltas) else np.nan,
            'median_both_class_ap_delta': float(deltas.median()) if len(deltas) else np.nan,
            'improved_passes': int((deltas > 0).sum()),
            'tied_passes': int((deltas == 0).sum()),
            'declined_passes': int((deltas < 0).sum()),
        })
    return pd.DataFrame(rows)


def write_report(path: Path, summary: dict, per_seed: pd.DataFrame) -> None:
    rows = []
    for seed in ALL_SEEDS:
        sub = per_seed[per_seed['seed'] == seed].set_index('branch')
        rows.append(
            f"| {seed} | {sub.loc['raw', 'average_precision']:.15f} | "
            f"{sub.loc['raw_plus_pass_relative', 'average_precision']:.15f} | "
            f"{sub.loc['raw_plus_pass_relative', 'ap_delta_vs_raw']:+.15f} | "
            f"{sub.loc['raw', 'roc_auc']:.15f} | "
            f"{sub.loc['raw_plus_pass_relative', 'roc_auc']:.15f} | "
            f"{sub.loc['raw_plus_pass_relative', 'roc_delta_vs_raw']:+.15f} |"
        )
    text = f"""# Region 5 Raw / Raw + Pass-relative seed stability

\\u56fa\\u5b9a 2014\\u21922015 \\u5212\\u5206\\uff0c\\u4f7f\\u7528 846 \\u7ef4 Raw \\u4e0e 1692 \\u7ef4 Raw + Pass-relative\\uff1b\\u6bcf\\u8d9f\\u72ec\\u7acb\\u4f7f\\u7528\\u6574\\u8d9f\\u65e0\\u6807\\u7b7e\\u4e2d\\u4f4d\\u6570\\uff0c\\u4e0d\\u4f7f\\u7528\\u4f4d\\u7f6e\\u4fee\\u6b63\\u3002

| seed | Raw AP | Relative AP | \\u0394AP | Raw ROC-AUC | Relative ROC-AUC | \\u0394ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

\\u672c\\u8f6e\\u53ea\\u5bf9 seed=123\\u3001456 \\u65b0\\u8bad\\u7ec3\\uff1bseed=42 \\u56de\\u8bfb\\u5df2\\u9a8c\\u8bc1\\u7684\\u4ea7\\u7269\\u3002\\u8d8a\\u8d9f\\u5206\\u5e03\\u548c\\u65e5\\u671f\\u5206\\u5e03\\u53ea\\u4f5c\\u63cf\\u8ff0\\uff0c\\u4e0d\\u66ff\\u4ee3\\u5168\\u5c40 AP\\u30022015 \\u5e74\\u5df2\\u53c2\\u4e0e\\u65b9\\u6cd5\\u5f00\\u53d1\\u548c\\u8bca\\u65ad\\uff0c\\u4e0d\\u662f\\u72ec\\u7acb\\u786e\\u8ba4\\u96c6\\u3002"""
    path.write_text(
        text.encode('ascii').decode('unicode_escape'), encoding='utf-8'
    )


def main() -> int:
    started = time.time()
    run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S')
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    prediction_dir = run_dir / 'predictions'
    prediction_dir.mkdir()
    log_path = run_dir / 'run.log'
    manifest_path = run_dir / 'run_manifest.json'
    log_handle = log_path.open('w', encoding='utf-8')
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_handle)
    input_paths = {
        'features': FEATURE_PATH,
        'labels': LABEL_PATH,
        'seed42_predictions': SEED42_RUN_DIR / 'test_window_predictions_raw_plus_pass_relative.csv',
        'seed42_summary': SEED42_RUN_DIR / 'summary.json',
        'seed42_manifest': SEED42_RUN_DIR / 'run_manifest.json',
    }
    manifest = {
        'status': 'started',
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': (
            'Region 5 fixed 2014->2015 seed stability: Raw vs Raw + '
            'Pass-relative; seeds 42, 123, 456; full negatives; no location correction'
        ),
        'seed_policy': {
            'reused_seed': 42,
            'new_seeds_trained': NEW_SEEDS,
            'models_trained_this_run': 4,
        },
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
                'eval_noise_region5_raw_relative_seed_stability.py',
                'eval_noise_region5_raw_plus_pass_relative.py',
                'eval_noise_single_fold.py',
                'eval_noise_module.py',
                'noise_module.py',
            ]
        }
        json_dump(manifest_path, manifest)

        print('[1/7] loading fixed inputs and seed-42 reference', flush=True)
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
        if len(test_idx) != EXPECTED_TEST_ROWS:
            raise ProtocolStop(f'expected {EXPECTED_TEST_ROWS} test rows, found {len(test_idx)}')
        if len(np.unique(pass_ids[test_mask])) != EXPECTED_TEST_PASSES:
            raise ProtocolStop('unexpected 2015 test pass count')
        if label_stats['negative_sampling_triggered']:
            raise ProtocolStop('negative sampling was triggered')

        seed42_source = pd.read_csv(input_paths['seed42_predictions'])
        expected_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'raw_plus_pass_relative_probability',
        ]
        source_columns = [
            'feature_row_index', 'pass_id', 'center_pos', 'label',
            'raw_probability', 'raw_plus_pass_relative_probability',
        ]
        if not set(source_columns).issubset(seed42_source.columns):
            raise ProtocolStop('seed-42 reference lacks required prediction columns')
        seed42_source = seed42_source[source_columns].copy()
        if list(seed42_source.columns) != expected_columns:
            raise ProtocolStop('seed-42 reference columns differ')
        expected_base = pd.DataFrame({
            'feature_row_index': test_idx,
            'pass_id': features.iloc[test_idx]['pass_id'].astype(str).to_numpy(),
            'center_pos': features.iloc[test_idx]['center_pos'].to_numpy(),
            'label': y_test,
        })
        for column in ['feature_row_index', 'label']:
            if not np.array_equal(seed42_source[column].to_numpy(), expected_base[column].to_numpy()):
                raise ProtocolStop(f'seed-42 {column} differs from current inputs')
        for column in ['pass_id', 'center_pos']:
            if not np.array_equal(seed42_source[column].astype(str).to_numpy(), expected_base[column].astype(str).to_numpy()):
                raise ProtocolStop(f'seed-42 {column} differs from current inputs')

        frame_cols = ['pass_id', 'center_pos', *cols]
        train_frame = features.iloc[train_idx][frame_cols].copy()
        test_frame = features.iloc[test_idx][frame_cols].copy()
        print(
            f'[2/7] fixed split: train={len(train_idx)} test={len(test_idx)} '
            f'test_passes={len(np.unique(pass_ids[test_mask]))}', flush=True,
        )
        print('[3/7] constructing frozen Raw and pass-relative matrices', flush=True)
        raw_train, raw_train_cleaning = clean_features(train_frame, cols)
        raw_test, raw_test_cleaning = clean_features(test_frame, cols)
        rel_train_frame, train_protocol = relative_frame(train_frame, cols)
        rel_test_frame, test_protocol = relative_frame(test_frame, cols)
        rel_train, rel_train_cleaning = clean_features(rel_train_frame, cols)
        rel_test, rel_test_cleaning = clean_features(rel_test_frame, cols)
        combined_train = np.concatenate([raw_train, rel_train], axis=1)
        combined_test = np.concatenate([raw_test, rel_test], axis=1)
        if combined_train.shape[1] != COMBINED_FEATURE_COUNT:
            raise ProtocolStop('combined train dimension is not 1692')
        if combined_test.shape[1] != COMBINED_FEATURE_COUNT:
            raise ProtocolStop('combined test dimension is not 1692')

        expected_base['raw_probability'] = seed42_source['raw_probability'].to_numpy()
        expected_base['raw_plus_pass_relative_probability'] = seed42_source['raw_plus_pass_relative_probability'].to_numpy()
        seed42_saved, seed42_metrics = validate_and_metrics(
            SEED42_RUN_DIR / 'test_window_predictions_raw_plus_pass_relative.csv',
            expected_base,
        )
        all_prediction_frames = {42: seed42_saved}
        all_metric_rows = []
        all_pass_rows = []
        all_diagnostic_rows = []
        for seed in ALL_SEEDS:
            if seed == 42:
                print('[4/7] reusing and validating seed=42 predictions', flush=True)
                frame = seed42_saved.copy()
                metrics = seed42_metrics
                model_params = {'random_state': 42, 'reused_reference': True}
            else:
                print(f'[4/7] fitting seed={seed} Raw model', flush=True)
                raw_probability, raw_params = fit_predict_seed(
                    raw_train, y_train, raw_test, seed
                )
                print(f'[4/7] fitting seed={seed} Raw + Pass-relative model', flush=True)
                relative_probability, relative_params = fit_predict_seed(
                    combined_train, y_train, combined_test, seed
                )
                frame = expected_base.copy()
                frame['raw_probability'] = raw_probability
                frame['raw_plus_pass_relative_probability'] = relative_probability
                metrics = None
                model_params = {
                    'raw': raw_params,
                    'raw_plus_pass_relative': relative_params,
                }
            prediction_path = prediction_dir / f'seed_{seed}.csv'
            frame.to_csv(prediction_path, index=False)
            reloaded, metrics = validate_and_metrics(prediction_path, expected_base)
            all_prediction_frames[seed] = reloaded
            branches = {
                'raw': 'raw_probability',
                'raw_plus_pass_relative': 'raw_plus_pass_relative_probability',
            }
            diagnostics = ranking_diagnostics(reloaded, branches)
            diagnostics['seed'] = int(seed)
            all_diagnostic_rows.append(diagnostics)
            raw_ap = metrics['raw']['average_precision']
            raw_roc = metrics['raw']['roc_auc']
            relative_ap = metrics['raw_plus_pass_relative']['average_precision']
            relative_roc = metrics['raw_plus_pass_relative']['roc_auc']
            for branch in ['raw', 'raw_plus_pass_relative']:
                all_metric_rows.append({
                    'seed': int(seed),
                    'branch': branch,
                    'average_precision': metrics[branch]['average_precision'],
                    'roc_auc': metrics[branch]['roc_auc'],
                    'ap_delta_vs_raw': 0.0 if branch == 'raw' else relative_ap - raw_ap,
                    'roc_delta_vs_raw': 0.0 if branch == 'raw' else relative_roc - raw_roc,
                    'model_parameters': json.dumps(model_params.get(branch, model_params), sort_keys=True),
                })
            pass_metrics = per_pass_metrics(reloaded, seed)
            all_pass_rows.append(pass_metrics)

        print('[5/7] recomputing per-pass and per-date distributions', flush=True)
        per_seed_table = pd.DataFrame(all_metric_rows)
        per_pass_table = pd.concat(all_pass_rows, ignore_index=True)
        per_date_table = pd.concat(
            [per_date_metrics(per_pass_table[per_pass_table['seed'] == seed]) for seed in ALL_SEEDS],
            ignore_index=True,
        )
        diagnostics_table = pd.concat(all_diagnostic_rows, ignore_index=True)
        per_seed_table.to_csv(run_dir / 'per_seed_metrics.csv', index=False, float_format='%.17g')
        per_pass_table.to_csv(run_dir / 'per_pass_metrics.csv', index=False, float_format='%.17g')
        per_date_table.to_csv(run_dir / 'per_date_metrics.csv', index=False, float_format='%.17g')
        diagnostics_table.to_csv(run_dir / 'ranking_diagnostics.csv', index=False, float_format='%.17g')

        print('[6/7] checking input hashes and writing summary', flush=True)
        hashes_after = {name: sha256_file(path) for name, path in input_paths.items()}
        if hashes_before != hashes_after:
            raise ProtocolStop('input SHA-256 changed during stability run')
        relative_deltas = per_seed_table[
            per_seed_table['branch'] == 'raw_plus_pass_relative'
        ].set_index('seed')
        summary = {
            'status': 'completed',
            'protocol': manifest['protocol'],
            'development_boundary': manifest['development_boundary'],
            'train_year': TRAIN_YEAR,
            'test_year': TEST_YEAR,
            'seeds': ALL_SEEDS,
            'new_seeds_trained': NEW_SEEDS,
            'reused_seed_42': True,
            'train_window_count': int(len(train_idx)),
            'test_window_count': int(len(test_idx)),
            'test_pass_count': int(len(np.unique(pass_ids[test_mask]))),
            'train_positive_windows': int(y_train.sum()),
            'test_positive_windows': int(y_test.sum()),
            'test_negative_windows': int((y_test == 0).sum()),
            'test_positive_rate': float(y_test.mean()),
            'feature_counts': {
                'raw': RAW_FEATURE_COUNT,
                'relative': RAW_FEATURE_COUNT,
                'combined': COMBINED_FEATURE_COUNT,
            },
            'relative_protocol': {
                'formula': 'T(x_ij) - median_k_in_same_pass(T(x_ik))',
                'location_correction_applied': False,
                'whole_pass_unlabeled_calibration': True,
                'train_pass_count': int(train_frame['pass_id'].nunique()),
                'test_pass_count': int(test_frame['pass_id'].nunique()),
            },
            'feature_cleaning': {
                'raw_train': raw_train_cleaning,
                'raw_test': raw_test_cleaning,
                'relative_train': rel_train_cleaning,
                'relative_test': rel_test_cleaning,
            },
            'label_stats': label_stats,
            'global_metrics': per_seed_table.to_dict(orient='records'),
            'ranking_diagnostics': diagnostics_table.to_dict(orient='records'),
            'ap_delta_by_seed': {
                str(seed): float(relative_deltas.loc[seed, 'ap_delta_vs_raw'])
                for seed in ALL_SEEDS
            },
            'roc_delta_by_seed': {
                str(seed): float(relative_deltas.loc[seed, 'roc_delta_vs_raw'])
                for seed in ALL_SEEDS
            },
            'per_pass_distribution_summary': {},
            'csv_recheck': {
                'all_prediction_files_reloaded': True,
                'metrics_recomputed_from_saved_csv': True,
                'probabilities_finite_and_bounded': True,
            },
            'input_sha256_before': hashes_before,
            'input_sha256_after': hashes_after,
        }
        for seed in ALL_SEEDS:
            sub = per_pass_table[
                (per_pass_table['seed'] == seed) & per_pass_table['both_class']
            ]
            delta = sub['ap_delta'].dropna()
            summary['per_pass_distribution_summary'][str(seed)] = {
                'both_class_pass_count': int(len(sub)),
                'mean_ap_delta': float(delta.mean()),
                'median_ap_delta': float(delta.median()),
                'min_ap_delta': float(delta.min()),
                'max_ap_delta': float(delta.max()),
                'improved_passes': int((delta > 0).sum()),
                'tied_passes': int((delta == 0).sum()),
                'declined_passes': int((delta < 0).sum()),
            }
        summary_path = run_dir / 'summary.json'
        json_dump(summary_path, summary)
        report_path = run_dir / 'STABILITY_REPORT_CN.md'
        write_report(report_path, summary, per_seed_table)
        manifest.update({
            'status': 'completed',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.time() - started,
            'input_sha256_after': hashes_after,
            'outputs': {
                'summary_json': str(summary_path),
                'per_seed_metrics_csv': str(run_dir / 'per_seed_metrics.csv'),
                'per_pass_metrics_csv': str(run_dir / 'per_pass_metrics.csv'),
                'per_date_metrics_csv': str(run_dir / 'per_date_metrics.csv'),
                'ranking_diagnostics_csv': str(run_dir / 'ranking_diagnostics.csv'),
                'report_markdown': str(report_path),
                'prediction_directory': str(prediction_dir),
                'run_log': str(log_path),
            },
        })
        json_dump(manifest_path, manifest)
        print('[7/7] seed stability completed; stopping at review node', flush=True)
        print(json.dumps({
            'run_directory': str(run_dir),
            'ap_delta_by_seed': summary['ap_delta_by_seed'],
            'roc_delta_by_seed': summary['roc_delta_by_seed'],
            'per_pass_distribution_summary': summary['per_pass_distribution_summary'],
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
