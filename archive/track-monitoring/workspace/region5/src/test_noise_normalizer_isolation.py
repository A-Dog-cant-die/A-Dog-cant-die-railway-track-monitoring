"""Synthetic acceptance tests for the fold-isolated noise normalizer.

Run with the project environment:
    D:\anaconda\envs\myenv\python.exe test_noise_normalizer_isolation.py

These tests intentionally do not load real features or train a model.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_module import NoiseNormalizer, noise_normalize


FEATURE = 'coch_low_spectral_shape_x_flatness'
ENERGY_FEATURE = 'coch_low_energy'


def make_frame():
    return pd.DataFrame({
        'pass_id': ['A', 'A', 'B', 'B', 'C', 'C'],
        'center_pos': [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        FEATURE: [0.0, 2.0, 0.0, 6.0, 0.0, 4.0],
    })


def test_legacy_counterexample():
    df = make_frame()
    train = df['pass_id'] != 'C'
    before = noise_normalize(df, [FEATURE]).loc[train, FEATURE].to_numpy()
    changed = df.copy()
    changed.loc[5, FEATURE] = 100.0
    after = noise_normalize(changed, [FEATURE]).loc[train, FEATURE].to_numpy()
    delta = float(np.max(np.abs(after - before)))
    assert np.isclose(delta, 1.0), delta
    print(f'[PASS] legacy counterexample max_train_change = {delta}')


def fit_normalizer():
    df = make_frame()
    train = df.loc[df['pass_id'] != 'C'].copy()
    normalizer = NoiseNormalizer().fit(train, [FEATURE])
    return df, train, normalizer


def test_test_perturbation_does_not_change_train():
    df, train, normalizer = fit_normalizer()
    before = normalizer.transform(df)
    changed = df.copy()
    changed.loc[5, FEATURE] = 100.0
    after = normalizer.transform(changed)
    np.testing.assert_allclose(
        after.loc[train.index, FEATURE].to_numpy(),
        before.loc[train.index, FEATURE].to_numpy(),
        atol=1e-12,
    )
    print('[PASS] test perturbation does not change fitted-train transform')


def test_fit_state_is_frozen():
    df, train, normalizer = fit_normalizer()
    state_before = normalizer.location_medians_.copy(deep=True)
    normalizer.transform(df.loc[df['pass_id'] == 'C'].copy())
    pd.testing.assert_frame_equal(normalizer.location_medians_, state_before)
    print('[PASS] transform does not mutate fitted location statistics')


def test_test_passes_are_mutually_isolated():
    df, train, normalizer = fit_normalizer()
    c = df.loc[df['pass_id'] == 'C'].copy()
    d = pd.DataFrame({
        'pass_id': ['D', 'D'],
        'center_pos': [0.0, 1.0],
        FEATURE: [1000.0, 2000.0],
    })
    c_only = normalizer.transform(c)
    c_with_d = normalizer.transform(pd.concat([c, d], ignore_index=True))
    c_with_d = c_with_d.loc[c_with_d['pass_id'] == 'C', [FEATURE]].reset_index(drop=True)

    d_changed = d.copy()
    d_changed[FEATURE] = [3000.0, 4000.0]
    c_with_modified_d = normalizer.transform(
        pd.concat([c, d_changed], ignore_index=True)
    )
    c_with_modified_d = c_with_modified_d.loc[
        c_with_modified_d['pass_id'] == 'C', [FEATURE]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        c_only[[FEATURE]].reset_index(drop=True), c_with_d)
    pd.testing.assert_frame_equal(c_with_d, c_with_modified_d)
    print('[PASS] adding/modifying test pass D does not change test pass C')


def test_unseen_location_uses_zero_correction_and_reports_coverage():
    df, train, normalizer = fit_normalizer()
    unseen = df.loc[df['pass_id'] == 'C'].copy()
    unseen['center_pos'] = 2.0
    out, report = normalizer.transform(unseen, return_report=True)
    assert report['unseen_location_count'] == 1, report
    assert report['location_coverage'] == 0.0, report
    assert report['row_location_coverage'] == 0.0, report
    np.testing.assert_allclose(out[FEATURE].to_numpy(), [-2.0, 2.0], atol=1e-12)
    print(f"[PASS] unseen location uses zero correction; report = {report}")


def test_valid_numeric_rules_match_legacy_protocol():
    train = pd.DataFrame({
        'pass_id': ['A', 'A', 'B', 'B'],
        'center_pos': [0.0, 1.0, 0.0, 1.0],
        ENERGY_FEATURE: [0.0, 3.0, 1.0, 10.0],
        FEATURE: [0.1, 0.3, 0.2, 0.8],
        'untouched': [7, 8, 9, 10],
    })
    features = [FEATURE, ENERGY_FEATURE]
    expected = noise_normalize(train, features)
    actual = NoiseNormalizer().fit_transform(train, features)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12)
    print('[PASS] fit_transform(train) matches legacy rule on the same train frame')


def test_missing_group_keys_are_rejected():
    df, train, normalizer = fit_normalizer()

    missing_pass = df.loc[df['pass_id'] == 'C'].copy()
    missing_pass.iloc[0, missing_pass.columns.get_loc('pass_id')] = None
    try:
        normalizer.transform(missing_pass)
    except ValueError as exc:
        assert 'pass_id' in str(exc)
    else:
        raise AssertionError('missing pass_id was accepted')

    missing_position = df.loc[df['pass_id'] == 'C'].copy()
    missing_position.iloc[0, missing_position.columns.get_loc('center_pos')] = np.nan
    try:
        normalizer.transform(missing_position)
    except ValueError as exc:
        assert 'center_pos' in str(exc)
    else:
        raise AssertionError('missing center_pos was accepted')

    nonfinite_position = df.loc[df['pass_id'] == 'C'].copy()
    nonfinite_position.iloc[0, nonfinite_position.columns.get_loc('center_pos')] = np.inf
    try:
        NoiseNormalizer().fit(nonfinite_position, [FEATURE])
    except ValueError as exc:
        assert 'center_pos' in str(exc)
    else:
        raise AssertionError('non-finite center_pos was accepted')

    print('[PASS] missing pass_id and missing/non-finite center_pos are rejected')


def test_input_order_duplicate_index_and_missing_values_are_safe():
    df, train, normalizer = fit_normalizer()
    source = df.loc[df['pass_id'] == 'C'].iloc[[1, 0]].copy()
    source.index = [41, 41]
    source = source[['center_pos', 'pass_id', FEATURE]]
    source_before = source.copy(deep=True)
    out = normalizer.transform(source)
    pd.testing.assert_frame_equal(source, source_before)
    assert list(out.index) == list(source.index)
    assert list(out.columns) == list(source.columns)

    feature_missing = pd.DataFrame({
        'pass_id': ['C', 'C'],
        'center_pos': [0.0, 1.0],
        FEATURE: [np.nan, 5.0],
    }, index=[9, 9])
    feature_missing_out = normalizer.transform(feature_missing)
    assert np.isnan(feature_missing_out.iloc[0][FEATURE])
    assert np.isfinite(feature_missing_out.iloc[1][FEATURE])

    missing = pd.DataFrame({
        'pass_id': ['C', 'C', 'C'],
        'center_pos': [2.0, 2.0, 2.0],
        FEATURE: [1.0, np.nan, 5.0],
    }, index=[9, 9, 12])
    missing_out, report = normalizer.transform(missing, return_report=True)
    assert np.isnan(missing_out.iloc[1][FEATURE])
    assert report['unseen_location_count'] == 1, report
    assert report['location_coverage'] == 0.0, report
    print('[PASS] duplicate index, row/feature order, and feature NaN are safe')


if __name__ == '__main__':
    tests = [
        test_legacy_counterexample,
        test_test_perturbation_does_not_change_train,
        test_fit_state_is_frozen,
        test_test_passes_are_mutually_isolated,
        test_unseen_location_uses_zero_correction_and_reports_coverage,
        test_valid_numeric_rules_match_legacy_protocol,
        test_input_order_duplicate_index_and_missing_values_are_safe,
        test_missing_group_keys_are_rejected,
    ]
    for test in tests:
        test()
    print(f'[PASS] {len(tests)}/{len(tests)} isolation checks passed')
