"""Exploratory Route 2 demo. Inputs and previously frozen runs are read-only."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
METRICS = {
    'log_rms_x': 'x 轴 RMS（自然对数）',
    'log_rms_y': 'y 轴 RMS（自然对数）',
    'log_rms_z': 'z 轴 RMS（自然对数）',
    'log_crest_x': 'x 轴峰值因子（自然对数）',
    'log_crest_y': 'y 轴峰值因子（自然对数）',
    'log_crest_z': 'z 轴峰值因子（自然对数）',
    'log_coch_low_z': 'z 轴低频耳蜗通道 RMS 均值（自然对数）',
    'log_coch_mid_z': 'z 轴中频耳蜗通道 RMS 均值（自然对数）',
    'log_coch_wide_z': 'z 轴宽频耳蜗通道 RMS 均值（自然对数）',
}


@dataclass(frozen=True)
class Config:
    lookback_days: int = 60
    washout_days: int = 7
    campaign_gap_days: int = 30
    tolerance_m: float = 75.0
    control_buffer_m: float = 300.0
    spatial_bin_m: float = 250.0
    min_dates_per_side: int = 2
    bootstrap_draws: int = 1000
    seed: int = 42
    report_date: str = '2026-10-09'

    def __post_init__(self):
        if self.lookback_days <= self.washout_days or self.washout_days < 1:
            raise ValueError('Observation period must exceed a positive washout period.')
        if self.min_dates_per_side < 2 or self.bootstrap_draws < 1:
            raise ValueError('Require at least two dates per side and positive bootstrap draws.')
        if self.spatial_bin_m <= 0 or self.campaign_gap_days < 0:
            raise ValueError('Spatial bins must be positive and campaign gap non-negative.')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(frame):
    return json.loads(frame.to_json(orient='records', date_format='iso'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_inputs():
    feature_path = ROOT / 'workspace/region5/data_processed/features_region5_cochlear_v3.parquet'
    window_path = ROOT / 'workspace/region5/data_processed/windows_region5.parquet'
    event_path = ROOT / 'railwaydata/maintenance_event_spatial_candidates_all.csv'
    label_path = ROOT / 'workspace/region5/data_processed/labels_strict60_region5.csv'
    names = pq.read_schema(feature_path).names
    base = ['pass_id', 'center_pos', 'date_str', 'direction']
    physical = [f'{axis}_{kind}' for kind in ['rms', 'crest_factor'] for axis in 'xyz']
    cochlear = [c for c in names if re.fullmatch(r'coch_(low|mid|wide)_ch_energy_z_ce\d+', c)]
    frame = pd.read_parquet(feature_path, columns=base + physical + cochlear)
    windows = pd.read_parquet(window_path)
    for table in [frame, windows]:
        table['pass_id'] = table.pass_id.astype(str)
        table['position_key'] = table.center_pos.round(1)
    assert not frame.duplicated(['pass_id', 'position_key']).any(), 'Feature key collision'
    assert not windows.duplicated(['pass_id', 'position_key']).any(), 'Window key collision'
    frame = frame.merge(windows[['pass_id', 'position_key', 'window_start', 'window_end']],
                        on=['pass_id', 'position_key'], how='left', validate='one_to_one')
    assert frame.window_start.notna().all(), 'Missing window support'
    frame['date'] = pd.to_datetime(frame.date_str.astype(str), format='%Y%m%d')
    frame['direction'] = frame.direction.astype(str)
    invalid = {}
    for axis in 'xyz':
        for source, target in [(f'{axis}_rms', f'log_rms_{axis}'),
                               (f'{axis}_crest_factor', f'log_crest_{axis}')]:
            values = frame[source].to_numpy(float)
            valid = np.isfinite(values) & (values > 0)
            invalid[target] = int((~valid).sum())
            frame[target] = np.log(np.where(valid, values, np.nan))
    for band in ['low', 'mid', 'wide']:
        columns = [c for c in cochlear if c.startswith(f'coch_{band}_')]
        values = frame[columns].to_numpy(float)
        valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
        means = values.mean(axis=1)
        valid &= means > 0
        invalid[f'log_coch_{band}_z'] = int((~valid).sum())
        frame[f'log_coch_{band}_z'] = np.log(np.where(valid, means, np.nan))
    labels = pd.read_csv(label_path)
    positive = labels[labels.maintenance_type.astype(str).str.contains('tamping', na=False)].copy()
    keys = pd.MultiIndex.from_frame(positive.assign(position_key=positive.center_pos.round(1))[
        ['pass_id', 'position_key']])
    frame['label'] = pd.MultiIndex.from_frame(frame[['pass_id', 'position_key']]).isin(keys).astype(int)
    events = pd.read_csv(event_path)
    events = events[events.candidate_region_from_geocode.astype(str).str.contains('5', na=False)].copy()
    events['start'] = pd.to_datetime(events.start_date_dt, errors='coerce')
    events['end'] = pd.to_datetime(events.end_date_dt, errors='coerce').fillna(events.start)
    events['end'] = events[['start', 'end']].max(axis=1)
    events['lo'] = events[['endpoint_a_nearest_mileage_m', 'endpoint_b_nearest_mileage_m']].min(axis=1)
    events['hi'] = events[['endpoint_a_nearest_mileage_m', 'endpoint_b_nearest_mileage_m']].max(axis=1)
    events['is_tamping'] = events.maintenance_type_set.astype(str).str.contains('tamping', na=False)
    events = events.dropna(subset=['start', 'lo', 'hi']).sort_values(['start', 'event_id']).reset_index(drop=True)
    full_count = len(frame)
    # 2013/2016 are excluded because the frozen inventory lacks complete target logs.
    frame = frame[frame.date.dt.year.isin([2014, 2015])].reset_index(drop=True)
    frame['space_bin'] = np.floor(frame.center_pos / 250.0).astype(int)
    paths = {'features': feature_path, 'windows': window_path, 'events': event_path, 'labels': label_path}
    audit = {
        'input_windows': full_count, 'analysis_windows': len(frame),
        'excluded_windows_missing_log_years': full_count - len(frame),
        'analysis_passes': frame.pass_id.nunique(), 'analysis_dates': frame.date.nunique(),
        'training_dates': frame.loc[frame.date.dt.year == 2014, 'date'].nunique(),
        'development_dates': frame.loc[frame.date.dt.year == 2015, 'date'].nunique(),
        'tamping_candidate_records': int(events.is_tamping.sum()),
        'invalid_feature_rows_before_year_filter': invalid,
        'direction_mapping': 'Numeric directions 1/2 are kept as separate strata; mapping to inbound/outbound is unverified.',
        'speed_weather_available_in_selected_features': False,
        'label_semantics': 'Frozen strict60 maintenance-record association, not defect truth.',
    }
    return frame, events, paths, audit


def build_campaigns(events, config):
    """Connected records: spatial overlap and interval separation <= gap days."""
    target = events[events.is_tamping].reset_index(drop=True)
    parent = list(range(len(target)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(target)):
        for j in range(i):
            a, b = target.iloc[i], target.iloc[j]
            temporal_gap = max((a.start - b.end).days, (b.start - a.end).days, 0)
            spatial_overlap = a.lo - config.tolerance_m <= b.hi + config.tolerance_m and b.lo - config.tolerance_m <= a.hi + config.tolerance_m
            if spatial_overlap and temporal_gap <= config.campaign_gap_days:
                parent[find(i)] = find(j)
    grouped = {}
    for i in range(len(target)):
        grouped.setdefault(find(i), []).append(i)
    output = []
    for indices in grouped.values():
        group = target.iloc[indices]
        output.append({
            'start': group.start.min(), 'end': group.end.max(),
            'lo': float(group.lo.min()), 'hi': float(group.hi.max()),
            'event_ids': group.event_id.astype(str).tolist(), 'record_count': len(group),
            'uncertain_mapping_records': int((group.spatial_mapping_quality != 'corridor_same_region_candidate').sum()),
            'source': 'campaign',
        })
    output.sort(key=lambda item: item['start'])
    for index, item in enumerate(output, 1):
        item['unit_id'] = f'C{index:02d}'
    return output


def observation_phase(dates, unit, config):
    days_pre = (dates - unit['start']).dt.days
    days_post = (dates - unit['end']).dt.days
    return np.select([
        days_pre.between(-config.lookback_days, -config.washout_days),
        days_post.between(config.washout_days, config.lookback_days),
    ], ['pre', 'post'], default='excluded')


def common_bins(frame, min_dates=2):
    counts = frame.groupby(['phase', 'space_bin']).date.nunique().unstack('phase', fill_value=0)
    if not {'pre', 'post'}.issubset(counts.columns):
        return set()
    return set(counts.index[(counts.pre >= min_dates) & (counts.post >= min_dates)])


def ci_date_difference(pre, post, config, rng):
    """Conditional date bootstrap within one campaign/direction, not event-level CI."""
    a, b = np.asarray(pre, float), np.asarray(post, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 4 or len(b) < 4:
        return None, None
    draws = (rng.choice(b, (config.bootstrap_draws, len(b)), replace=True).mean(axis=1)
             - rng.choice(a, (config.bootstrap_draws, len(a)), replace=True).mean(axis=1))
    return tuple(map(float, np.quantile(draws, [0.025, 0.975])))


def analyse_units(frame, all_events, units, config, version, clean_target=False):
    effects, coverage, trajectories = [], [], []
    rng = np.random.default_rng(config.seed)
    features = list(METRICS)
    for unit in units:
        date_mask = frame.date.between(unit['start'] - pd.Timedelta(days=config.lookback_days),
                                       unit['end'] + pd.Timedelta(days=config.lookback_days))
        subset = frame[date_mask].copy()
        subset['phase'] = observation_phase(subset.date, unit, config)
        lo, hi = unit['lo'] - config.tolerance_m, unit['hi'] + config.tolerance_m
        if version == 'v0':
            target_mask = (subset.window_start <= hi) & (subset.window_end >= lo)
        else:
            target_mask = (subset.window_start >= lo) & (subset.window_end <= hi)
        control_mask = ((subset.window_end < lo - config.control_buffer_m)
                        | (subset.window_start > hi + config.control_buffer_m))
        nearby = all_events[(all_events.start <= unit['end'] + pd.Timedelta(days=config.lookback_days))
                            & (all_events.end >= unit['start'] - pd.Timedelta(days=config.lookback_days))]
        # Reference windows never overlap any mapped operation in the observation period.
        for event in nearby.itertuples():
            overlap = (subset.window_start <= event.hi + config.tolerance_m) & (subset.window_end >= event.lo - config.tolerance_m)
            control_mask &= ~overlap
        contaminated = np.zeros(len(subset), dtype=bool)
        if clean_target:
            for event in nearby[~nearby.event_id.isin(unit['event_ids'])].itertuples():
                dates = subset.date.between(event.start - pd.Timedelta(days=3), event.end + pd.Timedelta(days=3))
                overlaps = (subset.window_start <= event.hi + config.tolerance_m) & (subset.window_end >= event.lo - config.tolerance_m)
                contaminated |= (dates & overlaps).to_numpy()
        removed_target = (target_mask.to_numpy() & contaminated & (subset.phase.to_numpy() != 'excluded'))
        target_mask &= ~contaminated
        for direction in sorted(subset.direction.unique()):
            directed = subset[subset.direction == direction]
            target = directed.loc[target_mask.loc[directed.index] & (directed.phase != 'excluded')].copy()
            controls = directed.loc[control_mask.loc[directed.index] & (directed.phase != 'excluded')].copy()
            before_common = len(target)
            available_daily = target.groupby(['date', 'phase'])[features].median().reset_index()
            available_counts = available_daily.groupby('phase').date.nunique()
            available_pre = int(available_counts.get('pre', 0))
            available_post = int(available_counts.get('post', 0))
            if version != 'v0':
                bins = common_bins(target, config.min_dates_per_side)
                target = target[target.space_bin.isin(bins)]
                control_bins = common_bins(controls, config.min_dates_per_side)
                controls = controls[controls.space_bin.isin(control_bins)]
            else:
                bins = set(target.space_bin)
            target_pass = target.groupby(['pass_id', 'date', 'phase', 'space_bin'])[features].median()
            target_pass = target_pass.groupby(level=['pass_id', 'date', 'phase']).median()
            control_pass = controls.groupby(['pass_id', 'date', 'phase', 'space_bin'])[features].median()
            control_pass = control_pass.groupby(level=['pass_id', 'date', 'phase']).median()
            raw = target_pass.reset_index()
            raw_daily = raw.groupby(['date', 'phase'])[features].median().reset_index()
            paired = target_pass.join(control_pass, lsuffix='_target', rsuffix='_control', how='inner')
            residual = pd.DataFrame(index=paired.index)
            for feature in features:
                residual[feature] = paired[f'{feature}_target'] - paired[f'{feature}_control']
            daily = residual.reset_index().groupby(['date', 'phase'])[features].median().reset_index()
            active = raw_daily if version == 'v0' else daily
            counts = active.groupby('phase').date.nunique()
            pre_dates, post_dates = int(counts.get('pre', 0)), int(counts.get('post', 0))
            eligible = pre_dates >= config.min_dates_per_side and post_dates >= config.min_dates_per_side
            reason = ('available' if eligible else 'insufficient_target_dates'
                      if min(available_pre, available_post) < config.min_dates_per_side
                      else 'no_common_target_bins' if not bins else 'insufficient_paired_dates')
            coverage.append({
                'version': version, 'unit_id': unit['unit_id'], 'direction': str(direction),
                'record_count': unit['record_count'], 'start': unit['start'].date().isoformat(),
                'end': unit['end'].date().isoformat(), 'lo_m': unit['lo'], 'hi_m': unit['hi'],
                'target_windows_before_bin_matching': before_common, 'target_windows': len(target),
                'target_passes': len(target_pass), 'paired_passes': len(paired),
                'target_bins': len(bins), 'pre_dates': pre_dates, 'post_dates': post_dates,
                'available_pre_dates': available_pre, 'available_post_dates': available_post,
                'eligible': eligible, 'reason': reason,
                'uncertain_mapping_records': unit.get('uncertain_mapping_records', 0),
                'excluded_contaminated_target_windows': int(removed_target[subset.direction.to_numpy() == direction].sum()),
                'event_ids': ';'.join(unit['event_ids']),
            })
            for kind, table in [('target', raw_daily), ('available_target', available_daily), ('target_minus_reference', daily)]:
                for row in table.itertuples(index=False):
                    for feature in features:
                        value = float(getattr(row, feature))
                        if np.isfinite(value):
                            trajectories.append({'version': version, 'unit_id': unit['unit_id'],
                                                 'direction': str(direction), 'feature': feature, 'kind': kind,
                                                 'date': row.date.date().isoformat(), 'phase': row.phase, 'value': value})
            if not eligible:
                continue
            for feature in features:
                pre = active.loc[active.phase == 'pre', feature].dropna().to_numpy()
                post = active.loc[active.phase == 'post', feature].dropna().to_numpy()
                if len(pre) < config.min_dates_per_side or len(post) < config.min_dates_per_side:
                    continue
                effect = float(post.mean() - pre.mean())
                lower, upper = ci_date_difference(pre, post, config, rng)
                raw_pre = raw_daily.loc[raw_daily.phase == 'pre', feature].dropna()
                raw_post = raw_daily.loc[raw_daily.phase == 'post', feature].dropna()
                effects.append({'version': version, 'unit_id': unit['unit_id'], 'direction': str(direction),
                                'feature': feature, 'effect_log': effect, 'multiplicative_change': float(np.exp(effect)),
                                'ci_lower': lower, 'ci_upper': upper,
                                'ci_scope': 'conditional_date_bootstrap_not_across_events' if lower is not None else 'not_estimated_fewer_than_four_dates',
                                'pre_dates': len(pre), 'post_dates': len(post),
                                'raw_log_difference': float(raw_post.mean() - raw_pre.mean()),
                                'record_count': unit['record_count']})
    effect_columns = ['version', 'unit_id', 'direction', 'feature', 'effect_log',
                      'multiplicative_change', 'ci_lower', 'ci_upper', 'ci_scope',
                      'pre_dates', 'post_dates', 'raw_log_difference', 'record_count']
    trajectory_columns = ['version', 'unit_id', 'direction', 'feature', 'kind', 'date', 'phase', 'value']
    return pd.DataFrame(effects, columns=effect_columns), pd.DataFrame(coverage), pd.DataFrame(trajectories, columns=trajectory_columns)


def label_budget_demo(frame, config):
    """Development demo by labeled collection date; dates are NOT independent events."""
    train = frame[frame.date.dt.year == 2014].copy()
    test = frame[frame.date.dt.year == 2015].copy()
    features = list(METRICS)
    relative = frame[features] - frame.groupby('pass_id')[features].transform('median')
    rel_features = [f'{feature}_relative' for feature in features]
    frame_relative = frame.copy()
    frame_relative[rel_features] = relative
    train = frame_relative.loc[train.index]
    test = frame_relative.loc[test.index]
    dates = sorted(train.date.unique())
    budgets = sorted(set([4, 8, 16, len(dates)]))
    output, selection_rows = [], []
    prediction_parts = []
    for allocation in range(3):
        rng = np.random.default_rng(config.seed + allocation)
        positive_dates = [d for d in dates if train.loc[train.date == d, 'label'].sum() > 0]
        negative_dates = [d for d in dates if train.loc[train.date == d, 'label'].sum() == 0]
        anchors = [rng.choice(positive_dates), rng.choice(negative_dates)]
        remaining = [d for d in dates if d not in anchors]
        rng.shuffle(remaining)
        ordered_dates = anchors + remaining
        for budget in budgets:
            chosen = ordered_dates[:budget]
            labelled = train[train.date.isin(chosen)].copy()
            assert labelled.label.nunique() == 2
            for date in chosen:
                selection_rows.append({'allocation': allocation, 'date_budget': budget,
                                       'date': pd.Timestamp(date).date().isoformat()})
            # Equal total weight per labeled date; class balancing is handled by LR.
            weights = 1.0 / labelled.groupby('date').date.transform('size').to_numpy()
            weights *= len(weights) / weights.sum()
            branches = {'absolute': features, 'absolute_plus_relative': features + rel_features}
            scores = {}
            for branch, columns in branches.items():
                model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                      LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs', max_iter=1500))
                with threadpool_limits(limits=2):
                    model.fit(labelled[columns], labelled.label, logisticregression__sample_weight=weights)
                    scores[branch] = model.predict_proba(test[columns])[:, 1]
            history = labelled.groupby('position_key').label.mean()
            scores['position_history'] = test.position_key.map(history).fillna(labelled.label.mean()).to_numpy()
            for branch, prediction in scores.items():
                all_negative = test.groupby('pass_id').label.transform('sum') == 0
                output.append({'allocation': allocation, 'date_budget': budget, 'branch': branch,
                               'labelled_windows': len(labelled), 'labelled_passes': labelled.pass_id.nunique(),
                               'labelled_positive_windows': int(labelled.label.sum()),
                               'average_precision': float(average_precision_score(test.label, prediction)),
                               'roc_auc': float(roc_auc_score(test.label, prediction)),
                               'all_negative_mean_score': float(prediction[all_negative].mean()),
                               'test_windows': len(test), 'test_passes': test.pass_id.nunique(),
                               'test_prevalence': float(test.label.mean())})
                if allocation == 0 and budget == len(dates):
                    part = test[['pass_id', 'position_key', 'date_str', 'label']].copy()
                    part['branch'], part['score'] = branch, prediction
                    prediction_parts.append(part)
    # Same labeled dates/allocation are used across all branches.
    return pd.DataFrame(output), pd.DataFrame(selection_rows), pd.concat(prediction_parts, ignore_index=True)


def run(config=Config(), output=None):
    if output is None:
        base = HERE / 'output'
        base.mkdir(exist_ok=True)
        index = 1
        while (base / f'run_20261009_{index:03d}').exists():
            index += 1
        output = base / f'run_20261009_{index:03d}'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    print('Reading selected physical features and event records...', flush=True)
    frame, events, paths, audit = load_inputs()
    frame['space_bin'] = np.floor(frame.center_pos / config.spatial_bin_m).astype(int)
    full_campaigns = build_campaigns(events, config)
    reliable_events = events[~events.is_tamping | (events.spatial_mapping_quality == 'corridor_same_region_candidate')]
    reliable_campaigns = build_campaigns(reliable_events, config)
    naive_units = []
    for event in events[events.is_tamping].itertuples():
        naive_units.append({'unit_id': event.event_id, 'start': event.start, 'end': event.end,
                            'lo': event.lo, 'hi': event.hi, 'event_ids': [event.event_id],
                            'record_count': 1, 'source': 'record',
                            'uncertain_mapping_records': int(event.spatial_mapping_quality != 'corridor_same_region_candidate')})
    analyses = {}
    for version, units, cleaning in [('v0', naive_units, False), ('v1', full_campaigns, False),
                                     ('v2', reliable_campaigns, True)]:
        print(f'{version}: {len(units)} analysis units', flush=True)
        analyses[version] = analyse_units(frame, events, units, config, version, cleaning)
        for suffix, table in zip(['effects', 'coverage', 'trajectories'], analyses[version]):
            table.to_csv(output / f'{version}_{suffix}.csv', index=False, encoding='utf-8-sig')
    sensitivity = []
    for gap in [14, 30, 60]:
        varied = Config(**{**asdict(config), 'campaign_gap_days': gap})
        sensitivity.append({'gap_days': gap, 'all_record_campaigns': len(build_campaigns(events, varied)),
                            'reliable_record_campaigns': len(build_campaigns(reliable_events, varied))})
    print('Fitting date-label-budget development baselines...', flush=True)
    learning, selections, predictions = label_budget_demo(frame, config)
    for name, table in [('label_budget', learning), ('labelled_dates', selections), ('development_predictions', predictions)]:
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    def unit_records(units):
        return [{**u, 'start': u['start'].date().isoformat(), 'end': u['end'].date().isoformat()} for u in units]
    payload = {
        'config': asdict(config), 'audit': audit, 'features': METRICS,
        'campaigns': {'v0': unit_records(naive_units), 'v1': unit_records(full_campaigns), 'v2': unit_records(reliable_campaigns)},
        'versions': {version: {'effects': records(a), 'coverage': records(b), 'trajectories': records(c)}
                     for version, (a, b, c) in analyses.items()},
        'label_budget': records(learning), 'grouping_sensitivity': sensitivity,
        'boundaries': [
            'Exploratory 2014/2015 development analysis, not independent confirmation.',
            'Campaigns are grouping hypotheses, not verified independent interventions.',
            'Reference segments have no mapped work in the candidate table; this does not establish healthy truth.',
            'No speed/weather adjustment; same-pass subtraction addresses only shared changes.',
            'Numeric direction strata do not establish alignment with the maintenance-log track direction.',
            'Date-label budgets measure collection-date labeling, not K independent defect events.',
            'Conditional bootstrap intervals assume exchangeable dates within a phase and do not capture temporal autocorrelation or event generalization.',
        ],
    }
    write_json(output / 'results.json', payload)
    from dashboard import build_dashboard, write_summary
    build_dashboard(payload, output / 'demo.html')
    write_summary(payload, output / 'RESULTS_CN.md')
    manifest = {
        'status': 'complete', 'reported_date': config.report_date, 'execution_utc': datetime.now(timezone.utc).isoformat(),
        'config': asdict(config), 'python': platform.python_version(),
        'software_versions': {name: importlib.metadata.version(name) for name in
                              ['numpy', 'pandas', 'pyarrow', 'scikit-learn', 'threadpoolctl', 'plotly']},
        'inputs': {name: {'path': str(path.relative_to(ROOT)), 'sha256': sha256(path)} for name, path in paths.items()},
        'source_sha256': sha256(Path(__file__)),
        'dashboard_source_sha256': sha256(HERE / 'dashboard.py'),
        'outputs_sha256': {p.name: sha256(p) for p in output.glob('*') if p.is_file()},
    }
    write_json(output / 'manifest.json', manifest)
    write_json(HERE / 'latest_run.json', {'run_path': str(output.relative_to(HERE)), 'reported_date': config.report_date})
    relative_page = (output.relative_to(HERE) / 'demo.html').as_posix()
    (HERE / 'index.html').write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f'<title>Route 2 Demo</title><meta http-equiv="refresh" content="0;url={relative_page}">'
        f'<p><a href="{relative_page}">Open the latest completed demo</a></p></html>', encoding='utf-8')
    write_summary(payload, HERE / 'RESULTS_CN.md')
    print(f'Completed: {output}', flush=True)
    for version, (_, coverage, _) in analyses.items():
        print(version, 'eligible campaign/record-direction strata:', int(coverage.eligible.sum()), '/', len(coverage), flush=True)
    print(learning.groupby(['date_budget', 'branch']).average_precision.mean().round(4).to_string(), flush=True)
    return output


if __name__ == '__main__':
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--window-days', type=int, default=60)
    args = parser.parse_args()
    run(Config(lookback_days=args.window_days), args.output)
