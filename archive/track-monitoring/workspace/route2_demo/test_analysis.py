"""Checks for grouping, observation boundaries and same-pass confound removal."""
import numpy as np
import pandas as pd

from analysis import Config, METRICS, analyse_units, build_campaigns, common_bins, observation_phase


def test_campaign_grouping_is_transitive_but_spatially_separate():
    events = pd.DataFrame([
        dict(event_id='A', start=pd.Timestamp('2014-05-01'), end=pd.Timestamp('2014-05-03'), lo=0., hi=700., is_tamping=True, spatial_mapping_quality='corridor_same_region_candidate'),
        dict(event_id='B', start=pd.Timestamp('2014-05-25'), end=pd.Timestamp('2014-05-25'), lo=600., hi=900., is_tamping=True, spatial_mapping_quality='corridor_same_region_candidate'),
        dict(event_id='C', start=pd.Timestamp('2014-06-20'), end=pd.Timestamp('2014-06-20'), lo=850., hi=1100., is_tamping=True, spatial_mapping_quality='corridor_same_region_candidate'),
        dict(event_id='D', start=pd.Timestamp('2014-05-25'), end=pd.Timestamp('2014-05-25'), lo=3000., hi=3300., is_tamping=True, spatial_mapping_quality='corridor_same_region_candidate'),
    ])
    grouped = build_campaigns(events, Config())
    assert len(grouped) == 2
    assert set(grouped[0]['event_ids']) == {'A', 'B', 'C'}
    assert grouped[0]['end'] == pd.Timestamp('2014-06-20')


def test_post_period_uses_work_completion_and_excludes_washout():
    unit = {'start': pd.Timestamp('2014-06-01'), 'end': pd.Timestamp('2014-06-10')}
    dates = pd.Series(pd.to_datetime(['2014-05-25', '2014-05-26', '2014-06-08', '2014-06-16', '2014-06-17']))
    assert list(observation_phase(dates, unit, Config())) == ['pre', 'excluded', 'excluded', 'excluded', 'post']


def test_common_spatial_bins_requires_two_dates_on_both_sides():
    data = pd.DataFrame({'phase': ['pre', 'pre', 'post', 'post', 'pre', 'post'],
                         'space_bin': [1, 1, 1, 1, 2, 2],
                         'date': pd.to_datetime(['2014-01-01', '2014-01-02', '2014-02-01', '2014-02-02', '2014-01-01', '2014-02-01'])})
    assert common_bins(data, 2) == {1}


def test_same_pass_reference_removes_shared_change_without_removing_local_change():
    rows = []
    dates = pd.to_datetime(['2014-05-01', '2014-05-05', '2014-06-20', '2014-06-25'])
    for i, date in enumerate(dates):
        shared = 3.0 if i >= 2 else 0.0
        local = 0.4 if i >= 2 else 0.0
        for pos in [400., 450., 1900., 1950.]:
            row = dict(pass_id=f'P{i}', date=date, direction='1', center_pos=pos,
                       window_start=pos - 125, window_end=pos + 125,
                       space_bin=int(pos // 250))
            row.update({feature: shared + (local if pos < 1000 else 0.) for feature in METRICS})
            rows.append(row)
    frame = pd.DataFrame(rows)
    event = dict(unit_id='C01', start=pd.Timestamp('2014-06-01'), end=pd.Timestamp('2014-06-05'),
                 lo=200., hi=800., record_count=1, event_ids=['A'])
    all_events = pd.DataFrame([dict(event_id='A', start=event['start'], end=event['end'], lo=200., hi=800.)])
    effects, coverage, _ = analyse_units(frame, all_events, [event], Config(), 'v1')
    assert coverage.iloc[0].eligible
    assert np.allclose(effects.effect_log, 0.4)
    assert np.allclose(effects.raw_log_difference, 3.4)
    assert effects.ci_lower.isna().all()  # Two dates per side never yield a narrow bootstrap CI.
