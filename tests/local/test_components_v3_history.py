"""Regression checks for exact-day features and per-origin availability."""

import numpy as np
import pandas as pd
import pytest

from harness.model_lab.components.features import (
    _history_at_origin,
    _mask_unavailable_features,
    build_rolling_history_features,
)


@pytest.mark.parametrize('column,values', [
    ('y', ['1.25', '2.5']),
    ('feature', ['001', '002']),
    ('feature', [1.0, '002']),
    ('feature', [1 + 2j, 3 + 4j]),
])
def test_rolling_history_rejects_nonnumeric_values(column, values):
    history = pd.DataFrame({'event': ['2025-01-01', '2025-01-02'], 'y': [1., 2.], 'feature': [3., 4.]})
    history[column] = values
    frame = pd.DataFrame({'origin': ['2025-01-03']})
    with pytest.raises(ValueError, match='Rolling history columns must contain real numeric values'):
        build_rolling_history_features(frame, history, target_col='y', origin_col='origin', target_on_col='event',
                                       history_feature_cols=['feature'])


def test_rolling_history_accepts_numeric_values_with_missing_entries():
    history = pd.DataFrame({
        'event': ['2025-01-01', '2025-01-02', '2025-01-03'],
        'y': pd.Series([5, pd.NA, 7], dtype='Int64'),
        'feature': pd.Series([2.0, pd.NA, np.inf], dtype=object),
    })
    frame = pd.DataFrame({'origin': ['2025-01-04']})
    features = build_rolling_history_features(frame, history, target_col='y', origin_col='origin', target_on_col='event',
                                             history_feature_cols=['feature'], lags=(1, 2))
    np.testing.assert_allclose(features[['y_lag_1', 'y_lag_2']].iloc[0], [7., 5.])
    assert features['feature_lag_1'].iloc[0] == 2.
    assert np.isnan(features['feature_lag_2'].iloc[0])
    assert np.isposinf(history['feature'].iloc[2])


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('clocks', ['ordered', 'duplicate', 'late', 'missing'])
def test_batched_observations_match_single_row_replay_exactly(clocks, strict):
    dates = pd.date_range('2025-01-01', periods=20, tz='UTC')
    source = pd.DataFrame(dict(origin=dates, event=dates + pd.Timedelta(days=1),
                               release=dates + pd.Timedelta(days=2), y=np.arange(20, dtype=float)))
    source.loc[3, 'y'] = np.nan
    if clocks == 'duplicate':
        source.loc[2, 'origin'] = dates[1]
    elif clocks == 'late':
        source.loc[1, 'release'] = dates[-1]
    elif clocks == 'missing':
        source.loc[2, 'event'] = pd.NaT
    groups = [1, '01', None]
    history = pd.concat([source.assign(group=g, y=source.y + i * 10) for i, g in enumerate(groups)])
    history = history.sample(frac=1, random_state=17)
    frame = pd.DataFrame({'origin': list(dates[[10, 8, 19, 2, 1, 0, 18]]) + [dates[2] + pd.Timedelta(seconds=1)],
                          'group': [1, None, '01', '01', 'unseen', None, 1, None]}, index=[0] * 8)
    options = dict(target_col='y', origin_col='origin', target_on_col='event', available_on_col='release',
                   group_col='group', strict_history=strict, lags=(1, 2, 7), windows=(2, 7),
                   stats=('mean', 'median', 'std', 'ewma', 'trend'), same_weekday_windows=(2,))
    batch = build_rolling_history_features(frame, history, **options)
    single = pd.concat([build_rolling_history_features(frame.iloc[[i]], history, **options) for i in range(len(frame))])
    pd.testing.assert_frame_equal(batch, single, check_exact=True)


def test_subsecond_decision_is_not_rounded_down_to_a_coarser_history_clock():
    dates = pd.date_range('2025-01-01', periods=3, tz='UTC')
    history = pd.DataFrame(dict(y=[1., 2., 3.], event=dates.as_unit('s')))
    queries = pd.DataFrame(dict(origin=dates.as_unit('ns') + pd.Timedelta(1, unit='ns')))
    result = build_rolling_history_features(queries, history, target_col='y', origin_col='origin', target_on_col='event')
    assert result.y_lag_1.to_list() == [1., 2., 3.]


def test_calendar_windows_on_irregular_utc_dates_and_duplicate_days():
    history = pd.DataFrame({
        'event': ['2025-01-01', '2025-01-04 09:00', '2025-01-04 22:00-03:00',
                  '2025-01-05 10:00', '2025-01-07', '2025-01-08 08:00'],
        'released': ['2025-01-02', '2025-01-04 11:00', '2025-01-05 10:00',
                     '2025-01-06', '2025-01-08 12:00', '2025-01-08 08:00'],
        'y': [2., 4., 8., 12., 1000., 2000.],
    })
    frame = pd.DataFrame({'origin': ['2025-01-08 12:00', '2025-01-09 12:00']}, index=[4, 4])
    options = dict(target_col='y', origin_col='origin', target_on_col='event', available_on_col='released',
                   lags=(1, 2, 3, 4, 7), windows=(1, 3, 4), strict_history=True, same_weekday_windows=())
    observed = build_rolling_history_features(frame, history, **options)
    calendar = build_rolling_history_features(frame, history, window_unit='calendar_days', **options)
    pd.testing.assert_frame_equal(
        calendar, build_rolling_history_features(frame, history, lag_unit='calendar_days', **options),
    )
    assert observed.iloc[0].y_lag_1 == 2000.
    assert calendar.iloc[0].y_lag_3 == 10.
    assert calendar.iloc[0].y_lag_4 == 4.
    assert calendar.iloc[0].y_lag_7 == 2.
    assert calendar.iloc[0].y_rolling_mean_3 == 10.
    assert calendar.iloc[0].y_rolling_mean_4 == 7.
    assert np.isnan(calendar.iloc[0].y_lag_1)
    assert np.isnan(calendar.iloc[0].y_lag_2)
    assert np.isnan(calendar.iloc[0].y_rolling_mean_1)
    assert calendar.iloc[1].y_lag_1 == 2000.
    assert calendar.iloc[1].y_lag_2 == 1000.
    shuffled = history.sample(frac=1, random_state=42)
    for pos in range(len(frame)):
        single = build_rolling_history_features(frame.iloc[[pos]], shuffled, window_unit='calendar_days', **options)
        pd.testing.assert_frame_equal(calendar.iloc[[pos]], single)


def test_history_eligibility_is_per_origin_and_uses_published_values_only():
    history = pd.DataFrame({
        'origin': ['2025-01-01', '2025-01-02', '2025-01-02', '2025-01-03'],
        'event': ['2025-01-02', '2025-01-02', '2025-01-02', '2025-01-01'],
        'released': ['2025-01-02', '2025-01-03', '2025-01-02', '2025-01-01'],
        'feature_release': ['2025-01-03', '2025-01-02', None, '2025-01-01'],
        'known': [10., 20., 30., 40.],
        'y': [1., 2., np.nan, 4.],
    })
    options = dict(origin='2025-01-03', target_on_col='event', origin_col='origin',
                   available_on_col='released', target_col='y', feature_available_on={'known': 'feature_release'})
    strict = _history_at_origin(history, **options)
    assert strict.index.tolist() == [0]
    assert strict.y.tolist() == [1.]
    assert strict[['known', 'feature_release']].isna().all().all()
    inclusive = _history_at_origin(history, strict=False, history_max_origins=1, **options)
    assert inclusive.index.tolist() == [1, 2]
    assert inclusive.known.iloc[0] == 20.
    assert np.isnan(inclusive.known.iloc[1])
    assert _history_at_origin(history, history_max_origins=0, **options).empty
    exogenous = _history_at_origin(history.drop(columns='y'), **options)
    assert exogenous.index.tolist() == [0, 2]
    assert history.known.tolist() == [10., 20., 30., 40.]

    history.loc[2, 'feature_release'] = '2025-01-02'
    features = build_rolling_history_features(
        pd.DataFrame({'origin': ['2025-01-03']}), history, strict_history=True,
        history_feature_cols=['known'], **{key: value for key, value in options.items() if key != 'origin'},
    )
    assert features.y_lag_1.iloc[0] == 1.
    assert features.known_lag_1.iloc[0] == 30.


def test_direct_features_mask_publication_at_each_row_and_accept_pre_masked_views():
    frame = pd.DataFrame({
        'origin': ['2025-01-03', '2025-01-04', '2025-01-05'],
        'row_release': ['2025-01-03', '2025-01-05', '2025-01-04'],
        'weather_release': ['2025-01-03', '2025-01-03', None],
        'weather': [12., 13., 14.],
        'x': [1., 2., 3.],
        'y': [5., 6., 7.],
    }, index=[0, 0, 1])
    options = dict(origin_col='origin', available_on_col='row_release',
                   feature_available_on={'weather': 'weather_release'}, structural_cols=('y',))
    masked = _mask_unavailable_features(frame, **options)
    np.testing.assert_allclose(masked.weather, [12., np.nan, np.nan])
    np.testing.assert_allclose(masked.x, [1., np.nan, 3.])
    pd.testing.assert_series_equal(masked.y, frame.y)
    pre_masked = masked.drop(columns=['row_release', 'weather_release'])
    pd.testing.assert_frame_equal(_mask_unavailable_features(pre_masked, **options), pre_masked)

    # Training views already mask predictors at their own origin and omit their clocks.
    history = pre_masked.assign(event=['2025-01-03', '2025-01-04', '2025-01-05'])
    one = pd.DataFrame({'origin': ['2025-01-06']})
    result = build_rolling_history_features(
        one, history, target_col='y', origin_col='origin', target_on_col='event',
        feature_available_on={'weather': 'weather_release'}, history_feature_cols=['weather'],
    )
    assert result.weather_lag_1.iloc[0] == 12.


def test_calendar_window_options_validate_and_allow_large_spans():
    history = pd.DataFrame({'event': ['2025-01-01'], 'y': [1.]})
    frame = pd.DataFrame({'origin': ['2025-01-03']})
    options = dict(target_col='y', origin_col='origin', target_on_col='event')
    with pytest.raises(ValueError, match='window_unit'):
        build_rolling_history_features(frame, history, window_unit='weeks', **options)
    with pytest.raises(ValueError, match='history_max_origins'):
        build_rolling_history_features(frame, history, history_max_origins=-1, **options)
    wide = build_rolling_history_features(frame, history, window_unit='calendar_days', lags=(1_000_000,),
                                          windows=(1_000_000,), **options)
    assert wide.y_rolling_mean_1000000.iloc[0] == 1.
    assert np.isnan(wide.y_lag_1000000.iloc[0])


def test_variable_settlement_dates_gate_history_without_indexing_calendar_features():
    history = pd.DataFrame({
        'origin': ['2025-01-06', '2025-01-08', '2025-01-13', '2025-01-18'],
        'event': ['2025-01-07', '2025-01-09', '2025-01-20', '2025-01-19'],
        'y': [10., 30., 900., 50.],
    })
    frame = pd.DataFrame({'origin': ['2025-01-20'], 'event': ['2025-01-24']})
    options = dict(target_col='y', origin_col='origin', target_on_col='event', lags=(1, 2),
                   windows=(7,), same_weekday_windows=(1,), lag_unit='calendar_days')

    result = build_rolling_history_features(frame, history, **options)
    np.testing.assert_allclose(result.iloc[0], [np.nan, 50., 50., 10.])
    pd.testing.assert_frame_equal(
        result, build_rolling_history_features(frame.drop(columns='event'), history, **options),
    )
    changed = history.assign(event=['2025-01-09', '2025-01-15', '2025-01-21', '2025-01-18'])
    pd.testing.assert_frame_equal(result, build_rolling_history_features(frame, changed, **options))
    changed.loc[2, 'event'] = '2025-01-19'
    assert build_rolling_history_features(frame, changed, **options).y_same_weekday_mean_1.iloc[0] == 900.


def test_temporal_pipeline_tuning_and_official_batches_use_the_same_predictors():
    from harness.model_lab._referee_data import candidate_batches, candidate_context, parse_recipe
    from harness.model_lab.components import ModularPipeline
    from harness.model_lab.components.tuning import inner_split

    origins = pd.date_range('2025-01-01', periods=32, tz='UTC')
    positions = np.arange(len(origins))
    source = pd.DataFrame({
        'x': positions.astype(float), 'origin': origins, 'record_id': positions,
        'cohort': origins + pd.Timedelta(days=1),
        'event': origins + pd.to_timedelta(np.take([0, 1, 4, 2], positions % 4), unit='D'),
        'released': origins + pd.to_timedelta((positions % 5 == 0).astype(int), unit='D'),
        'x_published': origins + pd.to_timedelta((positions % 3 == 0).astype(int), unit='D'),
        'y': (positions % 7).astype(float),
    })
    recipe = parse_recipe({
        'task': 'regression', 'target_col': 'y', 'split_mode': 'chronological',
        'origin_col': 'origin', 'target_on_col': 'event', 'available_on_col': 'released',
        'feature_available_on': {'x': 'x_published'}, 'history_policy': 'rolling_observed',
        'row_id_col': 'record_id', 'cohort_on_col': 'cohort', 'cohort_max_lead_days': 1,
        'feature_cols': ['x'], 'holdout_start': '2025-03-01',
        'holdout_sha256': 'a' * 64,
        'folds': [{'train_end': '2025-01-23', 'validation_start': '2025-01-25', 'validation_end': '2025-02-01'}],
        'gate': {'mean_max': 100., 'worst_max': 100., 'min_gain': 0.},
    })
    observed = []

    def feature_hook(row, context):
        assert list(row) == ['x', 'origin']
        visible = context['history_df']
        cutoff = row.origin.iloc[0]
        assert visible.event.lt(cutoff).all()
        assert visible.released.lt(cutoff).all()
        observed.append(row.copy())
        return pd.DataFrame({'history_count': [len(visible)]})

    history = {'lags': [2], 'windows': [7], 'same_weekday_windows': [2], 'window_unit': 'calendar_days'}
    options = dict(task='regression', feature_cols=['x'], estimator_id='linear_regularized',
                   history_config=history, feature_hook=feature_hook)
    context = {**candidate_context(recipe, history=source), 'row_id_col': 'record_id'}
    state = ModularPipeline(**options, param_grid=[{}]).fit(source, 'y', context)
    train, valid = inner_split(source, 'y', origin_col='origin', target_on_col='event', available_on_col='released')
    np.testing.assert_array_equal(state['tuning']['validation_indices'], valid)
    fit_view = pd.concat(observed[:len(source)], ignore_index=True)
    published = source.x_published.le(source.origin) & source.released.le(source.origin)
    pd.testing.assert_series_equal(fit_view.x, source.x.where(published))
    batches, _ = candidate_batches(source.iloc[valid], source, recipe, ('x',))
    pd.testing.assert_frame_equal(fit_view.iloc[valid].reset_index(drop=True), pd.concat(
        [frame for frame, _ in batches], ignore_index=True,
    ))

    pipeline = ModularPipeline(**options)
    frozen = pipeline.fit(source.iloc[train], 'y', context)
    predictions = np.concatenate([pipeline.predict(frame, frozen, batch_context) for frame, batch_context in batches])
    np.testing.assert_allclose(state['tuning']['validation_predictions_original'], predictions, rtol=0, atol=1e-12)
