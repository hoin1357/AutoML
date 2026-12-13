import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from harness.model_lab.components import ConvexBlendEnsemble, ModularPipeline, TwoStageResidualPipeline


def _temporal_frame():
    dates = pd.date_range('2025-01-01', periods=16)
    return pd.DataFrame({'origin': dates, 'event': dates, 'released': dates,
                         'x': np.arange(16, dtype=float), 'label': np.arange(16, dtype=float) + 10})


def _external_history(frame):
    previous = frame.iloc[[0]].copy()
    for column in ['origin', 'event', 'released']:
        previous[column] -= pd.Timedelta(days=1)
    previous['label'] = 999.0
    return pd.concat([previous, frame], ignore_index=True)


def _constant(value):
    def factory(estimator_id, *, task, objective, seed, params):
        return DummyRegressor(strategy='constant', constant=value)
    return factory


def _rolling_context(history):
    return {'origin_col': 'origin', 'target_on_col': 'event', 'available_on_col': 'released',
            'history_policy': 'rolling_observed', 'history_df': history}


def test_pipeline_folds_replay_external_history_and_mask_late_features():
    frame = _temporal_frame()
    frame['published'] = frame.origin
    frame.loc[12:13, 'published'] += pd.Timedelta(days=1)
    history = _external_history(frame)
    # Day 13's label is published exactly at day 14's origin, hence first visible on day 15.
    history.loc[13, 'released'] = frame.origin.iloc[13]
    seen = {}

    def hook(row, context):
        visible = context['history_df']
        seen.setdefault(row.origin.iloc[0], []).append((visible.label.tolist(), row.x.iloc[0]))
        return pd.DataFrame({'history_count': [len(visible)]})

    context = _rolling_context(history)
    context['feature_available_on'] = {'x': 'published'}
    model = ModularPipeline('regression', ['x'], 'linear_regularized', param_grid=[{}], feature_hook=hook)
    state = model.fit(frame, 'label', context)
    assert any(index == 13 for index in state['tuning']['validation_indices'])
    for labels, feature in seen[frame.origin.iloc[13]]:
        assert labels[0] == 999 and frame.label.iloc[12] not in labels
        assert np.isnan(feature)
    for labels, feature in seen[frame.origin.iloc[14]]:
        assert labels[0] == 999 and labels[-1] == frame.label.iloc[13]
        assert feature == frame.x.iloc[14]


def test_blend_oof_replays_matured_labels_between_origins_without_external_history():
    frame = _temporal_frame()
    frame['published'] = frame.origin
    frame.loc[13, 'published'] += pd.Timedelta(days=1)
    seen = {}

    def hook(row, context):
        assert set(row) == {'origin', 'x'}
        if row.origin.iloc[0] == frame.origin.iloc[13]:
            assert row.x.isna().all()
        seen.setdefault(row.origin.iloc[0], []).append(context['history_df'].label.tolist())
        return pd.DataFrame({'history_count': [len(context['history_df'])]})

    model = ConvexBlendEnsemble('regression', [
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(0), 'feature_hook': hook},
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(10)},
    ])
    context = _rolling_context(None)
    context['feature_available_on'] = {'x': 'published'}
    model.fit(frame, 'label', context)
    origin = frame.origin.iloc[13]
    assert seen[origin] == [frame.label.iloc[:13].tolist()] * 2


def test_pipeline_respects_disabled_history_during_fit_validation_and_replay():
    frame = _temporal_frame()
    context = {**_rolling_context(None), 'history_enabled': False}
    seen = []

    def hook(row, current):
        seen.append(current['history_df'])
        return pd.DataFrame({'feature': [1.]})

    model = ModularPipeline('regression', ['x'], 'linear_regularized', param_grid=[{}], feature_hook=hook,
                            history_config={'lags': [1], 'windows': [], 'same_weekday_windows': []})
    state = model.fit(frame, 'label', context)
    assert not len(state['history']['label'])
    model.predict(frame.iloc[[-1]], state)
    assert seen and all(history is None for history in seen)


def test_pipeline_ranking_queries_use_origin_before_entity_group(monkeypatch):
    from harness.model_lab.components import pipeline

    frame = pd.DataFrame({'x': range(6), 'y': [0, 1, 2] * 2,
                          'origin': ['2025-01-01'] * 3 + ['2025-01-02'] * 3, 'entity': ['a', 'b', 'c'] * 2})
    captured = []
    monkeypatch.setattr(pipeline, 'fit_estimator', lambda *args, **kwargs: captured.append(kwargs['groups']))
    model = ModularPipeline('ranking', ['x'], 'lightgbm', estimator_factory=_constant(0))
    model.fit(frame, 'y', {'origin_col': 'origin', 'group_col': 'entity'})
    np.testing.assert_array_equal(captured[0], frame.origin)


def test_blend_uses_context_objective_and_preserves_member_seeds():
    frame = pd.DataFrame({'x': [0.] * 40, 'y': [0., 0., 0., 10.] * 10})
    model = ConvexBlendEnsemble('regression', [
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(0), 'seed': 97},
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(10)},
    ], seed=11, split_options={'n_inner_folds': 3})
    default = model.fit(frame, 'y')
    cost = model.fit(frame, 'y', {'objective_spec': {'metric_id': 'asymmetric_cost',
                                                     'params': {'under_cost': 5., 'over_cost': 1.}}})
    np.testing.assert_allclose(default['blend_weights'], [1., 0.], atol=1e-8)
    np.testing.assert_allclose(cost['blend_weights'], [0., 1.], atol=1e-8)
    assert [m['config']['seed'] for m in cost['models']] == [97, 12]


def test_blend_weights_use_the_registered_population():
    frame = pd.DataFrame({'x': [0.] * 40, 'y': [0., 0., 0., 10.] * 10, 'phase': [0, 0, 0, 1] * 10})
    model = ConvexBlendEnsemble('regression', [
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(value)}
        for value in (0, 10)
    ], split_options={'n_inner_folds': 3})
    context = {'primary_slice': {'slice_id': 'finals', 'column': 'phase', 'op': 'eq', 'value': 1}}
    result = model.fit(frame, 'y', context)
    np.testing.assert_allclose(result['blend_weights'], [0., 1.], atol=1e-8)
    with pytest.raises(ValueError, match='No eligible inner validation rows'):
        model.fit(frame.assign(phase=0), 'y', context)


def test_blend_weights_use_official_fold_mean_for_unequal_groups():
    frame = pd.DataFrame({'x': np.arange(12), 'y': [10.] * 8 + [0.] * 4,
                          'group': ['large'] * 8 + ['small-a'] * 2 + ['small-b'] * 2})
    model = ConvexBlendEnsemble('regression', [
        {'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'estimator_factory': _constant(value)}
        for value in (0, 10)
    ], split_options={'group_col': 'group', 'n_inner_folds': 3})

    state = model.fit(frame, 'y', {'objective_spec': {'metric_id': 'mae'}})

    # The large fold favors 10, while two small folds favor 0. Pooled MAE would choose 10.
    np.testing.assert_allclose(state['blend_weights'], [1., 0.], atol=1e-8)


@pytest.mark.parametrize('metric', ['avg_decision_cost', 'f1'])
def test_blend_calibrates_empirical_thresholds_inside_each_training_fold(metric, monkeypatch):
    dates = pd.date_range('2025-01-01', periods=36, tz='UTC')
    positive = np.arange(36) % 2 == 1
    frame = pd.DataFrame({'origin': dates, 'y': np.where(positive, 'yes', 'no'),
                          'first': np.where(positive, .49, .1), 'second': np.where(positive, .5, .4)})
    model = ConvexBlendEnsemble('binary', [
        {'feature_cols': [column], 'estimator_id': 'linear_regularized'} for column in ['first', 'second']
    ], split_options={'origin_col': 'origin', 'n_inner_folds': 2}, selection_metric=metric)
    fit = ModularPipeline.fit
    calls = []

    def record_fit(pipeline, training, target_col, context):
        pipeline.training_rows = tuple(training.index)
        return fit(pipeline, training, target_col, context)

    def fixture_probability(pipeline, evaluation, state, context):
        calls.append((pipeline.training_rows, tuple(evaluation.index)))
        return evaluation[pipeline.config['feature_cols'][0]].to_numpy()

    monkeypatch.setattr(ModularPipeline, 'fit', record_fit)
    monkeypatch.setattr(ModularPipeline, 'predict', fixture_probability)
    context = {'classes': ['no', 'yes'], 'threshold_policy': 'bayes_cost'}
    bayes = model.fit(frame, 'y', context)
    np.testing.assert_allclose(bayes['blend_weights'], [0., 1.], atol=1e-8)

    calls.clear()
    empirical = model.fit(frame, 'y', {**context, 'threshold_policy': 'empirical_calibration'})
    np.testing.assert_allclose(empirical['blend_weights'], [.5, .5], atol=1e-8)
    assert calls == [
        (tuple(range(12)), tuple(range(12, 24))), (tuple(range(24)), tuple(range(24, 36))),
    ] * 2 + [
        (tuple(range(8)), tuple(range(8, 12))),
    ] * 2 + [
        (tuple(range(16)), tuple(range(16, 24))),
    ] * 2


def test_two_stage_retains_actual_history_and_uses_only_oof_labels_as_residual_history():
    frame = _temporal_frame()
    history = _external_history(frame)
    context = _rolling_context(history)
    seen = []

    def count_past(row, context):
        seen.append(context['history_df'].label.tolist())
        return pd.DataFrame({'history_count': [len(context['history_df'])]})

    model = TwoStageResidualPipeline(['x'],
        {'estimator_id': 'linear_regularized', 'estimator_factory': _constant(5)},
        {'estimator_id': 'linear_regularized', 'feature_hook': count_past,
         'history_config': {'lags': [1], 'windows': [], 'same_weekday_windows': []}})
    state = model.fit(frame, 'label', context)
    residual_history = state['stage2']['feature_history']['label']
    assert all(label is None for label in residual_history[:-4])
    assert residual_history[-4:].tolist() == (frame.label.iloc[-4:] - 5).tolist()
    assert seen[0][0] == 999

    evaluation = frame.iloc[[-1]].drop(columns='label').copy()
    for column in ['origin', 'event', 'released']:
        evaluation[column] += pd.Timedelta(days=1)
    np.testing.assert_array_equal(model.predict(evaluation, state), model.predict(evaluation, state, context))
    changed = history.copy()
    changed.loc[0, 'label'] = 1234
    model.predict(evaluation, state, _rolling_context(changed))
    assert seen[-1][0] == 1234
