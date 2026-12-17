"""Regression coverage for objective-aligned and reproducible model tuning."""

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab.components.estimators import make_standard_estimator
from harness.model_lab.components.tuning import fit_estimator, predict_estimator, tune_estimator, tune_with_optuna


class _ConstantModel:
    def __init__(self, value):
        self.value = value

    def fit(self, features, y):
        return self

    def predict(self, features):
        return np.full(len(features), self.value)


def _constant_factory(_estimator_id, *, params, **options):
    return _ConstantModel(params['value'])


def test_tuning_defaults_to_primary_metric_and_preserves_explicit_mse():
    frame = pd.DataFrame({'feature': range(8)})
    targets = [0, 0, 0, 9] * 2
    options = dict(candidates=[{'value': 0}, {'value': 3}], estimator_factory=_constant_factory,
                   split=(np.arange(4), np.arange(4, 8)))
    default = tune_estimator(frame, targets, **options)
    assert default['best_params'] == {'value': 0}
    assert default['score'] == pytest.approx(2.25)
    mse = tune_estimator(frame, targets, selection_metric='mse', **options)
    assert mse['best_params'] == {'value': 3}
    assert mse['score'] == pytest.approx(15.75)


def test_tuning_and_postprocessing_predictions_use_the_visible_registered_population():
    dates = pd.date_range('2025-01-01', periods=8, tz='UTC')
    frame = pd.DataFrame({'feature': range(8)})
    clocks = pd.DataFrame({'phase': [0, 1] * 4, 'origin': dates, 'ready': dates})
    clocks.loc[5, 'ready'] = dates[6]
    options = dict(candidates=[{'value': 0}, {'value': 9}], estimator_factory=_constant_factory,
                   split=(np.arange(4), np.arange(4, 8)), split_frame=clocks,
                   context={'origin_col': 'origin', 'feature_available_on': {'phase': 'ready'},
                            'primary_slice': {'slice_id': 'finals', 'column': 'phase', 'op': 'eq', 'value': 1}})
    result = tune_estimator(frame, [0, 0, 0, 9] * 2, **options)
    assert result['best_params'] == {'value': 9}
    assert result['validation_indices'].tolist() == [7]
    assert result['validation_predictions_original'].tolist() == [9]
    clocks.loc[7, 'phase'] = 0
    with pytest.raises(ValueError, match='No eligible inner validation rows'):
        tune_estimator(frame, [0, 0, 0, 9] * 2, **options)


@pytest.mark.parametrize('task,expected_score', [('binary', .25), ('multiclass', np.log(2))])
def test_tuning_defaults_use_registered_classification_metric(task, expected_score):
    class UniformClassifier:
        def fit(self, features, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, features):
            return np.full((len(features), 2), .5)

    result = tune_estimator(pd.DataFrame({'feature': range(8)}), [0, 1] * 4, task=task,
                            estimator_factory=lambda *args, **kwargs: UniformClassifier(),
                            split=(np.arange(4), np.arange(4, 8)))
    assert result['score'] == pytest.approx(expected_score)


@pytest.mark.parametrize("capacity,expected", [(None, [1, .75]), (1, [1, 1.25])])
def test_tuning_uses_registered_binary_costs_to_rank_candidates(capacity, expected):
    class ConstantClassifier(_ConstantModel):
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            positive = self.predict(features)
            return np.column_stack((1 - positive, positive))

    result = tune_estimator(
        pd.DataFrame({'feature': range(8)}), [0, 0, 0, 1] * 2, task='binary',
        candidates=[{'value': .1}, {'value': .3}], split=(np.arange(4), np.arange(4, 8)),
        estimator_factory=lambda _id, *, params, **_: ConstantClassifier(params['value']),
        objective_spec=ObjectiveSpec(metric_id='avg_decision_cost', params={'miss_cost': 4, 'false_alarm_cost': 1}),
        context={'threshold_policy': 'bayes_cost', 'miss_cost': 1, 'false_alarm_cost': 1, 'capacity': capacity},
    )

    assert result['best_params'] == {'value': .3 if capacity is None else .1}
    assert [trial['score'] for trial in result['trials']] == pytest.approx(expected)


@pytest.mark.parametrize('metric', ['f1', 'avg_decision_cost'])
@pytest.mark.parametrize('policy,train,threshold,fit_count', [
    ('bayes_cost', [0, 1, 2, 3], .2, 1),
    ('empirical_calibration', [0, 1, 2, 3], .4, 3),
    ('empirical_calibration', [1, 2], .2, 1),
])
def test_tuning_threshold_matches_referee_on_inner_training_rows(metric, policy, train, threshold, fit_count):
    from harness.model_lab._referee_data import candidate_context
    from harness.model_lab.referee import _calibration_folds, _score, _threshold, parse_recipe

    fitted_rows = []

    class FeatureClassifier:
        classes_ = np.array([0, 1])

        def fit(self, features, y):
            self.rows = set(features[:, 0])
            fitted_rows.append(self.rows)

        def predict_proba(self, features):
            positive = features[:, 0]
            assert not self.rows.intersection(positive)
            return np.column_stack((1 - positive, positive))

    frame = pd.DataFrame({'feature': [.05, .2, .4, .65, .3, .55], 'target': [0, 0, 1, 1, 1, 0]}, index=[0] * 6)
    recipe = parse_recipe(dict(
        task='binary', split_mode='stratified_kfold', target_col='target', holdout_sha256='a' * 64,
        classes=[0, 1], threshold_policy=policy, miss_cost=4, false_alarm_cost=1, gate_metric=metric,
    ))
    result = tune_estimator(
        frame, frame['target'], task='binary', split=(train, [4, 5]),
        estimator_factory=lambda *_args, **_kwargs: FeatureClassifier(), context=candidate_context(recipe),
    )

    folds = _calibration_folds(frame.iloc[train], recipe)
    calibration = pd.concat([fold.evaluation for fold in folds]) if folds else None
    official_threshold = (_threshold(recipe) if calibration is None else
                          _threshold(recipe, calibration['target'], calibration['feature']))
    assert official_threshold == pytest.approx(threshold)
    evaluation = frame.iloc[[4, 5]]
    score = _score(recipe, evaluation, evaluation['feature'], threshold=official_threshold)[metric]
    assert result['score'] == pytest.approx(-score if metric == 'f1' else score)
    assert len(fitted_rows) == fit_count
    assert all(rows <= set(frame.iloc[train]['feature']) for rows in fitted_rows)


@pytest.mark.parametrize('representation', ['raw', 'separate_clocks', 'missing_clocks'])
def test_direct_temporal_tuning_projects_inputs_and_purges_calibration_clocks(monkeypatch, representation):
    from harness.model_lab.components.preprocessing import TabularPreprocessor

    transformed = []
    transform = TabularPreprocessor.transform

    def record_inputs(self, rows):
        transformed.append(rows.copy())
        return transform(self, rows)

    class FeatureClassifier:
        classes_ = np.array([0, 1])

        def fit(self, features, y):
            return self

        def predict_proba(self, features):
            positive = features[:, 0]
            return np.column_stack((1 - positive, positive))

    dates = [f'2026-01-{day:02}' for day in range(1, 9)]
    frame = pd.DataFrame({
        'feature': [.1, .6, .2, .7, .3, .55, .5, .6],
        'late_feature': range(8), 'release': [*dates[:6], dates[7], dates[7]],
        'origin': dates, 'target_on': [*dates[:3], dates[4], *dates[4:]],
        'available_on': [*dates[:2], dates[4], *dates[3:]],
        'target': [0, 1, 0, 1, 0, 1, 1, 0],
    })
    predictors, split_frame = frame, None
    if representation != 'raw':
        predictors = frame[['feature', 'late_feature']].copy()
        predictors['late_feature'] = predictors['late_feature'].where(frame['release'].le(frame['origin']))
        if representation == 'separate_clocks':
            split_frame = frame
    monkeypatch.setattr(TabularPreprocessor, 'transform', record_inputs)
    result = tune_estimator(
        predictors, frame['target'], task='binary', split=(np.arange(6), [6, 7]), split_frame=split_frame,
        selection_metric='f1',
        estimator_factory=lambda *_args, **_kwargs: FeatureClassifier(),
        context={'threshold_policy': 'empirical_calibration', 'target_col': 'target', 'origin_col': 'origin',
                 'target_on_col': 'target_on', 'available_on_col': 'available_on',
                 'feature_available_on': {'late_feature': 'release'}},
    )

    calibrated = representation != 'missing_clocks'
    assert result['score'] == pytest.approx(0 if calibrated else -2 / 3)
    expected_rows = [[0, 1], [4, 5]] if calibrated else []
    assert [rows.index.tolist() for rows in transformed] == [*expected_rows, list(range(6)), [6, 7]]
    columns = ['feature', 'late_feature', 'origin'] if representation == 'raw' else ['feature', 'late_feature']
    assert all(rows.columns.tolist() == columns for rows in transformed)
    assert pd.isna(transformed[-1].loc[6, 'late_feature'])
    assert transformed[-1].loc[7, 'late_feature'] == 7


@pytest.mark.parametrize('temporal', [False, True])
def test_calibration_capacity_uses_exact_same_visible_slice_in_tuning_and_blending(temporal, monkeypatch):
    from harness.model_lab.components import ensembles, tuning

    # Non-unique DataFrame indices are not row IDs. Ties at one decision instant
    # must be broken using IDs of exactly the scored rows after slice filtering.
    frame = pd.DataFrame({
        'p': [.3, .3, .1, .4] * 4,
        'target': [0, 1] * 8,
        'id': [f'R{15 - i:02}' for i in range(16)],
        'phase': [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0],
    }, index=[9] * 16)
    context = dict(threshold_policy='empirical_calibration', capacity=1, target_col='target', row_id_col='id',
                   n_splits=3, seed=42, primary_slice=dict(column='phase', op='eq', value=1, slice_id='decision'))
    if temporal:
        frame['origin'] = pd.date_range('2025-01-01', periods=8, tz='UTC').repeat(2)
        context['origin_col'] = 'origin'

    class Classifier:
        classes_ = np.array([0, 1])

        def fit(self, features, y):
            return self

        def predict_proba(self, features):
            return np.column_stack((1 - features[:, 0], features[:, 0]))

    threshold = tuning._binary_threshold
    captured = []

    def record(*args, **kwargs):
        captured.append(kwargs)
        return threshold(*args, **kwargs)

    monkeypatch.setattr(tuning, '_binary_threshold', record)
    result = tune_estimator(frame[['p']], frame.target, task='binary', split=(np.arange(12), np.arange(12, 16)),
                            selection_metric='avg_decision_cost', context=context, split_frame=frame,
                            estimator_factory=lambda *_a, **_k: Classifier())
    assert result['validation_indices'].tolist() == [12, 13]
    call, = captured
    monkeypatch.setattr(ensembles, '_fit_predict', lambda frame, fit, held, *a: held.p.to_numpy())
    truth, estimates, limits = ensembles._calibration_oof(
        frame.iloc[:12], 'target', [{}, {}], [0, 1], context, seed=42, n_splits=3)
    expected = frame.iloc[[8, 9, 10] if temporal else [1, 2, 4, 5, 8, 9, 10]].set_index('id')
    assert sorted(limits['row_ids']) == sorted(expected.index)
    assert limits['capacity'] == call['capacity'] == 1
    ordered = expected.loc[limits['row_ids']]
    np.testing.assert_array_equal(call['row_ids'], limits['row_ids'])
    np.testing.assert_array_equal(call['labels'], truth)
    np.testing.assert_array_equal(truth, ordered.target)
    np.testing.assert_array_equal(call['origins'], limits['origins'])
    if temporal:
        np.testing.assert_array_equal(limits['origins'], ordered.origin)
    for values in [call['predictions'], *estimates]:
        np.testing.assert_allclose(values, ordered.p)


def test_tuning_matches_referee_with_unequal_fold_sizes():
    from harness.model_lab._referee_metrics import aggregate_folds, score_fold

    frame = pd.DataFrame({'feature': range(10)})
    y = np.array([0] * 4 + [8] * 6)
    splits = [([0, 1], [2, 3]), ([0, 1], list(range(4, 10)))]
    candidates = [{'value': 10}, {'value': 0}]
    objective = ObjectiveSpec(metric_id='mae')
    result = tune_estimator(frame, y, splits=splits, candidates=candidates,
                            estimator_factory=_constant_factory, objective_spec=objective)

    expected = [aggregate_folds('regression', [
        score_fold('regression', y[valid], np.full(len(valid), params['value']), objective=objective)
        for _, valid in splits
    ], objective=objective)['mae'] for params in candidates]
    assert [trial['score'] for trial in result['trials']] == pytest.approx(expected)
    assert result['best_params'] == {'value': 0}
    assert result['score'] == pytest.approx(4)


def test_all_failed_trials_report_only_known_error_types():
    class PrivateDetails(ValueError):
        pass

    def failing_factory(_estimator_id, *, params, **options):
        raise errors[params['trial']]('private data in error message')

    errors = [TypeError, PrivateDetails, np.linalg.LinAlgError, PrivateDetails]
    frame = pd.DataFrame({'feature': range(8)})
    with pytest.raises(ValueError) as raised:
        tune_estimator(frame, range(8), candidates=[{'trial': n} for n in range(len(errors))],
                       estimator_factory=failing_factory, split=(np.arange(4), np.arange(4, 8)))
    assert str(raised.value) == 'All tuning trials failed (LinAlgError, TypeError, ValueError).'
    assert raised.value.__context__ is None


@pytest.mark.parametrize('context_key', ['objective', 'objective_spec'])
def test_tuning_uses_job_objective_or_explicit_metric(context_key):
    frame = pd.DataFrame({'feature': range(8)})
    targets = [0, 0, 9, 0, 0, 0, 0, 9]
    objective = ObjectiveSpec(metric_id='asymmetric_cost', params={'under_cost': 8, 'over_cost': 1})
    options = dict(candidates=[{'value': 0}, {'value': 9}], estimator_factory=_constant_factory,
                   split=(np.arange(4), np.arange(4, 8)))
    cost = tune_estimator(frame, targets, context={context_key: objective, 'primary_metric': 'mae'}, **options)
    assert cost['best_params'] == {'value': 9}
    assert cost['score'] == pytest.approx(6.75)
    mae = tune_estimator(frame, targets, context={context_key: objective}, selection_metric='mae', **options)
    assert mae['best_params'] == {'value': 0}
    assert mae['score'] == pytest.approx(2.25)


def test_primary_metric_uses_context_parameters():
    frame = pd.DataFrame({'feature': range(8)})
    options = dict(candidates=[{'value': 0}, {'value': 9}], estimator_factory=_constant_factory,
                   split=(np.arange(4), np.arange(4, 8)))
    for context in [
        {'primary_metric': 'pinball', 'quantile': 0.9},
        {'primary_metric': 'asymmetric_cost', 'under_cost': 9, 'over_cost': 1},
    ]:
        result = tune_estimator(frame, [0, 0, 9, 0] * 2, context=context, **options)
        assert result['best_params'] == {'value': 9}


def test_ranking_tuning_prefers_origin_for_both_query_groups_and_split():
    training_query_sizes = []

    class _Ranker:
        def fit(self, features, y, group):
            training_query_sizes.append(group.tolist())

        def predict(self, features):
            return features[:, 0]

    frame = pd.DataFrame({
        'feature': [0., 1.] * 4,
        'origin': pd.date_range('2026-01-01', periods=4).repeat(2),
        'group': ['left', 'right'] * 4,
    })
    options = dict(
        task='ranking', estimator_factory=lambda *args, **kwargs: _Ranker(),
        context={'origin_col': 'origin', 'group_col': 'group', 'primary_metric': 'hit_rate_at_k', 'capacity': 1},
    )
    result = tune_estimator(frame, [0, 1] * 4, **options)
    assert training_query_sizes == [[2, 2, 2]]
    np.testing.assert_array_equal(result['validation_indices'], [6, 7])
    assert result['score'] == -1.0
    with pytest.raises(ValueError, match='queries cannot cross'):
        tune_estimator(frame, [0, 1] * 4, split=([0, 2, 4, 6], [1, 3, 5, 7]), **options)


def test_optuna_tpe_is_seeded_and_reuses_fold_preprocessing(monkeypatch):
    from harness.model_lab.components.preprocessing import TabularPreprocessor

    frame = pd.DataFrame({'feature': np.linspace(-2., 2., 40)})
    targets = 2 * frame['feature'].to_numpy() + 0.2
    observed = []
    original = TabularPreprocessor.fit

    def fit(self, rows):
        observed.append(rows.index.to_list())
        return original(self, rows)

    monkeypatch.setattr(TabularPreprocessor, 'fit', fit)
    options = dict(estimator_id='linear_regularized', n_trials=12, seed=19,
                   search_space={'alpha': {'type': 'float', 'low': 0.01, 'high': 5., 'log': True}},
                   fixed_params={'fit_intercept': True}, execution_profile='official_reproducible')
    first = tune_with_optuna(frame, targets, **options)
    second = tune_with_optuna(frame, targets, **options)
    assert len(first['trials']) == 12
    assert first['trials'] == second['trials']
    assert first['best_params'] == second['best_params']
    np.testing.assert_array_equal(first['validation_predictions'], second['validation_predictions'])
    assert len(observed) == 2 and observed[0] == observed[1]
    assert not set(observed[0]) & set(first['validation_indices'])


@pytest.mark.parametrize('profile', [None, 'official_reproducible', 'screen_fast'])
@pytest.mark.parametrize('budget,expected', [('12', 12), ('invalid', 1), ('0', 1), ('-2', 1)])
def test_estimator_and_fit_scope_use_worker_thread_budget(profile, budget, expected, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingRegressor

    observed = []

    def fit(self, features, y):
        observed.append({pool['num_threads'] for pool in threadpool_info()})
        return self

    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', budget)
    monkeypatch.setattr(HistGradientBoostingRegressor, 'fit', fit)
    estimator = make_standard_estimator('hist_gbdt', task='regression', execution_profile=profile)
    assert estimator._model_lab_num_threads == expected
    estimator.fit([[0.], [1.]], [0., 1.])
    fit_estimator(estimator, [[0.], [1.]], [0., 1.], task='regression', execution_profile=profile)
    assert observed == [{expected}, {expected}]


@pytest.mark.parametrize('profile', ['official_reproducible', 'screen_fast'])
def test_explicit_estimator_profile_uses_host_budget_without_worker_env(profile, monkeypatch):
    from harness.model_lab.runtime import common

    monkeypatch.delenv('MODEL_LAB_NUM_THREADS', raising=False)
    monkeypatch.delenv('HARNESS_WORKER_THREADS', raising=False)
    monkeypatch.setattr(common.os, 'process_cpu_count', lambda: 12, raising=False)
    estimator = make_standard_estimator('hist_gbdt', task='regression', execution_profile=profile)
    assert estimator._model_lab_num_threads == 8
    monkeypatch.setenv('HARNESS_WORKER_THREADS', '6')
    estimator = make_standard_estimator('hist_gbdt', task='regression', execution_profile=profile)
    assert estimator._model_lab_num_threads == 6


@pytest.mark.parametrize('profile', ['official_reproducible', 'screen_fast'])
@pytest.mark.parametrize('backend,thread_param', [('catboost', 'thread_count'), ('lightgbm', 'n_jobs'), ('xgboost', 'n_jobs')])
def test_native_fit_uses_requested_threads(backend, thread_param, profile, monkeypatch):
    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', '2')
    options = {'iterations': 2} if backend == 'catboost' else {'n_estimators': 2}
    estimator = make_standard_estimator(backend, task='regression', params=options, execution_profile=profile)
    assert estimator.get_params()[thread_param] == 2
    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', '6')
    features = np.arange(30, dtype=float).reshape(-1, 1)
    fit_estimator(estimator, features, features[:, 0], task='regression', execution_profile=profile)
    assert estimator.get_params()[thread_param] == 6


def test_xgboost_replay_can_cap_threads_without_mutating_the_model(monkeypatch):
    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', '3')
    estimator = make_standard_estimator('xgboost', task='regression', params={'n_estimators': 2})
    features = np.arange(30, dtype=float).reshape(-1, 1)
    fit_estimator(estimator, features, features[:, 0], task='regression')
    original = estimator.get_booster().save_config()
    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', '2')
    actual = predict_estimator(estimator, features, task='regression', execution_profile='official_reproducible')
    np.testing.assert_array_equal(actual, estimator.predict(features))
    assert estimator.get_booster().save_config() == original
    assert estimator.n_jobs == 3
