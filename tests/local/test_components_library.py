"""Executable contracts for reusable components and the minimum worker surface."""

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from harness.model_lab import _kitchen_sandbox as sandbox
from harness.model_lab.kitchen import KitchenSecurityError, validate_candidate
from harness.model_lab.components import (
    CategoricalPreprocessor, ModularPipeline, NumericPreprocessor, TabularPreprocessor,
    apply_postprocessor, apply_target_transform, build_rolling_history_features,
    extract_calendar_features, fit_modular_pipeline, fit_postprocessor, get_component,
    inner_split, inspect_component, invert_target_transform, list_components,
    make_standard_estimator, predict_modular_pipeline, tune_estimator,
    validate_combination, validate_objective, validate_state,
)
from harness.model_lab.components.objectives import ESTIMATOR_IDS, OBJECTIVES


@pytest.mark.parametrize('classes', [['z', 'a'], ['z', 'a', 'm']])
@pytest.mark.parametrize('tuned', [False, True])
def test_contract_class_order_survives_tuning_and_reload(classes, tuned):
    task = 'binary' if len(classes) == 2 else 'multiclass'
    labels = np.tile(np.arange(len(classes)), 24)
    frame = pd.DataFrame({'x': labels.astype(float), 'target': np.asarray(classes)[labels]})
    model = ModularPipeline(task, ['x'], estimator_id='linear_regularized',
                            param_grid=[{'C': 1.}, {'C': 2.}] if tuned else None)
    state = model.fit(frame, 'target', {'classes': classes})
    assert state['classes'].tolist() == classes
    predicted = model.predict(frame, state)
    actual = (predicted >= .5).astype(int) if task == 'binary' else predicted.argmax(axis=1)
    np.testing.assert_array_equal(actual, labels)
    stream = io.BytesIO()
    joblib.dump(state, stream)
    stream.seek(0)
    np.testing.assert_array_equal(predict_modular_pipeline(frame, joblib.load(stream)), predicted)


def test_predict_estimator_aligns_actual_estimator_columns():
    from harness.model_lab.components import predict_estimator
    class Model:
        classes_ = np.array(['a', 'z'])
        def predict_proba(self, features):
            return np.tile([.8, .2], (len(features), 1))
    np.testing.assert_array_equal(predict_estimator(Model(), [[1]], task='binary', classes=['z', 'a']), [.8])
    np.testing.assert_array_equal(predict_estimator(Model(), [[1]], task='multiclass', classes=['z', 'a']), [[.2, .8]])


def test_ranking_uses_origin_when_group_absent(monkeypatch):
    import harness.model_lab.components.pipeline as module
    captured = []
    monkeypatch.setattr(module, 'validate_state', lambda state: state)
    monkeypatch.setattr(module, 'fit_estimator', lambda estimator, features, y, **options: captured.append(options['groups']))
    frame = pd.DataFrame({'x': range(6), 'target': [0, 1, 2] * 2,
                          'origin': ['2025-01-01'] * 3 + ['2025-01-02'] * 3})
    model = ModularPipeline('ranking', ['x'], estimator_id='lightgbm', estimator_factory=lambda *a, **k: object())
    model.fit(frame, 'target', {'origin_col': 'origin'})
    np.testing.assert_array_equal(captured[0], frame.origin)


def test_catalog_and_worker_exports_are_identical():
    from harness.model_lab.components import _worker_init
    names = {entry['component_id'] for entry in list_components()}
    assert names == set(_worker_init.__all__)
    assert names == {name for exports in sandbox.COMPONENT_EXPORTS.values() for name in exports}
    for name in names:
        assert callable(getattr(_worker_init, name))


def training(task='regression'):
    x = np.arange(72, dtype=float)
    return pd.DataFrame({'x': x, 'category': np.where(x % 2, 'a', 'b'),
                         'target': (x % 2).astype(int) if task == 'binary' else
                         (x % 3).astype(int) if task == 'multiclass' else 3 + 0.2 * x + np.sin(x)})


def fast_params(estimator_id):
    return {'max_iter': 12} if estimator_id == 'hist_gbdt' else {'iterations': 12, 'depth': 3} if estimator_id == 'catboost' else {
        'n_estimators': 12, 'max_depth': 3} if estimator_id in {'lightgbm', 'xgboost'} else {}


def test_registry_sources_and_hashes():
    components = list_components()
    assert {'ModularPipeline', 'extract_calendar_features', 'make_standard_estimator'} <= {s['component_id'] for s in components}
    assert all(s['category'] == 'features' for s in list_components(category='features'))
    assert not list_components(category='targets', task='binary')
    for entry in components:
        inspected = inspect_component(entry['component_id'])
        assert inspected['source_sha256'] == hashlib.sha256(inspected['source_code'].encode()).hexdigest()
        assert inspected['component_source'] and inspected['example']
        assert get_component(entry['component_id']).parameter_schema['type'] == 'object'
        compile(inspected['source_code'], entry['source_relpath'], 'exec')
    with pytest.raises(ValueError, match='Unknown component'):
        get_component('../broker')


def test_calendar_is_deterministic_and_row_independent():
    frame = pd.DataFrame({'date': ['2024-01-01', '2024-02-29', '2024-03-02']}, index=[5, 5, 8])
    before = extract_calendar_features(frame, 'date')
    assert before.day_of_week.tolist() == [0, 3, 5]
    assert before.is_weekend.tolist() == [0, 0, 1]
    assert before.month.tolist() == [1, 2, 3]
    np.testing.assert_array_equal(before.iloc[[1]].to_numpy(), extract_calendar_features(frame.iloc[[1]], 'date'))
    np.testing.assert_array_equal(before, extract_calendar_features(frame, 'date'))


def history_fixture():
    dates = pd.date_range('2024-01-01', periods=30)
    history = pd.DataFrame({'event': dates, 'released': dates + pd.Timedelta(days=2),
                            'y': np.arange(30, dtype=float), 'group': 'a',
                            'weather': np.arange(30, dtype=float) * 10,
                            'weather_release': dates + pd.Timedelta(days=4)})
    frame = pd.DataFrame({'origin': pd.to_datetime(['2024-01-10', '2024-01-15']),
                          'event': pd.to_datetime(['2024-01-12', '2024-01-19']), 'group': ['a', 'a']})
    options = dict(target_col='y', origin_col='origin', target_on_col='event', available_on_col='released',
                   group_col='group', feature_available_on={'weather': 'weather_release'}, history_feature_cols=['weather'])
    return frame, history, options


@pytest.mark.parametrize('rolling', [True, False])
def test_history_blocks_future_mutation_and_input_order(rolling):
    frame, history, options = history_fixture()
    options['rolling_observed'] = rolling
    expected = build_rolling_history_features(frame, history, **options)
    changed = history.copy()
    changed.loc[changed.event >= frame.origin.max(), ['y', 'weather']] = -999999
    actual = build_rolling_history_features(frame, changed.sample(frac=1, random_state=12), **options)
    np.testing.assert_allclose(expected, actual, atol=0, rtol=0, equal_nan=True)
    for pos in range(len(frame)):
        np.testing.assert_allclose(expected.iloc[[pos]], build_rolling_history_features(frame.iloc[[pos]], history, **options), atol=0, rtol=0)
    assert expected.iloc[0].y_lag_1 == (7 if rolling else 6)
    assert expected.iloc[0].weather_lag_1 == (50 if rolling else 40)
    # Events at origin are forbidden even if their publication was backdated.
    extra = pd.DataFrame({'event': [frame.origin.iloc[0]], 'released': ['2024-01-01'],
                          'y': [1e20], 'weather': [1e20], 'weather_release': ['2024-01-01'], 'group': ['a']})
    np.testing.assert_allclose(expected.iloc[[0]], build_rolling_history_features(frame.iloc[[0]], pd.concat([history, extra]), **options), atol=0, rtol=0)


def test_history_late_publication_group_and_duplicate_times():
    frame, history, options = history_fixture()
    expected = build_rolling_history_features(frame.iloc[[0]], history, **options)
    changed = history.copy()
    changed.loc[changed.released > frame.origin.iloc[0], 'y'] = 1e20
    changed.loc[changed.weather_release > frame.origin.iloc[0], 'weather'] = -1e20
    other_group = history.assign(group='b', y=1e30, weather=-1e30)
    actual = build_rolling_history_features(frame.iloc[[0]], pd.concat([changed, other_group]), **options)
    np.testing.assert_allclose(expected, actual, atol=0, rtol=0)
    duplicated = pd.concat([history, history.assign(y=history.y + 1)])
    first = build_rolling_history_features(frame, duplicated, **options)
    second = build_rolling_history_features(frame, duplicated.sample(frac=1, random_state=1), **options)
    np.testing.assert_allclose(first, second, atol=0, rtol=0)


@pytest.mark.parametrize('encoding', ['onehot', 'frequency'])
@pytest.mark.parametrize('sparse_output', [True, False])
def test_preprocessor_fit_only_statistics_and_unknowns(encoding, sparse_output):
    train = pd.DataFrame({'n': [1., np.nan, 5.], 'empty': [np.nan] * 3, 'cat': ['a', None, 'b']})
    evaluation = pd.DataFrame({'n': [np.nan, np.inf], 'empty': [np.nan, 8.], 'cat': ['unseen', None]})
    processor = TabularPreprocessor(scale=True, encoding=encoding, sparse_output=sparse_output).fit(train)
    validate_state(processor.state_)
    assert processor.state_['numeric']['medians'].tolist() == [3, 0]
    values = processor.transform(evaluation)
    dense = values.toarray() if sparse_output else values
    assert np.isfinite(dense).all()
    state_copy = io.BytesIO()
    joblib.dump(processor.state_, state_copy)
    state_copy.seek(0)
    reloaded = TabularPreprocessor.from_state(joblib.load(state_copy)).transform(evaluation)
    np.testing.assert_array_equal(dense, reloaded.toarray() if sparse_output else reloaded)
    assert processor.state_['numeric']['medians'].tolist() == [3, 0]


def test_categorical_cap_and_numeric_missing_indicators():
    data = pd.DataFrame({'cat': [f'category-{i}' for i in range(100)]})
    assert CategoricalPreprocessor(max_categories=5).fit_transform(data).shape[1] <= 5
    values = NumericPreprocessor().fit_transform(pd.DataFrame({'a': [1, np.nan, 3]}))
    np.testing.assert_array_equal(values, [[1, 0], [2, 1], [3, 0]])


@pytest.mark.parametrize('mode', ['identity', 'log1p', 'anchor_residual'])
def test_target_roundtrip(mode):
    values, anchor = np.array([0., 1., 10.]), np.array([1., 2., 3.])
    np.testing.assert_allclose(invert_target_transform(apply_target_transform(values, mode, anchor), mode, anchor), values, atol=1e-12)
    with pytest.raises(ValueError):
        apply_target_transform([-1], 'log1p')
    with pytest.raises(ValueError):
        apply_target_transform(values, 'anchor_residual')


@pytest.mark.parametrize('task,estimator,objective', [
    ('regression', 'hist_gbdt', 'huber'), ('binary', 'lightgbm', 'mse'),
    ('binary', 'linear_regularized', 'brier'), ('ranking', 'hist_gbdt', 'ranking'),
    ('multiclass', 'catboost', 'quantile'), ('regression', 'missing', 'mse'),
])
def test_unsupported_objectives(task, estimator, objective):
    with pytest.raises(ValueError, match='Unsupported objective'):
        validate_objective(task, estimator, objective)
    with pytest.raises(ValueError):
        make_standard_estimator(estimator, task=task, objective=objective)


def test_objective_mapping_and_combinations():
    for task, families in OBJECTIVES.items():
        for estimator, losses in families.items():
            for loss in losses:
                assert validate_objective(task, estimator, loss) == loss
                make_standard_estimator(estimator, task=task, objective=loss)
    with pytest.raises(ValueError):
        validate_combination('multiclass', 'catboost', postprocessor_id='residual_mean')
    with pytest.raises(ValueError):
        validate_objective('regression', 'catboost', 'quantile', quantile=2)
    with pytest.raises(ValueError, match='huber_alpha'):
        validate_objective('regression', 'lightgbm', 'huber', delta=2)
    assert make_standard_estimator('lightgbm', task='regression', objective='huber').get_params()['alpha'] == .9


@pytest.mark.parametrize('mode,expected', [('none', [1, 2, 3]), ('residual_mean', [5, 6, 7]),
                                        ('residual_median', [3, 4, 5]), ('cost_quantile', [7, 8, 9]),
                                        ('clip_bounds', [2, 2, 2.5])])
def test_postprocessing_modes(mode, expected):
    options = {'quantile': .75} if mode == 'cost_quantile' else {'lower': 2, 'upper': 2.5} if mode == 'clip_bounds' else {}
    state = fit_postprocessor([1, 4, 13], [1, 2, 3], mode=mode, **options)
    validate_state(state)
    np.testing.assert_allclose(apply_postprocessor([1, 2, 3], state), expected)


def test_cost_threshold_and_validation():
    y, pred = [0, 1, 0, 1], [.1, .3, .4, .9]
    state = fit_postprocessor(y, pred, mode='binary_threshold', miss_cost=10, false_alarm_cost=1)
    np.testing.assert_array_equal(apply_postprocessor(pred, state), [0, 1, 1, 1])
    quantile = fit_postprocessor([0, 10], [0, 0], mode='cost_quantile', miss_cost=3, false_alarm_cost=1)
    assert quantile['offset'] == 7.5
    for options in [dict(mode='clip_bounds', lower=3, upper=2), dict(mode='cost_quantile', quantile=2),
                    dict(mode='binary_threshold', miss_cost=-1)]:
        with pytest.raises(ValueError):
            fit_postprocessor(y, pred, **options)


@pytest.mark.parametrize('estimator_id', ESTIMATOR_IDS)
@pytest.mark.parametrize('task', ['regression', 'binary', 'multiclass'])
def test_pipeline_all_models_joblib_and_independent_rows(estimator_id, task):
    train = training(task)
    model = ModularPipeline(task, ['x', 'category'], estimator_id, params=fast_params(estimator_id))
    state = model.fit(train, 'target', {})
    evaluation = train.iloc[::9].drop(columns='target').copy()
    evaluation.iloc[0, 1] = 'unseen'
    expected = model.predict(evaluation, state, {})
    assert expected.shape == ((len(evaluation), 3) if task == 'multiclass' else (len(evaluation),))
    assert np.isfinite(expected).all()
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    reloaded = predict_modular_pipeline(evaluation, joblib.load(artifact), {})
    np.testing.assert_allclose(expected, reloaded, atol=1e-12, rtol=0)
    alone = np.concatenate([model.predict(evaluation.iloc[[i]], state, {}) for i in range(len(evaluation))])
    np.testing.assert_allclose(expected, alone, atol=1e-12, rtol=0)


def feature_hook(frame, context):
    assert 'target' not in frame
    return pd.DataFrame({'square': frame.x.to_numpy() ** 2}, index=frame.index)


def postprocess_hook(prediction, state, context):
    return prediction + context.get('offset', 0)


def test_feature_hook_aligned_series_fit_and_replay_use_the_same_columns():
    data = training()
    data.index += 100

    def mapped(row, context):
        return {"square": row.x ** 2}

    model = ModularPipeline("regression", ["x"], "linear_regularized", feature_hook=mapped)
    state = model.fit(data, "target")
    batch = data.iloc[[7, 2, 4]]
    expected = predict_modular_pipeline(batch, state, feature_hook=feature_hook)
    np.testing.assert_allclose(model.predict(batch, state), expected)


@pytest.mark.parametrize("invalid", [
    lambda row, _: {"square": row.x.reset_index(drop=True)},
    lambda row, _: {"square": pd.Series([1., 2.])},
    lambda row, _: {"x": row.x},
])
def test_feature_hook_rejects_misaligned_or_overwriting_series(invalid):
    data = training()
    data.index += 100
    model = ModularPipeline("regression", ["x"], "linear_regularized", feature_hook=invalid)
    with pytest.raises(ValueError, match="feature_hook"):
        model.fit(data, "target")


def test_custom_hooks_factory_and_inner_calibration():
    train = training()
    calls = []

    def factory(estimator_id, **kwargs):
        calls.append(kwargs['params'])
        return make_standard_estimator(estimator_id, **kwargs)

    model = ModularPipeline('regression', ['x'], 'linear_regularized', feature_hook=feature_hook,
                             postprocess_hook=postprocess_hook, estimator_factory=factory,
                             postprocess='residual_mean', param_grid=[{'alpha': .1}, {'alpha': 10}])
    state = model.fit(train, 'target', {})
    assert len(calls) == 3
    indices = state['tuning']['validation_indices']
    assert len(indices) < len(train)
    expected_offset = np.mean(train.target.to_numpy()[indices] - state['tuning']['validation_predictions'])
    assert state['postprocessor']['offset'] == expected_offset
    before = model.predict(train.iloc[:4], state, {'offset': 10})
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    reloaded = joblib.load(artifact)
    after = predict_modular_pipeline(train.iloc[:4], reloaded, {'offset': 10},
                                     feature_hook=feature_hook, postprocess_hook=postprocess_hook)
    np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match='feature_hook'):
        predict_modular_pipeline(train.iloc[:4], state)


def test_time_group_stratified_inner_splits():
    frame = training('binary')
    frame['origin'] = pd.date_range('2024-01-01', periods=len(frame))
    frame['event'] = frame.origin + pd.Timedelta(days=2)
    frame['released'] = frame.origin + pd.Timedelta(days=5)
    train, valid = inner_split(frame, 'target', task='binary', origin_col='origin', target_on_col='event', available_on_col='released')
    assert frame.iloc[train].released.max() < frame.iloc[valid].origin.min()
    frame['group'] = np.arange(len(frame)) // 6
    train, valid = inner_split(frame, 'target', task='binary', group_col='group')
    assert not set(frame.iloc[train].group) & set(frame.iloc[valid].group)
    train, valid = inner_split(frame, 'target', task='binary')
    assert set(frame.iloc[train].target) == set(frame.iloc[valid].target) == {0, 1}


def test_tuning_does_not_fit_imputation_on_validation(monkeypatch):
    frame = pd.DataFrame({'x': [0., 2., np.nan, 1000., 2000.]})
    captured = []
    original = TabularPreprocessor.fit

    def fit(self, data):
        result = original(self, data)
        captured.append(self.state_['numeric']['medians'].copy())
        return result

    monkeypatch.setattr(TabularPreprocessor, 'fit', fit)
    result = tune_estimator(frame, [0, 2, 1, 3, 4], estimator_id='linear_regularized',
                            candidates=[{'alpha': 1}, {'alpha': 2}], split=([0, 1, 2], [3, 4]))
    assert len(result['trials']) == 2
    assert len(captured) == 1 and captured[0][0] == 1


def test_history_pipeline_state_and_future_poisoning():
    frame, history, options = history_fixture()
    train = history.rename(columns={'y': 'target'}).copy()
    train['origin'] = train.event
    train['x'] = np.arange(len(train))
    config = {**options, 'target_col': 'target'}
    model = ModularPipeline('regression', ['x'], 'linear_regularized', history_config=config)
    state = model.fit(train, 'target', {})
    evaluation = frame.assign(x=[31, 32])
    prediction = model.predict(evaluation, state)
    poisoned = train.copy()
    poisoned.loc[poisoned.event >= evaluation.origin.max(), ['target', 'weather']] = 1e20
    np.testing.assert_allclose(prediction, model.predict(evaluation, state, {'history_df': poisoned}), atol=0, rtol=0)
    artifact = io.BytesIO()
    joblib.dump(state, artifact)
    artifact.seek(0)
    np.testing.assert_allclose(prediction, predict_modular_pipeline(evaluation, joblib.load(artifact)), atol=1e-12, rtol=0)


@pytest.mark.parametrize('family', ['lightgbm', 'catboost', 'xgboost'])
def test_ranking_models(family):
    train = training()
    train['query'] = np.arange(len(train)) // 6
    train['target'] = np.arange(len(train)) % 4
    model = ModularPipeline('ranking', ['x', 'category'], family, params=fast_params(family), param_grid=[{}])
    state = model.fit(train, 'target', {'group_col': 'query'})
    assert np.isfinite(model.predict(train.iloc[:4], state)).all()


@pytest.mark.parametrize('option', ['n_jobs', 'thread_count', 'random_seed', 'seed', 'allow_writing_files', 'device', 'objective', 'train_dir'])
def test_factory_rejects_safety_overrides(option):
    with pytest.raises(ValueError, match='controlled'):
        make_standard_estimator('catboost', task='regression', params={option: 2})


def test_state_rejects_nonportable_values():
    for bad in [lambda x: x, pd.DataFrame({'x': [1]}), object(), Path('secret')]:
        with pytest.raises(ValueError, match='Unsupported'):
            validate_state({'bad': bad})
    cycle = {}
    cycle['cycle'] = cycle
    with pytest.raises(ValueError, match='cycle'):
        validate_state(cycle)


def candidate(imports, extra=''):
    return imports + '\n' + extra + '\ndef fit(train_df, target_col, context):\n    return {}\ndef predict(eval_df, state, context):\n    return [0] * len(eval_df)\n'


@pytest.mark.parametrize('imports', [
    'from harness.model_lab.components import ModularPipeline, extract_calendar_features',
    'import harness.model_lab.components as kit',
    'from harness.model_lab.components import features',
    'from harness.model_lab.components.pipeline import ModularPipeline',
    'import harness.model_lab.components.features as features',
])
def test_kitchen_allows_exact_safe_imports(imports):
    validate_candidate(candidate(imports))
    validate_candidate(candidate(imports, 'paths = [1, 2, 3]'))


@pytest.mark.parametrize('imports', [
    'import harness', 'import harness.broker', 'import harness.paths',
    'from harness.broker import service', 'from harness.model_lab import referee',
    'from harness.model_lab import kitchen', 'from harness.model_lab import components',
    'from harness.model_lab.components import registry',
    'from harness.model_lab.components.registry import inspect_component',
    'from harness.model_lab.components import inspect_component',
    'from harness.model_lab.components import _worker_init',
    'from harness.model_lab.components import _importance',
    'from harness.model_lab.components._importance import native_feature_importance',
    'from harness.model_lab.components.features import pd',
    'import harness.model_lab.components.pipeline.ModularPipeline',
    'from harness.model_lab.components import *',
])
def test_kitchen_rejects_parent_private_and_registry_imports(imports):
    with pytest.raises(KitchenSecurityError):
        validate_candidate(candidate(imports))


@pytest.mark.parametrize('extra', ['value = kit.registry', 'value = kit.inspect_component', 'value = kit._worker_init',
                                 'value = harness.broker', 'value = kit.pipeline.__dict__'])
def test_kitchen_rejects_attribute_access_bypasses(extra):
    with pytest.raises(KitchenSecurityError):
        validate_candidate(candidate('import harness.model_lab.components as kit', extra))


def test_worker_minimum_file_bindings_and_safe_init():
    from harness.model_lab.components import _worker_init

    component_root = Path(_worker_init.__file__).resolve().parent
    target_root = '/mlkit/harness/model_lab/components'
    expected = {
        '/mlkit/harness/__init__.py': '/dev/null',
        '/mlkit/harness/model_lab/__init__.py': '/dev/null',
        '/mlkit/mlkit/__init__.py': sandbox._linux_source_path(component_root.parents[2] / 'mlkit' / '__init__.py'),
        f'{target_root}/__init__.py': sandbox._linux_source_path(component_root / '_worker_init.py'),
        **{f'{target_root}/{name}.py': sandbox._linux_source_path(component_root / f'{name}.py')
           for name in (*sandbox.COMPONENT_EXPORTS, '_calibration', '_importance', '_prediction_view')},
    }
    bindings = sandbox._component_bindings()
    triples = list(zip(bindings[::3], bindings[1::3], bindings[2::3], strict=True))
    assert len(triples) == len(expected)
    assert all(flag == '--ro-bind' for flag, _, _ in triples)
    assert {target: source for _, source, target in triples} == expected
    exported = {name for names in sandbox.COMPONENT_EXPORTS.values() for name in names}
    assert set(_worker_init.__all__) == exported
    assert not hasattr(_worker_init, 'inspect_component')


@pytest.mark.parametrize('source,expected', [
    ('C:\\Users\\USER\\한글 폴더\\features.py', '/mnt/c/Users/USER/한글 폴더/features.py'),
    ('D:/repo/components/pipeline.py', '/mnt/d/repo/components/pipeline.py'),
    ('/opt/repo/components/features.py', '/opt/repo/components/features.py'),
])
def test_worker_linux_and_wsl_paths(source, expected):
    assert sandbox._linux_source_path(source) == expected


@pytest.mark.parametrize('source', ['relative/file.py', 'C:relative.py', '\\\\server\\share\\file.py'])
def test_worker_rejects_ambiguous_paths(source):
    with pytest.raises(sandbox.SandboxError):
        sandbox._linux_source_path(source)


def test_sandbox_command_exposes_only_component_files(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, 'which', lambda _: '/usr/bin/bwrap')
    monkeypatch.setattr(sandbox.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps([
        '/usr/bin/python3', '/usr/lib/python3.12', ['/opt/venv/site-packages'], {'/usr/lib': None}])))
    command = sandbox._sandbox_command.__wrapped__((), '/usr/bin/python3')
    assert '/mlkit' in command
    destinations = [command[i + 2] for i, arg in enumerate(command) if arg == '--ro-bind']
    component_destinations = [path for path in destinations if path.startswith('/mlkit/')]
    assert component_destinations == sandbox._component_bindings()[2::3]
    assert not any('registry' in path or 'broker' in path or 'referee' in path for path in destinations)


def test_hist_direct_factory_limits_threads(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingRegressor
    original = HistGradientBoostingRegressor.fit
    observed = []

    def fit(self, *args, **kwargs):
        observed.extend(info['num_threads'] for info in threadpool_info())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(HistGradientBoostingRegressor, 'fit', fit)
    model = make_standard_estimator('hist_gbdt', task='regression', params={'max_iter': 2})
    model.fit(np.arange(12).reshape(-1, 1), np.arange(12))
    assert observed and set(observed) == {1}


def test_safe_package_import_and_fresh_process_joblib_replay(tmp_path):
    """Exercise precisely the mounted files in fresh Python processes, without WSL.

    This tests package/import/pickle wiring, not OS sandbox enforcement.
    """
    import harness.model_lab.components as components
    source = Path(components.__file__).parent
    package = tmp_path / 'harness' / 'model_lab' / 'components'
    package.mkdir(parents=True)
    (package.parent / '__init__.py').write_text('', encoding='utf-8')
    (package.parent.parent / '__init__.py').write_text('', encoding='utf-8')
    for name in (*sandbox.COMPONENT_EXPORTS, *sandbox.COMPONENT_INTERNAL_MODULES):
        shutil.copyfile(source / f'{name}.py', package / f'{name}.py')
    shutil.copyfile(source / '_worker_init.py', package / '__init__.py')
    public_package = tmp_path / 'mlkit'
    public_package.mkdir()
    shutil.copyfile(source.parents[2] / 'mlkit' / '__init__.py', public_package / '__init__.py')
    script = '''
import importlib.util, pathlib, sys
sys.path.insert(0, sys.argv[1])
import joblib
import mlkit
import numpy as np
import pandas as pd
from harness.model_lab.components import ModularPipeline as legacy_pipeline
from mlkit import ModularPipeline, predict_modular_pipeline
assert mlkit.ModularPipeline is ModularPipeline is legacy_pipeline
assert not hasattr(mlkit, 'inspect_component')
assert importlib.util.find_spec('harness.model_lab.components.registry') is None
assert importlib.util.find_spec('harness.broker') is None
assert importlib.util.find_spec('harness.model_lab.referee') is None
frame = pd.DataFrame({'x': np.arange(30.), 'target': np.arange(30.) * 2})
path = pathlib.Path(sys.argv[1]) / 'artifact.joblib'
if sys.argv[2] == 'fit':
    artifacts = []
    for family, params in [('linear_regularized', {}), ('hist_gbdt', {'max_iter': 3}),
                            ('lightgbm', {'n_estimators': 3}), ('catboost', {'iterations': 3}),
                            ('xgboost', {'n_estimators': 3})]:
        model = ModularPipeline('regression', ['x'], family, params=params)
        state = model.fit(frame, 'target', {})
        artifacts.append((state, model.predict(frame, state, {})))
    joblib.dump(artifacts, path)
else:
    for state, expected in joblib.load(path):
        np.testing.assert_allclose(predict_modular_pipeline(frame, state), expected, atol=1e-12, rtol=0)
'''
    for mode in ('fit', 'predict'):
        result = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-c', script, str(tmp_path), mode],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('family,loss', [(family, loss) for family, losses in OBJECTIVES['regression'].items() for loss in losses])
def test_every_advertised_regression_loss_fits(family, loss):
    frame = training()
    model = ModularPipeline('regression', ['x'], family, objective=loss, params=fast_params(family))
    state = model.fit(frame, 'target', {})
    assert np.isfinite(model.predict(frame.iloc[:3], state)).all()


@pytest.mark.parametrize('mode', ['log1p', 'anchor_residual'])
def test_pipeline_target_transforms_and_calibration(mode):
    frame = training().assign(anchor=4.)
    state = fit_modular_pipeline(frame, 'target', task='regression', feature_cols=['x'],
                                 estimator_id='linear_regularized', target_transform=mode,
                                 anchor_col='anchor' if mode == 'anchor_residual' else None,
                                 postprocess='residual_median')
    valid = state['tuning']['validation_indices']
    prediction = invert_target_transform(state['tuning']['validation_predictions'], mode,
                                          frame.anchor.iloc[valid] if mode == 'anchor_residual' else None)
    assert state['postprocessor']['offset'] == np.median(frame.target.iloc[valid].to_numpy() - prediction)
    assert np.isfinite(predict_modular_pipeline(frame.iloc[:3], state)).all()


def test_catboost_state_is_byte_deterministic_and_history_predict_handles_hidden_target_on():
    import io
    import joblib
    from harness.model_lab.components.features import build_rolling_history_features
    from harness.model_lab.components.tuning import fit_estimator

    X = np.arange(80, dtype=float).reshape(40, 2)
    y = X[:, 0] * 1.5 - X[:, 1] * 0.5
    m1 = fit_estimator(make_standard_estimator('catboost', task='regression', objective='mse', seed=42, params={'iterations': 12}), X, y, task='regression')
    m2 = fit_estimator(make_standard_estimator('catboost', task='regression', objective='mse', seed=42, params={'iterations': 12}), X, y, task='regression')
    b1, b2 = io.BytesIO(), io.BytesIO()
    joblib.dump(m1, b1)
    joblib.dump(m2, b2)
    assert b1.getvalue() == b2.getvalue()

    origins = pd.date_range('2024-01-01T22:00:00Z', periods=20, freq='D')
    targets = origins + pd.Timedelta(days=3, hours=7)
    history = pd.DataFrame({'origin': origins, 'target_on': targets, 'y': np.arange(20, dtype=float)})
    eval_with_target = history.iloc[[-1]].drop(columns=['y'])
    eval_without_target = eval_with_target.drop(columns=['target_on'])
    f_with = build_rolling_history_features(eval_with_target, history, target_col='y', origin_col='origin', target_on_col='target_on', lags=(1,), windows=(7,), same_weekday_windows=(2,))
    f_without = build_rolling_history_features(eval_without_target, history, target_col='y', origin_col='origin', target_on_col='target_on', lags=(1,), windows=(7,), same_weekday_windows=(2,))
    pd.testing.assert_frame_equal(f_with, f_without)


# Phase 3: all fixtures below are synthetic and stay inside pytest's temporary paths.
def _reload(state):
    stream = io.BytesIO()
    joblib.dump(state, stream)
    stream.seek(0)
    return joblib.load(stream)


def _dated_training():
    frame = training()
    frame['origin'] = pd.date_range('2024-01-01', periods=len(frame))
    frame['event'] = frame.origin
    frame['released'] = frame.origin
    return frame


@pytest.mark.parametrize('mode', ['anchor_residual', 'anchor_log_ratio'])
def test_derived_anchor_warmup_fold_local_and_exact_replay(mode):
    frame = _dated_training()
    history = dict(origin_col='origin', target_on_col='event', available_on_col='released',
                   lags=[], windows=[], same_weekday_windows=[4])
    model = ModularPipeline('regression', ['x'], 'linear_regularized', target_transform=mode,
                            anchor_col='target_same_weekday_mean_4', history_config=history,
                            postprocess='residual_median', split_options={'n_inner_folds': 3})
    state = model.fit(frame, 'target')
    assert np.isfinite(state['anchor_fallback'])
    values = build_rolling_history_features(frame, frame, target_col='target', **history)
    assert values.iloc[:7].isna().all().all()
    assert state['anchor_fallback'] == np.nanmedian(values.to_numpy())
    evaluation = frame.iloc[::9].drop(columns='target')
    expected = model.predict(evaluation, state)
    np.testing.assert_array_equal(expected, predict_modular_pipeline(evaluation, _reload(state)))
    assert np.max(np.abs(expected - predict_modular_pipeline(evaluation, _reload(state)))) == 0.0
    np.testing.assert_allclose(expected, np.concatenate([model.predict(evaluation.iloc[[i]], state)
                                                       for i in range(len(evaluation))]), atol=1e-12, rtol=0)
    empty = frame.iloc[:5]
    warmup = ModularPipeline('regression', ['x'], 'linear_regularized', target_transform=mode,
                              anchor_col='target_same_weekday_mean_4', history_config=history)
    warm_state = warmup.fit(empty, 'target')
    assert warm_state['anchor_fallback'] == np.median(empty.target)
    assert np.isfinite(warmup.predict(evaluation, warm_state)).all()


def test_feature_hook_anchor_precedes_raw_column_and_uses_training_fallback():
    frame = training().assign(anchor=999.)
    def hook(row, context):
        return pd.DataFrame({'anchor': [np.nan if row.x.iloc[0] < 10 else 2.]})
    model = ModularPipeline('regression', ['x'], 'linear_regularized', feature_hook=hook,
                            anchor_col='anchor', target_transform='anchor_residual')
    state = model.fit(frame, 'target')
    assert state['anchor_fallback'] == 2.
    expected = model.predict(frame.iloc[:5], state)
    np.testing.assert_array_equal(expected, model.predict(frame.iloc[:5].assign(anchor=-1e20), state))


def test_sqrt1p_and_log_ratio_domains_and_roundtrip():
    y = np.array([0., 3., 99.])
    np.testing.assert_array_equal(apply_target_transform(y, 'sqrt1p'), [1., 2., 10.])
    np.testing.assert_array_equal(invert_target_transform([1., 2., 10.], 'sqrt1p'), y)
    np.testing.assert_array_equal(invert_target_transform([-2.], 'sqrt1p'), [-1.])
    with pytest.raises(ValueError):
        apply_target_transform([-1], 'sqrt1p')
    for y, anchor in [([-1], [1]), ([1], [-1])]:
        with pytest.raises(ValueError):
            apply_target_transform(y, 'anchor_log_ratio', anchor)


def test_state_accepts_sparse_and_approved_fitted_libraries():
    from scipy.sparse import csr_matrix
    import statsmodels.api as sm
    import category_encoders as ce
    fitted = sm.OLS(np.arange(8.), sm.add_constant(np.arange(8.))).fit()
    encoder = ce.OrdinalEncoder().fit(pd.DataFrame({'cat': ['a', 'b']}))
    state = {'statsmodels': fitted, 'encoder': encoder, 'sparse': csr_matrix(np.eye(3))}
    assert validate_state(state) is state
    validate_state(_reload(state))
    cycle = []
    cycle.append(cycle)
    class Custom:
        pass
    class CustomDictionary(dict):
        pass
    for value in [pd.DataFrame({'raw': [1]}), lambda x: x, Path('secret'), Custom(), CustomDictionary(), cycle, sm.OLS]:
        with pytest.raises(ValueError):
            validate_state({'nested': [value]})


def test_expanded_history_statistics_are_exact_and_publication_safe():
    dates = pd.date_range('2024-01-01', periods=5)
    history = pd.DataFrame({'event': dates, 'released': dates, 'y': [1., 2., 4., 8., 16.]})
    frame = pd.DataFrame({'origin': [dates[-1]], 'event': [dates[-1]]})
    options = dict(target_col='y', origin_col='origin', target_on_col='event', available_on_col='released',
                   lags=[], windows=[3], same_weekday_windows=[],
                   stats=['mean', 'median', 'std', 'min', 'max', 'ewma', 'trend'], rolling_observed=False)
    result = build_rolling_history_features(frame, history, **options)
    values = np.array([2., 4., 8.])
    expected = [values.mean(), 4., values.std(), 2., 8., np.dot(values, [.25, .5, 1]) / 1.75, 3.]
    np.testing.assert_array_equal(result.to_numpy()[0], expected)
    shuffled = history.sample(frac=1, random_state=3)
    np.testing.assert_array_equal(result, build_rolling_history_features(frame, shuffled, **options))
    history.loc[3, 'released'] = dates[-1]
    strict = build_rolling_history_features(frame, history, **options)
    assert strict.y_rolling_max_3.iloc[0] == 4.
    assert build_rolling_history_features(frame, history, **{**options, 'rolling_observed': True}).y_rolling_max_3.iloc[0] == 8.
    with pytest.raises(ValueError):
        build_rolling_history_features(frame, history, **{**options, 'stats': ['unsafe']})


@pytest.mark.parametrize('sparse_output', [False, True])
def test_native_missing_and_ordinal_preprocessing(sparse_output):
    frame = pd.DataFrame({'x': [1., np.nan, 5.], 'empty': [np.nan] * 3, 'cat': ['a', 'b', None]})
    processor = TabularPreprocessor(impute='none', scale=True, encoding='ordinal', max_categories=None,
                                    sparse_output=sparse_output).fit(frame)
    result = processor.transform(pd.DataFrame({'x': [np.nan, 3.], 'empty': [np.nan, 2.], 'cat': ['new', None]}))
    values = result.toarray() if sparse_output else result
    assert np.isnan(values[0, 0]) and np.isnan(values[0, 1])
    assert values[1, 0] == 0.
    np.testing.assert_array_equal(values[:, -1], [-1., -2.])
    np.testing.assert_array_equal(values[:, 2:4], [[1, 1], [0, 0]])
    no_missing = CategoricalPreprocessor(encoding='ordinal').fit(pd.DataFrame({'cat': ['a', 'b']}))
    np.testing.assert_array_equal(no_missing.transform(pd.DataFrame({'cat': [None, 'new']})), [[-2.], [-1.]])
    state = ModularPipeline('regression', ['x', 'cat'], preprocessing={'impute': 'none', 'encoding': 'ordinal'},
                            params={'max_iter': 3}).fit(frame.assign(target=[1., 2., 3.]), 'target')
    assert np.isfinite(predict_modular_pipeline(frame, state)).all()


def test_postprocess_chain_and_affine_correct_scale():
    pred = np.arange(8.)
    affine = fit_postprocessor(3 * pred + 7, pred, mode='linear_affine')
    np.testing.assert_allclose(apply_postprocessor(pred, affine), 3 * pred + 7, atol=1e-7)
    state = fit_modular_pipeline(training(), 'target', task='regression', feature_cols=['x'],
                                 estimator_id='linear_regularized', postprocess_steps=[
                                     {'mode': 'residual_median'}, {'mode': 'clip_bounds', 'lower': 15.}])
    assert state['postprocessor']['mode'] == 'chain'
    assert len(state['postprocessor']['steps']) == 2
    prediction = predict_modular_pipeline(training(), state)
    assert (prediction >= 15).all()
    np.testing.assert_array_equal(prediction, predict_modular_pipeline(training(), _reload(state)))


@pytest.mark.parametrize('mode', ['sigmoid', 'isotonic'])
def test_binary_calibration_preserves_probabilities_and_exact_replay(mode):
    frame = training('binary')
    model = ModularPipeline('binary', ['x'], 'linear_regularized', postprocess=mode,
                            selection_metric='brier', split_options={'n_inner_folds': 3})
    state = model.fit(frame, 'target')
    pred = model.predict(frame, state)
    assert ((pred >= 0) & (pred <= 1)).all()
    assert ((pred > 0) & (pred < 1)).any()
    np.testing.assert_array_equal(pred, predict_modular_pipeline(frame, _reload(state)))
    calibration = fit_postprocessor([0, 0, 1, 1], [.1, .2, .8, .9], mode=mode)
    assert apply_postprocessor([0, 1], calibration)[0] <= apply_postprocessor([0, 1], calibration)[1]


def test_multifold_splits_purge_maturity_and_preserve_groups():
    from harness.model_lab.components import inner_splits
    frame = _dated_training()
    frame['released'] += pd.Timedelta(days=3)
    folds = inner_splits(frame, 'target', origin_col='origin', target_on_col='event',
                         available_on_col='released', n_inner_folds=3)
    assert len(folds) == 3
    seen = set()
    for train, valid in folds:
        assert frame.iloc[train].released.max() < frame.iloc[valid].origin.min()
        assert not seen.intersection(valid)
        seen.update(valid)
    frame['group'] = np.arange(len(frame)) // 6
    for train, valid in inner_splits(frame, 'target', group_col='group', n_inner_folds=3):
        assert not set(frame.iloc[train].group) & set(frame.iloc[valid].group)
    for train, valid in inner_splits(training('binary'), 'target', task='binary', n_inner_folds=3):
        assert set(training('binary').iloc[train].target) == set(training('binary').iloc[valid].target) == {0, 1}


def test_tuning_failed_trials_original_units_and_multifold():
    from harness.model_lab.components import inner_splits
    frame = training()
    splits = inner_splits(frame, 'target', n_inner_folds=3)
    result = tune_estimator(frame[['x']], np.log1p(frame.target), estimator_id='linear_regularized',
                            candidates=[{'alpha': -1.}, {'alpha': .1}], splits=splits,
                            selection_metric='mae', target_invert=np.expm1)
    assert result['trials'][0] == {'params': {'alpha': -1.}, 'score': None, 'status': 'failed'}
    indices = result['validation_indices']
    assert len(indices) == len(frame)
    assert result['score'] == pytest.approx(np.mean(np.abs(frame.target.to_numpy()[indices] - result['validation_predictions_original'])))
    with pytest.raises(ValueError, match='All tuning trials failed'):
        tune_estimator(frame[['x']], frame.target, estimator_id='linear_regularized', candidates=[{'alpha': -1.}])


def test_recency_decay_only_weights_inner_training_rows(monkeypatch):
    import harness.model_lab.components.tuning as tuning
    import harness.model_lab.components.pipeline as pipeline
    frame = _dated_training()
    calls = []
    original = tuning.fit_estimator
    def fitted(model, x, y, **options):
        calls.append(np.asarray(options['sample_weight']).copy())
        return original(model, x, y, **options)
    monkeypatch.setattr(tuning, 'fit_estimator', fitted)
    monkeypatch.setattr(pipeline, 'fit_estimator', fitted)
    state = ModularPipeline('regression', ['x'], 'linear_regularized', recency_decay=.9,
                             param_grid=[{}], split_options={'origin_col': 'origin', 'n_inner_folds': 3}).fit(frame, 'target')
    assert len(calls) == 4
    assert all(weights.max() == 1 and np.all(weights > 0) for weights in calls)
    np.testing.assert_allclose(calls[-1], .9 ** np.arange(len(frame) - 1, -1, -1), atol=0, rtol=0)
    assert all(len(weights) < len(frame) for weights in calls[:-1])
    np.testing.assert_array_equal(predict_modular_pipeline(frame, state), predict_modular_pipeline(frame, _reload(state)))


@pytest.mark.parametrize('family', ['lightgbm', 'xgboost', 'catboost'])
def test_internal_early_stopping_refits_fixed_iterations_deterministically(family):
    params = {'iterations': 16, 'depth': 2} if family == 'catboost' else {'n_estimators': 16, 'max_depth': 2}
    if family == 'lightgbm':
        params['min_data_in_leaf'] = 4
    frame = _dated_training()
    model = ModularPipeline('regression', ['x'], family, params=params, early_stopping_rounds=3,
                            split_options={'origin_col': 'origin', 'n_inner_folds': 2}, selection_metric='mae')
    state = model.fit(frame, 'target')
    key = 'iterations' if family == 'catboost' else 'n_estimators'
    assert 1 <= state['best_params'][key] <= 16
    assert state['estimator'].get_params().get('early_stopping_rounds') is None
    expected = model.predict(frame, state)
    np.testing.assert_array_equal(expected, predict_modular_pipeline(frame, _reload(state)))
    other = model.fit(frame, 'target')
    np.testing.assert_array_equal(expected, model.predict(frame, other))
    left, right = io.BytesIO(), io.BytesIO()
    joblib.dump(state, left)
    joblib.dump(other, right)
    assert left.getvalue() == right.getvalue()


def test_custom_estimator_factory_bypasses_closed_ids_and_replays():
    from sklearn.dummy import DummyRegressor
    model = ModularPipeline('regression', ['x'], 'custom_median', estimator_factory=lambda *a, **k: DummyRegressor(strategy='median'))
    state = model.fit(training(), 'target')
    np.testing.assert_array_equal(model.predict(training(), state), predict_modular_pipeline(training(), _reload(state)))


@pytest.mark.parametrize('kind', ['blend', 'residual'])
def test_ensemble_four_models_and_residual_exact_replay(kind):
    from harness.model_lab.components import ConvexBlendEnsemble, TwoStageResidualPipeline
    frame = training()
    if kind == 'blend':
        specs = [{'feature_cols': ['x'], 'estimator_id': family, 'params': fast_params(family)}
                 for family in ['linear_regularized', 'hist_gbdt', 'lightgbm', 'xgboost']]
        model = ConvexBlendEnsemble('regression', specs, split_options={'n_inner_folds': 3})
    else:
        model = TwoStageResidualPipeline(['x'], {'estimator_id': 'linear_regularized'},
                                          {'estimator_id': 'hist_gbdt', 'params': {'max_iter': 5}},
                                          split_options={'n_inner_folds': 3})
    state = model.fit(frame, 'target')
    validate_state(state)
    if kind == 'blend':
        assert len(state['blend_weights']) == 4
        assert min(state['blend_weights']) >= 0
        assert sum(state['blend_weights']) == pytest.approx(1., abs=1e-12)
    else:
        assert state['residual_sample_count'] == len(frame)
    evaluation = frame.iloc[::8].drop(columns='target')
    expected = model.predict(evaluation, state)
    actual = model.predict(evaluation, _reload(state))
    assert np.max(np.abs(expected - actual)) == 0.0
    independently = np.concatenate([model.predict(evaluation.iloc[[i]], state) for i in range(len(evaluation))])
    np.testing.assert_allclose(expected, independently, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(expected, model.predict(evaluation, model.fit(frame, 'target')))
    validate_candidate(candidate('from harness.model_lab.components.ensembles import ConvexBlendEnsemble, TwoStageResidualPipeline'))


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows guarded worker integration')
@pytest.mark.parametrize('kind', ['blend', 'residual'])
def test_phase3_ensembles_in_native_sandbox_and_frozen_replay(kind, monkeypatch):
    from harness.model_lab import kitchen
    monkeypatch.setenv('HARNESS_KITCHEN_BACKEND', 'windows_guarded')
    expression = ("ConvexBlendEnsemble('regression', [{'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'params': {'alpha': a}} for a in [.01, 1., 10., 100.]], split_options={'n_inner_folds': 2})"
                  if kind == 'blend' else
                  "TwoStageResidualPipeline(['x'], {'estimator_id': 'linear_regularized'}, {'estimator_id': 'hist_gbdt', 'params': {'max_iter': 3}}, split_options={'n_inner_folds': 2})")
    source = ('from harness.model_lab.components.ensembles import ConvexBlendEnsemble, TwoStageResidualPipeline\n'
              'def fit(train_df, target_col, context):\n'
              f'    model = {expression}\n'
              '    return model.fit(train_df, target_col, context)\n'
              'def predict(eval_df, model_state, context):\n'
              f'    model = {expression}\n'
              '    return model.predict(eval_df, model_state, context)\n')
    train = training()
    evaluation = train.iloc[::10].drop(columns='target')
    result = kitchen.run_candidate_batches(source, train, [(evaluation, {})], 'target', {})
    assert result.parity_max_error == 0.0
    replay = kitchen.predict_frozen(source, result.model_bytes, evaluation, 'target', {})
    np.testing.assert_array_equal(result.predictions[0], replay)
    if kind == 'blend':
        assert len(result.blend_weights) == 4
    assert result.training_diagnostics == {}


@pytest.mark.parametrize('weights,valid', [([.5, .5], True), ([.25] * 4, True), ([1 / 16] * 16, True),
                                         ([1.], False), ([1 / 17] * 17, False),
                                         ([-.1, 1.1], False), ([.2, .2], False), ([float('nan'), .5], False)])
def test_blend_weight_bounds_enforced_by_host_and_worker(weights, valid, monkeypatch):
    import pickle
    import struct
    from harness.model_lab import kitchen, _kitchen_worker
    source = "def fit(train_df, target_col, context):\n    return {'blend_weights': context['weights']}\ndef predict(eval_df, model_state, context):\n    return [0.] * len(eval_df)\n"
    frame = pd.DataFrame({'x': [0., 1., 2.], 'y': [1., 2., 3.]})
    request = {'mode': 'fit', 'source': source, 'train': frame, 'target_col': 'y', 'context': {'weights': weights}}
    batches = io.BytesIO(pickle.dumps([(frame[['x']], {})]))
    if valid:
        metadata, _ = _kitchen_worker.execute(request, batches)
        assert metadata['blend_weights'] == weights
    else:
        with pytest.raises(ValueError, match='Blend weights'):
            _kitchen_worker.execute(request, batches)
    metadata = json.dumps({'predictions': [[0., 0., 0.]], 'blend_weights': weights}).encode()
    response = struct.pack('!Q', len(metadata)) + metadata + b'model'
    monkeypatch.setattr(kitchen, 'run_worker', lambda *args: response)
    if valid:
        assert kitchen._request({**request, 'batches': []}, 10)[2] == tuple(weights)
    else:
        with pytest.raises(kitchen.KitchenExecutionError, match='invalid response'):
            kitchen._request({**request, 'batches': []}, 10)


def test_history_tuning_validation_labels_never_enter_fold_features_or_anchor_fallback():
    frame = _dated_training()
    history = dict(origin_col='origin', target_on_col='event', lags=[], windows=[3], same_weekday_windows=[4])
    model = ModularPipeline('regression', ['x'], 'linear_regularized', history_config=history,
                            anchor_col='target_same_weekday_mean_4', target_transform='anchor_residual', param_grid=[{}])
    before = model.fit(frame, 'target')
    changed = frame.copy()
    changed.loc[before['tuning']['validation_indices'], 'target'] = 1e12
    after = model.fit(changed, 'target')
    np.testing.assert_array_equal(before['tuning']['validation_predictions_original'], after['tuning']['validation_predictions_original'])


def test_two_stage_residual_labels_are_oof_and_calibration_is_nested(monkeypatch):
    from sklearn.dummy import DummyRegressor
    from harness.model_lab.components import TwoStageResidualPipeline, inner_splits
    import harness.model_lab.components.ensembles as ensembles
    frame = training()
    seen = []
    original = ensembles.ModularPipeline.fit
    def capture(self, data, target_col, context=None):
        if self.config['estimator_id'] == 'hist_gbdt':
            seen.append(data[target_col].to_numpy().copy())
        return original(self, data, target_col, context)
    monkeypatch.setattr(ensembles.ModularPipeline, 'fit', capture)
    stage1 = {'estimator_id': 'linear_regularized', 'estimator_factory': lambda *a, **k: DummyRegressor()}
    model = TwoStageResidualPipeline(['x'], stage1, {'estimator_id': 'hist_gbdt', 'params': {'max_iter': 3}},
                                     split_options={'n_inner_folds': 3}, postprocess='residual_median')
    state = model.fit(frame, 'target')
    expected = np.concatenate([frame.target.to_numpy()[valid] - frame.target.to_numpy()[train].mean()
                               for train, valid in inner_splits(frame, 'target', n_inner_folds=3)])
    np.testing.assert_array_equal(seen[-1], expected)
    assert len(seen) == 4  # three outer calibration fits and the final OOF residual fit
    assert np.isfinite(model.predict(frame, state)).all()



def test_same_weekday_statistics_and_singleton_trend():
    dates = pd.date_range('2024-01-01', periods=5, freq='7D')
    history = pd.DataFrame({'event': dates, 'y': [1., 3., 5., 7., 99.]})
    frame = pd.DataFrame({'origin': [dates[-1]], 'event': [dates[-1]]})
    result = build_rolling_history_features(frame, history, target_col='y', origin_col='origin', target_on_col='event',
                                            lags=[], windows=[1], stats=['trend'], same_weekday_windows=[4],
                                            same_weekday_stats=['mean', 'median', 'std'])
    np.testing.assert_array_equal(result.to_numpy()[0], [0., 4., 4., np.sqrt(5.)])


@pytest.mark.parametrize('alias,value', [('min_data_in_leaf', 3), ('feature_fraction', .8), ('bagging_fraction', .8),
                                        ('bagging_freq', 1), ('lambda_l1', .1), ('lambda_l2', .1),
                                        ('num_iterations', 3), ('max_bin', 63), ('min_sum_hessian_in_leaf', .01),
                                        ('verbosity', -1)])
def test_lightgbm_safe_aliases_preserve_forced_determinism(alias, value):
    model = make_standard_estimator('lightgbm', task='regression', params={alias: value})
    params = model.get_params()
    assert params[alias] == value
    assert params['random_state'] == 42 and params['n_jobs'] == 1
    assert params['deterministic'] is True and params['force_col_wise'] is True and params['device_type'] == 'cpu'


@pytest.mark.parametrize('value', [0, 1, '-1', False])
def test_lightgbm_disallows_logging_overrides(value):
    with pytest.raises(ValueError, match='Unsupported LightGBM'):
        make_standard_estimator('lightgbm', task='binary', params={'verbosity': value})


@pytest.mark.parametrize('family', ['lightgbm', 'xgboost', 'catboost'])
@pytest.mark.parametrize('override', ['seed', 'n_jobs', 'device', 'objective', 'early_stopping_rounds', 'callbacks', 'train_dir', 'od_wait'])
def test_phase3_never_allows_factory_safety_overrides(family, override):
    with pytest.raises(ValueError, match='Factory-controlled'):
        make_standard_estimator(family, task='regression', params={override: 2})
