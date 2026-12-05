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
    bindings = sandbox._component_bindings()
    triples = list(zip(bindings[::3], bindings[1::3], bindings[2::3]))
    assert len(triples) == len(sandbox.COMPONENT_EXPORTS) + 3
    assert all(flag == '--ro-bind' for flag, _, _ in triples)
    assert [src for _, src, dst in triples if dst in {'/mlkit/harness/__init__.py', '/mlkit/harness/model_lab/__init__.py'}] == ['/dev/null'] * 2
    for _, source, target in triples[2:]:
        assert '/harness/model_lab/components/' in source
        assert source.endswith('.py') and target.endswith('.py')
        assert not any(name in source for name in ('registry.py', 'broker', 'referee', 'kitchen.py'))
    from harness.model_lab.components import _worker_init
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
    assert len(component_destinations) == len(sandbox.COMPONENT_EXPORTS) + 3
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
    for name in sandbox.COMPONENT_EXPORTS:
        shutil.copyfile(source / f'{name}.py', package / f'{name}.py')
    shutil.copyfile(source / '_worker_init.py', package / '__init__.py')
    script = '''
import importlib.util, pathlib, sys
sys.path.insert(0, sys.argv[1])
import joblib
import numpy as np
import pandas as pd
from harness.model_lab.components import ModularPipeline, predict_modular_pipeline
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
