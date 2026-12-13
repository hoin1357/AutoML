import hashlib
import json
import shutil
from textwrap import dedent

import pytest

np = pytest.importorskip('numpy')
pd = pytest.importorskip('pandas')
pytest.importorskip('sklearn')

from harness.model_lab import kitchen
from harness.model_lab.referee import (
    TOLERANCE,
    build_referee_feedback,
    freeze_and_evaluate_holdout,
    quick_screen_candidate,
    run_development,
    run_referee,
)


def test_engine_digest_covers_all_components_and_runtime_sources(monkeypatch):
    from pathlib import Path
    from harness.model_lab import referee
    documents = []
    encode = referee._json_bytes
    monkeypatch.setattr(referee, '_json_bytes', lambda document: documents.append(document) or encode(document))
    referee._engine_digest()
    root = Path(referee.__file__).parent
    for directory in ('components', 'runtime'):
        expected = {path.relative_to(root).as_posix() for path in (root / directory).glob('*.py')}
        assert expected and expected <= documents[0]['modules'].keys()
    assert 'mlkit/__init__.py' in documents[0]['modules']
    assert set(referee._ENGINE_DEPENDENCIES) == documents[0]['scoring_dependencies'].keys()


@pytest.mark.parametrize('relative', [
    'components/_worker_init.py', 'components/tuning.py', 'components/pipeline.py',
    'runtime/common.py', 'runtime/linux.py', 'runtime/windows.py', 'runtime/windows_job.py',
    '../../mlkit/__init__.py',
])
def test_engine_digest_changes_when_executed_source_changes(monkeypatch, relative):
    from pathlib import Path
    from harness.model_lab import referee
    before = referee._engine_digest()
    target = (Path(referee.__file__).parent / relative).resolve()
    read = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: read(path) + (b'\n# changed\n' if path == target else b''))
    assert referee._engine_digest() != before


@pytest.mark.parametrize('package', [
    'numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'xgboost', 'catboost', 'statsmodels',
    'optuna', 'statsforecast', 'shap', 'mapie', 'category_encoders', 'torch', 'imbalanced-learn',
])
def test_engine_digest_tracks_library_versions_and_optional_absence(monkeypatch, package):
    from harness.model_lab import referee
    monkeypatch.setattr(referee, 'version', lambda name: '1.0')
    before = referee._engine_digest()
    monkeypatch.setattr(referee, 'version', lambda name: '2.0' if name == package else '1.0')
    assert referee._engine_digest() != before
    def missing(name):
        if name == package:
            raise referee.PackageNotFoundError(name)
        return '1.0'
    monkeypatch.setattr(referee, 'version', missing)
    assert referee._engine_digest() != before



LINEAR_CANDIDATE = """
    from sklearn.linear_model import LinearRegression

    def fit(train_df, target_col, context):
        return LinearRegression().fit(train_df[['x']], train_df[target_col])

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        return model_state.predict(eval_df[['x']])
"""

BINARY_CANDIDATE = """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    def fit(train_df, target_col, context):
        features = ColumnTransformer([
            ('numeric', SimpleImputer(add_indicator=True), ['x', 'noise']),
            ('category', OneHotEncoder(handle_unknown='ignore'), ['channel']),
        ])
        model = make_pipeline(features, LogisticRegression(random_state=context['seed']))
        return model.fit(train_df, train_df[target_col])

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        return 0.49 * model_state.predict_proba(eval_df)[:, 1]
"""

MULTICLASS_CANDIDATE = """
    from sklearn.linear_model import LogisticRegression

    def fit(train_df, target_col, context):
        return LogisticRegression(C=20, random_state=context['seed']).fit(
            train_df[['x']], train_df[target_col]
        )

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        class_positions = [list(model_state.classes_).index(label) for label in context['classes']]
        return model_state.predict_proba(eval_df[['x']])[:, class_positions]
"""

RANKING_CANDIDATE = """
    from lightgbm import LGBMRanker

    def fit(train_df, target_col, context):
        group_col = context['group_col']
        ordered = train_df.sort_values(group_col, kind='stable')
        sizes = ordered.groupby(group_col, sort=False).size().to_numpy()
        model = LGBMRanker(
            n_estimators=12, num_leaves=4, min_child_samples=2,
            random_state=context['seed'], n_jobs=1, verbosity=-1,
        )
        return model.fit(ordered[['x']], ordered[target_col], group=sizes)

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        assert context['capacity'] == 1
        return model_state.predict(eval_df[['x']])
"""

TIME_SAFE_CANDIDATE = """
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    def fit(train_df, target_col, context):
        observed = train_df.dropna(subset=['x'])
        dates = pd.to_datetime(observed['target_on'])
        model = LinearRegression().fit(observed[['x']], observed[target_col])
        return (model, dates.max())

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        model, last_train_target = model_state
        origin = pd.to_datetime(eval_df[context['origin_col']]).min()
        history = context['history_df']
        assert last_train_target < origin
        assert len(history) > 0
        assert (pd.to_datetime(history['available_on']) <= origin).all()
        assert (pd.to_datetime(history['target_on']) < origin).all()
        return model.predict(eval_df[['x']])
"""

TIME_BINARY_CANDIDATE = """
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    def fit(train_df, target_col, context):
        model = LogisticRegression(random_state=context['seed']).fit(train_df[['x']], train_df[target_col])
        return model, pd.to_datetime(train_df['target_on']).max()

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        model, last_train_target = model_state
        assert last_train_target < pd.to_datetime(eval_df[context['origin_col']]).min()
        return 0.49 * model.predict_proba(eval_df[['x']])[:, 1]
"""

BATCH_LEAK_CANDIDATE = """
    import numpy as np

    def fit(train_df, target_col, context):
        return float(train_df[target_col].mean())

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        future_contaminated_mean = eval_df['x'].mean()
        return np.full(len(eval_df), model_state + future_contaminated_mean)
"""

MEAN_CANDIDATE = """
    import numpy as np

    def fit(train_df, target_col, context):
        return float(train_df[target_col].mean())

    def predict(eval_df, model_state, context):
        assert context['target_col'] not in eval_df.columns
        return np.full(len(eval_df), model_state)
"""


@pytest.fixture(autouse=True)
def isolated_holdout_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv('HARNESS_REFEREE_LEDGER', str(tmp_path / 'holdout-ledger'))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_case(tmp_path, data, held, source, recipe):
    development = tmp_path / 'development.csv'
    holdout = tmp_path / 'holdout.csv'
    candidate = tmp_path / 'candidate_pipeline.py'
    run_dir = tmp_path / 'run'
    data.to_csv(development, index=False)
    held.to_csv(holdout, index=False)
    candidate.write_text(dedent(source), encoding='utf-8')
    report = run_referee(
        candidate,
        {'target_col': 'y', 'seed': 29, 'holdout_sha256': _digest(holdout), **recipe},
        development,
        run_dir,
    )
    return report, run_dir, holdout


def _temporal_data():
    dates = pd.date_range('2025-01-01', periods=22, freq='D')
    x = np.arange(len(dates)) % 7 - 3
    frame = pd.DataFrame({
        'origin': dates,
        'available_on': dates,
        'target_on': dates + pd.Timedelta(days=1),
        'x': x,
        'y': 7.0 * x + 2,
    })
    frame.loc[0, 'available_on'] = dates[11]
    recipe = {
        'task': 'regression',
        'split_mode': 'chronological',
        'origin_col': 'origin',
        'available_on_col': 'available_on',
        'target_on_col': 'target_on',
        'holdout_start': '2025-01-18',
        'folds': [
            {'fold_id': 'first', 'train_end': '2025-01-07',
             'validation_start': '2025-01-08', 'validation_end': '2025-01-10'},
            {'fold_id': 'second', 'train_end': '2025-01-12',
             'validation_start': '2025-01-13', 'validation_end': '2025-01-15'},
        ],
        'gate': {'mean_max': 0.02, 'worst_max': 0.02, 'min_gain': 1},
    }
    # Each development target and each held decision lies on its own side of the boundary.
    return frame.iloc[:16], frame.iloc[17:], recipe


def _binary_data():
    rows = np.arange(75)
    positive = rows % 5 == 0
    frame = pd.DataFrame({
        'x': np.where(positive, 2.5, -2.5 + 0.05 * (rows % 3)),
        'noise': np.where((~positive) & (rows % 3 == 0), np.nan, 1.0),
        'channel': np.where(positive | (rows % 2 == 0), 'web', 'store'),
        'y': positive.astype(int),
    })
    frame.loc[60:, 'channel'] = 'call_center'
    recipe = {
        'task': 'binary', 'split_mode': 'stratified_kfold', 'n_splits': 2,
        'miss_cost': 5, 'false_alarm_cost': 1,
        'gate': {'mean_max': 0.12, 'worst_max': 0.14, 'min_gain': 0.05},
    }
    return frame.iloc[:60], frame.iloc[60:], recipe


def _temporal_binary_data():
    development, held, recipe = _binary_data()
    frame = pd.concat((development, held)).drop(columns=['noise', 'channel'])
    dates = pd.date_range('2025-04-01', periods=len(frame), freq='D')
    frame = frame.assign(origin=dates, target_on=dates, available_on=dates)
    recipe.update({
        'split_mode': 'chronological', 'origin_col': 'origin',
        'target_on_col': 'target_on', 'available_on_col': 'available_on',
        'holdout_start': dates[60].date().isoformat(),
        'folds': [
            {'train_end': '2025-04-20', 'validation_start': '2025-04-21', 'validation_end': '2025-04-25'},
            {'train_end': '2025-05-04', 'validation_start': '2025-05-05', 'validation_end': '2025-05-09'},
        ],
    })
    recipe.pop('n_splits')
    return frame.iloc[:60], frame.iloc[60:], recipe


def _multiclass_data():
    rows = np.arange(90)
    grade = rows % 3
    labels = np.array(['third', 'first', 'second'])
    frame = pd.DataFrame({
        'x': (grade - 1) * 5.0 + 0.025 * (rows % 5),
        'y': labels[grade],
    })
    recipe = {
        'task': 'multiclass', 'split_mode': 'stratified_kfold', 'n_splits': 2,
        'classes': labels.tolist(),
        'gate': {'mean_max': 0.09, 'worst_max': 0.09, 'min_gain': 0.5},
    }
    return frame.iloc[:72], frame.iloc[72:], recipe


def _ranking_data():
    group = np.repeat(np.arange(16), 4)
    x = np.tile([4.0, 3.0, 2.0, -4.0], 16)
    frame = pd.DataFrame({'query': group, 'x': x, 'y': (x < 0).astype(int)})
    frame.loc[frame['query'] == 15, 'y'] = 0
    recipe = {
        'task': 'ranking', 'split_mode': 'group_kfold', 'n_splits': 2,
        'group_col': 'query', 'capacity': 1,
        'gate': {'mean_min': 0.95, 'worst_min': 0.95, 'min_gain': 0.2},
    }
    return frame.iloc[:48], frame.iloc[48:], recipe


@pytest.mark.parametrize(('make_data', 'source', 'primary'), [
    pytest.param(_temporal_data, TIME_SAFE_CANDIDATE, 'mae', id='regression-chronological'),
    pytest.param(_binary_data, BINARY_CANDIDATE, 'brier', id='binary-cost-threshold'),
    pytest.param(_temporal_binary_data, TIME_BINARY_CANDIDATE, 'brier', id='binary-chronological'),
    pytest.param(_multiclass_data, MULTICLASS_CANDIDATE, 'log_loss', id='multiclass-class-order'),
    pytest.param(_ranking_data, RANKING_CANDIDATE, 'ndcg', id='ranking-top-k'),
])
def test_four_tasks_pass_referee_and_score_holdout_once(tmp_path, make_data, source, primary):
    development, held, recipe = make_data()
    export_rows = recipe['task'] == 'regression'
    if export_rows:
        recipe.update(
            release_regression_holdout_rows=True, regression_large_shortfall_threshold=5,
            secondary_gates={
                'upper_quartile_mean_shortfall_gain_min': 0, 'upper_quartile_large_shortfall_rate_gain_min': 0,
                'upper_quartile_large_shortfall_mean_gain_min': 0,
            },
            temporal_rule_baselines={'trailing': {'operation': 'trailing_mean', 'periods': 3}},
        )
    report, run_dir, holdout = _run_case(tmp_path, development, held, source, recipe)
    rows_file = run_dir / 'holdout_rows.csv'
    assert not rows_file.exists()

    assert report['status'] == 'QUALIFIED'
    assert report['deployment_recommendation'] == 'deploy_ml'
    assert report['leakage_check']['passed']
    required_checks = {
        'repeatability_baseline', 'future_mutation',
        'batch_and_other_row_mutation', 'training_boundary_mutation',
    }
    assert report['leakage_checks'] == report['leakage_check']
    for fold in report['folds']:
        checks = {
            check['check']: check for check in report['leakage_checks']['checks']
            if check['fold_id'] == fold['fold_id']
        }
        assert required_checks <= checks.keys()
        assert all(checks[name]['max_diff'] <= TOLERANCE for name in required_checks)
    assert report['reproducibility']['passed']
    assert report['reproducibility']['max_error'] <= TOLERANCE
    metrics = report['metrics']
    assert len(report['folds']) == 2
    assert metrics['baseline_gain'] >= recipe['gate']['min_gain']
    assert report['error_diagnostics']

    if recipe['task'] == 'regression':
        assert metrics['mae'] < 0.02
        assert metrics['rmse'] < 0.02
        assert metrics['worst_fold_mae'] < 0.02
    elif recipe['task'] == 'binary':
        # Every score is below 0.5. Perfect recall requires a training-derived threshold.
        assert metrics['precision'] == metrics['recall'] == metrics['f1'] == 1.0
        assert metrics['avg_decision_cost'] == 0.0
        assert metrics['cost_reduction_rate'] == 1.0
        assert metrics['pr_auc'] == metrics['roc_auc'] == 1.0
        assert metrics['worst_fold_brier'] < 0.14
    elif recipe['task'] == 'multiclass':
        assert metrics['macro_f1'] == metrics['accuracy'] == 1.0
        assert metrics['log_loss'] < 0.09
        assert metrics['worst_fold_log_loss'] < 0.09
    elif recipe['task'] == 'ranking':
        assert metrics['ndcg'] == metrics['unit_capture'] == metrics['worst_origin_capture'] == 1.0
        assert metrics['zero_outcome_false_alerts'] == 0

    if recipe['task'] == 'regression':
        wrong_holdout = tmp_path / 'wrong.csv'
        wrong_holdout.write_bytes(holdout.read_bytes() + b'\n')
        with pytest.raises(ValueError, match='(?i)sha.?256|digest|hash'):
            freeze_and_evaluate_holdout(run_dir, wrong_holdout)
        assert not rows_file.exists()
        copied_run = tmp_path / 'copied-before-scoring'
        shutil.copytree(run_dir, copied_run)
        tampered_run = tmp_path / 'tampered-before-scoring'
        shutil.copytree(run_dir, tampered_run)
        frozen_model = tampered_run / 'model.joblib'
        frozen_model.write_bytes(frozen_model.read_bytes() + b'\n')
        with pytest.raises(ValueError, match='(?i)model.joblib.*sha.?256'):
            freeze_and_evaluate_holdout(tampered_run, holdout)

    official = freeze_and_evaluate_holdout(run_dir, holdout)
    assert official['status'] == 'OFFICIAL_HOLDOUT_SCORED'
    seal = official['seal']
    assert seal['candidate_sha256'] == _digest(tmp_path / 'candidate_pipeline.py')
    assert seal['holdout_sha256'] == _digest(holdout)
    for name in ('recipe_sha256', 'model_sha256'):
        assert len(seal[name]) == 64
        assert int(seal[name], 16) > 0
    assert np.isfinite(official['metrics'][primary])
    if export_rows:
        assert official['holdout_row_report'] == {
            'file': rows_file.name, 'sha256': _digest(rows_file), 'row_count': len(held),
        }
        rows = pd.read_csv(rows_file)
        np.testing.assert_allclose(rows['actual'], held['y'])
        np.testing.assert_allclose(rows['absolute_error'], (rows['actual'] - rows['prediction']).abs())
        np.testing.assert_allclose(
            rows['strongest_baseline_absolute_error'],
            (rows['actual'] - rows['strongest_baseline_prediction']).abs(),
        )
        assert rows['absolute_error'].mean() == pytest.approx(official['metrics']['mae'])
        assert rows['strongest_baseline_absolute_error'].mean() == pytest.approx(
            official['strongest_baseline_result']['metrics']['mae']
        )
        assert official['regression_large_shortfall_threshold'] == 5
        comparators = official['registered_baseline_metrics']
        assert {'constant_mean', 'constant_median', 'temporal:trailing'} <= comparators.keys()
        assert official['strongest_baseline'] == min(comparators, key=lambda name: (comparators[name]['mae'], name))
        assert all(official['secondary_gate_results'].values())
        assert official['metrics']['upper_quartile_large_shortfall_mean'] == 0
        assert official['error_diagnostics']['upper_quartile_large_shortfall_count'] == 0
    else:
        assert 'holdout_row_report' not in official
        assert not rows_file.exists()
    if recipe['task'] == 'ranking':
        assert official['metrics']['zero_outcome_false_alerts'] == 1
    with pytest.raises(ValueError, match='(?i)once|already|consum|scor'):
        freeze_and_evaluate_holdout(run_dir, holdout)
    if recipe['task'] == 'regression':
        assert _digest(rows_file) == official['holdout_row_report']['sha256']
        with pytest.raises(ValueError, match='(?i)once|already|consum|scor'):
            freeze_and_evaluate_holdout(copied_run, holdout)
        assert not (copied_run / rows_file.name).exists()


def test_future_batch_statistics_trigger_leakage_disqualification(tmp_path):
    development, held, recipe = _temporal_data()
    report, run_dir, holdout = _run_case(tmp_path, development, held, BATCH_LEAK_CANDIDATE, recipe)

    assert report['status'] == 'DISQUALIFIED_LEAKAGE'
    assert report['deployment_recommendation'] == 'hold_needs_data_or_enrichment'
    assert not report['leakage_check']['passed']
    assert report['leakage_check']['max_error'] > TOLERANCE
    assert any(
        check['check'] == 'future_perturbation' and check['max_error'] > TOLERANCE
        for check in report['leakage_check']['checks']
    )
    assert any(check['check'] == 'future_mutation' and not check['passed']
               for check in report['leakage_checks']['checks'])
    with pytest.raises(ValueError, match='(?i)recommend|eligib|leak|disqualif|deploy'):
        freeze_and_evaluate_holdout(run_dir, holdout)


def test_regression_shortfall_guards_compare_fold_mean_frequency_and_magnitude():
    from harness.model_lab import referee

    _, _, document = _temporal_data()
    gates = {
        'upper_quartile_mean_shortfall_gain_min': 0, 'upper_quartile_large_shortfall_rate_gain_min': 0,
        'upper_quartile_large_shortfall_mean_gain_min': 0.5,
    }
    document.update(target_col='y', holdout_sha256='f' * 64, secondary_gates=gates,
                    gate={'mean_max': 100, 'worst_max': 100, 'min_gain': 0})
    with pytest.raises(ValueError, match='require regression_large_shortfall_threshold'):
        referee.parse_recipe(document)
    recipe = referee.parse_recipe({**document, 'regression_large_shortfall_threshold': 5})

    actual = np.arange(10, 90, 10, dtype=float)
    evaluation = pd.DataFrame({'y': actual, 'origin': pd.date_range('2025-01-01', periods=len(actual))})
    # Both large frequency and average shortfall inspect the two busiest actual days.
    estimate = actual - np.array([0, 0, 0, 0, 0, 0, 5, 6])
    reference = actual + np.array([10, 10, 10, 10, 10, 10, 0, 0])
    score = referee._score(recipe, evaluation, estimate)
    baseline = referee._score(recipe, evaluation, reference)
    assert score['mae'] < baseline['mae']
    assert score['upper_quartile_mean_shortfall'] == pytest.approx(5.5)
    assert score['upper_quartile_large_shortfall_rate'] == 0.5
    assert score['upper_quartile_large_shortfall_mean'] == pytest.approx(6)
    assert score['error_diagnostics']['upper_quartile_large_shortfall_count'] == 1
    assert baseline['upper_quartile_large_shortfall_mean'] == 0
    assert baseline['error_diagnostics']['upper_quartile_large_shortfall_count'] == 0
    score.update(referee._shortfall_gains(recipe, score, baseline))
    assert not referee._passes(recipe, referee._aggregate(recipe, [score]))

    second = referee._score(recipe, evaluation, actual)
    weaker = referee._score(recipe, evaluation, actual - 15)
    second.update(referee._shortfall_gains(recipe, second, weaker))
    combined = referee._aggregate(recipe, [score, second])
    assert combined['upper_quartile_mean_shortfall_gain'] == pytest.approx(4.75)
    assert combined['upper_quartile_large_shortfall_rate_gain'] == 0.25
    assert combined['upper_quartile_large_shortfall_mean_gain'] == pytest.approx(4.5)
    assert referee._passes(recipe, combined)


def test_target_only_history_does_not_remove_available_current_predictors():
    from harness.model_lab import referee

    development, _, document = _temporal_data()
    development['published'] = development['origin'] - pd.Timedelta(hours=1)
    document.update(
        target_col='y', holdout_sha256='a' * 64, history_policy='rolling_observed',
        feature_cols=['x'], feature_available_on={'x': 'published'}, history_feature_cols=[],
    )
    recipe = referee.parse_recipe(document)
    frame = referee.prepare_frame(development, recipe)
    fold = referee.make_folds(frame, recipe)[1]
    train, fit_context = referee._candidate_fit_inputs(fold.train, recipe, ('x',), fold.train_end)
    assert 'x' in train
    assert list(fit_context['history_df']) == ['origin', 'y', 'target_on', 'available_on']
    assert not fit_context['feature_available_on']
    batches, _ = referee.candidate_batches(fold.evaluation, frame, recipe, ('x',))
    for evaluation, context in batches:
        assert evaluation['x'].notna().all()
        assert 'x' not in context['history_df']
        assert 'published' not in context['history_df']
    probe = referee.future_probes(fold.evaluation, frame, recipe, ('x',))
    assert 'x' not in probe.reference[1]['history_df']
    source = dedent("""
        from harness.model_lab.components import ModularPipeline

        def pipeline():
            return ModularPipeline(
                'regression', ['x'], 'linear_regularized',
                history_config={'origin_col': 'origin', 'target_on_col': 'target_on',
                                'available_on_col': 'available_on', 'history_feature_cols': []},
            )

        def fit(train_df, target_col, context):
            state = pipeline().fit(train_df, target_col, context)
            assert 'x' in state['feature_columns']
            assert any(name.startswith('y_lag_') for name in state['feature_columns'])
            assert not any(name.startswith('x_lag_') for name in state['feature_columns'])
            assert 'x' not in state['history'] and 'published' not in state['history']
            return state

        def predict(eval_df, model_state, context):
            assert eval_df['x'].notna().all()
            assert 'x' not in context['history_df']
            return pipeline().predict(eval_df, model_state, context)
    """)
    fitted = kitchen.run_candidate_batches(source, train, batches, 'y', fit_context)
    assert fitted.parity_max_error == 0.0
    assert all(np.isfinite(prediction).all() for prediction in fitted.predictions)


def test_row_order_dependent_candidate_is_disqualified(tmp_path):
    development = pd.DataFrame({
        'group_id': np.repeat(np.arange(4), 3), 'x': np.arange(12), 'y': np.arange(12),
    })
    source = """
        import numpy as np

        def fit(train_df, target_col, context):
            return None

        def predict(eval_df, model_state, context):
            return np.arange(len(eval_df), dtype=float)
    """
    recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2, 'group_col': 'group_id',
        'gate': {'mean_max': 30, 'worst_max': 30, 'min_gain': 0},
    }
    report, _, _ = _run_case(tmp_path, development, development.assign(group_id=100), source, recipe)

    assert report['status'] == 'DISQUALIFIED_LEAKAGE'
    assert report['deployment_recommendation'] == 'hold_needs_data_or_enrichment'
    assert any(check['check'] == 'row_order_invariance' and not check['passed']
               for check in report['leakage_check']['checks'])
    assert any(check['check'] == 'batch_and_other_row_mutation' and not check['passed']
               for check in report['leakage_checks']['checks'])


def test_static_split_cannot_be_used_for_a_date_bearing_table(tmp_path):
    development, held, _ = _temporal_data()
    development = development.assign(group_id=np.arange(len(development)) // 2)
    held = held.assign(group_id=100)
    static_recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2,
        'group_col': 'group_id', 'gate': {'mean_max': 1, 'worst_max': 1, 'min_gain': 0.5},
    }
    with pytest.raises(ValueError, match='(?i)chronological|time|date'):
        _run_case(tmp_path, development, held, LINEAR_CANDIDATE, static_recipe)


def test_registered_holdout_cannot_be_used_as_development(tmp_path):
    table = tmp_path / 'held-data.csv'
    pd.DataFrame({'query': [1, 1, 2, 2], 'x': [1, 2, 3, 4], 'y': [2, 4, 6, 8]}).to_csv(table, index=False)
    candidate = tmp_path / 'candidate_pipeline.py'
    candidate.write_text(dedent(LINEAR_CANDIDATE), encoding='utf-8')
    recipe = {
        'task': 'regression', 'target_col': 'y', 'split_mode': 'group_kfold', 'n_splits': 2,
        'group_col': 'query', 'holdout_sha256': _digest(table),
        'gate': {'mean_max': 1, 'worst_max': 1, 'min_gain': 0.1},
    }

    with pytest.raises(ValueError, match='(?i)holdout.*development|development.*holdout'):
        run_referee(candidate, recipe, table, tmp_path / 'run')


@pytest.mark.parametrize('statement', [
    'import os',
    'import subprocess',
    "open('/etc/passwd')",
    "eval('1 + 1')",
    'from pathlib import Path',
    'import socket as network',
    'import duckdb',
    "__import__('os')",
])
def test_unsafe_candidate_is_rejected_by_ast_without_execution(statement):
    with pytest.raises(kitchen.KitchenSecurityError):
        kitchen.validate_candidate(f'{statement}\n{dedent(LINEAR_CANDIDATE)}')


def test_rule_deployment_and_feedback_exclude_held_information(tmp_path, monkeypatch, capsys):
    from harness.cli import main

    x = np.tile([-3, -1, 1, 3], 12)
    development = pd.DataFrame({
        'group_id': np.repeat(np.arange(12), 4),
        'x': x,
        'fallback': 4 * x + 5,
        'weaker_rule': np.zeros(len(x)),
        'private_tag': 'development-only-row-marker',
        'y': 4 * x + 5,
    })
    held = development.iloc[:4].assign(
        group_id=100, y=821.75, fallback=819.5, private_tag='held-only-row-marker',
    )
    recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2,
        'group_col': 'group_id', 'rule_baselines': ['fallback', 'weaker_rule'],
        'feature_subsets': {'internal_only': ['x']},
        'gate': {'mean_max': 0.1, 'worst_max': 0.1, 'min_gain': 0.5},
    }
    report, run_dir, holdout = _run_case(tmp_path, development, held, MEAN_CANDIDATE, recipe)

    assert report['deployment_recommendation'] == 'deploy_rule'
    assert report['leakage_check']['passed']
    assert report['metrics']['baseline_gain'] < 0
    assert 'internal_only' in report['ablations']

    def unexpected_candidate(*args, **kwargs):
        pytest.fail('A changed recipe reached the kitchen.')

    changed_recipe = {
        **recipe, 'target_col': 'y', 'seed': 29, 'holdout_sha256': _digest(holdout),
        'gate': {**recipe['gate'], 'mean_max': 10},
    }
    with monkeypatch.context() as patch:
        patch.setattr(kitchen, 'run_candidate_batches', unexpected_candidate)
        with pytest.raises(ValueError, match='(?i)recipe|gate|preregister'):
            run_referee(tmp_path / 'candidate_pipeline.py', changed_recipe,
                        tmp_path / 'development.csv', tmp_path / 'changed-recipe-run')

    feedback = build_referee_feedback(run_dir)
    assert feedback['error_diagnostics']
    assert len(feedback['folds']) == 2
    assert feedback['leakage_check']['passed']
    serialized = json.dumps(feedback, allow_nan=False)
    assert 'target_quantile_bias' in serialized
    for raw_value in ('821.75', 'held-only-row-marker', 'development-only-row-marker'):
        assert raw_value not in serialized
    assert main(['model-lab', 'referee-feedback', '--run-dir', str(run_dir)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        'metrics': feedback['metrics'], 'error_diagnostics': feedback['error_diagnostics'],
        'folds': report['folds'], 'strongest_baseline': report['strongest_baseline'],
        'strongest_baseline_metrics': report['baselines'][report['strongest_baseline']],
    }

    with pytest.raises(ValueError, match='(?i)approv|recommend|deploy'):
        freeze_and_evaluate_holdout(run_dir, holdout)
    official = freeze_and_evaluate_holdout(run_dir, holdout, approve_rule=True)
    assert official['metrics']['mae'] == 2.25
    assert build_referee_feedback(run_dir) == feedback


def test_csv_lag_disclosure_and_confirmed_holdout_receipts(tmp_path):
    development, held, recipe = _temporal_data()
    recipe.pop('available_on_col')
    recipe['timestamp_trust'] = 'tier_2_csv_conservative_lag'
    recipe['confirmation_folds'] = [recipe['folds'].pop()]
    development = development.drop(columns='available_on').assign(
        category=np.where(development['x'] <= 0, 'low', 'high'),
    )
    held = held.drop(columns='available_on').assign(
        category=np.where(held['x'] <= 0, 'low', 'high'), y=[3, 11, 20, 31, -23],
    )
    recipe['categorical_rule_baselines'] = ['category']

    with pytest.raises(ValueError, match='conservative_lag_assumption'):
        _run_case(tmp_path, development, held, LINEAR_CANDIDATE, recipe)
    assumption = '내부 원장 라벨은 기록된 관측일 다음 날부터 사용합니다.'
    recipe['conservative_lag_assumption'] = assumption
    report, run_dir, holdout = _run_case(tmp_path, development, held, LINEAR_CANDIDATE, recipe)

    expected = {
        'availability_tier': 'tier_2_csv_conservative_lag',
        'notice': '사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증',
        'conservative_lag_assumption': assumption,
    }
    assert report['delivery_disclosure'] == expected
    assert json.loads((run_dir / 'report.json').read_bytes())['delivery_disclosure'] == expected
    assert report['confirmation']['passed']
    assert report['deployment_recommendation'] == 'deploy_ml'
    assert {check['fold_id'] for check in report['leakage_checks']['checks']} == {'first', 'second'}
    result = freeze_and_evaluate_holdout(run_dir, holdout)
    assert result['delivery_disclosure'] == expected
    assert result['primary_metric'] == 'mae'
    assert result['metrics']['mae'] == pytest.approx(3.8)
    assert result['metrics']['rmse'] == pytest.approx(np.sqrt(20.2))
    assert result['error_diagnostics']['mean_residual'] == pytest.approx(2.2)
    assert result['error_diagnostics']['target_quantile_bias'] == [
        pytest.approx({'interval': 'lower_quartile', 'count': 1, 'mae': 4.0,
                       'mean_residual': -4.0, 'underprediction_rate': 0.0}),
        pytest.approx({'interval': 'middle_half', 'count': 3, 'mae': 7 / 3,
                       'mean_residual': 7 / 3, 'underprediction_rate': 1.0}),
        pytest.approx({'interval': 'upper_quartile', 'count': 1, 'mae': 8.0,
                       'mean_residual': 8.0, 'underprediction_rate': 1.0}),
    ]
    assert result['strongest_baseline'] == 'category_mean:category'
    # Keep the registered winner and show all pre-fitted references in this same claim.
    registered = result['registered_baseline_metrics']
    assert registered[result['strongest_baseline']] == result['strongest_baseline_result']['metrics']
    assert set(registered) == set(report['baselines'])
    assert {'constant_mean', 'constant_median'} <= set(registered)
    assert result['strongest_baseline'] == report['strongest_baseline']
    rule = result['strongest_baseline_result']
    residuals = np.array([80 / 9 + 3, -3.25, 5.75, 16.75, 80 / 9 - 23])
    assert rule['metrics']['mae'] == pytest.approx(np.abs(residuals).mean())
    assert rule['metrics']['rmse'] == pytest.approx(np.sqrt(np.square(residuals).mean()))
    assert rule['error_diagnostics']['mean_residual'] == pytest.approx(residuals.mean())
    assert [row['mean_residual'] for row in rule['error_diagnostics']['target_quantile_bias']] == pytest.approx(
        [residuals[-1], residuals[:3].mean(), residuals[3]],
    )
    assert json.loads((run_dir / 'evaluation.json').read_bytes()) == result
    assert (run_dir / 'holdout.json').read_bytes() == (run_dir / 'evaluation.json').read_bytes()
    with pytest.raises(ValueError, match='one-time'):
        freeze_and_evaluate_holdout(run_dir, holdout)


def test_rolling_observed_replays_strictly_matured_labels(tmp_path):
    development, held, recipe = _temporal_data()
    development = development.assign(y=development['origin'].dt.day.astype(float))
    held = held.assign(y=held['origin'].dt.day.astype(float))
    held.loc[held.index[1:], 'y'] += 100
    development = development.assign(measured=2 * development['y'], release_at=development['target_on'])
    held = held.assign(measured=2 * held['y'], release_at=held['target_on'])
    development.loc[development.index[3], 'release_at'] = pd.Timestamp('2030-01-01')
    recipe.update(
        history_policy='rolling_observed', history_max_origins=2,
        feature_available_on={'measured': 'release_at'},
    )
    recipe['confirmation_folds'] = [recipe['folds'].pop()]
    candidate = """
        import pandas as pd

        def fit(train_df, target_col, context):
            assert train_df['measured'].isna().all()
            snapshot = context['history_df']
            cutoff = context['history_cutoff']
            release = context['feature_available_on']['measured']
            assert release not in train_df
            assert len(snapshot) > context['history_max_origins']
            assert set(snapshot[context['origin_col']]) <= set(train_df[context['origin_col']])
            assert (snapshot[context['target_on_col']] < cutoff).all()
            assert (snapshot[context['available_on_col']] < cutoff).all()
            assert (snapshot[release].dropna() < cutoff).all()
            assert snapshot['measured'].isna().any()
            assert snapshot[release].isna().equals(snapshot['measured'].isna())
            return (snapshot['measured'] / snapshot[target_col]).dropna().mean()

        def predict(eval_df, model_state, context):
            history = context['history_df'].dropna(subset=['measured']).sort_values('target_on')
            origin = eval_df[context['origin_col']]
            release = context['feature_available_on']['measured']
            assert (history['target_on'] < origin.min()).all()
            assert (history['available_on'] < origin.min()).all()
            assert (history[release] < origin.min()).all()
            origin_of_observation = history[context['origin_col']].iloc[-1]
            return history['measured'].iloc[-1] / model_state + (origin - origin_of_observation).dt.days
    """
    report, run_dir, holdout = _run_case(tmp_path, development, held, candidate, recipe)
    assert report['deployment_recommendation'] == 'deploy_ml'
    assert report['confirmation']['passed']
    assert report['leakage_checks']['passed']
    assert report['reproducibility']['max_error'] <= TOLERANCE

    official = freeze_and_evaluate_holdout(run_dir, holdout)
    # The +100 shift is first observed after the second held outcome and its delay.
    assert official['metrics']['mae'] == pytest.approx(40.0)


def test_temporal_calibration_receives_only_its_authorized_fit_history(monkeypatch):
    from harness.model_lab._referee_data import all_feature_subsets, parse_recipe, prepare_frame
    from harness.model_lab.referee import _temporal_threshold

    development, _, document = _temporal_binary_data()
    recipe = parse_recipe({
        **document, 'target_col': 'y', 'classes': [0, 1], 'holdout_sha256': '0' * 64,
        'history_policy': 'rolling_observed',
    })
    raw_train = prepare_frame(development, recipe)
    features = all_feature_subsets(raw_train, recipe)['all_features']

    def record_fit(source, train, batches, target_col, context, *, timeout):
        history = context['history_df']
        cutoff = context['history_cutoff']
        calibration_origins = {frame['origin'].iloc[0] for frame, _ in batches}
        assert cutoff == min(calibration_origins)
        assert set(history['origin']) == set(train['origin'])
        assert (history['target_on'] < cutoff).all()
        assert set(history['origin']).isdisjoint(calibration_origins)
        return kitchen.KitchenBatchResult([np.full(len(frame), 0.5) for frame, _ in batches], b'fake', 0.0)

    monkeypatch.setattr(kitchen, 'run_candidate_batches', record_fit)
    threshold, parity = _temporal_threshold('candidate', raw_train, recipe, features)
    assert np.isfinite(threshold)
    assert parity == 0.0


def test_binary_cost_gate_and_official_comparison(tmp_path):
    development, held, recipe = _binary_data()
    held = held.assign(x=held['x'] - 0.5)
    recipe.update(gate_metric='avg_decision_cost', gate={'mean_max': 0.02, 'worst_max': 0.02, 'min_gain': 0.1})
    report, run_dir, holdout = _run_case(tmp_path, development, held, BINARY_CANDIDATE, recipe)
    assert report['primary_metric'] == 'avg_decision_cost'
    assert report['deployment_recommendation'] == 'deploy_ml'
    assert report['metrics']['worst_fold_avg_decision_cost'] == 0
    assert report['metrics']['baseline_gain'] > 0.1
    assert report['metrics']['worst_fold_brier'] > recipe['gate']['worst_max']

    official = freeze_and_evaluate_holdout(run_dir, holdout)
    assert official['primary_metric'] == 'avg_decision_cost'
    # The unseen channel shifts scores below the frozen training threshold.
    assert official['metrics']['avg_decision_cost'] == 1.0
    assert official['threshold'] > 0
    assert official['error_diagnostics']['confusion_matrix'] == [[12, 0], [3, 0]]
    comparison = official['strongest_baseline_result']
    assert comparison['metrics']['avg_decision_cost'] == pytest.approx(0.8)
    assert comparison['error_diagnostics']['confusion_matrix'] == [[0, 12], [0, 3]]
    assert official['metrics']['baseline_gain'] == pytest.approx(-0.2)


@pytest.mark.parametrize(('fraction', 'expected'), [(None, 6), (0.1, 2), (0.4, 8), (0.5, 10)])
def test_calibration_fraction_splits_only_prior_training_origins(fraction, expected):
    from harness.model_lab._referee_data import calibration_fold, parse_recipe

    _, _, document = _temporal_binary_data()
    document.update(target_col='y', holdout_sha256='0' * 64, classes=[0, 1])
    if fraction is not None:
        document['calibration_fraction'] = fraction
    recipe = parse_recipe(document)
    origins = pd.date_range('2025-01-01', periods=20, tz='UTC')
    train = pd.DataFrame({
        recipe.origin_col: origins.repeat(2),
        recipe.target_on_col: origins.repeat(2) + pd.Timedelta(hours=1),
        'y': [0, 1] * len(origins),
    })
    if recipe.available_on_col:
        train[recipe.available_on_col] = train[recipe.target_on_col]
    fold = calibration_fold(train, recipe)
    boundary = fold.evaluation[recipe.origin_col].min()
    assert fold.evaluation[recipe.origin_col].nunique() == expected
    assert (fold.train[recipe.target_on_col] < boundary).all()
    assert set(fold.evaluation['y']) == set(fold.train['y']) == {0, 1}


@pytest.mark.parametrize('fraction', [0.09, 0.51, None, '0.3', True, float('nan'), float('inf')])
def test_recipe_rejects_invalid_calibration_fraction(fraction):
    from harness.model_lab._referee_data import parse_recipe

    _, _, document = _temporal_binary_data()
    document.update(target_col='y', holdout_sha256='0' * 64, calibration_fraction=fraction)
    with pytest.raises(ValueError, match='calibration_fraction'):
        parse_recipe(document)


def test_binary_threshold_policy_recipe_validation():
    from harness.model_lab._referee_data import parse_recipe

    _, _, binary = _binary_data()
    binary.update(target_col='y', holdout_sha256='0' * 64)
    default = parse_recipe(binary)
    explicit = parse_recipe({**binary, 'threshold_policy': 'empirical_calibration'})
    assert default == explicit
    assert default.threshold_policy == 'empirical_calibration'
    assert parse_recipe({**binary, 'threshold_policy': 'bayes_cost'}).threshold_policy == 'bayes_cost'

    for invalid in (None, 'unknown', 0):
        with pytest.raises(ValueError, match='threshold_policy'):
            parse_recipe({**binary, 'threshold_policy': invalid})

    _, _, regression = _temporal_data()
    regression.update(target_col='y', holdout_sha256='0' * 64)
    assert parse_recipe(regression).threshold_policy is None
    with pytest.raises(ValueError, match='threshold_policy.*binary'):
        parse_recipe({**regression, 'threshold_policy': 'bayes_cost'})


@pytest.mark.parametrize(('policy', 'make_data'), [
    pytest.param('empirical_calibration', _temporal_binary_data, id='empirical-chronological'),
    pytest.param('bayes_cost', _temporal_binary_data, id='bayes-chronological'),
    pytest.param('bayes_cost', _binary_data, id='bayes-static'),
])
def test_binary_threshold_policy_search_feedback_and_sealed_holdout(tmp_path, capsys, monkeypatch, policy, make_data):
    from harness.cli import main
    from harness.model_lab import referee

    development, held, recipe = make_data()
    temporal = recipe['split_mode'] == 'chronological'
    recipe.update(
        threshold_policy=policy, gate_metric='avg_decision_cost', miss_cost=3, false_alarm_cost=1,
        categorical_rule_baselines=['channel'],
        gate={'mean_max': 0.02, 'worst_max': 0.02, 'min_gain': 0.1},
    )
    if temporal:
        recipe['confirmation_folds'] = [{**recipe['folds'].pop(), 'fold_id': 'sealed-confirmation-marker'}]
    development = development.assign(
        x=np.where(development['y'].eq(1), 0.6, 0.05),
        channel=np.where(development['y'].eq(1) | (development.index % 2 == 0), 'web', 'store'),
    )
    held = held.assign(x=np.where(held['y'].eq(1), 0.25, 0.05), channel='unseen')
    candidate = """
        def fit(train_df, target_col, context):
            return None

        def predict(eval_df, model_state, context):
            return eval_df['x'].clip(0, 1).to_numpy()
    """

    def unexpected_calibration(*args, **kwargs):
        pytest.fail('Bayes policy must not fit an empirical threshold or calibration fold.')

    bayes = policy == 'bayes_cost'
    with monkeypatch.context() as patch:
        if bayes:
            from harness.model_lab.components import _calibration, objectives

            patch.setattr(objectives, '_fit_cost_threshold', unexpected_calibration)
            patch.setattr(_calibration, 'chronological_calibration_fold', unexpected_calibration)
        report, run_dir, holdout = _run_case(tmp_path, development, held, candidate, recipe)

        threshold = 0.25 if bayes else 0.6
        assert report['deployment_recommendation'] == 'deploy_ml'
        assert report['threshold_policy'] == policy
        assert report['strongest_baseline'] == 'category_prior:channel'
        assert report['leakage_checks']['passed']
        assert report['reproducibility']['max_error'] <= TOLERANCE
        if temporal:
            assert report['confirmation']['passed']
            assert report['confirmation']['folds'][0]['metrics']['threshold'] == threshold

        assert main(['model-lab', 'referee-feedback', '--run-dir', str(run_dir)]) == 0
        feedback_text = capsys.readouterr().out
        feedback = json.loads(feedback_text)
        assert set(feedback) == {'metrics', 'error_diagnostics', 'threshold_policy', 'folds'}
        assert feedback['threshold_policy'] == policy
        assert [entry['fold_id'] for entry in feedback['folds']] == [fold['fold_id'] for fold in report['folds']]
        for fold in feedback['folds']:
            assert fold['metrics'] == pytest.approx({
                'threshold': threshold, 'bayes_threshold': 0.25,
                'alert_rate': 0.2, 'positive_rate': 0.2, 'pr_auc': 1.0, 'roc_auc': 1.0,
                'brier': 0.034, 'expected_calibration_error': 0.12,
            })
        assert 'sealed-confirmation-marker' not in feedback_text
        assert 'unseen' not in feedback_text

        official = freeze_and_evaluate_holdout(run_dir, holdout)
        assert official['status'] == 'OFFICIAL_HOLDOUT_SCORED'
        assert official['threshold_policy'] == policy
        assert official['bayes_threshold'] == 0.25
        assert official['threshold'] == threshold
        assert official['seal']['recipe_sha256'] == _digest(run_dir / 'recipe.json')
        assert official['metrics']['avg_decision_cost'] == pytest.approx(0.0 if bayes else 0.6)
        assert official['error_diagnostics']['confusion_matrix'] == [[12, 0], [0, 3] if bayes else [3, 0]]
        baseline_threshold = official['strongest_baseline_result']['threshold']
        assert baseline_threshold == pytest.approx(0.25 if bayes else (11 + 0.2) / 33)
        with pytest.raises(ValueError, match='one-time official evaluation'):
            freeze_and_evaluate_holdout(run_dir, holdout)

    changed_policy = 'empirical_calibration' if bayes else 'bayes_cost'
    with pytest.raises(ValueError, match='different preregistered referee recipe'):
        run_referee(
            tmp_path / 'candidate_pipeline.py',
            {**recipe, 'target_col': 'y', 'seed': 29, 'holdout_sha256': _digest(holdout),
             'threshold_policy': changed_policy},
            tmp_path / 'development.csv', tmp_path / 'changed-policy-run',
        )


def test_confirmation_is_private_and_blocks_search_only_winner(tmp_path, capsys):
    from harness.cli import main

    development, held, recipe = _temporal_data()
    development = development.assign(available_on=development['origin'])
    private_fold = {**recipe['folds'].pop(), 'fold_id': 'private-fold-marker'}
    recipe['confirmation_folds'] = [private_fold]
    is_confirmation = development['origin'].between(private_fold['validation_start'], private_fold['validation_end'])
    development.loc[is_confirmation, 'y'] += 987.25
    candidate, development_path, holdout_path, recipe_path, run_dir = (
        tmp_path / name for name in ('candidate.py', 'development.csv', 'holdout.csv', 'recipe.json', 'run')
    )
    candidate.write_text(dedent(LINEAR_CANDIDATE), encoding='utf-8')
    development.to_csv(development_path, index=False)
    held.to_csv(holdout_path, index=False)
    recipe.update(target_col='y', holdout_sha256=_digest(holdout_path))
    recipe_path.write_text(json.dumps(recipe), encoding='utf-8')

    assert main([
        'model-lab', 'referee-run', '--candidate', str(candidate), '--recipe', str(recipe_path),
        '--development', str(development_path), '--output-dir', str(run_dir),
        '--candidate-id', 'child', '--parent-id', 'parent', '--hypothesis', '선형 관계 검증',
    ]) == 0
    run_output = capsys.readouterr().out
    report = json.loads((run_dir / 'report.json').read_bytes())
    assert report['metrics']['mae'] < recipe['gate']['mean_max']
    assert report['confirmation']['metrics']['mae'] == pytest.approx(987.25)
    assert not report['confirmation']['passed']
    assert report['deployment_recommendation'] == 'hold_needs_data_or_enrichment'
    assert not (run_dir / 'model.joblib').exists()
    assert report['delivery_disclosure'] == {'availability_tier': 'tier_1_observed_available_at'}

    assert main(['model-lab', 'referee-feedback', '--run-dir', str(run_dir)]) == 0
    feedback_output = capsys.readouterr().out
    feedback = json.loads(feedback_output)
    assert feedback == {
        'metrics': report['metrics'], 'error_diagnostics': report['error_diagnostics'],
        'folds': report['folds'], 'strongest_baseline': report['strongest_baseline'],
        'strongest_baseline_metrics': report['baselines'][report['strongest_baseline']],
    }
    [fold] = feedback['folds']
    assert fold['fold_id'] == 'first'
    assert {'mae', 'rmse', 'baseline_gain'} <= fold['metrics'].keys()
    assert {'mean_residual', 'target_quantile_bias'} == fold['metrics']['error_diagnostics'].keys()
    assert fold['strongest_baseline_metrics']['mae'] > fold['metrics']['mae']
    journal = (tmp_path / 'search_journal.jsonl').read_text(encoding='utf-8')
    assert [json.loads(line) for line in journal.splitlines()] == [{
        'candidate_id': 'child',
        'parent_id': 'parent',
        'hypothesis': '선형 관계 검증',
        'code_sha256': _digest(candidate),
        'search_primary_score': report['metrics']['mae'],
        'leakage_passed': True,
        'deployment_recommendation': report['deployment_recommendation'],
        'confirmation_hidden': True,
    }]
    for output in (run_output, feedback_output, journal):
        assert 'private-fold-marker' not in output
        assert '987.25' not in output
    with pytest.raises(ValueError, match='qualified deploy_ml'):
        freeze_and_evaluate_holdout(run_dir, holdout_path)


@pytest.mark.parametrize('degrade_confirmation', [False, True], ids=['qualified', 'rejected'])
def test_static_multiclass_confirmation_and_search_feedback(tmp_path, capsys, monkeypatch, degrade_confirmation):
    from harness.cli import main
    from harness.model_lab import referee
    from harness.model_lab._referee_data import make_confirmation_folds, parse_recipe

    development, held, recipe = _multiclass_data()
    recipe['confirmation_fraction'] = 0.25
    parsed = parse_recipe({'target_col': 'y', 'seed': 29, 'holdout_sha256': 'a' * 64, **recipe})
    split, = make_confirmation_folds(development, parsed)
    repeated, = make_confirmation_folds(development, parsed)
    assert split.evaluation.index.equals(repeated.evaluation.index)
    search_ids = set(split.train.index)
    locked_ids = set(split.evaluation.index)
    assert not search_ids & locked_ids
    assert search_ids | locked_ids == set(development.index)
    assert split.evaluation['y'].value_counts().to_dict() == dict.fromkeys(recipe['classes'], 6)
    if degrade_confirmation:
        development = development.copy()
        development.loc[split.evaluation.index, 'x'] *= -1

    candidate_fold = referee._candidate_fold
    observed_stages = []

    def verify_fold(source, full, fold, *args):
        assert not set(fold.train.index) & locked_ids
        if fold.fold_id == split.fold_id:
            assert set(fold.train.index) == search_ids
            assert set(fold.evaluation.index) == locked_ids
        else:
            assert set(full.index) == search_ids
            assert set(fold.evaluation.index) <= search_ids
        observed_stages.append(fold.fold_id)
        return candidate_fold(source, full, fold, *args)

    monkeypatch.setattr(referee, '_candidate_fold', verify_fold)
    report, run_dir, holdout = _run_case(tmp_path, development, held, MULTICLASS_CANDIDATE, recipe)
    assert observed_stages == ['fold-1', 'fold-2', split.fold_id]
    assert report['metrics']['log_loss'] < recipe['gate']['mean_max']
    assert report['confirmation']['evaluated']
    assert report['confirmation']['passed'] is not degrade_confirmation
    assert report['confirmation']['strongest_baseline'] == 'class_prior'
    assert report['leakage_checks']['passed']
    assert report['confirmation']['reproducibility']['max_error'] <= TOLERANCE

    assert main(['model-lab', 'referee-feedback', '--run-dir', str(run_dir)]) == 0
    feedback = json.loads(capsys.readouterr().out)
    assert feedback == {key: report[key] for key in ('metrics', 'folds', 'error_diagnostics')}
    for fold in feedback['folds']:
        metrics = fold['metrics']
        assert {'log_loss', 'macro_f1', 'accuracy'} <= metrics.keys()
        diagnostics = metrics['error_diagnostics']
        assert 'top_confusions' in diagnostics
        assert diagnostics['classes'] == [
            {'class': label, 'precision': 1.0, 'recall': 1.0, 'support': 9} for label in recipe['classes']
        ]

    if degrade_confirmation:
        assert report['deployment_recommendation'] == 'hold_needs_data_or_enrichment'
        assert not (run_dir / 'model.joblib').exists()
        with pytest.raises(ValueError, match='qualified deploy_ml'):
            freeze_and_evaluate_holdout(run_dir, holdout)
    else:
        assert report['deployment_recommendation'] == 'deploy_ml'
        assert report['reproducibility']['max_error'] <= TOLERANCE
        official = freeze_and_evaluate_holdout(run_dir, holdout)
        assert official['primary_metric'] == 'log_loss'
        assert official['error_diagnostics']['confusion_matrix'] == (np.eye(3, dtype=int) * 6).tolist()
        baseline = official['strongest_baseline_result']
        assert baseline['metrics']['log_loss'] == pytest.approx(np.log(3))
        assert baseline['error_diagnostics']['top_confusions']
        with pytest.raises(ValueError, match='one-time official evaluation'):
            freeze_and_evaluate_holdout(run_dir, holdout)


@pytest.mark.parametrize(('task', 'labels', 'predictions', 'options', 'pass_limits', 'fail_limits'), [
    ('regression', [0, 1, 2, 3], [0.1, 1.2, 2.1, 3.2], {},
     {'rmse_max': 0.17, 'max_quantile_abs_bias': 0.21},
     {'rmse_max': 0.1, 'max_quantile_abs_bias': 0.15}),
    ('binary', [0, 1, 0, 1], [0.25, 0.55, 0.65, 0.85], {'threshold': 0.5},
     {'brier_max': 0.2, 'ece_max': 0.4, 'pr_auc_min': 0.7},
     {'brier_max': 0.1, 'ece_max': 0.2, 'pr_auc_min': 0.99}),
    ('multiclass', [0, 0, 1, 1, 2, 2],
     [[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1],
      [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]],
     {'classes': [0, 1, 2]}, {'macro_f1_min': 0.7, 'min_class_recall': 0.5},
     {'macro_f1_min': 0.95, 'min_class_recall': 0.9}),
    ('ranking', [2, 1], [0, 1], {'origins': ['a', 'a']},
     {'unit_capture_min': 0.5}, {'unit_capture_min': 0.6}),
])
def test_optional_secondary_gates_cover_every_task(task, labels, predictions, options, pass_limits, fail_limits):
    from dataclasses import replace
    from harness.model_lab import referee
    from harness.model_lab._referee_metrics import score_fold

    if task == 'regression':
        _, _, base = _temporal_data()
    elif task == 'ranking':
        _, _, base = _ranking_data()
        base['gate'] = {'mean_min': 0, 'worst_min': 0, 'min_gain': 0}
    else:
        _, _, base = (_binary_data() if task == 'binary' else _multiclass_data())
    if task != 'ranking':
        base['gate'] = {'mean_max': 10, 'worst_max': 10, 'min_gain': 0}
    document = {'target_col': 'y', 'holdout_sha256': 'b' * 64, **base}
    recipe = referee.parse_recipe({**document, 'secondary_gates': pass_limits})
    fold = score_fold(task, labels, predictions, **options)
    scores = referee._aggregate(recipe, [fold, fold])

    assert referee._passes(recipe, scores)
    assert referee.parse_recipe(document).secondary_gates == {}
    for gate, limit in fail_limits.items():
        tightened = replace(recipe, secondary_gates={**pass_limits, gate: limit})
        assert not referee._passes(tightened, scores)
        assert not referee._secondary_results(tightened, scores)[gate]
    for invalid in ({'unsupported': 0}, {next(iter(pass_limits)): True}, {next(iter(pass_limits)): -0.1}):
        with pytest.raises(ValueError, match='secondary_gates'):
            referee.parse_recipe({**document, 'secondary_gates': invalid})


def test_quick_screen_scores_only_one_registered_search_fold(tmp_path, monkeypatch):
    from harness.model_lab import referee

    development, _, recipe = _temporal_data()
    locked = {**recipe['folds'].pop(), 'fold_id': 'locked-window'}
    recipe['confirmation_folds'] = [locked]
    recipe.update(target_col='y', holdout_sha256='c' * 64)
    candidate = tmp_path / 'candidate.py'
    candidate.write_text(dedent(LINEAR_CANDIDATE), encoding='utf-8')
    development = development.copy()
    development['x'] = development['x'].astype(object)
    development.loc[development['origin'] >= locked['validation_start'], 'x'] = 'private-feature'
    content = development.to_csv(index=False).encode()
    fits = []

    def one_fit(source, train, batches, target_col, context, *, timeout, verify_parity, execution_profile):
        assert not verify_parity
        assert execution_profile == "screen_fast"
        assert pd.api.types.is_integer_dtype(train['x'])
        assert train['origin'].max() <= pd.Timestamp('2025-01-07', tz='UTC')
        for frame, batch_context in batches:
            assert target_col not in frame
            assert frame['origin'].between('2025-01-08', '2025-01-10').all()
            assert batch_context['history_df']['origin'].max() < frame['origin'].min()
        fits.append(len(batches))
        return kitchen.KitchenBatchResult([7.0 * frame['x'].to_numpy() + 2 for frame, _ in batches], b'', 0)

    def forbidden(*args, **kwargs):
        pytest.fail('Quick screen reached Confirmation, full-fold validation or holdout.')

    monkeypatch.setattr(kitchen, 'run_candidate_batches', one_fit)
    monkeypatch.setattr(referee, 'make_confirmation_folds', forbidden)
    monkeypatch.setattr(referee, '_candidate_fold', forbidden)
    monkeypatch.setattr(referee, 'freeze_and_evaluate_holdout', forbidden)

    result = quick_screen_candidate(
        candidate, recipe, content, journal_dir=tmp_path, family_id='linear_regularized', include_prediction_errors=True,
    )
    assert fits == [3]
    assert result['fold_id'] == 'first'
    assert result['primary_metric'] == 'mae'
    assert result['primary_score'] == 0
    assert result['gain'] == result['baseline_score'] > 0
    assert result['elapsed_seconds'] >= 0
    assert result['error_diagnostics']['target_quantile_bias']
    assert result['prediction_errors'] == [0.0, 0.0, 0.0]
    parsed = referee.parse_recipe(recipe)
    assert referee.search_anchor_fold_ids(parsed) == ('first',)
    assert referee.summarize_anchor_screens(parsed, [result])['worst_fold'] == 'first'
    journal = json.loads((tmp_path / 'search_journal.jsonl').read_bytes())
    assert 'prediction_errors' not in journal
    assert journal['stage'] == 'quick_screen'
    assert journal['family_id'] == 'linear_regularized'
    with pytest.raises(ValueError, match='registered Search fold'):
        quick_screen_candidate(candidate, recipe, content, fold_id='locked-window')
    assert fits == [3]


def test_search_only_snapshot_confirms_exact_winner_once(tmp_path, monkeypatch):
    from harness.model_lab import referee

    development, _, recipe = _temporal_data()
    locked = {**recipe['folds'].pop(), 'fold_id': 'locked-window'}
    recipe['confirmation_folds'] = [locked]
    recipe['secondary_gates'] = {'rmse_max': 0.02}
    recipe['feature_subsets'] = {'ablation': ['origin']}
    recipe.update(target_col='y', holdout_sha256='d' * 64)
    candidate = tmp_path / 'candidate.py'
    candidate.write_text(dedent(LINEAR_CANDIDATE), encoding='utf-8')
    content = development.to_csv(index=False).encode()
    observed = []
    original_confirmation_builder = referee.make_confirmation_folds

    def observed_fold(source, frame, fold, parsed, features, baseline):
        observed.append(fold.fold_id)
        assert features == ('origin', 'x')
        if fold.fold_id != 'locked-window':
            assert frame['origin'].max() < pd.Timestamp(locked['validation_start'], tz='UTC')
        scores = referee._score(parsed, fold.evaluation, fold.evaluation['y'])
        scores['baseline_gain'] = referee._gain(parsed, baseline, scores)
        checks = [
            referee._check(fold.fold_id, name, 0)
            for name in ('repeatability_baseline', 'future_mutation',
                         'batch_and_other_row_mutation', 'training_boundary_mutation')
        ]
        return {'fold_id': fold.fold_id, 'metrics': scores}, checks, 0

    def forbidden(*args, **kwargs):
        pytest.fail('Search-only evaluation constructed a Confirmation fold.')

    monkeypatch.setattr(referee, '_candidate_fold', observed_fold)
    monkeypatch.setattr(referee, 'make_confirmation_folds', forbidden)
    search_dir = tmp_path / 'search'
    search = run_development(candidate, recipe, content, search_dir, evaluate_confirmation=False, shared_features_only=True)
    assert observed == ['first']
    assert search['search_qualified']
    assert search['secondary_gate_results'] == {'rmse_max': True}
    assert list(search['ablations']) == ['all_features']
    assert 'confirmation' not in search
    assert not (search_dir / 'model.joblib').exists()
    with pytest.raises(ValueError, match='qualified deploy_ml'):
        freeze_and_evaluate_holdout(search_dir, tmp_path / 'unused-holdout')

    monkeypatch.setattr(referee, 'make_confirmation_folds', original_confirmation_builder)
    monkeypatch.setattr(referee, '_freeze_state', lambda *args, **kwargs: ({'model.joblib': b'frozen'}, 0, {}))
    different_candidate = tmp_path / 'different.py'
    different_candidate.write_text(dedent(MEAN_CANDIDATE), encoding='utf-8')
    with pytest.raises(ValueError, match='exact Search candidate'):
        run_development(different_candidate, recipe, content, tmp_path / 'mismatch', search_run_dir=search_dir)

    confirmation_dir = tmp_path / 'confirmed'
    confirmed = run_development(candidate, recipe, content, confirmation_dir, search_run_dir=search_dir)
    assert observed == ['first', 'locked-window']
    assert confirmed['confirmation']['passed']
    assert confirmed['confirmation']['secondary_gate_results'] == {'rmse_max': True}
    assert confirmed['deployment_recommendation'] == 'deploy_ml'
    assert (confirmation_dir / 'model.joblib').read_bytes() == b'frozen'
    assert 'locked-window' not in json.dumps(build_referee_feedback(confirmation_dir, search_only=True))
    monkeypatch.setattr(referee, 'prepare_frame', forbidden)
    with pytest.raises(ValueError, match='already has a winner'):
        run_development(candidate, recipe, content, tmp_path / 'second-confirmation', search_run_dir=search_dir)
    assert observed == ['first', 'locked-window']


def test_static_search_csv_types_ignore_locked_predictors(tmp_path):
    from harness.model_lab import referee

    development, _, base = _multiclass_data()
    recipe = {
        **base, 'target_col': 'y', 'seed': 29, 'holdout_sha256': 'e' * 64, 'confirmation_fraction': 0.25,
    }
    locked, = referee.make_confirmation_folds(development, referee.parse_recipe(recipe))
    development = development.copy()
    development['x'] = development['x'].astype(object)
    development.loc[locked.evaluation.index, 'x'] = 'private-feature'
    content = development.to_csv(index=False).encode()
    _, search = referee.prepare_search_development(recipe, content)
    assert pd.api.types.is_float_dtype(search['x'])
    assert len(search) == len(locked.train)
    np.testing.assert_allclose(search['x'], locked.train['x'])


@pytest.mark.parametrize('task', ['regression', 'ranking'])
def test_group_confirmation_reserves_entire_groups_without_reading_hidden_values(task):
    from harness.model_lab import referee

    development, _, recipe = _ranking_data()
    development = development.assign(query=development['query'].map(lambda value: f'g{value:02}'))
    recipe.update(task=task, target_col='y', holdout_sha256='f' * 64, confirmation_fraction=0.25, n_splits=3)
    if task == 'regression':
        recipe['gate'] = {'mean_max': 0.2, 'worst_max': 0.5, 'min_gain': 0.1}
    parsed = referee.parse_recipe(recipe)
    locked, = referee.make_confirmation_folds(development, parsed)
    development = development.astype({'x': object, 'y': object})
    development.loc[locked.evaluation.index, ['x', 'y']] = 'sealed'
    parsed, search = referee.prepare_search_development(recipe, development.to_csv(index=False).encode())
    assert set(search['query']) == set(locked.train['query'])
    assert set(search['query']).isdisjoint(locked.evaluation['query'])
    pd.testing.assert_series_equal(search['y'], locked.train['y'].reset_index(drop=True))
    assert len(referee.make_folds(search, parsed)) == 3
    assert referee.search_anchor_fold_ids(parsed) == ('fold-1', 'fold-3')


def test_temporal_simple_rule_is_comparable_on_search_and_frozen_holdout(tmp_path, monkeypatch):
    from harness.model_lab import referee

    dates = pd.date_range('2025-01-01', periods=18)
    frame = pd.DataFrame({'origin': dates, 'target_on': dates, 'y': np.arange(len(dates)) % 2})
    development, held = frame.iloc[:14], frame.iloc[14:]
    recipe = {
        'task': 'regression', 'split_mode': 'chronological', 'origin_col': 'origin', 'target_on_col': 'target_on',
        'holdout_start': '2025-01-15', 'history_policy': 'rolling_observed',
        'folds': [
            {'train_end': '2025-01-06', 'validation_start': '2025-01-07', 'validation_end': '2025-01-09'},
            {'train_end': '2025-01-10', 'validation_start': '2025-01-11', 'validation_end': '2025-01-14'},
        ],
        'temporal_rule_baselines': {'two_day': {'operation': 'lag', 'periods': 2}},
        'gate': {'mean_max': 0.1, 'worst_max': 0.1, 'min_gain': 0.05},
    }

    def weak_fold(source, full, fold, parsed, features, baseline):
        scores = referee._score(parsed, fold.evaluation, np.repeat(0.5, len(fold.evaluation)))
        return {'fold_id': fold.fold_id, 'metrics': scores}, [referee._check(fold.fold_id, 'stub', 0)], 0

    monkeypatch.setattr(referee, '_candidate_fold', weak_fold)
    report, run_dir, holdout = _run_case(tmp_path, development, held, MEAN_CANDIDATE, recipe)
    assert report['strongest_baseline'] == report['deployed_rule'] == 'temporal:two_day'
    assert report['baselines']['temporal:two_day']['mae'] == 0
    assert report['deployment_recommendation'] == 'deploy_rule'
    official = freeze_and_evaluate_holdout(run_dir, holdout, approve_rule=True)
    assert official['strongest_baseline'] == report['strongest_baseline']
    assert official['metrics']['mae'] == official['strongest_baseline_result']['metrics']['mae'] == 0


def test_static_confirmation_fraction_validation():
    from harness.model_lab._referee_data import make_confirmation_folds, make_folds, parse_recipe

    development, _, recipe = _multiclass_data()
    document = {'target_col': 'y', 'holdout_sha256': 'a' * 64, **recipe}
    for invalid in (None, False, 0, 1, -0.1, 1.1, float('nan'), '0.2'):
        with pytest.raises(ValueError, match='confirmation_fraction'):
            parse_recipe({**document, 'confirmation_fraction': invalid})
    with pytest.raises(ValueError, match='confirmation_fraction.*stratified_kfold'):
        parse_recipe({**document, 'split_mode': 'chronological', 'confirmation_fraction': 0.2})
    too_small = parse_recipe({**document, 'confirmation_fraction': 0.01})
    with pytest.raises(ValueError, match='cannot produce a stratified confirmation split'):
        make_confirmation_folds(development, too_small)
    too_large = parse_recipe({**document, 'confirmation_fraction': 0.5, 'n_splits': 13})
    fold, = make_confirmation_folds(development, too_large)
    with pytest.raises(ValueError, match='n_splits search rows'):
        make_folds(fold.train, too_large)


def test_training_boundary_mutation_accepts_grid_search_timing_variation(tmp_path):
    frame = pd.DataFrame({'group_id': np.repeat(range(4), 4), 'x': range(16), 'y': np.arange(16) * 3})
    recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2, 'group_col': 'group_id',
        'gate': {'mean_max': 1, 'worst_max': 1, 'min_gain': 0},
    }
    source = """
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import make_pipeline

        def fit(train_df, target_col, context):
            model = make_pipeline(GridSearchCV(Ridge(), {'alpha': [.01, .1]}, cv=2))
            return {'model': (model.fit(train_df[['x']], train_df[target_col]),)}

        def predict(eval_df, model_state, context):
            return model_state['model'][0].predict(eval_df[['x']])
    """
    report, _, _ = _run_case(tmp_path, frame, frame.assign(group_id=100), source, recipe)
    checks = [check for check in report['leakage_checks']['checks']
              if check['check'] == 'training_boundary_mutation']
    assert report['status'] == 'QUALIFIED'
    assert len(checks) == 2
    assert all(check['passed'] and check['model_state_equal'] for check in checks)
    assert all(not check['model_bytes_equal'] and check['prediction_max_error'] == 0.0 for check in checks)


def test_training_boundary_mutation_rejects_validation_label_dependence(tmp_path):
    development, held, recipe = _temporal_data()
    candidate = """
        import numpy as np

        def fit(train_df, target_col, context):
            return float(train_df[target_col].mean())

        def predict(eval_df, model_state, context):
            history = context['history_df']
            return np.full(len(eval_df), model_state + history[context['target_col']].mean())
    """
    report, _, _ = _run_case(tmp_path, development, held, candidate, recipe)
    checks = [
        check for check in report['leakage_checks']['checks']
        if check['check'] == 'training_boundary_mutation'
    ]
    assert len(checks) == len(recipe['folds'])
    assert any(not check['passed'] and check['max_diff'] > TOLERANCE for check in checks)
    assert report['status'] == 'DISQUALIFIED_LEAKAGE'
    assert report['deployment_recommendation'] == 'hold_needs_data_or_enrichment'


def test_training_boundary_mutation_requires_same_semantic_state_even_if_predictions_match(tmp_path):
    frame = pd.DataFrame({'group_id': np.repeat(range(4), 3), 'x': range(12), 'y': range(12)})
    recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2, 'group_col': 'group_id',
        'gate': {'mean_max': 1, 'worst_max': 1, 'min_gain': 0},
    }
    candidate = """
        import numpy as np

        def fit(train_df, target_col, context):
            return {'mean_fit_time': np.random.default_rng().random()}

        def predict(eval_df, model_state, context):
            return eval_df['x'].to_numpy()
    """
    report, _, _ = _run_case(tmp_path, frame, frame.assign(group_id=100), candidate, recipe)
    checks = [check for check in report['leakage_checks']['checks']
              if check['check'] == 'training_boundary_mutation']
    assert report['status'] == 'DISQUALIFIED_LEAKAGE'
    assert len(checks) == 2
    assert all(not check['passed'] and not check['model_state_equal'] for check in checks)
    assert all(check['prediction_max_error'] == 0.0 for check in checks)


def test_same_input_repeatability_requires_an_independent_fit(tmp_path):
    frame = pd.DataFrame({'group_id': np.repeat(range(4), 3), 'x': range(12), 'y': range(12)})
    recipe = {
        'task': 'regression', 'split_mode': 'group_kfold', 'n_splits': 2, 'group_col': 'group_id',
        'gate': {'mean_max': 30, 'worst_max': 30, 'min_gain': 0},
    }
    candidate = """
        import numpy as np

        def fit(train_df, target_col, context):
            return np.random.default_rng().random()

        def predict(eval_df, model_state, context):
            return np.full(len(eval_df), model_state)
    """
    report, _, _ = _run_case(tmp_path, frame, frame.assign(group_id=100), candidate, recipe)
    assert report['status'] == 'DISQUALIFIED_LEAKAGE'
    assert any(
        check['check'] == 'repeatability_baseline' and check['max_diff'] > TOLERANCE
        for check in report['leakage_checks']['checks']
    )


def test_ranking_peer_mutation_preserves_complete_candidate_lists():
    from types import SimpleNamespace

    from harness.model_lab._referee_data import batch_mutation_probes

    frame = pd.DataFrame({'query': [1, 2, 2, 3, 3, 3], 'x': range(6)})
    recipe = SimpleNamespace(task='ranking', origin_col=None, group_col='query')
    groups = {tuple(values) for _, values in frame.groupby('query')['x']}
    probes = list(batch_mutation_probes(frame, recipe, np.random.default_rng(29)))
    assert sum(name == 'other_row_mutation' for name, *_ in probes) == 2
    for name, edited, actual, anchor in probes:
        assert edited.iloc[actual]['x'].tolist() == frame.iloc[anchor]['x'].tolist()
        if name == 'other_row_mutation':
            assert all(tuple(values) in groups for _, values in edited.groupby('query')['x'])


@pytest.mark.parametrize('rolling', [False, True])
def test_temporal_convex_blend_uses_three_causal_oof_blocks_and_mae(rolling, monkeypatch):
    from harness.model_lab import referee
    from harness.model_lab._referee_data import candidate_batches, parse_recipe
    from harness.model_lab.components import ensembles

    dates = pd.date_range('2025-06-01', periods=27, tz='UTC')
    frame = pd.DataFrame({
        'origin': dates, 'target_on': dates + pd.Timedelta(days=1),
        'available_on': dates, 'published_on': dates, 'x': 1.0, 'y': 0.0,
    })
    frame.loc[10, 'available_on'] = dates[12]
    frame.loc[10, 'published_on'] = dates[14]
    frame.loc[23, 'y'] = 100.0
    recipe = parse_recipe({
        'task': 'regression', 'target_col': 'y', 'feature_cols': ['x'],
        'split_mode': 'chronological', 'origin_col': 'origin', 'target_on_col': 'target_on',
        'available_on_col': 'available_on', 'feature_available_on': {'x': 'published_on'},
        'holdout_start': '2025-07-01', 'holdout_sha256': 'a' * 64, 'history_max_origins': 6,
        'folds': [{'train_end': '2025-06-24', 'validation_start': '2025-06-26',
                   'validation_end': '2025-06-27'}],
        'gate': {'mean_max': 20, 'worst_max': 20, 'min_gain': 0},
        **({'history_policy': 'rolling_observed'} if rolling else {}),
    })
    train, context = referee._candidate_fit_inputs(frame.iloc[:24], recipe, ('x',), dates[25])
    batches, _ = candidate_batches(frame.iloc[25:], frame.iloc[:24], recipe, ('x',))

    source = dedent(f"""
        from sklearn.dummy import DummyRegressor
        from harness.model_lab.components import ConvexBlendEnsemble

        def constant_estimator(estimator_id, *, task, objective, seed, params):
            return DummyRegressor(strategy='constant', constant=params['constant'])

        def ensemble():
            return ConvexBlendEnsemble(
                'regression', [{{'feature_cols': ['x'], 'estimator_id': 'linear_regularized',
                                'estimator_factory': constant_estimator, 'params': {{'constant': value}}}}
                               for value in (0.0, 10.0)],
                split_options={{'origin_col': 'origin', 'target_on_col': 'target_on',
                               'available_on_col': 'available_on', 'n_inner_folds': 3}},
                selection_metric='mae',
            )

        def fit(train_df, target_col, context):
            if {rolling}:
                cutoff = context['history_cutoff']
                assert train_df['origin'].lt(cutoff).all()
                assert train_df['available_on'].lt(cutoff).all()
                assert train_df['target_on'].lt(cutoff).all()
                assert context['history_df']['target_on'].lt(cutoff).all()
            else:
                assert context['history_df'] is None
                assert 'history_cutoff' not in context
            assert train_df['x'].dropna().eq(1.0).all()
            state = ensemble().fit(train_df, target_col, dict(context, classes=None))
            state['last_target_on'] = train_df['target_on'].max().isoformat()
            train_df['x'] = -1.0  # Candidate mutation must not escape the fit boundary.
            return state

        def predict(eval_df, model_state, context):
            assert list(eval_df) == ['x', 'origin']
            origin = eval_df['origin'].min()
            assert model_state['last_target_on'] < origin.isoformat()
            history = context['history_df']
            assert len(history) <= 6 and history['target_on'].lt(origin).all()
            assert eval_df['x'].dropna().eq(1.0).all()
            prediction = ensemble().predict(eval_df, model_state, context)
            eval_df['x'] = -1.0  # Every replay must receive an independent input frame.
            return prediction
    """)

    # Observe the actual component fits: three expanding OOF blocks, then a full refit.
    # Components divide origins into four blocks; the retired source generator used
    # the latter half only. Both must purge immature outcomes and publications.
    fits = []
    original_fit = ensembles.ModularPipeline.fit

    def observe_fit(model, inner_train, target_col, inner_context):
        fits.append((inner_train.copy(deep=True), inner_context['history_df']))
        assert inner_train['x'].dropna().eq(1.0).all()
        return original_fit(model, inner_train, target_col, inner_context)

    namespace = {}
    exec(source, namespace)
    with monkeypatch.context() as patch:
        patch.setattr(ensembles.ModularPipeline, 'fit', observe_fit)
        state = namespace['fit'](train.copy(deep=True), 'y', context)
    assert state['blend_weights'] == [1.0, 0.0]
    assert len(fits) == 8  # two members, each with three OOF fits and one final fit
    for member in (fits[:3], fits[3:6]):
        for (inner_train, history), cutoff in zip(member, dates[[6, 12, 18]], strict=True):
            assert inner_train['origin'].lt(cutoff).all()
            assert inner_train['target_on'].lt(cutoff).all()
            assert inner_train['available_on'].lt(cutoff).all()
            assert frame.loc[frame['origin'].isin(inner_train['origin']), 'published_on'].lt(cutoff).all()
            # The estimator's rows are purged at the inner cutoff. Authorized
            # rolling data stays available for per-origin replay.
            expected_history = context['history_df'] if rolling else inner_train
            pd.testing.assert_frame_equal(expected_history, history)
    for final_train, _ in fits[6:]:
        pd.testing.assert_frame_equal(final_train, train)

    fitted = kitchen.run_candidate_batches(source, train, batches, 'y', context)
    repeated = kitchen.run_candidate_batches(source, train, batches, 'y', context)
    # The lone large outlier favors a nonzero second weight under squared loss; MAE selects zero.
    assert fitted.blend_weights == repeated.blend_weights == (1.0, 0.0)
    assert fitted.parity_max_error == repeated.parity_max_error == 0.0
    assert all(prediction.tolist() == [0.0] for prediction in fitted.predictions)
    assert train['x'].dropna().eq(1.0).all()
    assert all(evaluation['x'].dropna().eq(1.0).all() for evaluation, _ in batches)


def test_duckdb_asof_view_uses_latest_publication_and_preserves_base_rows(tmp_path):
    pytest.importorskip('duckdb')
    from harness.model_lab.data_access import AsOfSource, build_asof_view

    base, external, announcements = (tmp_path / name for name in ('ledger.csv', 'external.csv', 'announcements.csv'))
    base.write_text(
        'entity,origin,internal\na,2025-01-05,10\nb,2025-01-03,11\n'
        'a,2025-01-01,12\na,2025-01-04,13\n', encoding='utf-8',
    )
    external.write_text(
        'entity,available_on,value\na,2025-01-06,999\na,2025-01-02,20\na,2025-01-05,30\n'
        'a,2025-01-05T00:00:00.000000001Z,888\nb,2025-01-04,99\n', encoding='utf-8',
    )
    announcements.write_text('published,note\n2025-01-03,public\n2025-01-06,future\n', encoding='utf-8')
    view = build_asof_view(base, [
        AsOfSource('external', external, left_on=('entity',), right_on=('entity',), columns=('value',)),
        AsOfSource('announcements', announcements, columns=('note',), available_on_col='published'),
    ])

    assert view.frame['internal'].tolist() == [10, 11, 12, 13]
    assert view.frame['external__value'].dropna().tolist() == [30, 20]
    assert view.frame['external__value'].isna().tolist() == [False, True, True, False]
    assert view.frame['external__available_on'].dropna().tolist() == ['2025-01-05', '2025-01-02']
    assert view.frame['announcements__note'].dropna().tolist() == ['public', 'public', 'public']
    assert view.source_hashes == {
        'base': _digest(base), 'external': _digest(external), 'announcements': _digest(announcements),
    }
    assert view.join_lineage[0]['availability_condition'] == 'external.available_on <= base.origin'
    assert [join['matched_rows'] for join in view.join_lineage] == [2, 3]
