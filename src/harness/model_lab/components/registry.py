"""Host-only component catalog with actual module sources and reproducible hashes."""

from dataclasses import asdict
import hashlib
import inspect
from pathlib import Path

from . import contracts, ensembles, estimators, features, objectives, pipeline, postprocessing, preprocessing, targets, tuning
from .contracts import ComponentSpec
from .objectives import validate_combination


_TASKS = ('regression', 'binary', 'multiclass', 'ranking')
_MODULES = (contracts, features, preprocessing, targets, objectives, estimators, tuning, postprocessing, pipeline, ensembles)
# Required distributions for each component's implementation, including local
# dependencies. Optional estimator backends are selected by estimator_id.
_LIBRARIES = {
    'contracts': ('numpy', 'scikit-learn'), 'features': ('numpy', 'pandas'),
    'preprocessing': ('numpy', 'pandas', 'scipy', 'scikit-learn'),
    'targets': ('numpy',), 'objectives': ('numpy', 'pandas', 'scikit-learn'),
    'estimators': ('scikit-learn', 'threadpoolctl'),
    'tuning': ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl'),
    'postprocessing': ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl'),
    'pipeline': ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl'),
    'ensembles': ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl'),
}
_EXAMPLES = {
    'contracts': "validate_state({'weights': [1.0, 2.0]})",
    'features': "extract_calendar_features(frame, 'date')",
    'preprocessing': 'processor = TabularPreprocessor(scale=True)\nX = processor.fit_transform(train_features)',
    'targets': "apply_target_transform([1, 2, 3], 'log1p')",
    'objectives': "validate_objective('regression', 'hist_gbdt', 'mae')",
    'estimators': "make_standard_estimator('hist_gbdt', task='regression', seed=42)",
    'tuning': "inner_split(train_df, 'target', origin_col='origin', target_on_col='target_on')",
    'postprocessing': "state = fit_postprocessor(inner_y, inner_pred, mode='residual_median')\napply_postprocessor(pred, state)",
    'pipeline': "model = ModularPipeline('regression', ['x'])\nstate = model.fit(train_df, 'target', {})\npred = model.predict(eval_df, state, {})",
}

_CALLS = {
    'ComponentSpec': "ComponentSpec('example', '1.0.0', 'features', ('regression',), 'Example', {}, ('numpy',), '0' * 64, 'example.py')",
    'validate_state': "validate_state({'weights': [1.0, 2.0]})",
    'extract_calendar_features': "extract_calendar_features(frame, 'date')",
    'build_rolling_history_features': "build_rolling_history_features(frame, history_df, target_col='target', origin_col='origin', target_on_col='target_on', available_on_col='available_on')",
    'NumericPreprocessor': 'processor = NumericPreprocessor(scale=True)\nX = processor.fit_transform(train_numeric)',
    'CategoricalPreprocessor': "processor = CategoricalPreprocessor(encoding='frequency')\nX = processor.fit_transform(train_categories)",
    'TabularPreprocessor': _EXAMPLES['preprocessing'],
    'FoldSafeTargetEncoder': "encoder = FoldSafeTargetEncoder(smoothing=10.0)\nX = encoder.fit_transform(train_categories, y, prediction_at=origins, target_on=events, label_known_at=publications)\nX_eval = encoder.transform(eval_categories, prediction_at=eval_origins)",
    'fold_safe_target_encode': "X, state = fold_safe_target_encode(train_categories, y, n_splits=5)",
    'apply_target_transform': _EXAMPLES['targets'],
    'invert_target_transform': "invert_target_transform([0.0, 0.693147], 'log1p')",
    'validate_objective': _EXAMPLES['objectives'],
    'validate_combination': "validate_combination('regression', 'hist_gbdt', 'mae', 'residual_median')",
    'make_standard_estimator': _EXAMPLES['estimators'],
    'inner_split': _EXAMPLES['tuning'],
    'inner_splits': "folds = inner_splits(train_df, 'target', origin_col='origin', target_on_col='target_on', n_inner_folds=3)",
    'CandidateEnsemble': "def member():\n    return base_fit, base_predict\nmodel = CandidateEnsemble('binary', [member], calibration='sigmoid')\nstate = model.fit(frame, 'target', context)\npred = model.predict(eval_df, state, context)",
    'ConvexBlendEnsemble': "specs = [{'feature_cols': ['x'], 'estimator_id': 'linear_regularized', 'params': {'alpha': alpha}} for alpha in [0.01, 1., 10., 100.]]\nmodel = ConvexBlendEnsemble('regression', specs, split_options={'n_inner_folds': 3})\nstate = model.fit(train_df, 'target')\npred = model.predict(eval_df, state)",
    'TwoStageResidualPipeline': "model = TwoStageResidualPipeline(['x'], {'estimator_id': 'linear_regularized'}, {'estimator_id': 'hist_gbdt'}, split_options={'n_inner_folds': 3})\nstate = model.fit(train_df, 'target')\npred = model.predict(eval_df, state)",
    'tune_estimator': "tune_estimator(train_features, y, estimator_id='hist_gbdt', candidates=[{'max_leaf_nodes': 15}, {'max_leaf_nodes': 31}], split=(inner_train, inner_valid))",
    'tune_with_optuna': "result = tune_with_optuna(train_features, y, estimator_id='hist_gbdt', search_space={'max_leaf_nodes': {'type': 'int', 'low': 15, 'high': 31}}, n_trials=trial_budget, split=(inner_train, inner_valid))",
    'fit_estimator': "fit_estimator(estimator, X_train, y_train, task='regression')",
    'predict_estimator': "predict_estimator(estimator, X_eval, task='regression')",
    'fit_postprocessor': "fit_postprocessor(inner_y, inner_pred, mode='residual_median')",
    'apply_postprocessor': "apply_postprocessor(pred, {'mode': 'residual_median', 'offset': 2.0})",
    'ModularPipeline': _EXAMPLES['pipeline'],
    'fit_modular_pipeline': "fit_modular_pipeline(train_df, 'target', {}, task='regression', feature_cols=['x'])",
    'predict_modular_pipeline': 'predict_modular_pipeline(eval_df, state, {})',
}


def _entries():
    from ..runtime.common import COMPONENT_EXPORTS
    for module in _MODULES:
        category = module.__name__.rsplit('.', 1)[-1]
        for name, item in vars(module).items():
            if name.startswith('_') or not (inspect.isfunction(item) or inspect.isclass(item)):
                continue
            if item.__module__ != module.__name__:
                continue
            if name not in COMPONENT_EXPORTS[category]:
                raise ValueError('Public catalog component must be exported in the sandbox.')
            yield name, module, item, category


def _lookup(component_id):
    for name, module, item, category in _entries():
        if name == component_id:
            return module, item, category
    raise ValueError(f'Unknown component: {component_id}.')


def get_component(component_id):
    module, item, category = _lookup(component_id)
    path = Path(module.__file__)
    parameters = {}
    required = []
    for name, parameter in inspect.signature(item).parameters.items():
        entry = {'kind': parameter.kind.name.lower()}
        if parameter.default is inspect.Parameter.empty:
            if parameter.kind not in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
                required.append(name)
        else:
            entry['default'] = parameter.default
        parameters[name] = entry
    return ComponentSpec(
        component_id=component_id, version='1.0.0', category=category,
        supported_tasks=(('regression',) if category == 'targets' or component_id == 'TwoStageResidualPipeline'
                         else ('regression', 'binary') if component_id == 'CandidateEnsemble' else _TASKS),
        summary=(inspect.getdoc(item) or module.__doc__).split('\n')[0],
        parameter_schema={'type': 'object', 'properties': parameters, 'required': required},
        required_libraries=(*_LIBRARIES[category], 'optuna') if component_id == 'tune_with_optuna' else _LIBRARIES[category],
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_relpath=f'src/harness/model_lab/components/{path.name}',
    )


def list_components(category=None, task=None):
    result = [get_component(name) for name, *_ in _entries()]
    return [asdict(spec) for spec in result if (category is None or spec.category == category)
            and (task is None or task in spec.supported_tasks)]


def inspect_component(component_id):
    """Return complete module source (including imports/helpers) and exact byte hash.

    source_sha256 hashes UTF-8 source_code bytes, not an extracted function snippet.
    component_source provides a convenient smaller excerpt for inspection.
    """
    module, item, category = _lookup(component_id)
    source = Path(module.__file__).read_bytes().decode('utf-8')
    return {**asdict(get_component(component_id)), 'source_code': source,
            'component_source': inspect.getsource(item),
            'example': f'from harness.model_lab.components.{category} import {component_id}\n' + _CALLS[component_id]}
