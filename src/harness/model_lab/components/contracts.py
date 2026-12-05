"""Metadata and portable-state contracts for the model component library."""

from dataclasses import dataclass
from types import BuiltinFunctionType, FunctionType, MethodType

import numpy as np
from sklearn.base import BaseEstimator


def _training_diagnostics(state):
    """Project optional telemetry without serializing arbitrary candidate values.

    Numeric vectors, free text and candidate-defined keys are not telemetry.
    Use a small static aggregate vocabulary; unknown diagnostics fail closed.
    This projection never mutates the artifact or invokes candidate methods.
    """
    import json
    import math

    if type(state) is not dict:
        return {}
    aggregate_keys = {'loss', 'train_loss', 'validation_loss', 'score', 'best_score',
                      'iterations', 'epochs', 'best_iteration', 'converged', 'feature_count',
                      'n_features', 'n_iter', 'epoch', 'duration_seconds', 'fit_seconds', 'sample_count'}
    parameter_keys = {'alpha', 'l1_ratio', 'C', 'max_iter', 'max_depth', 'max_leaf_nodes',
                      'learning_rate', 'n_estimators', 'iterations', 'depth', 'random_state',
                      'seed', 'min_samples_leaf', 'min_samples_split', 'subsample',
                      'colsample_bytree', 'reg_alpha', 'reg_lambda', 'num_leaves', 'quantile',
                      'delta', 'tol', 'fit_intercept', 'max_bins', 'l2_regularization',
                      'min_child_samples', 'min_child_weight', 'max_features', 'gamma', 'n_jobs'}
    remaining = 32  # Reserve the other entries for containers and list items.

    def scalars(value, keys):
        nonlocal remaining
        result = {}
        if type(value) is dict:
            for key in sorted(keys):
                item = value.get(key)
                try:
                    finite = type(item) in (int, float, bool) and math.isfinite(item)
                except OverflowError:
                    finite = False
                if remaining > 0 and finite:
                    result[key] = item
                    remaining -= 1
        return result

    result = {}
    params = scalars(state.get('best_params'), parameter_keys)
    if params:
        result['best_params'] = params
    columns = state.get('feature_columns')
    if type(columns) in (list, tuple):
        result['feature_count'] = len(columns)
        remaining = max(0, remaining - 1)
    elif type(state.get('feature_count')) is int and 0 <= state['feature_count'] <= 2**31:
        result['feature_count'] = state['feature_count']
        remaining = max(0, remaining - 1)
    tuning = state.get('tuning')
    trials = tuning.get('trials') if type(tuning) is dict else tuning
    if type(trials) is list:
        projected = []
        for trial in trials[:8]:
            if type(trial) is dict and remaining > 0:
                score = scalars(trial, {'score'})
                if score:
                    projected.append({'params': scalars(trial.get('params'), parameter_keys), **score})
        if projected:
            result['tuning'] = projected
    diagnostics = scalars(state.get('diagnostics'), aggregate_keys)
    raw_diagnostics = state.get('diagnostics')
    if type(raw_diagnostics) is dict and type(raw_diagnostics.get('learning_curve')) is list:
        curve = [scalars(item, aggregate_keys) for item in raw_diagnostics['learning_curve'][:4]]
        curve = [item for item in curve if item]
        if curve:
            diagnostics['learning_curve'] = curve
    if diagnostics:
        result['diagnostics'] = diagnostics
    return result if len(json.dumps(result, allow_nan=False).encode('utf-8')) <= 8192 else {}


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    version: str
    category: str
    supported_tasks: tuple[str, ...]
    summary: str
    parameter_schema: dict
    required_libraries: tuple[str, ...]
    source_sha256: str
    source_relpath: str


def validate_state(state):
    """Reject frames, custom objects, callables and cycles in artifact containers.

    Estimators are trusted library instances, not arbitrary duck-typed objects.
    Their own fitted internals are owned by the corresponding ML library.
    """
    active = set()

    def visit(value):
        if value is None or type(value) in (str, int, float, bool):
            return
        if isinstance(value, np.generic) and type(value).__module__.split('.')[0] == 'numpy':
            visit(value.item())
            return
        if isinstance(value, (type, FunctionType, BuiltinFunctionType, MethodType)):
            raise ValueError('Unsupported state value: raw callable or class.')
        if type(value).__module__.split('.')[0] in {
            'sklearn', 'lightgbm', 'xgboost', 'catboost', 'statsmodels', 'statsforecast',
            'mapie', 'category_encoders', 'scipy', 'optuna', 'torch',
        }:
            return
        if isinstance(value, BaseEstimator) and type(value).__module__ == 'harness.model_lab.components.estimators':
            return
        if type(value) in (dict, list, tuple) or (isinstance(value, np.ndarray) and type(value).__module__.split('.')[0] == 'numpy'):
            if id(value) in active:
                raise ValueError('State contains a cycle.')
            active.add(id(value))
            if isinstance(value, dict):
                for key, item in value.items():
                    if type(key) not in (str, int, float, bool):
                        raise ValueError('State dictionary keys must be basic values.')
                    visit(item)
            elif isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    for item in value.flat:
                        visit(item)
            else:
                for item in value:
                    visit(item)
            active.remove(id(value))
            return
        raise ValueError(f'Unsupported state value: {type(value).__name__}.')

    if type(state) is not dict:
        raise ValueError('State must be a plain dictionary.')
    visit(state)
    return state
