"""Supported training losses; unsupported combinations fail before model fitting."""

import math


ESTIMATOR_IDS = ('linear_regularized', 'hist_gbdt', 'lightgbm', 'catboost', 'xgboost')
OBJECTIVES = {
    'regression': {
        'linear_regularized': ('mse', 'mae', 'huber', 'quantile'),
        'hist_gbdt': ('mse', 'mae', 'quantile'),
        'lightgbm': ('mse', 'mae', 'huber', 'quantile'),
        'catboost': ('mse', 'mae', 'huber', 'quantile'),
        'xgboost': ('mse', 'mae', 'huber', 'quantile'),
    },
    'binary': {name: ('logloss',) for name in ESTIMATOR_IDS},
    'multiclass': {name: ('logloss',) for name in ESTIMATOR_IDS},
    'ranking': {'lightgbm': ('ranking',), 'catboost': ('ranking',), 'xgboost': ('ranking',)},
}
# Brier is a validation score, not a native training loss in these factories.
DEFAULT_OBJECTIVES = {'regression': 'mse', 'binary': 'logloss', 'multiclass': 'logloss', 'ranking': 'ranking'}
POSTPROCESSORS = ('none', 'residual_mean', 'residual_median', 'cost_quantile', 'clip_bounds',
                  'binary_threshold', 'linear_affine', 'sigmoid', 'isotonic')


def validate_objective(task, estimator_id, objective_id, **params):
    objective_id = objective_id or DEFAULT_OBJECTIVES.get(task)
    if objective_id not in OBJECTIVES.get(task, {}).get(estimator_id, ()):
        raise ValueError(f'Unsupported objective combination: task={task}, estimator={estimator_id}, objective={objective_id}.')
    if objective_id == 'quantile':
        quantile = params.get('quantile', 0.5)
        if not isinstance(quantile, (int, float)) or not 0 < quantile < 1:
            raise ValueError('quantile must be between 0 and 1.')
    if objective_id == 'huber':
        if estimator_id == 'lightgbm':
            if 'delta' in params:
                raise ValueError('LightGBM Huber uses huber_alpha (a residual quantile), not delta.')
            alpha = params.get('huber_alpha', 0.9)
            if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
                raise ValueError('huber_alpha must be between 0 and 1.')
        delta = params.get('delta', 1.35)
        if not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta <= 0:
            raise ValueError('Huber delta must be positive and finite.')
        if estimator_id == 'linear_regularized' and delta < 1:
            raise ValueError('Linear Huber delta must be >= 1.')
    return objective_id


def validate_combination(task, estimator_id, objective_id=None, postprocessor_id=None, *, custom_estimator=False):
    if task not in DEFAULT_OBJECTIVES:
        raise ValueError('Unsupported task.')
    if not custom_estimator:
        validate_objective(task, estimator_id, objective_id)
    mode = postprocessor_id or 'none'
    if mode not in POSTPROCESSORS:
        raise ValueError(f'Unsupported postprocessor: {mode}.')
    allowed = {'regression': set(POSTPROCESSORS) - {'binary_threshold', 'sigmoid', 'isotonic'},
               'binary': {'none', 'binary_threshold', 'clip_bounds', 'sigmoid', 'isotonic'},
               'multiclass': {'none'}, 'ranking': {'none', 'clip_bounds'}}
    if mode not in allowed[task]:
        raise ValueError(f'Unsupported postprocessor {mode} for {task}.')
