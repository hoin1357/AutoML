"""Calibration primitives. Fit only on held-out predictions inside training data."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def _finite(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Postprocessing values must be finite.')
    return values


def fit_postprocessor(y_true, y_pred, *, mode, quantile=None, lower=None, upper=None,
                      miss_cost=None, false_alarm_cost=None, ridge=1e-8):
    """Return numeric/dict state; caller must supply inner-validation predictions.

    This array-level function cannot infer provenance. ModularPipeline enforces
    the split; never pass training-fit, outer-validation or holdout predictions.
    cost_quantile adds the corresponding quantile of held-out residuals.
    binary_threshold minimizes empirical miss/false-alarm cost (ties: higher threshold).
    """
    if mode == 'none':
        return {'mode': mode}
    if mode == 'clip_bounds':
        if lower is None and upper is None:
            raise ValueError('clip_bounds requires at least one bound.')
        for bound in (lower, upper):
            if bound is not None:
                _finite(bound)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError('lower must not exceed upper.')
        return {'mode': mode, 'lower': None if lower is None else float(lower),
                'upper': None if upper is None else float(upper)}
    truth, prediction = _finite(y_true), _finite(y_pred)
    if truth.ndim != 1 or truth.shape != prediction.shape or not truth.size:
        raise ValueError('Calibration requires matching nonempty one-dimensional arrays.')
    if mode == 'linear_affine':
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError('ridge must be positive and finite.')
        centered = prediction - prediction.mean()
        slope = float(np.sum(centered * (truth - truth.mean())) / (np.sum(centered * centered) + ridge))
        return {'mode': mode, 'slope': slope, 'intercept': float(truth.mean() - slope * prediction.mean())}
    if mode in {'sigmoid', 'isotonic', 'temperature'}:
        if not np.isin(truth, [0, 1]).all() or np.any((prediction < 0) | (prediction > 1)):
            raise ValueError('Probability calibration requires 0/1 labels and probabilities.')
        if mode == 'temperature':
            if len(np.unique(truth)) < 2:
                raise ValueError('Temperature scaling requires both classes.')
            # Positive inverse temperature preserves ranking and fixes p=0.5.
            # Bound the scale for fully separated calibration samples.
            margin = (1 - 2 * truth) * _logits(prediction).ravel()
            result = minimize_scalar(lambda scale: np.logaddexp(0., margin * scale).mean(),
                                     method='bounded', bounds=(.01, 100.))
            if not result.success or not np.isfinite(result.x):
                raise ValueError('Temperature scaling failed to converge.')
            return {'mode': mode, 'slope': float(result.x), 'intercept': 0.}
        if len(np.unique(truth)) < 2:
            return {'mode': mode, 'constant': float(truth[0])}
        with threadpool_limits(limits=1):
            if mode == 'sigmoid':
                model = LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000)
                model.fit(_logits(prediction), truth)
                return {'mode': mode, 'slope': float(model.coef_[0, 0]), 'intercept': float(model.intercept_[0])}
            model = IsotonicRegression(out_of_bounds='clip').fit(prediction, truth)
        return {'mode': mode, 'x': model.X_thresholds_.copy(), 'y': model.y_thresholds_.copy()}
    if mode in {'residual_mean', 'residual_median', 'cost_quantile'}:
        residual = truth - prediction
        if mode == 'residual_mean':
            offset = np.mean(residual)
        elif mode == 'residual_median':
            offset = np.median(residual)
        else:
            if quantile is None:
                miss, false_alarm = _costs(miss_cost, false_alarm_cost)
                quantile = miss / (miss + false_alarm)
            if not 0 < quantile < 1:
                raise ValueError('quantile must be between 0 and 1.')
            offset = np.quantile(residual, quantile)
        return {'mode': mode, 'offset': float(_finite(offset))}
    if mode == 'binary_threshold':
        if not np.isin(truth, [0, 1]).all() or np.any((prediction < 0) | (prediction > 1)):
            raise ValueError('binary_threshold requires 0/1 labels and probabilities.')
        miss, false_alarm = _costs(miss_cost, false_alarm_cost)
        thresholds = np.r_[np.nextafter(float(prediction.max()), np.inf), np.unique(prediction)[::-1]]
        costs = [np.mean((truth == 1) & (prediction < t)) * miss +
                 np.mean((truth == 0) & (prediction >= t)) * false_alarm for t in thresholds]
        return {'mode': mode, 'threshold': float(thresholds[int(np.argmin(costs))])}
    raise ValueError(f'Unknown postprocessor: {mode}.')


def _costs(miss_cost, false_alarm_cost):
    costs = [1.0 if value is None else float(value) for value in (miss_cost, false_alarm_cost)]
    if not np.isfinite(costs).all() or min(costs) <= 0:
        raise ValueError('Costs must be positive finite numbers.')
    scale = max(costs)
    return costs[0] / scale, costs[1] / scale


def _logits(prediction):
    probability = np.clip(prediction, 1e-12, 1 - 1e-12)
    return (np.log(probability) - np.log1p(-probability)).reshape(-1, 1)


def apply_postprocessor(y_pred, state):
    prediction = _finite(y_pred)
    mode = state['mode']
    if mode == 'none':
        return prediction.copy()
    if mode == 'chain':
        for step in state['steps']:
            prediction = apply_postprocessor(prediction, step)
        return prediction
    if mode == 'linear_affine':
        return _finite(state['slope'] * prediction + state['intercept'])
    if mode in {'sigmoid', 'isotonic', 'temperature'}:
        if 'constant' in state:
            return np.full_like(prediction, state['constant'])
        if mode == 'isotonic':
            return np.clip(np.interp(prediction, state['x'], state['y']), 0, 1)
        logits = state['slope'] * _logits(prediction).ravel() + state['intercept']
        return np.exp(-np.logaddexp(0, -logits))
    if mode in {'residual_mean', 'residual_median', 'cost_quantile'}:
        return _finite(prediction + state['offset'])
    if mode == 'clip_bounds':
        return np.clip(prediction, state['lower'], state['upper'])
    if mode == 'binary_threshold':
        return (prediction >= state['threshold']).astype(float)
    raise ValueError(f'Unknown postprocessor: {mode}.')
