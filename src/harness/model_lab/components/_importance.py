"""Bounded fitted-estimator importance with original column names."""

from collections import defaultdict
from sys import float_info

import numpy as np
from sklearn.preprocessing import OneHotEncoder


_MAX_FEATURES = 256
_METHODS = {"native_feature_importance", "native_absolute_coefficient"}


def _transformed_columns(state):
    prep = state['preprocessor']
    numeric, categorical = prep['numeric'], prep['categorical']
    names = [*numeric['columns'], *categorical['columns']]
    if len(names) != len(set(names)) or not set(names) <= set(state['feature_columns']):
        return ()
    columns = list(numeric['columns'])
    if numeric['indicators']:
        columns.extend(numeric['columns'])
    if categorical['encoding'] in {'frequency', 'ordinal'} or not categorical['columns']:
        return [*columns, *categorical['columns']]
    encoder = categorical['encoder']
    if categorical['encoding'] != 'onehot' or type(encoder) is not OneHotEncoder or encoder.drop is not None:
        return ()
    infrequent = getattr(encoder, 'infrequent_categories_', [None] * len(categorical['columns']))
    for name, categories, merged in zip(categorical['columns'], encoder.categories_, infrequent, strict=True):
        width = len(categories) - max(0, len(merged) - 1) if merged is not None else len(categories)
        columns.extend([name] * width)
    return columns


def native_feature_importance(state, approved_columns):
    """Extract optional telemetry only from a recognized estimator and known layout."""
    if type(state) is not dict:
        return None
    try:
        estimator = state['estimator']
        module = type(estimator).__module__
        if not (module.split('.')[0] in {'sklearn', 'catboost', 'lightgbm', 'xgboost'}
                or module == 'harness.model_lab.components.estimators'):
            return None
        columns = _transformed_columns(state)
        if not columns:
            return None
        raw = getattr(estimator, 'feature_importances_', None)
        method = 'native_feature_importance'
        if raw is None:
            raw = getattr(estimator, 'coef_', None)
            method = 'native_absolute_coefficient'
        if raw is None:
            return None
        values = np.asarray(raw, dtype=float)
        with np.errstate(over='ignore', invalid='ignore'):
            if method == 'native_absolute_coefficient':
                values = np.abs(values)
                if values.ndim == 2 and values.shape[0] > 0:
                    values = values.mean(axis=0)
            if values.shape != (len(columns),) or not np.isfinite(values).all() or (values < 0).any():
                return None
            aggregate = defaultdict(float)
            approved = set(approved_columns)
            for feature, value in zip(columns, values, strict=True):
                if feature in approved:
                    aggregate[feature] += float(value)
        return sanitize_native_importance({
            'method': method, 'status': 'scored', 'transformed_feature_count': len(columns),
            'features': [{'feature': feature, 'importance': importance} for feature, importance in aggregate.items()],
        }, approved_columns)
    except Exception:
        # Optional diagnostics cannot replace a successful fitted result with an error.
        return None


def sanitize_native_importance(raw, approved_columns):
    """Host projection of worker telemetry onto registered feature names."""
    if type(raw) is not dict or type(raw.get('method')) is not str or raw['method'] not in _METHODS:
        return None
    if raw.get('status') != 'scored':
        return None
    features = raw.get('features')
    count = raw.get('transformed_feature_count')
    if (type(features) is not list or not 1 <= len(features) <= _MAX_FEATURES
            or type(count) is not int or not len(features) <= count <= 2**31):
        return None
    approved = set(approved_columns)
    results = {}
    for item in features:
        if type(item) is not dict:
            return None
        feature, value = item.get('feature'), item.get('importance')
        if (type(feature) is not str or feature not in approved or feature in results
                or type(value) not in {float, int} or not 0 <= value <= float_info.max):
            return None
        results[feature] = float(value)
    return {'method': raw['method'], 'status': 'scored', 'transformed_feature_count': count,
            'features': [{'feature': name, 'importance': value}
                         for name, value in sorted(results.items(), key=lambda item: (-item[1], item[0]))]}
