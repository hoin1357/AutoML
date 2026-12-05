"""Training-internal splits and explicit candidate-list tuning."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, mean_pinball_loss, mean_squared_error, ndcg_score
from sklearn.model_selection import GroupKFold, train_test_split
from threadpoolctl import threadpool_limits

from .estimators import make_standard_estimator
from .preprocessing import TabularPreprocessor


def inner_split(frame, target_col=None, *, task='regression', origin_col=None,
                target_on_col=None, available_on_col=None, group_col=None,
                seed=42, validation_fraction=0.25, n_splits=4):
    """Return positional train/validation indices; never split an origin or group.

    Time splits purge labels/events/publications not mature before the validation
    cutoff. Static classification is stratified. Impossible splits fail explicitly.
    """
    if len(frame) < 3 or not 0 < validation_fraction < 1:
        raise ValueError('Inner validation requires >= 3 rows and a fraction between 0 and 1.')
    classification = task in {'binary', 'multiclass'}
    if origin_col:
        origins = pd.to_datetime(frame[origin_col], utc=True, errors='raise')
        if origins.isna().any():
            raise ValueError('Origin dates must not be missing.')
        dates = origins.drop_duplicates().sort_values()
        if len(dates) < 2:
            raise ValueError('Time validation requires at least two origins.')
        cutoff = dates.iloc[min(len(dates) - 1, max(1, int(len(dates) * (1 - validation_fraction))))]
        mask = origins.lt(cutoff)
        for clock in (target_on_col, available_on_col):
            if clock:
                mask &= pd.to_datetime(frame[clock], utc=True, errors='raise').lt(cutoff)
        train, valid = np.flatnonzero(mask), np.flatnonzero(origins.ge(cutoff))
    elif group_col:
        count = min(n_splits, frame[group_col].nunique(dropna=False))
        if count < 2:
            raise ValueError('Group validation requires at least two groups.')
        groups = pd.factorize(frame[group_col], use_na_sentinel=False)[0]
        folds = GroupKFold(count).split(frame, groups=groups)
        if classification:
            classes = set(frame[target_col])
            eligible = [fold for fold in folds if set(frame.iloc[fold[0]][target_col]) == classes]
            if not eligible:
                raise ValueError('No group split retains all training classes.')
            train, valid = eligible[0]
        else:
            train, valid = next(folds)
    else:
        labels = frame[target_col] if classification else None
        train, valid = train_test_split(np.arange(len(frame)), test_size=validation_fraction,
                                        random_state=seed, stratify=labels)
    if len(train) < 2 or not len(valid):
        raise ValueError('No usable training-internal split after maturity filtering.')
    if classification and set(frame.iloc[train][target_col]) != set(frame[target_col]):
        raise ValueError('Inner training must retain every class.')
    return np.sort(train), np.sort(valid)


def fit_estimator(estimator, features, y, *, task, groups=None):
    """Fit using one numerical thread; ranking queries remain contiguous."""
    with threadpool_limits(limits=1):
        if task != 'ranking':
            estimator.fit(features, y)
        else:
            if groups is None:
                raise ValueError('Ranking requires query groups.')
            codes = pd.factorize(groups, use_na_sentinel=False)[0]
            order = np.argsort(codes, kind='stable')
            codes = codes[order]
            name = type(estimator).__module__.split('.')[0]
            options = {'group_id': codes} if name == 'catboost' else {'qid': codes} if name == 'xgboost' else {
                'group': np.unique(codes, return_counts=True)[1]}
            estimator.fit(features[order], np.asarray(y)[order], **options)
    if type(estimator).__module__.startswith('catboost.') and hasattr(estimator, 'get_metadata'):
        meta = estimator.get_metadata()
        if 'model_guid' in meta:
            meta['model_guid'] = 'deterministic'
        if 'train_finish_time' in meta:
            meta['train_finish_time'] = '1970-01-01T00:00:00Z'
    return estimator


def predict_estimator(estimator, features, *, task, classes=None):
    with threadpool_limits(limits=1):
        options = {'thread_count': 1} if type(estimator).__module__.split('.')[0] == 'catboost' else {}
        if task in {'binary', 'multiclass'}:
            prediction = np.asarray(estimator.predict_proba(features, **options), dtype=float)
            if classes is not None:
                order = pd.Index(classes).get_indexer(estimator.classes_)
                if (order < 0).any():
                    raise ValueError('Estimator classes differ from requested classes.')
                aligned = np.zeros((len(prediction), len(classes)), dtype=float)
                aligned[:, order] = prediction
                prediction = aligned
            return prediction[:, 1] if task == 'binary' else prediction
        return np.asarray(estimator.predict(features, **options), dtype=float).reshape(-1)


def tune_estimator(frame, y, *, estimator_id='hist_gbdt', task='regression', objective=None,
                   candidates=None, split=None, seed=42, preprocessing=None, groups=None,
                   estimator_factory=None, classes=None):
    """Evaluate explicit parameter dictionaries on an internal split of raw features.

    Preprocessing is fitted on inner training only. Returns best_params and held-out
    predictions/positions for calibration; does not inspect any external evaluation.
    Lower score wins: the requested regression loss, logloss, or negative query NDCG.
    Custom factory signature matches make_standard_estimator.
    """
    candidates = [{}] if candidates is None else list(candidates)
    if not candidates:
        raise ValueError('At least one tuning candidate is required.')
    y = np.asarray(y)
    if len(y) != len(frame):
        raise ValueError('Targets must match feature rows.')
    if split is None:
        split_frame = pd.DataFrame({'target': y})
        if groups is not None:
            split_frame['group'] = np.asarray(groups)
        split = inner_split(split_frame, 'target', task=task, seed=seed,
                            group_col='group' if groups is not None else None)
    train, valid = (np.asarray(part, dtype=int) for part in split)
    if (not len(train) or not len(valid) or np.intersect1d(train, valid).size or
            min(train.min(), valid.min()) < 0 or max(train.max(), valid.max()) >= len(frame)):
        raise ValueError('Inner split must contain disjoint, nonempty in-range positions.')
    processor = TabularPreprocessor(**(preprocessing or {})).fit(frame.iloc[train])
    x_train, x_valid = processor.transform(frame.iloc[train]), processor.transform(frame.iloc[valid])
    factory = estimator_factory or make_standard_estimator
    trials, best = [], None
    for params in candidates:
        model = factory(estimator_id, task=task, objective=objective, seed=seed, params=dict(params))
        fit_estimator(model, x_train, y[train], task=task, groups=None if groups is None else np.asarray(groups)[train])
        prediction = predict_estimator(model, x_valid, task=task, classes=classes)
        if not np.isfinite(prediction).all():
            raise ValueError('Tuning produced nonfinite predictions.')
        if task in {'binary', 'multiclass'}:
            score = log_loss(y[valid], prediction, labels=model.classes_ if classes is None else classes)
        elif task == 'ranking':
            if groups is None:
                raise ValueError('Ranking requires query groups.')
            scores = []
            for group in pd.unique(np.asarray(groups)[valid]):
                rows = np.asarray(groups)[valid] == group
                if rows.sum() >= 2:
                    scores.append(ndcg_score(y[valid][rows][None, :], prediction[rows][None, :]))
            if not scores:
                raise ValueError('Ranking validation needs a query with at least two rows.')
            score = -float(np.mean(scores))
        elif objective == 'mae':
            score = mean_absolute_error(y[valid], prediction)
        elif objective == 'quantile':
            score = mean_pinball_loss(y[valid], prediction, alpha=params.get('quantile', 0.5))
        elif objective == 'huber':
            residual = np.abs(y[valid] - prediction)
            delta = params.get('delta', 1.35)
            score = np.mean(np.where(residual <= delta, 0.5 * residual ** 2, delta * (residual - 0.5 * delta)))
        else:
            score = mean_squared_error(y[valid], prediction)
        trials.append({'params': dict(params), 'score': float(score)})
        if best is None or score < best['score']:
            best = {'best_params': dict(params), 'score': float(score), 'validation_indices': valid.copy(),
                    'validation_predictions': prediction.copy()}
    return {**best, 'trials': trials}
