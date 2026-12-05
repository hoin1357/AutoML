"""Training-internal splits and explicit candidate-list tuning."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, mean_pinball_loss, mean_squared_error, ndcg_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split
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


def inner_splits(frame, target_col=None, *, n_inner_folds=1, **options):
    """Return disjoint validation folds, purging immature labels in expanding time CV.

    One fold delegates exactly to inner_split. Static multiple folds use seeded
    KFold/StratifiedKFold, or GroupKFold when query/group identities are supplied.
    """
    if type(n_inner_folds) is not int or n_inner_folds < 1:
        raise ValueError('n_inner_folds must be a positive integer.')
    if n_inner_folds == 1:
        return [inner_split(frame, target_col, **options)]
    origin_col, group_col = options.get('origin_col'), options.get('group_col')
    classification = options.get('task') in {'binary', 'multiclass'}
    if origin_col:
        origins = pd.to_datetime(frame[origin_col], utc=True, errors='raise')
        dates = origins.drop_duplicates().sort_values()
        if origins.isna().any() or len(dates) < n_inner_folds + 1:
            raise ValueError('Not enough origins for inner folds.')
        blocks = np.array_split(np.arange(len(dates)), n_inner_folds + 1)
        folds = []
        for block in blocks[1:]:
            cutoff = dates.iloc[block[0]]
            mask = origins.lt(cutoff)
            for name in ('target_on_col', 'available_on_col'):
                if options.get(name):
                    mask &= pd.to_datetime(frame[options[name]], utc=True, errors='raise').lt(cutoff)
            folds.append((np.flatnonzero(mask), np.flatnonzero(origins.isin(dates.iloc[block]))))
    elif group_col:
        groups = pd.factorize(frame[group_col], use_na_sentinel=False)[0]
        folds = list(GroupKFold(n_inner_folds).split(frame, groups=groups))
    else:
        seed = options.get('seed', 42)
        splitter = StratifiedKFold(n_inner_folds, shuffle=True, random_state=seed) if classification else KFold(
            n_inner_folds, shuffle=True, random_state=seed)
        folds = list(splitter.split(frame, frame[target_col] if classification else None))
    for train, valid in folds:
        if len(train) < 2 or not len(valid):
            raise ValueError('No usable training-internal split after maturity filtering.')
        if classification and set(frame.iloc[train][target_col]) != set(frame[target_col]):
            raise ValueError('Inner training must retain every class.')
    return [(np.sort(train), np.sort(valid)) for train, valid in folds]


def fit_estimator(estimator, features, y, *, task, groups=None, sample_weight=None, _fit_options=None):
    """Fit using one numerical thread; ranking queries remain contiguous."""
    options = dict(_fit_options or {})
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != (len(y),) or not np.isfinite(sample_weight).all() or np.any(sample_weight < 0) or not sample_weight.sum() > 0:
            raise ValueError('sample_weight must be finite, nonnegative and match training rows.')
        options['sample_weight'] = sample_weight
    with threadpool_limits(limits=1):
        if task != 'ranking':
            estimator.fit(features, y, **options)
        else:
            if groups is None:
                raise ValueError('Ranking requires query groups.')
            codes = pd.factorize(groups, use_na_sentinel=False)[0]
            order = np.argsort(codes, kind='stable')
            codes = codes[order]
            name = type(estimator).__module__.split('.')[0]
            options.update({'group_id': codes} if name == 'catboost' else {'qid': codes} if name == 'xgboost' else {
                'group': np.unique(codes, return_counts=True)[1]})
            if sample_weight is not None:
                if name == 'xgboost':
                    # XGBRanker expects one weight per query, not per observation.
                    options['sample_weight'] = np.array([sample_weight[order][codes == code].mean() for code in np.unique(codes)])
                else:
                    options['sample_weight'] = sample_weight[order]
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


def _selection_score(y, prediction, *, task, metric=None, objective=None, params=None,
                     groups=None, classes=None, capacity=None):
    params = params or {}
    metric = metric or ('logloss' if task in {'binary', 'multiclass'} else
                        'ndcg' if task == 'ranking' else objective or 'mse')
    if metric == 'logloss':
        return float(log_loss(y, prediction, labels=classes))
    if metric == 'brier':
        if task != 'binary':
            raise ValueError('brier requires binary probabilities.')
        labels = np.unique(y) if classes is None else np.asarray(classes)
        if len(labels) != 2:
            raise ValueError('brier requires two class labels.')
        return float(mean_squared_error(np.asarray(y) == labels[1], prediction))
    if metric == 'ndcg':
        if groups is None:
            raise ValueError('NDCG requires query groups.')
        scores = []
        codes = pd.factorize(groups, use_na_sentinel=False)[0]
        for code in np.unique(codes):
            rows = codes == code
            if rows.sum() >= 2:
                scores.append(ndcg_score(y[rows][None, :], prediction[rows][None, :], k=capacity))
        if not scores:
            raise ValueError('Ranking validation needs a query with at least two rows.')
        return -float(np.mean(scores))
    if metric == 'mae':
        return float(mean_absolute_error(y, prediction))
    if metric == 'mse':
        return float(mean_squared_error(y, prediction))
    if metric == 'quantile':
        return float(mean_pinball_loss(y, prediction, alpha=params.get('quantile', .5)))
    if metric == 'huber':
        residual = np.abs(y - prediction)
        delta = params.get('delta', 1.35)
        return float(np.mean(np.where(residual <= delta, .5 * residual ** 2, delta * (residual - .5 * delta))))
    raise ValueError(f'Unsupported selection_metric: {metric}.')


def _fit_with_early_stopping(model, x_train, y_train, x_valid, y_valid, *, task,
                             groups, valid_groups, sample_weight, rounds):
    """Use only inner validation; the caller refits a fresh fixed-iteration model."""
    name = type(model).__module__.split('.')[0]
    options = {}
    if task == 'ranking':
        codes = pd.factorize(valid_groups, use_na_sentinel=False)[0]
        order = np.argsort(codes, kind='stable')
        x_valid, y_valid, codes = x_valid[order], y_valid[order], codes[order]
        if name == 'lightgbm':
            options['eval_group'] = [np.unique(codes, return_counts=True)[1]]
        elif name == 'xgboost':
            options['eval_qid'] = [codes]
    options['eval_set'] = [(x_valid, y_valid)]
    if name == 'lightgbm':
        from lightgbm import early_stopping
        options['callbacks'] = [early_stopping(rounds, verbose=False)]
    elif name == 'xgboost':
        model.set_params(early_stopping_rounds=rounds)
        options['verbose'] = False
    elif name == 'catboost':
        if task == 'ranking':
            from catboost import Pool
            options['eval_set'] = Pool(x_valid, y_valid, group_id=codes)
        else:
            options['eval_set'] = (x_valid, y_valid)
        options.update(early_stopping_rounds=rounds, use_best_model=True, verbose=False)
    else:
        raise ValueError('early_stopping_rounds requires LightGBM, XGBoost or CatBoost.')
    fit_estimator(model, x_train, y_train, task=task, groups=groups,
                  sample_weight=sample_weight, _fit_options=options)
    if name == 'lightgbm':
        return max(1, int(model.best_iteration_ or model.n_estimators_))
    if name == 'xgboost':
        return int(model.best_iteration) + 1
    return max(1, int(model.get_best_iteration()) + 1)


def tune_estimator(frame, y, *, estimator_id='hist_gbdt', task='regression', objective=None,
                   candidates=None, split=None, splits=None, seed=42, preprocessing=None, groups=None,
                   estimator_factory=None, classes=None, sample_weight=None, selection_metric=None,
                   target_invert=None, capacity=None, early_stopping_rounds=None, _fold_builder=None):
    """Score explicit trials over inner splits with fold-local fitted preprocessing.

    target_invert maps both predictions and truth into original target units.
    Failed numerical/configuration trials remain visible and never win selection.
    _fold_builder is an internal hook for leakage-safe history/anchor construction;
    callbacks are used only during fitting and are never serialized into state.
    """
    candidates = [{}] if candidates is None else list(candidates)
    if not candidates:
        raise ValueError('At least one tuning candidate is required.')
    y = np.asarray(y)
    if len(y) != len(frame):
        raise ValueError('Targets must match feature rows.')
    if classes is None and task in {'binary', 'multiclass'}:
        classes = np.unique(y)
    if capacity is not None and (type(capacity) is not int or capacity < 1):
        raise ValueError('capacity must be a positive integer.')
    if early_stopping_rounds is not None and (type(early_stopping_rounds) is not int or early_stopping_rounds < 1):
        raise ValueError('early_stopping_rounds must be a positive integer.')
    if splits is not None and split is not None:
        raise ValueError('Supply split or splits, not both.')
    if splits is None:
        if split is None:
            split_frame = pd.DataFrame({'target': y})
            if groups is not None:
                split_frame['group'] = np.asarray(groups)
            split = inner_split(split_frame, 'target', task=task, seed=seed,
                                group_col='group' if groups is not None else None)
        splits = [split]
    prepared = []
    seen = set()
    for train, valid in splits:
        train, valid = np.asarray(train, dtype=int), np.asarray(valid, dtype=int)
        if (train.ndim != 1 or valid.ndim != 1 or not len(train) or not len(valid)
                or np.intersect1d(train, valid).size or min(train.min(), valid.min()) < 0
                or max(train.max(), valid.max()) >= len(frame)
                or len(np.unique(train)) != len(train) or len(np.unique(valid)) != len(valid)
                or seen.intersection(valid.tolist())):
            raise ValueError('Inner split must contain disjoint, nonempty in-range positions.')
        seen.update(valid.tolist())
        if _fold_builder is None:
            train_frame, valid_frame, yt, yv, invert = frame.iloc[train], frame.iloc[valid], y[train], y[valid], target_invert
            weight = None if sample_weight is None else np.asarray(sample_weight)[train]
        else:
            train_frame, valid_frame, yt, yv, invert, weight = _fold_builder(train, valid)
        processor = TabularPreprocessor(**(preprocessing or {})).fit(train_frame)
        prepared.append((train, valid, processor.transform(train_frame), processor.transform(valid_frame),
                         np.asarray(yt), np.asarray(yv), invert, weight))
    if not prepared:
        raise ValueError('At least one inner split is required.')
    factory = estimator_factory or make_standard_estimator
    trials, best = [], None
    for params in candidates:
        try:
            predictions, raw_predictions, truths, positions, iterations = [], [], [], [], []
            for train, valid, xt, xv, yt, yv, invert, weight in prepared:
                model = factory(estimator_id, task=task, objective=objective, seed=seed, params=dict(params))
                train_groups = None if groups is None else np.asarray(groups)[train]
                if early_stopping_rounds is not None:
                    iterations.append(_fit_with_early_stopping(
                        model, xt, yt, xv, yv, task=task, groups=train_groups,
                        valid_groups=None if groups is None else np.asarray(groups)[valid],
                        sample_weight=weight, rounds=early_stopping_rounds))
                else:
                    fit_estimator(model, xt, yt, task=task, groups=train_groups, sample_weight=weight)
                prediction = predict_estimator(model, xv, task=task, classes=classes)
                raw_predictions.append(prediction.copy())
                truth = yv
                if invert is not None:
                    prediction, truth = invert(prediction), invert(truth)
                if not np.isfinite(prediction).all():
                    raise ValueError('Tuning produced nonfinite predictions.')
                predictions.append(prediction)
                truths.append(truth)
                positions.append(valid)
            valid = np.concatenate(positions)
            prediction, truth = np.concatenate(predictions), np.concatenate(truths)
            score = _selection_score(truth, prediction, task=task, metric=selection_metric,
                                     objective=objective, params=params, classes=classes, capacity=capacity,
                                     groups=None if groups is None else np.asarray(groups)[valid])
            if not np.isfinite(score):
                raise ValueError('Tuning produced a nonfinite score.')
            trials.append({'params': dict(params), 'score': float(score)})
            if best is None or score < best['score']:
                best_params = dict(params)
                if iterations:
                    key = 'iterations' if estimator_id == 'catboost' else 'n_estimators'
                    best_params.pop('num_iterations', None)
                    best_params[key] = max(1, int(np.median(iterations)))
                best = {'best_params': best_params, 'score': float(score), 'validation_indices': valid.copy(),
                        'validation_predictions': np.concatenate(raw_predictions),
                        'validation_predictions_original': prediction.copy()}
                if iterations:
                    best['best_iteration'] = best_params[key]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            trials.append({'params': dict(params), 'score': None, 'status': 'failed'})
    if best is None:
        raise ValueError('All tuning trials failed.')
    return {**best, 'trials': trials}
