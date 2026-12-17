"""Training-internal splits and deterministic parameter tuning."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split

from ._calibration import BAYES_COST, EMPIRICAL_CALIBRATION, calibration_capacity, calibration_folds
from ._prediction_view import prediction_views, primary_slice_mask
from .estimators import _estimator_thread_scope, _thread_limit, make_standard_estimator
from .objectives import _aggregate_folds, _binary_threshold, _mean, _metric_definition, _score_fold, _validate_metric
from .preprocessing import TabularPreprocessor


_TRIAL_ERRORS = (np.linalg.LinAlgError, ValueError, TypeError, FloatingPointError)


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


def _native_thread_options(estimator, backend, threads):
    if backend == 'catboost':
        return {} if estimator.get_param('thread_count') == threads else {'thread_count': threads}
    if backend in {'lightgbm', 'xgboost'}:
        params = estimator.get_params(deep=False)
        names = ('n_jobs', 'num_threads', 'num_thread', 'nthread', 'nthreads')
        return {name: threads for name in names if name in params and params[name] != threads}
    return {}


def fit_estimator(estimator, features, y, *, task, groups=None, sample_weight=None,
                  execution_profile=None, _fit_options=None):
    """Fit within the execution profile's thread budget and keep ranking queries contiguous."""
    options = dict(_fit_options or {})
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != (len(y),) or not np.isfinite(sample_weight).all() or np.any(sample_weight < 0) or not sample_weight.sum() > 0:
            raise ValueError('sample_weight must be finite, nonnegative and match training rows.')
        options['sample_weight'] = sample_weight
    with _estimator_thread_scope(estimator, execution_profile) as threads:
        name = type(estimator).__module__.split('.')[0]
        thread_options = _native_thread_options(estimator, name, threads)
        if thread_options:
            if name == 'catboost' and estimator.is_fitted():
                raise ValueError('Use a fresh CatBoost estimator to change its fitted thread count.')
            estimator.set_params(**thread_options)
        if task != 'ranking':
            estimator.fit(features, y, **options)
        else:
            if groups is None:
                raise ValueError('Ranking requires query groups.')
            codes = pd.factorize(groups, use_na_sentinel=False)[0]
            order = np.argsort(codes, kind='stable')
            codes = codes[order]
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


def predict_estimator(estimator, features, *, task, classes=None, execution_profile=None):
    with _estimator_thread_scope(estimator, execution_profile) as threads:
        name = type(estimator).__module__.split('.')[0]
        options = {}
        if name == 'catboost':
            options['thread_count'] = threads
        elif name == 'lightgbm':
            options['num_threads'] = threads
        elif name == 'xgboost':
            thread_options = _native_thread_options(estimator, name, threads)
            if thread_options:
                # XGBoost takes its prediction thread count from the stored booster.
                estimator = deepcopy(estimator)
                estimator.set_params(**thread_options)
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


def _context_value(context, key, default=None):
    if isinstance(context, Mapping):
        return context.get(key, default)
    return getattr(context, key, default)


def _validation_mask(frame, context, *, origin_col=None, available_on_col=None):
    """Project the registered selector before choosing inner validation positions."""
    spec = _context_value(context, 'primary_slice')
    if spec is None:
        return None
    if spec['column'] not in frame:
        raise ValueError('Primary slice requires a visible predictor.')
    visible = next(prediction_views(
        frame, feature_cols=(spec['column'],), target_col=_context_value(context, 'target_col'),
        origin_col=origin_col or _context_value(context, 'origin_col'),
        target_on_col=_context_value(context, 'target_on_col'),
        available_on_col=available_on_col or _context_value(context, 'available_on_col'),
        feature_available_on=_context_value(context, 'feature_available_on'),
        hidden_cols=(_context_value(context, 'row_id_col'), _context_value(context, 'cohort_on_col'),
                     *_context_value(context, 'auxiliary_target_cols', ())),
    ))
    return primary_slice_mask(visible, spec)


def _eligible_calibration_folds(folds, eligible):
    """Use the same held rows for predictions, labels, tie-break IDs and capacity.

    Fold geometry carries positional indices into the unfiltered split source.
    Keep training wide; if every held slice is empty, use the Bayes fallback.
    """
    if eligible is None:
        return folds
    selected = []
    for fold in folds:
        held = fold.evaluation
        rows = held.iloc[eligible[held.index.to_numpy()]]
        if not rows.empty:
            selected.append(replace(fold, evaluation=rows))
    return selected


_LEGACY_REGRESSION_METRICS = {'mse', 'huber', 'quantile'}
_THRESHOLD_METRICS = {'f1', 'avg_decision_cost'}


def _validate_selection_metric(task, metric):
    if metric is None or (task == 'regression' and isinstance(metric, str) and metric in _LEGACY_REGRESSION_METRICS):
        return
    _metric_definition(task, 'log_loss' if metric == 'logloss' else metric)


def _selection_contract(task, metric, objective_spec, primary_metric, context):
    """Resolve the selection metric independently of the estimator's training loss."""
    spec = objective_spec if objective_spec is not None else _context_value(context, 'objective_spec')
    if spec is None:
        spec = _context_value(context, 'objective')
    primary = primary_metric if primary_metric is not None else _context_value(context, 'primary_metric')
    spec_metric = _context_value(spec, 'metric_id', _context_value(spec, 'metric'))
    if spec is not None and (not spec_metric or _context_value(spec, 'task', task) != task):
        raise ValueError('The selection objective must match the tuning task and name a metric.')
    if metric is not None:
        selected = metric
    elif objective_spec is not None:
        selected = spec_metric
    elif primary_metric is not None:
        selected = primary_metric
    else:
        selected = spec_metric or primary
    if selected is None:
        selected, _ = _validate_metric(task)
        if selected == 'log_loss':
            selected = 'logloss'
    _validate_selection_metric(task, selected)
    if selected in _LEGACY_REGRESSION_METRICS:
        return selected, None
    canonical = 'log_loss' if selected == 'logloss' else selected
    spec_name = 'log_loss' if spec_metric == 'logloss' else spec_metric
    options = _context_value(spec, 'params') if canonical == spec_name else None
    options = {} if options is None else options
    if isinstance(options, dict) and canonical == 'pinball' and not {'alpha', 'quantile'} & options.keys():
        alpha = _context_value(context, 'alpha', _context_value(context, 'quantile'))
        if alpha is not None:
            options = {**options, 'alpha': alpha}
    if isinstance(options, dict) and canonical == 'asymmetric_cost':
        defaults = {key: value for key in ('under_cost', 'over_cost')
                    if (value := _context_value(context, key)) is not None}
        options = {**defaults, **options}
    canonical, options = _validate_metric(task, canonical, options)
    return selected, {'metric_id': canonical, 'params': options}


def _selection_costs(spec, context):
    params = spec['params'] if spec is not None else {}
    return tuple(params.get(name, _context_value(context, name, 1.0))
                 for name in ('miss_cost', 'false_alarm_cost'))


def _selection_threshold_policy(task, spec, context):
    if task != 'binary' or spec is None or spec['metric_id'] not in _THRESHOLD_METRICS:
        return None
    policy = _context_value(context, 'threshold_policy', BAYES_COST)
    if policy not in (None, BAYES_COST, EMPIRICAL_CALIBRATION):
        raise ValueError("threshold_policy must be 'empirical_calibration' or 'bayes_cost'.")
    return policy or BAYES_COST


def _selection_fold(y, prediction, *, task, metric, spec, params=None,
                    groups=None, classes=None, capacity=None, context=None, row_ids=None, threshold=None):
    if spec is not None:
        if classes is None:
            classes = _context_value(context, 'classes', ())
        classes = () if classes is None else classes
        if capacity is None:
            capacity = _context_value(context, 'capacity')
        miss_cost, false_alarm_cost = _selection_costs(spec, context)
        # Standalone estimators also support multiclass log loss with two labels.
        score_task = ('binary' if task == 'multiclass' and len(classes) == 2
                      and spec['metric_id'] == 'log_loss' else task)
        if score_task == 'binary' and threshold is None:
            threshold = _binary_threshold(miss_cost, false_alarm_cost, classes=classes)
        return _score_fold(
            score_task, y, prediction, metric_id=spec['metric_id'], params=spec['params'],
            classes=classes, threshold=threshold,
            capacity=capacity, origins=groups, row_ids=row_ids,
            miss_cost=miss_cost, false_alarm_cost=false_alarm_cost,
        )
    params = params or {}
    if metric == 'mse':
        return {metric: float(mean_squared_error(y, prediction))}
    if metric == 'quantile':
        return {metric: float(mean_pinball_loss(y, prediction, alpha=params.get('quantile', .5)))}
    if metric == 'huber':
        residual = np.abs(y - prediction)
        delta = params.get('delta', 1.35)
        values = np.where(residual <= delta, .5 * residual ** 2, delta * (residual - .5 * delta))
        return {metric: float(np.mean(values))}
    raise ValueError(f'Unsupported selection_metric: {metric}.')


def _aggregate_selection(task, metric, spec, folds):
    if spec is None:
        return _mean([fold[metric] for fold in folds])
    metric = spec['metric_id']
    value = _aggregate_folds(task, folds, metric_id=metric)[metric]
    if value is None:
        raise ValueError('The selection metric is undefined on the validation rows.')
    return float(value if _metric_definition(task, metric).lower_is_better else -value)


def _fit_with_early_stopping(model, x_train, y_train, x_valid, y_valid, *, task,
                             groups, valid_groups, sample_weight, rounds, execution_profile):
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
                  sample_weight=sample_weight, execution_profile=execution_profile, _fit_options=options)
    if name == 'lightgbm':
        return max(1, int(model.best_iteration_ or model.n_estimators_))
    if name == 'xgboost':
        return int(model.best_iteration) + 1
    return max(1, int(model.get_best_iteration()) + 1)


def tune_estimator(frame, y, *, estimator_id='hist_gbdt', task='regression', objective=None,
                   candidates=None, split=None, splits=None, seed=42, preprocessing=None, groups=None,
                   estimator_factory=None, classes=None, sample_weight=None, selection_metric=None,
                   target_invert=None, capacity=None, early_stopping_rounds=None, execution_profile=None,
                   objective_spec=None, primary_metric=None, context=None, origin_col=None, group_col=None,
                   target_on_col=None, available_on_col=None, row_ids=None, n_inner_folds=1,
                   validation_fraction=0.25, n_splits=4, split_frame=None, _fold_builder=None, _report_trial=None):
    """Score explicit trials over inner splits with fold-local fitted preprocessing.

    target_invert maps both predictions and truth into original target units.
    The selection metric can come from an explicit setting or the fit context.
    Ranking uses the decision origin as its query when the origin is available.
    Binary decision metrics calibrate only within each inner training partition.
    Pass split_frame with aligned clocks and groups when frame has only predictors.
    With explicit splits, missing calibration metadata triggers the Bayes threshold.
    Failed numerical/configuration trials remain visible and never win selection.
    Internal callbacks construct fold features and report trials during fitting.
    """
    if _report_trial is None:
        candidates = [{}] if candidates is None else list(candidates)
    if candidates is None or isinstance(candidates, list) and not candidates:
        raise ValueError('At least one tuning candidate is required.')
    _thread_limit(execution_profile)
    metric, spec = _selection_contract(task, selection_metric, objective_spec, primary_metric, context)
    y = np.asarray(y)
    if len(y) != len(frame):
        raise ValueError('Targets must match feature rows.')
    if task in {'binary', 'multiclass'} and classes is None:
        registered = _context_value(context, 'classes')
        classes = np.unique(y) if registered is None or not len(registered) else registered
    if capacity is None:
        capacity = _context_value(context, 'capacity')
    if capacity is not None and (type(capacity) is not int or capacity < 1):
        raise ValueError('capacity must be a positive integer.')
    if early_stopping_rounds is not None and (type(early_stopping_rounds) is not int or early_stopping_rounds < 1):
        raise ValueError('early_stopping_rounds must be a positive integer.')
    if splits is not None and split is not None:
        raise ValueError('Supply split or splits, not both.')
    split_source = frame if split_frame is None else split_frame
    if len(split_source) != len(frame):
        raise ValueError('Split metadata must match feature rows.')
    origin_col = origin_col or _context_value(context, 'origin_col')
    group_col = group_col or _context_value(context, 'group_col')
    auxiliary = _context_value(context, 'auxiliary_target_cols', ())
    labels = {_context_value(context, 'target_col'), *auxiliary} - {None}
    if labels.intersection({group_col, origin_col}):
        raise ValueError('A target cannot be an inner split key.')
    target_on_col = target_on_col or _context_value(context, 'target_on_col')
    available_on_col = available_on_col or _context_value(context, 'available_on_col')
    cohort_col = _context_value(context, 'cohort_on_col')
    origins = (None if origin_col not in split_source else
               pd.to_datetime(split_source[origin_col], utc=True, format='mixed', errors='raise'))
    if task == 'ranking' and origins is not None:
        groups = origins.to_numpy()
    elif groups is None and group_col in split_source:
        groups = split_source[group_col].to_numpy()
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (len(frame),):
            raise ValueError('Query groups must match feature rows.')
    if task == 'ranking' and (groups is None or pd.isna(groups).any()):
        raise ValueError('Ranking requires a decision origin or query group on every row.')
    # A group used for splitting (e.g. a customer) does not reset the binary action budget.
    batches = groups
    if task == 'binary':
        batches = None if origins is None else origins.to_numpy()
    row_id_col = _context_value(context, 'row_id_col')
    if row_ids is None and row_id_col in split_source:
        row_ids = split_source[row_id_col]
    if row_ids is not None:
        row_ids = np.asarray(row_ids)
        if row_ids.shape != (len(frame),):
            raise ValueError('Row identifiers must match feature rows.')
    empirical = _selection_threshold_policy(task, spec, context) == EMPIRICAL_CALIBRATION
    needs_splits = splits is None and split is None
    if empirical and not needs_splits:
        if origin_col:
            empirical = all(col in split_source for col in (origin_col, target_on_col, available_on_col) if col)
        elif group_col:
            empirical = groups is not None
    if empirical or needs_splits:
        geometry = pd.DataFrame({'target': y})
        if empirical and row_ids is not None:
            geometry['row_id'] = row_ids
        geometry_options = {}
        if group_col and not origin_col and groups is None:
            raise ValueError('group_col must be present to build a group split.')
        if groups is not None:
            geometry['group'] = groups
            geometry_options['group_col'] = 'group'
        if origin_col:
            if origins is None:
                raise ValueError('origin_col must be present to build a time split.')
            geometry['origin'] = origins.to_numpy()
            geometry_options['origin_col'] = 'origin'
            for option, column in (('target_on_col', target_on_col), ('available_on_col', available_on_col)):
                if column:
                    clock = pd.to_datetime(split_source[column], utc=True, format='mixed', errors='raise')
                    geometry[option] = clock.to_numpy()
                    geometry_options[option] = option
    if splits is None:
        splits = [split] if split is not None else inner_splits(
            geometry, 'target', task=task, seed=seed, n_inner_folds=n_inner_folds,
            validation_fraction=validation_fraction, n_splits=n_splits, **geometry_options,
        )
    if empirical and origins is not None and cohort_col in split_source:
        cohort = pd.to_datetime(split_source[cohort_col], utc=True, format='mixed', errors='raise')
        geometry['cohort'] = cohort.to_numpy()
        geometry_options['cohort_on_col'] = 'cohort'

    if _fold_builder is None:
        visible = next(prediction_views(
            frame, target_col=_context_value(context, 'target_col'), origin_col=origin_col, group_col=group_col,
            target_on_col=target_on_col, available_on_col=available_on_col,
            feature_available_on=_context_value(context, 'feature_available_on'),
            hidden_cols=(cohort_col, row_id_col, *auxiliary),
        ))

    def prepare(train, valid):
        if _fold_builder is None:
            train_frame, valid_frame = visible.iloc[train], visible.iloc[valid]
            yt, yv, invert = y[train], y[valid], target_invert
            weight = None if sample_weight is None else np.asarray(sample_weight)[train]
        else:
            train_frame, valid_frame, yt, yv, invert, weight = _fold_builder(train, valid)
        processor = TabularPreprocessor(**(preprocessing or {})).fit(train_frame)
        return (processor.transform(train_frame), processor.transform(valid_frame),
                np.asarray(yt), np.asarray(yv), invert, weight)

    eligible = _validation_mask(split_source, context, origin_col=origin_col, available_on_col=available_on_col)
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
        if task == 'ranking' and set(groups[train]) & set(groups[valid]):
            raise ValueError('Ranking queries cannot cross inner training and validation.')
        seen.update(valid.tolist())
        if eligible is not None:
            valid = valid[eligible[valid]]
            if not len(valid):
                continue
        calibration, limits = [], {}
        if empirical:
            calibration_sets = calibration_folds(
                geometry.iloc[train], target_col='target', classes=classes,
                n_splits=_context_value(context, 'n_splits', n_splits),
                seed=_context_value(context, 'seed', seed),
                calibration_fraction=_context_value(context, 'calibration_fraction', 0.3),
                **geometry_options,
            )
            calibration_sets = _eligible_calibration_folds(calibration_sets, eligible)
            limits = calibration_capacity(calibration_sets, capacity, geometry_options.get('origin_col'),
                                          'row_id' if row_ids is not None else None)
            for fold in calibration_sets:
                calibration.append(prepare(fold.train.index.to_numpy(), fold.evaluation.index.to_numpy()))
        prepared.append((train, valid, prepare(train, valid), calibration, limits))
    if not prepared:
        if eligible is not None:
            raise ValueError('No eligible inner validation rows for tuning.')
        raise ValueError('At least one inner split is required.')
    factory = estimator_factory or make_standard_estimator
    factory_options = {} if estimator_factory is not None else {'execution_profile': execution_profile}
    trials, best = [], None
    failure_types = set()
    for params in candidates:
        trial_params = None
        try:
            trial_params = dict(params)
            predictions, raw_predictions, fold_scores, positions, iterations = [], [], [], [], []

            def new_model():
                return factory(estimator_id, task=task, objective=objective, seed=seed,
                               params=dict(trial_params), **factory_options)

            for train, valid, (xt, xv, yt, yv, invert, weight), calibration, limits in prepared:
                model = new_model()
                train_groups = None if groups is None else groups[train]
                if early_stopping_rounds is not None:
                    iterations.append(_fit_with_early_stopping(
                        model, xt, yt, xv, yv, task=task, groups=train_groups,
                        valid_groups=None if groups is None else groups[valid],
                        sample_weight=weight, rounds=early_stopping_rounds, execution_profile=execution_profile))
                else:
                    fit_estimator(model, xt, yt, task=task, groups=train_groups, sample_weight=weight,
                                  execution_profile=execution_profile)
                prediction = predict_estimator(model, xv, task=task, classes=classes, execution_profile=execution_profile)
                raw_predictions.append(prediction.copy())
                truth = yv
                if invert is not None:
                    prediction, truth = invert(prediction), invert(truth)
                if not np.isfinite(prediction).all():
                    raise ValueError('Tuning produced nonfinite predictions.')
                threshold = None
                if calibration:
                    labels, estimates = [], []
                    for cal_train, cal_valid, cal_y, cal_truth, _, cal_weight in calibration:
                        # A fresh fit keeps threshold labels held back from preprocessing and fitting.
                        cal_model = new_model()
                        fit_estimator(cal_model, cal_train, cal_y, task=task, sample_weight=cal_weight,
                                      execution_profile=execution_profile)
                        estimates.append(predict_estimator(cal_model, cal_valid, task=task, classes=classes,
                                                           execution_profile=execution_profile))
                        labels.append(cal_truth)
                    threshold = _binary_threshold(*_selection_costs(spec, context), classes=classes,
                                                  labels=np.concatenate(labels), predictions=np.concatenate(estimates),
                                                  **limits)
                fold_scores.append(_selection_fold(
                    truth, prediction, task=task, metric=metric, spec=spec, params=trial_params,
                    classes=classes, capacity=capacity, groups=None if batches is None else batches[valid],
                    context=context, row_ids=None if row_ids is None else row_ids[valid], threshold=threshold,
                ))
                predictions.append(prediction)
                positions.append(valid)
            valid = np.concatenate(positions)
            prediction = np.concatenate(predictions)
            score = _aggregate_selection(task, metric, spec, fold_scores)
            if not np.isfinite(score):
                raise ValueError('Tuning produced a nonfinite score.')
            trials.append({'params': trial_params, 'score': float(score)})
            if best is None or score < best['score']:
                best_params = dict(trial_params)
                if iterations:
                    key = 'iterations' if estimator_id == 'catboost' else 'n_estimators'
                    best_params.pop('num_iterations', None)
                    best_params[key] = max(1, int(np.median(iterations)))
                best = {'best_params': best_params, 'score': float(score), 'validation_indices': valid.copy(),
                        'validation_predictions': np.concatenate(raw_predictions),
                        'validation_predictions_original': prediction.copy()}
                if iterations:
                    best['best_iteration'] = best_params[key]
        except _TRIAL_ERRORS as error:
            failure_types.add(next(kind.__name__ for kind in _TRIAL_ERRORS if isinstance(error, kind)))
            trials.append({'params': trial_params, 'score': None, 'status': 'failed'})
        if _report_trial is not None:
            _report_trial(trials[-1]['score'])
    if best is None:
        kinds = ', '.join(sorted(failure_types))
        raise ValueError(f'All tuning trials failed ({kinds}).') from None
    return {**best, 'trials': trials}


def tune_with_optuna(frame, y, *, search_space, n_trials, seed=42, fixed_params=None, **tuning_options):
    """Search one seeded TPE trial at a time with the same inner splits and scorer.

    Set n_trials in the candidate design to keep the same search budget on replay.
    Each search-space entry accepts an Optuna distribution or a dictionary with
    type 'int', 'float' or 'categorical' and that distribution's arguments.
    """
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError('n_trials must be a positive integer.')
    if not isinstance(search_space, Mapping) or not search_space:
        raise ValueError('search_space must map parameter names to distributions.')
    if any(not isinstance(name, str) or not name for name in search_space):
        raise ValueError('Search parameter names must be nonempty strings.')
    if 'candidates' in tuning_options or '_report_trial' in tuning_options:
        raise ValueError('Optuna defines its own candidates and trial reporting.')

    import optuna

    types = {
        'int': optuna.distributions.IntDistribution,
        'float': optuna.distributions.FloatDistribution,
        'categorical': optuna.distributions.CategoricalDistribution,
    }
    distributions = {}
    for name, spec in sorted(search_space.items()):
        if isinstance(spec, optuna.distributions.BaseDistribution):
            distributions[name] = spec
        else:
            if not isinstance(spec, Mapping):
                raise ValueError(f'Invalid distribution for {name}.')
            options = dict(spec)
            kind = options.pop('type', None)
            if kind not in types:
                raise ValueError(f'Invalid distribution for {name}: {kind}.')
            distributions[name] = types[kind](**options)
    fixed = dict(fixed_params or {})
    if fixed.keys() & distributions.keys():
        raise ValueError('Fixed parameters cannot also be searched.')
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    trial = None

    def candidates():
        nonlocal trial
        for _ in range(n_trials):
            trial = study.ask(fixed_distributions=distributions)
            yield {**fixed, **trial.params}

    def report(score):
        if score is None:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            study.tell(trial, score)

    return tune_estimator(frame, y, candidates=candidates(), seed=seed, _report_trial=report, **tuning_options)
