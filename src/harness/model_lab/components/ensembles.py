"""Training-internal OOF ensembles with portable states and independent-row replay."""

from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ._calibration import EMPIRICAL_CALIBRATION, calibration_capacity, calibration_folds
from ._prediction_view import prediction_views, primary_slice_mask
from .contracts import validate_state
from .features import _history_at_origin
from .objectives import _binary_threshold, _label_indices, _normalize_predictions, validate_combination
from .pipeline import ModularPipeline, _fold_context, _split_config, predict_modular_pipeline
from .postprocessing import apply_postprocessor, fit_postprocessor
from .tuning import (
    _aggregate_selection, _eligible_calibration_folds, _selection_contract, _selection_costs, _selection_fold,
    _selection_threshold_policy, _validation_mask, inner_splits,
)


def _options(spec, task, seed, feature_cols=None):
    options = dict(spec)
    if options.get('task') not in (None, task):
        raise ValueError('Base model task must match ensemble task.')
    options.pop('target_col', None)
    options['task'] = task
    if options.get('seed') is None:
        options['seed'] = seed
    if feature_cols is not None:
        if options.get('feature_cols') is not None and not set(options['feature_cols']) <= set(feature_cols):
            raise ValueError('Stage features must be a subset of feature_cols.')
        if options.get('feature_cols') is None:
            options['feature_cols'] = list(feature_cols)
    ModularPipeline(**options)
    return options


def _context(frame, target_col, task, context):
    result = dict(context or {})
    if task in {'binary', 'multiclass'} and result.get('classes') is None:
        result['classes'] = np.unique(frame[target_col].to_numpy())
    return result


def _folds(frame, target_col, task, seed, spec, split_options, context):
    options = _split_config(spec, context)
    options.update(split_options or {})
    options.pop('selection_metric', None)
    options.pop('primary_metric', None)
    options.pop('capacity', None)
    return inner_splits(frame, target_col, task=task, seed=seed, **options)


def _shared_clocks(specs, context, split_options):
    """A history-enabled member must force chronological outer validation."""
    result = dict(split_options or {})
    for spec in specs:
        for key, value in _split_config(spec, context).items():
            if key in {'origin_col', 'target_on_col', 'available_on_col', 'group_col'} and value:
                if key in result and result[key] != value:
                    raise ValueError('Ensemble members must use matching split clocks and groups.')
                result[key] = value
    return result


def _fit_predict(frame, train, validation, target_col, options, context):
    inner_context = _fold_context(frame, train, options, context)
    model = ModularPipeline(**options)
    state = model.fit(train, target_col, inner_context)
    return model.predict(validation.drop(columns=target_col), state, inner_context)


def _oof(frame, target_col, options, folds, context):
    return [_fit_predict(frame, frame.iloc[train], frame.iloc[valid], target_col, options, context)
            for train, valid in folds]


def _validation_folds(frame, folds, context):
    eligible = _validation_mask(frame, context)
    if eligible is None:
        return folds
    selected = [(train, valid[eligible[valid]]) for train, valid in folds]
    return [(train, valid) for train, valid in selected if len(valid)]


def _calibration_oof(train, target_col, specs, classes, context, *, seed, n_splits):
    group_col = context.get('group_col')
    clock_options = {
        key: context[key] for key in ('origin_col', 'target_on_col', 'available_on_col', 'cohort_on_col')
        if context.get('origin_col') and context.get(key) in train
    }
    clock_columns = list(dict.fromkeys(clock_options.values()))
    columns = [target_col, *clock_columns, *([group_col] if group_col else [])]
    row_id_col = context.get('row_id_col')
    if row_id_col in train:
        columns.append(row_id_col)
    else:
        row_id_col = None
    geometry = train[list(dict.fromkeys(columns))].reset_index(drop=True)
    for column in clock_columns:
        geometry[column] = pd.to_datetime(geometry[column], utc=True, errors='raise', format='mixed')
    folds = calibration_folds(
        geometry, target_col=target_col, classes=classes, group_col=group_col,
        n_splits=context.get('n_splits', n_splits), seed=context.get('seed', seed),
        calibration_fraction=context.get('calibration_fraction', 0.3), **clock_options,
    )
    folds = _eligible_calibration_folds(folds, _validation_mask(train, context))
    if not folds:
        return None
    partitions = [(train.iloc[fold.train.index], train.iloc[fold.evaluation.index]) for fold in folds]
    labels = np.concatenate([held[target_col].to_numpy() for _, held in partitions])
    predictions = [np.concatenate([_fit_predict(train, fit, held, target_col, spec, context)
                                   for fit, held in partitions]) for spec in specs]
    return labels, predictions, calibration_capacity(
        folds, context.get('capacity'), clock_options.get('origin_col'), row_id_col,
    )


def _with_split_clocks(context, split):
    return {**context, **{key: split[key] for key in ('origin_col', 'target_on_col', 'available_on_col', 'group_col')
                          if split.get(key)}}


def _replay_member(frame, state, context, spec):
    feature_hook = spec.get('feature_hook') if state['requires_feature_hook'] else None
    postprocess_hook = spec.get('postprocess_hook') if state['requires_postprocess_hook'] else None
    return predict_modular_pipeline(frame, state, context, feature_hook=feature_hook, postprocess_hook=postprocess_hook)


def _residual_history(history, residuals, target_col, clocks):
    """Project observed history onto genuine OOF residuals at matching clocks."""
    origin = clocks.get('origin_col')
    if history is residuals or not origin or origin not in history or origin not in residuals:
        return residuals
    date_cols = [column for column in dict.fromkeys((origin, clocks.get('target_on_col'),
                                                   clocks.get('available_on_col')))
                 if column in history and column in residuals]
    group = clocks.get('group_col')
    keys = date_cols + ([group] if group in history and group in residuals and group not in date_cols else [])
    historical_keys, residual_values = history[keys].copy(), residuals[[*keys, target_col]].copy()
    for key in date_cols:
        historical_keys[key] = pd.to_datetime(historical_keys[key], utc=True, format='mixed')
        residual_values[key] = pd.to_datetime(residual_values[key], utc=True, format='mixed')
    # As in rolling features, duplicate observations at the same event are averaged.
    residual_by_key = residual_values.groupby(keys, dropna=False, sort=False, observed=True)[target_col].mean()
    known = historical_keys.join(residual_by_key, on=keys)[target_col]
    return history.assign(**{target_col: known.to_numpy()})


def _blend(predictions, weights):
    # Explicit accumulation fixes operation order across batch and single-row replay.
    result = np.zeros_like(predictions[0], dtype=float)
    for weight, prediction in zip(weights, predictions):
        result += float(weight) * prediction
    return result


def _simplex_weights(count, loss):
    uniform = np.full(count, 1 / count)
    candidates = [uniform, *np.eye(count)]
    with threadpool_limits(limits=1):
        try:
            result = minimize(loss, uniform, method='SLSQP', bounds=[(0, 1)] * count,
                              constraints=[{'type': 'eq', 'fun': lambda weights: weights.sum() - 1}],
                              options={'maxiter': 200, 'ftol': 1e-12})
            if result.success and np.isfinite(result.x).all():
                weights = np.maximum(result.x, 0)
                if weights.sum() > 0:
                    candidates.append(weights / weights.sum())
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass
        best = min(candidates, key=loss).copy()
        best_score = loss(best)
        # Deterministic simplex grid fallback also handles nonsmooth MAE/NDCG.
        for step in (.1, .02, .005):
            for _ in range(20):
                changed = False
                for source in range(count):
                    for target in range(count):
                        if source == target or best[source] < step:
                            continue
                        trial = best.copy()
                        trial[source] -= step
                        trial[target] += step
                        value = loss(trial)
                        if value < best_score - 1e-12:
                            best, best_score, changed = trial, value, True
                if not changed:
                    break
    best = np.maximum(best, 0)
    return best / best.sum()


class CandidateEnsemble:
    """Blend independent fit/predict factories or calibrate one binary or regression candidate.

    Each factory returns the two functions, never model data. Only fitted states
    cross the worker boundary. Equal weights without calibration skip inner fits.
    Learn weights from inner Brier (binary) or MAE (regression) as a surrogate;
    the external judge always compares candidates on the registered objective.
    """

    def __init__(self, task, members, *, calibration='none', weighting='equal'):
        choices = {'binary': ('none', 'sigmoid', 'isotonic', 'temperature'),
                   'regression': ('none', 'linear_affine', 'residual_mean', 'residual_median')}
        if task not in choices or calibration not in choices[task]:
            raise ValueError('Unsupported candidate task or calibration method.')
        if weighting not in ('equal', 'learned') or not 1 <= len(members) <= 3:
            raise ValueError('Choose equal or learned weights for one to three candidates.')
        if len(members) == 1 and (calibration == 'none' or weighting != 'equal'):
            raise ValueError('A single candidate requires calibration without learned weights.')
        self.members = tuple(members)
        self.task = task
        self.weighting = weighting
        self.calibration = calibration

    def _fit_members(self, frame, target_col, context):
        return [factory()[0](frame.copy(), target_col, deepcopy(context)) for factory in self.members]

    def _predictions(self, frame, models, context):
        # A candidate may mutate its inputs. Do not share those effects between members.
        return [_normalize_predictions(self.task, factory()[1](frame.copy(), state, deepcopy(context)),
                                       len(frame), context.get('classes', ()))
                for factory, state in zip(self.members, models, strict=True)]

    @staticmethod
    def _inner_context(context, target_col, cutoff, *, for_fit=False):
        history = context.get('history_df')
        if history is None:
            return context
        if cutoff is None or context.get('history_policy') != 'rolling_observed':
            raise ValueError('Candidate history requires the rolling_observed policy.')
        if context.get('history_enabled') is False:
            return {**context, 'history_df': None}
        # Match the judge: fitting receives the eligible history at the fold
        # boundary. Prediction gets the bounded history at each actual origin.
        past = _history_at_origin(
            history, origin=cutoff, origin_col=context['origin_col'],
            target_on_col=context.get('target_on_col') or context['origin_col'], target_col=target_col,
            available_on_col=context.get('available_on_col'),
            feature_available_on=context.get('feature_available_on'), strict=True,
            history_max_origins=None if for_fit else context.get('history_max_origins'),
        )
        return {**context, 'history_cutoff': cutoff, 'history_df': past.reset_index(drop=True)}

    def _out_of_fold(self, frame, target_col, context):
        clocks = _split_config({}, context)
        origin, group = clocks.get('origin_col'), clocks.get('group_col')
        if origin and context.get('cohort_on_col') not in (None, origin):
            raise ValueError('A separate cohort clock is unavailable for inner splits. Use equal weights only.')
        n_folds = 3
        if not origin:
            if group:
                n_folds = min(n_folds, frame[group].nunique(dropna=False))
            elif self.task == 'binary':
                n_folds = min(n_folds, int(frame[target_col].value_counts().min()))
        folds = inner_splits(frame, target_col, task=self.task, seed=context.get('seed', 42),
                             n_inner_folds=n_folds, **clocks)
        features = context.get('feature_cols')
        if features is not None:
            features = [column for column in features if column in frame]
        hidden = (context.get('row_id_col'), context.get('cohort_on_col'),
                  *context.get('auxiliary_target_cols', ()))
        labels, predictions = [], []
        for train, valid in folds:
            held = frame.iloc[valid]
            if origin:
                dates = pd.to_datetime(held[origin], utc=True, format='mixed')
                batches = dates.groupby(dates, sort=True).indices
            else:
                batches = {None: np.arange(len(held))}
            views = prediction_views(
                held, batches=batches.values(), target_col=target_col, hidden_cols=hidden, feature_cols=features,
                feature_available_on=context.get('feature_available_on'), **clocks,
            )
            models = None
            for (cutoff, positions), visible in zip(batches.items(), views, strict=True):
                if context.get('primary_slice'):
                    selected = primary_slice_mask(visible, context['primary_slice'])
                    visible, positions = visible.loc[selected], positions[selected]
                    if not len(visible):
                        continue
                if models is None:
                    inner = self._inner_context(context, target_col, next(iter(batches)), for_fit=True)
                    models = self._fit_members(frame.iloc[train].reset_index(drop=True), target_col, inner)
                batch = self._inner_context(context, target_col, cutoff)
                predictions.append(self._predictions(visible.reset_index(drop=True), models, batch))
                labels.append(held[target_col].iloc[positions].to_numpy())
            del models
        if not labels:
            raise ValueError('No eligible inner validation rows for candidate calibration.')
        truth = np.concatenate(labels)
        if self.task == 'binary':
            truth = _label_indices(truth, context['classes'])
            if len(np.unique(truth)) < 2:
                raise ValueError('Probability calibration needs both classes in inner validation.')
        return truth, [np.concatenate(parts) for parts in zip(*predictions, strict=True)]

    def fit(self, train_df, target_col, context):
        context = _context(train_df, target_col, self.task, context)
        count = len(self.members)
        weights = np.full(count, 1 / count)
        processor = {'mode': 'none'}
        if self.weighting == 'learned' or self.calibration != 'none':
            truth, predictions = self._out_of_fold(train_df, target_col, context)
            if self.weighting == 'learned':
                def loss(trial):
                    error = _blend(predictions, trial) - truth
                    return np.mean(error ** 2 if self.task == 'binary' else np.abs(error))

                weights = _simplex_weights(count, loss)
            values = _blend(predictions, weights)
            if self.task == 'binary':
                values = np.clip(values, 0, 1)
            processor = fit_postprocessor(truth, values, mode=self.calibration)
        state = {'models': self._fit_members(train_df, target_col, context), 'postprocessor': processor}
        if count > 1:
            state['blend_weights'] = weights.tolist()
        return state

    def predict(self, eval_df, state, context):
        values = self._predictions(eval_df, state['models'], context)
        prediction = _blend(values, state.get('blend_weights', [1.]))
        if self.task == 'binary':
            prediction = np.clip(prediction, 0, 1)
        return apply_postprocessor(prediction, state['postprocessor'])


class ConvexBlendEnsemble:
    """Fit 2..16 pipelines using aligned inner OOF predictions and simplex weights.

    specs are ModularPipeline option dictionaries including feature_cols. All
    base models use the same inner folds; member tuning remains nested in each
    fold's training rows. Set ``split_options={'n_inner_folds': 3}`` (or higher)
    to score every static training row once. Expanding time folds leave the
    initial warm-up block unscored and apply the split clocks to each fit.
    Weights use the mean of validation fold scores. Any empirical decision
    thresholds use separate training-only OOF predictions. Full-data refits
    happen after weight fitting.
    """

    def __init__(self, task, specs, *, seed=42, split_options=None, selection_metric=None,
                 postprocess='none', postprocess_params=None):
        if not 2 <= len(specs) <= 16:
            raise ValueError('ConvexBlendEnsemble requires 2..16 model specs.')
        self.specs = [_options(spec, task, seed + index) for index, spec in enumerate(specs)]
        validate_combination(task, self.specs[0]['estimator_id'], self.specs[0].get('objective'), postprocess)
        self.config = dict(task=task, seed=seed, split_options=dict(split_options or {}),
                           selection_metric=selection_metric, postprocess=postprocess,
                           postprocess_params=dict(postprocess_params or {}))

    def fit(self, train_df, target_col, context=None):
        config = self.config
        task = config['task']
        context = _context(train_df, target_col, task, context)
        shared_split = _shared_clocks(self.specs, context, config['split_options'])
        context = _with_split_clocks(context, shared_split)
        split = _split_config(self.specs[0], context)
        split.update(shared_split)
        metric, objective = _selection_contract(task, config['selection_metric'] or split.get('selection_metric'),
                                                None, split.get('primary_metric'), context)
        classes = context['classes'] if task in {'binary', 'multiclass'} else None
        threshold_policy = _selection_threshold_policy(task, objective, context)
        folds = _folds(train_df, target_col, task, config['seed'], self.specs[0], shared_split, context)
        folds = _validation_folds(train_df, folds, context)
        if not folds:
            raise ValueError('No eligible inner validation rows for blending.')
        member_predictions = [_oof(train_df, target_col, spec, folds, context) for spec in self.specs]
        query_col = split.get('origin_col') if task in {'ranking', 'binary'} else None
        if task == 'ranking' and not query_col:
            query_col = split.get('group_col')
        if task == 'binary' and split.get('capacity') is not None:
            context['capacity'] = split['capacity']
        row_id_col = context.get('row_id_col')
        prepared = []
        for (train, valid), predictions in zip(folds, zip(*member_predictions, strict=True), strict=True):
            validation = train_df.iloc[valid]
            groups = validation[query_col] if query_col else None
            if query_col and query_col == split.get('origin_col'):
                groups = pd.to_datetime(groups, utc=True, errors='raise', format='mixed')
            row_ids = validation[row_id_col].to_numpy() if row_id_col in validation else None
            calibration = None
            if threshold_policy == EMPIRICAL_CALIBRATION:
                calibration = _calibration_oof(train_df.iloc[train], target_col, self.specs, classes, context,
                                               seed=config['seed'], n_splits=split.get('n_splits', 3))
            prepared.append((validation[target_col].to_numpy(), predictions, groups, row_ids, calibration))

        def loss(weights):
            scores = []
            for truth, predictions, groups, row_ids, calibration in prepared:
                threshold = None
                if calibration is not None:
                    labels, calibration_predictions, limits = calibration
                    threshold = _binary_threshold(*_selection_costs(objective, context), classes=classes, labels=labels,
                                                  predictions=_blend(calibration_predictions, weights), **limits)
                scores.append(_selection_fold(
                    truth, _blend(predictions, weights), task=task, metric=metric, spec=objective,
                    groups=groups, classes=classes, capacity=split.get('capacity'), context=context,
                    row_ids=row_ids, threshold=threshold,
                ))
            return _aggregate_selection(task, metric, objective, scores)

        weights = _simplex_weights(len(self.specs), loss)
        truth = np.concatenate([fold[0] for fold in prepared])
        if classes is not None:
            truth = pd.Index(classes).get_indexer(truth)
        prediction = np.concatenate([_blend(fold[1], weights) for fold in prepared])
        postprocessor = fit_postprocessor(truth, prediction, mode=config['postprocess'],
                                          **config['postprocess_params'])
        models = [ModularPipeline(**spec).fit(train_df, target_col, context) for spec in self.specs]
        return validate_state({'kind': 'convex_blend', 'config': config.copy(), 'models': models,
                               'blend_weights': weights.tolist(), 'postprocessor': postprocessor})

    def predict(self, eval_df, state, context=None):
        validate_state(state)
        predictions = [_replay_member(eval_df, model, context, self.specs[index] if index < len(self.specs) else {})
                       for index, model in enumerate(state['models'])]
        return apply_postprocessor(_blend(predictions, state['blend_weights']), state['postprocessor'])


class TwoStageResidualPipeline:
    """Fit a regression correction on stage-one OOF residuals, never fitted residuals.

    Chronological warm-up rows without OOF predictions are excluded from stage two.
    Stage one is refitted on all training rows. Stage two keeps the OOF residual
    training fit. The residual target history uses those OOF residuals. External
    observed history still supplies exogenous features and feature hook inputs.
    Optional calibration uses another held-out stage-two split.
    """

    def __init__(self, feature_cols, stage1_spec, stage2_spec, *, seed=42,
                 postprocess='none', postprocess_params=None, split_options=None):
        self.stage1 = _options(stage1_spec, 'regression', seed, feature_cols)
        self.stage2 = _options(stage2_spec, 'regression', seed + 1, feature_cols)
        validate_combination('regression', self.stage1['estimator_id'], self.stage1.get('objective'), postprocess)
        self.config = dict(seed=seed, postprocess=postprocess, postprocess_params=dict(postprocess_params or {}),
                           split_options=dict(split_options or {}))

    def fit(self, train_df, target_col, context=None):
        context = dict(context or {})
        config = self.config
        shared_split = _shared_clocks([self.stage1, self.stage2], context, config['split_options'])
        context = _with_split_clocks(context, shared_split)
        folds = _folds(train_df, target_col, 'regression', config['seed'], self.stage1, shared_split, context)
        positions = np.concatenate([valid for _, valid in folds])
        prediction = np.concatenate(_oof(train_df, target_col, self.stage1, folds, context))
        residual_frame = train_df.iloc[positions].copy()
        truth = residual_frame[target_col].to_numpy(dtype=float)
        residual_frame[target_col] = truth - prediction
        actual_history = context.get('history_df')
        if actual_history is None:
            actual_history = train_df if context.get('history_policy') == 'rolling_observed' else residual_frame
        residual_context = {**context, 'history_df': actual_history}
        if (self.stage2.get('history_config') is not None and actual_history is not residual_frame
                and context.get('history_enabled') is not False):
            residual_context['_feature_history_df'] = _residual_history(actual_history, residual_frame, target_col, shared_split)
        if config['postprocess'] in {'none', 'clip_bounds'}:
            postprocessor = fit_postprocessor([], [], mode=config['postprocess'], **config['postprocess_params'])
        else:
            # Cross-fit the whole two-stage learner. Splitting already-created residuals
            # would let calibration labels influence the first-stage residual models.
            calibration_truth, calibration_pred = [], []
            for train, valid in _validation_folds(train_df, folds, context):
                inner_train = train_df.iloc[train]
                inner_context = _fold_context(train_df, inner_train, self.stage1, context)
                nested = TwoStageResidualPipeline(
                    list(dict.fromkeys([*self.stage1['feature_cols'], *self.stage2['feature_cols']])),
                    self.stage1, self.stage2, seed=config['seed'], split_options=shared_split)
                nested_state = nested.fit(inner_train, target_col, inner_context)
                calibration_pred.append(nested.predict(train_df.iloc[valid].drop(columns=target_col), nested_state, inner_context))
                calibration_truth.append(train_df.iloc[valid][target_col].to_numpy(dtype=float))
            if not calibration_truth:
                raise ValueError('No eligible inner validation rows for residual calibration.')
            postprocessor = fit_postprocessor(np.concatenate(calibration_truth), np.concatenate(calibration_pred),
                                              mode=config['postprocess'], **config['postprocess_params'])
        stage1 = ModularPipeline(**self.stage1).fit(train_df, target_col, context)
        stage2 = ModularPipeline(**self.stage2).fit(residual_frame, target_col, residual_context)
        return validate_state({'kind': 'two_stage_residual', 'stage1': stage1, 'stage2': stage2,
                               'postprocessor': postprocessor, 'residual_sample_count': len(positions)})

    def predict(self, eval_df, state, context=None):
        validate_state(state)
        residual_context = dict(context or {})
        actual_history = residual_context.get('history_df')
        stage2 = state['stage2']
        if (actual_history is not None and stage2['config']['history_config'] is not None
                and residual_context.get('history_enabled') is not False):
            residuals = stage2.get('feature_history') or stage2['history']
            clocks = _split_config(stage2['config'], {**stage2.get('history_rules', {}), **residual_context})
            residual_context['_feature_history_df'] = _residual_history(actual_history, pd.DataFrame(residuals),
                                                                        stage2['target_col'], clocks)
        prediction = _replay_member(eval_df, state['stage1'], context, self.stage1)
        prediction += _replay_member(eval_df, stage2, residual_context, self.stage2)
        return apply_postprocessor(prediction, state['postprocessor'])
