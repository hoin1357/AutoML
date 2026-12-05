"""Training-internal OOF ensembles with portable states and independent-row replay."""

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .contracts import validate_state
from .objectives import validate_combination
from .pipeline import ModularPipeline, _split_config, predict_modular_pipeline
from .postprocessing import apply_postprocessor, fit_postprocessor
from .tuning import inner_splits, _selection_score


def _options(spec, task, seed, feature_cols=None):
    options = dict(spec)
    if options.get('task') not in (None, task):
        raise ValueError('Base model task must match ensemble task.')
    options.pop('target_col', None)
    options.update(task=task, seed=seed)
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


def _oof(frame, target_col, options, folds, context):
    predictions, positions = [], []
    for train, valid in folds:
        inner_train = frame.iloc[train]
        inner_context = {**context, 'history_df': inner_train}
        model = ModularPipeline(**options)
        state = model.fit(inner_train, target_col, inner_context)
        prediction = model.predict(frame.iloc[valid].drop(columns=target_col), state, inner_context)
        predictions.append(prediction)
        positions.append(valid)
    return np.concatenate(positions), np.concatenate(predictions)


def _blend(predictions, weights):
    # Explicit accumulation fixes operation order across batch and single-row replay.
    result = np.zeros_like(predictions[0], dtype=float)
    for weight, prediction in zip(weights, predictions):
        result += float(weight) * prediction
    return result


def _simplex_weights(predictions, score):
    count = len(predictions)
    uniform = np.full(count, 1 / count)
    def loss(weights):
        return score(_blend(predictions, weights))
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


class ConvexBlendEnsemble:
    """Fit 2..16 pipelines using aligned inner OOF predictions and simplex weights.

    specs are ModularPipeline option dictionaries including feature_cols. All
    base models see the same outer inner folds; each model's own tuning remains
    nested inside its training fold. Full-data refits happen after weight fitting.
    """

    def __init__(self, task, specs, *, seed=42, split_options=None, selection_metric=None,
                 postprocess='none', postprocess_params=None):
        if not 2 <= len(specs) <= 16:
            raise ValueError('ConvexBlendEnsemble requires 2..16 model specs.')
        self.specs = [_options(spec, task, seed) for spec in specs]
        validate_combination(task, self.specs[0]['estimator_id'], self.specs[0].get('objective'), postprocess)
        self.config = dict(task=task, seed=seed, split_options=dict(split_options or {}),
                           selection_metric=selection_metric, postprocess=postprocess,
                           postprocess_params=dict(postprocess_params or {}))

    def fit(self, train_df, target_col, context=None):
        config = self.config
        task = config['task']
        context = _context(train_df, target_col, task, context)
        shared_split = _shared_clocks(self.specs, context, config['split_options'])
        folds = _folds(train_df, target_col, task, config['seed'], self.specs[0], shared_split, context)
        predictions = []
        for spec in self.specs:
            positions, prediction = _oof(train_df, target_col, spec, folds, context)
            predictions.append(prediction)
        truth = train_df.iloc[positions][target_col].to_numpy()
        classes = context.get('classes')
        if classes is not None:
            truth = np.array([list(classes).index(value) for value in truth])
        split = _split_config(self.specs[0], context)
        split.update(shared_split)
        group_col = split.get('group_col') or (split.get('origin_col') if task == 'ranking' else None)
        groups = train_df.iloc[positions][group_col].to_numpy() if group_col else None
        metric = config['selection_metric'] or split.get('selection_metric') or {
            'regression': 'mae', 'binary': 'brier', 'multiclass': 'logloss', 'ranking': 'ndcg'}[task]
        def score(prediction):
            return _selection_score(truth, prediction, task=task, metric=metric, groups=groups,
                                    classes=None if classes is None else np.arange(len(classes)),
                                    capacity=split.get('capacity'))
        weights = _simplex_weights(predictions, score)
        postprocessor = fit_postprocessor(truth, _blend(predictions, weights), mode=config['postprocess'],
                                          **config['postprocess_params'])
        models = [ModularPipeline(**spec).fit(train_df, target_col, context) for spec in self.specs]
        return validate_state({'kind': 'convex_blend', 'config': config.copy(), 'models': models,
                               'blend_weights': weights.tolist(), 'postprocessor': postprocessor})

    def predict(self, eval_df, state, context=None):
        validate_state(state)
        predictions = [predict_modular_pipeline(eval_df, model, context) for model in state['models']]
        return apply_postprocessor(_blend(predictions, state['blend_weights']), state['postprocessor'])


class TwoStageResidualPipeline:
    """Fit a regression correction on stage-one OOF residuals, never fitted residuals.

    Chronological warm-up rows without OOF predictions are excluded from stage two.
    Stage one is refitted on all training rows. Stage two keeps the OOF residual
    training fit. Optional calibration uses another held-out stage-two split.
    """

    def __init__(self, feature_cols, stage1_spec, stage2_spec, *, seed=42,
                 postprocess='none', postprocess_params=None, split_options=None):
        self.stage1 = _options(stage1_spec, 'regression', seed, feature_cols)
        self.stage2 = _options(stage2_spec, 'regression', seed, feature_cols)
        validate_combination('regression', self.stage1['estimator_id'], self.stage1.get('objective'), postprocess)
        self.config = dict(seed=seed, postprocess=postprocess, postprocess_params=dict(postprocess_params or {}),
                           split_options=dict(split_options or {}))

    def fit(self, train_df, target_col, context=None):
        context = dict(context or {})
        config = self.config
        shared_split = _shared_clocks([self.stage1, self.stage2], context, config['split_options'])
        folds = _folds(train_df, target_col, 'regression', config['seed'], self.stage1, shared_split, context)
        positions, prediction = _oof(train_df, target_col, self.stage1, folds, context)
        residual_frame = train_df.iloc[positions].copy()
        truth = residual_frame[target_col].to_numpy(dtype=float)
        residual_frame[target_col] = truth - prediction
        residual_context = {**context, 'history_df': residual_frame}
        if config['postprocess'] in {'none', 'clip_bounds'}:
            postprocessor = fit_postprocessor([], [], mode=config['postprocess'], **config['postprocess_params'])
        else:
            # Cross-fit the whole two-stage learner. Splitting already-created residuals
            # would let calibration labels influence the first-stage residual models.
            calibration_truth, calibration_pred = [], []
            for train, valid in folds:
                inner_train = train_df.iloc[train]
                inner_context = {**context, 'history_df': inner_train}
                nested = TwoStageResidualPipeline(
                    list(dict.fromkeys([*self.stage1['feature_cols'], *self.stage2['feature_cols']])),
                    self.stage1, self.stage2, seed=config['seed'], split_options=shared_split)
                nested_state = nested.fit(inner_train, target_col, inner_context)
                calibration_pred.append(nested.predict(train_df.iloc[valid].drop(columns=target_col), nested_state, inner_context))
                calibration_truth.append(train_df.iloc[valid][target_col].to_numpy(dtype=float))
            postprocessor = fit_postprocessor(np.concatenate(calibration_truth), np.concatenate(calibration_pred),
                                              mode=config['postprocess'], **config['postprocess_params'])
        stage1 = ModularPipeline(**self.stage1).fit(train_df, target_col, context)
        stage2 = ModularPipeline(**self.stage2).fit(residual_frame, target_col, residual_context)
        return validate_state({'kind': 'two_stage_residual', 'stage1': stage1, 'stage2': stage2,
                               'postprocessor': postprocessor, 'residual_sample_count': len(positions)})

    def predict(self, eval_df, state, context=None):
        validate_state(state)
        # Stage two's stored history contains residuals; raw target history must not replace it.
        residual_context = {key: value for key, value in (context or {}).items() if key != 'history_df'}
        prediction = predict_modular_pipeline(eval_df, state['stage1'], context)
        prediction += predict_modular_pipeline(eval_df, state['stage2'], residual_context)
        return apply_postprocessor(prediction, state['postprocessor'])
