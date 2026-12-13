"""Composable tabular pipeline; artifacts contain data and estimators, never hooks."""

import numpy as np
import pandas as pd

from .contracts import validate_state
from .estimators import make_standard_estimator
from .features import _history_at_origin, build_rolling_history_features
from .objectives import validate_combination
from .postprocessing import apply_postprocessor, fit_postprocessor
from ._prediction_view import prediction_views
from .preprocessing import TabularPreprocessor
from .targets import apply_target_transform, invert_target_transform
from .tuning import _validate_selection_metric, fit_estimator, inner_splits, predict_estimator, tune_estimator


def _anchor_values(features, frame, column, target=None, fallback=None):
    if column is None:
        return None, None
    values = np.asarray(features[column] if column in features else frame[column], dtype=float).copy()
    if np.isinf(values).any():
        raise ValueError('Anchor values cannot be infinite.')
    if fallback is None:
        fallback = float(np.nanmedian(values)) if np.isfinite(values).any() else float(np.median(target))
    return np.where(np.isnan(values), fallback, values), fallback


def _recency_weights(frame, decay, origin_col):
    if decay is None:
        return None
    if not origin_col:
        raise ValueError('recency_decay requires origin_col.')
    origins = pd.to_datetime(frame[origin_col], utc=True, errors='raise')
    if origins.isna().any():
        raise ValueError('Recency origins must not be missing.')
    # Equal origins receive equal weights, independent of input order.
    ranks = origins.rank(method='dense').to_numpy()
    return np.maximum(np.power(decay, ranks.max() - ranks), np.finfo(float).tiny)


def _split_config(config, context):
    clocks = {'origin_col', 'target_on_col', 'available_on_col', 'group_col'}
    result = {key: context[key] for key in clocks if context.get(key)}
    result.update({key: value for key, value in (config.get('history_config') or {}).items() if key in clocks})
    result.update(config.get('split_options') or {})
    return result


def _history_rules(config, context):
    split = _split_config(config, context)
    options = config.get('history_config') or {}
    rules = {key: split[key] for key in ('origin_col', 'target_on_col', 'available_on_col', 'group_col')
             if split.get(key)}
    for key in ('history_policy', 'history_enabled', 'history_max_origins', 'feature_available_on',
                'cohort_on_col', 'row_id_col'):
        if key in context:
            rules[key] = context[key]
    if context.get('auxiliary_target_cols'):
        # A custom fit may model an auxiliary label instead of the registered
        # primary one. Neither is visible to hooks, including inner-fold history.
        rules.update(target_col=context.get('target_col'), auxiliary_target_cols=list(context['auxiliary_target_cols']),
                     history_enabled=False)
    if 'history_max_origins' in options:
        rules.setdefault('history_max_origins', options['history_max_origins'])
    rules['strict_history'] = (rules.get('history_policy') == 'rolling_observed'
                               or options.get('strict_history') is True
                               or options.get('strict_history') is None and options.get('rolling_observed') is False)
    rules['feature_available_on'] = {**(options.get('feature_available_on') or {}),
                                     **(rules.get('feature_available_on') or {})}
    return rules


def _fold_context(frame, inner_train, config, context):
    rules = _history_rules(config, context)
    if rules.get('history_enabled') is False:
        return {**context, 'history_df': inner_train.iloc[:0], '_feature_history_df': None}
    if not rules.get('origin_col'):
        # A static fold has only its training rows as a label source.
        return {**context, 'history_df': inner_train, '_feature_history_df': None}
    if context.get('history_df') is not None:
        return context
    history = frame if rules.get('history_policy') == 'rolling_observed' else inner_train
    return {**context, 'history_df': history}


def _visible_frame(frame, target_col, rules):
    return next(prediction_views(
        frame, target_col=target_col, origin_col=rules.get('origin_col'), group_col=rules.get('group_col'),
        target_on_col=rules.get('target_on_col'), available_on_col=rules.get('available_on_col'),
        feature_available_on=rules['feature_available_on'],
        hidden_cols=(rules.get('cohort_on_col'), rules.get('row_id_col'), rules.get('target_col'),
                     *rules.get('auxiliary_target_cols', ())),
    ))


def _row_context(row, history, target_col, rules, context):
    if rules.get('history_enabled') is False:
        return {**context, 'history_df': None}
    origin_col = rules.get('origin_col')
    if history is None or not origin_col or origin_col not in row:
        return dict(context)
    origin = row[origin_col].iloc[0]
    visible = _history_at_origin(history, origin=origin, origin_col=origin_col,
                                 target_on_col=rules.get('target_on_col') or origin_col,
                                 available_on_col=rules.get('available_on_col'), target_col=target_col,
                                 feature_available_on=rules['feature_available_on'],
                                 history_max_origins=rules.get('history_max_origins'), strict=rules['strict_history'])
    return {**context, 'history_df': visible, 'history_cutoff': origin}


def _replay_runner(state, feature_hook=None, postprocess_hook=None):
    runner = ModularPipeline.__new__(ModularPipeline)
    runner.config = state['config']
    runner.feature_hook, runner.postprocess_hook = feature_hook, postprocess_hook
    return runner


def _pack_frame(frame):
    result = {}
    for col in frame:
        values = frame[col]
        if pd.api.types.is_datetime64_any_dtype(values):
            result[col] = values.astype(str).to_numpy(dtype=str)
        else:
            result[col] = values.astype(object).where(values.notna(), None).to_numpy()
    return result


def _feature_row(extra, index):
    """Normalize a single feature hook result without implicit row alignment."""
    if isinstance(extra, dict) and extra:
        if not all(isinstance(v, pd.Series) and v.index.equals(index) for v in extra.values()):
            raise ValueError('feature_hook series must use the input row index.')
        extra = pd.DataFrame(extra)
    if not isinstance(extra, pd.DataFrame) or len(extra) != 1 or not extra.columns.is_unique:
        raise ValueError('feature_hook must return one-row DataFrame with unique columns.')
    return extra.reset_index(drop=True)


class ModularPipeline:
    """Fit on training data, replay a pure-dict artifact on independent rows.

    feature_hook(row_frame, context) returns a single-row DataFrame or a dict
    of Series indexed like the input row. Each call sees one row without its
    target, so batch statistics cannot leak between rows.
    postprocess_hook(prediction, postprocess_state, context) similarly runs per row.
    Hooks must be deterministic and are provided again by candidate code at replay;
    closures/functions are never serialized. estimator_factory has the standard
    factory signature. Its result must satisfy validate_state's estimator contract.

    Context accepts split clocks, a history policy, feature publication clocks
    and an optional history_df. History is replayed independently at each origin.
    history_config uses build_rolling_history_features options. The default
    selection metric comes from the context objective when supplied.
    Calibration always uses held-out predictions from an internal training split.
    """

    def __init__(self, task, feature_cols, estimator_id='hist_gbdt', objective=None,
                 target_transform='identity', postprocess='none', param_grid=None,
                 history_config=None, feature_hook=None, estimator_factory=None,
                 postprocess_hook=None, *, seed=42, params=None, preprocessing=None,
                 postprocess_params=None, anchor_col=None, split_options=None, postprocess_steps=None,
                 recency_decay=None, selection_metric=None, early_stopping_rounds=None, execution_profile=None):
        validate_combination(task, estimator_id, objective, postprocess, custom_estimator=estimator_factory is not None)
        if 'mode' in (postprocess_params or {}):
            raise ValueError('Select the mode with postprocess, not postprocess_params.')
        if postprocess_steps is not None:
            if not isinstance(postprocess_steps, list) or any(not isinstance(step, dict) or 'mode' not in step for step in postprocess_steps):
                raise ValueError('postprocess_steps must be a list of mode dictionaries.')
            if postprocess != 'none' or postprocess_params:
                raise ValueError('Use postprocess_steps or the single postprocess options.')
            for step in postprocess_steps:
                validate_combination(task, estimator_id, objective, step['mode'], custom_estimator=estimator_factory is not None)
        if recency_decay is not None and (isinstance(recency_decay, bool) or not np.isfinite(recency_decay) or not 0 < recency_decay <= 1):
            raise ValueError('recency_decay must be between 0 (exclusive) and 1.')
        if early_stopping_rounds is not None and (type(early_stopping_rounds) is not int or early_stopping_rounds < 1
                                                 or estimator_id not in {'lightgbm', 'xgboost', 'catboost'}):
            raise ValueError('early_stopping_rounds requires a positive integer and a supported boosting model.')
        metric = selection_metric or (split_options or {}).get('selection_metric')
        if metric is not None:
            _validate_selection_metric(task, metric)
        if target_transform not in {'identity', 'log1p', 'sqrt1p', 'anchor_residual', 'anchor_log_ratio'}:
            raise ValueError('Unknown target transform.')
        if task != 'regression' and target_transform != 'identity':
            raise ValueError('Target transforms apply only to regression.')
        if target_transform in {'anchor_residual', 'anchor_log_ratio'} and not anchor_col:
            raise ValueError('Anchor transforms require anchor_col.')
        if not feature_cols or len(set(feature_cols)) != len(feature_cols):
            raise ValueError('feature_cols must be nonempty and unique.')
        self.config = dict(task=task, feature_cols=list(feature_cols), estimator_id=estimator_id,
                           objective=objective, target_transform=target_transform, postprocess=postprocess,
                           history_config=None if history_config is None else dict(history_config), seed=seed,
                           params=dict(params or {}), preprocessing=dict(preprocessing or {}),
                           postprocess_params=dict(postprocess_params or {}), anchor_col=anchor_col,
                           split_options=dict(split_options or {}),
                           postprocess_steps=None if postprocess_steps is None else [dict(step) for step in postprocess_steps],
                           recency_decay=recency_decay, selection_metric=selection_metric,
                           early_stopping_rounds=early_stopping_rounds, execution_profile=execution_profile)
        self.param_grid = param_grid
        self.feature_hook = feature_hook
        self.estimator_factory = estimator_factory
        self.postprocess_hook = postprocess_hook

    def _features(self, frame, target_col, history, context):
        rules = _history_rules(self.config, context)
        features = frame[self.config['feature_cols']].copy()
        if self.config['history_config'] is not None:
            options = {'target_col': target_col, **self.config['history_config']}
            for key in ('origin_col', 'target_on_col', 'available_on_col', 'group_col'):
                if key in rules:
                    options.setdefault(key, rules[key])
            if 'origin_col' in options:
                options.setdefault('target_on_col', options['origin_col'])
            options['feature_available_on'] = rules['feature_available_on']
            options['history_max_origins'] = rules.get('history_max_origins')
            options['strict_history'] = rules['strict_history']
            feature_history = context.get('_feature_history_df')
            extra = build_rolling_history_features(frame, history if feature_history is None else feature_history, **options)
            for col in extra:
                if col in features:
                    raise ValueError(f'Duplicate history feature: {col}.')
                features[col] = extra[col].to_numpy()
        if self.feature_hook:
            hook_context = {key: value for key, value in context.items() if key != '_feature_history_df'}
            rows = []
            for pos in range(len(frame)):
                row = frame.iloc[[pos]].copy()
                extra = self.feature_hook(row, _row_context(row, history, target_col, rules, hook_context))
                rows.append(_feature_row(extra, row.index))
            if rows:
                if any(list(row.columns) != list(rows[0].columns) for row in rows):
                    raise ValueError('feature_hook columns must be stable across rows.')
                extra = pd.concat(rows, ignore_index=True)
                if set(extra.columns) & set(features.columns):
                    raise ValueError('feature_hook must return new feature columns.')
                for col in extra:
                    features[col] = extra[col].to_numpy()
        return features

    def fit(self, train_df, target_col, context=None):
        context = dict(context or {})
        config = self.config
        rules = _history_rules(config, context)
        labels = {target_col, rules.get('target_col'), *rules.get('auxiliary_target_cols', ())} - {None}
        if labels.intersection(config['feature_cols']) or config['anchor_col'] in labels:
            raise ValueError('The target cannot be a direct feature or anchor.')
        if labels.intersection({rules.get('group_col'), rules.get('origin_col')}):
            raise ValueError('A target cannot be an inner split key.')
        if not len(train_df) or not train_df.columns.is_unique:
            raise ValueError('Training data must be nonempty with unique columns.')
        history = context.get('history_df')
        if history is None:
            history = train_df
        feature_history = context.get('_feature_history_df')
        if rules.get('history_enabled') is False:
            history = history.iloc[:0]
            context['_feature_history_df'] = feature_history = None
        visible_train = _visible_frame(train_df, target_col, rules)
        features = self._features(visible_train, target_col, history, context)
        anchor, anchor_fallback = _anchor_values(features, visible_train, config['anchor_col'], train_df[target_col])
        classes = None
        if config['task'] in {'binary', 'multiclass'}:
            if train_df[target_col].isna().any():
                raise ValueError('Classification labels must not be missing.')
            if context.get('classes') is None:
                classes, y = np.unique(train_df[target_col].to_numpy(), return_inverse=True)
            else:
                classes = np.asarray(context['classes'])
                if classes.ndim != 1 or len(set(classes)) != len(classes):
                    raise ValueError('Classification classes must be unique.')
                y = pd.Index(classes).get_indexer(train_df[target_col])
                if (y < 0).any():
                    raise ValueError('Training labels must belong to contract classes.')
            if len(classes) < 2 or config['task'] == 'binary' and len(classes) != 2:
                raise ValueError('Classification task has an invalid number of classes.')
        else:
            y = apply_target_transform(train_df[target_col], config['target_transform'],
                                       anchor)
        split_config = _split_config(config, context)
        selection_metric = config['selection_metric'] or split_config.get('selection_metric')
        split_config.pop('selection_metric', None)
        primary_metric = split_config.pop('primary_metric', None)
        capacity = split_config.pop('capacity', None)
        group_col = split_config.get('group_col')
        if config['task'] == 'ranking':
            group_col = split_config.get('origin_col') or group_col
        groups = train_df[group_col].to_numpy() if group_col else None
        row_id_col = context.get('row_id_col')
        row_ids = train_df[row_id_col].to_numpy() if row_id_col in train_df else None
        if config['task'] == 'ranking' and groups is None:
            raise ValueError('Ranking requires group_col for query groups.')
        steps = config['postprocess_steps']
        if steps is None:
            steps = [{'mode': config['postprocess'], **config['postprocess_params']}]
        needs_validation = (self.param_grid is not None or config['early_stopping_rounds'] is not None
                            or any(step['mode'] not in {'none', 'clip_bounds'} for step in steps))
        tuning = None
        best_params = config['params']
        if needs_validation:
            splits = inner_splits(train_df, target_col, task=config['task'], seed=config['seed'], **split_config)
            def fold_builder(train, valid):
                inner_train, inner_valid = train_df.iloc[train], train_df.iloc[valid]
                inner_context = _fold_context(train_df, inner_train, config, context)
                inner_history = inner_context['history_df']
                visible_inner_train = visible_train.iloc[train]
                visible_inner_valid = visible_train.iloc[valid]
                train_features = self._features(visible_inner_train, target_col, inner_history, inner_context)
                valid_features = self._features(visible_inner_valid, target_col, inner_history, inner_context)
                train_y, valid_y, invert = y[train], y[valid], None
                if config['task'] == 'regression':
                    train_anchor, fallback = _anchor_values(train_features, visible_inner_train, config['anchor_col'], inner_train[target_col])
                    valid_anchor, _ = _anchor_values(valid_features, visible_inner_valid, config['anchor_col'], fallback=fallback)
                    train_y = apply_target_transform(inner_train[target_col], config['target_transform'], train_anchor)
                    valid_y = apply_target_transform(inner_valid[target_col], config['target_transform'], valid_anchor)
                    invert = lambda values: invert_target_transform(values, config['target_transform'], valid_anchor)
                weights = _recency_weights(inner_train, config['recency_decay'], split_config.get('origin_col'))
                return train_features, valid_features, train_y, valid_y, invert, weights
            candidates = [config['params']] if self.param_grid is None else [
                {**config['params'], **candidate} for candidate in self.param_grid]
            tuning = tune_estimator(features, y, estimator_id=config['estimator_id'], task=config['task'],
                                    objective=config['objective'], candidates=candidates, splits=splits, seed=config['seed'],
                                    preprocessing=config['preprocessing'], groups=groups,
                                    estimator_factory=self.estimator_factory,
                                    classes=None if classes is None else np.arange(len(classes)),
                                    selection_metric=selection_metric, primary_metric=primary_metric, context=context,
                                    capacity=capacity, row_ids=row_ids, _fold_builder=fold_builder,
                                    split_frame=train_df, origin_col=split_config.get('origin_col'),
                                    group_col=split_config.get('group_col'), target_on_col=split_config.get('target_on_col'),
                                    available_on_col=split_config.get('available_on_col'),
                                    execution_profile=config['execution_profile'],
                                    early_stopping_rounds=config['early_stopping_rounds'])
            best_params = tuning['best_params']
        truth, prediction = [], []
        if tuning is not None:
            valid = tuning['validation_indices']
            prediction = tuning['validation_predictions_original']
            truth = y[valid]
            if config['task'] == 'regression':
                truth = train_df.iloc[valid][target_col].to_numpy(dtype=float)
        fitted_steps = []
        for step in steps:
            fitted = fit_postprocessor(truth, prediction, **step)
            fitted_steps.append(fitted)
            prediction = apply_postprocessor(prediction, fitted)
        postprocessor = ({'mode': 'chain', 'steps': fitted_steps} if config['postprocess_steps'] is not None else fitted_steps[0])
        processor = TabularPreprocessor(**config['preprocessing']).fit(features)
        factory = self.estimator_factory or make_standard_estimator
        factory_options = {} if self.estimator_factory is not None else {'execution_profile': config['execution_profile']}
        estimator = factory(config['estimator_id'], task=config['task'], objective=config['objective'],
                            seed=config['seed'], params=best_params, **factory_options)
        fit_estimator(estimator, processor.transform(features), y, task=config['task'], groups=groups,
                      sample_weight=_recency_weights(train_df, config['recency_decay'], split_config.get('origin_col')),
                      execution_profile=config['execution_profile'])
        history_needed = config['history_config'] is not None or bool(self.feature_hook and rules.get('origin_col'))
        state = {'config': config.copy(), 'target_col': target_col, 'feature_columns': list(features.columns),
                 'preprocessor': processor.state_, 'estimator': estimator, 'postprocessor': postprocessor,
                 'classes': classes, 'best_params': dict(best_params), 'tuning': tuning, 'anchor_fallback': anchor_fallback,
                 'requires_feature_hook': self.feature_hook is not None,
                 'requires_postprocess_hook': self.postprocess_hook is not None,
                 'history_rules': rules, 'history': _pack_frame(history) if history_needed else None,
                 'feature_history': _pack_frame(feature_history) if feature_history is not None else None}
        return validate_state(state)

    def predict(self, eval_df, state, context=None):
        context = dict(context or {})
        validate_state(state)
        if state['requires_feature_hook'] and self.feature_hook is None:
            raise ValueError('Replay requires the original feature_hook.')
        if state['requires_postprocess_hook'] and self.postprocess_hook is None:
            raise ValueError('Replay requires the original postprocess_hook.')
        # Artifact configuration owns replay, including when using the helper.
        runner = _replay_runner(state, self.feature_hook, self.postprocess_hook)
        config = state['config']
        context = {**state.get('history_rules', {}), **context}
        if not len(eval_df):
            return np.empty((0, len(state['classes']))) if config['task'] == 'multiclass' else np.empty(0)
        history = context.get('history_df')
        if history is None and state['history'] is not None:
            history = pd.DataFrame(state['history'])
        if context.get('_feature_history_df') is None and state.get('feature_history') is not None:
            context['_feature_history_df'] = pd.DataFrame(state['feature_history'])
        rules = _history_rules(config, context)
        if rules.get('history_enabled') is False:
            history = None if history is None else history.iloc[:0]
            context['_feature_history_df'] = None
        visible_eval = _visible_frame(eval_df, state['target_col'], rules)
        features = runner._features(visible_eval, state['target_col'], history, context)
        if list(features.columns) != state['feature_columns']:
            raise ValueError('Prediction feature columns differ from training.')
        transformed = TabularPreprocessor.from_state(state['preprocessor']).transform(features)
        prediction = predict_estimator(state['estimator'], transformed, task=config['task'],
                                       classes=None if state['classes'] is None else np.arange(len(state['classes'])),
                                       execution_profile=config.get('execution_profile'))
        if config['task'] == 'regression':
            anchor, _ = _anchor_values(features, visible_eval, config['anchor_col'], fallback=state.get('anchor_fallback'))
            prediction = invert_target_transform(prediction, config['target_transform'],
                                                  anchor)
        prediction = apply_postprocessor(prediction, state['postprocessor'])
        if self.postprocess_hook:
            values = []
            hook_context = {key: value for key, value in context.items() if key != '_feature_history_df'}
            for pos, prediction_row in enumerate(prediction):
                chunk = np.asarray([prediction_row], dtype=float)
                row = visible_eval.iloc[[pos]]
                visible_context = _row_context(row, history, state['target_col'], rules, hook_context)
                value = np.asarray(self.postprocess_hook(chunk.copy(), dict(state['postprocessor']), visible_context), dtype=float)
                if value.shape != chunk.shape:
                    raise ValueError('postprocess_hook must preserve prediction shape.')
                values.append(value[0])
            prediction = np.asarray(values, dtype=float)
        if not np.isfinite(prediction).all():
            raise ValueError('Pipeline predictions must be finite.')
        return prediction


def fit_modular_pipeline(train_df, target_col, context=None, **options):
    return ModularPipeline(**options).fit(train_df, target_col, context)


def predict_modular_pipeline(eval_df, state, context=None, *, feature_hook=None, postprocess_hook=None):
    return _replay_runner(state, feature_hook, postprocess_hook).predict(eval_df, state, context)
