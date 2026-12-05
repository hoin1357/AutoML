"""Composable tabular pipeline; artifacts contain data and estimators, never hooks."""

import numpy as np
import pandas as pd

from .contracts import validate_state
from .estimators import make_standard_estimator
from .features import build_rolling_history_features
from .objectives import validate_combination
from .postprocessing import apply_postprocessor, fit_postprocessor
from .preprocessing import TabularPreprocessor
from .targets import apply_target_transform, invert_target_transform
from .tuning import fit_estimator, inner_split, predict_estimator, tune_estimator


def _pack_frame(frame):
    result = {}
    for col in frame:
        values = frame[col]
        if pd.api.types.is_datetime64_any_dtype(values):
            result[col] = values.astype(str).to_numpy(dtype=str)
        else:
            result[col] = values.astype(object).where(values.notna(), None).to_numpy()
    return result


class ModularPipeline:
    """Fit on training data, replay a pure-dict artifact on independent rows.

    feature_hook(row_frame, context) returns extra feature columns; it receives
    one row without its target, so batch statistics cannot leak between rows.
    postprocess_hook(prediction, postprocess_state, context) similarly runs per row.
    Hooks must be deterministic and are provided again by candidate code at replay;
    closures/functions are never serialized. estimator_factory has the standard
    factory signature. Its result must satisfy validate_state's estimator contract.

    context accepts origin_col, target_on_col, available_on_col, group_col and an
    optional history_df. history_config uses build_rolling_history_features options.
    Calibration always uses held-out predictions from an internal training split.
    """

    def __init__(self, task, feature_cols, estimator_id='hist_gbdt', objective=None,
                 target_transform='identity', postprocess='none', param_grid=None,
                 history_config=None, feature_hook=None, estimator_factory=None,
                 postprocess_hook=None, *, seed=42, params=None, preprocessing=None,
                 postprocess_params=None, anchor_col=None, split_options=None):
        validate_combination(task, estimator_id, objective, postprocess)
        if target_transform not in {'identity', 'log1p', 'anchor_residual'}:
            raise ValueError('Unknown target transform.')
        if task != 'regression' and target_transform != 'identity':
            raise ValueError('Target transforms apply only to regression.')
        if target_transform == 'anchor_residual' and not anchor_col:
            raise ValueError('anchor_residual requires anchor_col.')
        if not feature_cols or len(set(feature_cols)) != len(feature_cols):
            raise ValueError('feature_cols must be nonempty and unique.')
        self.config = dict(task=task, feature_cols=list(feature_cols), estimator_id=estimator_id,
                           objective=objective, target_transform=target_transform, postprocess=postprocess,
                           history_config=None if history_config is None else dict(history_config), seed=seed,
                           params=dict(params or {}), preprocessing=dict(preprocessing or {}),
                           postprocess_params=dict(postprocess_params or {}), anchor_col=anchor_col,
                           split_options=dict(split_options or {}))
        self.param_grid = param_grid
        self.feature_hook = feature_hook
        self.estimator_factory = estimator_factory
        self.postprocess_hook = postprocess_hook

    def _features(self, frame, target_col, history, context):
        features = frame[self.config['feature_cols']].copy()
        if self.config['history_config'] is not None:
            options = {'target_col': target_col, **self.config['history_config']}
            extra = build_rolling_history_features(frame, history, **options)
            for col in extra:
                if col in features:
                    raise ValueError(f'Duplicate history feature: {col}.')
                features[col] = extra[col].to_numpy()
        if self.feature_hook:
            safe = frame.drop(columns=[target_col], errors='ignore')
            rows = []
            for pos in range(len(safe)):
                extra = self.feature_hook(safe.iloc[[pos]].copy(), dict(context))
                if not isinstance(extra, pd.DataFrame) or len(extra) != 1 or not extra.columns.is_unique:
                    raise ValueError('feature_hook must return one-row DataFrame with unique columns.')
                rows.append(extra.reset_index(drop=True))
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
        if target_col in config['feature_cols'] or target_col == config['anchor_col']:
            raise ValueError('The target cannot be a direct feature or anchor.')
        if not len(train_df) or not train_df.columns.is_unique:
            raise ValueError('Training data must be nonempty with unique columns.')
        history = context.get('history_df', train_df)
        features = self._features(train_df, target_col, history, context)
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
                                       None if not config['anchor_col'] else train_df[config['anchor_col']])
        split_config = {key: context[key] for key in ('origin_col', 'target_on_col', 'available_on_col', 'group_col') if context.get(key)}
        split_config.update({key: value for key, value in (config['history_config'] or {}).items()
                             if key in {'origin_col', 'target_on_col', 'available_on_col', 'group_col'}})
        split_config.update(config['split_options'])
        group_col = split_config.get('group_col')
        if config['task'] == 'ranking' and not group_col:
            group_col = split_config.get('origin_col')
        groups = train_df[group_col].to_numpy() if group_col else None
        if config['task'] == 'ranking' and groups is None:
            raise ValueError('Ranking requires group_col for query groups.')
        needs_validation = self.param_grid is not None or config['postprocess'] not in {'none', 'clip_bounds'}
        tuning = None
        best_params = config['params']
        if needs_validation:
            split = inner_split(train_df, target_col, task=config['task'], seed=config['seed'], **split_config)
            candidates = [config['params']] if self.param_grid is None else [
                {**config['params'], **candidate} for candidate in self.param_grid]
            tuning = tune_estimator(features, y, estimator_id=config['estimator_id'], task=config['task'],
                                    objective=config['objective'], candidates=candidates, split=split, seed=config['seed'],
                                    preprocessing=config['preprocessing'], groups=groups,
                                    estimator_factory=self.estimator_factory,
                                    classes=None if classes is None else np.arange(len(classes)))
            best_params = tuning['best_params']
        if config['postprocess'] in {'none', 'clip_bounds'}:
            postprocessor = fit_postprocessor([], [], mode=config['postprocess'], **config['postprocess_params'])
        else:
            valid = tuning['validation_indices']
            prediction = tuning['validation_predictions']
            truth = y[valid]
            if config['task'] == 'regression':
                anchor = None if not config['anchor_col'] else train_df.iloc[valid][config['anchor_col']]
                prediction = invert_target_transform(prediction, config['target_transform'], anchor)
                truth = train_df.iloc[valid][target_col].to_numpy(dtype=float)
            postprocessor = fit_postprocessor(truth, prediction, mode=config['postprocess'], **config['postprocess_params'])
        processor = TabularPreprocessor(**config['preprocessing']).fit(features)
        factory = self.estimator_factory or make_standard_estimator
        estimator = factory(config['estimator_id'], task=config['task'], objective=config['objective'],
                            seed=config['seed'], params=best_params)
        fit_estimator(estimator, processor.transform(features), y, task=config['task'], groups=groups)
        state = {'config': config.copy(), 'target_col': target_col, 'feature_columns': list(features.columns),
                 'preprocessor': processor.state_, 'estimator': estimator, 'postprocessor': postprocessor,
                 'classes': classes, 'best_params': dict(best_params), 'tuning': tuning,
                 'requires_feature_hook': self.feature_hook is not None,
                 'requires_postprocess_hook': self.postprocess_hook is not None,
                 'history': _pack_frame(history) if config['history_config'] is not None else None}
        return validate_state(state)

    def predict(self, eval_df, state, context=None):
        context = dict(context or {})
        validate_state(state)
        if state['requires_feature_hook'] and self.feature_hook is None:
            raise ValueError('Replay requires the original feature_hook.')
        if state['requires_postprocess_hook'] and self.postprocess_hook is None:
            raise ValueError('Replay requires the original postprocess_hook.')
        # Artifact configuration owns replay, including when using the helper.
        runner = ModularPipeline(**state['config'], feature_hook=self.feature_hook,
                                 postprocess_hook=self.postprocess_hook)
        config = state['config']
        if not len(eval_df):
            return np.empty((0, len(state['classes']))) if config['task'] == 'multiclass' else np.empty(0)
        history = context.get('history_df')
        if history is None and state['history'] is not None:
            history = pd.DataFrame(state['history'])
        features = runner._features(eval_df, state['target_col'], history, context)
        if list(features.columns) != state['feature_columns']:
            raise ValueError('Prediction feature columns differ from training.')
        transformed = TabularPreprocessor.from_state(state['preprocessor']).transform(features)
        prediction = predict_estimator(state['estimator'], transformed, task=config['task'],
                                       classes=None if state['classes'] is None else np.arange(len(state['classes'])))
        if config['task'] == 'regression':
            prediction = invert_target_transform(prediction, config['target_transform'],
                                                  None if not config['anchor_col'] else eval_df[config['anchor_col']])
        prediction = apply_postprocessor(prediction, state['postprocessor'])
        if self.postprocess_hook:
            values = []
            for row in prediction:
                chunk = np.asarray([row], dtype=float)
                value = np.asarray(self.postprocess_hook(chunk.copy(), dict(state['postprocessor']), dict(context)), dtype=float)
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
    return ModularPipeline(**state['config'], feature_hook=feature_hook,
                           postprocess_hook=postprocess_hook).predict(eval_df, state, context)
