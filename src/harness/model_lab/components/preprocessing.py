"""Train-fitted numeric and categorical preprocessing with portable dict states."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .contracts import validate_state


class NumericPreprocessor:
    def __init__(self, *, scale=False, missing_indicators=True, impute='median'):
        if impute not in {'median', 'none'}:
            raise ValueError('impute must be median or none.')
        self.scale = scale
        self.missing_indicators = missing_indicators
        self.impute = impute

    @staticmethod
    def _array(frame):
        return frame.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float, na_value=np.nan, copy=True)

    def fit(self, frame):
        values = self._array(frame)
        values[~np.isfinite(values)] = np.nan
        medians = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0.0 for col in values.T])
        filled = np.where(np.isnan(values), medians, values)
        means = filled.mean(axis=0) if self.scale else np.zeros(values.shape[1])
        scales = filled.std(axis=0) if self.scale else np.ones(values.shape[1])
        if self.scale and self.impute == 'none':
            means = np.array([np.nanmean(col) if np.isfinite(col).any() else 0.0 for col in values.T])
            scales = np.array([np.nanstd(col) if np.isfinite(col).any() else 1.0 for col in values.T])
        scales[scales == 0] = 1.0
        self.state_ = validate_state({'columns': list(frame.columns), 'medians': medians,
                                     'means': means, 'scales': scales, 'indicators': self.missing_indicators,
                                     'impute': self.impute})
        return self

    def transform(self, frame):
        state = self.state_
        values = self._array(frame[state['columns']])
        missing = ~np.isfinite(values)
        replacement = state['medians'] if state.get('impute', 'median') == 'median' else np.nan
        filled = (np.where(missing, replacement, values) - state['means']) / state['scales']
        return np.hstack([filled, missing.astype(float)]) if state['indicators'] else filled

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class CategoricalPreprocessor:
    def __init__(self, *, encoding='onehot', max_categories=64, sparse_output=False):
        if encoding not in {'onehot', 'frequency', 'ordinal'}:
            raise ValueError('encoding must be onehot, frequency or ordinal.')
        if max_categories is not None and (type(max_categories) is not int or max_categories < 2):
            raise ValueError('max_categories must be None or an integer >= 2.')
        self.encoding = encoding
        self.max_categories = max_categories
        self.sparse_output = sparse_output

    @staticmethod
    def _strings(frame):
        # Reserve an unambiguous missing token; real strings receive a prefix.
        return frame.apply(lambda col: col.map(lambda value: 'missing:' if pd.isna(value) else f'value:{value}'))

    def fit(self, frame):
        values = self._strings(frame)
        encoder = None
        frequencies = {}
        if len(frame.columns):
            if self.encoding == 'onehot':
                encoder = OneHotEncoder(handle_unknown='ignore', max_categories=self.max_categories,
                                        sparse_output=self.sparse_output, dtype=np.float64).fit(values)
            elif self.encoding == 'ordinal':
                values = values.mask(frame.isna(), np.nan)
                # Include missing in every learned vocabulary, even when training has none.
                categories = [np.array([*sorted(values[col].dropna().unique()), np.nan], dtype=object)
                              for col in values]
                encoder = OrdinalEncoder(categories=categories, handle_unknown='use_encoded_value',
                                         unknown_value=-1, encoded_missing_value=-2,
                                         max_categories=self.max_categories).fit(values)
            else:
                frequencies = {col: values[col].value_counts(normalize=True).to_dict() for col in frame.columns}
        self.state_ = validate_state({'columns': list(frame.columns), 'encoding': self.encoding,
                                     'encoder': encoder, 'frequencies': frequencies, 'sparse': self.sparse_output})
        return self

    def transform(self, frame):
        state = self.state_
        values = self._strings(frame[state['columns']])
        if not state['columns']:
            return sparse.csr_matrix((len(frame), 0)) if state['sparse'] else np.empty((len(frame), 0))
        if state['encoding'] == 'onehot':
            return state['encoder'].transform(values)
        if state['encoding'] == 'ordinal':
            result = state['encoder'].transform(values.mask(frame[state['columns']].isna(), np.nan))
            return sparse.csr_matrix(result) if state['sparse'] else result
        result = np.column_stack([values[col].map(state['frequencies'][col]).fillna(0).to_numpy(dtype=float)
                                  for col in state['columns']])
        return sparse.csr_matrix(result) if state['sparse'] else result

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class FoldSafeTargetEncoder:
    """Smoothed category means for numeric targets, with out-of-fold training values.

    Pass only categorical feature columns. Targets, clocks and groups are aligned
    by position. For chronological data use ``prediction_at`` and at least one
    of ``target_on`` and ``label_known_at``. Training encodings use observations
    from earlier origins whose events have occurred and whose labels are available
    at the row's origin. Without an event clock, use publication as a conservative
    event bound. ``rolling_observed=True`` requires earlier publication, matching
    the referee's rolling history policy.

    Use ``fit_transform`` for training rows and ``transform`` for evaluation rows.
    The frozen inference mapping retains only aggregates from the supplied fit fold.
    Chronological inference must supply prediction clocks after that fold matures.
    """

    def __init__(self, *, smoothing=10.0, cold_start=0.0, n_splits=5, seed=42):
        self.smoothing = float(smoothing)
        self.cold_start = float(cold_start)
        if not np.isfinite(self.smoothing) or self.smoothing < 0 or not np.isfinite(self.cold_start):
            raise ValueError('Target encoding needs nonnegative finite smoothing and a finite cold_start.')
        if type(n_splits) is not int or n_splits < 2:
            raise ValueError('n_splits must be an integer >= 2.')
        self.n_splits = n_splits
        self.seed = seed

    @staticmethod
    def _values(frame):
        if not frame.columns.is_unique:
            raise ValueError('Target encoding needs unique feature columns.')
        return CategoricalPreprocessor._strings(frame.astype(object))

    @staticmethod
    def _targets(frame, y):
        targets = np.asarray(y, dtype=float)
        if targets.shape != (len(frame),) or not len(frame) or not np.isfinite(targets).all():
            raise ValueError('Target encoding needs nonempty, finite targets aligned with feature rows.')
        return targets

    @staticmethod
    def _clock(values, size, name):
        if np.ndim(values) != 1 or len(values) != size:
            raise ValueError(f'{name} must match target encoding rows.')
        dates = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors='raise', format='mixed'))
        if dates.hasnans:
            raise ValueError(f'{name} must contain nonmissing timestamps.')
        return dates.as_unit('ns').asi8

    def _timing(self, size, prediction_at, target_on, label_known_at, rolling_observed):
        if type(rolling_observed) is not bool:
            raise ValueError('rolling_observed must be boolean.')
        if prediction_at is None and target_on is None and label_known_at is None and not rolling_observed:
            return None
        if prediction_at is None or (target_on is None and label_known_at is None):
            raise ValueError('Chronological target encoding needs prediction_at and target_on or label_known_at.')
        origins = self._clock(prediction_at, size, 'prediction_at')
        events = None if target_on is None else self._clock(target_on, size, 'target_on')
        published = events if label_known_at is None else self._clock(label_known_at, size, 'label_known_at')
        events = published if events is None else events
        strictly_before = np.maximum(origins, events)
        if rolling_observed:
            strictly_before = np.maximum(strictly_before, published)
        # A strict clock at Timestamp.max can never mature on a representable origin.
        positions = np.flatnonzero(strictly_before < np.iinfo(np.int64).max)
        ready = np.maximum(strictly_before[positions] + 1, published[positions])
        order = np.argsort(ready, kind='stable')
        ready_at = max(int(strictly_before.max()) + 1, int(published.max()))
        return origins, positions[order], ready[order], ready_at

    def _mappings(self, values, targets):
        prior = float(targets.mean())
        mappings = {}
        for column in values:
            stats = pd.Series(targets).groupby(values[column].to_numpy(), sort=False).agg(['size', 'mean'])
            weight = stats['size'] / (stats['size'] + self.smoothing)
            mappings[column] = (weight * stats['mean'] + (1 - weight) * prior).to_dict()
        return prior, mappings

    @staticmethod
    def _apply(values, prior, mappings):
        result = np.empty(values.shape, dtype=float)
        for position, column in enumerate(values):
            result[:, position] = values[column].map(mappings[column]).fillna(prior).to_numpy(dtype=float)
        return result

    def _fit_state(self, values, targets, timing):
        prior, mappings = self._mappings(values, targets)
        return validate_state({'columns': list(values.columns), 'prior': prior, 'mappings': mappings,
                               'ready_at': None if timing is None else timing[-1]})

    def fit(self, frame, y, *, prediction_at=None, target_on=None, label_known_at=None, rolling_observed=False):
        """Fit a frozen mapping for evaluation rows outside the training fold."""
        values, targets = self._values(frame), self._targets(frame, y)
        timing = self._timing(len(values), prediction_at, target_on, label_known_at, rolling_observed)
        self.state_ = self._fit_state(values, targets, timing)
        return self

    @classmethod
    def from_state(cls, state):
        encoder = cls()
        encoder.state_ = validate_state(state)
        return encoder

    def transform(self, frame, *, prediction_at=None):
        state = self.state_
        if state['ready_at'] is not None:
            origins = self._clock(prediction_at, len(frame), 'prediction_at')
            if len(origins) and int(origins.min()) < state['ready_at']:
                raise ValueError('Prediction origin is before the fitted target encoding history matures.')
        values = self._values(frame[state['columns']])
        return self._apply(values, state['prior'], state['mappings'])

    def _chronological(self, values, targets, timing):
        origins, ready_rows, ready_times, _ = timing
        keys = values.to_numpy(dtype=object)
        stats = [{} for _ in values]
        ordered_origins = np.argsort(origins, kind='stable')
        ends = np.searchsorted(ready_times, origins, side='right')
        result = np.empty(values.shape, dtype=float)
        end, total = 0, 0.0
        for row in ordered_origins:
            stop = ends[row]
            for matured in ready_rows[end:stop]:
                outcome = targets[matured]
                total += outcome
                for category, column in zip(keys[matured], stats):
                    count, subtotal = column.get(category, (0, 0.0))
                    column[category] = count + 1, subtotal + outcome
            end = stop
            prior = total / end if end else self.cold_start
            for position, (category, column) in enumerate(zip(keys[row], stats)):
                count, subtotal = column.get(category, (0, 0.0))
                weight = count / (count + self.smoothing) if count else 0.0
                result[row, position] = weight * (subtotal / count if count else 0.0) + (1 - weight) * prior
        return result

    def _static(self, values, targets, splits, groups):
        group_ids = None
        if groups is not None:
            group_values = np.asarray(groups, dtype=object)
            if group_values.shape != (len(values),):
                raise ValueError('Target encoding groups must match feature rows.')
            group_ids, unique_groups = pd.factorize(group_values, use_na_sentinel=False)
        if splits is None:
            folds = min(self.n_splits, len(values) if group_ids is None else len(unique_groups))
            if folds < 2:
                raise ValueError('Out-of-fold target encoding needs at least two rows or groups.')
            splitter = (KFold(folds, shuffle=True, random_state=self.seed) if group_ids is None
                        else GroupKFold(folds))
            splits = splitter.split(values, groups=group_ids)
        result = np.empty(values.shape, dtype=float)
        seen = np.zeros(len(values), dtype=bool)
        for train, valid in splits:
            train, valid = np.asarray(train), np.asarray(valid)
            for positions in (train, valid):
                if (positions.ndim != 1 or not len(positions) or positions.dtype.kind not in 'iu'
                        or positions.min() < 0 or positions.max() >= len(values)
                        or np.unique(positions).size != positions.size):
                    raise ValueError('Target encoding split positions must be unique, nonempty and in range.')
            if np.intersect1d(train, valid).size or seen[valid].any():
                raise ValueError('Target encoding splits must hold out each row once without train overlap.')
            if group_ids is not None and np.intersect1d(group_ids[train], group_ids[valid]).size:
                raise ValueError('Target encoding groups must not overlap between training and validation.')
            prior, mappings = self._mappings(values.iloc[train], targets[train])
            result[valid] = self._apply(values.iloc[valid], prior, mappings)
            seen[valid] = True
        if not seen.all():
            raise ValueError('Target encoding splits must hold out every row exactly once.')
        return result

    def fit_transform(self, frame, y, *, prediction_at=None, target_on=None, label_known_at=None,
                      rolling_observed=False, splits=None, groups=None):
        """Encode training rows safely and retain an inference mapping for the fold.

        Static splits may be provided as positional training/validation index
        pairs. By default use seeded KFold or GroupKFold when groups are supplied.
        Chronological rows with no matured history use ``cold_start``.
        """
        values, targets = self._values(frame), self._targets(frame, y)
        timing = self._timing(len(values), prediction_at, target_on, label_known_at, rolling_observed)
        if timing is None:
            result = self._static(values, targets, splits, groups)
        else:
            if splits is not None or groups is not None:
                raise ValueError('Chronological target encoding uses clocks without static splits or groups.')
            result = self._chronological(values, targets, timing)
        self.state_ = self._fit_state(values, targets, timing)
        return result


def fold_safe_target_encode(frame, y, *, smoothing=10.0, cold_start=0.0, n_splits=5, seed=42,
                            prediction_at=None, target_on=None, label_known_at=None,
                            rolling_observed=False, splits=None, groups=None):
    """Return safe training encodings and a frozen inference mapping.

    For static data, each row is encoded with its inner validation fold held
    out. For time data, pass the origin and event or publication clocks to
    encode each row from earlier, mature observations. If used inside an outer
    training split, pass only that split's training rows. Replay the state with
    ``FoldSafeTargetEncoder.from_state(state).transform(eval_frame)`` and pass
    ``prediction_at`` to replay chronological encodings.
    """
    encoder = FoldSafeTargetEncoder(smoothing=smoothing, cold_start=cold_start, n_splits=n_splits, seed=seed)
    encoded = encoder.fit_transform(
        frame, y, prediction_at=prediction_at, target_on=target_on, label_known_at=label_known_at,
        rolling_observed=rolling_observed, splits=splits, groups=groups,
    )
    return encoded, encoder.state_


class TabularPreprocessor:
    def __init__(self, *, numeric_cols=None, categorical_cols=None, scale=False,
                 encoding='onehot', max_categories=64, sparse_output=False, impute='median', missing_indicators=True):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.options = dict(scale=scale, encoding=encoding, max_categories=max_categories, sparse_output=sparse_output,
                            impute=impute, missing_indicators=missing_indicators)

    def fit(self, frame):
        if not len(frame) or not frame.columns.is_unique:
            raise ValueError('Preprocessing needs nonempty training rows and unique columns.')
        numeric = self.numeric_cols
        categorical = self.categorical_cols
        if numeric is None:
            numeric = [col for col in frame if col not in (categorical or []) and pd.api.types.is_numeric_dtype(frame[col])]
        if categorical is None:
            categorical = [col for col in frame if col not in numeric]
        numeric, categorical = list(numeric), list(categorical)
        if set(numeric) & set(categorical) or len(set(numeric + categorical)) != len(numeric + categorical):
            raise ValueError('Numeric and categorical columns must be distinct.')
        numeric_options = {'scale', 'impute', 'missing_indicators'}
        num = NumericPreprocessor(**{k: v for k, v in self.options.items() if k in numeric_options}).fit(frame[numeric])
        cat = CategoricalPreprocessor(**{k: v for k, v in self.options.items() if k not in numeric_options}).fit(frame[categorical])
        self.state_ = validate_state({'numeric': num.state_, 'categorical': cat.state_, 'sparse': self.options['sparse_output']})
        return self

    @classmethod
    def from_state(cls, state):
        instance = cls()
        instance.state_ = validate_state(state)
        return instance

    def transform(self, frame):
        num, cat = NumericPreprocessor(), CategoricalPreprocessor()
        num.state_, cat.state_ = self.state_['numeric'], self.state_['categorical']
        numeric, categorical = num.transform(frame), cat.transform(frame)
        if self.state_['sparse']:
            return sparse.hstack([numeric, categorical], format='csr')
        return np.hstack([numeric, categorical])

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)
