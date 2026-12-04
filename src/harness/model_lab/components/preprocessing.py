"""Train-fitted numeric and categorical preprocessing with portable dict states."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder

from .contracts import validate_state


class NumericPreprocessor:
    def __init__(self, *, scale=False, missing_indicators=True):
        self.scale = scale
        self.missing_indicators = missing_indicators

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
        scales[scales == 0] = 1.0
        self.state_ = validate_state({'columns': list(frame.columns), 'medians': medians,
                                     'means': means, 'scales': scales, 'indicators': self.missing_indicators})
        return self

    def transform(self, frame):
        state = self.state_
        values = self._array(frame[state['columns']])
        missing = ~np.isfinite(values)
        filled = (np.where(missing, state['medians'], values) - state['means']) / state['scales']
        return np.hstack([filled, missing.astype(float)]) if state['indicators'] else filled

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class CategoricalPreprocessor:
    def __init__(self, *, encoding='onehot', max_categories=64, sparse_output=False):
        if encoding not in {'onehot', 'frequency'}:
            raise ValueError('encoding must be onehot or frequency.')
        if type(max_categories) is not int or max_categories < 2:
            raise ValueError('max_categories must be an integer >= 2.')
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
        result = np.column_stack([values[col].map(state['frequencies'][col]).fillna(0).to_numpy(dtype=float)
                                  for col in state['columns']])
        return sparse.csr_matrix(result) if state['sparse'] else result

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)


class TabularPreprocessor:
    def __init__(self, *, numeric_cols=None, categorical_cols=None, scale=False,
                 encoding='onehot', max_categories=64, sparse_output=False):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.options = dict(scale=scale, encoding=encoding, max_categories=max_categories, sparse_output=sparse_output)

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
        num = NumericPreprocessor(scale=self.options['scale']).fit(frame[numeric])
        cat = CategoricalPreprocessor(**{k: v for k, v in self.options.items() if k != 'scale'}).fit(frame[categorical])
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
