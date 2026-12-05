"""Explicit, reversible regression target transforms."""

import numpy as np


def _values(values):
    result = np.asarray(values, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Target values must be finite.')
    return result


def _anchor(values, anchor):
    if anchor is None:
        raise ValueError('Anchor transforms require anchor values.')
    result = _values(anchor)
    if result.shape not in ((), values.shape):
        raise ValueError('Anchor shape must match values.')
    return result


def apply_target_transform(y, mode, anchor=None):
    y = _values(y)
    if mode == 'identity':
        return y.copy()
    if mode == 'log1p':
        if np.any(y <= -1):
            raise ValueError('log1p requires targets greater than -1.')
        return np.log1p(y)
    if mode == 'anchor_residual':
        return _values(y - _anchor(y, anchor))
    if mode == 'sqrt1p':
        if np.any(y < 0):
            raise ValueError('sqrt1p requires nonnegative targets.')
        return np.sqrt(y + 1)
    if mode == 'anchor_log_ratio':
        anchor = _anchor(y, anchor)
        if np.any(y < 0) or np.any(anchor < 0):
            raise ValueError('anchor_log_ratio requires nonnegative targets and anchors.')
        return np.log1p(y) - np.log1p(anchor)
    raise ValueError(f'Unknown target transform: {mode}.')


def invert_target_transform(pred, mode, anchor=None):
    pred = _values(pred)
    if mode == 'identity':
        return pred.copy()
    if mode == 'log1p':
        with np.errstate(over='ignore'):
            return _values(np.expm1(pred))
    if mode == 'anchor_residual':
        return _values(pred + _anchor(pred, anchor))
    if mode == 'sqrt1p':
        with np.errstate(over='ignore'):
            return _values(np.maximum(pred, 0) ** 2 - 1)
    if mode == 'anchor_log_ratio':
        anchor = _anchor(pred, anchor)
        if np.any(anchor < 0):
            raise ValueError('anchor_log_ratio requires nonnegative anchors.')
        with np.errstate(over='ignore'):
            return _values(np.expm1(pred + np.log1p(anchor)))
    raise ValueError(f'Unknown target transform: {mode}.')
