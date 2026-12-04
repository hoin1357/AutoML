"""Metadata and portable-state contracts for the model component library."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    version: str
    category: str
    supported_tasks: tuple[str, ...]
    summary: str
    parameter_schema: dict
    required_libraries: tuple[str, ...]
    source_sha256: str
    source_relpath: str


def validate_state(state):
    """Reject frames, custom objects, callables and cycles in artifact containers.

    Estimators are trusted library instances, not arbitrary duck-typed objects.
    Their own fitted internals are owned by the corresponding ML library.
    """
    active = set()

    def visit(value):
        if value is None or type(value) in (str, int, float, bool):
            return
        if isinstance(value, np.generic):
            visit(value.item())
            return
        if isinstance(value, BaseEstimator) and type(value).__module__.split('.')[0] in {
            'sklearn', 'lightgbm', 'xgboost', 'catboost',
        }:
            return
        if isinstance(value, BaseEstimator) and type(value).__module__ == 'harness.model_lab.components.estimators':
            return
        if type(value).__module__.startswith('catboost.') and hasattr(value, 'get_params'):
            return
        if isinstance(value, (dict, list, tuple, np.ndarray)):
            if id(value) in active:
                raise ValueError('State contains a cycle.')
            active.add(id(value))
            if isinstance(value, dict):
                for key, item in value.items():
                    if type(key) not in (str, int, float, bool):
                        raise ValueError('State dictionary keys must be basic values.')
                    visit(item)
            elif isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    for item in value.flat:
                        visit(item)
            else:
                for item in value:
                    visit(item)
            active.remove(id(value))
            return
        raise ValueError(f'Unsupported state value: {type(value).__name__}.')

    if not isinstance(state, dict):
        raise ValueError('State must be a plain dictionary.')
    visit(state)
    return state
