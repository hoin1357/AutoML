"""Safe public exports, also mounted as the isolated package's __init__.py."""

from .contracts import ComponentSpec, validate_state
from .features import extract_calendar_features, build_rolling_history_features
from .preprocessing import (
    NumericPreprocessor, CategoricalPreprocessor, TabularPreprocessor, FoldSafeTargetEncoder, fold_safe_target_encode,
)
from .targets import apply_target_transform, invert_target_transform
from .objectives import validate_objective, validate_combination
from .estimators import make_standard_estimator
from .tuning import inner_split, inner_splits, tune_estimator, fit_estimator, predict_estimator, tune_with_optuna
from .postprocessing import fit_postprocessor, apply_postprocessor
from .pipeline import ModularPipeline, fit_modular_pipeline, predict_modular_pipeline
from .ensembles import CandidateEnsemble, ConvexBlendEnsemble, TwoStageResidualPipeline

__all__ = [
    'ComponentSpec', 'validate_state', 'extract_calendar_features', 'build_rolling_history_features',
    'NumericPreprocessor', 'CategoricalPreprocessor', 'TabularPreprocessor', 'FoldSafeTargetEncoder', 'fold_safe_target_encode',
    'apply_target_transform', 'invert_target_transform', 'validate_objective', 'validate_combination',
    'make_standard_estimator', 'inner_split', 'tune_estimator', 'tune_with_optuna', 'fit_postprocessor', 'apply_postprocessor',
    'ModularPipeline', 'fit_modular_pipeline', 'predict_modular_pipeline',
    'fit_estimator', 'predict_estimator', 'inner_splits', 'ConvexBlendEnsemble', 'TwoStageResidualPipeline',
    'CandidateEnsemble',
]
