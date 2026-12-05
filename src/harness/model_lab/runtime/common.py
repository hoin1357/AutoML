"""Shared runtime contract and safe component allowlist."""

class SandboxError(RuntimeError):
    """The isolated runtime could not be started or completed."""


MAX_RESPONSE_BYTES = 384 * 1024 * 1024
# Single host-side allowlist shared with the candidate AST validator. registry and
# the host package initializer must never be mounted in the worker.
COMPONENT_EXPORTS = {
    'contracts': ('ComponentSpec', 'validate_state'),
    'features': ('extract_calendar_features', 'build_rolling_history_features'),
    'preprocessing': ('NumericPreprocessor', 'CategoricalPreprocessor', 'TabularPreprocessor'),
    'targets': ('apply_target_transform', 'invert_target_transform'),
    'objectives': ('validate_objective', 'validate_combination'),
    'estimators': ('make_standard_estimator',),
    'tuning': ('inner_split', 'inner_splits', 'tune_estimator', 'fit_estimator', 'predict_estimator'),
    'postprocessing': ('fit_postprocessor', 'apply_postprocessor'),
    'pipeline': ('ModularPipeline', 'fit_modular_pipeline', 'predict_modular_pipeline'),
    'ensembles': ('ConvexBlendEnsemble', 'TwoStageResidualPipeline'),
}

