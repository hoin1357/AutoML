"""Shared runtime contract and safe component allowlist."""

from contextlib import contextmanager
from contextvars import ContextVar
import os


SANDBOX_ERROR_MESSAGES = {
    "kitchen_timeout": "The candidate exceeded its kitchen timeout.",
    "kitchen_timeout_or_resource_limit": "The candidate exceeded its kitchen timeout or resource limit.",
    "kitchen_response_too_large": "The kitchen response exceeded its size limit.",
    "kitchen_worker_failed": "The isolated kitchen worker failed.",
    "kitchen_sandbox_error": "The isolated kitchen could not run the candidate.",
}


class SandboxError(RuntimeError):
    """The isolated runtime could not be started or completed."""

    def __init__(self, message=None, *, reason_code="kitchen_sandbox_error"):
        self.reason_code = reason_code
        self.safe_message = SANDBOX_ERROR_MESSAGES[reason_code]
        super().__init__(self.safe_message if message is None else message)


MAX_RESPONSE_BYTES = 384 * 1024 * 1024
DEFAULT_WORKER_TIMEOUT_SECONDS = 120.0
DEFAULT_WORKER_THREADS = 8
OFFICIAL_REPRODUCIBLE = "official_reproducible"
SCREEN_FAST = "screen_fast"
_THREAD_BUDGET = ContextVar("model_lab_worker_thread_budget", default=None)


@contextmanager
def worker_thread_budget(limit: int):
    """Cap this project's workers without changing other runs or the process environment."""
    if type(limit) is not int or limit < 1:
        raise ValueError("The worker thread budget must be a positive integer.")
    previous = _THREAD_BUDGET.get()
    token = _THREAD_BUDGET.set(limit if previous is None else min(limit, previous))
    try:
        yield
    finally:
        _THREAD_BUDGET.reset(token)


def worker_cpu_offset():
    """Keep the selected CPUs stable within a host process and split independent runs."""
    pid = os.getpid()
    # Windows PIDs are often multiples of four. Mix in the higher bits.
    return (pid ^ (pid >> 2)) % (os.cpu_count() or 1)


def worker_thread_environment(execution_profile=OFFICIAL_REPRODUCIBLE):
    """Set numerical pool limits before the worker imports any ML libraries."""
    if execution_profile not in (OFFICIAL_REPRODUCIBLE, SCREEN_FAST):
        raise ValueError("execution_profile must be official_reproducible or screen_fast.")
    if hasattr(os, "process_cpu_count"):
        cpu_count = os.process_cpu_count() or 1
    elif hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0)) or 1
    else:
        cpu_count = os.cpu_count() or 1
    default = min(DEFAULT_WORKER_THREADS, cpu_count)
    try:
        requested = int(os.environ.get("HARNESS_WORKER_THREADS", default))
    except ValueError:
        requested = default
    threads = max(1, min(requested, cpu_count, _THREAD_BUDGET.get() or cpu_count))
    return dict.fromkeys((
        "MODEL_LAB_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
    ), str(threads))


# Single host-side allowlist shared with the candidate AST validator. registry and
# the host package initializer must never be mounted in the worker.
COMPONENT_EXPORTS = {
    'contracts': ('ComponentSpec', 'validate_state'),
    'features': ('extract_calendar_features', 'build_rolling_history_features'),
    'preprocessing': ('NumericPreprocessor', 'CategoricalPreprocessor', 'TabularPreprocessor', 'FoldSafeTargetEncoder',
                      'fold_safe_target_encode'),
    'targets': ('apply_target_transform', 'invert_target_transform'),
    'objectives': ('validate_objective', 'validate_combination'),
    'estimators': ('make_standard_estimator',),
    'tuning': ('inner_split', 'inner_splits', 'tune_estimator', 'fit_estimator', 'predict_estimator', 'tune_with_optuna'),
    'postprocessing': ('fit_postprocessor', 'apply_postprocessor'),
    'pipeline': ('ModularPipeline', 'fit_modular_pipeline', 'predict_modular_pipeline'),
    'ensembles': ('ConvexBlendEnsemble', 'TwoStageResidualPipeline', 'CandidateEnsemble'),
}

# These helpers are loaded by the trusted worker and are absent from the candidate import allowlist.
COMPONENT_INTERNAL_MODULES = ('_calibration', '_importance', '_prediction_view')

