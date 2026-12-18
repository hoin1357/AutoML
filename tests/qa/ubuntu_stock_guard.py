"""Run stock imports and a small generated sanity fixture. Never a Studio E2E/score."""
import os
import sys
from pathlib import Path

MODEL = """
from sklearn.linear_model import LinearRegression

def fit(train_df, target_col, context):
    return LinearRegression().fit(train_df[['x']], train_df[target_col])

def predict(eval_df, state, context):
    return state.predict(eval_df[['x']])
"""


def _reason(exc):
    # Only emit local fixed classifications. Never echo arguments, paths or stderr.
    stderr = getattr(exc.__cause__, 'stderr', b'')
    if isinstance(stderr, bytes):
        msg = stderr.lower()
        if b'not permitted' in msg or b'permission denied' in msg:
            return 'guard_permission_denied'
        if b'unknown option' in msg:
            return 'installed_guard_option_unsupported'
    return 'guard_call_failed'


def main():
    if not sys.platform.startswith('linux') or os.geteuid() == 0:
        raise SystemExit('ordinary Linux user required')
    if os.getenv('HARNESS_KITCHEN_BACKEND') != 'linux_bwrap':
        raise SystemExit('linux_bwrap required')
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    from harness.model_lab._kitchen_sandbox import installed_runtime_modules, select_backend
    from harness.model_lab.kitchen import run_candidate
    import numpy as np
    import pandas as pd

    if select_backend() != 'linux_bwrap':
        raise SystemExit('wrong selected backend')
    modules = ('numpy', 'pandas', 'sklearn')
    try:
        installed = installed_runtime_modules(modules)
    except Exception as exc:
        raise SystemExit('protected_import: ' + _reason(exc)) from None
    if installed != modules:
        raise SystemExit('protected_import: required_module_unavailable')
    print('protected_import: passed', flush=True)
    train = pd.DataFrame({'x': [0., 1., 2., 3.], 'y': [1., 3., 5., 7.]})
    new_inputs = pd.DataFrame({'x': [4., 5.]})
    try:
        result = run_candidate(MODEL, train, new_inputs, 'y', {}, timeout=30, execution_profile='screen_fast')
    except Exception as exc:
        raise SystemExit('synthetic_fit_predict: ' + _reason(exc)) from None
    if (result.execution_profile != 'screen_fast' or result.model_bytes or
            np.shape(result.predictions) != (2,) or
            not np.allclose(result.predictions, [9., 11.], rtol=0, atol=1e-8)):
        raise SystemExit('synthetic_fit_predict: mismatch')
    print('synthetic_fit_predict: passed; no Studio, real data, LLM or independent evaluation')


if __name__ == '__main__':
    main()
