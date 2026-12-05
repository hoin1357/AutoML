import json
import subprocess
from types import SimpleNamespace

import pytest

from harness.model_lab import _kitchen_sandbox as sandbox


def _candidate_with(statement):
    return statement + '\ndef fit(train_df, target_col, context):\n    return {}\n' \
        'def predict(eval_df, state, context):\n    return [0.] * len(eval_df)\n'


def test_resource_ceilings_and_timeout_defaults():
    import inspect
    from harness.model_lab import kitchen, _kitchen_worker
    from harness.model_lab.runtime import common, linux, windows
    assert kitchen._MAX_MODEL_BYTES == _kitchen_worker._MAX_MODEL_BYTES == 256 * 1024**2
    assert common.MAX_RESPONSE_BYTES == _kitchen_worker.MAX_RESPONSE_BYTES == 384 * 1024**2
    assert linux.MAX_RESPONSE_BYTES == windows.MAX_RESPONSE_BYTES == common.MAX_RESPONSE_BYTES
    assert inspect.signature(windows.run_windows_worker).parameters['memory_limit_bytes'].default == 8 * 1024**3
    for function in (kitchen.run_candidate, kitchen.run_candidate_batches,
                     kitchen.predict_frozen, kitchen.predict_frozen_batches):
        assert inspect.signature(function).parameters['timeout'].default == 600


@pytest.mark.parametrize('module', [
    'warnings', 'copy', 'dataclasses', 'enum', 'bisect', 'heapq', 'operator', 'decimal', 'fractions',
])
def test_safe_stdlib_imports(module):
    from harness.model_lab.kitchen import validate_candidate
    validate_candidate(_candidate_with(f'import {module}'))


@pytest.mark.parametrize('method', ['__init__', '__call__', '__len__', '__repr__', '__str__', '__getitem__', '__eq__'])
def test_safe_dunder_definitions_and_private_helpers(method):
    from harness.model_lab.kitchen import validate_candidate
    validate_candidate(_candidate_with(
        f'class Model:\n    def {method}(self, *args):\n        return 1\n'
        'def _helper(value):\n    return value\nvalue = _helper(1)\n'))


@pytest.mark.parametrize('statement', [
    'import os', 'import subprocess', 'import socket',
    *[f'value = {name}' for name in ('getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars',
                                   'dir', 'eval', 'exec', 'compile', 'open', '__import__', 'type', 'format')],
    *[f'value = item.{name}' for name in ('__class__', '__subclasses__', '__dict__', '__globals__')],
    'import harness.model_lab.components as kit\nvalue = kit._worker_init',
    'import numpy as np\nvalue = np._private',
    'import operator\nvalue = operator.attrgetter("__class__")(1)',
    'from operator import attrgetter as safe',
    'import operator\nvalue = operator.methodcaller("format", 1)("{0.__class__}")',
    'from operator import methodcaller as safe',
    'class Model:\n    def __getattribute__(self, name):\n        return 1',
    'value = "{0.__class__}".format(1)',
])
def test_expanded_imports_preserve_security_blocks(statement):
    from harness.model_lab.kitchen import KitchenSecurityError, validate_candidate
    with pytest.raises(KitchenSecurityError):
        validate_candidate(_candidate_with(statement))


def test_windows_memory_override_is_forwarded(monkeypatch):
    from harness.model_lab.runtime import windows
    limits = []
    monkeypatch.setattr(windows, '_run', lambda source, payload, timeout, limit: limits.append(limit) or b'ok')
    assert windows.run_windows_worker(b'', 1) == b'ok'
    assert windows.run_windows_worker(b'', 1, memory_limit_bytes=128 * 1024**2) == b'ok'
    assert limits == [8 * 1024**3, 128 * 1024**2]


@pytest.mark.parametrize('error_name', [
    'IndexError', 'KeyError', 'ValueError', 'TypeError', 'AttributeError', 'ZeroDivisionError',
    'RuntimeError', 'ImportError', 'NameError', 'FloatingPointError', 'MemoryError', 'LinAlgError', 'NotFittedError',
])
def test_common_errors_return_only_sanitized_candidate_frames(error_name):
    import builtins
    import numpy as np
    from sklearn.exceptions import NotFittedError
    from harness.model_lab import kitchen, _kitchen_worker
    error_type = {'LinAlgError': np.linalg.LinAlgError, 'NotFittedError': NotFittedError}.get(error_name)
    error_type = error_type or getattr(builtins, error_name)
    source = 'def fail(value):\n    raise problem(value)\nfail(secret)\n'
    try:
        exec(compile(source, 'candidate_pipeline.py', 'exec'),
             {'problem': error_type, 'secret': 'raw_category sk-proj-secret C:/private/data'})
    except Exception as error:
        metadata = _kitchen_worker._failure_metadata(error)
    trace = kitchen._candidate_traceback(source, metadata['error'], [list(frame) for frame in metadata['candidate_traceback']])
    assert trace.endswith(error_name)
    assert 'candidate_pipeline.py' in trace and 'raise problem(value)' in trace
    assert 'raw_category' not in trace and 'C:/' not in trace and 'sk-proj' not in trace


def test_training_diagnostics_strict_bounds_and_no_state_mutation():
    import copy
    import numpy as np
    from harness.model_lab.components.contracts import _training_diagnostics
    state = {'best_params': {'alpha': 1., 'password': 'secret', 'bad': float('nan')},
             'feature_columns': ['private_column'],
             'tuning': {'trials': [{'params': {'max_depth': 3}, 'score': .2}],
                        'validation_indices': np.arange(20), 'validation_predictions': np.ones(20)},
             'diagnostics': {'loss': .2, 'raw_rows': [1, 2], 'path': 'C:/private/data',
                             'learning_curve': [{'epoch': 1, 'loss': .4}, {'epoch': 2, 'loss': .2}],
                             'SECRET_CATEGORY': 1, 'score': float('inf')}}
    before = copy.deepcopy(state)
    safe = _training_diagnostics(state)
    assert safe['best_params'] == {'alpha': 1.}
    assert safe['feature_count'] == 1 and safe['tuning'][0]['score'] == .2
    assert len(safe['diagnostics']['learning_curve']) == 2
    assert _training_diagnostics(safe) == safe
    encoded = json.dumps(safe, allow_nan=False)
    assert len(encoded.encode()) <= 8192
    for forbidden in ('private', 'secret', 'SECRET', 'raw_rows', 'validation_indices', 'validation_predictions'):
        assert forbidden not in encoded
    np.testing.assert_array_equal(state['tuning']['validation_indices'], before['tuning']['validation_indices'])
    assert state['feature_columns'] == before['feature_columns']


def test_traceback_redacts_multiline_and_formatted_literals():
    from harness.model_lab.kitchen import _candidate_traceback
    source = 'def fit(frame):\n    return f"private {frame}"\n\nvalue = """secret\nC:/private/data\n"""\n'
    trace = _candidate_traceback(source, 'ValueError', [[2, 'fit'], [5, '<module>']])
    assert 'private' not in trace and 'secret' not in trace and 'C:/' not in trace


def test_worker_telemetry_does_not_change_model_bytes(monkeypatch):
    import io
    import pickle
    import pandas as pd
    from harness.model_lab import _kitchen_worker
    from harness.model_lab.components import contracts
    frame = pd.DataFrame({'x': [1., 2., 3.], 'y': [2., 4., 6.]})
    request = {'mode': 'fit', 'source': '''
def fit(train_df, target_col, context):
    return {'best_params': {'alpha': 1.}, 'diagnostics': {'loss': .2}}
def predict(eval_df, model_state, context):
    return eval_df['x'].to_numpy()
''', 'train': frame, 'target_col': 'y', 'context': {}}
    batches = pickle.dumps([(frame[['x']], {})])
    metadata, original = _kitchen_worker.execute(request, io.BytesIO(batches))
    monkeypatch.setattr(contracts, '_training_diagnostics', lambda state: {})
    without, compared = _kitchen_worker.execute(request, io.BytesIO(batches))
    assert original == compared
    assert metadata['training_diagnostics']['diagnostics']['loss'] == .2
    assert without['training_diagnostics'] == {}


@pytest.mark.parametrize(
    ("platform", "python_override", "distribution", "prefix", "interpreter", "bubblewrap"),
    [
        ("win32", None, None, ("C:/Windows/wsl.exe", "--exec"), "/usr/bin/python3", "/usr/bin/bwrap"),
        (
            "win32", "/opt/kitchen/bin/python", "Kitchen",
            ("C:/Windows/wsl.exe", "--distribution", "Kitchen", "--exec"),
            "/opt/kitchen/bin/python", "/usr/bin/bwrap",
        ),
        ("linux", None, None, (), "/usr/bin/current-python", "/opt/bin/bwrap"),
        ("linux2", "/opt/kitchen/bin/python", None, (), "/opt/kitchen/bin/python", "/opt/bin/bwrap"),
    ],
)
def test_runtime_dispatch_preserves_isolation(
    monkeypatch, platform, python_override, distribution, prefix, interpreter, bubblewrap,
):
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform=platform, executable="/usr/bin/current-python"))
    lookups = []

    def which(name):
        lookups.append(name)
        return {"wsl.exe": "C:/Windows/wsl.exe", "bwrap": "/opt/bin/bwrap"}[name]

    monkeypatch.setattr(sandbox.shutil, "which", which)
    for name, value in (
        ("HARNESS_KITCHEN_PYTHON", python_override), ("HARNESS_KITCHEN_WSL_DISTRO", distribution),
    ):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    assert sandbox._runtime() == (prefix, interpreter)

    def discover(command, **kwargs):
        assert command == [*prefix, interpreter, "-I", "-c", sandbox._RUNTIME_PROBE]
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=json.dumps([
            "/usr/bin/python3.12", "/usr/lib/python3.12", ["/opt/kitchen/site-packages"],
            {"/usr/lib": None, "/lib": "usr/lib"},
        ]))

    monkeypatch.setattr(sandbox.subprocess, "run", discover)
    command = sandbox._sandbox_command.__wrapped__(prefix, interpreter)
    assert lookups == (["wsl.exe"] if prefix else ["bwrap"])
    assert command[0] == bubblewrap
    assert {"--unshare-all", "--unshare-net", "--disable-userns", "--clearenv"} <= set(command)
    assert command[command.index("--cap-drop") + 1] == "ALL"
    index = command.index("/opt/kitchen/site-packages")
    assert command[index - 1:index + 2] == ("--ro-bind", "/opt/kitchen/site-packages", "/packages/0")
    wrapped = sandbox._wrapped_command(prefix, command, 120)
    assert wrapped[:len(prefix) + 5] == [*prefix, "/usr/bin/timeout", "--signal=KILL", "120s", bubblewrap, "--unshare-all"]


def test_runtime_probe_reports_only_importable_modules(monkeypatch):
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "linux_bwrap")
    monkeypatch.setattr(sandbox, "_runtime", lambda: ((), "/usr/bin/python3"))

    def sandbox_command(prefix, interpreter, modules):
        assert prefix == ()
        assert interpreter == "/usr/bin/python3"
        assert modules == ("numpy", "missing_module", "sklearn")
        return ("/usr/bin/bwrap", "--unshare-all")

    monkeypatch.setattr(sandbox, "_sandbox_command", sandbox_command)

    def run(command, **kwargs):
        assert command == ["/usr/bin/timeout", "--signal=KILL", "45s", "/usr/bin/bwrap", "--unshare-all"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        return SimpleNamespace(stdout=b'["sklearn", "numpy"]')

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    assert sandbox.installed_runtime_modules(["numpy", "missing_module", "sklearn", "numpy"]) == ("numpy", "sklearn")
    with pytest.raises(ValueError, match="top-level module names"):
        sandbox.installed_runtime_modules(["sklearn.metrics"])


def test_native_runtime_requires_bubblewrap_before_probing_python(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda _name: None)

    def unexpected_probe(*_args, **_kwargs):
        pytest.fail("Python discovery ran without Bubblewrap on native Linux")

    monkeypatch.setattr(sandbox.subprocess, "run", unexpected_probe)
    with pytest.raises(sandbox.SandboxError, match="requires Bubblewrap"):
        sandbox._sandbox_command.__wrapped__((), "/usr/bin/python3")


@pytest.mark.parametrize(
    ("platform", "error"),
    [("win32", "requires WSL2"), ("darwin", "requires Linux or WSL2")],
)
def test_runtime_rejects_unavailable_linux_backend(monkeypatch, platform, error):
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(sandbox.shutil, "which", lambda _name: None)
    with pytest.raises(sandbox.SandboxError, match=error):
        sandbox._runtime()
