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
    assert common.DEFAULT_WORKER_TIMEOUT_SECONDS == kitchen.DEFAULT_WORKER_TIMEOUT_SECONDS == 120.
    for function in (kitchen.run_candidate, kitchen.run_candidate_batches,
                     kitchen.predict_frozen, kitchen.predict_frozen_batches):
        assert inspect.signature(function).parameters['timeout'].default == common.DEFAULT_WORKER_TIMEOUT_SECONDS


def test_worker_timeout_counts_each_history_projection_and_respects_custom_limits():
    from harness.model_lab.kitchen import _batch_timeout

    shared = {"table": range(800_000)}
    batch = (None, {}, (shared, None, (300_000, 800_000)))
    assert _batch_timeout([batch], 120) == 120
    assert _batch_timeout([batch] * 450, 120) == 675
    assert _batch_timeout([batch] * 450, 45) == 45
    assert _batch_timeout([(None, {}, (shared, None, None))] * 100, 120) == 210
    assert _batch_timeout([batch] * 10000, 120) == 1200
    assert _batch_timeout([(None, {})] * 2, 120) == 120


@pytest.mark.parametrize('module', [
    'warnings', 'copy', 'dataclasses', 'enum', 'bisect', 'heapq', 'operator', 'decimal', 'fractions',
])
def test_safe_stdlib_imports(module):
    from harness.model_lab.kitchen import validate_candidate
    validate_candidate(_candidate_with(f'import {module}'))


def test_mlkit_exposes_every_safe_component():
    import mlkit
    from harness.model_lab import components
    from harness.model_lab.kitchen import validate_candidate
    from harness.model_lab.runtime.common import COMPONENT_EXPORTS

    expected = {name for names in COMPONENT_EXPORTS.values() for name in names}
    assert set(mlkit.__all__) == expected
    for name in expected:
        assert getattr(mlkit, name) is getattr(components, name)
        validate_candidate(_candidate_with(f'from mlkit import {name}'))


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
    'from mlkit import registry', 'from mlkit import inspect_component', 'import mlkit._components',
    'import mlkit\nvalue = mlkit._components',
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
    monkeypatch.setattr(windows, '_run', lambda source, payload, timeout, limit, *, execution_profile:
                        limits.append((limit, execution_profile)) or b'ok')
    assert windows.run_windows_worker(b'', 1) == b'ok'
    assert windows.run_windows_worker(b'', 1, memory_limit_bytes=128 * 1024**2, execution_profile='screen_fast') == b'ok'
    assert limits == [(8 * 1024**3, 'official_reproducible'), (128 * 1024**2, 'screen_fast')]


@pytest.mark.parametrize('available,override,expected', [
    (None, None, '1'), (2, None, '2'), (16, None, '8'),
    (16, '12', '12'), (2, '12', '2'), (16, '0', '1'), (16, 'invalid', '8'),
])
def test_profiles_bound_numerical_threads_in_both_backends(monkeypatch, tmp_path, available, override, expected):
    from harness.model_lab.runtime import common, linux, windows

    monkeypatch.setattr(common.os, 'process_cpu_count', lambda: available, raising=False)
    if override is None:
        monkeypatch.delenv('HARNESS_WORKER_THREADS', raising=False)
    else:
        monkeypatch.setenv('HARNESS_WORKER_THREADS', override)
    monkeypatch.setenv('OMP_NUM_THREADS', '99')
    monkeypatch.setattr(linux.shutil, 'which', lambda name: '/usr/bin/bwrap')
    monkeypatch.setattr(linux.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        stdout=json.dumps(['/usr/bin/python3', ['/usr/lib/python3'], [], {'/usr/lib': None}]),
    ))
    for profile in ('official_reproducible', 'screen_fast'):
        command = linux._sandbox_command.__wrapped__((), '/usr/bin/python3', execution_profile=profile)
        linux_environment = {command[index + 1]: command[index + 2]
                             for index, argument in enumerate(command) if argument == '--setenv'}
        windows_environment = windows._worker_environment(tmp_path, execution_profile=profile)
        for environment in (linux_environment, windows_environment):
            for key in ('MODEL_LAB_NUM_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
                        'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                assert environment[key] == expected
            assert environment['JOBLIB_MULTIPROCESSING'] == '0'


@pytest.mark.parametrize('thread_limit,cpu_offset,expected', [('1', '0', [3]), ('1', '1', [7]), ('4', '1', [7, 3])])
def test_linux_affinity_uses_only_cpus_allocated_to_worker(monkeypatch, thread_limit, cpu_offset, expected):
    from harness.model_lab import _kitchen_worker

    monkeypatch.setattr(_kitchen_worker, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setenv('MODEL_LAB_NUM_THREADS', thread_limit)
    monkeypatch.setenv('MODEL_LAB_CPU_OFFSET', cpu_offset)
    monkeypatch.setattr(_kitchen_worker.os, 'sched_getaffinity', lambda pid: {7, 3}, raising=False)
    selected = []
    monkeypatch.setattr(_kitchen_worker.os, 'sched_setaffinity', lambda pid, cpus: selected.extend(cpus), raising=False)
    _kitchen_worker.limit_linux_cpu_affinity()
    assert selected == expected


def test_windows_affinity_rotates_the_inherited_noncontiguous_mask():
    import ctypes
    from unittest.mock import Mock
    from harness.model_lab.runtime.windows_job import WindowsJob

    def get_mask(process, mask, system):
        ctypes.cast(mask, ctypes.POINTER(ctypes.c_size_t)).contents.value = 0b1001010
        return True

    kernel = Mock()
    kernel.OpenProcess.return_value = 321
    kernel.GetProcessAffinityMask.side_effect = get_mask
    WindowsJob.limit_cpu_affinity(SimpleNamespace(kernel=kernel), 42, 2, 1)
    kernel.SetProcessAffinityMask.assert_called_once_with(321, 0b1001000)
    kernel.CloseHandle.assert_called_once_with(321)


@pytest.mark.parametrize('profile', ['official_reproducible', 'screen_fast'])
def test_guarded_windows_worker_uses_profile_cpu_affinity(profile, monkeypatch):
    import ctypes
    import sys
    from harness.model_lab.runtime import windows

    if sys.platform != 'win32':
        pytest.skip('Windows Job Objects required')
    monkeypatch.delenv('HARNESS_WORKER_THREADS', raising=False)
    affinity, available = ctypes.c_size_t(), ctypes.c_size_t()
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    assert kernel.GetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()),
                                         ctypes.byref(affinity), ctypes.byref(available))
    inherited_cpus = affinity.value.bit_count()
    result = windows._run('''
import ctypes
import os
kernel = ctypes.windll.kernel32
kernel.GetCurrentProcess.restype = ctypes.c_void_p
affinity, available = ctypes.c_size_t(), ctypes.c_size_t()
assert kernel.GetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()),
                                     ctypes.byref(affinity), ctypes.byref(available))
print(affinity.value.bit_count(), os.environ['MODEL_LAB_NUM_THREADS'])
''', b'', 15, 4 * 1024**3, execution_profile=profile)
    actual_cpus, thread_limit = map(int, result.split())
    assert 1 <= thread_limit <= 8
    assert actual_cpus == min(inherited_cpus, thread_limit)


def test_screening_predicts_without_serialization_or_replay(monkeypatch):
    import io
    import struct
    import pickle
    import joblib
    import pandas as pd
    from harness.model_lab import kitchen, _kitchen_worker

    def unexpected_dump(*args, **kwargs):
        pytest.fail('Screening called joblib.dump')

    def fit_only(payload, timeout, *, execution_profile):
        assert execution_profile == 'screen_fast'
        stream = io.BytesIO(payload)
        request = pickle.load(stream)
        assert request['mode'] == 'fit' and request['execution_profile'] == execution_profile
        metadata, model = _kitchen_worker.execute(request, stream)
        assert not model
        encoded = json.dumps(metadata).encode()
        return struct.pack('!Q', len(encoded)) + encoded

    monkeypatch.setattr(joblib, 'dump', unexpected_dump)
    monkeypatch.setattr(kitchen, 'run_worker', fit_only)
    frame = pd.DataFrame({'x': [1., 2.], 'y': [2., 4.]})
    source = _candidate_with('')
    result = kitchen.run_candidate(source, frame, frame[['x']], 'y', {}, execution_profile='screen_fast')
    assert result.predictions.tolist() == [0., 0.]
    assert result.execution_profile == 'screen_fast' and result.parity_max_error is None
    with pytest.raises(ValueError, match='artifact is empty'):
        kitchen.predict_frozen(source, result.model_bytes, frame[['x']], 'y', {})
    with pytest.raises(ValueError, match='execution_profile'):
        kitchen.run_candidate(source, frame, frame[['x']], 'y', {}, execution_profile='unknown')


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


@pytest.mark.parametrize(('error_type', 'raw_message', 'expected'), [
    ('TypeError', "fit_modular_pipeline() got an unexpected keyword argument 'bad_kwarg'",
     "fit_modular_pipeline() got an unexpected keyword argument 'bad_kwarg'"),
    ('TypeError', "fit_modular_pipeline() got an unexpected keyword argument 'identifier123456789'",
     'fit_modular_pipeline() got an unexpected keyword argument <redacted>'),
    ('ValueError', "Unsupported estimator_id: 'unknown'", "Unsupported estimator_id: 'unknown'"),
    ('ValueError', "Unsupported estimator_id: 'raw_row_secret'", 'Unsupported estimator_id: <redacted>'),
    ('ValueError', 'Found array with 0 sample(s) (shape=(0, 81)) while a minimum of 1 is required.',
     'Found array with 0 sample(s)'),
    ('ValueError', "Invalid parameter 'early_stopping' for estimator Ridge(secret='C:\\Private Data\\rows.csv').\n"
     "/private/customer/rows.csv [11111111111111, 45678901010101, 12345678901234] {'id': 'raw_row_secret'}",
     "Invalid parameter 'early_stopping' for estimator."),
    ('InvalidParameterError', "The 'early_stopping' parameter of Ridge must be a bool. Got 'raw_row_secret' instead.",
     "Invalid parameter 'early_stopping' for estimator."),
    ('ValueError', "Unsupported LightGBM parameters/aliases: ['early_stopping'].",
     "Unsupported LightGBM parameters/aliases: ['early_stopping']."),
    ('ValueError', "Unsupported LightGBM parameters/aliases: ['raw_row_secret', 'customer_name_012345678912345'].",
     'Unsupported LightGBM parameters/aliases.'),
    ('ValueError', '`low <= high` must hold, but got (low=999999999, high=123456789).',
     'Optuna requires `low <= high`.'),
    ('KeyError', 'row_id', "'row_id'"),
    ('KeyError', 'short_row_value', None),
    ('KeyError', 'row_id\n[raw_row_secret]', None),
    ('KeyError', 'unrelated_token', None),
    ('ValueError', "could not convert string to float: 'raw_row_secret'", None),
    ('TypeError', r'Unexpected argument C:\Private Data\rows.csv', None),
    ('ValueError', 'Unexpected argument /private/customer/rows.csv', None),
])
def test_safe_exception_message_rebuilds_only_structural_text(error_type, raw_message, expected):
    from harness.model_lab._kitchen_worker import safe_exception_message

    source = "fit_modular_pipeline(bad_kwarg=1, early_stopping=False, estimator_id='unknown')\n" \
             "sample['row_id']\nidentifier123456789 = 1\nunrelated_note = 'unrelated_token'"
    result = safe_exception_message(error_type, raw_message, source=source, candidate_line=2)
    assert result == expected
    if result is not None:
        assert len(result) <= 240 and '\n' not in result
        assert safe_exception_message(error_type, result, source=source, candidate_line=2) == result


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
        assert command == [*prefix, interpreter, "-I", "-S", "-B", "-X", "utf8", "-c", sandbox._RUNTIME_PROBE]
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=json.dumps([
            "/usr/bin/python3.12", ["/usr/lib/python3.12", "/opt/python/lib-dynload"],
            ["/opt/kitchen/site-packages"],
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
    index = command.index("/opt/python/lib-dynload")
    assert command[index - 1:index + 2] == ("--ro-bind", "/opt/python/lib-dynload", "/opt/python/lib-dynload")
    assert "/opt/python" not in command
    wrapped = sandbox._wrapped_command(prefix, command, 120)
    assert wrapped[:len(prefix) + 5] == [*prefix, "/usr/bin/timeout", "--signal=KILL", "120s", bubblewrap, "--unshare-all"]
    worker = command.index("/worker/kitchen.py")
    assert command[worker - 2] == "--ro-bind" and command[worker - 1].endswith("/_kitchen_worker.py")
    assert command[-3:] == ("/opt/python/lib-dynload", "/mlkit", "/packages/0")
    assert len(subprocess.list2cmdline(wrapped).encode("utf-16-le")) // 2 < 32_767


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


def test_native_linux_runtime_paths_include_extensions_and_skip_host_sys_path(monkeypatch, tmp_path):
    from harness.model_lab.runtime import paths

    stdlib = tmp_path / "stdlib"
    platstdlib = tmp_path / "platstdlib"
    extensions = platstdlib / "lib-dynload"
    installs = tmp_path / "site-packages"
    dist = tmp_path / "dist-packages"
    unrelated = tmp_path / "checkout"
    for directory in (stdlib, extensions, installs, dist, unrelated):
        directory.mkdir(parents=True)
    (installs / "editable.pth").write_text(str(unrelated), encoding="utf-8")
    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="linux", base_exec_prefix=str(tmp_path),
                                                      path=[str(unrelated)]))
    monkeypatch.setattr(paths, "sysconfig", SimpleNamespace(
        get_path=lambda name, **_: str({"stdlib": stdlib, "platstdlib": platstdlib}[name]),
        get_config_var=lambda _: str(extensions),
    ))
    monkeypatch.setattr(paths, "site", SimpleNamespace(getsitepackages=lambda _: [installs, dist, unrelated]))
    assert paths.host_runtime_paths() == [str(directory.resolve()) for directory in
                                          (stdlib, platstdlib, extensions, installs, dist)]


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
