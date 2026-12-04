"""Launch the candidate worker inside a capability-free Bubblewrap namespace."""

from collections.abc import Iterable
from functools import lru_cache
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile


class SandboxError(RuntimeError):
    """The isolated runtime could not be started or completed."""


MAX_RESPONSE_BYTES = 128 * 1024 * 1024
# Single host-side allowlist shared with the candidate AST validator. registry and
# the host package initializer must never be mounted in the worker.
COMPONENT_EXPORTS = {
    'contracts': ('ComponentSpec', 'validate_state'),
    'features': ('extract_calendar_features', 'build_rolling_history_features'),
    'preprocessing': ('NumericPreprocessor', 'CategoricalPreprocessor', 'TabularPreprocessor'),
    'targets': ('apply_target_transform', 'invert_target_transform'),
    'objectives': ('validate_objective', 'validate_combination'),
    'estimators': ('make_standard_estimator',),
    'tuning': ('inner_split', 'tune_estimator'),
    'postprocessing': ('fit_postprocessor', 'apply_postprocessor'),
    'pipeline': ('ModularPipeline', 'fit_modular_pipeline', 'predict_modular_pipeline'),
}


def _linux_source_path(path):
    """Translate an absolute local drive path without shell expansion or WSL calls."""
    value = str(path)
    windows = PureWindowsPath(value)
    if windows.drive:
        if not windows.is_absolute() or len(windows.drive) != 2 or windows.drive[1] != ':':
            raise SandboxError('Component sources require a local absolute drive path, not UNC.')
        return '/mnt/' + windows.drive[0].lower() + '/' + '/'.join(windows.parts[1:])
    if not value.startswith('/'):
        raise SandboxError('Component sources require an absolute path.')
    return value


def _component_bindings():
    root = Path(__file__).resolve().with_name('components')
    destination = '/mlkit/harness/model_lab/components'
    bindings = ['--ro-bind', '/dev/null', '/mlkit/harness/__init__.py',
                '--ro-bind', '/dev/null', '/mlkit/harness/model_lab/__init__.py']
    for source_name, target_name in [('_worker_init.py', '__init__.py'), *[(name + '.py', name + '.py') for name in COMPONENT_EXPORTS]]:
        source = (root / source_name).resolve()
        if source.parent != root or not source.is_file():
            raise SandboxError('A safe component source is missing or escapes the component directory.')
        bindings.extend(['--ro-bind', _linux_source_path(source), f'{destination}/{target_name}'])
    return bindings


_RUNTIME_PROBE = (
    "import json, os, site, sys, sysconfig; "
    "paths = [sysconfig.get_path('stdlib'), *site.getsitepackages()]; "
    "paths += [site.getusersitepackages()] if sys.prefix == sys.base_prefix else []; "
    "roots = ['/usr/lib', '/usr/lib64', '/lib', '/lib64', '/usr/local/lib']; "
    "print(json.dumps([os.path.realpath(sys.executable), paths[0], "
    "[path for path in dict.fromkeys(paths[1:]) if os.path.isdir(path)], "
    "{root: os.readlink(root) if os.path.islink(root) else None "
    "for root in roots if os.path.isdir(root)}]))"
)
_RUNTIME_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "JOBLIB_MULTIPROCESSING": "0",
    "MALLOC_ARENA_MAX": "2",
}
_MODULE_PROBE = """
import importlib
import json
import os
import sys

separator = sys.argv.index("--")
sys.path.extend(sys.argv[1:separator])
modules = sys.argv[separator + 1:]
installed = []
with os.fdopen(os.dup(sys.stdout.fileno()), "w") as result:
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), sys.stdout.fileno())
        os.dup2(null.fileno(), sys.stderr.fileno())
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception:
            continue
        installed.append(module)
    print(json.dumps(installed), file=result)
"""


def _runtime():
    if sys.platform == "win32":
        launcher = shutil.which("wsl.exe")
        if launcher is None:
            raise SandboxError("The kitchen requires WSL2 with Bubblewrap on Windows.")
        prefix = [launcher]
        if distro := os.environ.get("HARNESS_KITCHEN_WSL_DISTRO"):
            prefix.extend(["--distribution", distro])
        prefix.append("--exec")
        interpreter = os.environ.get("HARNESS_KITCHEN_PYTHON", "/usr/bin/python3")
        return tuple(prefix), interpreter
    if sys.platform.startswith("linux"):
        return (), os.environ.get("HARNESS_KITCHEN_PYTHON", sys.executable)
    raise SandboxError("The kitchen requires Linux or WSL2 with Bubblewrap.")


@lru_cache(maxsize=4)
def _sandbox_command(prefix, interpreter, probe_modules=()):
    if not interpreter.startswith("/"):
        raise SandboxError("HARNESS_KITCHEN_PYTHON must be an absolute Linux path.")
    bubblewrap = "/usr/bin/bwrap" if prefix else shutil.which("bwrap")
    if bubblewrap is None:
        raise SandboxError("The kitchen requires Bubblewrap (bwrap).")
    try:
        result = subprocess.run(
            [*prefix, interpreter, "-I", "-c", _RUNTIME_PROBE],
            capture_output=True,
            check=True,
            timeout=45,
        )
        executable, stdlib, packages, library_roots = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SandboxError("Could not discover the isolated Python runtime.") from exc

    command = [
        bubblewrap, "--unshare-all", "--unshare-user", "--unshare-net", "--disable-userns",
        "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--hostname", "model-lab", "--clearenv",
        "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/work", "--chdir", "/work",
        "--setenv", "HOME", "/work", "--setenv", "TMPDIR", "/tmp",
        "--setenv", "LC_ALL", "C.UTF-8", "--setenv", "PYTHONHASHSEED", "0",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind-try", "/usr/share/zoneinfo", "/usr/share/zoneinfo",
        # CatBoost probes these paths. Expose launcher stats and the interpreter, not procfs.
        "--ro-bind", "/proc/self/statm", "/proc/self/statm",
        "--symlink", executable, "/proc/self/exe",
    ]
    for name, value in _RUNTIME_ENV.items():
        command.extend(["--setenv", name, value])
    for root, link in library_roots.items():
        if link is None:
            command.extend(["--ro-bind", root, root])
        else:
            command.extend(["--symlink", link, root])
    if not any(stdlib.startswith(root + "/") for root in library_roots):
        stdlib_parent = stdlib.rpartition("/")[0]
        command.extend(["--ro-bind", stdlib_parent, stdlib_parent])
    command.extend(["--ro-bind", executable, executable])
    mapped = []
    for index, package_path in enumerate(packages):
        destination = f"/packages/{index}"
        command.extend(["--ro-bind", package_path, destination])
        mapped.append(destination)

    if probe_modules:
        source = _MODULE_PROBE
        args = [*mapped, "--", *probe_modules]
    else:
        command.extend(_component_bindings())
        worker_source = Path(__file__).with_name("_kitchen_worker.py").read_bytes().hex()
        source = f"exec(bytes.fromhex('{worker_source}'))"
        args = ['/mlkit', *mapped]
    command.extend(["--", executable, "-s", "-S", "-P", "-B", "-X", "utf8", "-c", source, *args])
    return tuple(command)


def _wrapped_command(prefix, command, timeout):
    # The Linux timer also owns the WSL child if the Windows launcher is interrupted.
    return [*prefix, "/usr/bin/timeout", "--signal=KILL", f"{timeout}s", *command]


def installed_runtime_modules(modules: Iterable[str]) -> tuple[str, ...]:
    """Check library imports in the same isolated runtime used for candidate execution."""
    requested = tuple(dict.fromkeys(modules))
    if not requested:
        return ()
    if any(not isinstance(name, str) or not name.isidentifier() for name in requested):
        raise ValueError("Kitchen libraries must be top-level module names.")
    prefix, interpreter = _runtime()
    command = _sandbox_command(prefix, interpreter, requested)
    try:
        result = subprocess.run(
            _wrapped_command(prefix, command, 45),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=50,
        )
        available = json.loads(result.stdout)
        if not isinstance(available, list) or any(name not in requested for name in available):
            raise ValueError("Invalid kitchen module inventory.")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SandboxError("Could not inspect libraries in the isolated kitchen.") from exc
    return tuple(name for name in requested if name in available)


def run_worker(payload: bytes, timeout: float) -> bytes:
    """Send trusted inputs by pipe and return only the worker's framed protocol."""
    prefix, interpreter = _runtime()
    command = _sandbox_command(prefix, interpreter)
    wrapped = _wrapped_command(prefix, command, timeout)
    with tempfile.TemporaryFile() as output:
        try:
            result = subprocess.run(
                wrapped,
                input=payload,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=timeout + 5,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError("The candidate exceeded its kitchen timeout.") from exc
        except OSError as exc:
            raise SandboxError("Could not launch the isolated kitchen process.") from exc
        if result.returncode in (9, 124, 137, -9):
            raise SandboxError("The candidate exceeded its kitchen timeout or resource limit.")
        if result.returncode:
            raise SandboxError(f"The kitchen sandbox exited with code {result.returncode}.")
        if output.tell() > MAX_RESPONSE_BYTES:
            raise SandboxError("The kitchen response exceeded its size limit.")
        output.seek(0)
        response = output.read(MAX_RESPONSE_BYTES + 1)
    if not response or len(response) > MAX_RESPONSE_BYTES:
        raise SandboxError("The isolated kitchen produced an invalid response.")
    return response
