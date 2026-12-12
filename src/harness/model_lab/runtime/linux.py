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


from .common import (COMPONENT_EXPORTS, COMPONENT_INTERNAL_MODULES, MAX_RESPONSE_BYTES, OFFICIAL_REPRODUCIBLE,
                     SandboxError, worker_cpu_offset, worker_thread_environment)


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
    root = Path(__file__).resolve().parent.parent / 'components'
    destination = '/mlkit/harness/model_lab/components'
    public_package = root.parents[2] / 'mlkit' / '__init__.py'
    bindings = ['--ro-bind', '/dev/null', '/mlkit/harness/__init__.py',
                '--ro-bind', '/dev/null', '/mlkit/harness/model_lab/__init__.py',
                '--ro-bind', _linux_source_path(public_package), '/mlkit/mlkit/__init__.py']
    modules = (*COMPONENT_EXPORTS, *COMPONENT_INTERNAL_MODULES)
    for source_name, target_name in [('_worker_init.py', '__init__.py'), *[(name + '.py', name + '.py') for name in modules]]:
        source = (root / source_name).resolve()
        if source.parent != root or not source.is_file():
            raise SandboxError('A safe component source is missing or escapes the component directory.')
        bindings.extend(['--ro-bind', _linux_source_path(source), f'{destination}/{target_name}'])
    return bindings


_RUNTIME_PROBE = Path(__file__).with_name("paths.py").read_text(encoding="utf-8") + """
import json
import os

# -S disables site initialization, including virtualenv prefix setup on Python <= 3.13.
prefixes = list(dict.fromkeys((sys.base_prefix, sys.base_exec_prefix)))
interpreter = Path(sys.executable)
for venv in (interpreter.parent, interpreter.parent.parent):
    config = venv / "pyvenv.cfg"
    if config.is_file():
        settings = dict(line.strip().lower().replace(" ", "").split("=", 1)
                        for line in config.read_text(encoding="utf-8").splitlines() if "=" in line)
        prefixes = [str(venv), *prefixes] if settings.get("include-system-site-packages") == "true" else [str(venv)]
        break

roots = ["/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib"]
# Shared builds such as pyenv may keep libpython beside their own stdlib.
if library_dir := sysconfig.get_config_var("LIBDIR"):
    library_dir = Path(library_dir).resolve()
    base = Path(sys.base_exec_prefix).resolve()
    if library_dir != base and library_dir.is_relative_to(base) and not any(
        library_dir.is_relative_to(root) for root in roots
    ):
        roots.append(str(library_dir))
print(json.dumps([str(interpreter.resolve()), standard_library_paths(), installed_package_paths(prefixes),
                  {root: os.readlink(root) if os.path.islink(root) else None
                   for root in roots if os.path.isdir(root)}]))
"""
_RUNTIME_ENV = {
    "JOBLIB_MULTIPROCESSING": "0",
    "MALLOC_ARENA_MAX": "2",
}
_WORKER_PATH = "/worker/kitchen.py"
_WORKER_LAUNCH = """
import sys

worker = sys.argv[1]
sys.path[:] = sys.argv[2:]
sys.argv[:] = [worker]
with open(worker, "rb") as source:
    code = compile(source.read(), worker, "exec")
exec(code)
"""
_MODULE_PROBE = """
import sys

separator = sys.argv.index("--")
sys.path[:] = sys.argv[2:separator]

import importlib
import json
import os
import runpy

modules = sys.argv[separator + 1:]
worker = runpy.run_path(sys.argv[1])
worker["restrict_resources"]()
worker["limit_linux_cpu_affinity"]()
installed = []
with os.fdopen(os.dup(sys.stdout.fileno()), "w") as result:
    with open(os.devnull, "r+b") as null:
        for fd in (0, 1, 2):
            os.dup2(null.fileno(), fd)
    worker["prepare_platform"]()
    sys.addaudithook(worker["restrict_process_access"])
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception:
            continue
        installed.append(module)
    print(json.dumps(installed), file=result)
"""


def _runtime(platform_info=None):
    sys = platform_info or globals()["sys"]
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
def _sandbox_command(prefix, interpreter, probe_modules=(), *, execution_profile=OFFICIAL_REPRODUCIBLE, cpu_offset=0,
                     thread_environment=None):
    if not interpreter.startswith("/"):
        raise SandboxError("HARNESS_KITCHEN_PYTHON must be an absolute Linux path.")
    bubblewrap = "/usr/bin/bwrap" if prefix else shutil.which("bwrap")
    if bubblewrap is None:
        raise SandboxError("The kitchen requires Bubblewrap (bwrap).")
    try:
        result = subprocess.run(
            [*prefix, interpreter, "-I", "-S", "-B", "-X", "utf8", "-c", _RUNTIME_PROBE],
            capture_output=True,
            check=True,
            timeout=45,
        )
        executable, standard_paths, packages, library_roots = json.loads(result.stdout)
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
    thread_environment = (worker_thread_environment(execution_profile) if thread_environment is None
                          else dict(thread_environment))
    environment = {**_RUNTIME_ENV, **thread_environment,
                   "MODEL_LAB_CPU_OFFSET": str(cpu_offset)}
    for name, value in environment.items():
        command.extend(["--setenv", name, value])
    for root, link in library_roots.items():
        if link is None:
            command.extend(["--ro-bind", root, root])
        else:
            command.extend(["--symlink", link, root])
    for standard_path in standard_paths:
        if not any(standard_path == root or standard_path.startswith(root + "/") for root in library_roots):
            command.extend(["--ro-bind", standard_path, standard_path])
    command.extend(["--ro-bind", executable, executable])
    mapped = []
    for index, package_path in enumerate(packages):
        destination = f"/packages/{index}"
        command.extend(["--ro-bind", package_path, destination])
        mapped.append(destination)

    command.extend(_component_bindings())
    # Keep the trusted source out of argv, which WSL must pass through CreateProcess.
    worker_source = Path(__file__).resolve().parent.parent / "_kitchen_worker.py"
    command.extend(["--ro-bind", _linux_source_path(worker_source), _WORKER_PATH])
    source = _MODULE_PROBE if probe_modules else _WORKER_LAUNCH
    command.extend(["--", executable, "-s", "-S", "-P", "-B", "-X", "utf8", "-c", source,
                    _WORKER_PATH, *standard_paths, "/mlkit", *mapped])
    if probe_modules:
        command.extend(["--", *probe_modules])
    return tuple(command)


def _wrapped_command(prefix, command, timeout):
    # The Linux timer also owns the WSL child if the Windows launcher is interrupted.
    return [*prefix, "/usr/bin/timeout", "--signal=KILL", f"{timeout}s", *command]


def installed_runtime_modules(modules: Iterable[str], *, runtime=None, sandbox_command=None) -> tuple[str, ...]:
    """Check library imports in the same isolated runtime used for candidate execution."""
    requested = tuple(dict.fromkeys(modules))
    if not requested:
        return ()
    if any(not isinstance(name, str) or not name.isidentifier() for name in requested):
        raise ValueError("Kitchen libraries must be top-level module names.")
    prefix, interpreter = (runtime or _runtime)()
    command = (sandbox_command or _sandbox_command)(prefix, interpreter, requested)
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


def run_worker(payload: bytes, timeout: float, *, execution_profile=OFFICIAL_REPRODUCIBLE) -> bytes:
    """Send trusted inputs by pipe and return only the worker's framed protocol."""
    prefix, interpreter = _runtime()
    # Include the resolved budget in the cache key so a host override takes effect on the next run.
    thread_environment = tuple(worker_thread_environment(execution_profile).items())
    command = _sandbox_command(prefix, interpreter, cpu_offset=worker_cpu_offset(), thread_environment=thread_environment)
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
            raise SandboxError(reason_code="kitchen_timeout") from exc
        except OSError as exc:
            raise SandboxError("Could not launch the isolated kitchen process.") from exc
        if result.returncode == 124:
            raise SandboxError(reason_code="kitchen_timeout")
        if result.returncode in (9, 137, -9):
            raise SandboxError(reason_code="kitchen_timeout_or_resource_limit")
        if result.returncode:
            raise SandboxError(reason_code="kitchen_worker_failed")
        if output.tell() > MAX_RESPONSE_BYTES:
            raise SandboxError(reason_code="kitchen_response_too_large")
        output.seek(0)
        response = output.read(MAX_RESPONSE_BYTES + 1)
    if len(response) > MAX_RESPONSE_BYTES:
        raise SandboxError(reason_code="kitchen_response_too_large")
    if not response:
        raise SandboxError(reason_code="kitchen_worker_failed")
    return response
