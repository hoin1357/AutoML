"""Backend dispatch with compatibility exports for the Linux sandbox helpers."""

import sys
from .runtime import linux
from .runtime.backend import backend_info, select_backend
from .runtime.common import (
    COMPONENT_EXPORTS, COMPONENT_INTERNAL_MODULES, MAX_RESPONSE_BYTES, OFFICIAL_REPRODUCIBLE, SandboxError,
)
from .runtime.windows import installed_windows_modules, run_windows_worker

# Retain the historical helper surface, including shared modules used by tests.
from .runtime.linux import (
    _component_bindings, _linux_source_path, _sandbox_command, _wrapped_command,
    _RUNTIME_PROBE, _RUNTIME_ENV, _MODULE_PROBE, shutil, subprocess,
)


def _runtime():
    return linux._runtime(sys)


def invalidate_runtime_discovery():
    """Refresh the worker's mounted package paths after a package install."""
    _sandbox_command.cache_clear()


def installed_runtime_modules(modules):
    if select_backend() == "windows_guarded":
        return installed_windows_modules(modules)
    return linux.installed_runtime_modules(modules, runtime=_runtime, sandbox_command=_sandbox_command)


def run_worker(payload: bytes, timeout: float, *, execution_profile=OFFICIAL_REPRODUCIBLE) -> bytes:
    if select_backend() == "windows_guarded":
        return run_windows_worker(payload, timeout, execution_profile=execution_profile)
    return linux.run_worker(payload, timeout, execution_profile=execution_profile)
