"""Explicit platform dispatch; never fall back to an unguarded runtime."""

import os
import sys
from typing import Literal

from .common import MAX_RESPONSE_BYTES, SandboxError


def select_backend() -> Literal["windows_guarded", "linux_bwrap"]:
    backend = os.environ.get("HARNESS_KITCHEN_BACKEND", "auto")
    if backend not in {"auto", "windows_guarded", "linux_bwrap"}:
        raise SandboxError("HARNESS_KITCHEN_BACKEND must be auto, windows_guarded or linux_bwrap.")
    if backend == "auto":
        if sys.platform == "win32":
            return "windows_guarded"
        if sys.platform.startswith("linux"):
            return "linux_bwrap"
        raise SandboxError("The kitchen requires Windows or Linux.")
    if backend == "windows_guarded" and sys.platform != "win32":
        raise SandboxError("windows_guarded requires Windows.")
    return backend


def backend_info() -> dict:
    backend = select_backend()
    return {
        "backend": backend,
        "os": sys.platform,
        "protections": (["Job Object: kill-on-close, process/job memory limit, active process limit 1",
                         "environment variable whitelist", "temporary working directory",
                         "minimal component package and isolated sys.path", "AST validation / audit hook",
                         f"{MAX_RESPONSE_BYTES // 1024**2} MiB response pipe limit"] if backend == "windows_guarded" else
                        ["Bubblewrap namespaces and read-only mounts", "cleared environment",
                         "temporary working directory", "AST validation / audit hook",
                         f"{MAX_RESPONSE_BYTES // 1024**2} MiB response limit", "Linux resource limits"]),
        "security_limitations": (
            "통제된 개인/실험 환경용 보호 실행기이며 OS 계정/컨테이너 수준 멀티테넌트 샌드박스가 아님"
            if backend == "windows_guarded" else
            "Bubblewrap OS namespaces are required; no unguarded fallback."
        ),
    }
