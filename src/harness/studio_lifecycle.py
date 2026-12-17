"""Studio's durable handoff protocol. No credentials are part of the journal."""
from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
import os
from pathlib import Path
import re
import time

import psutil

from ._artifact_io import read_json, require_plain, sha256, write_atomic_bytes, json_bytes
from .paths import project_root


@lru_cache(maxsize=1)
def resume_contract():
    # Package version and prompt release number alone do not distinguish local builds.
    root = project_root()
    modules = Path(__file__).parent
    bindings = {"schema": "studio-resume.v1", "manifest": sha256((root / "prompts/manifest.json").read_bytes())}
    for source in sorted(modules.rglob("*.py")):
        bindings[source.relative_to(modules).as_posix()] = sha256(source.read_bytes())
    return sha256(json_bytes(bindings))


def save(path, payload):
    write_atomic_bytes(path, json_bytes(payload))


def worker_ref(folder):
    try:
        return read_json(folder / "worker.json")
    except FileNotFoundError:
        return {}


def register(folder, pid, generation):
    save(folder / "worker.json", dict(pid=pid, born=psutil.Process(pid).create_time(), generation=generation))


def check_worker(folder, generation):
    ref = worker_ref(folder)
    worker = psutil.Process()
    # Windows venv launchers own the stdin pipe but run Python as their direct child.
    owner = worker if ref.get("pid") == os.getpid() else worker.parent()
    # Do not start even the first RPC if the host changed its mind before the handoff.
    if (not isinstance(generation, str) or not re.fullmatch("[0-9a-f]{32}", generation)
            or ref.get("generation") != generation or owner is None or ref.get("pid") != owner.pid
            or ref.get("born") != owner.create_time()
            or read_json(folder / "meta.json").get("resume_contract") != resume_contract()):
        raise ValueError("Invalid Studio worker generation.")
    if owner.pid != worker.pid:
        register(folder, worker.pid, generation)


def active_process(folder):
    ref = worker_ref(folder)
    if type(ref.get("pid")) is int and ref["pid"] > 0:
        with suppress(psutil.NoSuchProcess):
            proc = psutil.Process(ref["pid"])
            if (proc.create_time() == ref.get("born") and proc.is_running()
                    and proc.status() != psutil.STATUS_ZOMBIE):
                return proc
    return None


def begin_restart(folder, generation):
    """Write intent first. The existing state and cancel marker belong to the old generation."""
    save(folder / "restart.pending.json", {
        "generation": generation, "previous": worker_ref(folder), "state": read_json(folder / "state.json"),
        "created": time.time(),
    })


def reconcile_restart(folder):
    """Called with the project lock held, never while a worker of either generation is active."""
    marker = folder / "restart.pending.json"
    if not marker.exists() or active_process(folder):
        return
    entry = read_json(marker)
    generation = entry["generation"]
    if not re.fullmatch("[0-9a-f]{32}", generation):
        raise ValueError("Invalid restart generation.")
    ref = worker_ref(folder)
    if ref and ref != entry["previous"] and ref.get("generation") != generation:
        raise ValueError("Restart record belongs to another worker.")
    archive, run = folder / ("interrupted-" + generation), folder / "run"
    if archive.exists():
        require_plain(archive)
        if run.exists():
            # The new pipeline may already have issued calls. Never rewind its usage.
            require_plain(run)
            if read_json(folder / "state.json").get("generation") != generation:
                raise ValueError("Ambiguous restart ownership.")
            marker.unlink()
            return
        if (archive / "cancel").exists():
            if (folder / "cancel").exists():
                raise ValueError("Conflicting cancellation markers.")
            (archive / "cancel").rename(folder / "cancel")
        archive.rename(run)
    require_plain(run)
    # Idempotent if interrupted between restoring the original tree and the final unlink.
    save(folder / "state.json", entry["state"])
    save(folder / "worker.json", entry["previous"])
    marker.unlink()
