"""Local execution budgets. Storage choices must never select a research workflow."""

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import shutil

import psutil

from .model_lab.rows import MAX_BYTES, MAX_ROWS


@dataclass(frozen=True)
class ResourcePlan:
    threads: int
    memory_mb: int
    batch_rows: int
    screen_rows: int
    use_disk: bool


def plan_resources(rows: int, columns: int, *, size_bytes: int = 0) -> ResourcePlan:
    """Recheck headroom at each expensive step, without inspecting any row values."""
    free = psutil.virtual_memory().available
    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    # Leave room for the OS, the UI and worker copies of a frame.
    budget = max(1, free // 4)
    memory_mb = max(64, min(2048, budget // 1_000_000))
    threads = max(1, min(8, cores - 1, memory_mb // 256))
    # A decoded Python row also owns its list of references and text objects.
    row_bytes = 64 + max(1, columns) * 64
    if rows:
        row_bytes += size_bytes // rows
    batch_rows = max(1, min(65_536, min(32_000_000, budget // 8) // row_bytes))
    needs_spill = max(rows * row_bytes, size_bytes * 6) > budget
    use_disk = rows > MAX_ROWS or size_bytes > MAX_BYTES or needs_spill
    # Ordinary projects keep their original full training folds even for quick screens.
    screen_rows = max(1, min(100_000, budget // (row_bytes * 2))) if use_disk else max(1, rows)
    return ResourcePlan(threads, memory_mb, batch_rows, screen_rows, use_disk)


def check_disk_space(folder: Path, required: int):
    if required > shutil.disk_usage(folder).free:
        raise OSError(errno.ENOSPC, "Insufficient space for the working copy.")
