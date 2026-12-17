"""A metadata-only native inspection for an already approved local Parquet.

This does not decode a data page, choose columns for research, or authorize a
worker. Only the existing native picker can supply the approval receipt.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import stat
import threading
from time import monotonic

import psutil

from ._artifact_io import ArtifactIntegrityError, require_plain
from .studio_data import _DataError
from .studio_progress import current_upload


_CHECK_MESSAGE = "이 큰 Parquet은 행·열과 형식까지만 확인했어요. 큰 자료의 학습·최종평가는 아직 시작할 수 없어요."
_APPROVAL_MESSAGE = "선택한 로컬 Parquet를 확인할 수 없어요. 파일 권한을 확인하고 다시 선택하세요."
_RESOURCE_MESSAGE = "큰 Parquet을 확인할 메모리·디스크 또는 시간이 부족해요. 원본은 변경하지 않았어요."
_FORMAT_MESSAGE = "Parquet의 형식·열 또는 저장 크기가 지원 범위를 벗어났어요. 원본은 변경하지 않았어요."
_INSPECT = threading.BoundedSemaphore(1)
_MAX_FILE = 1 * 1024**3
_MAX_LOGICAL = 6 * 1024**3
_MAX_FOOTER = 16 * 1024**2
_MAX_ROWS = 12_000_000
_MAX_GROUPS = 10_000
_MAX_COLUMNS = 1024
_MAX_CHUNKS = 200_000
_MAX_GROUP_BYTES = 64 * 1024**2
_MAX_GROUP_ROWS = 65_536
_MIN_RAM = 256 * 1024**2
_MIN_DISK = 64 * 1024**2
_COPY_BYTES = 1024**2
_MAX_SECONDS = 150


def file_identity(details):
    return (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns)


@dataclass(frozen=True)
class ApprovedParquet:
    path: Path
    identity: tuple[int, ...]

    @property
    def name(self):
        return self.path.name


@contextmanager
def inspection():
    if not _INSPECT.acquire(blocking=False):
        raise _DataError("다른 로컬 Parquet의 형식을 확인 중이에요. 끝난 뒤 다시 시도해 주세요.")
    try:
        yield monotonic() + _MAX_SECONDS
    finally:
        _INSPECT.release()


def _check_resources(deadline):
    if monotonic() >= deadline or psutil.virtual_memory().available < _MIN_RAM:
        raise _DataError(_RESOURCE_MESSAGE)


def _plain_local_path(path):
    if not path.is_absolute() or path.anchor.startswith(("\\\\", "//")):
        raise _DataError(_APPROVAL_MESSAGE)
    for folder in path.parents:
        if not stat.S_ISDIR(require_plain(folder).st_mode):
            raise _DataError(_APPROVAL_MESSAGE)
    info = require_plain(path)
    if not stat.S_ISREG(info.st_mode):
        raise _DataError(_APPROVAL_MESSAGE)
    return info


def selected_file_identity(path):
    info = _plain_local_path(path)
    if os.name == "nt":
        from . import studio_win_file_identity as win

        identity = win.path_identity(path)
        if identity[2] != info.st_size:
            raise _DataError(_APPROVAL_MESSAGE)
        return identity
    if not info.st_ino:
        raise _DataError(_APPROVAL_MESSAGE)
    return file_identity(info)


def _check_path(source, *, stream=None):
    path = source.path
    try:
        info = _plain_local_path(path)
        if os.name == "nt":
            from . import studio_win_file_identity as win

            identified = win.path_identity(path)
            opened = win.stream_identity(stream) if stream is not None else identified
        else:
            held = os.fstat(stream.fileno()) if stream is not None else info
            if not stat.S_ISREG(held.st_mode) or not info.st_ino:
                raise _DataError(_APPROVAL_MESSAGE)
            identified, opened = file_identity(info), file_identity(held)
        if identified != source.identity or opened != source.identity or identified[2] != info.st_size:
            raise _DataError(_APPROVAL_MESSAGE)
    except (OSError, ValueError, ArtifactIntegrityError):
        raise _DataError(_APPROVAL_MESSAGE) from None
    return info.st_size


@contextmanager
def _read_source(path):
    if os.name == "nt":
        from . import studio_win_file_identity as win

        with win.open_read(path) as handle:
            yield handle
        return
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        yield handle


@contextmanager
def open_approved(source, deadline):
    _check_resources(deadline)
    n = _check_path(source)
    if not 12 <= n <= _MAX_FILE:
        raise _DataError(_FORMAT_MESSAGE)
    with ExitStack() as stack:
        try:
            handle = stack.enter_context(_read_source(source.path))
        except OSError:
            raise _DataError(_APPROVAL_MESSAGE) from None
        _check_path(source, stream=handle)
        yield handle, n


def inspect_metadata(source, handle, n, deadline):
    import pyarrow as pa
    import pyarrow.parquet as pq

    _check_resources(deadline)
    head = handle.read(4)
    handle.seek(-8, os.SEEK_END)
    footer = handle.read(8)
    offset = int.from_bytes(footer[:4], "little")
    if head != b"PAR1" or len(footer) != 8 or footer[4:] != b"PAR1" or not 0 < offset <= min(_MAX_FOOTER, n - 12):
        raise _DataError(_FORMAT_MESSAGE)
    handle.seek(0)
    try:
        with pq.ParquetFile(handle, memory_map=False, pre_buffer=False,
                            thrift_string_size_limit=1024**2, thrift_container_size_limit=_MAX_CHUNKS) as table:
            meta = table.metadata
            arrow = table.schema_arrow
            columns = arrow.names
            rows, groups, leaves = meta.num_rows, meta.num_row_groups, meta.num_columns
            if not (0 < rows <= _MAX_ROWS and 0 < groups <= _MAX_GROUPS
                    and 0 < leaves <= _MAX_COLUMNS and 0 < len(columns) <= _MAX_COLUMNS
                    and groups * leaves <= _MAX_CHUNKS):
                raise _DataError(_FORMAT_MESSAGE)
            if (any(not k.strip() or len(k)>256 or any(c in k for c in "\x00\r\n") for k in columns)
                    or len(set(map(lambda k: k.strip().casefold(), columns))) != len(columns)):
                raise _DataError(_FORMAT_MESSAGE)
            total, counted, largest_group, longest_group = 0, 0, 0, 0
            for i in range(groups):
                if i % 64 == 0:
                    _check_resources(deadline)
                group = meta.row_group(i)
                if not (0 < group.num_rows and group.num_columns == leaves):
                    raise _DataError(_FORMAT_MESSAGE)
                group_bytes = 0
                for j in range(leaves):
                    col = group.column(j)
                    if col.file_path or col.total_uncompressed_size < 0:
                        raise _DataError(_FORMAT_MESSAGE)
                    group_bytes += col.total_uncompressed_size
                counted += group.num_rows
                total += group_bytes
                longest_group = max(longest_group, group.num_rows)
                largest_group = max(largest_group, group_bytes)
            if counted != rows or total <= 0 or total > _MAX_LOGICAL:
                raise _DataError(_FORMAT_MESSAGE)
            if (not all(pa.types.is_string(field.type) for field in arrow)
                    or largest_group > _MAX_GROUP_BYTES or longest_group > _MAX_GROUP_ROWS):
                raise _DataError(_FORMAT_MESSAGE)
    except (MemoryError, pa.ArrowMemoryError):
        raise _DataError(_RESOURCE_MESSAGE) from None
    except (OSError, pa.ArrowException):
        raise _DataError(_FORMAT_MESSAGE) from None
    _check_path(source, stream=handle)
    return {"rows": rows, "columns": columns, "row_groups": groups, "declared_uncompressed_bytes": total,
            "largest_row_group_bytes": largest_group}


def copy_for_inspection(source, handle, n, observed, folder, deadline):
    target = folder / "input.parquet"
    if not stat.S_ISDIR(require_plain(folder).st_mode):
        raise _DataError(_RESOURCE_MESSAGE)
    _check_resources(deadline)
    if shutil.disk_usage(folder).free < n + _MIN_DISK:
        raise _DataError(_RESOURCE_MESSAGE)
    opened = False
    digest = hashlib.sha256()
    remaining = n
    progress = current_upload.get()
    try:
        handle.seek(0)
        with target.open("xb") as out:
            opened = True
            while remaining:
                _check_resources(deadline)
                if shutil.disk_usage(folder).free < remaining + _MIN_DISK:
                    raise _DataError(_RESOURCE_MESSAGE)
                block = handle.read(min(remaining, _COPY_BYTES))
                if not block:
                    raise _DataError(_APPROVAL_MESSAGE)
                out.write(block)
                digest.update(block)
                remaining -= len(block)
                if progress:
                    progress.update((n - remaining)/n)
            if handle.read(1):
                raise _DataError(_APPROVAL_MESSAGE)
            out.flush()
            os.fsync(out.fileno())
        _check_path(source, stream=handle)
    except (OSError, MemoryError):
        if opened:
            target.unlink(missing_ok=True)
        raise _DataError(_RESOURCE_MESSAGE) from None
    except BaseException:
        if opened:
            target.unlink(missing_ok=True)
        raise
    return {
        "rows": observed["rows"], "columns": observed["columns"], "dates": [], "ids": [],
        "warnings": [_CHECK_MESSAGE], "storage": "parquet",
        "local_parquet_inspection": {
            "status": "metadata_only", "source_bytes": n, "source_sha256": digest.hexdigest(),
            "row_groups": observed["row_groups"],
            "declared_uncompressed_bytes": observed["declared_uncompressed_bytes"],
            "largest_row_group_bytes": observed["largest_row_group_bytes"],
        },
    }
