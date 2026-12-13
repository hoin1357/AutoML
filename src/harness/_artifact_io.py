"""Bounded reads, canonical hashes, and staged publication for artifacts."""

from collections.abc import Iterable
import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


def json_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class ArtifactIntegrityError(RuntimeError):
    pass


def write_atomic_bytes(path: Path, content: bytes) -> None:
    """Flush a complete file before replacing its destination."""
    write_atomic_chunks(path, (content,))


def _retry_windows_lock(operation, *, retries):
    """Windows may briefly deny reads as well as replacement during publication."""
    delay = 0.025
    for attempt in range(retries + 1):
        try:
            return operation()
        except PermissionError:
            if os.name != "nt" or attempt == retries:
                raise
            sleep(delay)
            delay = min(delay * 2, 0.25)


def write_atomic_chunks(path: Path, chunks: Iterable[bytes]) -> None:
    """Publish only after the input has been fully consumed and flushed."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".artifact-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.writelines(chunks)
            stream.flush()
            os.fsync(stream.fileno())
        _retry_windows_lock(lambda: os.replace(temporary, path), retries=27)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def require_plain(path: Path):
    details = path.lstat()
    if stat.S_ISLNK(details.st_mode) or (
        getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ArtifactIntegrityError("Artifact storage contains an indirect path.")
    return details


def publish_staged_directory(
    staging: Path, destination: Path, *, retries: int = 12, base_delay: float = 0.05,
) -> None:
    """Publish to an unused path, retrying transient locks on the staged directory."""
    if retries < 0 or base_delay < 0:
        raise ValueError("Directory publication retries and delay must be nonnegative.")
    for attempt in range(retries + 1):
        try:
            destination.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"Artifact output path already exists: {destination}")

        try:
            staging.rename(destination)
        except FileExistsError as error:
            raise ValueError(f"Artifact output path already exists: {destination}") from error
        except OSError as error:
            if attempt == retries or not (
                isinstance(error, PermissionError) or getattr(error, "winerror", None) in {5, 32}
            ):
                raise
            sleep(min(0.5, base_delay * (attempt + 1)))
        else:
            return


def read_artifact_bytes(path: Path, *, limit=70_000_000):
    def read():
        meta = require_plain(path)
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= limit:
            raise ValueError("Invalid regular artifact file or size.")
        return path.read_bytes()

    return _retry_windows_lock(read, retries=4)


def read_json(path):
    return json.loads(read_artifact_bytes(Path(path)))
