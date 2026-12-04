"""Small, cross-platform primitives for appending to local JSONL ledgers."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path

from harness.contracts.common import canonical_json


@contextmanager
def ledger_lock(path: Path) -> Iterator[None]:
    """Serialize readers and writers across processes even before the ledger exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("ab") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def read_jsonl(path: Path) -> list[dict]:
    """Read complete records while holding the lock. Reject an interrupted append."""
    try:
        contents = path.read_bytes()
    except FileNotFoundError:
        return []
    if contents and not contents.endswith(b"\n"):
        raise ValueError(f"Incomplete final record in {path.name}")
    records = []
    try:
        for line in contents.split(b"\n")[:-1]:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            records.append(value)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"Invalid JSONL record in {path.name} at line {len(records) + 1}") from error
    return records


def append_jsonl(path: Path, value: dict) -> None:
    """Append a complete record under the caller's lock and persist it before returning."""
    line = canonical_json(value) + b"\n"
    with path.open("ab", buffering=0) as stream:
        stream.seek(0, os.SEEK_END)
        prior_size = stream.tell()
        try:
            if stream.write(line) != len(line):
                raise OSError(f"Short append to {path.name}")
            os.fsync(stream.fileno())
        except OSError:
            # Undo only our uncommitted bytes. Earlier records remain byte-for-byte intact.
            stream.truncate(prior_size)
            os.fsync(stream.fileno())
            raise
