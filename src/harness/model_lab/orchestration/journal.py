"""Atomic write-ahead snapshots with recovery and a process-scoped writer lock."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from harness.contracts.common import canonical_sha256


def atomic_json(path: Path, value) -> None:
    _atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8"))


def _atomic_bytes(path, content):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".design-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        delay = 0.025
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                temporary = None
                break
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 0.25)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class DesignJournal:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.output_dir / "design_journal.jsonl"
        self.state_path = self.output_dir / "orchestration_state.json"

    @contextmanager
    def exclusive(self):
        """OS releases the advisory lock on process death; no stale lock deletion."""
        with (self.output_dir / ".design.lock").open("a+b") as stream:
            stream.seek(0, 2)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield self
            finally:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_UN)

    def restore(self) -> dict:
        if not self.journal_path.exists():
            raise ValueError("No design journal to resume.")
        events = [json.loads(line) for line in self.journal_path.read_text(encoding="utf-8").splitlines()]
        if not events:
            raise ValueError("Empty design journal.")
        for index, event in enumerate(events, 1):
            if event["sequence"] != index or event["sha256"] != canonical_sha256(event["state"]):
                raise ValueError("Design journal integrity check failed.")
        state = events[-1]["state"]
        # The journal is committed first. Repair a missing/stale state mirror.
        atomic_json(self.state_path, state)
        return state

    def record(self, state: dict, event: str) -> None:
        previous = self.journal_path.read_bytes() if self.journal_path.exists() else b""
        sequence = len(previous.splitlines()) + 1
        entry = {"sequence": sequence, "event": event, "sha256": canonical_sha256(state), "state": state}
        encoded = (json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        # Replacing the complete JSONL avoids torn appends on Windows.
        _atomic_bytes(self.journal_path, previous + encoded)
        atomic_json(self.state_path, state)
