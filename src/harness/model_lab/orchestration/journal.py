"""Atomic write-ahead snapshots with recovery and a process-scoped writer lock."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

from harness._artifact_io import write_atomic_bytes as _atomic_bytes, write_atomic_chunks
from harness.contracts.common import canonical_sha256


def atomic_json(path: Path, value) -> None:
    _atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8"))


def read_design_journal(path: Path, *, allow_legacy=False) -> tuple[dict | None, int]:
    """Verify every snapshot but retain only the latest. Older reports have event-only logs."""
    state = None
    count = 0
    with path.open(encoding="utf-8-sig" if allow_legacy else "utf-8") as stream:
        for line in stream:
            if allow_legacy and line.isspace():
                continue
            event = json.loads(line)
            count += 1
            if allow_legacy and state is None and isinstance(event, dict) and "state" not in event:
                continue
            if (not isinstance(event, dict) or (count > 1 and state is None)
                    or type(event.get("sequence")) is not int or event["sequence"] != count
                    or not isinstance(event.get("state"), dict)
                    or event.get("sha256") != canonical_sha256(event["state"])):
                raise ValueError("Design journal integrity check failed.")
            state = event["state"]
    return state, count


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
        state, _ = read_design_journal(self.journal_path)
        if state is None:
            raise ValueError("Empty design journal.")
        # The journal is committed first. Repair a missing/stale state mirror.
        atomic_json(self.state_path, state)
        return state

    def _journal_chunks(self, state, event):
        # Count while staging the old bytes. Close the reader before Windows
        # replaces the journal, even when the journal is larger than memory.
        sequence = 1
        if self.journal_path.exists():
            newline = True
            with self.journal_path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    sequence += chunk.count(b"\n")
                    newline = chunk.endswith(b"\n")
                    yield chunk
            if not newline:
                yield b"\n"
                sequence += 1
        entry = {"sequence": sequence, "event": event, "sha256": canonical_sha256(state), "state": state}
        yield (json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    def record(self, state: dict, event: str) -> None:
        # Replacing the complete JSONL avoids torn appends on Windows.
        write_atomic_chunks(self.journal_path, self._journal_chunks(state, event))
        atomic_json(self.state_path, state)
