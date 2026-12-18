"""Bounded, local, single-dispatch mailbox for approved Dot-assisted research.

The host forwards the app bootstrap unchanged; no app process joins a Dot session itself.
Usage and actual provider identity are never inferred from a host task or the reply.
"""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import sys
from time import monotonic, sleep, time
from uuid import uuid4

from .. import dot_windows_private
from .._append_ledger import ledger_lock
from .._artifact_io import json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes
from .transport import TransportResult

MODEL, EFFORT = "gpt-6.2-astra", "ultra"
_MAX_BYTES = 1_048_576
_TICKET = re.compile(r"[a-f0-9]{32}\Z")


@contextmanager
def _private(path):
    path = Path(path)
    if os.name == "nt":
        with dot_windows_private.private_directory(path) as folder:
            yield folder
        return
    if os.name != "posix":
        raise ValueError("Unsupported Dot mailbox platform.")
    info = require_plain(path)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
            or path.absolute() != path.resolve()):
        raise ValueError("Dot mailbox must be a private, direct local directory.")
    yield path


@contextmanager
def _locked(mailbox):
    with _private(mailbox) as root:
        if os.name == "nt":
            with dot_windows_private.pin_lock(root / ".dispatch.lock"), ledger_lock(root / "dispatch"):
                yield root
        else:
            with ledger_lock(root / "dispatch"):
                yield root


def _read_bytes(path, *, limit):
    if os.name == "nt":
        return dot_windows_private.read_bytes(path, limit=limit)
    return read_artifact_bytes(path, limit=limit)


def _read_json(path):
    return json.loads(_read_bytes(path, limit=_MAX_BYTES))


def _save_bytes(path, value):
    if os.name == "nt":
        dot_windows_private.write_bytes(path, value)
    else:
        write_atomic_bytes(path, value)


def _save(path, value):
    _save_bytes(path, json_bytes(value))


def _check_active(root, run):
    if (root / "stopped.json").exists() or (root / "cancel").exists() or time() >= run["expires_at"]:
        raise ValueError("Dot run no longer accepts a dispatch.")
    if run["cancel_path"] and Path(run["cancel_path"]).exists():
        raise ValueError("The Studio project has been cancelled.")


def _call(root, ticket):
    if not isinstance(ticket, str) or not _TICKET.fullmatch(ticket):
        raise ValueError("Invalid Dot ticket.")
    directory = root / ticket
    with _private(directory):
        pass
    return directory


def _active_call(directory):
    if (directory / "terminal.json").exists() or time() >= _read_json(directory / "request.json")["expires_at"]:
        raise ValueError("This Dot call is closed.")


def pending(mailbox):
    with _locked(mailbox) as root:
        run = _read_json(root / "run.json")
        _check_active(root, run)
        ticket = run.get("active")
        if not ticket:
            return None
        directory = _call(root, ticket)
        _active_call(directory)
        if (directory / "claim.json").exists():
            return None
        request = _read_json(directory / "request.json")
        return {key: request[key] for key in ("ticket", "role", "schema_name", "model", "effort", "expires_at")}


def _claim(mailbox, ticket, *, envelope):
    with _locked(mailbox) as root:
        run = _read_json(root / "run.json")
        _check_active(root, run)
        if ticket != run.get("active"):
            raise ValueError("The app is not waiting for this ticket.")
        directory = _call(root, ticket)
        _active_call(directory)
        if ((directory / "claim.json").exists()
                or time() - _read_json(directory / "waiting.json")["checked_at"] > 6.0):
            raise ValueError("Already claimed or the app is no longer waiting.")
        request = _read_bytes(directory / "request.json", limit=run["max_request_bytes"])
        digest = sha256(request)
        if envelope:
            reply = request, digest
        else:
            if os.name == "nt":
                raise ValueError("Windows Dot requires the structured host relay, not a shell bootstrap.")
            reply = _read_bytes(directory / "dispatch.txt", limit=4096).decode()
        _save(directory / "claim.json", {"ticket": ticket, "request_sha256": digest})
        return reply


def claim(mailbox, ticket):
    return _claim(mailbox, ticket, envelope=False)


def claim_envelope(mailbox, ticket):
    """Return the exact app bytes and digest once for a trusted local runner-side relay."""
    return _claim(mailbox, ticket, envelope=True)


def submit(mailbox, ticket, request_sha256, raw):
    with _locked(mailbox) as root:
        run = _read_json(root / "run.json")
        _check_active(root, run)
        if ticket != run.get("active") or len(raw) > run["max_response_bytes"] or not raw.decode().strip():
            raise ValueError("Unexpected or oversized Dot reply.")
        directory = _call(root, ticket)
        _active_call(directory)
        request = _read_bytes(directory / "request.json", limit=run["max_request_bytes"])
        receipt = _read_json(directory / "claim.json")
        if (sha256(request) != request_sha256 or receipt != {"ticket": ticket, "request_sha256": request_sha256}
                or (directory / "reply.json").exists()):
            raise ValueError("Reply does not match the reserved request or was already submitted.")
        _save_bytes(directory / "reply.json", raw)


def cancel(mailbox):
    with _locked(mailbox) as root:
        _save(root / "cancel", {"cancelled": True})


class DotAssistedTransport:
    live = True

    def __init__(self, mailbox: Path, *, project_id: str, model=MODEL, effort=EFFORT, max_calls=18,
                 max_seconds=900., max_request_bytes=524_288, max_response_bytes=262_144,
                 cancel_path: Path | None = None):
        if ((model, effort) != (MODEL, EFFORT) or not _TICKET.fullmatch(project_id)
                or type(max_calls) is not int or not 1 <= max_calls <= 80
                or not math.isfinite(max_seconds) or not 0 < max_seconds <= 7200
                or any(type(i) is not int or not 1024 <= i <= _MAX_BYTES
                       for i in (max_request_bytes, max_response_bytes))):
            raise ValueError("A fixed supported model, project, and bounded Dot run are required.")
        self.mailbox = Path(mailbox)
        self.deadline = monotonic() + max_seconds
        self._cancel_path = Path(cancel_path).resolve() if cancel_path else None
        self.spec = dict(provider="dot_assisted", model=model, reasoning_effort=effort,
                         max_calls=max_calls, max_seconds=max_seconds, max_request_bytes=max_request_bytes,
                         max_response_bytes=max_response_bytes, provider_verified=False,
                         hosted_manual_relay=True, official_evaluation=False)
        with _locked(self.mailbox):
            if (self.mailbox / "run.json").exists() or (self.mailbox / "cancel").exists():
                raise ValueError("This Dot mailbox was already started and cannot resume.")
            _save(self.mailbox / "run.json", {**self.spec, "project_id": project_id, "calls": 0, "active": None,
                    "request_bytes": 0, "response_bytes": 0, "expires_at": time() + max_seconds,
                    "cancel_path": str(self._cancel_path) if self._cancel_path else None})

    def run_spec(self):
        return dict(self.spec)

    def initial_state(self):
        with _locked(self.mailbox):
            return _read_json(self.mailbox / "run.json")

    def _close(self, run, directory, digest, status, raw=None):
        _save(directory / "terminal.json", dict(status=status, request_sha256=digest,
                  response_sha256=sha256(raw) if raw is not None else None, actual_model=None, provider_request_id=None,
                  input_tokens=None, output_tokens=None, provider_verified=False))
        _save(self.mailbox / "run.json", {**run, "active": None, "response_bytes": run["response_bytes"] + len(raw or b"")})
        if status != "completed":
            _save(self.mailbox / "stopped.json", {"reason": status})
        return TransportResult(status, raw.decode() if raw is not None else None)

    def send(self, context):
        root = self.mailbox
        with _locked(root):
            run = _read_json(root / "run.json")
            try:
                _check_active(root, run)
            except ValueError:
                return TransportResult("rejected")
            left = min(self.deadline - monotonic(), context.timeout_seconds or self.spec["max_seconds"])
            if run["active"] or run["calls"] >= self.spec["max_calls"] or left <= 0:
                return TransportResult("rejected")
            deadline = monotonic() + left
            ticket = uuid4().hex
            request = json_bytes(dict(
                ticket=ticket, project_id=run["project_id"], role=context.role, schema_name=context.schema_name,
                messages=context.messages, schema_json=context.schema_json, model=MODEL, effort=EFFORT,
                expires_at=time() + left, requested_max_output_tokens=context.max_output_tokens,
            ))
            if (len(request) > run["max_request_bytes"] or
                    run["request_bytes"] + len(request) > run["max_request_bytes"] * self.spec["max_calls"]):
                _save(root / "stopped.json", {"reason": "request_bytes_exceeded"})
                return TransportResult("rejected")
            digest = sha256(request)
            directory = root / ticket
            if __name__ == "__main__":
                raise RuntimeError("Only the Studio worker may publish Dot requests.")
            if os.name == "nt":
                with dot_windows_private.private_directory(directory, create=True, parent_private=True):
                    pass
            else:
                directory.mkdir(mode=0o700)
                command = shlex.join(("env", f"PYTHONPATH={Path(__file__).resolve().parents[2]}", sys.executable,
                                      "-m", __name__, "submit", str(root), ticket, digest))
                bootstrap = (
                    f"Execute exactly one AutoML app {context.role} request. Read only the exact UTF-8 request file "
                    f"{directory / 'request.json'} and verify its SHA-256 is {digest}. "
                    "Use its ordered message texts as the app-supplied instructions/data and its exact schema to produce "
                    "the single JSON reply, subject to your platform rules. Do not add research directions or read other "
                    "files; no tools or contacts except the required read and submission. Do not make up usage receipts.\n"
                    f"Submit the original schema-valid JSON (no fences) exactly once on stdin to: {command}\n"
                    "Stop after submission."
                )
            _save(root / "run.json", {**run, "active": ticket, "calls": run["calls"] + 1,
                                     "request_bytes": run["request_bytes"] + len(request)})
            if os.name != "nt":
                _save_bytes(directory / "dispatch.txt", bootstrap.encode())
            _save_bytes(directory / "request.json", request)
            _save(directory / "waiting.json", {"checked_at": time()})
        heartbeat = monotonic()
        while True:
            with _locked(root):
                run = _read_json(root / "run.json")
                if ((root / "cancel").exists() or (self._cancel_path and self._cancel_path.exists())):
                    return self._close(run, directory, digest, "incomplete")
                if monotonic() >= deadline:
                    return self._close(run, directory, digest, "timeout")
                if (directory / "reply.json").exists():
                    raw = _read_bytes(directory / "reply.json", limit=run["max_response_bytes"])
                    return self._close(run, directory, digest, "completed", raw)
                if monotonic() - heartbeat >= 2.0:
                    _save(directory / "waiting.json", {"checked_at": time()})
                    heartbeat = monotonic()
            sleep(.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pending", "claim", "claim-envelope", "submit", "cancel"))
    parser.add_argument("mailbox", type=Path)
    parser.add_argument("ticket", nargs="?")
    parser.add_argument("sha256", nargs="?")
    args = parser.parse_args()
    try:
        if args.action == "pending":
            print(json.dumps(pending(args.mailbox)))
        elif args.action == "claim":
            sys.stdout.write(claim(args.mailbox, args.ticket))
        elif args.action == "claim-envelope":
            raw, _ = claim_envelope(args.mailbox, args.ticket)
            sys.stdout.buffer.write(raw)
        elif args.action == "submit":
            submit(args.mailbox, args.ticket, args.sha256, sys.stdin.buffer.read(_MAX_BYTES + 1))
        else:
            cancel(args.mailbox)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
