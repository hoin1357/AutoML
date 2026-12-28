"""Private, metadata-only app/operator relay for durable epoch checkpoints.

This directory is NOT the independent store. The trusted operator owns its
responses and supplies external pins, verifies independent CAS/readback and
treats every uncertain write as spent. No network, credential or source access.
Never restore the mailbox as a way to replay a permit; don't seed a new gate
from locally cached metadata. A replaced host with an unresolved attempt must
remain paused, even if its previous local claim file no longer exists.
"""
from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
from uuid import uuid4

from .recovery_epoch_guard import (
    RecoveryEpochBinding, RecoveryEpochManifest, _digest, _id, _identifier, _source_identity_keys, _need,
)
from .recovery_epoch_journal import (
    CheckpointEvent, DurablePhasePermit, IndependentCheckpointStore, RecoveryCheckpointJournal,
    _canonical, _fixture_only_source, _hash, _unique,
)
from .source_intake_reservation import ApprovedSource

_REQ = "recovery-checkpoint-request.v1"
_SCORE_REQ = "recovery-score-checkpoint-request.v2"
_NATIVE_REQ = "recovery-native-checkpoint-request.v3"
_ACK = "recovery-checkpoint-readback.v1"
_MAX_JOURNAL = 4 * 1024 * 1024
_MAX_MESSAGE = 6 * 1024 * 1024
_REQ_FIELDS = frozenset((
    "schema_version", "request_id", "epoch_id", "binding_sha256", "manifest_sha256",
    "store_identity_sha256", "expected_version", "prior_checkpoint_sha256",
    "source", "phase", "evidence_sha256", "observed_content_sha256",
    "next_checkpoint_sha256", "next_event_sha256", "next_journal_b64",
))
_SOURCE_FIELDS = frozenset(ApprovedSource.__dataclass_fields__)


def _version(v):
    _need(type(v) is int and 0 <= v < 2**63, "Invalid independent checkpoint version.")
    return v


def _bounded(v, upper):
    return type(v) in (int, float) and math.isfinite(v) and 0 < v <= upper


def _pins(binding, expected_binding_sha256, manifest, expected_store_identity_sha256):
    _need(type(binding) is RecoveryEpochBinding and type(manifest) is RecoveryEpochManifest,
          "Expected pinned recovery binding and exclusion manifest.")
    binding.require_manifest(manifest, expected_binding_sha256=expected_binding_sha256)
    _digest(expected_store_identity_sha256)
    return dict(epoch_id=binding.epoch_id, binding_sha256=expected_binding_sha256,
                manifest_sha256=manifest.sha256, store_identity_sha256=expected_store_identity_sha256)


def _journal(raw, pins):
    current = RecoveryCheckpointJournal.read(raw)
    _need(current.schema_version == "recovery-checkpoint-journal.v2",
          "Mailbox requires a separately pinned v2 epoch journal; no legacy replay.")
    _need((current.epoch_id, current.history_manifest_sha256, current.store_identity_sha256) ==
          (pins["epoch_id"], pins["manifest_sha256"], pins["store_identity_sha256"]),
          "Independent checkpoint identity differs.")
    return current


def _source(value):
    _need(type(value) is ApprovedSource, "Expected reviewed source metadata only.")
    # The enclosing intake type allows freeform edition/alias strings. Reject
    # auth-bearing URLs and local paths in these fields as well as in locator.
    for label in (value.family, value.edition, *value.aliases, value.locator):
        _identifier(label)
    return value


def _request_schema(source, phase):
    """No v1 request for a native non-score operation, including safe closure.

    The earlier operator implementations only accepted v1 for non-score
    requests. They must refuse these native operations before creating a
    claim. Preserve v1 only for the exact invented-source fixture namespace
    (not a caller Boolean or a mailbox assertion of fixture status), and keep
    the distinct existing v2 score authorization protocol. Source identity
    classification alone does not establish live native admission.
    """
    _source(source)
    _need(type(phase) is str and phase in (
        "source", "intake_committed", "confirmation", "confirmation_committed",
        "final", "final_committed", "completed", "closed",
    ), "Invalid checkpoint request phase.")
    if phase in ("confirmation", "final"):
        return _SCORE_REQ
    try:
        _fixture_only_source(source)
    except ValueError:
        # Mixed or invalid fixture identities never select the generic v1
        # schema. The native app still enforces its existing source-mode and
        # independently reviewed source/epoch boundaries.
        return _NATIVE_REQ
    return _REQ


def _read(path):
    # Directory ownership/access is a deployment trust boundary, not a
    # substitute for isolating the real evaluator and the independent store.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as fh:
        s = os.fstat(fd)
        _need(stat.S_ISREG(s.st_mode) and 0 < s.st_size <= _MAX_MESSAGE, "Invalid mailbox message.")
        raw = fh.read(_MAX_MESSAGE + 1)
        _need(len(raw) == s.st_size, "Mailbox message changed.")
        return raw


def _decode_message(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        _need(type(obj) is dict and raw == _canonical(obj))
        return obj
    except (ValueError, TypeError, RecursionError, UnicodeError):
        raise ValueError("Invalid canonical checkpoint message.") from None


def _decode_request(raw):
    req = _decode_message(raw)
    _need(set(req) == _REQ_FIELDS
          and type(req["source"]) is dict and set(req["source"]) == _SOURCE_FIELDS
          and type(req["source"]["aliases"]) is list and type(req["observed_content_sha256"]) is list,
          "Unexpected checkpoint request fields.")
    source = ApprovedSource(**(req["source"] | {"aliases": tuple(req["source"]["aliases"])}))
    _need(req["schema_version"] == _request_schema(source, req["phase"]),
          "Checkpoint request schema differs from source and phase; no legacy native replay.")
    return req, source


def _encode(raw):
    return base64.b64encode(raw).decode("ascii")


def _directory(path, *, create):
    p = Path(path)
    if create:
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = p.lstat()
    _need(stat.S_ISDIR(s.st_mode) and not s.st_mode & 0o077,
          "Checkpoint relay requires a dedicated owner-only directory.")
    if hasattr(os, "getuid"):
        _need(s.st_uid == os.getuid(), "Checkpoint directory owner differs.")
    return p


def _publish(path, raw):
    """Complete, exclusive publication. Existing requests/claims are never replaced."""
    _need(type(raw) is bytes and 0 < len(raw) <= _MAX_MESSAGE)
    _directory(path.parent, create=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)  # atomic no-replace, never an in-place response write
        dfd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        os.unlink(tmp)


def _path(directory, epoch_id, version):
    return directory / f"checkpoint-{_id(epoch_id)}-v{_version(version)}.request.json"


def _sibling(request_path, ext):
    return request_path.with_name(request_path.name.removesuffix(".request.json") + ext)


def _proposal(*, pins, expected_version, current, manifest, source, phase,
              evidence_sha256, observed_content_sha256, request_id):
    _source(source)
    _need(type(phase) is str and type(observed_content_sha256) is tuple)
    updated = current.next(manifest=manifest, source=source, phase=phase,
                           evidence_sha256=evidence_sha256,
                           observed_content_sha256=observed_content_sha256)
    return updated, _request_payload(pins, expected_version, current, source, updated, request_id)


def _request_payload(pins, expected_version, current, source, updated, request_id):
    nxt, event = updated.bytes, updated.events[-1]
    _need(len(nxt) <= _MAX_JOURNAL, "Independent checkpoint too large.")
    # The schema is derived, never selected by the caller; both producer and
    # independent operator/evaluator recompute it from the same exact source
    # identity and event. Older non-score native operators cannot consume v3.
    schema = _request_schema(source, event.phase)
    return dict(schema_version=schema, **pins, request_id=_id(request_id),
                         expected_version=_version(expected_version), prior_checkpoint_sha256=current.sha256,
                         source=asdict(source), phase=event.phase, evidence_sha256=event.evidence_sha256,
                         observed_content_sha256=updated.events[-1].observed_content_sha256,
                         next_checkpoint_sha256=updated.sha256, next_event_sha256=updated.events[-1].sha256,
                         next_journal_b64=_encode(nxt))


def _ack(req, request_sha256, version, back):
    _need(_version(version) > req["expected_version"], "Independent write not confirmed.")
    return dict(schema_version=_ACK, request_id=req["request_id"], request_sha256=request_sha256,
                epoch_id=req["epoch_id"], binding_sha256=req["binding_sha256"],
                manifest_sha256=req["manifest_sha256"], store_identity_sha256=req["store_identity_sha256"],
                expected_version=req["expected_version"], prior_checkpoint_sha256=req["prior_checkpoint_sha256"],
                next_event_sha256=req["next_event_sha256"], phase=req["phase"],
                committed_version=version, readback_version=version,
                readback_checkpoint_sha256=_hash(back), readback_journal_b64=_encode(back))


class RecoveryCheckpointMailbox:
    """Epoch-wide relay; only the host can bind a reviewed source to a given run."""
    def __init__(self, directory, *, binding: RecoveryEpochBinding, expected_binding_sha256: str,
                 manifest: RecoveryEpochManifest, expected_store_identity_sha256: str,
                 initial_version: int, initial_journal_bytes: bytes, expected_initial_checkpoint_sha256: str,
                 expected_source_binding_sha256: str | None = None,
                 timeout_seconds: float = 60, poll_seconds: float = .1,
                 cancelled: Callable[[], bool] | None = None):
        self._pins = _pins(binding, expected_binding_sha256, manifest, expected_store_identity_sha256)
        j = _journal(initial_journal_bytes, self._pins)
        _need(j.sha256 == _digest(expected_initial_checkpoint_sha256), "Initial checkpoint digest differs.")
        _need(_bounded(timeout_seconds, 86400) and _bounded(poll_seconds, 60)
              and (cancelled is None or callable(cancelled)), "Invalid checkpoint wait settings.")
        self._source_pin = None if expected_source_binding_sha256 is None else _digest(expected_source_binding_sha256)
        self._waiting = None
        self._initial, self._version = _version(initial_version), initial_version
        _need(initial_version >= len(j.events), "Independent version precedes journal sequence.")
        self._initial_sha, self._journal = expected_initial_checkpoint_sha256, j
        self._directory = _directory(directory, create=True)
        self._binding, self._manifest = binding, manifest
        self._timeout, self._poll, self._cancel = timeout_seconds, poll_seconds, cancelled
        self._lock, self._blocked = threading.Lock(), False

    @property
    def binding(self): return self._binding

    @property
    def manifest(self): return self._manifest

    @property
    def journal(self): return self._journal

    @property
    def initial_version(self): return self._initial

    @property
    def expected_initial_checkpoint_sha256(self): return self._initial_sha

    @property
    def expected_binding_sha256(self): return self._pins["binding_sha256"]

    @property
    def expected_store_identity_sha256(self): return self._pins["store_identity_sha256"]

    @property
    def expected_source_binding_sha256(self): return self._source_pin

    @property
    def blocked(self): return self._blocked and self._waiting is None

    @property
    def waiting_phase(self): return self._waiting

    @property
    def current_version(self): return self._version

    @property
    def checkpoint_sha256(self): return self._journal.sha256

    def checkpoint(self, *, source: ApprovedSource, phase: str, evidence_sha256: str,
                   observed_content_sha256: tuple[str, ...] = ()) -> DurablePhasePermit:
        _need(self._lock.acquire(blocking=False), "Checkpoint handshake already in progress.")
        try:
            _need(not self._blocked, "Checkpoint outcome uncertain; do not retry.")
            if self.expected_source_binding_sha256 is not None:
                _need(_source(source).binding_sha256 == self.expected_source_binding_sha256,
                      "Source differs from external run-specific binding.")
            if self._cancel and self._cancel():
                raise RuntimeError("Checkpoint cancelled before publication.")
            nxt, req = _proposal(pins=self._pins, expected_version=self.current_version,
                                 current=self.journal, manifest=self.manifest, source=source, phase=phase,
                                 evidence_sha256=evidence_sha256, observed_content_sha256=observed_content_sha256,
                                 request_id=uuid4().hex)
            raw = _canonical(req)
            path = _path(self._directory, self.binding.epoch_id, self.current_version)
            response = _sibling(path, ".response.json")
            # Fail closed from *before* any externally visible publication. No
            # waiting for old responses, reissuing a request or advancing on timeout.
            self._waiting, self._blocked = phase, True
            _need(not any(os.path.lexists(_sibling(path, x)) for x in (".claim", ".abandoned", ".response.json")),
                  "Previously used checkpoint slot; do not replay.")
            _publish(path, raw)
            until = time.monotonic() + self._timeout

            def deadline():
                if self._cancel and self._cancel():
                    raise RuntimeError("Checkpoint cancelled; do not retry.")
                remaining = until - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Independent checkpoint timed out; do not retry.")
                return remaining

            try:
                while True:
                    remaining = deadline()
                    try:
                        got = _read(response)
                    except FileNotFoundError:
                        time.sleep(min(self._poll, remaining))
                        continue
                    _need(not os.path.lexists(_sibling(path, ".abandoned"))
                          and _read(_sibling(path, ".claim")) == _hash(raw).encode("ascii"),
                          "Checkpoint claim missing or different; no permit.")
                    ack = _decode_message(got)
                    ver = _version(ack.get("committed_version"))
                    expected = _ack(req, _hash(raw), ver, nxt.bytes)
                    _need(got == _canonical(expected), "Independent checkpoint acknowledgment differs.")
                    deadline()
                    break
            except BaseException:
                # Best effort only: an operator may already have attempted CAS.
                # Never use the presence *or absence* of this marker to retry.
                try:
                    _publish(_sibling(path, ".abandoned"), _hash(raw).encode("ascii"))
                except (OSError, ValueError):
                    pass
                raise
            self._journal, self._version, self._blocked = nxt, ver, False
            return DurablePhasePermit(nxt.epoch_id, ver, nxt.sha256, nxt.events[-1].sha256, phase)
        finally:
            self._waiting = None
            self._lock.release()


@dataclass(frozen=True)
class ClaimedCheckpoint:
    """Volatile result for trusted operator only, not a permit; never restore/reissue."""
    request_path: Path
    request_bytes: bytes
    next_journal_bytes: bytes
    expected_version: int

    @property
    def request_sha256(self): return _hash(self.request_bytes)


def claim_checkpoint_request(request_path, *, binding: RecoveryEpochBinding, expected_binding_sha256: str,
                             manifest: RecoveryEpochManifest, expected_store_identity_sha256: str,
                             current_version: int, current_journal_bytes: bytes) -> ClaimedCheckpoint:
    """Reconstruct on authoritative prior bytes; claim write-once before asking for CAS."""
    path = Path(request_path)
    _directory(path.parent, create=False)
    pins = _pins(binding, expected_binding_sha256, manifest, expected_store_identity_sha256)
    _need(path == _path(path.parent, binding.epoch_id, current_version), "Checkpoint version path differs.")
    raw = _read(path)
    req, source = _decode_request(raw)
    prior = _journal(current_journal_bytes, pins)
    _need(current_version >= len(prior.events), "Independent version precedes journal sequence.")
    nxt, expected = _proposal(pins=pins, expected_version=current_version, current=prior,
                              manifest=manifest, source=source, phase=req["phase"],
                              evidence_sha256=req["evidence_sha256"], request_id=req["request_id"],
                              observed_content_sha256=tuple(req["observed_content_sha256"]))
    _need(raw == _canonical(expected), "Checkpoint proposal disagrees with verified prior journal or pins.")
    _need(not any(os.path.lexists(_sibling(path, x)) for x in (".abandoned", ".response.json")),
          "Abandoned/used checkpoint request; do not retry.")
    _publish(_sibling(path, ".claim"), _hash(raw).encode("ascii"))
    return ClaimedCheckpoint(path, raw, nxt.bytes, current_version)


def confirm_checkpoint_readback(claim: ClaimedCheckpoint, *, committed_version: int, readback_version: int,
                                readback_journal_bytes: bytes) -> Path:
    """Only call from trusted operator after reading the independent store again."""
    _need(type(claim) is ClaimedCheckpoint and _version(committed_version) == _version(readback_version)
          and committed_version > claim.expected_version
          and type(readback_journal_bytes) is bytes and readback_journal_bytes == claim.next_journal_bytes,
          "Independent checkpoint readback differs; no permit.")
    path = claim.request_path
    _need(not os.path.lexists(_sibling(path, ".abandoned"))
          and _read(path) == claim.request_bytes
          and _read(_sibling(path, ".claim")) == claim.request_sha256.encode("ascii"),
          "Abandoned or substituted checkpoint request; no permit.")
    req, _source_value = _decode_request(claim.request_bytes)
    ack = _ack(req, claim.request_sha256, committed_version, readback_journal_bytes)
    response = _sibling(path, ".response.json")
    _publish(response, _canonical(ack))
    return response


def service_checkpoint_request(request_path, *, store: IndependentCheckpointStore,
                               binding: RecoveryEpochBinding, expected_binding_sha256: str,
                               manifest: RecoveryEpochManifest, expected_store_identity_sha256: str,
                               fixture_source: ApprovedSource) -> Path:
    """Invented synthetic fixture harness only. Actual operation uses native operator.

    The caller pins an invented source independently, not from this mailbox.
    It must be a source that the app's actual source mode rejects. This is not
    a boolean bypass for live score review, nor a connector integration.
    """
    _fixture_only_source(fixture_source)
    current_version, raw = store.read()
    claim = claim_checkpoint_request(request_path, binding=binding, expected_binding_sha256=expected_binding_sha256,
                                     manifest=manifest, expected_store_identity_sha256=expected_store_identity_sha256,
                                     current_version=current_version, current_journal_bytes=raw)
    event=RecoveryCheckpointJournal.read(claim.next_journal_bytes).events[-1]
    _need((event.family,event.source_binding_sha256)==(fixture_source.family,fixture_source.binding_sha256),
          'Generic fixture CAS cannot service another source.')
    new_version = store.compare_and_swap(claim.expected_version, claim.next_journal_bytes)
    back_version, back = store.read()
    return confirm_checkpoint_readback(claim, committed_version=new_version, readback_version=back_version,
                                       readback_journal_bytes=back)


class RecoveryCheckpointReader:
    """Independent *local* check in a restricted evaluator; never fetch or write.

    Trusted launcher passes external pins, not candidate input. Call only after
    the primary gate returned. This proves exact operator-acknowledged bytes
    against the prior pin; a shared directory is not an independent CAS store.
    The evaluator must separately enforce its native one-shot ledger and grant.
    """
    def __init__(self, directory, *, expected_binding_sha256: str, epoch_id: str,
                 expected_manifest_sha256: str, expected_store_identity_sha256: str,
                 expected_source_binding_sha256: str, initial_version: int,
                 expected_initial_checkpoint_sha256: str):
        self._directory = _directory(directory, create=False)
        self._pins = dict(binding_sha256=_digest(expected_binding_sha256), epoch_id=_id(epoch_id),
                          manifest_sha256=_digest(expected_manifest_sha256),
                          store_identity_sha256=_digest(expected_store_identity_sha256))
        self._source_pin = _digest(expected_source_binding_sha256)
        self._version, self._sha = _version(initial_version), _digest(expected_initial_checkpoint_sha256)
        self._lock, self._blocked = threading.Lock(), False

    @property
    def current_version(self): return self._version

    @property
    def checkpoint_sha256(self): return self._sha

    def verify(self, *, source: ApprovedSource, phase: str, evidence_sha256: str,
               observed_content_sha256: tuple[str, ...] = ()) -> DurablePhasePermit:
        """Fail closed on missing proof, skipped/repeated step or evidence disagreement."""
        _need(self._lock.acquire(blocking=False), "Checkpoint proof reader busy.")
        try:
            _need(not self._blocked, "Checkpoint proof already failed; stop.")
            self._blocked = True
            _need(_source(source).binding_sha256 == self._source_pin, "Evaluator source binding differs.")
            _need(type(phase) is str and type(observed_content_sha256) is tuple)
            _directory(self._directory, create=False)
            path = _path(self._directory, self._pins["epoch_id"], self.current_version)
            raw = _read(path)
            _need(not os.path.lexists(_sibling(path, ".abandoned"))
                  and _read(_sibling(path, ".claim")) == _hash(raw).encode("ascii"),
                  "Checkpoint proof abandoned or claim differs.")
            req, request_source = _decode_request(raw)
            _need(request_source == source and type(req["next_journal_b64"]) is str)
            try:
                data = base64.b64decode(req["next_journal_b64"], validate=True)
            except (ValueError, UnicodeError):
                raise ValueError("Invalid checkpoint proof encoding.") from None
            nxt = _journal(data, self._pins)
            _need(bool(nxt.events), "No checkpoint event to verify.")
            prior = replace(nxt, events=nxt.events[:-1])
            _need(self._sha == prior.sha256 and self.current_version >= len(prior.events),
                  "Checkpoint proof prior is not the evaluator's pinned cursor.")
            keys = _source_identity_keys(source) if phase == "source" else set()
            event = CheckpointEvent(len(prior.events)+1, prior.events[-1].sha256 if prior.events else "0"*64,
                                    source.family, self._source_pin, phase, _digest(evidence_sha256),
                                    tuple(keys), observed_content_sha256)
            _need(event == nxt.events[-1], "Checkpoint event does not match evaluator evidence.")
            expect = _request_payload(self._pins, self.current_version, prior, source, nxt, req["request_id"])
            _need(raw == _canonical(expect), "Checkpoint proof request differs from evaluator's pins.")
            got = _read(_sibling(path, ".response.json"))
            ack = _decode_message(got)
            ver = _version(ack.get("committed_version"))
            _need(got == _canonical(_ack(expect, _hash(raw), ver, data)),
                  "Checkpoint proof readback differs; no permit.")
            self._version, self._sha, self._blocked = ver, nxt.sha256, False
            return DurablePhasePermit(nxt.epoch_id, ver, nxt.sha256, event.sha256, phase)
        finally:
            self._lock.release()
