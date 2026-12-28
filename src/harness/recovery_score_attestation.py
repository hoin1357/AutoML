"""Metadata-only evidence for the native v2 score checkpoint relay.

A sidecar is a claim about an already verified app operation, not authority to
score. The operator MUST independently reconstruct its expected typed evidence
from the original registered claim, verified role trace, frozen artifact and
phase receipt, not from a checkpoint request or from this sidecar. The child
checks the narrower independently pinned projection before consuming the durable
checkpoint. Neither reader obtains a source, opens evaluation data or scores.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import stat
from uuid import uuid4

from ._artifact_io import json_bytes, sha256
from .recovery_epoch_guard import _digest, _id
from .recovery_epoch_journal import RecoveryCheckpointJournal, _unique

_SCHEMA = "native-loop-recovery-score-attestation.v1"
_SCORE = "native-loop-recovery-score-spend.v1"
_MAX_BYTES = 8192
_MAX_TRIALS = 8  # original native v2 protocol, not a configurable relay input
_PHASES = ("confirmation", "final")
_METRICS = ("mae", "rmse", "brier", "log_loss", "accuracy", "balanced_accuracy", "macro_f1")


def _need(ok):
    if not ok:
        raise ValueError("native_loop_score_attestation_unverified")


def _version(v):
    _need(type(v) is int and 0 <= v < 2**63)
    return v


@dataclass(frozen=True, slots=True)
class ScoreAttestationScope:
    """Pin this epoch/project claim to exactly one independent journal head."""
    epoch_id: str
    binding_sha256: str
    manifest_sha256: str
    store_identity_sha256: str
    expected_version: int
    prior_checkpoint_sha256: str
    source_binding_sha256: str
    source_receipt_sha256: str
    authority_sha256: str
    claim_id_sha256: str

    def __post_init__(self):
        _id(self.epoch_id)
        _version(self.expected_version)
        for name in (
            "binding_sha256", "manifest_sha256", "store_identity_sha256",
            "prior_checkpoint_sha256", "source_binding_sha256",
            "source_receipt_sha256", "authority_sha256", "claim_id_sha256",
        ):
            _digest(getattr(self, name))


@dataclass(frozen=True, slots=True)
class ScoreGrant:
    """Exactly the wire fields of the native score grant; no arbitrary body."""
    phase: str
    metric: str
    artifact_sha256: str
    search_projection_sha256: str
    grant_sha256: str
    previous_receipt_sha256: str | None
    selection_sha256: str
    measurement_sha256: str

    def __post_init__(self):
        _need(type(self.phase) is str and self.phase in _PHASES
              and type(self.metric) is str and self.metric in _METRICS)
        for name in (
            "artifact_sha256", "search_projection_sha256", "grant_sha256",
            "selection_sha256", "measurement_sha256",
        ):
            _digest(getattr(self, name))
        if self.phase == "confirmation":
            _need(self.previous_receipt_sha256 is None)
        else:
            _digest(self.previous_receipt_sha256)

    @classmethod
    def from_wire(cls, value):
        _need(type(value) is dict and set(value) == set(cls.__dataclass_fields__))
        return cls(**value)

    @property
    def wire(self):
        return asdict(self)


def _roles(value, phase):
    # Ordered names eliminate ambiguous prefixes, omissions and reordered
    # hashes. They mirror the existing loop role order. No role texts/answers,
    # candidate names, paths, scores or input payloads are serialized here.
    _need(type(value) is tuple and 6 <= len(value) <= 6 + _MAX_TRIALS + 1)
    for pair in value:
        _need(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is str)
        _digest(pair[1])
    stages = tuple(pair[0] for pair in value)
    prefix = (("join",) if stages[0] == "join" else ()) + (
        "outer", "inner", "consultation", "ontology", "search",
    )
    suffix = ("prefinal",) if phase == "final" else ()
    n = len(stages) - len(prefix) - len(suffix)
    _need(1 <= n <= _MAX_TRIALS and stages == prefix + tuple(
        f"decision_{i + 1}" for i in range(n)
    ) + suffix and len({pair[1] for pair in value}) == len(value))


@dataclass(frozen=True, slots=True)
class ScoreAttestation:
    scope: ScoreAttestationScope
    grant: ScoreGrant
    ordered_roles: tuple[tuple[str, str], ...]
    frozen_sha256: str
    schema_version: str = _SCHEMA

    def __post_init__(self):
        _need(type(self.scope) is ScoreAttestationScope
              and type(self.grant) is ScoreGrant
              and type(self.schema_version) is str and self.schema_version == _SCHEMA)
        self.scope.__post_init__()
        self.grant.__post_init__()
        _digest(self.frozen_sha256)
        _roles(self.ordered_roles, self.grant.phase)

    @property
    def evidence_sha256(self):
        # The original app's exact frozen/spend digest, reproduced rather than
        # copied from the mailbox request or treated as an independent permit.
        return sha256(json_bytes(dict(
            kind=_SCORE,
            source_receipt_sha256=self.scope.source_receipt_sha256,
            authority_sha256=self.scope.authority_sha256,
            grant=self.grant.wire,
            frozen_sha256=self.frozen_sha256,
        )))

    @property
    def bytes(self):
        return json_bytes(asdict(self) | {"evidence_sha256": self.evidence_sha256})

    @property
    def sha256(self):
        return sha256(self.bytes)

    @classmethod
    def read(cls, raw):
        try:
            _need(type(raw) is bytes and 0 < len(raw) <= _MAX_BYTES)
            obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            _need(type(obj) is dict and
                  set(obj) == set(cls.__dataclass_fields__) | {"evidence_sha256"})
            s, g, roles = obj["scope"], obj["grant"], obj["ordered_roles"]
            _need(type(s) is dict and set(s) == set(ScoreAttestationScope.__dataclass_fields__)
                  and type(roles) is list and all(type(x) is list for x in roles))
            a = cls(
                ScoreAttestationScope(**s), ScoreGrant.from_wire(g),
                tuple(tuple(x) for x in roles), obj["frozen_sha256"], obj["schema_version"],
            )
            _need(raw == a.bytes and obj["evidence_sha256"] == a.evidence_sha256)
            return a
        except (ValueError, TypeError, KeyError, RecursionError, UnicodeError):
            raise ValueError("native_loop_score_attestation_unverified") from None


def _filename(scope, grant):
    _need(type(scope) is ScoreAttestationScope and type(grant) is ScoreGrant)
    scope.__post_init__()
    grant.__post_init__()
    return f"score-{scope.epoch_id}-v{scope.expected_version}-{grant.phase}.attestation.json"


def _owner_mode(st, allowed_modes, *, directory=False):
    _need((stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode))
          and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) in allowed_modes)


@contextmanager
def _open_directory(directory):
    # The managed cloud POSIX deployment can check the owner/mode and do
    # descriptor-relative, no-follow I/O. Fail closed when those controls are
    # unavailable; this is not an assertion about Windows ACLs.
    _need(os.name == "posix" and hasattr(os, "geteuid") and
          all(hasattr(os, attr) for attr in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")))
    path = Path(directory).absolute()
    try:
        _need(path.resolve(strict=True) == path)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except (OSError, ValueError, RuntimeError):
        raise ValueError("native_loop_score_attestation_unverified") from None
    try:
        _owner_mode(os.fstat(fd), (0o700,), directory=True)
        yield path, fd
    finally:
        os.close(fd)


def _read(fd, name):
    try:
        f = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(f, "rb") as fh:
            before = os.fstat(fh.fileno())
            _owner_mode(before, (0o600, 0o400))
            _need(before.st_nlink == 1 and 0 < before.st_size <= _MAX_BYTES)
            raw = fh.read(_MAX_BYTES + 1)
            after = os.fstat(fh.fileno())
            _need(len(raw) == before.st_size and after.st_size == before.st_size
                  and after.st_nlink == 1 and after.st_mtime_ns == before.st_mtime_ns
                  and after.st_ctime_ns == before.st_ctime_ns)
            return ScoreAttestation.read(raw)
    except OSError:
        raise ValueError("native_loop_score_attestation_unverified") from None


def publish_score_attestation(directory, *, attestation: ScoreAttestation) -> Path:
    """Create a fresh private sidecar, flush, link without replacement, read back.

    Any collision (including an identical old sidecar), partial/uncertain
    publication or changed readback is terminal for the calling attempt.
    """
    _need(type(attestation) is ScoreAttestation)
    attestation.__post_init__()
    raw = attestation.bytes
    _need(0 < len(raw) <= _MAX_BYTES)
    name = _filename(attestation.scope, attestation.grant)
    with _open_directory(directory) as (path, dfd):
        tmp = f".score-writing-{uuid4().hex}"
        created = False
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=dfd)
            created = True
            with os.fdopen(fd, "wb") as fh:
                os.fchmod(fh.fileno(), 0o600)
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.link(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd, follow_symlinks=False)
            os.unlink(tmp, dir_fd=dfd)
            created = False
            os.fsync(dfd)
            _need(_read(dfd, name).bytes == raw)
            return path / name
        except FileExistsError:
            raise FileExistsError("native_loop_score_attestation_collision") from None
        except OSError:
            raise ValueError("native_loop_score_attestation_unverified") from None
        finally:
            if created:
                os.unlink(tmp, dir_fd=dfd)


def read_score_attestation(directory, *, expected_scope: ScoreAttestationScope,
                           expected_grant: ScoreGrant, expected_frozen_sha256: str) -> ScoreAttestation:
    """Read-only child projection check. This does NOT authenticate role evidence."""
    name = _filename(expected_scope, expected_grant)
    _digest(expected_frozen_sha256)
    with _open_directory(directory) as (_, dfd):
        actual = _read(dfd, name)
    _need((actual.scope, actual.grant, actual.frozen_sha256) ==
          (expected_scope, expected_grant, expected_frozen_sha256))
    return actual


def verify_score_attestation(directory, *, expected: ScoreAttestation,
                             current_version: int,
                             current_journal: RecoveryCheckpointJournal) -> ScoreAttestation:
    """Full read-only match to independently derived evidence and current head.

    The caller must derive `expected` from the established source/claim, verified
    role trace and frozen artifact/ledger metadata in a trusted context. Copying
    values from a checkpoint request or sidecar is never independent evidence.
    """
    _need(type(expected) is ScoreAttestation and type(current_journal) is RecoveryCheckpointJournal)
    expected.__post_init__()
    j = current_journal
    # Recheck immutability/canonical v2 chain, not an archival legacy journal.
    _need(RecoveryCheckpointJournal.read(j.bytes) == j and j.schema_version == "recovery-checkpoint-journal.v2")
    s, g = expected.scope, expected.grant
    _need((_version(current_version), j.sha256, j.epoch_id, j.history_manifest_sha256,
           j.store_identity_sha256) ==
          (s.expected_version, s.prior_checkpoint_sha256, s.epoch_id,
           s.manifest_sha256, s.store_identity_sha256)
          and current_version >= len(j.events))
    # One active source at a time in v2. Confirmation can consume only the
    # committed intake. Final needs that same intake AND the previously
    # independently committed Confirmation receipt, never just a request pin.
    phases = (("source", "intake_committed") if g.phase == "confirmation" else
              ("source", "intake_committed", "confirmation", "confirmation_committed"))
    _need(len(j.events) >= len(phases))
    prior = j.events[-len(phases):]
    _need(tuple(ev.phase for ev in prior) == phases
          and all(ev.source_binding_sha256 == s.source_binding_sha256 for ev in prior)
          and prior[1].evidence_sha256 == s.source_receipt_sha256)
    if g.phase == "final":
        _need(prior[-1].evidence_sha256 == g.previous_receipt_sha256)
    actual = read_score_attestation(directory, expected_scope=s, expected_grant=g,
                                    expected_frozen_sha256=expected.frozen_sha256)
    _need(actual.bytes == expected.bytes)
    return actual
