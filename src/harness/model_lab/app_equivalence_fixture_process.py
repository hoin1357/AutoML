"""One-shot Linux child for *invented*, already normalized fixture CSV only.

The original live host permit is consumed before spawning. Only this child
reads the fixed private source and computes the Stage 10 partitions. The
trusted executor receives exact Search bytes/folds from the authenticated
child pipe; roles must never receive this object. No held rows, private IDs,
outcome summary, evaluator key, model, scoring, or official ledger. A spent
marker covers this fixture directory only, not global cross-store custody.
This is app protocol isolation, not a security boundary against the host UID.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import math
import multiprocessing
import os
from pathlib import Path
import re
import stat
from threading import Lock
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.source_intake_reservation import ApprovedSource
from .declarative_equivalence_nested import (
    EquivalenceSearchFold, EquivalenceSearchView, build_nested_equivalence_partitions,
    validate_equivalence_search_view,
)
from .declarative_equivalence_partition import derive_equivalence_partitions
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS


class EquivalenceFixtureProcessRejected(ValueError):
    """Safe technical category; never surface underlying validation inputs."""


@dataclass(frozen=True, repr=False, slots=True)
class EquivalenceReleaseCommitment:
    body_sha256: str
    source_binding_sha256: str
    descriptor_sha256: str
    outer_plan_sha256: str
    inner_plan_sha256: str
    outer_role_evidence_sha256: str
    inner_role_evidence_sha256: str
    search_projection_sha256: str
    outer_derivation_sha256: str
    nested_receipt_sha256: str


@dataclass(frozen=True, repr=False, slots=True)
class SyntheticEquivalenceSearchRelease:
    search_view: EquivalenceSearchView
    commitment: EquivalenceReleaseCommitment

    def __reduce_ex__(self, protocol):
        raise TypeError("equivalence_fixture_nonportable_release")


_CONFIG_LIMIT = 16 * 1024**2
_FOLDS_LIMIT = 2 * 1024**2  # <= 5 * 50,000 indices, <= 5 decimal digits + separator
_COMMIT_LIMIT = 2048
_SOURCE = "source.fixture.csv"
_SPENT = ".equivalence-fixture-spent-v1"
_SCHEMA = "synthetic-equivalence-child.v1"


def _require(condition, code="equivalence_fixture_protocol"):
    if not condition:
        raise EquivalenceFixtureProcessRejected(code)


def _digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _live(deadline):
    _require(type(deadline) in (float, int) and math.isfinite(deadline) and monotonic() < deadline,
             "equivalence_fixture_deadline")


def _unpack(config):
    from harness.broker.equivalence_fixture_planning_transport import load_equivalence_fixture_binding

    d = _llm_json.loads(config)
    _require(type(d) is dict and set(d) == {"schema", "source", "binding", "binding_pin",
             "body_pin", "directory", "deadline"} and d["schema"] == _SCHEMA
             and _digest(d["body_pin"]) and _digest(d["binding_pin"]) and type(d["binding"]) is str)
    _live(d["deadline"])
    source = ApprovedSource(**(d["source"] | {"aliases": tuple(d["source"]["aliases"])}))
    binding = load_equivalence_fixture_binding(d["binding"].encode("utf-8"),
                                               expected_binding_sha256=d["binding_pin"], source=source)
    _require(binding.source_binding_sha256 == source.binding_sha256
             and binding.binding_sha256 == d["binding_pin"])
    return d, binding


def _open_private_dir(directory):
    # Walk from / by directory fds. NOFOLLOW on only the last component would
    # still accept an indirect parent. Hold the resulting dirfd through read.
    path = Path(directory)
    _require(path.anchor == "/" and ".." not in path.parts and len(path.parts) > 1)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open("/", flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        _require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _reserve(directory_fd):
    # Persist BEFORE body even if verification, cancellation or release fails.
    fd = os.open(_SPENT, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600,
                 dir_fd=directory_fd)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.fsync(directory_fd)


def _read_body(directory_fd):
    fd = os.open(_SOURCE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
                 and not info.st_mode & 0o077 and 0 < info.st_size <= MAX_DATA_BYTES)
        raw = stream.read(info.st_size + 1)
        _require(len(raw) == info.st_size)
        return raw


def _await_grant(pipe, grant, deadline):
    _live(deadline)
    _require(pipe.poll(max(0, deadline - monotonic())) and pipe.recv_bytes(32) == grant)
    _live(deadline)


def _bound_pins(binding, body_pin):
    return dict(body_sha256=body_pin, source_binding_sha256=binding.source_binding_sha256,
                descriptor_sha256=binding.descriptor.descriptor_sha256,
                outer_plan_sha256=binding.outer_plan.plan_sha256, inner_plan_sha256=binding.inner_plan.plan_sha256,
                outer_role_evidence_sha256=binding.outer_role_evidence_sha256,
                inner_role_evidence_sha256=binding.inner_role_evidence_sha256)


def _child(pipe):
    try:
        from .app_evaluator_process import _harden_child
        _harden_child()  # verify non-dumpable and zero core limit BEFORE any access
        pipe.send_bytes(b"ready")
        d, binding = _unpack(pipe.recv_bytes(_CONFIG_LIMIT))
        deadline = d["deadline"]
        pins = _bound_pins(binding, d["body_pin"])
        directory_fd = _open_private_dir(d["directory"])
        try:
            _live(deadline)
            _reserve(directory_fd)
            pipe.send_bytes(b"reserved")
            _await_grant(pipe, b"read", deadline)
            raw = _read_body(directory_fd)
        finally:
            os.close(directory_fd)
        outer = derive_equivalence_partitions(raw, binding.outer_plan, publisher_descriptor=binding.publisher_descriptor,
            descriptor=binding.descriptor, expected_source_sha256=pins["body_sha256"],
            expected_descriptor_sha256=pins["descriptor_sha256"], expected_plan_sha256=pins["outer_plan_sha256"],
            source_binding_sha256=pins["source_binding_sha256"], role_evidence_sha256=pins["outer_role_evidence_sha256"])
        outer_pin = outer.derivation.derivation_sha256
        nested = build_nested_equivalence_partitions(outer.development_csv, binding.inner_plan,
            outer_derivation=outer.derivation, outer_sidecar=outer.sidecar, expected_outer_derivation_sha256=outer_pin,
            expected_inner_plan_sha256=pins["inner_plan_sha256"], inner_role_evidence_sha256=pins["inner_role_evidence_sha256"])
        view = validate_equivalence_search_view(nested.search_view,
                                                 expected_projection_sha256=nested.receipt.search_projection_sha256)
        commitment = EquivalenceReleaseCommitment(**pins, search_projection_sha256=nested.receipt.search_projection_sha256,
            outer_derivation_sha256=outer_pin, nested_receipt_sha256=nested.receipt.receipt_sha256)
        # Fixed outbound DTOs only: the child separately pins this readback
        # before sending any bytes of the executor projection. No held digests
        # or individual group IDs, nor either private partition table, leave it.
        _live(deadline)
        pipe.send_bytes(json_bytes(asdict(commitment)))
        _await_grant(pipe, b"search", deadline)
        pipe.send_bytes(json_bytes([asdict(fold) for fold in view.folds]))
        pipe.send_bytes(view.search_csv)
    except Exception:
        try:
            pipe.send_bytes(b"rejected")
        except (EOFError, OSError):
            pass
    finally:
        pipe.close()


def _read_commit(meta, expected):
    dto = _llm_json.loads(meta)
    _require(type(dto) is dict and set(dto) == {f.name for f in fields(EquivalenceReleaseCommitment)}
             and all(_digest(v) for v in dto.values()) and all(dto[k] == v for k, v in expected.items()))
    return EquivalenceReleaseCommitment(**dto)


def _rebuild(commit, folds_raw, data):
    rows = _llm_json.loads(folds_raw)
    _require(type(rows) is list and 2 <= len(rows) <= 5)
    folds = []
    for row in rows:
        _require(type(row) is dict and set(row) == {"fold_id", "train_indices", "validation_indices"}
                 and all(type(row[k]) is list and len(row[k]) <= MAX_ROWS for k in ("train_indices", "validation_indices")))
        folds.append(EquivalenceSearchFold(row["fold_id"], tuple(row["train_indices"]), tuple(row["validation_indices"])))
    view = EquivalenceSearchView("equivalence-search-projection.v1", "unseen_full_predictor_tuples_only",
                                 commit.source_binding_sha256, commit.descriptor_sha256, commit.outer_plan_sha256,
                                 commit.inner_plan_sha256, commit.outer_derivation_sha256,
                                 commit.inner_role_evidence_sha256, data, tuple(folds))
    validate_equivalence_search_view(view, expected_projection_sha256=commit.search_projection_sha256)
    return SyntheticEquivalenceSearchRelease(view, commit)


class SyntheticEquivalenceFixtureSession:
    """Trusted fixture host only. No reconstruction, new lease or score path."""

    def __init__(self, *, intake_permit, source, binding, expected_binding_sha256, expected_source_sha256,
                 private_fixture_dir, deadline_monotonic, cancelled=None):
        from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixtureBinding
        from harness.equivalence_fixture_authority import EquivalenceFixtureIntakePermit
        _require(type(intake_permit) is EquivalenceFixtureIntakePermit, "equivalence_fixture_intake_permit")
        try:
            _require(type(binding) is EquivalenceFixtureBinding and type(source) is ApprovedSource and _digest(expected_source_sha256) and _digest(expected_binding_sha256)
                     and (cancelled is None or callable(cancelled)))
            directory = Path(private_fixture_dir)
            _require(directory.anchor == "/" and ".." not in directory.parts and len(directory.parts) > 1)
            config = json_bytes(dict(schema=_SCHEMA, source=asdict(source), binding=binding.to_bytes().decode("utf-8"),
                binding_pin=expected_binding_sha256, body_pin=expected_source_sha256,
                directory=str(directory), deadline=deadline_monotonic))
            _require(len(config) <= _CONFIG_LIMIT)
            _, checked = _unpack(config)
            _require(checked == binding)
        except Exception:
            raise EquivalenceFixtureProcessRejected("equivalence_fixture_config") from None
        self._binding, self._binding_pin, self._body_pin = binding, expected_binding_sha256, expected_source_sha256
        self._permit, self._config, self._expected = intake_permit, config, _bound_pins(checked, expected_source_sha256)
        self._directory, self._deadline, self._cancelled = directory, deadline_monotonic, cancelled
        self._once, self._spent, self._release, self._commit_pin = Lock(), False, None, None
        self._owner, self._pid = self, os.getpid()

    @property
    def binding(self): return self._binding

    @property
    def binding_sha256(self): return self._binding_pin

    @property
    def expected_source_sha256(self): return self._body_pin

    @property
    def private_fixture_dir(self): return self._directory

    @property
    def deadline_monotonic(self): return self._deadline

    @property
    def intake_permit(self): return self._permit

    def _permit_action(self, action):
        try:
            action(evaluator_session=self)
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code in ("equivalence_fixture_cancelled", "equivalence_fixture_deadline"):
                raise EquivalenceFixtureProcessRejected(code) from None
            raise EquivalenceFixtureProcessRejected("equivalence_fixture_intake_permit") from None

    def _check(self):
        self._permit_action(self._permit.check_live)
        _live(self._deadline)
        _require(self._cancelled is None or not self._cancelled(), "equivalence_fixture_cancelled")

    def _receive(self, pipe, limit):
        while True:
            self._check()
            if pipe.poll(min(0.05, max(0, self._deadline - monotonic()))):
                raw = pipe.recv_bytes(limit)
                self._check()
                return raw

    def acquire(self):
        _require(self is self._owner and self._pid == os.getpid(), "equivalence_fixture_wrong_host")
        with self._once:
            _require(not self._spent, "equivalence_fixture_session_spent")
            self._spent = True
        parent = child = proc = None
        try:
            self._permit_action(self._permit.consume)
            self._check()
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_child, args=(child,), daemon=True)
            proc.start()
            child.close()
            _require(self._receive(parent, 32) == b"ready", "equivalence_fixture_unavailable")
            parent.send_bytes(self._config)
            _require(self._receive(parent, 32) == b"reserved", "equivalence_fixture_unavailable")
            parent.send_bytes(b"read")
            commit = _read_commit(self._receive(parent, _COMMIT_LIMIT), self._expected)
            commit_pin = sha256(json_bytes(asdict(commit))).digest()
            self._check()
            parent.send_bytes(b"search")
            folds = self._receive(parent, _FOLDS_LIMIT)
            data = self._receive(parent, MAX_DATA_BYTES)
            result = _rebuild(commit, folds, data)
            self._check()
            self._release, self._commit_pin = result, commit_pin
            return result
        except EquivalenceFixtureProcessRejected:
            raise
        except Exception:
            raise EquivalenceFixtureProcessRejected("equivalence_fixture_unavailable") from None
        finally:
            if child is not None: child.close()
            if parent is not None: parent.close()
            if proc is not None and proc.pid is not None:
                proc.join(0.15)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                proc.close()

    def verify_returned_release(self, release):
        try:
            _require(self is self._owner and self._pid == os.getpid()
                     and type(release) is SyntheticEquivalenceSearchRelease and release is self._release
                     and type(release.commitment) is EquivalenceReleaseCommitment
                     and sha256(json_bytes(asdict(release.commitment))).digest() == self._commit_pin)
            validate_equivalence_search_view(release.search_view,
                                             expected_projection_sha256=release.commitment.search_projection_sha256)
        except Exception:
            raise EquivalenceFixtureProcessRejected("equivalence_fixture_unverified_delivery") from None
        return release.commitment
