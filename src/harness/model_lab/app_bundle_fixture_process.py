"""One-shot trusted app CHILD for invented bundle fixtures only (no production intake).

The host supplies an existing pinned intake ledger and a dedicated, preprovisioned
0700 directory containing "source.fixture.zip". No source body, callback, plugin,
private receipt or vault key is passed through spawn. A process-local intake permit from the already running, pre-pinned host is
mandatory before launch. Both role transcripts and the exact custody pin are
reconstructed in the child before reserving. Only the
child opens the fixture, owns the key, seals held rows and verifies the release.
The trusted host receives DEV (includes Confirmation), bounded commitments and a
held digest for binding the stock recipe. None is a research-role payload or a
judge grant. There is NO resume, final evaluation, or external custodian here.
Killed children lose their keys; existing reservations cannot be replaced.
Protocol isolation with same-UID processes is not OS privilege separation.
"""
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import math
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import stat
from threading import Lock
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from .declarative_bundle_bridge import (
    BundleDevelopmentCommitment, BundlePlanningScope, RelayWire, bind_bundle_outer_plan,
    verify_bundle_development_release,
)
from .declarative_bundle_custody import (
    BundleCustody, _checked, acquire_synthetic_bundle, prepare_bundle_custody,
)
from .declarative_bundle_plan import BundlePublisherDescriptor
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS


class BundleFixtureProcessRejected(ValueError):
    """Safe closed category; do not report participant data or filesystem paths."""


@dataclass(frozen=True, repr=False)
class SyntheticBundleDevRelease:
    development_csv: bytes
    commitment: BundleDevelopmentCommitment
    holdout_sha256: str  # host-only recipe binding, not an evaluation grant
    development_rows: int  # verified host inventory, not a role payload


_META_LIMIT = 16 * 1024 * 1024
_REPLY_LIMIT = 2048
_SOURCE_NAME = "source.fixture.zip"
_KEYS = {"version", "source", "scope", "descriptor", "join", "outer", "accepted_goal", "research_mode",
         "binding_pin", "custody_pin", "member_aliases", "ignored_members", "store", "ledger_path",
         "fixture_dir", "deadline"}


def _require(ok, code="bundle_fixture_protocol"):
    if not ok:
        raise BundleFixtureProcessRejected(code)


def _hex(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _live(deadline):
    _require(type(deadline) in (float, int) and math.isfinite(deadline) and monotonic() < deadline,
             "bundle_fixture_deadline")


def _wire_doc(wire):
    # Preserve the bytes of the actual request/response/diagnostic (including
    # whitespace); never use a pickle, re-dump the role JSON, or pass callables.
    return {f.name: getattr(wire, f.name).decode("utf-8") for f in fields(RelayWire)}


def _wire(doc):
    _require(type(doc) is dict and set(doc) == {f.name for f in fields(RelayWire)} and
             all(type(v) is str for v in doc.values()))
    return RelayWire(**{k: v.encode("utf-8") for k, v in doc.items()})


def _make_config(custody, expected, ledger, store_id, directory, deadline):
    _require(type(custody) is BundleCustody and type(ledger) is SourceIntakeLedger and
             ledger.store_id == store_id, "bundle_fixture_config")
    checked, _ = _checked(custody, expected)
    _live(deadline)
    _require(deadline - monotonic() <= checked.scope.max_seconds, "bundle_fixture_deadline")
    encoded = json_bytes(dict(version="synthetic-bundle-process.v1", source=asdict(custody.source),
        scope=asdict(checked.scope), descriptor=checked.descriptor.model_dump(mode="json"),
        join=_wire_doc(checked.join_wire), outer=_wire_doc(checked.outer_wire),
        accepted_goal=checked.accepted_goal, research_mode=checked.research_mode,
        binding_pin=custody.expected_binding_sha256, custody_pin=expected,
        member_aliases=dict(custody.member_aliases), ignored_members=custody.ignored_members,
        store=store_id, ledger_path=str(ledger.path), fixture_dir=str(Path(directory).absolute()), deadline=deadline))
    _require(len(encoded) <= _META_LIMIT, "bundle_fixture_config")
    return encoded


def _unpack(raw):
    doc = _llm_json.loads(raw)
    _require(type(doc) is dict and set(doc) == _KEYS and doc["version"] == "synthetic-bundle-process.v1")
    _live(doc["deadline"])
    source = ApprovedSource(**(doc["source"] | {"aliases": tuple(doc["source"]["aliases"])}))
    scope = BundlePlanningScope(**doc["scope"])
    _require(doc["deadline"] - monotonic() <= scope.max_seconds, "bundle_fixture_deadline")
    binding = bind_bundle_outer_plan(scope=scope, expected_planning_sha256=scope.planning_sha256,
        source=source, descriptor=BundlePublisherDescriptor.model_validate(doc["descriptor"]),
        accepted_goal=doc["accepted_goal"], research_mode=doc["research_mode"],
        join_wire=_wire(doc["join"]), outer_wire=_wire(doc["outer"]))
    custody = prepare_bundle_custody(source=source, binding=binding, expected_binding_sha256=doc["binding_pin"],
        member_aliases={k: tuple(v) for k,v in doc["member_aliases"].items()},
        ignored_members=tuple(doc["ignored_members"]))
    _require(custody.custody_sha256 == doc["custody_pin"], "bundle_fixture_config")
    return doc, custody


def _file_body(directory):
    # Fixed basename only. No callbacks, imports, URLs or paths from selectors.
    parent = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(parent)
        _require(info.st_uid == os.geteuid() and not info.st_mode & 0o077)
        fd = os.open(_SOURCE_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid() and
                 not info.st_mode & 0o077 and 0 < info.st_size <= MAX_DATA_BYTES)
        raw = stream.read(info.st_size + 1)
        _require(len(raw) == info.st_size)
        return raw


def _accept(pipe, proposed, expected, deadline):
    _live(deadline)
    pipe.send_bytes(proposed)
    _require(pipe.poll(max(0, deadline - monotonic())) and pipe.recv_bytes(32) == expected)
    _live(deadline)


def _child(pipe):
    try:
        from .app_evaluator_process import _harden_child
        _harden_child()
        pipe.send_bytes(b"ready")
        doc, custody = _unpack(pipe.recv_bytes(_META_LIMIT))
        directory = Path(doc["fixture_dir"])
        ledger = SourceIntakeLedger(doc["ledger_path"], doc["store"])
        deadline = doc["deadline"]

        def read_after_reservation():
            _accept(pipe, b"reserved", b"read", deadline)
            return _file_body(directory)

        _live(deadline)
        release = acquire_synthetic_bundle(custody=custody, expected_custody_sha256=doc["custody_pin"],
            intake_ledger=ledger, pinned_store_id=doc["store"], evaluator_key=secrets.token_bytes(32),
            sealed_path=directory/("sealed-" + secrets.token_hex(16)), read_fixture=read_after_reservation)
        commitment = verify_bundle_development_release(release, custody=custody,
            expected_custody_sha256=doc["custody_pin"], expected_binding_sha256=doc["binding_pin"],
            intake_ledger=ledger, pinned_store_id=doc["store"], expected_receipt_sha256=release.receipt.receipt_sha256)
        # Explicit allowlist, not serialized receipt/derivation/lookup metadata.
        held_pin = release.receipt.materialization.derivation.holdout_sha256
        _require(_hex(held_pin))
        _accept(pipe, b"committed", b"release", deadline)
        pipe.send_bytes(json_bytes({"commitment": asdict(commitment), "holdout_sha256": held_pin,
                                    "development_rows": release.receipt.materialization.derivation.development_rows}))
        pipe.send_bytes(release.development_csv)
    except Exception:
        try:
            pipe.send_bytes(b"rejected")
        except (OSError, EOFError):
            pass
    finally:
        pipe.close()


def _decode_release(meta, data, custody, expected):
    doc = _llm_json.loads(meta)
    _require(type(doc) is dict and set(doc) == {"commitment","holdout_sha256","development_rows"} and
             _hex(doc["holdout_sha256"]) and type(doc["development_rows"]) is int and
             0 < doc["development_rows"] <= MAX_ROWS)
    commit = doc["commitment"]
    _require(type(commit) is dict and set(commit) == {f.name for f in fields(BundleDevelopmentCommitment)}
             and all(_hex(v) for v in commit.values()))
    c = BundleDevelopmentCommitment(**commit)
    _require(type(data) is bytes and 0 < len(data) <= MAX_DATA_BYTES and c.custody_sha256 == expected and
             c.binding_sha256 == custody.expected_binding_sha256 and
             c.derived_descriptor_sha256 == custody.binding.derived_descriptor.descriptor_sha256 and
             c.development_sha256 == sha256(data).hexdigest())
    return SyntheticBundleDevRelease(data, c, doc["holdout_sha256"], doc["development_rows"])


class _SyntheticBundleFixtureProcess:
    """Private process boundary primitive; not a host authorization path.

    Only the public permit-bearing session may be passed to the app. Direct
    use of this internal synthetic primitive is confined to boundary tests.
    """
    def __init__(self, *, custody, expected_custody_sha256, intake_ledger, pinned_store_id,
                 private_fixture_dir, deadline_monotonic, cancelled=None):
        try:
            self._config = _make_config(custody, expected_custody_sha256, intake_ledger, pinned_store_id,
                                        private_fixture_dir, deadline_monotonic)
            _require(cancelled is None or callable(cancelled))
        except BundleFixtureProcessRejected:
            raise
        except Exception:
            raise BundleFixtureProcessRejected("bundle_fixture_config") from None
        self._custody, self._expected, self._store = custody, expected_custody_sha256, pinned_store_id
        self._deadline, self._cancelled = deadline_monotonic, cancelled
        self._once, self._used, self._delivered_release = Lock(), False, None
        self._owner, self._pid = self, os.getpid()

    @property
    def custody(self): return self._custody

    @property
    def expected_custody_sha256(self): return self._expected

    @property
    def pinned_store_id(self): return self._store

    @property
    def deadline_monotonic(self): return self._deadline

    def _check(self):
        _live(self._deadline)
        if self._cancelled is not None:
            _require(not self._cancelled(), "bundle_fixture_cancelled")

    def _receive(self, pipe, limit):
        while True:
            self._check()
            if pipe.poll(min(0.05, max(0, self._deadline - monotonic()))):
                data = pipe.recv_bytes(limit)
                self._check()
                return data

    def _authorize(self):
        raise BundleFixtureProcessRejected("bundle_fixture_intake_permit")

    def acquire(self):
        _require(self is self._owner and self._pid == os.getpid(), "bundle_fixture_wrong_host")
        with self._once:
            _require(not self._used, "bundle_fixture_session_spent")
            self._used = True
        proc = parent = child = None
        try:
            self._authorize()
            self._check()
            ctx = multiprocessing.get_context("spawn")  # never inherit live keys/DB handles via fork
            parent, child = ctx.Pipe(duplex=True)
            # Only the Python-created OS pipe is a trusted spawn bootstrap argument.
            # Messages in either direction are strictly bounded byte frames.
            proc = ctx.Process(target=_child, args=(child,), daemon=True)
            proc.start()
            child.close()
            _require(self._receive(parent, 32) == b"ready", "bundle_fixture_unavailable")
            parent.send_bytes(self._config)
            for status,grant in ((b"reserved", b"read"), (b"committed", b"release")):
                _require(self._receive(parent, 32) == status, "bundle_fixture_unavailable")
                parent.send_bytes(grant)
            metadata = self._receive(parent, _REPLY_LIMIT)
            dev = self._receive(parent, MAX_DATA_BYTES)
            delivered = _decode_release(metadata, dev, self._custody, self._expected)
            self._check()
            self._delivered_pins = (delivered.commitment.commitment_sha256, delivered.holdout_sha256,
                                    delivered.development_rows)
            self._delivered_release = delivered
            return delivered
        except BundleFixtureProcessRejected:
            raise
        except Exception:
            raise BundleFixtureProcessRejected("bundle_fixture_unavailable") from None
        finally:
            if child is not None: child.close()
            if parent is not None: parent.close()
            if proc is not None and proc.pid is not None:
                # Never wait on a failed transport or issue a second child for recovery.
                proc.join(0.15)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                proc.close()

    def verify_returned_release(self, release):
        _require(self is self._owner and self._pid == os.getpid() and
                 type(release) is SyntheticBundleDevRelease and release is self._delivered_release and
                 self._delivered_pins == (release.commitment.commitment_sha256, release.holdout_sha256,
                                          release.development_rows) and
                 sha256(release.development_csv).hexdigest() == release.commitment.development_sha256,
                 "bundle_fixture_unverified_delivery")
        return release.commitment


class SyntheticBundleFixtureSession(_SyntheticBundleFixtureProcess):
    """Private-to-host app-facing intake; no detached clock/transcript restoration."""

    def __init__(self, *, intake_permit, custody, expected_custody_sha256, intake_ledger,
                 pinned_store_id, private_fixture_dir, deadline_monotonic, cancelled=None):
        from harness.bundle_fixture_authority import BundleFixtureIntakePermit

        _require(type(intake_permit) is BundleFixtureIntakePermit, "bundle_fixture_intake_permit")
        self._permit = intake_permit
        super().__init__(custody=custody, expected_custody_sha256=expected_custody_sha256,
            intake_ledger=intake_ledger, pinned_store_id=pinned_store_id,
            private_fixture_dir=private_fixture_dir, deadline_monotonic=deadline_monotonic,
            cancelled=cancelled)

    @property
    def intake_permit(self):
        return self._permit

    def _permit_action(self, action):
        from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningError

        try:
            action(evaluator_session=self)
        except BundleFixturePlanningError as failure:
            # Preserve only the original live clock/stop categories.
            if failure.code in {"bundle_fixture_cancelled", "bundle_fixture_deadline"}:
                raise BundleFixtureProcessRejected(failure.code) from None
            raise BundleFixtureProcessRejected("bundle_fixture_intake_permit") from None
        except Exception:
            raise BundleFixtureProcessRejected("bundle_fixture_intake_permit") from None

    def _authorize(self):
        self._permit_action(self._permit.consume)

    def _check(self):
        # Host owns the original active planning clock/cancellation. An optional
        # additional local stop condition cannot replace those host checks.
        self._permit_action(self._permit.check_live)
        super()._check()

