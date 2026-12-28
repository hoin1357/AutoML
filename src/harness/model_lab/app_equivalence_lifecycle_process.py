"""Opt-in synthetic evaluator. One Linux child, one invented body, two frozen replays.

Search is the only row-bearing release (trusted executor only). The child keeps
both held tables across role turns; the parent conveys only a validated live
phase grant, never a path to a score source. Input and phase markers are
one-use within the private fixture directory, NOT a portable/global ledger.
Host implementation is trusted; child and parent run under the same OS account.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import math
import multiprocessing
import os
from pathlib import Path
from threading import RLock
from time import monotonic

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.source_intake_reservation import ApprovedSource
from . import app_equivalence_fixture_process as intake
from .declarative_equivalence_nested import build_nested_equivalence_partitions, validate_equivalence_search_view
from .declarative_equivalence_partition import derive_equivalence_partitions
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS

_ARTIFACT_LIMIT = 16 * 1024**2
_GRANT_LIMIT = _RECEIPT_LIMIT = 2048
_PHASE_MARKERS = {p: ".equivalence-lifecycle-%s-spent-v1" % p for p in ("confirmation", "final")}
_METRICS = frozenset(("mae", "rmse", "brier", "log_loss", "accuracy", "balanced_accuracy", "macro_f1"))
_GRANT_FIELDS = frozenset(("phase", "metric", "artifact_sha256", "search_projection_sha256", "grant_sha256",
                           "previous_receipt_sha256", "selection_sha256", "measurement_sha256"))


class LifecycleEvaluatorRejected(ValueError):
    """Fixed technical reason; no paths, labels, arbitrary exception or raw output."""


def _require(condition, code="protocol"):
    if not condition:
        raise LifecycleEvaluatorRejected("equivalence_lifecycle_" + code)


@dataclass(frozen=True, slots=True, repr=False)
class LifecycleMeasurement:
    phase: str
    metric: str
    model_score: float
    baseline_score: float
    rows: int
    artifact_sha256: str
    search_projection_sha256: str
    grant_sha256: str
    previous_receipt_sha256: str | None

    def __post_init__(self):
        _require(self.phase in _PHASE_MARKERS and self.metric in _METRICS
                 and type(self.rows) is int and 0 < self.rows <= MAX_ROWS
                 and all(type(v) is float and math.isfinite(v) and v >= 0 for v in (self.model_score, self.baseline_score))
                 and (self.metric not in ("brier", "accuracy", "balanced_accuracy", "macro_f1")
                      or max(self.model_score, self.baseline_score) <= 1)
                 and all(intake._digest(v) for v in (self.artifact_sha256, self.search_projection_sha256, self.grant_sha256))
                 and (self.previous_receipt_sha256 is None if self.phase == "confirmation"
                      else intake._digest(self.previous_receipt_sha256)), "receipt")

    @property
    def receipt_sha256(self):
        return canonical_sha256({"schema_version": "synthetic-equivalence-held-measurement.v1", **asdict(self)})


def _read(pipe, limit, deadline):
    intake._live(deadline)
    _require(pipe.poll(max(0, deadline - monotonic())))
    raw = pipe.recv_bytes(limit)
    intake._live(deadline)
    return raw


def _spend(dirfd, phase):
    fd = os.open(_PHASE_MARKERS[phase], os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY,
                 0o600, dir_fd=dirfd)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.fsync(dirfd)


def _partition(raw, binding, pins):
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
    commitment = intake.EquivalenceReleaseCommitment(**pins, search_projection_sha256=nested.receipt.search_projection_sha256,
        outer_derivation_sha256=outer_pin, nested_receipt_sha256=nested.receipt.receipt_sha256)
    # Drop raw, sidecar, DEV, ordinals and membership before role interactions.
    held = ((nested.confirmation_csv, nested.receipt.confirmation_rows),
            (outer.holdout_csv, outer.derivation.holdout_rows))
    return view, commitment, held


def _grant(raw, phase, commit, prev):
    g = _llm_json.loads(raw)
    _require(type(g) is dict and g.keys() == _GRANT_FIELDS and g["phase"] == phase
             and g["metric"] in _METRICS and g["search_projection_sha256"] == commit.search_projection_sha256
             and g["previous_receipt_sha256"] == (None if prev is None else prev.receipt_sha256)
             and all(intake._digest(g[k]) for k in ("artifact_sha256", "selection_sha256", "grant_sha256", "measurement_sha256"))
             and (prev is None or (g["artifact_sha256"] == prev.artifact_sha256 and g["metric"] == prev.metric
                                     and g["grant_sha256"] != prev.grant_sha256)))
    return g


def _artifact_scope(artifact, g, commit, search_sha256, search_rows, binding):
    from .declarative_equivalence_fixture_frozen import read_fixture_frozen_manifest
    manifest = read_fixture_frozen_manifest(artifact, g["artifact_sha256"])
    _require(all(manifest[name] == getattr(commit, name) for name in (
        "source_binding_sha256", "descriptor_sha256", "outer_plan_sha256", "inner_plan_sha256",
        "outer_derivation_sha256", "search_projection_sha256", "outer_role_evidence_sha256", "inner_role_evidence_sha256"))
        and manifest["binding_sha256"] == binding.binding_sha256 and manifest["training_rows"] == search_rows
        and manifest["search_sha256"] == search_sha256
        and manifest["measurement_sha256"] == g["measurement_sha256"] and manifest["selection_sha256"] == g["selection_sha256"]
        and manifest["metric_id"] == g["metric"] and manifest["task"] == binding.outer_plan.task
        and manifest["target_col"] == binding.outer_plan.target_col
        and tuple(manifest["tuple_cols"]) == tuple(binding.outer_plan.tuple_cols))


def _child(pipe):
    dfd = None
    try:
        from .app_evaluator_process import _harden_child
        _harden_child()
        # A metric library's numerical warning/traceback is not an egress channel.
        with open(os.devnull, "wb", buffering=0) as devnull:
            for number in (1, 2):
                os.dup2(devnull.fileno(), number)
        pipe.send_bytes(b"lifecycle-ready")
        d, binding = intake._unpack(pipe.recv_bytes(intake._CONFIG_LIMIT))
        deadline = d["deadline"]
        pins = intake._bound_pins(binding, d["body_pin"])
        dfd = intake._open_private_dir(d["directory"])
        intake._live(deadline)
        intake._reserve(dfd)   # exact same marker as Stage 11: no alternate acquisition
        pipe.send_bytes(b"reserved")
        intake._await_grant(pipe, b"read", deadline)
        view, commit, held = _partition(intake._read_body(dfd), binding, pins)  # only open of the source
        intake._live(deadline)
        pipe.send_bytes(json_bytes(asdict(commit)))
        intake._await_grant(pipe, b"search", deadline)
        pipe.send_bytes(json_bytes([asdict(f) for f in view.folds]))
        pipe.send_bytes(view.search_csv)
        search_sha = view.search_sha256
        search_rows = len(view.folds[0].train_indices) + len(view.folds[0].validation_indices)
        del view
        artifact = prev = None
        for (phase, (data, rows)) in zip(("confirmation", "final"), held, strict=True):
            g = _grant(_read(pipe, _GRANT_LIMIT, deadline), phase, commit, prev)
            if phase == "confirmation":
                artifact = _read(pipe, _ARTIFACT_LIMIT, deadline)
            # Final uses the very same immutable artifact held by this child.
            _artifact_scope(artifact, g, commit, search_sha, search_rows, binding)
            intake._live(deadline)
            _spend(dfd, phase)
            pipe.send_bytes(b"score-reserved")
            intake._await_grant(pipe, b"score", deadline)
            from .declarative_equivalence_fixture_frozen import score_fixture_frozen
            result = score_fixture_frozen(artifact, g["artifact_sha256"], data)
            _require(type(result) is dict and result.keys() == {"rows", "candidate_score", "baseline_score"}
                     and type(result["rows"]) is int and result["rows"] == rows)
            prev = LifecycleMeasurement(phase, g["metric"], result["candidate_score"], result["baseline_score"], rows,
                        g["artifact_sha256"], commit.search_projection_sha256, g["grant_sha256"], g["previous_receipt_sha256"])
            intake._live(deadline)
            pipe.send_bytes(json_bytes(asdict(prev)))
    except BaseException:
        try:
            pipe.send_bytes(b"rejected")
        except (EOFError, OSError):
            pass
    finally:
        if dfd is not None: os.close(dfd)
        pipe.close()


class SyntheticEquivalenceLifecycleSession:
    """Original fixture host capability required. No real source, reattach or rescore."""

    def __init__(self, *, intake_permit, source, binding, expected_binding_sha256, expected_source_sha256,
                 private_fixture_dir, deadline_monotonic, cancelled=None):
        from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixtureBinding
        from harness.equivalence_fixture_lifecycle_authority import LifecycleIntakePermit
        _require(type(self) is SyntheticEquivalenceLifecycleSession and not hasattr(self, "_owner")
                 and type(intake_permit) is LifecycleIntakePermit, "permit")
        try:
            _require(type(binding) is EquivalenceFixtureBinding and type(source) is ApprovedSource
                     and intake._digest(expected_source_sha256) and intake._digest(expected_binding_sha256)
                     and (cancelled is None or callable(cancelled)))
            directory = Path(private_fixture_dir)
            _require(directory.anchor == "/" and ".." not in directory.parts and len(directory.parts) > 1)
            config = json_bytes(dict(schema=intake._SCHEMA, source=asdict(source), binding=binding.to_bytes().decode("utf-8"),
                binding_pin=expected_binding_sha256, body_pin=expected_source_sha256,
                directory=str(directory), deadline=deadline_monotonic))
            _require(len(config) <= intake._CONFIG_LIMIT)
            _, checked = intake._unpack(config)
            _require(checked == binding)
        except Exception:
            raise LifecycleEvaluatorRejected("equivalence_lifecycle_config") from None
        self._permit, self._binding, self._binding_pin, self._body_pin = intake_permit, binding, expected_binding_sha256, expected_source_sha256
        self._directory, self._deadline, self._cancelled = directory, deadline_monotonic, cancelled
        self._config = config
        self._lock, self._state = RLock(), "new"
        self._pipe = self._proc = self._release = self._commit_pin = self._score_permit = None
        self._receipts = {}
        self._owner, self._pid = self, os.getpid()

    def __reduce_ex__(self, protocol):
        raise TypeError("equivalence_lifecycle_nonportable")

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

    def _own(self):
        _require(self is getattr(self, "_owner", None) and self._pid == os.getpid(), "wrong_host")

    def _check(self):
        self._permit.check_live(evaluator_session=self)
        if self._score_permit is not None:
            self._score_permit.check_live(evaluator_session=self)
        _require(monotonic() < self._deadline, "deadline")
        _require(self._cancelled is None or self._cancelled() is False, "cancelled")

    def _admitted_command(self):
        # The serialized command, not merely an evaluator's properties, must
        # still match every host-admitted value BEFORE the child opens a file.
        config = self._config
        _require(type(config) is bytes and 0 < len(config) <= intake._CONFIG_LIMIT)
        d, checked = intake._unpack(config)
        _require(checked == self._binding and d["binding_pin"] == self._binding_pin
                 and checked.binding_sha256 == self._binding_pin and d["body_pin"] == self._body_pin
                 and d["directory"] == str(self._directory) and d["deadline"] == self._deadline)
        return config, intake._bound_pins(checked, self._body_pin)

    def _receive(self, limit):
        while True:
            self._check()
            if self._pipe.poll(min(0.05, max(0, self._deadline - monotonic()))):
                raw = self._pipe.recv_bytes(limit)
                self._check()
                return raw

    def _shutdown(self):
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        p, self._proc = self._proc, None
        if p is not None and p.pid is not None:
            p.join(0.1)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()

    def close(self):
        self._own()
        with self._lock:
            self._state = "closed"
            self._shutdown()

    def _failed(self, exc):
        self._state = "closed"
        self._shutdown()
        code = getattr(exc, "code", None)
        if code in ("equivalence_fixture_cancelled", "equivalence_fixture_deadline"):
            return LifecycleEvaluatorRejected(code)
        return LifecycleEvaluatorRejected("equivalence_lifecycle_rejected")

    def acquire(self):
        self._own()
        with self._lock:
            _require(self._state == "new", "spent")
            self._state = "acquiring"
            try:
                self._permit.consume(evaluator_session=self)
                config, expected = self._admitted_command()
                self._check()
                ctx = multiprocessing.get_context("spawn")
                self._pipe, remote = ctx.Pipe(duplex=True)
                try:
                    self._proc = ctx.Process(target=_child, args=(remote,), daemon=True)
                    self._proc.start()
                finally:
                    remote.close()
                _require(self._receive(32) == b"lifecycle-ready")
                self._pipe.send_bytes(config)
                _require(self._receive(32) == b"reserved")
                self._pipe.send_bytes(b"read")
                c = intake._read_commit(self._receive(intake._COMMIT_LIMIT), expected)
                self._pipe.send_bytes(b"search")
                release = intake._rebuild(c, self._receive(intake._FOLDS_LIMIT), self._receive(MAX_DATA_BYTES))
                self._check()
                self._release, self._commit_pin = release, sha256(json_bytes(asdict(c))).digest()
                self._state = "confirmation"
                return release
            except Exception as exc:
                raise self._failed(exc) from None

    def verify_returned_release(self, release):
        # Exact checks reused without admitting this class to Stage 11 hosts.
        return intake.SyntheticEquivalenceFixtureSession.verify_returned_release(self, release)

    def _evaluate(self, phase, artifact, permit):
        from harness.equivalence_fixture_lifecycle_authority import LifecycleScorePermit
        self._own()
        with self._lock:
            _require(self._state == phase, "phase")
            self._state = "scoring"
            try:
                _require(type(permit) is LifecycleScorePermit and type(artifact) is bytes and 0 < len(artifact) <= _ARTIFACT_LIMIT)
                digest = sha256(artifact).hexdigest()
                self._check()
                permit.consume(evaluator_session=self, phase=phase, artifact_sha256=digest)
                self._score_permit = permit
                self._check()
                c = self.verify_returned_release(self._release)
                prev = None if phase == "confirmation" else self.verify_measurement(self._receipts["confirmation"][0])
                g = dict(phase=permit.phase, metric=permit.metric, artifact_sha256=permit.artifact_sha256,
                    search_projection_sha256=c.search_projection_sha256, grant_sha256=permit.grant_sha256,
                    previous_receipt_sha256=permit.previous_receipt_sha256, selection_sha256=permit.selection_sha256,
                    measurement_sha256=permit.measurement_sha256)
                raw = json_bytes(g)
                _require(len(raw) <= _GRANT_LIMIT and digest == g["artifact_sha256"])
                _grant(raw, phase, c, prev)
                self._check()
                self._pipe.send_bytes(raw)
                if phase == "confirmation": self._pipe.send_bytes(artifact)
                _require(self._receive(32) == b"score-reserved")
                self._check()
                self._pipe.send_bytes(b"score")
                r = _llm_json.loads(self._receive(_RECEIPT_LIMIT))
                _require(type(r) is dict and r.keys() == {f.name for f in fields(LifecycleMeasurement)}
                         and all(r[k] == g[k] for k in ("phase", "metric", "artifact_sha256",
                                                      "search_projection_sha256", "grant_sha256", "previous_receipt_sha256")))
                result = LifecycleMeasurement(**r)
                self._check()
                self._receipts[phase] = (result, result.receipt_sha256)
                self._score_permit = None
                self._state = "final" if phase == "confirmation" else "done"
                if phase == "final": self._shutdown()
                return result
            except Exception as exc:
                raise self._failed(exc) from None

    def confirm(self, *, artifact, permit):
        return self._evaluate("confirmation", artifact, permit)

    def finalize(self, *, artifact, permit):
        return self._evaluate("final", artifact, permit)

    def verify_measurement(self, receipt):
        self._own()
        try:
            _require(type(receipt) is LifecycleMeasurement)
            previous, pin = self._receipts[receipt.phase]
            _require(previous is receipt and receipt.receipt_sha256 == pin)
        except Exception:
            raise LifecycleEvaluatorRejected("equivalence_lifecycle_unverified_measurement") from None
        return receipt
