"""Live authority for a single invented tuple-split *lifecycle*, not production custody.

One planner owns the original two documentary turns, all downstream debits and
the clock. Before a child can touch its source, the exact session, source pin
and private directory must match. Downstream rights are separate, one-shot,
in-process capabilities. There is no ledger restoration, network access,
provider attestation, native enablement or official evaluation interface.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from os import getpid
from pathlib import Path
from threading import RLock

from .broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
from .contracts.common import canonical_sha256
from .equivalence_fixture_authority import EquivalenceFixtureHostPins, _hex


class LifecycleAuthorityRejected(ValueError):
    """Fixed public-safe category only."""


def _need(ok, reason):
    if not ok:
        raise LifecycleAuthorityRejected("equivalence_lifecycle_" + reason)


class _Live:
    def __reduce_ex__(self, protocol):
        raise TypeError("equivalence_lifecycle_nonportable")


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class LifecycleIntakePermit(_Live):
    _host: LifecycleHostSession

    def __post_init__(self):
        _need(type(self._host) is LifecycleHostSession, "issuer")

    def consume(self, *, evaluator_session):
        LifecycleHostSession._consume_intake(self._host, self, evaluator_session)

    def check_live(self, *, evaluator_session):
        LifecycleHostSession._intake_live(self._host, self, evaluator_session)


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class LifecycleScorePermit(_Live):
    """Not a transferable claim. Its content digest alone never authorizes scoring."""
    _host: LifecycleHostSession
    phase: str
    lifecycle_sha256: str
    candidate_id: str
    metric: str
    measurement_sha256: str
    artifact_sha256: str
    selection_sha256: str  # the exact original freeze choice, for both phases
    decision_sha256: str   # the explicit choice that authorized THIS phase
    previous_receipt_sha256: str | None

    def __post_init__(self):
        _need(type(self._host) is LifecycleHostSession, "issuer")

    @property
    def grant_sha256(self):
        return canonical_sha256(dict(version="synthetic-equivalence-score-grant.v1", phase=self.phase,
            lifecycle=self.lifecycle_sha256, candidate=self.candidate_id, metric=self.metric,
            measurement=self.measurement_sha256, artifact=self.artifact_sha256,
            selection=self.selection_sha256, decision=self.decision_sha256, previous=self.previous_receipt_sha256))

    def consume(self, *, evaluator_session, phase, artifact_sha256):
        LifecycleHostSession._consume_score(self._host, self, evaluator_session, phase, artifact_sha256)

    def check_live(self, *, evaluator_session):
        LifecycleHostSession._score_live(self._host, self, evaluator_session)


class LifecycleHostSession(_Live):
    def __init__(self, *, pins, expected_pins_sha256, planning_session, private_fixture_dir):
        _need(type(self) is LifecycleHostSession and not hasattr(self, "_owner")
              and type(pins) is EquivalenceFixtureHostPins and pins.pins_sha256 == expected_pins_sha256
              and _hex(expected_pins_sha256) and type(planning_session) is EquivalenceFixturePlanningSession
              and planning_session.scope.planning_sha256 == pins.planning_sha256, "preflight")
        _need(isinstance(private_fixture_dir, (str, Path)), "directory")
        directory = Path(private_fixture_dir)
        _need(directory.anchor == "/" and len(directory.parts) > 1 and ".." not in directory.parts, "directory")
        self._planner, self._directory, self._pins, self._expected = planning_session, directory, pins, expected_pins_sha256
        self._deadline, self._lock, self._pid = planning_session.deadline_monotonic, RLock(), getpid()
        self._state = "new"
        self._intake = self._evaluator = self._binding = self._release = self._controller = None
        self._binding_pin = self._scope_pin = self._projection = None
        self._grants = {}
        planning_session.bind_lifecycle_host_once(self)
        self._owner = self

    planning_session = property(lambda self: self._planner)
    deadline_monotonic = property(lambda self: self._deadline)

    def _live(self):
        # Do not acquire a lock potentially inherited from another process.
        _need(type(self) is LifecycleHostSession and self is getattr(self, "_owner", None)
              and self._pid == getpid(), "owner")
        self._planner.check_live()
        _need(self._pins.pins_sha256 == self._expected and self._planner.scope.planning_sha256 == self._pins.planning_sha256
              and self._planner.deadline_monotonic == self._deadline, "scope")

    def _begin(self, prior):
        _need(self._state == prior, "phase_spent")
        self._state = "spent"  # rejection/exception never refunds this transition

    def _verified(self):
        binding = self._planner.require_verified_binding(self._binding_pin)
        _need(binding is self._binding and self._planner.planning_calls_consumed == 2, "binding")
        return binding

    def prepare_intake(self, *, expected_binding_sha256):
        self._live()
        with self._lock:
            self._begin("new")
            _need(self._planner.calls_consumed == 2, "planning")
            self._binding = self._planner.require_verified_binding(expected_binding_sha256)
            self._binding_pin = expected_binding_sha256
            self._intake = LifecycleIntakePermit(self)
            self._state = "permitted"
            return self._intake

    def _consume_intake(self, permit, evaluator):
        from .model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
        LifecycleHostSession._live(self)
        with self._lock:
            _need(type(permit) is LifecycleIntakePermit and permit is self._intake, "intake_issuer")
            self._begin("permitted")
            _need(type(evaluator) is SyntheticEquivalenceLifecycleSession and evaluator.intake_permit is permit
                  and evaluator.binding is self._verified() and evaluator.binding_sha256 == self._binding_pin
                  and evaluator.private_fixture_dir == self._directory and evaluator.expected_source_sha256 == self._pins.source_sha256
                  and evaluator.deadline_monotonic == self._deadline and self._planner.calls_consumed == 2, "intake_scope")
            self._evaluator, self._state = evaluator, "acquired"

    def _intake_live(self, permit, evaluator):
        LifecycleHostSession._live(self)
        with self._lock:
            _need(permit is self._intake and evaluator is self._evaluator and evaluator is not None, "intake_scope")

    def _release_scope(self, evaluator, release):
        from .model_lab.app_equivalence_fixture_process import EquivalenceReleaseCommitment
        from .model_lab.app_equivalence_lifecycle_process import SyntheticEquivalenceLifecycleSession
        _need(evaluator is self._evaluator and type(evaluator) is SyntheticEquivalenceLifecycleSession, "child")
        binding = self._verified()
        c = evaluator.verify_returned_release(release)
        _need(type(c) is EquivalenceReleaseCommitment and c.body_sha256 == self._pins.source_sha256
              and c.source_binding_sha256 == self._planner.source.binding_sha256
              and c.descriptor_sha256 == self._planner.scope.descriptor_sha256
              and c.outer_plan_sha256 == binding.outer_plan.plan_sha256 and c.inner_plan_sha256 == binding.inner_plan.plan_sha256
              and c.outer_role_evidence_sha256 == binding.outer_role_evidence_sha256
              and c.inner_role_evidence_sha256 == binding.inner_role_evidence_sha256, "release_scope")
        return canonical_sha256(dict(kind="synthetic-equivalence-lifecycle.v1", pins=self._expected,
            directory=str(self._directory), binding=self._binding_pin, release=asdict(c), deadline=self._deadline)), c.search_projection_sha256

    def claim_search(self, *, controller, evaluator_session, release):
        """Only the original child's exact Search projection may enter the trusted worker."""
        from .equivalence_fixture_lifecycle_controller import EquivalenceFixtureLifecycleController
        self._live()
        with self._lock:
            self._begin("acquired")
            _need(type(controller) is EquivalenceFixtureLifecycleController and self._planner.calls_consumed == 2, "controller")
            _need(controller.verify_search_owner(host_session=self, planning_session=self._planner,
                  evaluator_session=evaluator_session, release=release) is controller, "controller")
            self._scope_pin, self._projection = self._release_scope(evaluator_session, release)
            self._release, self._controller, self._state = release, controller, "search"
            return release.search_view

    def _participants(self, controller, evaluator_session, release):
        _need(controller is not None and controller is self._controller and evaluator_session is self._evaluator
              and release is self._release, "participants")
        _need(self._release_scope(evaluator_session, release) == (self._scope_pin, self._projection), "release")

    def _check_receipt(self, receipt, phase):
        from .model_lab.app_equivalence_lifecycle_process import LifecycleMeasurement
        permit, pin = self._grants[phase]
        _need(type(receipt) is LifecycleMeasurement and self._evaluator.verify_measurement(receipt) is receipt
              and receipt.phase == phase and receipt.grant_sha256 == pin == permit.grant_sha256
              and receipt.artifact_sha256 == permit.artifact_sha256 and receipt.metric == permit.metric
              and receipt.search_projection_sha256 == self._projection
              and receipt.previous_receipt_sha256 == permit.previous_receipt_sha256
              and _hex(receipt.receipt_sha256), "receipt")
        return receipt.receipt_sha256

    def authorize(self, phase, *, controller, evaluator_session, release):
        """Only the original controller's observed app decision can turn a score key."""
        self._live()
        with self._lock:
            _need(phase in ("confirmation", "final"), "phase")
            confirm = phase == "confirmation"
            self._begin("search" if confirm else "confirmation_redeemed")
            self._participants(controller, evaluator_session, release)
            _need(self._planner.calls_consumed == (4 if confirm else 5), "decision_debit")
            v = controller.verify_live("freeze" if confirm else "final", host_session=self,
                                       evaluator_session=evaluator_session, release=release)
            _need(type(v) is dict and v.get("action") == ("freeze" if confirm else "evaluate_final")
                  and all(_hex(v.get(k)) for k in ("evidence_sha256", "frozen_sha256", "measurement_sha256"))
                  and all(type(v.get(k)) is str and 0 < len(v[k]) <= 256 for k in ("candidate_id", "metric")), "decision")
            previous = None
            selection = v["evidence_sha256"]
            if confirm:
                _need(v["confirmation"] is None, "premature_confirmation")
            else:
                previous = self._check_receipt(v["confirmation"], "confirmation")
                first = self._grants["confirmation"][0]
                _need(v["candidate_id"] == first.candidate_id and v["frozen_sha256"] == first.artifact_sha256
                      and v["measurement_sha256"] == first.measurement_sha256 and v["metric"] == first.metric,
                      "frozen_changed")
                selection = first.selection_sha256
            permit = LifecycleScorePermit(self, phase, self._scope_pin, v["candidate_id"], v["metric"],
                v["measurement_sha256"], v["frozen_sha256"], selection, v["evidence_sha256"], previous)
            self._live()
            self._grants[phase] = permit, permit.grant_sha256
            self._state = phase + "_permitted"
            return permit

    def _score_scope(self, permit, evaluator):
        _need(type(permit) is LifecycleScorePermit and evaluator is self._evaluator and evaluator is not None
              and permit._host is self and permit.phase in self._grants, "score_scope")
        original, pin = self._grants[permit.phase]
        _need(permit is original and permit.grant_sha256 == pin, "score_scope")

    def _consume_score(self, permit, evaluator, phase, artifact_sha256):
        LifecycleHostSession._live(self)
        with self._lock:
            self._score_scope(permit, evaluator)
            self._begin(permit.phase + "_permitted")
            _need(phase == permit.phase and artifact_sha256 == permit.artifact_sha256
                  and self._planner.calls_consumed == (4 if phase == "confirmation" else 5), "score_subject")
            self._state = phase + "_redeemed"

    def _score_live(self, permit, evaluator):
        LifecycleHostSession._live(self)
        with self._lock:
            self._score_scope(permit, evaluator)
            _need(self._state == permit.phase + "_redeemed", "score_not_redeemed")

    def accept_final(self, receipt, *, controller, evaluator_session, release):
        """A one-use closeout, never a score endpoint. No official result is produced."""
        self._live()
        with self._lock:
            self._begin("final_redeemed")
            self._participants(controller, evaluator_session, release)
            self._check_receipt(receipt, "final")
            self._live()
            self._state = "closed"
            return receipt
