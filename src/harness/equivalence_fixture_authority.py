"""One live pre-body host for the invented tuple-split fixture, not a score authority.

The host pins the original planner and a host-reviewed synthetic source digest
before either role is called. The same planner supplies both plans, their
callback evidence, the debit ledger, and the original deadline. Only its one
permitted evaluator can release a Search projection to one executor. No body,
file, evaluator store, scoring right or registry is opened or created here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from os import getpid
from pathlib import Path
import re
from threading import RLock

from .contracts.common import canonical_sha256


class EquivalenceFixtureHostRejected(ValueError):
    """Fixed host-side technical reason only."""


def _require(condition, code):
    if not condition:
        raise EquivalenceFixtureHostRejected("equivalence_host_" + code)


def _hex(value, size=64):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{%d}" % size, value) is not None


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceFixtureHostPins:
    """Private pre-dispatch identity; planning_sha256 also pins both source descriptors."""
    draft_id: str
    project_id: str
    planning_sha256: str
    source_sha256: str             # exact, preapproved invented CSV body
    schema_version: str = "synthetic-equivalence-host-pins.v1"

    def __post_init__(self):
        _require(self.schema_version == "synthetic-equivalence-host-pins.v1"
                 and _hex(self.draft_id, 32) and _hex(self.project_id, 32)
                 and _hex(self.planning_sha256) and _hex(self.source_sha256), "pins")

    @property
    def pins_sha256(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceFixtureHostAuthority:
    """Private diagnostic only; even a field-identical reconstruction grants nothing."""
    pins: EquivalenceFixtureHostPins
    binding_sha256: str
    outer_derivation_sha256: str
    nested_receipt_sha256: str
    search_projection_sha256: str
    release_commitment_sha256: str
    deadline_monotonic: float
    fixture_only: bool = True
    official_action_authorized: bool = False
    schema_version: str = "synthetic-equivalence-host-authority.v1"

    def __post_init__(self):
        _require(self.schema_version == "synthetic-equivalence-host-authority.v1"
                 and self.fixture_only is True and self.official_action_authorized is False
                 and type(self.pins) is EquivalenceFixtureHostPins
                 and all(_hex(v) for v in (self.binding_sha256, self.outer_derivation_sha256,
                        self.nested_receipt_sha256, self.search_projection_sha256,
                        self.release_commitment_sha256)), "authority")

    @property
    def authority_sha256(self):
        return canonical_sha256(asdict(self))

    @property
    def draft_id(self):
        return self.pins.draft_id

    @property
    def project_id(self):
        return self.pins.project_id


class _Nonportable:
    def __reduce_ex__(self, protocol):
        raise TypeError("equivalence_host_nonportable")


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class EquivalenceFixtureIntakePermit(_Nonportable):
    """Identity capability. Copies, lookalikes and other processes are not admitted."""
    _host: EquivalenceFixtureHostSession

    def __post_init__(self):
        _require(type(self._host) is EquivalenceFixtureHostSession, "issuer")

    def consume(self, *, evaluator_session):
        EquivalenceFixtureHostSession._consume(self._host, self, evaluator_session)

    def check_live(self, *, evaluator_session):
        EquivalenceFixtureHostSession._check_consumed(self._host, self, evaluator_session)


class EquivalenceFixtureHostSession(_Nonportable):
    def __init__(self, *, pins, expected_pins_sha256, planning_session, private_fixture_dir):
        from .broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
        _require(type(self) is EquivalenceFixtureHostSession and not hasattr(self, "_owner")
                 and type(pins) is EquivalenceFixtureHostPins and _hex(expected_pins_sha256)
                 and pins.pins_sha256 == expected_pins_sha256
                 and type(planning_session) is EquivalenceFixturePlanningSession
                 and pins.planning_sha256 == planning_session.scope.planning_sha256, "preflight")
        _require(isinstance(private_fixture_dir, (str, Path)), "fixture_directory")
        self._directory = Path(private_fixture_dir)
        _require(self._directory.is_absolute() and ".." not in self._directory.parts, "fixture_directory")
        self._pins, self._pins_sha256 = pins, expected_pins_sha256
        self._planner = planning_session
        self._deadline = planning_session.deadline_monotonic
        self._pid, self._lock = getpid(), RLock()
        self._prepared = self._consumed = self._issued = self._claimed = False
        self._permit = self._evaluator = self._authority = self._release = None
        self._binding = self._binding_sha256 = self._authority_sha256 = None
        planning_session.bind_fixture_host_once()  # atomic rejection of late/second adoption
        self._owner = self  # an explicitly allocated object from a failed constructor is never live

    @property
    def planning_session(self):
        return self._planner

    @property
    def deadline_monotonic(self):
        return self._deadline

    @property
    def remaining_seconds(self):
        self._check_owner()
        return self._planner.remaining_seconds

    def _check_owner(self):
        # Never acquire a lock inherited across fork.
        _require(self is getattr(self, "_owner", None) and self._pid == getpid(), "session_owner")

    def _verified_binding(self, expected):
        self._planner.check_live()
        _require(_hex(expected) and self._pins.pins_sha256 == self._pins_sha256
                 and self._pins.planning_sha256 == self._planner.scope.planning_sha256
                 and self._deadline == self._planner.deadline_monotonic
                 and self._planner.planning_calls_consumed == 2, "planning_scope")
        binding = self._planner.require_verified_binding(expected)
        _require(binding.binding_sha256 == expected, "planning_scope")
        return binding

    def prepare_intake(self, *, expected_binding_sha256):
        """Pre-body: accept only both exact plans/evidence from this original planner."""
        self._check_owner()
        with self._lock:
            _require(not self._prepared and not self._issued, "intake_spent")
            self._prepared = True
            _require(self._planner.calls_consumed == 2, "planning_budget")
            self._binding = self._verified_binding(expected_binding_sha256)
            self._binding_sha256 = expected_binding_sha256
            self._permit = EquivalenceFixtureIntakePermit(self)
            return self._permit

    def _consume(self, permit, evaluator):
        from .model_lab.app_equivalence_fixture_process import SyntheticEquivalenceFixtureSession
        self._check_owner()
        with self._lock:
            _require(type(permit) is EquivalenceFixtureIntakePermit and permit is self._permit
                     and not self._consumed and not self._issued, "intake_spent")
            self._consumed = True  # no second opening on rejected/uncertain handoff
            binding = self._verified_binding(self._binding_sha256)
            _require(type(evaluator) is SyntheticEquivalenceFixtureSession
                     and evaluator.intake_permit is permit and evaluator.binding is self._binding is binding
                     and evaluator.private_fixture_dir == self._directory
                     and evaluator.binding_sha256 == self._binding_sha256
                     and evaluator.expected_source_sha256 == self._pins.source_sha256
                     and evaluator.deadline_monotonic == self._deadline
                     and self._planner.calls_consumed == 2, "intake_scope")
            self._evaluator = evaluator

    def _check_consumed(self, permit, evaluator):
        self._check_owner()
        with self._lock:
            _require(self._consumed and permit is self._permit and evaluator is self._evaluator
                     and evaluator is not None, "intake_session")
            self._planner.check_live()

    def _derive(self, evaluator, release):
        from .model_lab.app_equivalence_fixture_process import EquivalenceReleaseCommitment
        _require(self._consumed and evaluator is self._evaluator and evaluator is not None,
                 "release_session")
        binding = self._verified_binding(self._binding_sha256)
        _require(binding is self._binding and evaluator.binding is binding
                 and evaluator.binding_sha256 == self._binding_sha256
                 and evaluator.expected_source_sha256 == self._pins.source_sha256
                 and evaluator.deadline_monotonic == self._deadline, "release_session")
        # Evaluator authenticates object identity AND exact private commitment/projection.
        # Never adopt an expected projection pin from a caller-supplied view.
        c = evaluator.verify_returned_release(release)
        _require(type(c) is EquivalenceReleaseCommitment
                 and c.body_sha256 == self._pins.source_sha256
                 and c.source_binding_sha256 == self._planner.source.binding_sha256
                 and c.descriptor_sha256 == self._planner.scope.descriptor_sha256
                 and c.outer_plan_sha256 == binding.outer_plan.plan_sha256
                 and c.inner_plan_sha256 == binding.inner_plan.plan_sha256
                 and c.outer_role_evidence_sha256 == binding.outer_role_evidence_sha256
                 and c.inner_role_evidence_sha256 == binding.inner_role_evidence_sha256,
                 "release_provenance")
        authority = EquivalenceFixtureHostAuthority(
            self._pins, binding.binding_sha256, c.outer_derivation_sha256, c.nested_receipt_sha256,
            c.search_projection_sha256, canonical_sha256(asdict(c)), self._deadline)
        self._planner.check_live()
        return authority

    def issue(self, *, evaluator_session, release):
        """A verified child release is necessary, not a user-supplied digest or receipt."""
        self._check_owner()
        with self._lock:
            _require(not self._issued, "issue_spent")
            self._issued = True
            _require(self._planner.calls_consumed == 2, "planning_budget")
            authority = self._derive(evaluator_session, release)
            self._authority, self._authority_sha256 = authority, authority.authority_sha256
            self._release = release
            return authority

    def verify(self, authority, *, evaluator_session, release):
        """Check a still-live proof; grants no additional execution or access."""
        self._check_owner()
        with self._lock:
            _require(type(authority) is EquivalenceFixtureHostAuthority and authority is self._authority
                     and release is self._release and authority.authority_sha256 == self._authority_sha256,
                     "live_proof")
            current = self._derive(evaluator_session, release)
            _require(current.authority_sha256 == self._authority_sha256, "live_proof")
            return authority

    def claim_worker(self, authority, *, evaluator_session, release):
        """Exactly one Search-only executor dispatch. No held data or scoring ability."""
        self._check_owner()
        with self._lock:
            self.verify(authority, evaluator_session=evaluator_session, release=release)
            _require(not self._claimed and self._planner.calls_consumed == 2, "worker_spent")
            self._claimed = True
            return release.search_view
