"""Ephemeral, private *synthetic bundle* host seam, deliberately not a native claim.

Only a trusted host may construct this session with independently pinned inputs
BEFORE the first app-planning dispatch. The planner owns the original clock and
call count. The evaluator child separately reserves, materializes and commits
the invented bundle and verifies its DEV-only handoff. We never open its store,
sealed data, or receive a key. Confirmation/final IDs name preapproved stores;
they are not connections to them or evidence of a completed evaluation.

A canonical metadata pin can be compared for audit, but cannot be restored,
registered, deserialized or exchanged for a scoring or source-opening right.
A restarted process with a known receipt cannot start this session from it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import re
from threading import RLock

from .contracts.common import canonical_sha256
from .model_lab.declarative_bundle_custody import BundleCustody, _checked
from .model_lab.declarative_bundle_bridge import (
    BundleDevelopmentCommitment, BundleOuterBinding, BundlePlanningScope,
)

_PINS = "synthetic-bundle-fixture-host-pins.v1"
_AUTHORITY = "synthetic-bundle-fixture-host-authority.v1"


class BundleFixtureHostRejected(ValueError):
    """Only fixed technical categories; no drafts, tokens, wires or source rows."""


def _require(value, category):
    if not value:
        raise BundleFixtureHostRejected(category)


def _hex(value, width):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{" + str(width) + "}", value) is not None


@dataclass(frozen=True, repr=False)
class BundleFixtureHostPins:
    draft_id: str
    project_id: str
    planning_sha256: str
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    schema_version: str = _PINS

    def __post_init__(self):
        stores = (self.intake_store_id, self.confirmation_store_id, self.final_store_id)
        _require(type(self.schema_version) is str and self.schema_version == _PINS
                 and all(_hex(x, 32) for x in (self.draft_id, self.project_id, *stores))
                 and len(set(stores)) == 3 and _hex(self.planning_sha256, 64), "bundle_host_pins")

    @property
    def pins_sha256(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, repr=False)
class BundleFixtureHostAuthority:
    """Private diagnostic bound to a single live host, NOT an official ticket."""
    pins: BundleFixtureHostPins
    planning: BundlePlanningScope
    binding_sha256: str
    custody_sha256: str
    receipt_sha256: str
    derived_descriptor_sha256: str
    development_sha256: str
    holdout_sha256: str
    commitment_sha256: str
    planning_calls_consumed: int
    deadline_monotonic: int | float
    fixture_only: bool = True
    official_action_authorized: bool = False
    schema_version: str = _AUTHORITY

    def __post_init__(self):
        _require(type(self.schema_version) is str and self.schema_version == _AUTHORITY
                 and self.fixture_only is True and self.official_action_authorized is False
                 and type(self.pins) is BundleFixtureHostPins and type(self.planning) is BundlePlanningScope
                 and self.planning.planning_sha256 == self.pins.planning_sha256
                 and type(self.planning_calls_consumed) is int and self.planning_calls_consumed == 2
                 and type(self.deadline_monotonic) in (float, int) and math.isfinite(self.deadline_monotonic)
                 and all(_hex(x, 64) for x in (self.binding_sha256, self.custody_sha256, self.receipt_sha256,
                     self.derived_descriptor_sha256, self.development_sha256, self.holdout_sha256, self.commitment_sha256))
                 and self.development_sha256 != self.holdout_sha256
                 and BundleDevelopmentCommitment(self.custody_sha256, self.binding_sha256, self.receipt_sha256,
                     self.derived_descriptor_sha256, self.development_sha256).commitment_sha256 == self.commitment_sha256,
                 "bundle_host_authority")

    @property
    def authority_sha256(self):
        return canonical_sha256(asdict(self))

    @property
    def draft_id(self):
        return self.pins.draft_id

    @property
    def project_id(self):
        return self.pins.project_id

    @property
    def planning_sha256(self):
        return self.pins.planning_sha256

    @property
    def intake_store_id(self):
        return self.pins.intake_store_id

    @property
    def confirmation_store_id(self):
        return self.pins.confirmation_store_id

    @property
    def final_store_id(self):
        return self.pins.final_store_id


@dataclass(frozen=True, repr=False, eq=False)
class BundleFixtureIntakePermit:
    """Ephemeral capability for one synthetic intake on its exact live planner.

    Only the issuing host retains the authoritative object identity. A caller
    can manufacture lookalike objects or copy their fields, not the live grant.
    The fixture child receives bounded data, never this capability or the host.
    """
    _host: BundleFixtureHostSession

    def __post_init__(self):
        _require(type(self._host) is BundleFixtureHostSession, "bundle_host_intake_issuer")

    def __reduce_ex__(self, protocol):
        raise TypeError("bundle_host_nonportable_permit")

    def consume(self, *, evaluator_session):
        _require(type(self._host) is BundleFixtureHostSession, "bundle_host_intake_issuer")
        BundleFixtureHostSession._consume_intake(self._host, self, evaluator_session)

    def check_live(self, *, evaluator_session):
        _require(type(self._host) is BundleFixtureHostSession, "bundle_host_intake_issuer")
        BundleFixtureHostSession._check_consumed_intake(self._host, self, evaluator_session)


class BundleFixtureHostSession:
    """Pinned process-local session. No constructor from metadata/readback/handle."""
    def __init__(self, *, pins, expected_pins_sha256, planning_session):
        from .broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
        _require(type(pins) is BundleFixtureHostPins and _hex(expected_pins_sha256, 64)
                 and pins.pins_sha256 == expected_pins_sha256
                 and type(planning_session) is BundleFixturePlanningSession
                 and type(planning_session.scope) is BundlePlanningScope
                 and planning_session.scope.planning_sha256 == pins.planning_sha256
                 and planning_session.remaining_seconds > 0, "bundle_host_preflight")
        self._pins, self._pin = pins, expected_pins_sha256
        self._planner = planning_session
        self._deadline = planning_session.deadline_monotonic
        self._authority = self._authority_pin = self._evaluator = self._release = None
        self._issued = self._worker_started = False
        self._intake_prepared = self._intake_consumed = False
        self._permit = self._intake_custody = self._intake_evaluator = None
        self._binding_pin = self._custody_pin = None
        self._recipe_pin = None
        self._pid, self._lock = os.getpid(), RLock()
        self._owner = self  # reject shallow copies as well as forked/restarted sessions
        # Atomic against a concurrent planning start/second host. A failed
        # planning attempt (including pre-dispatch failure) cannot be adopted.
        planning_session.bind_fixture_host_once()

    @property
    def planning_session(self):
        return self._planner

    @property
    def deadline_monotonic(self):
        return self._deadline

    @property
    def remaining_seconds(self):
        return self._planner.remaining_seconds if self._same_host() else 0.

    def _same_host(self):
        return self is self._owner and self._pid == os.getpid()

    def _live_binding(self, expected_binding):
        _require(self._same_host() and self._pins.pins_sha256 == self._pin
                 and self._pins.planning_sha256 == self._planner.scope.planning_sha256
                 and self._deadline == self._planner.deadline_monotonic and _hex(expected_binding, 64)
                 and self._planner.planning_calls_consumed == 2, "bundle_host_planning_budget")
        return self._planner.require_verified_binding(expected_binding)

    def prepare_intake(self, *, custody, expected_binding_sha256, expected_custody_sha256):
        """Pin live scope, dictionary, aliases and join/split BEFORE receiving any fixture bytes."""
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            _require(not self._issued and not self._intake_prepared, "bundle_host_intake_spent")
            self._intake_prepared = True
            _require(self._planner.calls_consumed == 2 and type(custody) is BundleCustody
                     and _hex(expected_custody_sha256, 64)
                     and custody.expected_binding_sha256 == expected_binding_sha256
                     and custody.source == self._planner.source, "bundle_host_intake_scope")
            binding = self._live_binding(expected_binding_sha256)
            checked, _ = _checked(custody, expected_custody_sha256)
            _require(binding == checked, "bundle_host_intake_scope")
            self._intake_custody = custody
            self._binding_pin, self._custody_pin = expected_binding_sha256, expected_custody_sha256
            self._permit = BundleFixtureIntakePermit(self)
            self._planner.check_live()
            return self._permit

    def _consume_intake(self, permit, evaluator):
        from .model_lab.app_bundle_fixture_process import SyntheticBundleFixtureSession
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            _require(type(permit) is BundleFixtureIntakePermit and permit is self._permit
                     and not self._issued and not self._intake_consumed, "bundle_host_intake_spent")
            self._intake_consumed = True  # never reissue after a failed or uncertain child handoff
            _require(type(evaluator) is SyntheticBundleFixtureSession and evaluator.intake_permit is permit
                     and evaluator.custody is self._intake_custody
                     and evaluator.expected_custody_sha256 == self._custody_pin
                     and evaluator.pinned_store_id == self._pins.intake_store_id
                     and evaluator.deadline_monotonic == self._deadline
                     and self._planner.calls_consumed == 2, "bundle_host_intake_session")
            binding = self._live_binding(self._binding_pin)
            _require(self._intake_custody.binding == binding
                     and self._intake_custody.custody_sha256 == self._custody_pin,
                     "bundle_host_intake_scope")
            self._planner.check_live()
            self._intake_evaluator = evaluator

    def _check_consumed_intake(self, permit, evaluator):
        # No repeated wire processing on every bounded pipe poll, and no new
        # lease. Cancellation/deadline of the original planner still apply.
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            _require(permit is self._permit and self._intake_consumed
                     and evaluator is self._intake_evaluator and self._intake_evaluator is not None,
                     "bundle_host_intake_session")
            self._planner.check_live()

    def _derive(self, evaluator, release, expected_binding, expected_custody):
        from .model_lab.app_bundle_fixture_process import SyntheticBundleFixtureSession
        _require(self._same_host() and type(evaluator) is SyntheticBundleFixtureSession
                 and self._intake_consumed and evaluator is self._intake_evaluator
                 and expected_binding == self._binding_pin and expected_custody == self._custody_pin
                 and _hex(expected_binding, 64) and _hex(expected_custody, 64)
                 and self._pins.pins_sha256 == self._pin
                 and self._pins.planning_sha256 == self._planner.scope.planning_sha256
                 and self._deadline == self._planner.deadline_monotonic == evaluator.deadline_monotonic
                 and evaluator.pinned_store_id == self._pins.intake_store_id
                 and evaluator.expected_custody_sha256 == expected_custody, "bundle_host_session")
        # Child-generated, verified receipt identity only. Caller-created
        # equal dataclasses are not accepted as a successful child handoff.
        view = evaluator.verify_returned_release(release)
        binding = self._planner.require_verified_binding(expected_binding)
        _require(type(binding) is BundleOuterBinding and type(view) is BundleDevelopmentCommitment
                 and self._planner.planning_calls_consumed == 2
                 and binding.scope == self._planner.scope and binding.binding_sha256 == expected_binding
                 and evaluator.custody.binding == binding and evaluator.custody.source == self._planner.source
                 and evaluator.custody.custody_sha256 == expected_custody
                 and (view.binding_sha256, view.custody_sha256, view.derived_descriptor_sha256) ==
                     (expected_binding, expected_custody, binding.derived_descriptor.descriptor_sha256),
                 "bundle_host_provenance")
        return BundleFixtureHostAuthority(
            self._pins, binding.scope, expected_binding, expected_custody, view.receipt_sha256,
            view.derived_descriptor_sha256, view.development_sha256, release.holdout_sha256,
            view.commitment_sha256, 2, self._deadline)

    def issue(self, *, evaluator_session, release, expected_binding_sha256, expected_custody_sha256):
        """One live issuance after committed fixture release, never a second attempt."""
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            _require(not self._issued, "bundle_host_issue_spent")
            self._issued = True  # uncertain, incomplete or late handoff stays closed
            _require(self._planner.calls_consumed == 2, "bundle_host_planning_budget")
            authority = self._derive(evaluator_session, release, expected_binding_sha256, expected_custody_sha256)
            self._evaluator, self._release = evaluator_session, release
            self._authority, self._authority_pin = authority, authority.authority_sha256
            self._planner.check_live()
            return authority

    def verify(self, authority, *, evaluator_session, release):
        """Recheck exact live, unexpired session and actual release; no action grant."""
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            _require(type(authority) is BundleFixtureHostAuthority and authority is self._authority
                     and evaluator_session is self._evaluator and release is self._release
                     and authority.authority_sha256 == self._authority_pin, "bundle_host_live_proof")
            current = self._derive(evaluator_session, release, authority.binding_sha256, authority.custody_sha256)
            _require(current.authority_sha256 == self._authority_pin, "bundle_host_live_proof")
            self._planner.check_live()
            return authority

    def claim_worker(self, authority, *, evaluator_session, release):
        """Only one original worker, never reset on error; no lease for held data."""
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            self.verify(authority, evaluator_session=evaluator_session, release=release)
            _require(not self._worker_started and self._planner.calls_consumed == 2, "bundle_host_worker_spent")
            self._worker_started = True

    def lock_search_once(self, authority, *, evaluator_session, release, recipe_sha256):
        """Before any Search observation, fix the recipe once in this one-shot flight."""
        _require(self._same_host(), "bundle_host_process")
        with self._lock:
            self.verify(authority, evaluator_session=evaluator_session, release=release)
            _require(self._worker_started and self._recipe_pin is None
                     and _hex(recipe_sha256, 64), "bundle_host_search_spent")
            self._recipe_pin = recipe_sha256
