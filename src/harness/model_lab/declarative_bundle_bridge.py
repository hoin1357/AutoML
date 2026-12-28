"""Inert, synthetic-only bridge from a publisher bundle to the static outer planner.

No source access, transport dispatch, clock restart, registry, host authority,
release, or final-evaluation capability. The host must independently authenticate
the original synthetic source, planning pin and both private relay wires. This
stage deliberately admits only one proposed answer from each distinct role.
"""
from dataclasses import asdict, dataclass
import csv
from hashlib import sha256
import io
import re
from urllib.parse import urlsplit

from harness import _llm_json
from harness.broker.dot_combined_planning_transport import MIN_POST_PLANNING_CALLS
from harness.combined_assessment_authority import _settings
from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource

from .declarative_bundle_plan import (
    BundleJoinPlan, BundlePublisherDescriptor, prepare_bundle_join,
    validate_bundle_feature_selection, verify_bundle_admission_evidence,
)
from .declarative_combined_plan import (
    CombinedOuterSplitPlan, CombinedPublisherDescriptor,
    build_combined_admission_role_context, verify_combined_admission_evidence,
)
from .declarative_combined_scope import validate_combined_inner_recipe, validate_combined_outer_lock
from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds

_META_MAX = 2_000_000
_ROLE_MAX = 65536


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(value):
    _require(type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value), "bundle_bridge_digest")
    return value


def _record(raw, cls):
    _require(type(raw) is bytes and 0 < len(raw) <= _META_MAX, "bundle_bridge_metadata")
    try:
        result = cls.model_validate(_llm_json.loads(raw))
        if canonical_json(result.model_dump(mode="json")) == raw:
            return result
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        pass
    raise ValueError("bundle_bridge_metadata")


def _encode(value):
    try:
        raw = canonical_json(value.model_dump(mode="json"))
        if 0 < len(raw) <= _META_MAX:
            return raw
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        pass
    raise ValueError("bundle_bridge_metadata")


@dataclass(frozen=True, repr=False)
class BundlePlanningScope:
    """Preapproved private pin; never a CombinedPlanningAuthority or a claim."""
    source_binding_sha256: str
    descriptor_sha256: str
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    max_calls: int
    max_seconds: int | float
    max_response_bytes: int

    def __post_init__(self):
        for key in (self.source_binding_sha256, self.descriptor_sha256,
                    self.accepted_goal_sha256, self.approved_scope_sha256):
            _digest(key)
        _settings(self.model, self.effort, self.max_calls, self.max_seconds, self.max_response_bytes)
        _require(self.max_calls >= 2 + MIN_POST_PLANNING_CALLS and self.max_response_bytes <= _ROLE_MAX,
                 "bundle_bridge_research_budget")

    @property
    def planning_sha256(self):
        return canonical_sha256({"schema_version": "synthetic-bundle-join-planner-pin.v1", **asdict(self)})


@dataclass(frozen=True, repr=False)
class RelayWire:
    request_json: bytes
    response_json: bytes
    diagnostic_json: bytes

    def checked(self, max_response_bytes):
        for raw, limit in ((self.request_json, _META_MAX), (self.response_json, 6*max_response_bytes + 4096),
                           (self.diagnostic_json, 16384)):
            _require(type(raw) is bytes and 0 < len(raw) <= limit, "bundle_bridge_wire_bounds")
        try:
            response = _llm_json.loads(self.response_json)
            if (type(response) is dict and type(response.get("raw_response")) is str
                    and 0 < len(response["raw_response"].encode("utf-8")) <= max_response_bytes):
                return {"request_json": self.request_json, "response_json": self.response_json,
                        "diagnostic_json": self.diagnostic_json}
        except (ValueError, TypeError, RecursionError, OverflowError):
            pass
        raise ValueError("bundle_bridge_wire_bounds")


@dataclass(frozen=True, repr=False)
class BundleOuterRequest:
    """Fixed flat public dictionary and a separate pin for the second wire.

    The native role accepts that reviewed dictionary, not the bundle metadata,
    publisher source binding, joined rows, or join relay. The parent chain
    appears only as a private digest on the second wire's outer envelope.
    """
    parent_sha256: str
    descriptor_json: bytes
    join_plan_json: bytes
    derived_descriptor_json: bytes
    prebody_sha256: str
    join_role_evidence_sha256: str

    @property
    def derived_descriptor(self):
        return _record(self.derived_descriptor_json, CombinedPublisherDescriptor)

    @property
    def planning_sha256(self):
        return canonical_sha256({
            "schema_version": "synthetic-bundle-derived-outer-planner-pin.v1",
            "parent_planning_sha256": self.parent_sha256, "prebody_sha256": self.prebody_sha256,
            "join_role_evidence_sha256": self.join_role_evidence_sha256,
            "derived_descriptor_sha256": self.derived_descriptor.descriptor_sha256,
        })


def prepare_bundle_outer_request(*, scope, expected_planning_sha256, source, descriptor, accepted_goal,
                                 research_mode, join_wire):
    """Verify the first exact request/response/diagnostic and derive the next dictionary."""
    from harness.studio import assessment_scope_sha256

    _require(type(scope) is BundlePlanningScope and type(source) is ApprovedSource
             and type(descriptor) is BundlePublisherDescriptor and type(join_wire) is RelayWire,
             "bundle_bridge_types")
    _require(all(v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases))
             and (urlsplit(source.locator).hostname or "").endswith(".invalid"),
             "bundle_bridge_synthetic_only")
    _require(scope.planning_sha256 == _digest(expected_planning_sha256)
             and source.binding_sha256 == scope.source_binding_sha256
             and source.descriptor_sha256 == scope.descriptor_sha256
             and type(accepted_goal) is str and accepted_goal == accepted_goal.strip()
             and scope.accepted_goal_sha256 == canonical_sha256(accepted_goal)
             and scope.approved_scope_sha256 == assessment_scope_sha256(accepted_goal, research_mode),
             "bundle_bridge_scope")
    # Canonical copy before any checks: role DTOs contain mutable sequences.
    reviewed_wire = _encode(descriptor)
    reviewed = _record(reviewed_wire, BundlePublisherDescriptor)
    _require(reviewed.descriptor_sha256 == scope.descriptor_sha256, "bundle_bridge_descriptor")
    proof = verify_bundle_admission_evidence(
        descriptor=reviewed, accepted_goal=accepted_goal, attempt_ordinal=1, previous_validation_error=None,
        expected_planning_authority_sha256=scope.planning_sha256, expected_model=scope.model,
        expected_effort=scope.effort, **join_wire.checked(scope.max_response_bytes))
    choice = proof.proposal
    _require(choice.action == "propose" and type(choice.plan) is BundleJoinPlan, "bundle_bridge_join_not_proposed")
    selected = prepare_bundle_join(reviewed, choice.plan)
    flat = selected.derived_descriptor
    # Require an admissible metadata-only second context *before* any reserve.
    build_combined_admission_role_context(descriptor=flat, accepted_goal=accepted_goal)
    return BundleOuterRequest(scope.planning_sha256, reviewed_wire, _encode(choice.plan), _encode(flat),
                              _digest(selected.prebody_sha256), _digest(proof.role_evidence_sha256))


@dataclass(frozen=True, repr=False)
class BundleOuterBinding:
    """Private, replay-verifiable transcript lock. NOT a native v2 authority.

    Call verify_bundle_outer_binding before trusting even a typed value: its
    construction or a digest alone proves neither custody nor role authenticity.
    Fresh DTO accessors do not expose the underlying immutable metadata to mutation.
    """
    scope: BundlePlanningScope
    accepted_goal: str
    research_mode: str
    join_wire: RelayWire
    outer_wire: RelayWire
    request: BundleOuterRequest
    outer_plan_json: bytes
    outer_role_evidence_sha256: str

    @property
    def descriptor(self):
        return _record(self.request.descriptor_json, BundlePublisherDescriptor)

    @property
    def derived_descriptor(self):
        return self.request.derived_descriptor

    @property
    def join_plan(self):
        return _record(self.request.join_plan_json, BundleJoinPlan)

    @property
    def outer_plan(self):
        return _record(self.outer_plan_json, CombinedOuterSplitPlan)

    @property
    def source_binding_sha256(self):
        return self.scope.source_binding_sha256

    @property
    def join_role_evidence_sha256(self):
        return self.request.join_role_evidence_sha256

    @property
    def role_evidence_sha256(self):
        return canonical_sha256({"schema_version": "synthetic-bundle-two-role-evidence.v1",
                                 "join": self.join_role_evidence_sha256, "outer": self.outer_role_evidence_sha256})

    @property
    def binding_sha256(self):
        return canonical_sha256({
            "schema_version": "synthetic-bundle-joined-outer-binding.v1",
            "outer_planning_pin_sha256": self.request.planning_sha256,
            "outer_plan_sha256": self.outer_plan.plan_sha256, "role_evidence_sha256": self.role_evidence_sha256,
        })


def bind_bundle_outer_plan(*, scope, expected_planning_sha256, source, descriptor, accepted_goal, research_mode,
                           join_wire, outer_wire):
    """Check both roles, one original budget, and the unchanged static engine's limits.

    No source/ledger/budget is opened or changed here. Elapsed time is not
    inferred from transcripts. A live coordinator would have to own a single
    original deadline and charge all calls; this record cannot start it.
    """
    parent = prepare_bundle_outer_request(scope=scope, expected_planning_sha256=expected_planning_sha256,
        source=source, descriptor=descriptor, accepted_goal=accepted_goal, research_mode=research_mode,
        join_wire=join_wire)
    _require(type(outer_wire) is RelayWire, "bundle_bridge_types")
    flat = parent.derived_descriptor
    proof = verify_combined_admission_evidence(descriptor=flat, accepted_goal=accepted_goal, attempt_ordinal=1,
        previous_validation_error=None, expected_planning_authority_sha256=parent.planning_sha256,
        expected_model=scope.model, expected_effort=scope.effort, **outer_wire.checked(scope.max_response_bytes))
    _require(_llm_json.loads(join_wire.request_json)["request_id"] != _llm_json.loads(outer_wire.request_json)["request_id"],
             "bundle_bridge_reused_request_id")
    choice = proof.proposal
    _require(choice.action == "propose" and type(choice.plan) is CombinedOuterSplitPlan,
             "bundle_bridge_outer_not_proposed")
    outer = choice.plan
    _require(outer.target_col == _record(parent.join_plan_json, BundleJoinPlan).target_col,
             "bundle_bridge_changed_target")
    validate_combined_outer_lock(outer, flat, expected_plan_sha256=outer.plan_sha256,
                                 expected_descriptor_sha256=flat.descriptor_sha256)
    return BundleOuterBinding(scope, accepted_goal, research_mode, join_wire, outer_wire, parent, _encode(outer),
                              _digest(proof.role_evidence_sha256))


def verify_bundle_outer_binding(binding, *, expected_binding_sha256, source):
    """Reconstruct from both actual wires; never rely on a caller's cached DTOs."""
    _require(type(binding) is BundleOuterBinding and type(binding.scope) is BundlePlanningScope
             and type(binding.request) is BundleOuterRequest, "bundle_bridge_types")
    _digest(expected_binding_sha256)
    checked = bind_bundle_outer_plan(scope=binding.scope, expected_planning_sha256=binding.scope.planning_sha256,
        source=source, descriptor=binding.descriptor, accepted_goal=binding.accepted_goal,
        research_mode=binding.research_mode, join_wire=binding.join_wire, outer_wire=binding.outer_wire)
    _require(checked.binding_sha256 == expected_binding_sha256 and checked == binding, "bundle_bridge_changed_lock")
    return checked


def validate_bundle_inner_recipe(binding, *, expected_binding_sha256, source, package, contract, recipe_document):
    """Metadata-only downstream guard, not worker registration, execution or release."""
    verified = verify_bundle_outer_binding(binding, expected_binding_sha256=expected_binding_sha256, source=source)
    outer, flat = verified.outer_plan, verified.derived_descriptor
    validate_combined_inner_recipe(outer, flat, package, contract, recipe_document,
        expected_plan_sha256=outer.plan_sha256, expected_descriptor_sha256=flat.descriptor_sha256)
    signals = [entry["column"] for entry in package.decision_terms["signal_columns"]]
    for features in (package.approved_inputs, contract.feature_cols, signals):
        validate_bundle_feature_selection(verified.descriptor, verified.join_plan, list(features),
                                         expected_prebody_sha256=verified.request.prebody_sha256)


@dataclass(frozen=True, repr=False)
class BundleDevelopmentCommitment:
    """Inert private diagnostic, not a registry, frozen-model or evaluation authority."""
    custody_sha256: str
    binding_sha256: str
    receipt_sha256: str
    derived_descriptor_sha256: str
    development_sha256: str

    @property
    def commitment_sha256(self):
        return canonical_sha256({"schema_version": "synthetic-bundle-development-view.v1", **asdict(self)})


def verify_bundle_development_release(release, *, custody, expected_custody_sha256, expected_binding_sha256,
                                      intake_ledger, pinned_store_id, expected_receipt_sha256):
    """Read back a previously committed fixture, then verify ONLY its DEV bytes.

    No table staging, source opening, retraining, registry write or promotion
    to native host authority. A substituted body is not parsed even if it has
    exactly the approved flat header. The returned view contains only pins.
    """
    from .declarative_bundle_custody import (
        BundleCustody, BundleDevelopmentRelease, verify_committed_bundle_receipt,
    )
    _require(type(release) is BundleDevelopmentRelease and type(custody) is BundleCustody
             and type(custody.binding) is BundleOuterBinding
             and custody.expected_binding_sha256 == _digest(expected_binding_sha256),
             "bundle_bridge_release")
    # Readback independently replays the complete two-level lock and matches
    # the exact committed source+content indexes. No attempt is reserved here.
    verified = verify_committed_bundle_receipt(release.receipt, intake_ledger=intake_ledger,
        pinned_store_id=pinned_store_id, custody=custody, expected_custody_sha256=expected_custody_sha256,
        expected_receipt_sha256=expected_receipt_sha256)
    binding, data = custody.binding, release.development_csv
    material = release.receipt.materialization
    derivation = material.derivation
    _require(material.source_binding_sha256 == binding.source_binding_sha256
             and material.prebody_join_sha256 == binding.request.prebody_sha256
             and material.join.output_sha256 == derivation.full_normalized_sha256
             and derivation.plan_sha256 == binding.outer_plan.plan_sha256
             and derivation.role_evidence_sha256 == binding.role_evidence_sha256
             and type(data) is bytes and 0 < len(data) <= MAX_DATA_BYTES
             and sha256(data).hexdigest() == derivation.development_sha256, "bundle_bridge_release")
    flat = binding.derived_descriptor
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream, strict=True))
        _require(header == [c.name for c in flat.columns]
                 and validate_csv_bounds(data, max_header_chars=256) == derivation.development_rows,
                 "bundle_bridge_release_schema")
    except (UnicodeError, csv.Error, ValueError, StopIteration):
        raise ValueError("bundle_bridge_release_schema") from None
    return BundleDevelopmentCommitment(expected_custody_sha256, expected_binding_sha256, verified,
                                       flat.descriptor_sha256, derivation.development_sha256)
