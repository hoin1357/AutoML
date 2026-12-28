"""Metadata-only host authority for a combined publisher source.

The existing separated-source authority and its canonical v1 bytes are
unchanged. A combined authority binds the distinct, ledger-committed v2
intake receipt to one explicitly authorized pre-body planning scope and
one finite remaining research budget. This module never stages input,
grants source or evaluator access, or scores. The host registry is the
separate caller responsible for atomic registration and claim.
"""
from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass
import math
import re

from . import _llm_json
from .assessment_host import (
    AssessmentHostAuthority, AssessmentHostRegistry, _authority_from_json, _digest, _hex, _MAX_RESPONSE_BYTES,
)
from .broker.codex_transport import CODEX_EFFORTS
from .contracts.common import canonical_json, canonical_sha256
from .model_lab.declarative_combined_plan import MAX_COMBINED_PLAN_ATTEMPTS
from .model_lab import static_feature_profile as feature_profile
from .source_intake_reservation import (
    ApprovedSource, CombinedDerivation, CombinedSourceIntakeReceipt, SourceIntakeLedger,
)

_PLANNING_SCHEMA = "combined-planning-authority.v1"
_AUTHORITY_SCHEMA = "prospective-combined-assessment-host.v2"
_LOCK_SCHEMA = "combined-private-scope-lock.v1"
_MAX_SCOPE_LOCK_BYTES = 2 * 1024 * 1024
_MAX_AUTHORITY_BYTES = 4 * 1024 * 1024


def _settings(model, effort, max_calls, max_seconds, max_response_bytes):
    if (type(model) is not str or model.lower().startswith("sk-")
            or model.lower() == "codex-default"
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)
            or type(effort) is not str or effort not in CODEX_EFFORTS
            or type(max_calls) is not int or not 1 <= max_calls <= 24
            or type(max_seconds) not in (int, float) or not 60 <= max_seconds <= 1800
            or not math.isfinite(max_seconds)
            or type(max_response_bytes) is not int or not 1024 <= max_response_bytes <= _MAX_RESPONSE_BYTES):
        raise ValueError("Require an explicitly bounded combined research configuration.")


@dataclass(frozen=True, repr=False)
class CombinedPlanningAuthority:
    """Private metadata pin for the original scope and total research budget.

    The descriptor is the reviewed public data dictionary's canonical hash;
    the source binding additionally commits to the approved private source
    identity, locator and normalization contract. The caller independently
    authenticates both and the user's scope before authorizing any action.
    """
    source_binding_sha256: str
    descriptor_sha256: str
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    max_calls: int
    max_seconds: int | float
    max_response_bytes: int
    schema_version: str = _PLANNING_SCHEMA
    # InitVar is intentionally excluded from asdict: a distinct version tag
    # commits the new capability while historical canonical documents stay exact.
    feature_transform_version: InitVar[str | None] = None

    def __post_init__(self, feature_transform_version):
        version = feature_profile.checked_version(feature_transform_version)
        if version is not None and self.schema_version == _PLANNING_SCHEMA:
            object.__setattr__(self, "schema_version", feature_profile.PLANNING_SCHEMA)
        if type(self.schema_version) is not str or self.schema_version not in (_PLANNING_SCHEMA, feature_profile.PLANNING_SCHEMA):
            raise ValueError("Require the exact combined planning authority schema.")
        object.__setattr__(self, "feature_transform_version",
                           feature_profile.VERSION if self.schema_version == feature_profile.PLANNING_SCHEMA else None)
        for digest in (self.source_binding_sha256, self.descriptor_sha256,
                       self.accepted_goal_sha256, self.approved_scope_sha256):
            _digest(digest)
        _settings(self.model, self.effort, self.max_calls, self.max_seconds, self.max_response_bytes)

    @property
    def planning_authority_sha256(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True, repr=False)
class CombinedScopeLock:
    """Canonical private plan and reviewed descriptor, not a role packet.

    Both accessors return fresh validated copies. No raw relay text, source
    bytes, membership lists, paths or held values are stored here. A lock is
    inert until its exact hashes and contents are checked against actual role
    evidence by the host registry.
    """
    plan_json: str
    descriptor_json: str
    schema_version: str = _LOCK_SCHEMA

    def __post_init__(self):
        from .model_lab.declarative_combined_scope import validate_combined_outer_lock

        if (self.schema_version != _LOCK_SCHEMA or type(self.schema_version) is not str
                or type(self.plan_json) is not str or type(self.descriptor_json) is not str
                or not 0 < len(self.plan_json.encode("utf-8")) + len(self.descriptor_json.encode("utf-8"))
                    <= _MAX_SCOPE_LOCK_BYTES):
            raise ValueError("Require a bounded canonical private combined scope lock.")
        plan, descriptor = self.plan, self.descriptor
        if (canonical_json(plan.model_dump(mode="json")).decode("utf-8") != self.plan_json
                or canonical_json(descriptor.model_dump(mode="json")).decode("utf-8") != self.descriptor_json):
            raise ValueError("Private combined scope lock differs from its canonical records.")
        validate_combined_outer_lock(plan, descriptor, expected_plan_sha256=plan.plan_sha256,
                                     expected_descriptor_sha256=descriptor.descriptor_sha256)

    @property
    def plan(self):
        from .model_lab.declarative_combined_plan import CombinedOuterSplitPlan
        return CombinedOuterSplitPlan.model_validate(_llm_json.loads(self.plan_json))

    @property
    def descriptor(self):
        from .model_lab.declarative_combined_plan import CombinedPublisherDescriptor
        return CombinedPublisherDescriptor.model_validate(_llm_json.loads(self.descriptor_json))

    @classmethod
    def from_plan_descriptor(cls, *, plan, descriptor):
        from .model_lab.declarative_combined_plan import CombinedOuterSplitPlan, CombinedPublisherDescriptor
        if type(plan) is not CombinedOuterSplitPlan or type(descriptor) is not CombinedPublisherDescriptor:
            raise ValueError("Require the exact typed combined plan and reviewed descriptor.")
        return cls(canonical_json(plan.model_dump(mode="json")).decode("utf-8"),
                   canonical_json(descriptor.model_dump(mode="json")).decode("utf-8"))


@dataclass(frozen=True, repr=False)
class CombinedAssessmentHostAuthority:
    """Private v2 source/derivation and future launch metadata, not a ticket.

    The admitted upload and development identities are the exact derived DEV
    bytes, never the whole source or its final slice. Remaining settings are
    derived from the original budget and independently observed admission
    costs; a future coordinator must carry the original live deadline
    through handoff, not restart the clock from this historical snapshot.
    """
    draft_id: str
    project_id: str
    upload_sha256: str
    development_sha256: str
    approved_scope_sha256: str
    receipt: CombinedSourceIntakeReceipt
    holdout_alias_digests: tuple[str, ...]
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    planning: CombinedPlanningAuthority
    plan_sha256: str
    role_evidence_sha256: str
    admission_calls: int
    admission_elapsed_seconds: int | float
    final_capable: bool
    scope_lock: CombinedScopeLock
    schema_version: str = _AUTHORITY_SCHEMA

    def __post_init__(self):
        if type(self.schema_version) is not str or self.schema_version != _AUTHORITY_SCHEMA:
            raise ValueError("Require the exact combined host authority schema.")
        for key in (self.draft_id, self.project_id, self.intake_store_id,
                    self.confirmation_store_id, self.final_store_id):
            _hex(key, 32)
        for digest in (self.upload_sha256, self.development_sha256, self.approved_scope_sha256,
                       self.plan_sha256, self.role_evidence_sha256):
            _digest(digest)
        if (type(self.planning) is not CombinedPlanningAuthority
                or type(self.receipt) is not CombinedSourceIntakeReceipt
                or type(self.receipt.source) is not ApprovedSource
                or type(self.receipt.derivation) is not CombinedDerivation
                or type(self.scope_lock) is not CombinedScopeLock
                or self.receipt.store_id != self.intake_store_id
                or len({self.intake_store_id, self.confirmation_store_id, self.final_store_id}) != 3):
            raise ValueError("Require the exact combined source receipt and distinct pinned stores.")
        receipt, parent = self.receipt, self.planning
        derivation = receipt.derivation
        if ((self.plan_sha256, self.role_evidence_sha256)
                != (derivation.plan_sha256, derivation.role_evidence_sha256)
                or parent.source_binding_sha256 != receipt.source.binding_sha256
                or parent.descriptor_sha256 != receipt.source.descriptor_sha256
                or parent.approved_scope_sha256 != self.approved_scope_sha256
                or self.upload_sha256 != derivation.development_sha256
                or self.development_sha256 != derivation.development_sha256
                or self.scope_lock.plan.plan_sha256 != self.plan_sha256
                or self.scope_lock.descriptor.descriptor_sha256 != parent.descriptor_sha256):
            raise ValueError("Combined authority differs from its exact planned scope or derived DEV source.")
        markers = [value.startswith("synthetic:") for value in
                   (receipt.source.family, receipt.source.edition, *receipt.source.aliases)]
        if any(markers) and not all(markers):
            raise ValueError("Synthetic and real source identities must not be mixed.")
        if type(self.holdout_alias_digests) is not tuple or len(self.holdout_alias_digests) > 100:
            raise ValueError("Require the exact alternate combined source digests.")
        for digest in self.holdout_alias_digests:
            _digest(digest)
        aliases = set(self.holdout_alias_digests)
        protected = {receipt.holdout_sha256, self.development_sha256, receipt.custody_artifact_sha256}
        full = {receipt.raw_sha256, receipt.normalized_sha256}
        # Whole-source identities prevent another claimed split of the same
        # body, while DEV must never be treated as a held-source digest.
        if (len(aliases) != len(self.holdout_alias_digests) or not full <= aliases
                or protected & aliases or len(protected) != 3):
            raise ValueError("Combined holdout aliases must bind the full source without including DEV or the held primary.")
        object.__setattr__(self, "holdout_alias_digests", tuple(sorted(aliases)))
        if (type(self.admission_calls) is not int or not 1 <= self.admission_calls <= MAX_COMBINED_PLAN_ATTEMPTS
                or type(self.admission_elapsed_seconds) not in (int, float)
                or not 0 <= self.admission_elapsed_seconds <= parent.max_seconds
                or not math.isfinite(self.admission_elapsed_seconds)
                or type(self.final_capable) is not bool):
            raise ValueError("Require bounded observed combined admission costs.")
        # The existing Studio host launch minimums still apply to the
        # remaining amount; insufficient budget is a no-launch outcome.
        _settings(self.model, self.effort, self.max_calls, self.max_seconds, self.max_response_bytes)

    @property
    def holdout_sha256(self):
        return self.receipt.derivation.holdout_sha256

    @property
    def feature_transform_version(self):
        return self.planning.feature_transform_version

    @property
    def model(self):
        return self.planning.model

    @property
    def effort(self):
        return self.planning.effort

    @property
    def max_calls(self):
        return self.planning.max_calls - self.admission_calls

    @property
    def max_seconds(self):
        return self.planning.max_seconds - self.admission_elapsed_seconds

    @property
    def max_response_bytes(self):
        return self.planning.max_response_bytes

    @property
    def authority_sha256(self):
        return canonical_sha256(asdict(self))


def combined_authority_json(authority: CombinedAssessmentHostAuthority) -> str:
    """Exact canonical private record; never send this to a research role."""
    if type(authority) is not CombinedAssessmentHostAuthority:
        raise ValueError("Require an exact combined v2 host authority.")
    encoded = canonical_json(asdict(authority))
    if not 0 < len(encoded) <= _MAX_AUTHORITY_BYTES:
        raise ValueError("Combined authority record exceeds its admitted size.")
    return encoded.decode("utf-8")


def combined_authority_from_json(encoded: str) -> CombinedAssessmentHostAuthority:
    """Parse only canonical v2 records, never reinterpret a separated v1 row."""
    try:
        if type(encoded) is not str or not 0 < len(encoded.encode("utf-8")) <= _MAX_AUTHORITY_BYTES:
            raise ValueError
        doc = _llm_json.loads(encoded)
        if type(doc) is not dict or doc.get("schema_version") != _AUTHORITY_SCHEMA:
            raise ValueError
        planning, receipt = doc.pop("planning"), doc.pop("receipt")
        lock = doc.pop("scope_lock")
        if type(planning) is not dict or planning.get("schema_version") not in (_PLANNING_SCHEMA, feature_profile.PLANNING_SCHEMA):
            raise ValueError
        if type(receipt) is not dict:
            raise ValueError
        if type(lock) is not dict or lock.get("schema_version") != _LOCK_SCHEMA:
            raise ValueError
        source = receipt.pop("source")
        if (type(source) is not dict or type(source.get("aliases")) is not list
                or type(doc.get("holdout_alias_digests")) is not list
                or type(receipt.get("derivation")) is not dict):
            raise ValueError
        source["aliases"] = tuple(source["aliases"])
        receipt["source"] = ApprovedSource(**source)
        receipt["derivation"] = CombinedDerivation(**receipt["derivation"])
        doc["planning"] = CombinedPlanningAuthority(**planning)
        doc["receipt"] = CombinedSourceIntakeReceipt(**receipt)
        doc["scope_lock"] = CombinedScopeLock(**lock)
        doc["holdout_alias_digests"] = tuple(doc["holdout_alias_digests"])
        authority = CombinedAssessmentHostAuthority(**doc)
        if combined_authority_json(authority) != encoded:
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError, UnicodeError):
        raise ValueError("Invalid or noncanonical combined host authority record.") from None
    return authority


def _known_source_keys(authority):
    # Source lineage and actual body identities only. Planning, recipe,
    # descriptor, envelope, model and other metadata hashes are not data
    # identities and must never cause a cross-project collision.
    if type(authority) not in (AssessmentHostAuthority,CombinedAssessmentHostAuthority):
        # Later source kinds share only the collision index, never the
        # static claim/model/receipt dispatch. Read their exact typed lineage
        # without assigning a new family or treating a proof as a ticket.
        from .model_lab.declarative_temporal_contracts import TemporalHostAuthority
        from .model_lab.declarative_temporal_receipt import temporal_known_source_keys
        from .model_lab.declarative_archive_contracts import ArchiveHostAuthority
        from .model_lab.declarative_archive_receipt import archive_known_source_keys
        from .model_lab.declarative_equivalence_registry import EquivalenceHostAuthority, equivalence_known_source_keys
        from .model_lab.declarative_bundle_actual_registry import BundleHostAuthority, bundle_known_source_keys
        from .model_lab.declarative_native_loop_registry import NativeLoopHostAuthority, native_loop_known_source_keys
        if type(authority) is NativeLoopHostAuthority:
            return native_loop_known_source_keys(authority)
        if type(authority) is BundleHostAuthority:
            return bundle_known_source_keys(authority)
        if type(authority) is EquivalenceHostAuthority:
            return equivalence_known_source_keys(authority)
        if type(authority) is TemporalHostAuthority:
            return temporal_known_source_keys(authority.final_binding,dev_receipt=authority.dev_receipt)
        if type(authority) is ArchiveHostAuthority:
            return archive_known_source_keys(authority.receipt)
        raise ValueError("Unsupported stored source authority version.")
    receipt = authority.receipt
    held = authority.holdout_sha256 if type(authority) is CombinedAssessmentHostAuthority else receipt.normalized_sha256
    keys = receipt.source._keys()
    keys.update("content:" + digest for digest in (
        receipt.raw_sha256, receipt.normalized_sha256, held, authority.development_sha256,
        authority.upload_sha256, *authority.holdout_alias_digests))
    return keys


def _read_stored_authority(row):
    """Validate a private existing row's canonical authority commitment."""
    draft_id, project_id, receipt_sha, authority_sha, encoded, status, claim_id = row
    try:
        if type(encoded) is not str or not 0 < len(encoded.encode("utf-8")) <= _MAX_AUTHORITY_BYTES:
            raise ValueError
        doc = _llm_json.loads(encoded)
        if type(doc) is not dict:
            raise ValueError
        if doc.get("schema_version") == _AUTHORITY_SCHEMA:
            stored = combined_authority_from_json(encoded)
        elif doc.get("schema_version") == "prospective-temporal-assessment-host.v3":
            from .model_lab.declarative_temporal_contracts import _stored_temporal
            return _stored_temporal(row)[0]
        elif doc.get("schema_version") in ("prospective-equivalence-loop-assessment-host.v2","prospective-bundle-loop-assessment-host.v2"):
            from .model_lab.declarative_native_loop_registry import _stored_loop
            return _stored_loop(row)[0]
        elif doc.get("schema_version") == "prospective-native-bundle-assessment-host.v1":
            from .model_lab.declarative_bundle_actual_registry import _stored_bundle
            return _stored_bundle(row)[0]
        elif doc.get("schema_version") == "prospective-equivalence-assessment-host.v1":
            from .model_lab.declarative_equivalence_registry import _stored_equivalence
            return _stored_equivalence(row)[0]
        elif doc.get("schema_version") == "prospective-archive-assessment-host.v4":
            from .model_lab.declarative_archive_contracts import _stored_archive
            return _stored_archive(row)[0]
        elif "schema_version" not in doc:
            # The existing separated v1 canonical format has no explicit
            # schema field in its stored JSON. Do not modify its parser.
            stored = _authority_from_json(encoded)
        else:
            raise ValueError
        if (type(stored) not in (AssessmentHostAuthority, CombinedAssessmentHostAuthority)
                or (draft_id, project_id, receipt_sha, authority_sha) !=
                (stored.draft_id, stored.project_id, stored.receipt.receipt_sha256, stored.authority_sha256)
                or status not in ("registered", "claimed") or (claim_id is not None) != (status == "claimed")):
            raise ValueError
        if claim_id is not None:
            _hex(claim_id, 32)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, UnicodeError):
        raise ValueError("An existing host source authority record is not verified.") from None
    return stored


def _reject_registry_source_overlap(db, authority, *, exclude_handle=None):
    """Check combined-versus-v1/v2 identities in the caller's registry transaction.

    Keep separated-v1 versus separated-v1 launch behavior unchanged. A
    combined source may never collide with a known existing authority of
    either type, including an unclaimed one; the inverse is also required.
    """
    known = _known_source_keys(authority)
    rows = db.execute("""SELECT handle,draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id
                         FROM authorities""")
    for row in rows:
        if row[0] == exclude_handle:
            continue
        if type(authority) is AssessmentHostAuthority:
            # V1 historically did not compare DEV/alternate source identity
            # between v1 registrations. Do not change that route's policy.
            if type(row[5]) is not str or not 0 < len(row[5].encode("utf-8")) <= _MAX_AUTHORITY_BYTES:
                raise ValueError("Invalid bounded existing host source authority record.")
            hint = _llm_json.loads(row[5])
            if type(hint) is dict and "schema_version" not in hint:
                continue
        if known & _known_source_keys(_read_stored_authority(row[1:])):
            raise ValueError("An existing host authority already binds a combined source identity.")


def _verify_combined_admission(authority, *, expected_authority_sha256,
                               expected_planning_authority_sha256, descriptor, accepted_goal,
                               previous_validation_error, request_json, response_json, diagnostic_json,
                               observed_admission_calls, observed_admission_elapsed_seconds):
    """Pure check of the pinned plan, locked metadata, and actual relay wire."""
    from .model_lab.declarative_combined_plan import (
        CombinedAdmissionEvidence, CombinedPublisherDescriptor, CombinedSourceAdmissionProposal,
        verify_combined_admission_evidence,
    )

    if (type(authority) is not CombinedAssessmentHostAuthority
            or authority.authority_sha256 != _digest(expected_authority_sha256)
            or authority.planning.planning_authority_sha256 != _digest(expected_planning_authority_sha256)
            or combined_authority_from_json(combined_authority_json(authority)) != authority
            or type(observed_admission_calls) is not int or observed_admission_calls != authority.admission_calls
            or type(observed_admission_elapsed_seconds) not in (int, float)
            or observed_admission_elapsed_seconds != authority.admission_elapsed_seconds
            or not math.isfinite(observed_admission_elapsed_seconds)):
        raise ValueError("Combined authority differs from its exact host and admission commitments.")
    planning = authority.planning
    # This cap was selected before admission, not after seeing a response.
    # The outer JSON may escape every character, so verify its bound and
    # the exact raw response size independently of the general schema limit.
    if (type(response_json) is not bytes
            or not 0 < len(response_json) <= 6 * planning.max_response_bytes + 4096):
        raise ValueError("Combined admission response exceeds the pinned research budget.")
    admission_evidence = verify_combined_admission_evidence(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=authority.admission_calls,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_model=planning.model, expected_effort=planning.effort,
        **feature_profile.feature_kwargs(planning.feature_transform_version),
    )
    if (type(admission_evidence) is not CombinedAdmissionEvidence
            or len(_llm_json.loads(response_json)["raw_response"].encode("utf-8")) > planning.max_response_bytes):
        raise ValueError("Expected the exact validated combined role evidence.")
    evidence, proposal = admission_evidence.receipt, admission_evidence.proposal
    reviewed = CombinedPublisherDescriptor.model_validate(descriptor.model_dump(mode="json")
        if type(descriptor) is CombinedPublisherDescriptor else descriptor)
    expected = {
        "schema_version": "combined-admission-role-evidence.v1",
        "planning_authority_sha256": planning.planning_authority_sha256,
        "descriptor_sha256": planning.descriptor_sha256,
        "accepted_goal_sha256": planning.accepted_goal_sha256,
        "plan_attempt_ordinal": authority.admission_calls,
        "requested_model": planning.model, "requested_effort": planning.effort,
        "action": "propose", "plan_sha256": authority.plan_sha256,
        "provider_verified": False, "source_access_authorized": False, "official_access_authorized": False,
    }
    committed_digests = {"request_context_sha256", "request_file_sha256", "response_file_sha256",
                         "diagnostic_file_sha256", "raw_response_sha256", "proposal_sha256"}
    unknown_usage = {"input_tokens", "output_tokens", "cost", "actual_model", "provider_request_id"}
    if (type(evidence) is not dict
            or set(evidence) != set(expected) | committed_digests | unknown_usage | {"previous_validation_error"}
            or admission_evidence.role_evidence_sha256 != authority.role_evidence_sha256
            or canonical_sha256(evidence) != authority.role_evidence_sha256
            or any(type(evidence.get(key)) is not type(value) or evidence[key] != value
                   for key, value in expected.items())
            or type(proposal) is not CombinedSourceAdmissionProposal
            or proposal.action != "propose" or proposal.plan is None
            or proposal.plan.plan_sha256 != authority.plan_sha256
            or authority.scope_lock != CombinedScopeLock.from_plan_descriptor(plan=proposal.plan,descriptor=reviewed)
            or canonical_sha256(proposal.model_dump(mode="json")) != evidence["proposal_sha256"]
            or any(evidence[name] is not None for name in unknown_usage)):
        raise ValueError("Combined admission role evidence differs from the planned source, model or split.")
    for name in committed_digests:
        _digest(evidence[name])
    return authority.authority_sha256


def verify_combined_authority(authority, *, registry, expected_authority_sha256,
                              expected_planning_authority_sha256,
                              descriptor, accepted_goal, previous_validation_error,
                              request_json, response_json, diagnostic_json,
                              observed_admission_calls, observed_admission_elapsed_seconds):
    """Read-only diagnostic validation, not a registration or launch grant."""
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require the exact existing host registry.")
    _verify_combined_admission(authority, expected_authority_sha256=expected_authority_sha256,
        expected_planning_authority_sha256=expected_planning_authority_sha256, descriptor=descriptor,
        accepted_goal=accepted_goal, previous_validation_error=previous_validation_error,
        request_json=request_json, response_json=response_json, diagnostic_json=diagnostic_json,
        observed_admission_calls=observed_admission_calls,
        observed_admission_elapsed_seconds=observed_admission_elapsed_seconds)

    intake, confirmation, final = registry._ledgers()
    if (type(intake) is not SourceIntakeLedger
            or (authority.intake_store_id, authority.confirmation_store_id, authority.final_store_id)
                != (intake.store_id, confirmation.store_id, final.store_id)):
        raise ValueError("Combined authority differs from the existing pinned stores.")
    # Validate the host registry identity and original paths without updating
    # any registry/ledger rows. Its v1 readers and original schema are intact.
    with registry._transaction(False) as db:
        registry._verify_store_identities()
        if intake.verify_combined_receipt(authority.receipt) != authority.receipt.receipt_sha256:
            raise ValueError("Combined intake commitment is not verified.")
        if db.execute("""SELECT 1 FROM authorities
                         WHERE draft_id IN (?,?) OR project_id IN (?,?) OR source_receipt=?""",
                      (authority.draft_id, authority.project_id, authority.draft_id,
                       authority.project_id, authority.receipt.receipt_sha256)).fetchone():
            raise ValueError("Combined source or project already has prospective authority.")
        _reject_registry_source_overlap(db, authority)
        source = authority.receipt.source
        keys = {"id:" + key for key in (source.family, *source.aliases)}
        keys.update("content:" + digest for digest in (
            authority.receipt.raw_sha256, authority.receipt.normalized_sha256,
            authority.development_sha256, authority.holdout_sha256, *authority.holdout_alias_digests))
        keys = tuple(sorted(keys))
        for ledger in (confirmation, final):
            with ledger._transaction(False) as db:
                if (db.execute("SELECT 1 FROM attempts WHERE family=?", (source.family,)).fetchone()
                        or db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})",
                                      keys).fetchone()):
                    raise ValueError("Existing evaluation identity prevents a fresh combined authority.")
    return authority.authority_sha256
