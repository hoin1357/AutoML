"""Pre-body, documentary static-bundle plan (not acquisition or score authority).

No source rows, stats, source locations, guessed digests, or member discovery.
The approved host supplies reviewed evidence independently of the research
roles; this module checks consistency, not the truth of a documentary claim.
A join proposal is distinct from the later combined outer-split LLM proposal.
Both must be bound, with the same target, before any source reservation.

Member names are literal publisher-declared archive selectors, NOT OS paths.
Stage 1 binds metadata, LLM join choices and derived dictionary, without any
required member content hash. Stage 2 in the already-reserved evaluator binds
the actual raw member digests to that pin and the existing pure join contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.capabilities import reserved_identifier
from harness.broker.context import RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.contracts.common import Contract, SHA256, canonical_sha256
from . import declarative_bundle_join as pure
from .declarative_combined_plan import (
    CombinedColumnDescriptor, CombinedPublisherDescriptor, _close_schema, _metadata_text, _physical_name,
)
from .declarative_limits import MAX_COLS, MAX_FEATURES


class BundlePlanRejected(ValueError):
    """Safe technical error; no raw proposal, locator, row or selector."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _need(condition, code):
    if not condition:
        raise BundlePlanRejected(code)


def _selector(value):
    pure._member(value)  # identical constrained selector grammar to the child
    _metadata_text(value)
    if reserved_identifier(value):
        raise ValueError("Reserved member selector.")
    return value


def _name(value):
    _physical_name(value)
    return pure._column(value)


def _unique(values):
    return len(values) == len({v.casefold() for v in values})


Selector = Annotated[str, Field(max_length=192), AfterValidator(_selector)]
Name = Annotated[str, Field(max_length=128), AfterValidator(_name)]
Description = Annotated[str, Field(min_length=1, max_length=1000),
                        AfterValidator(lambda text: _metadata_text(text, multiline=True))]


class BundleFactDescriptor(Contract):
    member: Selector
    # Nullable exact uncompressed raw member digest from trusted publisher
    # evidence, never a prerequisite or proxy for acquiring content early.
    publisher_sha256: SHA256 | None = None
    descriptor: CombinedPublisherDescriptor


class BundleKeyPair(Contract):
    fact_key: Name
    lookup_key: Name


class BundleLookupDescriptor(Contract):
    kind: Literal["static_exogenous_immutable"]
    member: Selector
    publisher_sha256: SHA256 | None = None
    static_evidence_sha256: SHA256
    static_evidence_description: Description
    columns: list[CombinedColumnDescriptor] = Field(min_length=1, max_length=MAX_COLS)
    permitted_pairs: list[BundleKeyPair] = Field(min_length=1, max_length=MAX_FEATURES)
    eligible_attributes: list[Name] = Field(min_length=1, max_length=MAX_COLS)


class BundlePublisherDescriptor(Contract):
    schema_version: Literal["bundle-publisher-descriptor.v1"]
    source_edition_sha256: SHA256  # host-reviewed documentary identity, NOT a guessed body hash
    fact: BundleFactDescriptor
    lookups: list[BundleLookupDescriptor] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def checked_relations(self):
        members = [self.fact, *self.lookups]
        if not _unique([m.member for m in members]):
            raise ValueError("Require distinct archive members.")
        attested = [m.publisher_sha256 for m in members if m.publisher_sha256 is not None]
        if len(attested) != len(set(attested)):
            raise ValueError("Duplicate known member contents.")
        facts = {c.name: c for c in self.fact.descriptor.columns}
        if not _unique([_name(c.name) for c in self.fact.descriptor.columns]):
            raise ValueError("Require unambiguous literal columns.")
        outcomes = {c.name.casefold() for c in facts.values() if c.role == "outcome"}
        for lookup in self.lookups:
            # No target payload can enter an exogenous reference table.
            refs = {c.name: c for c in lookup.columns}
            if (not _unique([_name(c.name) for c in lookup.columns])
                    or outcomes.intersection(c.name.casefold() for c in lookup.columns)
                    or any(c.role == "outcome" for c in lookup.columns)):
                raise ValueError("Invalid static reference dictionary.")
            pairs = set()
            for p in lookup.permitted_pairs:
                pair = (p.fact_key, p.lookup_key)
                if (pair in pairs or p.fact_key not in facts or p.lookup_key not in refs
                        or facts[p.fact_key].role not in {"key", "group"}
                        or refs[p.lookup_key].role not in {"key", "group"}):
                    raise ValueError("Require a distinct documented literal key pair.")
                pairs.add(pair)
            if (not _unique(lookup.eligible_attributes)
                    or any(v not in refs or refs[v].role not in {"input", "metadata"}
                           for v in lookup.eligible_attributes)):
                raise ValueError("Require explicitly eligible nonstructural lookup attributes.")
        return self

    @property
    def descriptor_sha256(self):
        return canonical_sha256(self.model_dump(mode="json"))


class BundleOutput(Contract):
    column: Name
    alias: Name
    role: Literal["input", "metadata"]


class BundleJoinStep(Contract):
    lookup_member: Selector
    fact_key: Name
    lookup_key: Name
    cardinality: Literal["N:1", "1:1"]
    unmatched: Literal["keep", "reject"]
    outputs: list[BundleOutput] = Field(min_length=1, max_length=MAX_FEATURES)


class BundleJoinPlan(Contract):
    schema_version: Literal["bundle-join-plan.v1"]
    fact_member: Selector
    target_col: Name
    joins: list[BundleJoinStep] = Field(min_length=1, max_length=2)

    @property
    def plan_sha256(self):
        return canonical_sha256(self.model_dump(mode="json"))


class BundleAdmissionProposal(Contract):
    action: Literal["propose", "defer"]
    plan: BundleJoinPlan | None
    reason: Description

    @model_validator(mode="after")
    def exact_branch(self):
        if (self.action == "propose") != (self.plan is not None):
            raise ValueError("Expected exactly an explicit plan or defer.")
        return self


_INSTRUCTION = """You are the app's pre-acquisition static bundle join-planning role. Work only from the accepted goal and reviewed publisher metadata. The fact table defines the observation population. Review its documented observation meaning, independence basis and candidate outcome. Select one documented fact outcome consistent with the goal. Unknown, temporal, outcome-derived or changing lookup semantics do not establish an eligible static lookup. If the goal or independent documentary basis is insufficient, defer. Do not invent evidence or change the user's goal.
For a proposal, explicitly name the fact member, target, and each listed static exogenous immutable reference once in your chosen order. Select one literal documented fact/lookup key pair per reference. Comparison is exact nonblank CSV text; no casting, trimming, fuzzy matching, or null matches. Choose N:1 (repeated fact key permitted) or 1:1 (uniqueness on both sides). Choose reject for any unmatched fact key or keep to retain the fact row with empty joined fields. No dropping, aggregation, many-to-many, as-of, chaining, new population or learned lookup is supported.
For every output choose a documented eligible lookup attribute, a distinct explicit output alias, and its explicit derived role. Input is permitted only for a documented input; metadata is not a predictor. No key, clock, group, outcome, or opaque identifier may be used as a lookup input. A joined attribute is not evidence of row independence. The fact grain, population order, structural roles and independence basis remain unchanged. No member bodies, samples, labels, counts, statistics or scores are available. This role decides only the join scope; a separate app role must explicitly choose the outer split before acquisition. Do not propose a source location, execute any action, or claim authority to retrieve or score."""
_MAX_DESCRIPTOR = 192 * 1024
_MAX_RESPONSE = 64 * 1024
MAX_BUNDLE_PLAN_ATTEMPTS = 3
_FAILURES = {
    "invalid_bundle_plan_schema": "Return the exact closed proposal or defer with plan=null.",
    "bundle_member_mismatch": "Name the documented fact and each documented lookup exactly once.",
    "bundle_undocumented_target": "Choose a documented fact outcome consistent with the accepted goal, or defer.",
    "bundle_undocumented_pair": "Select a permitted literal key pair for this exact lookup, or defer.",
    "bundle_ineligible_output": "Use eligible attributes, distinct aliases and documentary input/metadata roles.",
    "bundle_output_bounds": "Reduce explicitly selected outputs within the tool limits, or defer.",
}


# Block URI/absolute-path/traversal locators even under an unrecognized base
# directory or storage scheme. Relative named CSV members remain valid as
# selectors only under the separate closed selector grammar. Natural units
# (e.g. m/s), fractions, and descriptive column captions are not locations.
_LOCATOR = re.compile(r"(?i)\b(?:[a-z][a-z0-9+.\-]{0,20}://|file:|www\.)|"
                      r"(?<![\w./])(?:/[^/\s]+/[^\s]+|~[/\\]|\.\.[/\\]|[a-z]:[/\\]|\\\\)")


def _bounded_tree(value, limit):
    # Only these JSON shapes exist in the closed publisher/proposal DTOs.
    # Reject giant host dictionaries, nested arrays or strings before whole-
    # document serialization (also catches cyclic caller-owned containers).
    remaining = limit

    def visit(node, depth):
        nonlocal remaining
        remaining -= 1
        if depth > 16 or remaining < 0:
            raise ValueError()
        if type(node) is dict:
            if len(node) > 32:
                raise ValueError()
            for key, val in node.items():
                if type(key) is not str:
                    raise ValueError()
                visit(key, depth + 1)
                visit(val, depth + 1)
        elif type(node) is list:
            if len(node) > MAX_COLS:
                raise ValueError()
            for val in node:
                visit(val, depth + 1)
        elif type(node) is str:
            remaining -= len(node)
        elif node is not None:
            raise ValueError()
        if remaining < 0:
            raise ValueError()
    visit(value, 0)


def _read(value, cls, limit, failure, *, boundary=None):
    # Host descriptors may be validated objects; never trust mutated instances.
    # The explicit bounds apply equally to encoded wire and host dictionary.
    try:
        if type(value) is cls:
            value = value.model_dump(mode="json")
        if type(value) in (bytes, str):
            if not 0 < len(value) <= limit:
                raise ValueError()
            if type(value) is str and len(value.encode()) > limit:
                raise ValueError()
            value = _llm_json.loads(value)
        _bounded_tree(value, limit)
        if type(value) is not dict or len(json_bytes(value)) > limit:
            raise ValueError()
        try:
            validate_output(value, _INSTRUCTION)
            if _LOCATOR.search(canonical_json(value)):
                raise ValueError()
        except ValueError:
            raise BundlePlanRejected(boundary or failure) from None
        return cls.model_validate(value)
    except BundlePlanRejected:
        raise
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError):
        raise BundlePlanRejected(failure) from None


def _descriptor(d):
    return _read(d, BundlePublisherDescriptor, _MAX_DESCRIPTOR, "invalid_bundle_descriptor")


def _plan(p):
    return _read(p, BundleJoinPlan, _MAX_RESPONSE, "invalid_bundle_plan_schema",
                 boundary="bundle_plan_boundary_violation")


@dataclass(frozen=True, repr=False)
class PreparedBundleJoin:
    descriptor_sha256: str
    plan_sha256: str
    derived_descriptor_sha256: str
    prebody_sha256: str
    member_names: tuple[str, ...]
    _derived_json: bytes

    @property
    def derived_descriptor(self):
        return CombinedPublisherDescriptor.model_validate(_llm_json.loads(self._derived_json))


def _prepare(d, p):
    f = d.fact.descriptor
    _need(p.fact_member == d.fact.member, "bundle_member_mismatch")
    _need(p.target_col in {c.name for c in f.columns if c.role == "outcome"}, "bundle_undocumented_target")
    refs = {l.member: l for l in d.lookups}
    derived = f.model_dump(mode="json")
    names = {c.name.casefold() for c in f.columns}
    n_outputs = 0
    for step in p.joins:
        lookup = refs.pop(step.lookup_member, None)
        _need(lookup is not None, "bundle_member_mismatch")
        _need((step.fact_key, step.lookup_key) in {(pair.fact_key, pair.lookup_key)
              for pair in lookup.permitted_pairs}, "bundle_undocumented_pair")
        by_name = {c.name: c for c in lookup.columns}
        seen = set()
        for out in step.outputs:
            source = by_name.get(out.column)
            _need(out.column in lookup.eligible_attributes and out.column not in seen
                  and out.alias.casefold() not in names and source is not None
                  and (out.role != "input" or source.role == "input"), "bundle_ineligible_output")
            seen.add(out.column)
            names.add(out.alias.casefold())
            n_outputs += 1
            derived["columns"].append({**source.model_dump(mode="json"), "name": out.alias, "role": out.role})
    _need(not refs, "bundle_member_mismatch")
    _need(n_outputs <= MAX_FEATURES and len(names) <= MAX_COLS, "bundle_output_bounds")
    output = CombinedPublisherDescriptor.model_validate(derived)
    dh, ph, oh = d.descriptor_sha256, p.plan_sha256, output.descriptor_sha256
    pin = canonical_sha256({"schema_version": "bundle-prebody-binding.v1",
          "publisher_descriptor_sha256": dh, "join_plan_sha256": ph, "derived_descriptor_sha256": oh})
    return PreparedBundleJoin(dh, ph, oh, pin, (d.fact.member, *(l.member for l in d.lookups)), json_bytes(derived))


def prepare_bundle_join(descriptor, plan):
    """Pure pre-body semantic + structural checks; does not authenticate an LLM."""
    return _prepare(_descriptor(descriptor), _plan(plan))


def validate_bundle_feature_selection(descriptor, plan, feature_cols, *, expected_prebody_sha256):
    """Validate physical predictors under the exact locked source/output roles.

    Supply the actual physical source columns including resolved physical
    lineage, not transformed feature aliases. Never selects or orders features.
    """
    prepared = prepare_bundle_join(descriptor, plan)
    _need(prepared.prebody_sha256 == expected_prebody_sha256, "bundle_prebody_binding")
    f = prepared.derived_descriptor
    structural = {name for key in (*f.documented_grain_keys, *f.documented_group_keys) for name in key}
    allowed = {c.name for c in f.columns if c.role == "input"} - structural
    _need(type(feature_cols) in (list, tuple) and 1 <= len(feature_cols) <= MAX_FEATURES
          and all(type(col) is str for col in feature_cols)
          and len(set(feature_cols)) == len(feature_cols) and set(feature_cols) <= allowed,
          "bundle_ineligible_feature")


def bind_bundle_members(descriptor, plan, member_sha256, *, expected_prebody_sha256):
    """Stage 2: only the reserved child supplies exact raw uncompressed hashes.

    No bytes opened here; the pure join independently checks supplied member
    bytes against these hashes. Its separate ASCII-canonical digest identifies
    the raw-content execution contract, *not* the prebody domain.
    """
    d, p = _descriptor(descriptor), _plan(plan)
    prepared = _prepare(d, p)
    _need(prepared.prebody_sha256 == expected_prebody_sha256, "bundle_prebody_binding")
    _need(type(member_sha256) is dict and set(member_sha256) == set(prepared.member_names),
          "bundle_member_mismatch")
    snapshots = {}
    for m in [d.fact, *d.lookups]:
        digest = member_sha256[m.member]
        _need(type(digest) is str and re.fullmatch(r"[a-f0-9]{64}",digest)
              and (m.publisher_sha256 is None or m.publisher_sha256 == digest), "bundle_member_digest")
        snapshots[m.member] = digest
    admission = {"schema_version": "bundle-admission.v1", "source_edition_sha256": d.source_edition_sha256,
                 "fact": {"member": d.fact.member, "sha256": snapshots[d.fact.member],
                          "columns": [c.name for c in d.fact.descriptor.columns], "target": p.target_col},
                 "lookups": [{"kind": l.kind, "member": l.member, "sha256": snapshots[l.member],
                              "static_evidence_sha256": l.static_evidence_sha256,
                              "columns": [c.name for c in l.columns], "permitted_pairs": [
                                  pair.model_dump(mode="json") for pair in l.permitted_pairs],
                              "eligible_attributes": list(l.eligible_attributes)} for l in d.lookups]}
    pure_plan = {"schema_version": "bundle-join.v1", "fact_member": p.fact_member, "joins": [
        {**step.model_dump(mode="json"), "outputs": [out.model_dump(mode="json", exclude={"role"})
                                                    for out in step.outputs]} for step in p.joins]}
    try:
        return admission, pure_plan, pure.validate_bundle_join(admission, pure_plan)
    except pure.BundleJoinError:
        raise BundlePlanRejected("bundle_raw_binding_invalid") from None


def decode_bundle_admission_proposal(raw, descriptor):
    d = _descriptor(descriptor)
    result = _read(raw, BundleAdmissionProposal, _MAX_RESPONSE, "invalid_bundle_plan_schema",
                   boundary="bundle_plan_boundary_violation")
    if result.plan is not None:
        _prepare(d, result.plan)
    return result


def bundle_admission_schema(descriptor):
    d = _descriptor(descriptor)
    schema = BundleAdmissionProposal.model_json_schema()
    fields = schema["$defs"]["BundleJoinPlan"]["properties"]
    fields["fact_member"]["enum"] = [d.fact.member]
    targets = [c.name for c in d.fact.descriptor.columns if c.role == "outcome"]
    if targets:
        fields["target_col"]["enum"] = targets
    fields["joins"].update(minItems=len(d.lookups), maxItems=len(d.lookups))
    step = schema["$defs"]["BundleJoinStep"]["properties"]
    step["lookup_member"]["enum"] = [l.member for l in d.lookups]
    for field in ("fact_key","lookup_key"):
        step[field]["enum"] = list(dict.fromkeys(getattr(p, field) for l in d.lookups for p in l.permitted_pairs))
    schema["$defs"]["BundleOutput"]["properties"]["column"]["enum"] = list(dict.fromkeys(
        name for l in d.lookups for name in l.eligible_attributes))
    _close_schema(schema)
    return schema


def build_bundle_admission_role_context(*, descriptor, accepted_goal, attempt_ordinal=1,
                                        previous_validation_error=None):
    d = _descriptor(descriptor)
    try:
        if type(accepted_goal) is not str or len(accepted_goal) > 4000:
            raise ValueError()
        if _LOCATOR.search(accepted_goal):
            raise ValueError()
        _metadata_text(accepted_goal, multiline=True)
        validate_output({"goal": accepted_goal}, _INSTRUCTION)
    except (ValueError, TypeError, RecursionError):
        raise BundlePlanRejected("invalid_bundle_goal") from None
    _need(type(attempt_ordinal) is int and 1 <= attempt_ordinal <= MAX_BUNDLE_PLAN_ATTEMPTS
          and ((attempt_ordinal == 1 and previous_validation_error is None) or
               (attempt_ordinal > 1 and type(previous_validation_error) is str and
                previous_validation_error in _FAILURES)), "invalid_bundle_recovery")
    # The role does not need raw hashes/capabilities/locators; the independently
    # pinned authority and receipt bind the complete reviewed descriptor.
    facts = d.model_dump(mode="json")
    del facts["source_edition_sha256"], facts["fact"]["publisher_sha256"]
    for l in facts["lookups"]:
        del l["static_evidence_sha256"], l["publisher_sha256"]
    payload = {"schema_version": "bundle-join-admission-context.v1",
               "accepted_goal": accepted_goal, "publisher_facts": facts,
               "publisher_descriptor_sha256": d.descriptor_sha256,
               "max_derived_outputs": MAX_FEATURES, "max_joined_columns": MAX_COLS,
               "attempt_ordinal": attempt_ordinal, "source_access_authorized": False,
               "official_evaluation_authorized": False}
    if previous_validation_error is not None:
        payload["previous_validation_error"] = {
            "reason": previous_validation_error, "guidance": _FAILURES[previous_validation_error]}
    return RoleContext((("system", _INSTRUCTION), ("user", canonical_json(payload))),
                       "bundle_join_planner", "BundleAdmissionProposal",
                       canonical_json(bundle_admission_schema(d)), is_recovery=attempt_ordinal > 1)


def build_bundle_relay_request(context, *, request_id, planning_authority_sha256, model, effort):
    """Encode the distinct relay scope; carries no source capability. No I/O."""
    from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
    from harness.broker.transport import wire_schema_json
    _need(type(context) is RoleContext and (context.role, context.schema_name) == (
          "bundle_join_planner", "BundleAdmissionProposal")
          and type(request_id) is str and re.fullmatch(r"[0-9a-f]{32}", request_id)
          and type(planning_authority_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", planning_authority_sha256)
          and type(model) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)
          and not model.lower().startswith("sk-") and model.lower() != "codex-default"
          and type(effort) is str and effort in CODEX_EFFORTS, "bundle_relay_evidence_invalid")
    prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
    schema = wire_schema_json(context, prompt)
    body = {"request_id": request_id, "role": context.role, "schema_name": context.schema_name,
            "requested_model": model, "requested_effort": effort, "messages": [list(m) for m in context.messages],
            "schema_json": schema, "agent_message": prompt+"\n\n<output_schema>\n"+schema+"\n</output_schema>",
            "relay_scope": "bundle_join_planning_only", "bundle_planning_authority_sha256": planning_authority_sha256}
    return {**body, "request_sha256": sha256(json_bytes(body))}


def build_bundle_relay_diagnostic(request, raw_response):
    """Wire/schema status is not identity, usage, authority, or semantic acceptance."""
    from harness.broker.dot_transport import _schema_status
    _need(type(raw_response) is str and raw_response.strip() and len(raw_response.encode()) <= _MAX_RESPONSE,
          "bundle_relay_evidence_invalid")
    status = _schema_status(raw_response, request["schema_json"])
    _need(status in {"schema_valid", "schema_invalid", "invalid_json"}, "bundle_relay_evidence_invalid")
    return {"request_sha256": request["request_sha256"], "response_sha256": sha256(raw_response.encode()),
            "bundle_planning_authority_sha256": request["bundle_planning_authority_sha256"],
            "relay_status": "raw_response_received", "relay_scope": "bundle_join_planning_only",
            "schema_status": status, "research_response_eligible": status == "schema_valid",
            "provider_verified": False, "provider_request_id": None, "actual_model": None, "input_tokens": None,
            "output_tokens": None, "cost": None, "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False}


@dataclass(frozen=True, repr=False)
class BundleAdmissionEvidence:
    _proposal_json: bytes
    _receipt_json: bytes

    @property
    def proposal(self):
        return BundleAdmissionProposal.model_validate(_llm_json.loads(self._proposal_json))

    @property
    def receipt(self):
        return _llm_json.loads(self._receipt_json)

    @property
    def role_evidence_sha256(self):
        return sha256(self._receipt_json)


def _verified_wire(*, descriptor, accepted_goal, attempt_ordinal, previous_validation_error,
                   request_json, response_json, diagnostic_json, expected_planning_authority_sha256,
                   expected_model, expected_effort):
    """Rebuild exact messages, closed schema + diagnostic; never trust a replayed prompt."""
    d = _descriptor(descriptor)
    context = build_bundle_admission_role_context(descriptor=d, accepted_goal=accepted_goal,
        attempt_ordinal=attempt_ordinal, previous_validation_error=previous_validation_error)
    try:
        if any(type(data) is not bytes or not 0 < len(data) <= limit for data, limit in (
            (request_json, 2_000_000), (response_json, 6*_MAX_RESPONSE+4096), (diagnostic_json, 16_384))):
            raise ValueError()
        req, resp, diag = map(_llm_json.loads, (request_json, response_json, diagnostic_json))
        if any(type(obj) is not dict for obj in (req, resp, diag)):
            raise ValueError()
        expected = build_bundle_relay_request(context, request_id=req["request_id"],
                    planning_authority_sha256=expected_planning_authority_sha256,
                    model=expected_model, effort=expected_effort)
        if (json_bytes(req) != json_bytes(expected) or set(resp) != {"request_id","request_sha256","raw_response"}
                or resp["request_id"] != expected["request_id"] or resp["request_sha256"] != expected["request_sha256"]):
            raise ValueError()
        raw = resp["raw_response"]
        expected_diag = build_bundle_relay_diagnostic(expected, raw)
        if json_bytes(diag) != json_bytes(expected_diag):
            raise ValueError()
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError):
        raise BundlePlanRejected("bundle_relay_evidence_invalid") from None
    # Do not allow a schema retry to launder an instruction/locator.
    try:
        try:
            obj = _llm_json.loads(raw)
        except ValueError:
            obj = {"rejected_response": raw}
        validate_output(obj, _INSTRUCTION)
        if _LOCATOR.search(canonical_json(obj)):
            raise ValueError()
    except (ValueError, TypeError, RecursionError):
        raise BundlePlanRejected("bundle_plan_boundary_violation") from None
    return d, context, expected_diag["schema_status"], raw


def verify_bundle_admission_relay(*, allow_schema_rejection=False, **wire):
    _need(type(allow_schema_rejection) is bool, "bundle_relay_evidence_invalid")
    _, _, status, _ = _verified_wire(**wire)
    _need(allow_schema_rejection or status == "schema_valid", "invalid_bundle_plan_schema")
    return status


def verify_bundle_admission_evidence(*, descriptor, accepted_goal, attempt_ordinal, previous_validation_error,
                                     request_json, response_json, diagnostic_json, expected_planning_authority_sha256,
                                     expected_model, expected_effort):
    """Reproducible research-intent evidence only. Host authenticates live pins separately."""
    d, context, status, raw = _verified_wire(descriptor=descriptor, accepted_goal=accepted_goal,
        attempt_ordinal=attempt_ordinal, previous_validation_error=previous_validation_error,
        request_json=request_json, response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256, expected_model=expected_model,
        expected_effort=expected_effort)
    _need(status == "schema_valid", "invalid_bundle_plan_schema")
    proposal = decode_bundle_admission_proposal(raw, d)
    p = proposal.model_dump(mode="json")
    prepared = _prepare(d, proposal.plan) if proposal.plan is not None else None
    receipt = {"schema_version": "bundle-admission-role-evidence.v1",
               "planning_authority_sha256": expected_planning_authority_sha256,
               "descriptor_sha256": d.descriptor_sha256, "accepted_goal_sha256": canonical_sha256(accepted_goal),
               "plan_attempt_ordinal": attempt_ordinal, "previous_validation_error": previous_validation_error,
               "request_context_sha256": canonical_sha256({"messages": context.messages, "schema": context.schema_json}),
               "request_file_sha256": sha256(request_json), "response_file_sha256": sha256(response_json),
               "diagnostic_file_sha256": sha256(diagnostic_json), "raw_response_sha256": sha256(raw.encode()),
               "proposal_sha256": canonical_sha256(p), "action": proposal.action,
               "plan_sha256": prepared.plan_sha256 if prepared else None,
               "prebody_sha256": prepared.prebody_sha256 if prepared else None,
               "derived_descriptor_sha256": prepared.derived_descriptor_sha256 if prepared else None,
               "requested_model": expected_model,"requested_effort": expected_effort,
               "provider_verified": False,"source_access_authorized": False,"official_access_authorized": False,
               "input_tokens": None,"output_tokens": None,"cost": None,"actual_model": None,"provider_request_id": None}
    return BundleAdmissionEvidence(json_bytes(p), json_bytes(receipt))
