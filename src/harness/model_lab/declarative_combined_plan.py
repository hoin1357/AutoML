"""Pre-body combined-source planning contracts, not acquisition or score authority.

The app supplies reviewed publisher metadata and an accepted goal. The role
explicitly proposes a static outer partition or defers. The DTO validates
technical choices only; it never reads the source or selects a task, key, clock
or fallback. A later trusted host must independently bind the request, accepted
response, source identity and goal before any acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from . import static_feature_profile as feature_profile
from harness.broker.capabilities import _column_name, reserved_identifier
from harness.broker.column_eligibility import LABEL_COLUMN
from harness.broker.context import RoleContext
from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
from harness.broker.dot_transport import _schema_status
from harness.broker.injection_guard import _CREDENTIAL, _LOCAL_PATH, validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import Contract, canonical_sha256

from .declarative_limits import (
    LEGACY_MAX_DATA_BYTES, LEGACY_MAX_ROWS, MAX_COLUMNS, MAX_DATA_BYTES,
    MAX_EXPANDED_CELLS, MAX_FEATURES, MAX_ROWS,
)


_MAX_RESPONSE_BYTES = 64 * 1024
_MAX_FRACTION_PART = 1_000_000
_MAX_SEED = 2**32 - 1
MAX_COMBINED_PLAN_ATTEMPTS = 3
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|file:|www\.)")
_DataType = Literal["number", "integer", "boolean", "categorical", "text", "date", "timestamp", "unknown"]
_ColumnRole = Literal["input", "outcome", "key", "group", "clock", "metadata", "unknown"]
_Task = Literal["regression", "binary", "multiclass"]
_Strategy = Literal["position_hash", "group_hash"]

_FAILURES = {
    "invalid_combined_plan_schema": "Return one proposal matching the advertised fields and types, or defer.",
    "combined_unknown_target": "Choose a target from the declared columns within the accepted goal, or defer.",
    "combined_undocumented_grain": "Use an exact documented observation key set or explicit single-table row grain, or defer.",
    "combined_undocumented_group": "Use an exact documented grouping key set with group_hash, or defer.",
    "combined_position_independence_unverified": (
        "Position hashing requires a documented observation description and evidence of independent observations "
        "in this scope. Consider a documented group boundary only if supported, or defer."
    ),
    # These are expressibility limits of the existing inner engine, not a
    # new decision rule or evidence of dataset semantics. Only appear on a
    # retry after the exact role choice was verified and rejected pre-body.
    "combined_scope_group_identity_conflict": (
        "The current inner engine binds physical observation identity and grouping separately; the same physical "
        "column cannot be both. Choose distinct documented expressible constraints (or explicit row grain where "
        "the reviewed observation meaning supports it), or defer. Do not substitute a key automatically."
    ),
    "combined_scope_composite_grain_unsupported": (
        "The current inner engine supports at most one physical observation identity column or explicitly "
        "documented row grain. Do not truncate a required composite key. Choose another documented expressible "
        "grain only if consistent with the accepted scope, or defer."
    ),
    "combined_scope_composite_group_unsupported": (
        "The current inner engine supports at most one physical grouping column. Do not discard part of a "
        "required composite grouping key. Choose another documented expressible split only if supported by "
        "the accepted scope and independence evidence, or defer."
    ),
}


class CombinedPlanRejected(ValueError):
    """A bounded technical category, never a raw input/validation exception."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _metadata_text(value: str, *, multiline: bool = False) -> str:
    if (not isinstance(value, str) or not value.strip()
            or any(ord(char) < 32 and not (multiline and char in "\n\t") for char in value)
            or _URL.search(value) or _LOCAL_PATH.search(value.casefold()) or _CREDENTIAL.search(value)):
        raise ValueError("Expected bounded semantic text, not a locator or credential.")
    return value


def _physical_name(name: str) -> str:
    # A publisher may call an actual column target or label; this does not
    # expose a label value. Apply the usual column-name guard to all others.
    if _metadata_text(name) != name or _column_name(name) != name or reserved_identifier(LABEL_COLUMN.sub("_", name)):
        raise ValueError("Expected an admissible declared physical column name.")
    return name


class CombinedColumnDescriptor(Contract):
    name: str = Field(min_length=1, max_length=128)
    data_type: _DataType
    role: _ColumnRole
    unit: str | None = Field(max_length=128)

    @field_validator("name")
    @classmethod
    def valid_name(cls, value):
        return _physical_name(value)

    @field_validator("unit")
    @classmethod
    def valid_unit(cls, value):
        return None if value is None else _metadata_text(value)


class CombinedIndependenceBasis(Contract):
    """Host-reviewed documentary fact, not inferred independence from rows."""

    kind: Literal["unknown", "separate_observations_documented", "group_dependence_documented"]
    description: str | None = Field(max_length=1000)

    @model_validator(mode="after")
    def valid_basis(self):
        if self.kind != "unknown" and self.description is None:
            raise ValueError("A documented independence basis requires its reviewed description.")
        if self.description is not None:
            _metadata_text(self.description, multiline=True)
        return self


class CombinedPublisherDescriptor(Contract):
    """Reviewed public data dictionary only. No source ID, body or statistics."""

    # The earlier combined foundation was never an active acquisition route.
    # Require the new documentary evidence explicitly; do not promote a v1
    # descriptor or invent a basis while loading old metadata.
    schema_version: Literal["combined-publisher-descriptor.v2"]
    table_id: Literal["input"]
    columns: list[CombinedColumnDescriptor] = Field(min_length=1, max_length=MAX_COLUMNS)
    documented_grain_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)
    documented_group_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)
    observation_description: str | None = Field(max_length=1000)
    documented_independence_basis: CombinedIndependenceBasis

    @model_validator(mode="after")
    def valid_documented_keys(self):
        if self.observation_description is not None:
            _metadata_text(self.observation_description, multiline=True)
        by_name = {column.name: column for column in self.columns}
        if len(by_name) != len(self.columns):
            raise ValueError("Duplicate descriptor columns.")
        for candidates in (self.documented_grain_keys, self.documented_group_keys):
            seen = set()
            for key in candidates:
                members = frozenset(key)
                if (not key or len(key) > MAX_COLUMNS or len(members) != len(key) or members in seen
                        or not members <= by_name.keys()
                        or any(by_name[name].role == "outcome" for name in key)):
                    raise ValueError("Documented keys must name distinct declared non-outcome columns.")
                seen.add(members)
        return self

    @property
    def descriptor_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))

    @property
    def position_independence_documented(self) -> bool:
        return (self.observation_description is not None
                and self.documented_independence_basis.kind == "separate_observations_documented")


class CombinedOuterSplitPlan(Contract):
    schema_version: Literal["combined-outer-split-plan.v1"]
    task: _Task
    target_col: str = Field(min_length=1, max_length=128)
    grain_columns: list[str] = Field(max_length=MAX_COLUMNS)
    row_grain_table: Literal["input"] | None
    strategy: _Strategy
    group_cols: list[str] = Field(max_length=MAX_COLUMNS)
    fraction_numerator: int = Field(ge=1, le=_MAX_FRACTION_PART)
    fraction_denominator: int = Field(ge=1, le=_MAX_FRACTION_PART)
    seed: int = Field(ge=0, le=_MAX_SEED)
    decision_time: str = Field(min_length=1, max_length=500, description="Describe the same-observation static decision point.")
    prediction_horizon: str = Field(min_length=1, max_length=500, description="Describe only the static same-observation scope.")
    rationale: str = Field(min_length=1, max_length=1500)

    @model_validator(mode="after")
    def valid_choices(self):
        _physical_name(self.target_col)
        for names in (self.grain_columns, self.group_cols):
            if len(set(names)) != len(names) or self.target_col in names:
                raise ValueError("Structural keys cannot contain the target or repeated column names.")
            for name in names:
                _physical_name(name)
        if bool(self.grain_columns) == (self.row_grain_table is not None):
            raise ValueError("Select exactly one physical observation key set or explicit row grain.")
        if (self.strategy == "group_hash") != bool(self.group_cols):
            raise ValueError("group_hash requires an explicit group key; position_hash requires an empty group list.")
        # Integer arithmetic preserves the exact role-selected rational value.
        n, d = self.fraction_numerator, self.fraction_denominator
        if 10 * n < d or 5 * n > 2 * d:
            raise ValueError("The outer final fraction must be between 1/10 and 2/5 inclusive.")
        for text in (self.decision_time, self.prediction_horizon, self.rationale):
            _metadata_text(text, multiline=True)
        return self

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class CombinedSourceAdmissionProposal(Contract):
    action: Literal["propose", "defer"]
    plan: CombinedOuterSplitPlan | None
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def valid_action(self):
        if (self.action == "propose") != (self.plan is not None):
            raise ValueError("Propose requires an explicit complete plan; defer requires null.")
        _metadata_text(self.reason, multiline=True)
        return self


_COMBINED_INSTRUCTION = """You are the app's combined-source admission planning role before the source body is retrieved.
Use only the accepted goal, reviewed publisher column dictionary, and reviewed descriptions of the observation and independence evidence. Unknown meanings, types, units, keys or independence remain unknown; do not infer them from field names or a unique row number. No row values, samples, outcomes, class counts or scores are available.
Choose propose with one explicit plan, or defer with plan=null and a reason if the accepted goal or documented structure is insufficient. The app will not choose a default target, task, key, clock, split or fraction. Do not change the customer's goal to make the available tool work.
Only static same-observation regression, binary classification or multiclass classification are supported after admission. Choose the task by the agreed meaning, not numerical storage type or a column name. The current model tool accepts finite numeric or boolean predictors, within its declared limits; it does not supply categorical encoding, imputation, joins or temporal validation. If the requested decision requires a temporal or unsupported evaluation, defer.
Describe the decision_time and prediction_horizon of the same-observation scope. For grain_columns choose one documented observation key set and row_grain_table=null; for explicit row grain use grain_columns=[] and row_grain_table="input" only if each row legitimately represents an observation. A row counter is not a globally stable observation key. Do not invent keys.
Position hashing assigns records to partitions mechanically; it is not evidence of a globally stable identity or statistical independence. Choose position_hash with group_cols=[] only when a documented observation description and a separate-observations documentary basis support the accepted scope. Repeated observations of a shared unit cannot be treated as independent merely because each has a unique row number. For documented group dependence, or when row independence is unknown, choose group_hash only if the documented group boundary supports the accepted scope; otherwise defer. Name one exact documented group key set. Neither key set may include the target. An explicitly chosen group key may differ from the observation key. The app validates the chosen boundaries before proceeding.
Choose an explicit integer fraction_numerator and fraction_denominator with 1/10 <= numerator/denominator <= 2/5, and an explicit unsigned 32-bit integer seed. These are outer partition choices, not the subsequent Search/Confirmation folds or a score. A proposal is a research intent only; the host checks it before any source acquisition. Return only the closed response."""


def _checked_descriptor(descriptor) -> CombinedPublisherDescriptor:
    try:
        raw = descriptor.model_dump(mode="json") if type(descriptor) is CombinedPublisherDescriptor else descriptor
        if type(raw) is not dict:
            raise ValueError("Expected descriptor metadata.")
        result = CombinedPublisherDescriptor.model_validate(raw)
        # Treat publisher text as evidence only. Also reject instruction-shaped
        # metadata and protected identifiers before a role request can be built.
        validate_output(result.model_dump(mode="json"), _COMBINED_INSTRUCTION)
        return result
    except (ValueError, TypeError, KeyError):
        raise CombinedPlanRejected("invalid_combined_descriptor") from None


def _checked_goal(accepted_goal) -> str:
    try:
        if type(accepted_goal) is not str or len(accepted_goal) > 4000:
            raise ValueError("Invalid accepted goal.")
        return _metadata_text(accepted_goal, multiline=True)
    except (ValueError, TypeError):
        raise CombinedPlanRejected("invalid_combined_goal") from None


def _close_schema(node):
    if isinstance(node, dict):
        node.pop("default", None)
        if node.get("type") == "object":
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        for value in node.values():
            _close_schema(value)
    elif isinstance(node, list):
        for value in node:
            _close_schema(value)


def combined_source_admission_schema(descriptor) -> dict:
    """Advertise exact physical column names and supported choices only."""
    descriptor = _checked_descriptor(descriptor)
    schema = CombinedSourceAdmissionProposal.model_json_schema()
    plan = schema["$defs"]["CombinedOuterSplitPlan"]["properties"]
    plan["target_col"]["enum"] = [column.name for column in descriptor.columns]
    for field, candidates in (("grain_columns", descriptor.documented_grain_keys),
                              ("group_cols", descriptor.documented_group_keys)):
        names = list(dict.fromkeys(name for key in candidates for name in key))
        if names:
            plan[field]["items"]["enum"] = names
        else:
            plan[field]["maxItems"] = 0
    _close_schema(schema)
    return schema


def decode_combined_source_admission_proposal(raw, descriptor) -> CombinedSourceAdmissionProposal:
    """Decode the unchanged response. All malformed choices are fail-closed."""
    descriptor = _checked_descriptor(descriptor)
    try:
        if isinstance(raw, (str, bytes)):
            size = len(raw if isinstance(raw, bytes) else raw.encode("utf-8"))
            if not 0 < size <= _MAX_RESPONSE_BYTES:
                raise ValueError("Invalid response size.")
            raw = _llm_json.loads(raw)
        if type(raw) is not dict:
            raise ValueError("Expected a closed response.")
        encoded = canonical_json(raw)
        if len(encoded.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Invalid response size.")
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise CombinedPlanRejected("invalid_combined_plan_schema") from None
    try:
        validate_output(raw, _COMBINED_INSTRUCTION)
        # A network/file locator is not a permissible research choice even
        # when it appears inside a malformed field rather than approved text.
        if _URL.search(encoded):
            raise ValueError("URL in planning response.")
    except ValueError:
        # This is not eligible for a format retry.
        raise CombinedPlanRejected("combined_plan_boundary_violation") from None
    try:
        result = CombinedSourceAdmissionProposal.model_validate(raw)
    except (ValueError, TypeError, KeyError):
        raise CombinedPlanRejected("invalid_combined_plan_schema") from None
    plan = result.plan
    if plan is None:
        return result
    if plan.target_col not in {column.name for column in descriptor.columns}:
        raise CombinedPlanRejected("combined_unknown_target")
    if plan.grain_columns and frozenset(plan.grain_columns) not in {
            frozenset(key) for key in descriptor.documented_grain_keys}:
        raise CombinedPlanRejected("combined_undocumented_grain")
    if plan.group_cols and frozenset(plan.group_cols) not in {
            frozenset(key) for key in descriptor.documented_group_keys}:
        raise CombinedPlanRejected("combined_undocumented_group")
    if plan.strategy == "position_hash" and not descriptor.position_independence_documented:
        raise CombinedPlanRejected("combined_position_independence_unverified")
    return result


def build_combined_admission_role_context(*, descriptor, accepted_goal, attempt_ordinal: int = 1,
                                          previous_validation_error: str | None = None, feature_transform_version=None) -> RoleContext:
    """App-authored metadata-only planning request; no IO, body or authority."""
    descriptor = _checked_descriptor(descriptor)
    goal = _checked_goal(accepted_goal)
    if (type(attempt_ordinal) is not int or not 1 <= attempt_ordinal <= MAX_COMBINED_PLAN_ATTEMPTS
            or (attempt_ordinal == 1 and previous_validation_error is not None)
            or (attempt_ordinal > 1 and (type(previous_validation_error) is not str
                                        or previous_validation_error not in _FAILURES))):
        raise CombinedPlanRejected("invalid_combined_recovery")
    payload = {
        "schema_version": "combined-source-admission-context.v2",
        "accepted_goal": goal,
        "publisher_descriptor": descriptor.model_dump(mode="json"),
        "capabilities": {
            "tasks": ["regression", "binary", "multiclass"],
            "outer_strategies": ["position_hash", "group_hash"],
            "position_independence_documented": descriptor.position_independence_documented,
            "outer_final_fraction": {"min_numerator": 1, "min_denominator": 10,
                                     "max_numerator": 2, "max_denominator": 5,
                                     "max_fraction_part": _MAX_FRACTION_PART},
            "seed_range": [0, _MAX_SEED],
            "static_same_observation_only": True,
            "temporal_validation_supported": False,
            "model_inputs": "finite numeric or boolean",
            "limits": {"max_rows": MAX_ROWS, "max_data_bytes": MAX_DATA_BYTES, "max_columns": MAX_COLUMNS,
                       "max_features": MAX_FEATURES, "legacy_max_rows": LEGACY_MAX_ROWS,
                       "legacy_max_data_bytes": LEGACY_MAX_DATA_BYTES, "max_expanded_cells": MAX_EXPANDED_CELLS},
            "source_access_authorized": False,
            "official_evaluation_authorized": False,
        },
        "plan_attempt_ordinal": attempt_ordinal,
        "max_plan_attempts": MAX_COMBINED_PLAN_ATTEMPTS,
    }
    instruction = _COMBINED_INSTRUCTION
    if feature_profile.checked_version(feature_transform_version) is not None:
        payload["schema_version"] = "combined-source-admission-context.static-feature-transform.v1"
        payload["capabilities"].update(feature_transform_version=feature_transform_version,
                                       model_inputs=feature_profile.INPUTS)
        instruction = instruction.replace(
            "The current model tool accepts finite numeric or boolean predictors, within its declared limits; it does not supply categorical encoding, imputation, joins or temporal validation.",
            feature_profile.NOTE.strip())
    if previous_validation_error is not None:
        # Only app-owned, known technical feedback may be relayed.
        payload["previous_validation_error"] = {
            "reason": previous_validation_error, "guidance": _FAILURES[previous_validation_error],
            "approved_scope_unchanged": True,
        }
    return RoleContext(
        (("system", instruction), ("user", canonical_json(payload))),
        "split_designer", "CombinedSourceAdmissionProposal",
        canonical_json(combined_source_admission_schema(descriptor)), is_recovery=attempt_ordinal > 1,
    )


@dataclass(frozen=True, repr=False)
class CombinedAdmissionEvidence:
    """Immutable, app-verified relay evidence, not provider/score authorization.

    Accessors yield fresh decoded copies. The host must verify the actual
    committed request/response/diagnostic against its private planning
    authority; possession or construction of this type alone proves nothing.
    """

    _proposal_json: bytes
    _receipt_json: bytes

    @property
    def proposal(self) -> CombinedSourceAdmissionProposal:
        return CombinedSourceAdmissionProposal.model_validate(_llm_json.loads(self._proposal_json))

    @property
    def receipt(self) -> dict:
        return _llm_json.loads(self._receipt_json)

    @property
    def role_evidence_sha256(self) -> str:
        return sha256(self._receipt_json)


def _checked_relay(*, descriptor, accepted_goal, attempt_ordinal, previous_validation_error,
                   request_json, response_json, diagnostic_json, expected_planning_authority_sha256,
                   expected_model, expected_effort, allow_schema_rejection, feature_transform_version=None):
    """Reconstruct the exact app-authored role wire, never trust replayed prompts."""
    descriptor = _checked_descriptor(descriptor)
    goal = _checked_goal(accepted_goal)
    context = build_combined_admission_role_context(descriptor=descriptor, accepted_goal=goal,
        attempt_ordinal=attempt_ordinal, previous_validation_error=previous_validation_error,
        **feature_profile.feature_kwargs(feature_transform_version))
    try:
        if (type(expected_planning_authority_sha256) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", expected_planning_authority_sha256)
                or type(expected_model) is not str or expected_model.lower().startswith("sk-")
                or expected_model == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", expected_model)
                or type(expected_effort) is not str or expected_effort not in CODEX_EFFORTS
                or type(allow_schema_rejection) is not bool
                or any(type(raw) is not bytes or not 0 < len(raw) <= limit for raw, limit in (
                    (request_json, 2_000_000), (response_json, 6 * _MAX_RESPONSE_BYTES + 4096),
                    (diagnostic_json, 16_384)))):
            raise ValueError("Invalid relay bounds.")
        request, response, diagnostic = map(_llm_json.loads, (request_json, response_json, diagnostic_json))
        if any(type(doc) is not dict for doc in (request, response, diagnostic)):
            raise ValueError("Malformed relay evidence.")
        request_id = request.get("request_id")
        if type(request_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", request_id):
            raise ValueError("Invalid exact request identity.")
        prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
        wire = wire_schema_json(context, prompt)
        expected_body = {
            "request_id": request_id, "role": context.role, "schema_name": context.schema_name,
            "requested_model": expected_model, "requested_effort": expected_effort,
            "messages": [list(message) for message in context.messages], "schema_json": wire,
            "agent_message": prompt + "\n\n<output_schema>\n" + wire + "\n</output_schema>",
            "relay_scope": "combined_source_planning_only",
            "combined_planning_authority_sha256": expected_planning_authority_sha256,
        }
        request_hash = sha256(json_bytes(expected_body))
        if (json_bytes(request) != json_bytes({**expected_body, "request_sha256": request_hash})
                or set(response) != {"request_id", "request_sha256", "raw_response"}
                or response["request_id"] != request_id or response["request_sha256"] != request_hash
                or type(response["raw_response"]) is not str):
            raise ValueError("Recorded request/response does not match the app-authored role.")
        raw = response["raw_response"]
        if not raw.strip() or len(raw.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Invalid response size.")
        status = _schema_status(raw, wire)
        if status not in {"schema_valid", "schema_invalid", "invalid_json"}:
            raise ValueError("Could not verify the settled wire schema result.")
        expected_diagnostic = {
            "request_sha256": request_hash, "response_sha256": sha256(raw.encode("utf-8")),
            "combined_planning_authority_sha256": expected_planning_authority_sha256,
            "relay_status": "raw_response_received", "relay_scope": "combined_source_planning_only",
            "schema_status": status, "research_response_eligible": status == "schema_valid",
            "provider_verified": False, "provider_request_id": None, "actual_model": None,
            "input_tokens": None, "output_tokens": None, "cost": None,
            "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False,
        }
        # Canonical bytes (not Python's bool/int equality) check every diagnostic
        # field. Unknown provider usage remains null and authority stays false.
        if json_bytes(diagnostic) != json_bytes(expected_diagnostic):
            raise ValueError("Recorded diagnostic does not match the exact settled response.")
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise CombinedPlanRejected("combined_relay_evidence_invalid") from None

    # A schema-invalid answer may be recoverable, but an instruction/locator
    # violation may not. Never echo or expose the invalid text to a later role.
    try:
        try:
            content = _llm_json.loads(raw)
        except ValueError:
            content = {"rejected_response": raw}
        validate_output(content, context.messages[0][1])
        if _URL.search(canonical_json(content)):
            raise ValueError("Unexpected network locator.")
    except (ValueError, TypeError, RecursionError):
        raise CombinedPlanRejected("combined_plan_boundary_violation") from None
    if status != "schema_valid" and not allow_schema_rejection:
        raise CombinedPlanRejected("invalid_combined_plan_schema")
    return descriptor, goal, context, status, raw


def verify_combined_admission_relay(*, descriptor, accepted_goal, attempt_ordinal,
                                    previous_validation_error, request_json: bytes, response_json: bytes,
                                    diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                    expected_model: str, expected_effort: str, allow_schema_rejection: bool = False,
                                    feature_transform_version=None) -> str:
    """Verify settled relay files and return only a bounded schema status."""
    _, _, _, status, _ = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort,
        allow_schema_rejection=allow_schema_rejection,
        **feature_profile.feature_kwargs(feature_transform_version),
    )
    return status


def verify_combined_admission_evidence(*, descriptor, accepted_goal, attempt_ordinal,
                                       previous_validation_error, request_json: bytes, response_json: bytes,
                                       diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                       expected_model: str, expected_effort: str, feature_transform_version=None) -> CombinedAdmissionEvidence:
    """Bind a schema-valid role choice to exact context, attempt and relay bytes.

    The caller authenticates the source, approval scope, private planning
    authority and relay itself independently. This is a pure verification of
    commitments, not evidence of provider identity or permission to retrieve.
    """
    descriptor, goal, context, _, raw = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort,
        allow_schema_rejection=False, **feature_profile.feature_kwargs(feature_transform_version),
    )
    result = decode_combined_source_admission_proposal(raw, descriptor)
    proposal = result.model_dump(mode="json")
    receipt = {
        "schema_version": "combined-admission-role-evidence.v1",
        "planning_authority_sha256": expected_planning_authority_sha256,
        "descriptor_sha256": descriptor.descriptor_sha256,
        "accepted_goal_sha256": canonical_sha256(goal),
        "plan_attempt_ordinal": attempt_ordinal, "previous_validation_error": previous_validation_error,
        "request_context_sha256": canonical_sha256({"messages": context.messages, "schema": context.schema_json}),
        "request_file_sha256": sha256(request_json), "response_file_sha256": sha256(response_json),
        "diagnostic_file_sha256": sha256(diagnostic_json), "raw_response_sha256": sha256(raw.encode("utf-8")),
        "proposal_sha256": canonical_sha256(proposal), "action": result.action,
        "plan_sha256": result.plan.plan_sha256 if result.plan is not None else None,
        "requested_model": expected_model, "requested_effort": expected_effort,
        "provider_verified": False, "source_access_authorized": False, "official_access_authorized": False,
        "input_tokens": None, "output_tokens": None, "cost": None, "actual_model": None, "provider_request_id": None,
    }
    return CombinedAdmissionEvidence(json_bytes(proposal), json_bytes(receipt))
