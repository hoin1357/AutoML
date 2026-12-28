"""Pre-body combined-source planning contracts, not acquisition or score authority.

The app supplies reviewed publisher metadata and an accepted goal. The role
explicitly proposes a static outer partition or defers. The DTO validates
technical choices only; it never reads the source or selects a task, key, clock
or fallback. A later trusted host must independently bind the request, accepted
response, source identity and goal before any acquisition.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from harness import _llm_json
from harness.broker.capabilities import _column_name, reserved_identifier
from harness.broker.column_eligibility import LABEL_COLUMN
from harness.broker.context import RoleContext
from harness.broker.injection_guard import _CREDENTIAL, _LOCAL_PATH, validate_output
from harness.broker.release import canonical_json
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


class CombinedPublisherDescriptor(Contract):
    """Reviewed public data dictionary only. No source ID, body or statistics."""

    schema_version: Literal["combined-publisher-descriptor.v1"]
    table_id: Literal["input"]
    columns: list[CombinedColumnDescriptor] = Field(min_length=1, max_length=MAX_COLUMNS)
    documented_grain_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)
    documented_group_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)

    @model_validator(mode="after")
    def valid_documented_keys(self):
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
Use only the accepted goal and reviewed publisher column dictionary. Unknown meanings, types, units or keys remain unknown. No row values, samples, outcomes, class counts or scores are available.
Choose propose with one explicit plan, or defer with plan=null and a reason if the accepted goal or documented structure is insufficient. The app will not choose a default target, task, key, clock, split or fraction. Do not change the customer's goal to make the available tool work.
Only static same-observation regression, binary classification or multiclass classification are supported after admission. Choose the task by the agreed meaning, not numerical storage type or a column name. The current model tool accepts finite numeric or boolean predictors, within its declared limits; it does not supply categorical encoding, imputation, joins or temporal validation. If the requested decision requires a temporal or unsupported evaluation, defer.
Describe the decision_time and prediction_horizon of the same-observation scope. For grain_columns choose one documented observation key set and row_grain_table=null; for explicit row grain use grain_columns=[] and row_grain_table="input" only if each row legitimately represents an observation. A row counter is not a globally stable observation key. Do not invent keys.
Choose position_hash only if independent observations can be separated without a documented group boundary, with group_cols=[]. If independent group separation is required, choose group_hash and an exact documented group key set. Neither key set may include the target. An explicitly chosen group key may differ from the observation key. The app validates the chosen boundaries before proceeding.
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
    return result


def build_combined_admission_role_context(*, descriptor, accepted_goal, attempt_ordinal: int = 1,
                                          previous_validation_error: str | None = None) -> RoleContext:
    """App-authored metadata-only planning request; no IO, body or authority."""
    descriptor = _checked_descriptor(descriptor)
    goal = _checked_goal(accepted_goal)
    if (type(attempt_ordinal) is not int or not 1 <= attempt_ordinal <= MAX_COMBINED_PLAN_ATTEMPTS
            or (attempt_ordinal == 1 and previous_validation_error is not None)
            or (attempt_ordinal > 1 and (type(previous_validation_error) is not str
                                        or previous_validation_error not in _FAILURES))):
        raise CombinedPlanRejected("invalid_combined_recovery")
    payload = {
        "schema_version": "combined-source-admission-context.v1",
        "accepted_goal": goal,
        "publisher_descriptor": descriptor.model_dump(mode="json"),
        "capabilities": {
            "tasks": ["regression", "binary", "multiclass"],
            "outer_strategies": ["position_hash", "group_hash"],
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
    if previous_validation_error is not None:
        # Only app-owned, known technical feedback may be relayed.
        payload["previous_validation_error"] = {
            "reason": previous_validation_error, "guidance": _FAILURES[previous_validation_error],
            "approved_scope_unchanged": True,
        }
    return RoleContext(
        (("system", _COMBINED_INSTRUCTION), ("user", canonical_json(payload))),
        "split_designer", "CombinedSourceAdmissionProposal",
        canonical_json(combined_source_admission_schema(descriptor)), is_recovery=attempt_ordinal > 1,
    )
