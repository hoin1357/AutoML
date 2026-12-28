"""Inactive publisher-separated chronological regression planning contracts.

Only reviewed public schema, calendar coverage and timing facts enter this
role. No source body is read. The LLM explicitly proposes a prospective
plan or defers; these contracts do not admit sources or authorize scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.capabilities import _column_name, reserved_identifier
from harness.broker.column_eligibility import LABEL_COLUMN
from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
from harness.broker.context import RoleContext
from harness.broker.dot_transport import _schema_status
from harness.broker.injection_guard import _CREDENTIAL, _LOCAL_PATH, validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import Contract, canonical_sha256

from .declarative_limits import (
    LEGACY_MAX_DATA_BYTES, LEGACY_MAX_ROWS, MAX_COLUMNS, MAX_DATA_BYTES,
    MAX_EXPANDED_CELLS, MAX_FEATURES, MAX_ROWS,
)


MAX_TEMPORAL_PLAN_ATTEMPTS = 3
_MAX_RESPONSE_BYTES = 64 * 1024
_MAX_FOLDS = 5
_MAX_EMBARGO_DAYS = 36_600
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|file:|www\.)")
_ClockFormat = Literal["iso-day", "rfc3339-utc"]
_DataType = Literal["number", "integer", "boolean", "categorical", "text", "date", "timestamp", "unknown"]
_ColumnRole = Literal["input", "outcome", "key", "clock", "metadata", "unknown"]
_NUMERIC_FEATURE = frozenset({"number", "integer", "boolean"})
_NUMERIC_TARGET = frozenset({"number", "integer"})

_FAILURES = {
    "invalid_temporal_plan_schema": "Return one complete plan matching the supplied schema, or defer.",
    "temporal_undocumented_clock": "Name an exact documented origin and target settlement/publication clock set in the declared format, or defer.",
    "temporal_undocumented_feature": "Select only documented fixed ex-ante numeric predictors with their exact physical availability clocks, or defer.",
    "temporal_undocumented_grain": "Choose a documented observation key set or documented explicit row grain, or defer.",
    "temporal_coverage_unavailable": "A documented chronological development and separate final coverage is required. If unavailable, defer.",
    "temporal_window_outside_coverage": "Use covered development windows and the entire separately documented final interval, or defer.",
}


class TemporalPlanRejected(ValueError):
    """Bounded technical category, never source values or exception text."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def parse_temporal_clock(value: str, clock_format: str) -> date | datetime:
    """Strict declared time representation, with no coercion/timezone guessing.

    iso-day denotes a calendar-day decision boundary, compared as dates.
    rfc3339-utc is the deliberately bounded seconds-precision Z subset.
    """
    if type(value) is not str:
        raise ValueError("Clock value must be exact declared text.")
    if clock_format == "iso-day" and _DAY.fullmatch(value):
        return date.fromisoformat(value)
    if clock_format == "rfc3339-utc" and _UTC.fullmatch(value):
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    raise ValueError("Clock must match the declared calendar DAY or seconds-precision RFC3339 UTC Z format.")


def _metadata_text(value: str, *, multiline: bool = False) -> str:
    if (not isinstance(value, str) or not value.strip()
            or any(ord(char) < 32 and not (multiline and char in "\n\t") for char in value)
            or _URL.search(value) or _LOCAL_PATH.search(value.casefold()) or _CREDENTIAL.search(value)):
        raise ValueError("Expected bounded semantic metadata, not a path or credential.")
    return value


def _physical_name(name: str) -> str:
    # An actual published column can be called target or label. Its *name*
    # is safe schema metadata; this exception supplies no outcome values.
    if _metadata_text(name) != name or _column_name(name) != name or reserved_identifier(LABEL_COLUMN.sub("_", name)):
        raise ValueError("Expected an admissible declared physical column name.")
    return name


class TemporalColumnDescriptor(Contract):
    name: str = Field(min_length=1, max_length=128)
    data_type: _DataType
    role: _ColumnRole
    unit: str | None = Field(max_length=128)

    @field_validator("name")
    @classmethod
    def name_valid(cls, name):
        return _physical_name(name)

    @field_validator("unit")
    @classmethod
    def unit_valid(cls, unit):
        return None if unit is None else _metadata_text(unit)


class TemporalOriginCoverage(Contract):
    """Publisher-documented half-open coverage, never inferred row extents."""

    start: str = Field(min_length=1, max_length=20)
    end: str = Field(min_length=1, max_length=20)


class TemporalOriginEvidence(Contract):
    origin_col: str
    description: str = Field(min_length=1, max_length=1000)


class TemporalTargetClockEvidence(Contract):
    target_col: str
    target_on_col: str
    label_available_on_col: str
    description: str = Field(min_length=1, max_length=1000)


class TemporalFeatureAvailability(Contract):
    feature_col: str
    available_on_col: str
    description: str = Field(min_length=1, max_length=1000)


class TemporalRowGrainEvidence(Contract):
    kind: Literal["unknown", "one_observation_per_origin", "separate_observation_rows_documented"]
    description: str | None = Field(max_length=1000)

    @model_validator(mode="after")
    def valid_basis(self):
        if self.kind != "unknown" and self.description is None:
            raise ValueError("Documented row grain requires a reviewed observation description.")
        if self.description is not None:
            _metadata_text(self.description, multiline=True)
        return self


class TemporalPublisherDescriptor(Contract):
    """Reviewed common DEV/final dictionary and public documentary facts only."""

    schema_version: Literal["temporal-publisher-descriptor.v1"]
    table_id: Literal["input"]
    columns: list[TemporalColumnDescriptor] = Field(min_length=1, max_length=MAX_COLUMNS)
    clock_format: _ClockFormat | None
    development_origin_coverage: TemporalOriginCoverage | None
    final_origin_coverage: TemporalOriginCoverage | None
    documented_origin_clocks: list[TemporalOriginEvidence] = Field(max_length=MAX_COLUMNS)
    documented_target_clocks: list[TemporalTargetClockEvidence] = Field(max_length=MAX_COLUMNS)
    documented_feature_availability: list[TemporalFeatureAvailability] = Field(max_length=MAX_COLUMNS)
    documented_grain_keys: list[list[str]] = Field(max_length=MAX_COLUMNS)
    observation_description: str | None = Field(max_length=1000)
    documented_row_grain: TemporalRowGrainEvidence

    @model_validator(mode="after")
    def valid_documentary_facts(self):
        by_name = {column.name: column for column in self.columns}
        if len(by_name) != len(self.columns):
            raise ValueError("Duplicate descriptor columns.")
        if self.observation_description is not None:
            _metadata_text(self.observation_description, multiline=True)
        for coverage in (self.development_origin_coverage, self.final_origin_coverage):
            if coverage is not None:
                if self.clock_format is None or not (
                        parse_temporal_clock(coverage.start, self.clock_format)
                        < parse_temporal_clock(coverage.end, self.clock_format)):
                    raise ValueError("Documented coverage requires ordered exact clock boundaries.")
        for entries, fields in (
            (self.documented_origin_clocks, ("origin_col",)),
            (self.documented_target_clocks, ("target_col", "target_on_col", "label_available_on_col")),
            (self.documented_feature_availability, ("feature_col", "available_on_col")),
        ):
            seen = set()
            for entry in entries:
                identity = tuple(getattr(entry, name) for name in fields)
                if identity in seen or not set(identity) <= by_name.keys():
                    raise ValueError("Documented clocks must refer to distinct reviewed column mappings.")
                seen.add(identity)
                _metadata_text(entry.description, multiline=True)
        grains = set()
        for key in self.documented_grain_keys:
            members = frozenset(key)
            if (not key or len(key) > MAX_COLUMNS or len(members) != len(key)
                    or members in grains or not members <= by_name.keys()
                    or any(by_name[name].role == "outcome" for name in key)):
                raise ValueError("Documented grain must use distinct declared non-outcome columns.")
            grains.add(members)
        return self

    @property
    def descriptor_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class TemporalSearchWindow(Contract):
    fold_id: str
    train_cutoff: str = Field(min_length=1, max_length=20)
    validation_start: str = Field(min_length=1, max_length=20)
    validation_end: str = Field(min_length=1, max_length=20)


class TemporalFinalSplitPlan(Contract):
    schema_version: Literal["temporal-separated-final-plan.v1"]
    task: Literal["regression"]
    target_col: str
    feature_cols: list[str] = Field(min_length=1, max_length=MAX_FEATURES)
    grain_columns: list[str] = Field(max_length=MAX_COLUMNS)
    row_grain_table: Literal["input"] | None
    origin_col: str
    target_on_col: str
    label_available_on_col: str
    clock_format: _ClockFormat
    feature_available_on: dict[str, str]
    search_windows: list[TemporalSearchWindow] = Field(min_length=2, max_length=_MAX_FOLDS)
    confirmation_start: str = Field(min_length=1, max_length=20)
    confirmation_end: str = Field(min_length=1, max_length=20)
    freeze_cutoff: str = Field(min_length=1, max_length=20)
    embargo_days: int = Field(ge=0, le=_MAX_EMBARGO_DAYS)
    final_start: str = Field(min_length=1, max_length=20)
    final_end: str = Field(min_length=1, max_length=20)
    evaluation_cutoff: str = Field(min_length=1, max_length=20)
    decision_time: str = Field(min_length=1, max_length=500)
    prediction_horizon: str = Field(min_length=1, max_length=500)
    rationale: str = Field(min_length=1, max_length=1500)

    @model_validator(mode="after")
    def valid_plan(self):
        names = {self.target_col, self.origin_col, self.target_on_col, self.label_available_on_col,
                 *self.feature_cols, *self.grain_columns, *self.feature_available_on.values()}
        for name in names:
            _physical_name(name)
        predictors, grains = set(self.feature_cols), set(self.grain_columns)
        clocks = {self.origin_col, self.target_on_col, self.label_available_on_col,
                  *self.feature_available_on.values()}
        if (len(predictors) != len(self.feature_cols) or len(grains) != len(self.grain_columns)
                or predictors & (clocks | grains | {self.target_col})
                or self.target_col in clocks | grains
                or self.target_on_col in grains - {self.origin_col}
                or self.label_available_on_col in grains - {self.origin_col}
                or set(self.feature_available_on) != predictors
                or (set(self.feature_available_on.values()) &
                    {self.target_on_col, self.label_available_on_col}) - {self.origin_col}):
            raise ValueError("Target, predictors, observation keys and availability clocks must be explicitly separated.")
        if bool(self.grain_columns) == (self.row_grain_table is not None):
            raise ValueError("Choose exactly one documented observation key set or explicit row grain.")
        def clock(value):
            return parse_temporal_clock(value, self.clock_format)
        freeze, conf_start, conf_end, final_start, final_end, cutoff = map(clock, (
            self.freeze_cutoff, self.confirmation_start, self.confirmation_end,
            self.final_start, self.final_end, self.evaluation_cutoff))
        if not freeze <= conf_start < conf_end <= final_start < final_end <= cutoff:
            raise ValueError("Explicit freeze, Confirmation, Final and evaluation cutoff must be chronological.")
        # Reject underflow rather than guessing a substitute embargo.
        try:
            freeze - timedelta(days=self.embargo_days)
            previous_cutoff, previous_end = None, None
            for i, window in enumerate(self.search_windows, 1):
                train, start, end = map(clock, (window.train_cutoff, window.validation_start, window.validation_end))
                if (window.fold_id != f"fold-{i}" or not train <= start < end <= freeze
                        or previous_cutoff is not None and train <= previous_cutoff
                        or previous_end is not None and start < previous_end):
                    raise ValueError("Choose sequential distinct expanding fold IDs with disjoint validation intervals before freeze.")
                train - timedelta(days=self.embargo_days)
                previous_cutoff, previous_end = train, end
        except OverflowError:
            raise ValueError("Explicit cutoff/embargo is outside the declared calendar.") from None
        for text in (self.decision_time, self.prediction_horizon, self.rationale):
            _metadata_text(text, multiline=True)
        return self

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class TemporalFinalPlanProposal(Contract):
    action: Literal["propose", "defer"]
    plan: TemporalFinalSplitPlan | None
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def valid_action(self):
        if (self.action == "propose") != (self.plan is not None):
            raise ValueError("Propose requires an explicit complete plan; defer requires null.")
        _metadata_text(self.reason, multiline=True)
        return self


_TEMPORAL_INSTRUCTION = """You are the app's publisher-separated chronological planning role before source-body retrieval.
Choose a prospective numeric regression plan within the accepted goal, or defer with a reason. Use only the reviewed common DEV/final schema and documented timing, observation and origin coverage facts. Column names and numeric types are not evidence of meaning, identity, or availability. Unknown coverage, clocks or observation grain is a reason to defer, not to guess. No observations, target values, category counts, scores or source locators are supplied.
This tool supports fixed ex-ante finite numeric/boolean predictors, a numeric target, and no rolling labels/history, categorical encoding, joins, implicit filling or fallback. Specify the exact target, explicit observation grain and every selected predictor. Use physical grain_columns from a documented key set, or use grain_columns=[] and row_grain_table="input" only if the donor documents the row observation. Multiple observations at a common origin are allowed only under documented grain; never split equal origins across time boundaries or treat a row counter as global identity. If the requested objective needs other semantics, defer.
Select the exact documented origin, target settlement and label publication/availability clocks. Every selected predictor needs an exact documented physical availability clock in feature_available_on; the origin itself is allowed only with documentation that the feature is usable by the origin boundary. Do not infer feature availability from type, column name or observed timing. Verify prediction features are usable by origin (availability <= origin). Outcomes must have origin <= settlement <= label publication. Specify decision_time and prediction_horizon in words within the accepted scope.
Use one declared format throughout: iso-day means exact YYYY-MM-DD calendar-day boundary (no timezone conversion), with documented usability by that day's decision boundary; rfc3339-utc means exact YYYY-MM-DDTHH:MM:SSZ UTC seconds. No timezone, offsets, fractional seconds or date formats are guessed. All intervals refer to origin and are half-open [start,end). Label time compared to a cutoff is strictly earlier, never equal. Integer embargo_days subtracts calendar days (or UTC 24-hour days) from training cutoffs.
Choose 2–5 expanding Search windows named exactly fold-1 through fold-N in order, with strictly increasing train_cutoff, train_cutoff <= validation_start < validation_end and disjoint ordered validation intervals ending at or before freeze_cutoff. Training requires origin < train_cutoff and BOTH settlement and publication < train_cutoff minus embargo_days. ALL Search rows, including validation, must have origin < freeze_cutoff and both label clocks < freeze_cutoff minus embargo_days. Frozen fit uses exactly the union of admitted Search train/validation rows, never unused eligible rows, Confirmation or Final. Nothing chooses windows or rows for you.
Choose freeze_cutoff <= confirmation_start < confirmation_end <= final_start < final_end <= evaluation_cutoff. Confirmation origin is in its interval and both label clocks must be < final_start. Final's entire separate publisher source must match the documented Final origin interval, be later than the documented development coverage, and both of its label clocks must be < the explicit evaluation_cutoff. Never select a post-open slice or guess the evaluation clock. If coverage or bounds cannot support the agreed objective, defer. The app checks the proposed boundaries before acquisition. This is research intent only, never source or evaluation authority. Return one closed proposal."""


def _checked_descriptor(descriptor):
    try:
        raw = descriptor.model_dump(mode="json") if type(descriptor) is TemporalPublisherDescriptor else descriptor
        if type(raw) is not dict:
            raise ValueError("Expected documentary metadata.")
        value = TemporalPublisherDescriptor.model_validate(raw)
        validate_output(value.model_dump(mode="json"), _TEMPORAL_INSTRUCTION)
        return value
    except (ValueError, TypeError, KeyError):
        raise TemporalPlanRejected("invalid_temporal_descriptor") from None


def _checked_goal(goal):
    try:
        if type(goal) is not str or len(goal) > 4000:
            raise ValueError("Invalid accepted goal.")
        return _metadata_text(goal, multiline=True)
    except (ValueError, TypeError):
        raise TemporalPlanRejected("invalid_temporal_goal") from None


def validate_temporal_plan_against_descriptor(plan, descriptor) -> TemporalFinalSplitPlan:
    """Check reviewed documentary constraints; no plan inference or body IO."""
    descriptor = _checked_descriptor(descriptor)
    try:
        if type(plan) is not TemporalFinalSplitPlan:
            raise ValueError("Require a typed chronological plan.")
        plan = TemporalFinalSplitPlan.model_validate(plan.model_dump(mode="json"))
    except (ValueError, TypeError, KeyError):
        raise TemporalPlanRejected("invalid_temporal_plan_schema") from None
    columns = {column.name: column for column in descriptor.columns}
    if (descriptor.clock_format is None or plan.clock_format != descriptor.clock_format
            or plan.origin_col not in {e.origin_col for e in descriptor.documented_origin_clocks}
            or (plan.target_col, plan.target_on_col, plan.label_available_on_col) not in {
                (e.target_col, e.target_on_col, e.label_available_on_col) for e in descriptor.documented_target_clocks}
            or columns[plan.target_col].data_type not in _NUMERIC_TARGET):
        raise TemporalPlanRejected("temporal_undocumented_clock")
    documented = {(e.feature_col, e.available_on_col) for e in descriptor.documented_feature_availability}
    if (not set(plan.feature_available_on.items()) <= documented
            or any(name not in columns or columns[name].data_type not in _NUMERIC_FEATURE
                   for name in plan.feature_cols)):
        raise TemporalPlanRejected("temporal_undocumented_feature")
    if (not descriptor.observation_description
            or (bool(plan.grain_columns) and frozenset(plan.grain_columns) not in {
                frozenset(key) for key in descriptor.documented_grain_keys})
            or (plan.row_grain_table is not None and descriptor.documented_row_grain.kind == "unknown")):
        raise TemporalPlanRejected("temporal_undocumented_grain")
    dev, final = descriptor.development_origin_coverage, descriptor.final_origin_coverage
    if dev is None or final is None:
        raise TemporalPlanRejected("temporal_coverage_unavailable")
    def clock(value):
        return parse_temporal_clock(value, plan.clock_format)
    dev_start, dev_end = clock(dev.start), clock(dev.end)
    final_start, final_end = clock(plan.final_start), clock(plan.final_end)
    if (final_start != clock(final.start) or final_end != clock(final.end) or dev_end > final_start
            or not dev_start <= clock(plan.freeze_cutoff) <= clock(plan.confirmation_start)
                < clock(plan.confirmation_end) <= dev_end
            or any(not dev_start < clock(w.train_cutoff) <= clock(w.validation_start)
                       < clock(w.validation_end) <= dev_end for w in plan.search_windows)):
        raise TemporalPlanRejected("temporal_window_outside_coverage")
    return plan


def _close_schema(node):
    if isinstance(node, dict):
        node.pop("default", None)
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for value in node.values():
            _close_schema(value)
    elif isinstance(node, list):
        for value in node:
            _close_schema(value)


def temporal_admission_schema(descriptor) -> dict:
    """Closed vocabulary and dynamic documented column choices."""
    descriptor = _checked_descriptor(descriptor)
    schema = TemporalFinalPlanProposal.model_json_schema()
    _close_schema(schema)
    plan = schema["$defs"]["TemporalFinalSplitPlan"]["properties"]
    names = [c.name for c in descriptor.columns]
    for field, candidates in (
        ("origin_col", [e.origin_col for e in descriptor.documented_origin_clocks]),
        ("target_col", [e.target_col for e in descriptor.documented_target_clocks]),
        ("target_on_col", [e.target_on_col for e in descriptor.documented_target_clocks]),
        ("label_available_on_col", [e.label_available_on_col for e in descriptor.documented_target_clocks]),
    ):
        # If no known candidate exists, the role may defer. The semantic
        # decoder rejects a fabricated undocumented clock or target.
        plan[field]["enum"] = list(dict.fromkeys(candidates or names))
    features = list(dict.fromkeys(e.feature_col for e in descriptor.documented_feature_availability))
    grains = list(dict.fromkeys(c for key in descriptor.documented_grain_keys for c in key))
    for field, candidates in (("feature_cols", features), ("grain_columns", grains)):
        if candidates:
            plan[field]["items"]["enum"] = candidates
        else:
            plan[field]["maxItems"] = 0
    # Keys depend on the explicit selected subset; the semantic decoder
    # checks exact equality to feature_cols. No arbitrary map key is allowed.
    plan["feature_available_on"] = {"type": "object", "additionalProperties": False, "properties": {
        feature: {"type": "string", "enum": list(dict.fromkeys(
            e.available_on_col for e in descriptor.documented_feature_availability if e.feature_col == feature))}
        for feature in features}}
    schema["$defs"]["TemporalSearchWindow"]["properties"]["fold_id"]["enum"] = [f"fold-{i}" for i in range(1, _MAX_FOLDS + 1)]
    if descriptor.clock_format is not None:
        plan["clock_format"]["enum"] = [descriptor.clock_format]
    return schema


def decode_temporal_final_plan_proposal(raw, descriptor) -> TemporalFinalPlanProposal:
    """Accept only the role's original explicit choice or defer."""
    descriptor = _checked_descriptor(descriptor)
    try:
        if isinstance(raw, (str, bytes)):
            if not 0 < len(raw if isinstance(raw, bytes) else raw.encode("utf-8")) <= _MAX_RESPONSE_BYTES:
                raise ValueError("Invalid response size.")
            raw = _llm_json.loads(raw)
        if type(raw) is not dict or len(canonical_json(raw).encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Expected bounded closed proposal.")
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise TemporalPlanRejected("invalid_temporal_plan_schema") from None
    _check_boundary(raw)
    try:
        result = TemporalFinalPlanProposal.model_validate(raw)
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise TemporalPlanRejected("invalid_temporal_plan_schema") from None
    if result.plan is not None:
        validate_temporal_plan_against_descriptor(result.plan, descriptor)
    return result


def _check_boundary(content):
    try:
        validate_output(content, _TEMPORAL_INSTRUCTION)
        if _URL.search(canonical_json(content)):
            raise ValueError("Unexpected locator.")
    except (ValueError, TypeError, RecursionError):
        raise TemporalPlanRejected("temporal_plan_boundary_violation") from None


def build_temporal_admission_role_context(*, descriptor, accepted_goal, attempt_ordinal: int = 1,
                                          previous_validation_error: str | None = None) -> RoleContext:
    descriptor, goal = _checked_descriptor(descriptor), _checked_goal(accepted_goal)
    if (type(attempt_ordinal) is not int or not 1 <= attempt_ordinal <= MAX_TEMPORAL_PLAN_ATTEMPTS
            or attempt_ordinal == 1 and previous_validation_error is not None
            or attempt_ordinal > 1 and (type(previous_validation_error) is not str or previous_validation_error not in _FAILURES)):
        raise TemporalPlanRejected("invalid_temporal_recovery")
    payload = {
        "schema_version": "temporal-separated-admission-context.v1",
        "accepted_goal": goal,
        "publisher_descriptor": descriptor.model_dump(mode="json"),
        "capabilities": {"tasks": ["regression"], "publisher_separated_only": True,
            "model_inputs": "documented fixed ex-ante finite numeric or boolean predictors",
            "calendar_formats": ["iso-day", "rfc3339-utc"],
            "search_folds": {"min": 2, "max": _MAX_FOLDS}, "max_embargo_days": _MAX_EMBARGO_DAYS,
            "rolling_history_supported": False, "source_access_authorized": False,
            "official_evaluation_authorized": False,
            "limits": {"max_rows": MAX_ROWS, "max_columns": MAX_COLUMNS, "max_data_bytes": MAX_DATA_BYTES,
                       "max_features": MAX_FEATURES, "legacy_max_rows": LEGACY_MAX_ROWS,
                       "legacy_max_data_bytes": LEGACY_MAX_DATA_BYTES, "max_expanded_cells": MAX_EXPANDED_CELLS}},
        "plan_attempt_ordinal": attempt_ordinal, "max_plan_attempts": MAX_TEMPORAL_PLAN_ATTEMPTS,
    }
    if previous_validation_error is not None:
        payload["previous_validation_error"] = {"reason": previous_validation_error,
            "guidance": _FAILURES[previous_validation_error], "approved_scope_unchanged": True}
    return RoleContext((("system", _TEMPORAL_INSTRUCTION), ("user", canonical_json(payload))),
        "split_designer", "TemporalFinalPlanProposal", canonical_json(temporal_admission_schema(descriptor)),
        is_recovery=attempt_ordinal > 1)


@dataclass(frozen=True, repr=False)
class TemporalAdmissionEvidence:
    """Immutable verified relay commitment; no provider or score authority."""

    _proposal_json: bytes
    _receipt_json: bytes

    @property
    def proposal(self) -> TemporalFinalPlanProposal:
        return TemporalFinalPlanProposal.model_validate(_llm_json.loads(self._proposal_json))

    @property
    def receipt(self) -> dict:
        return _llm_json.loads(self._receipt_json)

    @property
    def role_evidence_sha256(self) -> str:
        return sha256(self._receipt_json)


def _checked_relay(*, descriptor, accepted_goal, attempt_ordinal, previous_validation_error,
                   request_json, response_json, diagnostic_json, expected_planning_authority_sha256,
                   expected_model, expected_effort, allow_schema_rejection):
    descriptor, goal = _checked_descriptor(descriptor), _checked_goal(accepted_goal)
    context = build_temporal_admission_role_context(descriptor=descriptor, accepted_goal=goal,
        attempt_ordinal=attempt_ordinal, previous_validation_error=previous_validation_error)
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
            raise ValueError("Invalid temporal relay bounds.")
        request, response, diagnostic = map(_llm_json.loads, (request_json, response_json, diagnostic_json))
        if any(type(doc) is not dict for doc in (request, response, diagnostic)):
            raise ValueError("Malformed temporal relay evidence.")
        request_id = request.get("request_id")
        if type(request_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", request_id):
            raise ValueError("Invalid exact request identity.")
        prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
        wire = wire_schema_json(context, prompt)
        body = {
            "request_id": request_id, "role": context.role, "schema_name": context.schema_name,
            "requested_model": expected_model, "requested_effort": expected_effort,
            "messages": [list(message) for message in context.messages], "schema_json": wire,
            "agent_message": prompt + "\n\n<output_schema>\n" + wire + "\n</output_schema>",
            "relay_scope": "temporal_planning_only",
            "temporal_planning_authority_sha256": expected_planning_authority_sha256,
        }
        request_hash = sha256(json_bytes(body))
        if (json_bytes(request) != json_bytes({**body, "request_sha256": request_hash})
                or set(response) != {"request_id", "request_sha256", "raw_response"}
                or response["request_id"] != request_id or response["request_sha256"] != request_hash
                or type(response["raw_response"]) is not str):
            raise ValueError("Recorded temporal role request/response differs.")
        raw = response["raw_response"]
        if not raw.strip() or len(raw.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            raise ValueError("Invalid raw response size.")
        status = _schema_status(raw, wire)
        if status not in {"schema_valid", "schema_invalid", "invalid_json"}:
            raise ValueError("Could not verify settled temporal schema result.")
        expected_diagnostic = {
            "request_sha256": request_hash, "response_sha256": sha256(raw.encode("utf-8")),
            "temporal_planning_authority_sha256": expected_planning_authority_sha256,
            "relay_status": "raw_response_received", "relay_scope": "temporal_planning_only",
            "schema_status": status, "research_response_eligible": status == "schema_valid",
            "provider_verified": False, "provider_request_id": None, "actual_model": None,
            "input_tokens": None, "output_tokens": None, "cost": None,
            "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False,
        }
        if json_bytes(diagnostic) != json_bytes(expected_diagnostic):
            raise ValueError("Recorded temporal diagnostic differs.")
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise TemporalPlanRejected("temporal_relay_evidence_invalid") from None
    # Even a malformed response is not eligible for correction if it tries
    # to cross the locator/instruction boundary. No rejected raw content is
    # returned to a later role.
    try:
        content = _llm_json.loads(raw)
    except ValueError:
        content = {"rejected_response": raw}
    _check_boundary(content)
    if status != "schema_valid" and not allow_schema_rejection:
        raise TemporalPlanRejected("invalid_temporal_plan_schema")
    return descriptor, goal, context, status, raw


def verify_temporal_admission_relay(*, descriptor, accepted_goal, attempt_ordinal,
                                    previous_validation_error, request_json: bytes, response_json: bytes,
                                    diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                    expected_model: str, expected_effort: str, allow_schema_rejection: bool = False) -> str:
    """Verify exactly settled pre-body relay files; return only schema status."""
    _, _, _, status, _ = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort,
        allow_schema_rejection=allow_schema_rejection,
    )
    return status


def verify_temporal_admission_evidence(*, descriptor, accepted_goal, attempt_ordinal,
                                       previous_validation_error, request_json: bytes, response_json: bytes,
                                       diagnostic_json: bytes, expected_planning_authority_sha256: str,
                                       expected_model: str, expected_effort: str) -> TemporalAdmissionEvidence:
    """Bind the actual explicit role plan/defer to its exact app-authored relay.

    This pure verifier does not attest the provider or grant retrieval; the
    host must independently authenticate the private approval and relay.
    """
    descriptor, goal, context, _, raw = _checked_relay(
        descriptor=descriptor, accepted_goal=accepted_goal, attempt_ordinal=attempt_ordinal,
        previous_validation_error=previous_validation_error, request_json=request_json,
        response_json=response_json, diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=expected_planning_authority_sha256,
        expected_model=expected_model, expected_effort=expected_effort, allow_schema_rejection=False,
    )
    result = decode_temporal_final_plan_proposal(raw, descriptor)
    proposal = result.model_dump(mode="json")
    receipt = {
        "schema_version": "temporal-admission-role-evidence.v1",
        "planning_authority_sha256": expected_planning_authority_sha256,
        "descriptor_sha256": descriptor.descriptor_sha256, "accepted_goal_sha256": canonical_sha256(goal),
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
    return TemporalAdmissionEvidence(json_bytes(proposal), json_bytes(receipt))
