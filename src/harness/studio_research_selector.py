"""Inactive selector/observed-tool wire contracts and explicit dispatch.

No source, user, or model authorization is inferred or conferred here. The
future Studio caller must use accepted transport replies and separately verify
permissions before granting either callback access to a view.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from . import _llm_json
from .broker.context import RoleContext
from .broker.injection_guard import validate_output
from .broker.release import canonical_json
from .broker.service import _check_pinned_fields
from .broker.transport import TransportResult, normalize_transport_result
from .contracts.common import Contract, SHA256
from .observed_association import AggregateObserved, HoldObserved, PhysicalColumn, ReportObserved

_MAX_REPLY_BYTES = 16_384
_SELECTOR_INSTRUCTION = (
    "Choose explicitly between observed_association (describe a recorded cohort), predictive_research "
    "(leave all existing forecast approval and validation steps in place), or hold. "
    "Dates alone do not establish a goal or an outcome availability clock. An observed selection proposes "
    "one aggregate only and grants no access to the source. Use null for fields that do not apply."
)
_TOOL_INSTRUCTION = (
    "Select one explicit action: aggregate, report by citing only the displayed evidence IDs, or hold. "
    "Keep descriptive observations distinct from future predictive or causal claims. "
    "Use null for fields that do not apply."
)


class ColumnFact(Contract, frozen=True):
    name: PhysicalColumn
    kind: Literal["date", "timestamp", "number", "text", "unknown"]


class SelectorFacts(Contract):
    """Only a caller's host-projected metadata, never a source path or rows."""
    goal: str = Field(min_length=1, max_length=4000)
    visible_columns: list[ColumnFact] = Field(min_length=1, max_length=64)
    outcome_availability: Literal["shown", "unknown"]

    @model_validator(mode="after")
    def unique_columns(self):
        if len({field.name for field in self.visible_columns}) != len(self.visible_columns):
            raise ValueError("selector_duplicate_columns")
        return self


class ResearchSelectorEnvelope(Contract):
    action: Literal["observed_association", "predictive_research", "hold"]
    aggregate: AggregateObserved | None
    reason: str | None = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def exact_choice(self):
        if ((self.aggregate is not None) != (self.action == "observed_association")
                or (self.reason is not None) != (self.action == "hold")):
            raise ValueError("selector_action_payload_mismatch")
        return self


class ObservedToolEnvelope(Contract):
    action: Literal["aggregate", "report", "hold"]
    aggregate: AggregateObserved | None
    evidence_ids: list[SHA256] | None = Field(min_length=1, max_length=8)
    reason: str | None = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def exactly_one_body(self):
        for field in ("aggregate", "evidence_ids", "reason"):
            required = {"aggregate": "aggregate", "report": "evidence_ids", "hold": "reason"}[self.action]
            if (getattr(self, field) is not None) != (field == required):
                raise ValueError("observed_action_payload_mismatch")
        if self.evidence_ids is not None:
            ReportObserved(action="report", evidence_ids=self.evidence_ids)
        return self


def _provider_object(dto):
    """Fixed object with required nullable fields and the existing pinned-field grammar."""
    schema = dto.model_json_schema()

    def visit(node):
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if node.get("type") == "object" and (
            node.get("additionalProperties") is not False
            or set(node.get("required", ())) != set(node.get("properties", ()))
        ):
            raise ValueError("selector_nonfixed_schema")
        for field in ("properties", "$defs"):
            for child in node.get(field, {}).values():
                visit(child)
        for child in node.get("anyOf", ()):
            visit(child)
        if "items" in node:
            visit(node["items"])

    visit(schema)
    return schema


def research_selector_schema():
    return _provider_object(ResearchSelectorEnvelope)


def observed_tool_schema():
    return _provider_object(ObservedToolEnvelope)


def selector_context(facts: SelectorFacts):
    """Create the app's exact message; do not send it."""
    body = facts.model_dump(mode="json")
    validate_output(body, _SELECTOR_INSTRUCTION)
    return RoleContext(
        (("system", _SELECTOR_INSTRUCTION), ("user", canonical_json(body))),
        "research_program_selector", "ResearchSelectorEnvelope", canonical_json(research_selector_schema()),
    )


@dataclass(frozen=True)
class DispatchResult:
    status: Literal["selected", "held", "rejected"]
    action: str | None = None
    reason_code: str | None = None
    # Host-only: a callback may return its own typed facts or a validation failure.
    result: object = None


def _parse(result, dto, schema, instruction):
    normalized = normalize_transport_result(result)
    if normalized.status != "completed":
        return DispatchResult("rejected", reason_code="role_reply_unavailable")
    try:
        if len(normalized.output) > _MAX_REPLY_BYTES or len(normalized.output.encode("utf-8")) > _MAX_REPLY_BYTES:
            raise ValueError("role_reply_too_large")
        raw = _llm_json.loads(normalized.output)
        if not isinstance(raw, dict):
            raise ValueError("role_envelope_not_object")
        _check_pinned_fields(raw, schema, schema.get("$defs", {}))
        parsed = dto.model_validate(raw)
        validate_output(raw, instruction)
        return parsed
    except (ValueError, TypeError, KeyError):
        return DispatchResult("rejected", reason_code="role_reply_invalid")


def _visible(facts, aggregate):
    return {aggregate.clock, aggregate.measure} <= {item.name for item in facts.visible_columns}


def dispatch_selector(result: TransportResult, *, facts: SelectorFacts, observed, predictive):
    """Call exactly one supplied continuation for an explicit, well-formed choice."""
    chosen = _parse(result, ResearchSelectorEnvelope, research_selector_schema(), _SELECTOR_INSTRUCTION)
    if isinstance(chosen, DispatchResult):
        return chosen
    if chosen.action == "hold":
        return DispatchResult("held", chosen.action, result=HoldObserved(action="hold", reason=chosen.reason))
    if chosen.action == "predictive_research":
        # The existing pathway chooses/validates its ordinary config in full. No time
        # evidence or permission has been manufactured by this program selector.
        return DispatchResult("selected", chosen.action, result=predictive())
    if not _visible(facts, chosen.aggregate):
        return DispatchResult("rejected", chosen.action, reason_code="observed_column_unavailable")
    return DispatchResult("selected", chosen.action, result=observed(chosen.aggregate))


def dispatch_observed_tool(result: TransportResult, *, facts: SelectorFacts, aggregate, report):
    """Dispatch only typed operations; the caller checks view, consent and evidence."""
    chosen = _parse(result, ObservedToolEnvelope, observed_tool_schema(), _TOOL_INSTRUCTION)
    if isinstance(chosen, DispatchResult):
        return chosen
    if chosen.action == "hold":
        return DispatchResult("held", chosen.action, result=HoldObserved(action="hold", reason=chosen.reason))
    if chosen.action == "report":
        refs = ReportObserved(action="report", evidence_ids=chosen.evidence_ids)
        return DispatchResult("selected", chosen.action, result=report(refs))
    if not _visible(facts, chosen.aggregate):
        return DispatchResult("rejected", chosen.action, reason_code="observed_column_unavailable")
    return DispatchResult("selected", chosen.action, result=aggregate(chosen.aggregate))
