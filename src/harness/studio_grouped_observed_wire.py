"""Inactive wire for one grouped description followed by an explicit disposition."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ._artifact_io import json_bytes
from .broker.context import RoleContext
from .broker.injection_guard import validate_output
from .broker.release import canonical_json
from .broker.transport import TransportResult
from .contracts.common import Contract, SHA256
from .observed_association import HoldObserved, PhysicalColumn, ReportObserved
from .observed_grouped_summary import AggregateGroupedObserved, ObservedGroup
from .studio_research_selector import DispatchResult, _parse, _provider_object

_MAX_FACTS_BYTES = 96_000
_SELECTION_INSTRUCTION = (
    "For this descriptive-only source, select one explicit aggregate_grouped plan using approved domain values "
    "and numeric measures, or hold. Choose all requested statistics explicitly: median, iqr, or range. "
    "This research does not forecast, score, or establish causes. Use null for inapplicable fields."
)
_DISPOSITION_INSTRUCTION = (
    "After reading the measured descriptive evidence, choose report by citing only its ID, or hold. "
    "Group codes index the exact approved domain in order. Keep descriptive results separate from future "
    "claims. Use null for inapplicable fields."
)


class VisibleGroupedScope(Contract):
    """Inputs projected by the host from already-authorized safe domain metadata."""
    goal: str = Field(min_length=1, max_length=4000)
    groups: list[ObservedGroup] = Field(min_length=1, max_length=8)
    measures: list[PhysicalColumn] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def distinct_fields(self):
        fields = [group.field for group in self.groups] + self.measures
        if len(set(fields)) != len(fields) or len(json_bytes(self.model_dump(mode="json"))) > 24_000:
            raise ValueError("observed_group_role_projection_invalid")
        return self


class GroupedSelectionEnvelope(Contract):
    action: Literal["aggregate_grouped", "hold"]
    aggregate: AggregateGroupedObserved | None
    reason: str | None = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def check_action(self):
        if (self.aggregate is not None) != (self.action == "aggregate_grouped") or (
                (self.reason is not None) != (self.action == "hold")):
            raise ValueError("grouped_role_arguments")
        return self


class GroupedDispositionEnvelope(Contract):
    action: Literal["report", "hold"]
    evidence_ids: list[SHA256] | None = Field(min_length=1, max_length=1)
    reason: str | None = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def check_action(self):
        if (self.evidence_ids is not None) != (self.action == "report") or (
                (self.reason is not None) != (self.action == "hold")):
            raise ValueError("grouped_disposition_arguments")
        return self


def _context(body, instruction, role, dto):
    if len(json_bytes(body)) > _MAX_FACTS_BYTES:
        raise ValueError("observed_group_role_context_limit")
    validate_output(body, instruction)
    return RoleContext((("system", instruction), ("user", canonical_json(body))),
                       role, dto.__name__, canonical_json(_provider_object(dto)))


def grouped_selection_context(scope: VisibleGroupedScope):
    return _context(scope.model_dump(mode="json"), _SELECTION_INSTRUCTION,
                    "observed_grouped_selection", GroupedSelectionEnvelope)


def dispatch_grouped_selection(reply: TransportResult, *, scope: VisibleGroupedScope, offer):
    selected = _parse(reply, GroupedSelectionEnvelope, _provider_object(GroupedSelectionEnvelope),
                      _SELECTION_INSTRUCTION)
    if isinstance(selected, DispatchResult):
        return selected
    if selected.action == "hold":
        return DispatchResult("held", selected.action, result=HoldObserved(action="hold", reason=selected.reason))
    plan = selected.aggregate
    permitted = {group.field: set(group.domain) for group in scope.groups}
    if (not set(plan.measures) <= set(scope.measures)
            or any(not set(group.domain) <= permitted.get(group.field, set()) for group in plan.groups)):
        return DispatchResult("rejected", selected.action, reason_code="observed_group_scope_unavailable")
    return DispatchResult("selected", selected.action, result=offer(plan))


def grouped_disposition_context(*, evidence_id: str, read_bound_evidence):
    """Use the approval-backed reader, never an unchecked data/report dictionary."""
    ref = ReportObserved(action="report", evidence_ids=[evidence_id])
    records = read_bound_evidence(ref)
    if (type(records) is not list or len(records) != 1 or type(records[0]) is not dict
            or records[0].get("evidence_id") != evidence_id or records[0].get("kind") != "observed_grouped_summary.v1"
            or records[0].get("descriptive_only") is not True or records[0].get("prediction") is not False
            or records[0].get("official_evaluation") is not False):
        raise ValueError("observed_group_evidence_unavailable")
    return _context({"evidence": records[0]}, _DISPOSITION_INSTRUCTION,
                    "observed_grouped_disposition", GroupedDispositionEnvelope)


def dispatch_grouped_disposition(reply: TransportResult, *, evidence_id: str, report):
    selected = _parse(reply, GroupedDispositionEnvelope, _provider_object(GroupedDispositionEnvelope),
                      _DISPOSITION_INSTRUCTION)
    if isinstance(selected, DispatchResult):
        return selected
    if selected.action == "hold":
        return DispatchResult("held", selected.action, result=HoldObserved(action="hold", reason=selected.reason))
    if selected.evidence_ids != [evidence_id]:
        return DispatchResult("rejected", selected.action, reason_code="observed_group_evidence_unavailable")
    return DispatchResult("selected", selected.action,
                          result=report(ReportObserved(action="report", evidence_ids=selected.evidence_ids)))
