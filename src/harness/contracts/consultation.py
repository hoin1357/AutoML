"""Customer-owned consultation choices and handoff contracts."""

from typing import Literal, Self
from pydantic import Field, model_validator
from .common import Contract, ID, Text, Timestamp, parse_timestamp

ConsultationTrack = Literal["predictive_modeling", "reframed_prediction", "rule_first", "blocked_needs_data"]
AdjustmentReason = Literal["feasibility_limit", "added_value", "customer_revision"]


class DecisionColumn(Contract):
    table_id: str
    column: str


class DecisionTerms(Contract):
    """Customer-approved terms that can be compared to a later design."""

    original_option: str
    keep_original: bool
    action: str
    decision_time: str
    comparison: str
    grain_columns: list[DecisionColumn]
    signal_columns: list[DecisionColumn]
    outcome_columns: list[DecisionColumn]
    accepted_external_tables: list[str]
    rejected_external_tables: list[str]
    capacity: int | None = None
    miss_cost: float | None = None
    false_alarm_cost: float | None = None


class ScopeResponse(Contract):
    """A choice recorded on the customer side for a particular displayed offer."""

    proposal_turn_id: ID
    choice: Literal["accept", "keep_original", "revise", "decline"]


class Turn(Contract):
    turn_id: ID
    role: Literal["customer", "consultation"]
    text: Text
    received_at: Timestamp
    scope_response: ScopeResponse | None = None


class Transcript(Contract):
    schema_version: Literal["2.2"]
    artifact_scope: Literal["test_only", "research_run"]
    case_id: ID
    episode_id: ID
    turns: list[Turn] = Field(min_length=1)

    @model_validator(mode="after")
    def check_sequence(self) -> Self:
        ids = [turn.turn_id for turn in self.turns]
        times = [parse_timestamp(turn.received_at) for turn in self.turns]
        if len(set(ids)) != len(ids) or times != sorted(times):
            raise ValueError("Transcript turn IDs must be unique and times chronological")
        displayed = set()
        for turn in self.turns:
            if turn.scope_response and (
                turn.role != "customer" or turn.scope_response.proposal_turn_id not in displayed
            ):
                raise ValueError("A customer choice must refer to an earlier visible adviser turn")
            if turn.role == "consultation":
                displayed.add(turn.turn_id)
        return self


class ConsultationHandoff(Contract):
    source_turn_ids: list[ID] = Field(min_length=1)
    customer_brief: Text
    ready_for_ontology: bool
    ready_for_training: Literal[False]
    open_questions: list[Text]
    recommended_track: ConsultationTrack | None = None
    infeasible_requests: list[Text] | None = None
    proposed_direction: Text | None = None
    required_additional_data: list[Text] | None = None
    data_evidence_ids: list[ID] | None = None
    proposed_grain: Text | None = None
    enrichment_suggestions: list[Text] | None = None
    adjustment_reason: AdjustmentReason | None = None
    unobserved_signals: list[str] | None = None
    decision_terms: DecisionTerms | None = None
