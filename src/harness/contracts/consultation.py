"""Customer-owned consultation choices and handoff contracts."""

from collections.abc import Iterable
from typing import Literal, Self
from unicodedata import normalize

from pydantic import Field, model_validator

from .common import Contract, ID, Text, Timestamp, parse_timestamp

ConsultationTrack = Literal["predictive_modeling", "reframed_prediction", "rule_first", "blocked_needs_data"]
AdjustmentReason = Literal["feasibility_limit", "added_value", "customer_revision"]


class DecisionColumn(Contract):
    table_id: str
    column: str


class DecisionTerms(Contract):
    """Customer-approved terms that can be compared to a later design."""

    original_option: str = Field(
        description=("고객의 원래 요청이 담긴 발언 한 개에서 의미가 완결된 연속 구간을 그대로 복사합니다. "
                     "요약, 바꿔 쓰기, 여러 구간을 이어 붙이기는 허용하지 않습니다."),
    )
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
    prediction_target: Text | None = Field(default=None, description="고객이 예측하려는 대상을 일상 언어로 적습니다.")
    prediction_horizon: Text | None = Field(default=None, description="결정 시점에서 얼마나 앞선 때를 예측하는지 적습니다.")
    error_importance: Text | None = Field(default=None, description="어떤 오차가 업무에 어떤 손해를 주는지 고객의 말로 적습니다.")
    error_asymmetry: Text | None = Field(default=None, description="과소·과대 예측 또는 놓침·헛경보 중 더 부담되는 방향을 적습니다.")
    critical_slices: list[Text] | None = Field(default=None, description="고객이 특히 중시하는 날짜, 상황 또는 집단입니다.")


def _scope_keys(values: Iterable[str]) -> set[str]:
    return {" ".join(normalize("NFKC", value).casefold().split()) for value in values}


def validate_consultation_scope(
    terms: DecisionTerms | None,
    *,
    accepted_terms: Iterable[str] | None = None,
    rejected_terms: Iterable[str] | None = None,
    rejected_external_tables: Iterable[str] | None = None,
    excluded_inputs: Iterable[str] | None = None,
    open_hypotheses: Iterable[str] | None = None,
) -> None:
    """Reject concrete overlaps between approved work, exclusions and untested claims."""
    approved = _scope_keys(accepted_terms or ())
    rejected_scope = _scope_keys(rejected_terms or ())
    rejected_sources = _scope_keys(rejected_external_tables or ())
    excluded = _scope_keys(excluded_inputs or ())
    hypotheses = _scope_keys(open_hypotheses or ())
    if terms is not None:
        rejected_sources.update(_scope_keys(terms.rejected_external_tables))
        approved.update(_scope_keys(value for value in (
            terms.action, terms.decision_time, terms.comparison, terms.prediction_target,
            terms.prediction_horizon, terms.error_importance, terms.error_asymmetry,
            terms.original_option if terms.keep_original else None,
            *(terms.critical_slices or ()),
        ) if value is not None))
        accepted_tables = _scope_keys(terms.accepted_external_tables)
        columns = (*terms.grain_columns, *terms.signal_columns, *terms.outcome_columns)
        if (accepted_tables | _scope_keys(ref.table_id for ref in columns)) & rejected_sources:
            raise ValueError("An accepted decision term references a rejected source.")
        signal_keys = _scope_keys(name for ref in terms.signal_columns
                                  for name in (ref.column, f"{ref.table_id}.{ref.column}"))
        if signal_keys & excluded:
            raise ValueError("An accepted signal is an excluded input.")
        source_terms = accepted_tables | _scope_keys(name for ref in columns
            for name in (ref.table_id, ref.column, f"{ref.table_id}.{ref.column}"))
        if source_terms & rejected_scope:
            raise ValueError("An accepted decision term restores a rejected term.")
        if source_terms & hypotheses:
            raise ValueError("An open hypothesis cannot also be an accepted source or column.")
    if approved & (rejected_scope | rejected_sources | excluded):
        raise ValueError("An accepted term was rejected or excluded by the customer.")
    if approved & hypotheses:
        raise ValueError("An open hypothesis cannot also be an accepted term.")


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
    accepted_terms: list[Text] | None = None
    rejected_terms: list[Text] | None = None
    rejected_external_tables: list[Text] | None = None
    excluded_inputs: list[Text] | None = None
    open_hypotheses: list[Text] | None = None
    data_limitations: list[Text] | None = None

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        validate_consultation_scope(
            self.decision_terms,
            accepted_terms=self.accepted_terms,
            rejected_terms=self.rejected_terms,
            rejected_external_tables=self.rejected_external_tables,
            excluded_inputs=self.excluded_inputs,
            open_hypotheses=self.open_hypotheses,
        )
        return self
