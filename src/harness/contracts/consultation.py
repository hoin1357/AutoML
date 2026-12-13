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
    approved_public_sources: list[Text] | None = Field(
        default=None, description="첫 상담에서 조회를 허용한 public_holidays, weather_forecast, macro_indicator, crossref(공개 주제 논문 검색) 또는 공개 CSV·JSON의 정확한 HTTPS 주소. 미합의 시 null.",
    )
    rejected_external_tables: list[str]
    capacity: int | None = None
    miss_cost: float | None = None
    false_alarm_cost: float | None = None
    under_cost: float | None = Field(default=None, description="고객이 합의한 수량 1단위 과소 예측 비용 또는 상대 가중치입니다.")
    over_cost: float | None = Field(default=None, description="같은 단위의 과대 예측 비용 또는 상대 가중치입니다. 수치 합의가 없으면 둘 다 null입니다.")
    prediction_target: Text | None = Field(default=None, description="고객이 예측하려는 대상을 일상 언어로 적습니다.")
    prediction_horizon: Text | None = Field(default=None, description="결정 시점에서 얼마나 앞선 때를 예측하는지 적습니다.")
    error_importance: Text | None = Field(default=None, description="어떤 오차가 업무에 어떤 손해를 주는지 고객의 말로 적습니다.")
    error_asymmetry: Text | None = Field(default=None, description="과소·과대 예측 또는 놓침·헛경보 중 더 부담되는 방향을 적습니다.")
    critical_slices: list[Text] | None = Field(default=None, description="고객이 특히 중시하는 날짜, 상황 또는 집단입니다.")

    @model_validator(mode="after")
    def check_regression_costs(self) -> Self:
        under, over = self.under_cost, self.over_cost
        if under is None and over is None:
            return self
        if under is None or over is None or min(under, over) < 0 or under + over == 0:
            raise ValueError("Regression costs must be paired, nonnegative and not both zero.")
        return self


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
        accepted_tables = _scope_keys([*terms.accepted_external_tables, *(terms.approved_public_sources or ())])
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


def render_consultation_offer(payload: dict) -> str:
    terms = payload["decision_terms"]
    track = {
        "predictive_modeling": "처음 요청한 결과를 예측합니다.",
        "reframed_prediction": "예측할 대상이나 판단 단위를 조정합니다.",
        "rule_first": "현장 규칙으로 판단합니다.",
        "blocked_needs_data": "자료가 더 모일 때까지 판단을 보류합니다.",
    }[payload["recommended_track"]]
    reason = {
        "feasibility_limit": "현재 자료로 확인할 수 있는 범위에 맞췄습니다.",
        "added_value": "업무에 도움이 될 추가 활용을 제안합니다.",
        "customer_revision": "요청하신 변경 사항을 반영했습니다.",
    }.get(payload.get("adjustment_reason"))
    lines = [f"처음 요청 — {terms['original_option']}", track, reason, f"제안 — {payload['proposed_direction']}",
             f"판단 단위 — {payload['proposed_grain']}"]
    labels = {
        "action": "업무에서 할 일",
        "decision_time": "결정 시점",
        "comparison": "비교 방법",
        "prediction_target": "예측 대상",
        "prediction_horizon": "예측 범위",
        "error_importance": "오차로 생기는 손해",
        "error_asymmetry": "더 부담되는 오차",
        "capacity": "검토 가능 건수",
        "miss_cost": "놓침 비용",
        "false_alarm_cost": "헛경보 비용",
        "under_cost": "과소 예측 비용",
        "over_cost": "과대 예측 비용",
    }
    lines.extend(f"{label} — {terms[key]}" for key, label in labels.items() if terms.get(key) is not None)
    if terms.get("capacity") is None:
        lines.append("검토 가능 건수 — 정하지 않음")
    if all(terms.get(key) is None for key in ("miss_cost", "false_alarm_cost", "under_cost", "over_cost")):
        lines.append("오차별 비용 수치 — 정하지 않음")
    lines.append("처음 요청 유지" if terms["keep_original"] else "처음 요청의 범위를 조정")
    for key, label in (("grain_columns", "단위를 구분할 열"), ("signal_columns", "입력"), ("outcome_columns", "결과")):
        if terms[key]:
            lines.append(f"{label} — " + ", ".join(f"{item['table_id']}.{item['column']}" for item in terms[key]))
    for key, label in (("accepted_external_tables", "사용할 외부 자료"), ("rejected_external_tables", "제외할 외부 자료"),
                       ("critical_slices", "중요한 구간")):
        if terms.get(key):
            lines.append(f"{label} — " + ", ".join(terms[key]))
    sources = {"public_holidays": "공휴일", "weather_forecast": "날씨 예보", "macro_indicator": "경제 지표",
               "crossref": "Crossref 공개 주제 논문 검색"}
    allowed = [sources.get(item, item) for item in terms.get("approved_public_sources") or ()]
    lines.append("공개 자료 조회 허용 — " + (", ".join(allowed) or "없음"))
    for key, label in (
        ("infeasible_requests", "현재 자료로 어려운 요청"), ("required_additional_data", "추가로 필요한 자료"),
        ("enrichment_suggestions", "확인할 외부 자료"), ("accepted_terms", "포함 조건"),
        ("rejected_terms", "제외 조건"), ("rejected_external_tables", "제외할 외부 자료"),
        ("excluded_inputs", "제외할 입력"), ("open_hypotheses", "미확인 가설"),
        ("data_limitations", "자료 한계"), ("unobserved_signals", "자료에서 확인되지 않은 항목"),
        ("open_questions", "남은 질문"),
    ):
        if payload.get(key):
            lines.append(f"{label} — " + " / ".join(payload[key]))
    lines.extend(payload["questions"])
    return "\n".join(line for line in lines if line)
