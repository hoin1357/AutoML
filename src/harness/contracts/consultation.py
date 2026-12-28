"""Customer-owned consultation choices and handoff contracts."""

import json
import re
from collections.abc import Iterable
from typing import Annotated, Literal, Self
from unicodedata import normalize

from pydantic import Field, model_serializer, model_validator

from .common import Contract, ID, Text, Timestamp, parse_timestamp

ConsultationTrack = Literal["predictive_modeling", "reframed_prediction", "rule_first", "blocked_needs_data"]
AdjustmentReason = Literal["feasibility_limit", "added_value", "customer_revision"]


class DecisionColumn(Contract):
    table_id: str
    column: str


class AgreedInputTiming(DecisionColumn):
    """A customer's confirmed knowledge time for a physical observation."""

    availability: Literal["at_event", "after_close"]
    known_at: Text = Field(max_length=160, description="당시 값이 확인되는 업무 시점")
    decision_time: Text = Field(description="합의 제안의 decision_time과 정확히 같아야 합니다.")
    customer_turn_id: ID
    quote: Text = Field(min_length=5, max_length=500, description="해당 입력을 이 결정에 앞서 알고 있다는 고객 발언의 정확한 구절")


class AgreedMetric(Contract):
    """Metrics with no free parameters. Costs and capacity have separate consent fields."""

    metric_id: Literal["mae", "rmse", "accuracy", "macro_f1", "balanced_accuracy",
                       "log_loss", "brier", "pr_auc", "roc_auc", "f1"]


_RULE_ID = Annotated[str, Field(min_length=1, max_length=180)]


class RulePolicy(Contract):
    """Optional user-declared comparison and restrictions, not a research approval gate."""

    comparison_rule_id: _RULE_ID | None = Field(
        default=None, description="고객이 특정 비교 규칙을 명시했을 때의 정확한 ID. 아니면 null.",
    )
    allowed_fallback_rule_ids: list[_RULE_ID] | None = Field(
        default=None, max_length=32,
        description=("고객이 직접 제한한 경우만 허용 ID 목록을 적습니다. 대체 규칙을 금지했으면 [], "
                     "추가 제한이 없으면 null입니다."),
    )

    @model_validator(mode="after")
    def check_exact_rule_ids(self) -> Self:
        fallback = self.allowed_fallback_rule_ids or ()
        distinct = set(fallback)
        names = distinct | ({self.comparison_rule_id} if self.comparison_rule_id is not None else set())
        if len(distinct) != len(fallback) or any(n.strip() != n or not n.isprintable() for n in names):
            raise ValueError("Rule IDs must be exact, distinct, printable names without outer whitespace.")
        return self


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
    rule_policy: RulePolicy | None = Field(
        default=None,
        description=("고객이 비교 규칙을 특정하거나 대체 규칙을 제한한 경우만 해당 조건을 기록합니다. "
                     "일반적인 실험·검증은 합의한 범위에서 진행하고 이 항목을 위해 따로 질문하거나 승인을 받지 않습니다. 아니면 null."),
    )
    grain_columns: list[DecisionColumn]
    row_grain_table: ID | None = Field(default=None, description=(
        "실제 관측 한 건이 입력 표의 행 하나이고 물리 식별 열이 없을 때만 해당 표 ID. "
        "명시적 행 단위 선택이며 grain_columns는 [], 단일 실제 입력 표만 사용합니다. "
        "없는 ID를 만들지 않으며 연속 시계열 또는 조인 용도가 아닙니다. 나머지는 null."
    ))
    signal_columns: list[DecisionColumn]
    input_scope: Literal["only_listed", "eligible_discretion"] | None = Field(
        default=None, description="합의한 열로 제한하면 only_listed, 다른 적격 입력을 검토할 수 있으면 eligible_discretion. 미정이면 null.",
    )
    input_timing: list[AgreedInputTiming] | None = Field(
        default=None, max_length=64, description="사건 시점·마감 시점 입력의 고객 확인 가용 시점. 없으면 []로 둡니다.",
    )
    outcome_columns: list[DecisionColumn]
    alternative_outcomes: list[DecisionColumn] | None = Field(
        default=None, description="고객이 별도 개발 연구를 허용한 수치 결과만 지정합니다. outcome_columns에도 포함하고 주결과 한 개를 남깁니다. 없으면 null입니다.",
    )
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
    prediction_kind: Literal["category", "quantity"] | None = Field(
        default=None, description="결과가 종류·여부·그 확률이면 category, 크기·개수 등 수치면 quantity. 숫자 코드도 종류면 category입니다.",
    )
    objective_spec: AgreedMetric | None = Field(
        default=None, description="고객이 선택한 주 평가 지표만 적습니다. 단위별 비용, 처리 한도, 미합의 지표는 null입니다.",
    )
    preserve_class_ratio: bool | None = Field(
        default=None, description="독립된 분류 표본을 개발 단계에서 종류별 비율을 유지해 나누기로 합의한 경우에만 true입니다.",
    )
    prediction_target: Text | None = Field(default=None, description="고객이 예측하려는 대상을 일상 언어로 적습니다.")
    prediction_horizon: Text | None = Field(default=None, description="결정 시점에서 얼마나 앞선 때를 예측하는지 적습니다.")
    error_importance: Text | None = Field(default=None, description="어떤 오차가 업무에 어떤 손해를 주는지 고객의 말로 적습니다.")
    error_asymmetry: Text | None = Field(default=None, description="과소·과대 예측 또는 놓침·헛경보 중 더 부담되는 방향을 적습니다.")
    critical_slices: list[Text] | None = Field(default=None, description="고객이 특히 중시하는 날짜, 상황 또는 집단입니다.")

    @model_serializer(mode="wrap")
    def serialize_terms(self, handler):
        document = handler(self)
        if self.row_grain_table is None:
            document.pop("row_grain_table", None)
        if self.rule_policy is None:
            document.pop("rule_policy", None)
        elif "rule_policy" in document:
            # Preserve explicit null for comparison-only semantics even in normalized offers.
            document["rule_policy"] = self.rule_policy.model_dump(mode="json")
        return document

    @model_validator(mode="after")
    def check_row_grain(self) -> Self:
        if self.row_grain_table is not None and (self.grain_columns or len(self.outcome_columns) != 1
                or self.accepted_external_tables or self.input_timing or self.alternative_outcomes
                or self.approved_public_sources
                or any(ref.table_id != self.row_grain_table for ref in (*self.signal_columns, *self.outcome_columns))
                or {(ref.table_id, ref.column) for ref in self.signal_columns}
                   & {(ref.table_id, ref.column) for ref in self.outcome_columns}):
            raise ValueError("Row grain needs one local observation table, one outcome and no physical key or join.")
        return self

    @model_validator(mode="after")
    def check_input_timing(self) -> Self:
        if self.input_timing:
            stated = {(item.table_id, item.column) for item in self.input_timing}
            signals = {(item.table_id, item.column) for item in self.signal_columns}
            protected = {(item.table_id, item.column) for item in (*self.grain_columns, *self.outcome_columns)}
            if (len(stated) != len(self.input_timing) or not stated <= signals or stated & protected
                    or any(item.decision_time != self.decision_time for item in self.input_timing)):
                raise ValueError("Input timing must bind an agreed physical predictor to this exact decision time.")
        return self

    @model_validator(mode="after")
    def check_alternatives(self) -> Self:
        if not self.alternative_outcomes:
            return self
        outcomes = {(r.table_id, r.column) for r in self.outcome_columns}
        separate = {(r.table_id, r.column) for r in self.alternative_outcomes}
        inputs = {(r.table_id, r.column) for r in (*self.grain_columns, *self.signal_columns)}
        if (self.prediction_kind != "quantity" or not separate < outcomes or len(outcomes - separate) != 1
                or len(outcomes) != len(self.outcome_columns) or len(separate) != len(self.alternative_outcomes)
                or len({table for table, _ in outcomes}) != 1 or outcomes & inputs):
            raise ValueError("Separate research requires one primary and distinct same-table numerical outcomes.")
        return self

    @model_validator(mode="after")
    def check_regression_costs(self) -> Self:
        if self.preserve_class_ratio and self.prediction_kind != "category":
            raise ValueError("Preserving class proportions requires a classification decision.")
        under, over = self.under_cost, self.over_cost
        if under is None and over is None:
            return self
        if under is None or over is None or min(under, over) < 0 or under + over == 0:
            raise ValueError("Regression costs must be paired, nonnegative and not both zero.")
        return self


def approved_input_clocks(terms: dict) -> dict[tuple[str, str], str] | None:
    """None denotes an archived/legacy handoff; an empty map grants no timing."""
    timing = terms.get("input_timing")
    if timing is None:
        return None
    normalized = DecisionTerms.model_validate(terms)
    return {(item.table_id, item.column): item.availability for item in normalized.input_timing or ()}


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


def explicit_acceptance(text: str) -> bool:
    """Match a whole endorsement of the displayed offer, never a conditional answer."""
    return re.fullmatch(
        r"(?:(?:네|예)[, .!]+)?(?:(?:이|해당) ?제안(?:에|을) ?)?"
        r"(?:수락|동의)(?:합니다|해요|하겠습니다)?"
        r"(?:[,.! ]+(?:이대로|그대로|제안(?:하신)? ?대로) ?진행해 ?주세요)?[.!]*",
        " ".join(text.split()),
    ) is not None


def matches_consultation_offer(displayed: str, payload: dict) -> bool:
    """Reconstruct both exact display versions for receipts issued before the heading changed."""
    return displayed == render_consultation_offer(payload) or (
        bool(payload.get("enrichment_suggestions"))
        and displayed == render_consultation_offer(payload, legacy_label=True)
    )


_RULE_LABELS = {
    "constant_mean": "학습 자료 결과의 평균을 사용",
    "constant_median": "학습 자료 결과의 중앙값을 사용",
    "class_prior": "학습 자료의 종류별 비율을 사용",
    "majority_class": "학습 자료에서 가장 흔한 종류를 사용",
}


def _render_rule_name(name: str) -> str:
    literal = json.dumps(name, ensure_ascii=False)
    label = _RULE_LABELS.get(name)
    return f"{label} ({literal})" if label else literal


def render_consultation_offer(payload: dict, *, legacy_label: bool = False) -> str:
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
    if terms.get("rule_policy") is not None:
        policy = RulePolicy.model_validate(terms["rule_policy"])
        comparator = policy.comparison_rule_id
        restrictions = policy.allowed_fallback_rule_ids
        if comparator is not None or restrictions is not None:
            lines.append("비교용 규칙 — " + (_render_rule_name(comparator) if comparator is not None else "지정 안 함"))
        if restrictions is not None:
            fallback = " / ".join(_render_rule_name(name) for name in restrictions)
            lines.append("모델 대신 사용할 수 있는 규칙 — " + (fallback or "없음"))
            if fallback:
                lines.append("이 목록에 있는 규칙만, 개발 검증을 통과하고 연구 AI가 고른 경우 별도 평가합니다.")
    if terms.get("prediction_kind"):
        meaning = {"category": "종류나 여부를 구분", "quantity": "크기나 개수를 추정"}
        lines.append("결과의 의미 — " + meaning[terms["prediction_kind"]])
    if terms.get("objective_spec"):
        labels = {"accuracy": "전체 정답률", "balanced_accuracy": "종류별 정답률의 평균",
                  "macro_f1": "종류별 F1 점수의 평균", "mae": "평균 절대오차", "rmse": "제곱평균제곱근 오차",
                  "log_loss": "로그 손실", "brier": "확률의 평균 제곱오차", "pr_auc": "정밀도·재현율 곡선 아래 면적",
                  "roc_auc": "ROC 곡선 아래 면적", "f1": "F1 점수"}
        metric = terms["objective_spec"]["metric_id"]
        lines.append("주 평가 기준 — " + labels.get(metric, metric))
    if terms.get("preserve_class_ratio"):
        lines.append("개발 자료 분할 — 종류별 비율을 유지해 비교")
    if terms.get("capacity") is None:
        lines.append("검토 가능 건수 — 정하지 않음")
    if all(terms.get(key) is None for key in ("miss_cost", "false_alarm_cost", "under_cost", "over_cost")):
        lines.append("오차별 비용 수치 — 정하지 않음")
    lines.append("처음 요청 유지" if terms["keep_original"] else "처음 요청의 범위를 조정")
    if terms.get("input_scope") == "only_listed":
        lines.append("입력 범위 — 여기 명시한 입력만 사용")
    elif terms.get("input_scope") == "eligible_discretion":
        lines.append("입력 범위 — 제외 조건을 지키며 다른 사전 입력도 검토")
    if terms.get("row_grain_table"):
        lines.append(f"관측 단위 — {terms['row_grain_table']}의 행 하나 (물리 식별 열 없음)")
    for key, label in (("grain_columns", "단위를 구분할 열"), ("signal_columns", "입력"), ("outcome_columns", "결과")):
        if terms[key]:
            lines.append(f"{label} — " + ", ".join(f"{item['table_id']}.{item['column']}" for item in terms[key]))
    for item in terms.get("input_timing") or ():
        lines.append(f"결정 전에 실제 확인되는 입력 — {item['table_id']}.{item['column']}: {item['known_at']}")
    if alternatives := terms.get("alternative_outcomes"):
        primary, = [r for r in terms["outcome_columns"] if r not in alternatives]
        names = ", ".join(f"{r['table_id']}.{r['column']}" for r in alternatives)
        lines.append(f"주결과 — {primary['table_id']}.{primary['column']}")
        lines.append(f"별도 연구 — {names} · 남은 예산 안에서 개발 자료로만 비교합니다. 업무 적용 대상에서 제외합니다.")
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
        ("enrichment_suggestions", "확인할 외부 자료" if legacy_label else "추가 활용 제안"),
        ("accepted_terms", "포함 조건"),
        ("rejected_terms", "제외 조건"), ("rejected_external_tables", "제외할 외부 자료"),
        ("excluded_inputs", "제외할 입력"), ("open_hypotheses", "미확인 가설"),
        ("data_limitations", "자료 한계"), ("unobserved_signals", "자료에서 확인되지 않은 항목"),
        ("open_questions", "남은 질문"),
    ):
        if payload.get(key):
            lines.append(f"{label} — " + " / ".join(payload[key]))
    lines.extend(payload["questions"])
    return "\n".join(line for line in lines if line)
