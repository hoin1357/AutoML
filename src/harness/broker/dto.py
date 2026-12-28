"""Typed, provider-facing proposals. Artifact IDs and state belong to the server."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.contracts.common import Text
from harness.contracts.consultation import AdjustmentReason, ConsultationTrack, DecisionTerms, ScopeResponse
from harness.service_ontology.catalog import Availability, GenericPublicParameters, PublicConnector
from harness.model_lab.candidates.contracts import CandidateDesignTurn as CandidateDesignTurn


OperatorDataCategory = Literal[
    "realtime_stream", "internal_snapshot", "historical_archive", "external_api_credentials",
]


class StrictDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CustomerPayload(StrictDTO):
    utterance: str
    can_answer: bool
    unknown_items: list[str]
    scope_response: ScopeResponse | None = None


class CustomerTurn(StrictDTO):
    action: Literal["customer_turn"]
    payload: CustomerPayload


_QUESTION_EMPTY_SCOPE_LISTS = (
    "infeasible_requests", "required_additional_data", "enrichment_suggestions", "unobserved_signals",
    "accepted_terms", "rejected_terms", "rejected_external_tables", "excluded_inputs", "open_hypotheses",
    "data_limitations",
)


class ConsultationPayload(StrictDTO):
    """제안·인계에는 decision_terms와 data_evidence_ids가 필수입니다. 질문에서는 범위와 인계 필드를 null로 둡니다."""

    source_turn_ids: list[str] = Field(
        description='최신 발언을 포함해 근거로 쓴 고객 발언 ID만 한 번씩 적습니다. 예시는 ["customer-1"]입니다.',
    )
    questions: list[str] | None = Field(
        default=None, description="확인하거나 제안에 대한 답을 구할 질문 한두 개입니다. 인계할 때는 null입니다.",
    )
    customer_brief: str | None = Field(default=None, description="인계할 때 합의한 내용을 요약합니다. 그 전에는 null입니다.")
    ready_for_ontology: bool | None = Field(
        default=None, description="인계할 때 자료 구조를 검토할 수 있는지 표시합니다. 질문과 제안에서는 null입니다.",
    )
    ready_for_training: Literal[False] | None = Field(default=None, description="인계할 때 false이며 그 전에는 null입니다.")
    open_questions: list[str] = Field(description="고객 확인이 남은 질문 목록입니다. 없으면 []입니다.")
    recommended_track: ConsultationTrack | None = Field(default=None, description="제안·인계에서 선택한 진행 방식입니다.")
    infeasible_requests: list[str] | None = Field(
        default=None,
        description=("현재 자료로 실행할 수 없어 제안 범위에서 빼거나 보류한 고객 요청입니다. "
                     "feasibility_limit이면 한 개 이상 적고, adjustment_reason이 null이거나 added_value이면 []로 둡니다."),
    )
    proposed_direction: str | None = Field(default=None, description="제안할 범위와 조건입니다. 인계할 때 수락받은 제안문을 그대로 씁니다.")
    required_additional_data: list[str] | None = Field(
        default=None,
        description=("좁히거나 보류한 판단을 다시 검토하는 데 필요한 추가 자료를 적습니다. "
                     "원안을 진행할 수 있으면 별도로 확인할 자료를 기록할 수 있습니다. 없으면 []입니다."),
    )
    data_evidence_ids: list[str] | None = Field(
        default=None,
        description='인용한 자료의 artifact_id 목록입니다. 예시는 ["data-profile"]입니다.',
    )
    proposed_grain: str | None = Field(default=None, description="제안·인계에서 고객이 판단할 단위입니다.")
    enrichment_suggestions: list[str] | None = Field(default=None, description="제안·인계에서 자료로 뒷받침되는 보조 활용입니다.")
    adjustment_reason: AdjustmentReason | None = Field(
        default=None,
        description=("null은 원안을 그대로 유지할 때 씁니다. decision_terms.keep_original은 true, "
                     "recommended_track은 predictive_modeling 또는 rule_first, infeasible_requests는 []로 둡니다. "
                     "원안 실행을 막지 않는 미관찰 신호나 추가 확인 자료는 기록할 수 있습니다. "
                     "feasibility_limit은 자료가 부족해 범위를 좁히거나 보류할 때 씁니다. "
                     "infeasible_requests를 채우고 해당 unobserved_signals 또는 required_additional_data를 적습니다. "
                     "added_value는 원안을 유지하고 근거 있는 보조 활용을 한 가지까지 더할 때 씁니다. "
                     "decision_terms.keep_original은 true, infeasible_requests는 []로 둡니다. "
                     "customer_revision은 제안에 대한 고객의 변경 요청을 반영할 때 씁니다."),
    )
    unobserved_signals: list[str] | None = Field(
        default=None,
        description=("인용한 자료에 미확인(not_identified) 또는 전부 결측(all_missing)으로 표시된 신호 ID를 "
                     "중복 없이 적습니다. 원안 실행을 막지 않는 미확인 신호도 기록할 수 있습니다. 없으면 []입니다."),
    )
    decision_terms: DecisionTerms | None = Field(
        default=None,
        description="제안한 조건 객체입니다. 질문에서는 null입니다.",
    )
    accepted_terms: list[Text] | None = Field(default=None, description="제안에서 확인할 조건과 인계에서 수락받은 조건입니다.")
    rejected_terms: list[Text] | None = Field(default=None, description="제안·인계에서 고객이 거절한 조건과 업무입니다.")
    rejected_external_tables: list[Text] | None = Field(default=None, description="제안·인계에서 사용하지 않기로 한 외부 표 ID입니다.")
    excluded_inputs: list[Text] | None = Field(default=None, description="제안·인계에서 뺀 입력의 열 이름이나 표.열 이름입니다.")
    open_hypotheses: list[Text] | None = Field(default=None, description="제안·인계에서 확인과 검증이 남은 가설입니다.")
    data_limitations: list[Text] | None = Field(default=None, description="제안·인계에서 결정이나 확인을 막는 자료의 한계입니다.")


class ConsultationStep(StrictDTO):
    action: Literal["ask_questions", "propose_scope_adjustment", "submit_consultation_handoff"] = Field(
        description="일반 질문은 ask_questions, 정식 제안은 propose_scope_adjustment, 수락 후 인계만 submit_consultation_handoff입니다.",
    )
    payload: ConsultationPayload

    @model_validator(mode="before")
    @classmethod
    def normalize_question_payload(cls, value: object) -> object:
        if not isinstance(value, dict) or value.get("action") != "ask_questions":
            return value
        payload = value.get("payload")
        if not isinstance(payload, dict):
            return value
        empty_scope = {field: None for field in _QUESTION_EMPTY_SCOPE_LISTS if payload.get(field) == []}
        open_questions = payload.get("open_questions")
        return {**value, "payload": {**payload, **empty_scope, "open_questions": [] if open_questions is None else open_questions}}


class PropertyProposal(StrictDTO):
    column: str
    data_type: str
    meaning: str
    availability: Availability = Field(
        description=("값을 사용할 수 있게 된 시점입니다. 등록된 시점을 따릅니다. input에는 static, known_in_advance, "
                     "또는 결정 전에 쓸 수 있다는 근거가 있는 at_event와 after_close를 씁니다. "
                     "unknown과 after_outcome은 input에 쓸 수 없습니다."),
    )
    availability_basis: str | None = Field(
        default=None,
        description=("값을 언제부터 쓸 수 있는지 뒷받침하는 자료나 상담 합의입니다. input이 at_event 또는 after_close이면 "
                     "결정 전 조회 조건을 반드시 적습니다. 예를 들어 전일 마감까지 확정된 값만 사용합니다."),
    )
    role: Literal["key", "input", "outcome", "clock", "metadata"] = Field(
        description=("열의 용도입니다. 결정 전에 쓸 수 있는 값만 input으로 둡니다. 시점 근거가 없는 보조 열은 "
                     "metadata와 unknown으로 두고, 결과 이후에 확정되는 예측 후보는 excluded_inputs에 적습니다."),
    )
    special_values: list[str] | None = None


class EntityProposal(StrictDTO):
    name: str
    meaning: str
    source_artifact_id: str
    source_table_id: str | None = None
    key_columns: list[str]
    available_at_column: str | None
    grain: str | None = None
    source_status: Literal["materialized", "documented", "unavailable"] | None = None
    properties: list[PropertyProposal] | None = None


class RelationshipProposal(StrictDTO):
    left_entity: str
    right_entity: str
    left_columns: list[str]
    right_columns: list[str]
    expected_cardinality: Literal["one_to_one", "one_to_many", "many_to_one", "unknown"]
    status: Literal["validated", "candidate", "unavailable"] | None = None
    evidence: str | None = None
    temporal_condition: str | None = None


_WEATHER_ARCHIVE_DATES = "예보 아카이브는 open_meteo가 2022-01-01부터, gfs_archive가 2021-05-01부터 자료를 제공합니다."


class PublicParametersProposal(StrictDTO):
    country: str | None = Field(
        default=None, pattern=r"^[A-Za-z]{2}$",
        description="public_holidays에 쓸 두 글자 ISO 국가 코드입니다. 예를 들어 KR 또는 US를 씁니다.",
    )
    latitude: float | None = Field(default=None, ge=-90, le=90, description="weather_forecast 대상 지점의 위도(도)입니다.")
    longitude: float | None = Field(default=None, ge=-180, le=180, description="weather_forecast 대상 지점의 경도(도)입니다.")
    date_start: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="조회 범위의 시작일(포함)입니다. YYYY-MM-DD로 씁니다. " + _WEATHER_ARCHIVE_DATES,
    )
    date_end: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="조회 범위의 종료일(포함)입니다. date_start보다 이르지 않은 날짜를 YYYY-MM-DD로 씁니다.",
    )
    macro_series: str | None = Field(
        default=None,
        description="macro_indicator에서 지원하는 ECB 일별 유로 기준 환율 계열입니다. 예를 들어 D.USD.EUR.SP00.A를 씁니다.",
    )
    publication_lag_days: int | None = Field(
        default=None, ge=1, le=30,
        description="macro_indicator에서 관측일 이후 값이 공개됐다고 볼 수 있는 최소 일수입니다. 1~30일로 씁니다.",
    )
    timezone: Text | None = Field(
        default=None, description="서비스 날짜의 기준이 되는 IANA 시간대입니다. 예를 들어 Asia/Seoul 또는 UTC를 씁니다.",
    )
    weather_provider: Literal["gfs_archive", "open_meteo"] | None = Field(
        default=None,
        description=(
            "weather_forecast의 예보 출처입니다. GFS 아카이브는 gfs_archive, Open-Meteo는 open_meteo를 씁니다. "
            + _WEATHER_ARCHIVE_DATES
        ),
    )
    holiday_provider: Literal["nager", "us_opm"] | None = Field(
        default=None,
        description="public_holidays의 휴일 출처입니다. Nager.Date는 nager, 미국 연방 휴일은 us_opm을 쓸 수 있습니다.",
    )
    generic: GenericPublicParameters | None = Field(
        default=None,
        description="generic_public_table의 형식, 출처, 키, 값 열, 가용 시각 설정입니다. 그 외 커넥터는 null로 둡니다.",
    )


_PUBLIC_JOIN_KEY_NAMES = (
    '외부 날짜 키는 public_holidays가 ["calendar_date"], weather_forecast가 ["forecast_target_date"], '
    'macro_indicator가 ["observation_date"]입니다. generic_public_table은 외부 표의 실제 키 열 이름을 씁니다.'
)
_PUBLIC_AUTOMATIC_DATE_JOIN = (
    "내장 커넥터는 left_on과 right_on을 모두 null로 두면 엔티티의 서비스 날짜나 이벤트 날짜에 자동으로 연결합니다."
)


class ExternalReferenceProposal(StrictDTO):
    reference_id: str = Field(description="이 외부 자료를 가리키는 고유 ID입니다.")
    source_artifact_id: str | None = Field(
        default=None,
        description="입력으로 제공된 실제 외부 자료의 프로필 artifact_id만 씁니다. 커넥터 후보나 프로필이 없는 자료는 null입니다.",
    )
    status: Literal["candidate", "joined", "reference_only", "blocked"] = Field(
        description="커넥터로 제안하는 후보는 candidate를 씁니다. joined는 실제 조인과 검증을 마친 외부 자료에만 씁니다.",
    )
    effective_at_column: str | None = Field(
        default=None, description="외부 값이 적용되는 날짜나 시각을 담은 열 이름입니다. 열을 모르면 null로 둡니다.",
    )
    published_at_column: str | None = Field(
        default=None, description="그 판본의 값을 처음 공개하거나 수신한 시각을 담은 열 이름입니다. 열을 모르면 null로 둡니다.",
    )
    join_keys: list[str] = Field(
        description=(
            "외부 자료 쪽 조인 키 목록입니다. " + _PUBLIC_JOIN_KEY_NAMES
            + " 커넥터 후보는 right_on을 그대로 복사하거나 []로 둡니다. " + _PUBLIC_AUTOMATIC_DATE_JOIN
        ),
    )
    rationale: str = Field(description="이 자료가 어떤 판단에 쓰이는지와 조인 가능 여부의 근거를 적습니다.")
    connector: PublicConnector | None = Field(
        default=None,
        description=(
            "지원하는 커넥터인 public_holidays, weather_forecast, macro_indicator, generic_public_table 중 하나를 씁니다. "
            "커넥터를 쓰지 않으면 connector, parameters, base_entity, left_on, right_on은 모두 null입니다."
        ),
    )
    parameters: PublicParametersProposal | None = Field(
        default=None,
        description=(
            "connector를 지정한 경우에만 필요한 조회 설정을 적습니다. 설정이 없으면 null입니다. "
            "generic은 generic_public_table에만 쓰고 다른 커넥터에서는 null로 둡니다."
        ),
    )
    base_entity: str | None = Field(
        default=None,
        description=(
            "커넥터를 붙일 실제 내부 원장의 엔티티 이름입니다. entities에서 source_status가 materialized인 이름을 씁니다. "
            "connector가 null이면 null입니다."
        ),
    )
    left_on: list[str] | None = Field(
        default=None,
        description=(
            'base_entity의 조인 열 이름입니다. 예를 들어 ["service_date"]를 씁니다. right_on과 개수와 순서를 맞춥니다. '
            + _PUBLIC_JOIN_KEY_NAMES + " " + _PUBLIC_AUTOMATIC_DATE_JOIN + " connector가 null이면 null입니다."
        ),
    )
    right_on: list[str] | None = Field(
        default=None,
        description=(
            _PUBLIC_JOIN_KEY_NAMES
            + " left_on과 개수를 맞추고 같은 위치의 열끼리 연결합니다. join_keys에는 right_on을 그대로 쓰거나 []를 씁니다. "
            + _PUBLIC_AUTOMATIC_DATE_JOIN + " connector가 null이면 null입니다."
        ),
    )
    url: Text | None = Field(
        default=None, description="generic_public_table의 공개 파일, API 또는 카탈로그 주소입니다. 그 외에는 null입니다.",
    )
    name: Text | None = Field(default=None, description="generic_public_table의 자료 이름입니다. 그 외에는 null입니다.")
    source_identifiers: list[Text] | None = Field(
        default=None,
        description="generic_public_table의 출처를 식별하는 자료 ID나 별칭을 중복 없이 적습니다. 그 외에는 null입니다.",
    )


class ActionProposal(StrictDTO):
    action_id: str
    entity_name: str
    decision_time: str
    description: str
    target_property: str


class GapProposal(StrictDTO):
    gap_id: str
    description: str
    affected_entities: list[str]
    blocks_decisions: list[str]
    required_source: str
    deployment_only: bool | None = Field(
        default=None, description="과거 검증은 가능하나 실제 업무 적용 전에 필수 확인이 남으면 true, blocks_decisions는 []입니다.",
    )
    resolution: Literal["service_operator"] | None = None
    data_category: OperatorDataCategory | None = None
    join_keys: list[str] | None = None
    required_columns: list[str] | None = None
    required_timestamp_column: str | None = None
    expected_cadence: str | None = None
    reference_id: str | None = None


class ObservationProposal(StrictDTO):
    observation_id: Text
    topic: Text
    summary: Text
    evidence: Text
    kind: Literal["observed", "hypothesis", "quirk", "caveat"]
    related_properties: list[Text]


class OntologyPayload(StrictDTO):
    entities: list[EntityProposal]
    relationships: list[RelationshipProposal]
    open_questions: list[str]
    decision_grain: str | None = None
    external_references: list[ExternalReferenceProposal] | None = None
    actions: list[ActionProposal] | None = None
    gaps: list[GapProposal] | None = None
    excluded_inputs: list[str] | None = None
    observations: list[ObservationProposal] | None = None


class OntologyProposal(StrictDTO):
    action: Literal["propose_ontology", "request_clarification"]
    payload: OntologyPayload


class BlockSetting(StrictDTO):
    name: str
    value: str | bool | int | float | None


class BlockProposal(StrictDTO):
    block_id: str
    settings: list[BlockSetting]
    input_block_ids: list[str]


class ModelDesignPayload(StrictDTO):
    target: str | None
    grain: str | None
    horizon: str | None
    blocks: list[BlockProposal]
    rationale: str
    proposed_action: str | None
    evidence_ids: list[str]


class ModelDesignProposal(StrictDTO):
    action: Literal["propose_plan", "request_clarification", "propose_extension", "diagnostic_only"]
    payload: ModelDesignPayload


class KitchenCandidateDesign(StrictDTO):
    family_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    hypothesis: str = Field(min_length=1)
    target_weakness: str = Field(min_length=1)
    candidate_pipeline_code: str = Field(min_length=1)
    expected_gain_note: str = Field(min_length=1)


class AssessmentPayload(StrictDTO):
    satisfaction: Literal["satisfied", "partially_satisfied", "unsatisfied", "unknown"]
    reason: str
    unknown_items: list[str]


class CustomerAssessment(StrictDTO):
    action: Literal["assess_delivery"]
    payload: AssessmentPayload


class RatedCustomerAssessment(StrictDTO):
    broker: CustomerAssessment
    score: int = Field(ge=0, le=10)
    operational_acceptance: Literal["accepted", "conditionally_accepted", "rejected", "unknown"]
    customer_comment: str = Field(min_length=1)
    priority_fixes: list[str]


class CriterionProposal(StrictDTO):
    criterion_id: str
    verdict: Literal["pass", "fail", "unknown"]
    evidence_ids: list[str]
    reason: str


class EvaluationPayload(StrictDTO):
    criteria: list[CriterionProposal]


class EvaluationProposal(StrictDTO):
    action: Literal["evaluate_delivery"]
    payload: EvaluationPayload


ROLE_DTOS: dict[str, type[StrictDTO]] = {
    "customer_simulator": CustomerTurn,
    "consultation": ConsultationStep,
    "ontology": OntologyProposal,
    "model_design": ModelDesignProposal,
    "customer_assessment": CustomerAssessment,
    "evaluator": EvaluationProposal,
}

_KITCHEN_DTOS = {
    "kitchen_candidate": KitchenCandidateDesign,
    "rated_customer_assessment": RatedCustomerAssessment,
}


def provider_schema(actor: str, *, extended_ontology: bool = True) -> dict:
    dto = _KITCHEN_DTOS[actor] if actor in _KITCHEN_DTOS else ROLE_DTOS[actor]
    schema = dto.model_json_schema()
    if actor == "consultation":
        definitions = schema["$defs"]
        full_payload = schema["properties"]["payload"]
        full_fields = definitions["ConsultationPayload"]["properties"]
        question_fields = {name: full_fields[name].copy() for name in ("source_turn_ids", "questions", "open_questions")}
        questions = question_fields["questions"]
        questions.update(questions.pop("anyOf")[0])
        del questions["default"]
        questions["description"] = "고객에게 확인할 짧은 질문 한두 개입니다."
        definitions["ConsultationQuestions"] = {
            "type": "object",
            "description": "자료 ID를 인용하지 않는 ask_questions 전용입니다.",
            "additionalProperties": False,
            "properties": question_fields,
            "required": list(question_fields),
        }
        schema["properties"]["payload"] = {"anyOf": [full_payload, {"$ref": "#/$defs/ConsultationQuestions"}]}
    if actor == "ontology" and not extended_ontology:
        legacy_fields = {
            "EntityProposal": {"name", "meaning", "source_artifact_id", "key_columns", "available_at_column"},
            "RelationshipProposal": {
                "left_entity", "right_entity", "left_columns", "right_columns", "expected_cardinality",
            },
            "OntologyPayload": {"entities", "relationships", "open_questions"},
        }
        schema["$defs"] = {name: schema["$defs"][name] for name in legacy_fields}
        for name, fields in legacy_fields.items():
            definition = schema["$defs"][name]
            definition["properties"] = {
                field: value for field, value in definition["properties"].items() if field in fields
            }
            definition["required"] = [field for field in definition["required"] if field in fields]

    def normalize(node: dict) -> None:
        if actor == "consultation" and node is not schema:
            node.pop("title", None)
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if node.get("type") == "object":
            properties = node.get("properties")
            if properties is None or node.get("additionalProperties") is not False:
                raise ValueError("Provider schema objects require fixed properties")
            # Old receipts may omit nullable additions. Strict provider responses
            # carry the same fields explicitly, using JSON null when inapplicable.
            for name, prop in properties.items():
                if "default" in prop and prop["default"] is None and {"type": "null"} in prop.get("anyOf", []):
                    del prop["default"]
                    node.setdefault("required", []).append(name)
            if set(node.get("required", ())) != properties.keys():
                raise ValueError("Provider schema properties must all be required")
        for key in ("properties", "$defs"):
            for child in node.get(key, {}).values():
                normalize(child)
        for child in node.get("anyOf", []):
            normalize(child)
        if "items" in node:
            normalize(node["items"])

    normalize(schema)
    return schema


def consultation_revision_schema(schema: dict) -> dict:
    """A counteroffer changes individual fields. The full contract still validates the merged proposal."""
    definitions = schema["$defs"]
    fields = definitions["ConsultationPayload"]["properties"]
    terms = definitions["DecisionTerms"]["properties"]
    editable = [key for key in fields if key not in {
        "source_turn_ids", "questions", "customer_brief", "ready_for_ontology", "ready_for_training",
        "decision_terms", "proposed_direction", "adjustment_reason",
    }]
    editable.extend(f"decision_terms.{key}" for key in terms if key != "original_option")
    # Include typed values accepted by the full proposal in the patch wire format.
    references = {choice["$ref"] for field in terms.values()
                  for choice in field.get("anyOf", [field]) if "$ref" in choice}
    nested = {ref.rsplit("/", 1)[-1] for ref in references}
    array_defs = [key for key in ("DecisionColumn", "AgreedInputTiming") if key in definitions]
    array_items = [{"type": "string"}, *({"$ref": f"#/$defs/{key}"} for key in array_defs)]
    change = {
        "type": "object", "additionalProperties": False, "required": ["field", "value"],
        "properties": {
            "field": {"type": "string", "enum": editable},
            "value": {"anyOf": [
                {"type": kind} for kind in ("string", "number", "boolean", "null")
            ] + [{"type": "array", "items": {"anyOf": array_items}}]
              + [{"$ref": ref} for ref in sorted(references)]},
        },
    }
    revised = {
        "type": "object", "additionalProperties": False,
        "required": ["proposed_direction", "questions", "changes"],
        "properties": {
            "proposed_direction": {"type": "string"},
            "questions": definitions["ConsultationQuestions"]["properties"]["questions"],
            "changes": {"type": "array", "items": change, "description": "변경한 필드만 한 번씩 적습니다. 목록은 수정 후 전체 값입니다."},
        },
    }
    return {
        "type": "object", "additionalProperties": False, "required": ["action", "payload"],
        "$defs": {key: definitions[key] for key in (*array_defs, "ConsultationQuestions", *sorted(nested))},
        "properties": {
            "action": {"type": "string", "enum": ["propose_scope_adjustment", "ask_questions"]},
            "payload": {"anyOf": [revised, {"$ref": "#/$defs/ConsultationQuestions"}]},
        },
    }

def interactive_consultation_schema(schema: dict, *, revision: bool) -> dict:
    """Add evidence to a meaning-based counteroffer without changing archived schemas."""
    from .consultation_intent import Evidence, RevisionEvidence

    properties = schema["properties"]
    definitions = schema["$defs"]
    payload = properties["payload"]
    options = list(payload.get("anyOf", [payload]))
    definitions["ConsultationEndEvidence"] = Evidence.model_json_schema()
    if revision and "properties" in options[0]:
        proof = RevisionEvidence.model_json_schema()
        for name, definition in proof.pop("$defs", {}).items():
            definitions.setdefault(name, definition)
        definitions["ConsultationRevisionEvidence"] = proof
        edit = options[0]
        edit["required"].append("intent")
        edit["properties"]["intent"] = {"$ref": "#/$defs/ConsultationRevisionEvidence"}
        # The role may add a denial but cannot remove it. The host sets source permissions.
        fields = edit["properties"]["changes"]["items"]["properties"]["field"]["enum"]
        fields.remove("decision_terms.approved_public_sources")
        edit["properties"]["changes"]["minItems"] = 1
        definitions["ConsultationRedisplayOffer"] = {
            "type": "object", "additionalProperties": False, "required": ["source_turn_ids"],
            "description": "앞 제안을 그대로 다시 보여 달라는 요청입니다. 새로운 조건이나 수락은 기록하지 않습니다.",
            "properties": {"source_turn_ids": {"type": "array", "items": {"type": "string"},
                                               "minItems": 1, "maxItems": 1}},
        }
        options.append({"$ref": "#/$defs/ConsultationRedisplayOffer"})
        properties["action"]["enum"].append("redisplay_offer")
    properties["action"]["enum"].append("end_consultation")
    properties["payload"] = {"anyOf": [*options, {"$ref": "#/$defs/ConsultationEndEvidence"}]}
    return schema
