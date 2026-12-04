"""Typed, provider-facing proposals. Artifact IDs and state belong to the server."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from harness.contracts.consultation import AdjustmentReason, ConsultationTrack, DecisionTerms, ScopeResponse
from harness.service_ontology.catalog import Availability
from harness.model_lab.candidates.contracts import CandidateDesignTurn as CandidateDesignTurn


PublicConnector = Literal["public_holidays", "weather_forecast", "macro_indicator"]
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


class ConsultationPayload(StrictDTO):
    source_turn_ids: list[str]
    questions: list[str] | None
    customer_brief: str | None
    ready_for_ontology: bool | None
    ready_for_training: Literal[False] | None
    open_questions: list[str]
    recommended_track: ConsultationTrack | None = None
    infeasible_requests: list[str] | None = None
    proposed_direction: str | None = None
    required_additional_data: list[str] | None = None
    data_evidence_ids: list[str] | None = None
    proposed_grain: str | None = None
    enrichment_suggestions: list[str] | None = None
    adjustment_reason: AdjustmentReason | None = None
    unobserved_signals: list[str] | None = None
    decision_terms: DecisionTerms | None = None


class ConsultationStep(StrictDTO):
    action: Literal["ask_questions", "propose_scope_adjustment", "submit_consultation_handoff"]
    payload: ConsultationPayload


class PropertyProposal(StrictDTO):
    column: str
    data_type: str
    meaning: str
    availability: Availability
    availability_basis: str | None = None
    role: Literal["key", "input", "outcome", "clock", "metadata"]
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


class PublicParametersProposal(StrictDTO):
    country: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    date_start: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    date_end: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    macro_series: str | None = None
    publication_lag_days: int | None = Field(default=None, ge=1, le=30)


class ExternalReferenceProposal(StrictDTO):
    reference_id: str
    source_artifact_id: str | None = None
    status: Literal["candidate", "joined", "reference_only", "blocked"]
    effective_at_column: str | None = None
    published_at_column: str | None = None
    join_keys: list[str]
    rationale: str
    connector: PublicConnector | None = None
    parameters: PublicParametersProposal | None = None
    base_entity: str | None = None
    left_on: list[str] | None = None
    right_on: list[str] | None = None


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
    resolution: Literal["service_operator"] | None = None
    data_category: OperatorDataCategory | None = None
    join_keys: list[str] | None = None
    required_columns: list[str] | None = None
    required_timestamp_column: str | None = None
    expected_cadence: str | None = None
    reference_id: str | None = None


class OntologyPayload(StrictDTO):
    entities: list[EntityProposal]
    relationships: list[RelationshipProposal]
    open_questions: list[str]
    decision_grain: str | None = None
    external_references: list[ExternalReferenceProposal] | None = None
    actions: list[ActionProposal] | None = None
    gaps: list[GapProposal] | None = None
    excluded_inputs: list[str] | None = None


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
