"""One optional evidence-bound research recommendation, never an executor."""

from math import isfinite
import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from harness import _llm_json
from harness.broker import APITransport, RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import send_attempt
from harness.contracts.common import Contract


DecisionPhase = Literal["confirmation", "holdout", "input_review"]
DecisionAction = Literal[
    "close_current_study", "request_new_information", "recommend_separate_study", "recommend_scoped_use",
]
EvidenceKind = Literal["study_status", "diagnostic", "metric_summary", "data_coverage", "constraint"]

# A known dictionary, not free-form column names, residuals, gate IDs, or prose.
_CODES: dict[str, tuple[EvidenceKind, str]] = {
    "assessment_completed": ("study_status", "bool"),
    "assessment_passed": ("study_status", "bool"),
    "primary_metric_available": ("diagnostic", "bool"),
    "baseline_improvement_observed": ("diagnostic", "bool"),
    "leakage_checks_passed": ("diagnostic", "bool"),
    "reproducibility_passed": ("diagnostic", "bool"),
    "candidate_primary_score": ("metric_summary", "numeric"),
    "baseline_primary_score": ("metric_summary", "numeric"),
    "baseline_gain": ("metric_summary", "numeric"),
    "recall": ("metric_summary", "rate"),
    "miss_rate": ("metric_summary", "rate"),
    "false_alarm_rate": ("metric_summary", "rate"),
    "data_coverage_incomplete": ("data_coverage", "bool"),
    "required_inputs_unavailable": ("data_coverage", "bool"),
    "operational_conditions_pending": ("constraint", "bool"),
}
_EVIDENCE_ID = re.compile(r"(?:confirmation|holdout|input_review)\.[a-z_]{1,48}")
_ASSESSMENT_PASS = re.compile(r"평가(?:를|는)?\s*통과(?:했|하였|합니다)|\bpassed (?:the )?(?:assessment|evaluation)\b", re.I)
_APPROVAL_CLAIM = re.compile(
    r"(?:즉시|바로|자동으로)\s*(?:배포|도입|실행|출시)|(?:배포|도입|운영)\s*(?:가|을|는)?\s*"
    r"(?:승인됐|승인되었|승인합니다|확정됐|허가됐)|(?:배포|도입|운영)하세요"
    r"|\b(?:deployment|rollout|use)\s+(?:is |was )?(?:approved|authorized)\b"
    r"|\b(?:automatically|immediately)\s+(?:deploy|roll out|launch|train)\b",
    re.I,
)
_UNSUPPORTED_NUMBER = re.compile(r"퍼센트|백분율|\bpercent(?:age)?\b", re.I)
_MAX_RESPONSE_BYTES = 4096
_INSTRUCTION = """사후 연구 판단을 돕는 역할이다. 받은 증거에만 근거해 담당자에게 제안할 수 있는 다음 방향을 하나 선택한다.
close_current_study는 기존 결과를 보존하고 이 연구를 마무리한다는 뜻이다.
request_new_information은 무엇을 더 확인하면 좋을지 제안한다. 기록되지 않은 부족한 항목을 이미 확인했다고 쓰지 않는다.
recommend_separate_study는 다른 질문이나 조건을 별도 동의 후 검토하는 제안이다. 현재 연구의 기준을 바꾸거나 평가를 다시 열지 않는다.
recommend_scoped_use는 독립 평가 통과와 운영 요건 충족이 명시된 경우에만, 기존 범위 안에서 제한적 활용을 검토하자는 제안이다.
임의로 사용, 배포, 결제, 외부 조회, 학습 재시작을 승인하거나 실행하지 않는다. 평가를 안 했으면 결과를 추정하지 않는다.
reason에는 선택의 이유를 한국어 한두 문장으로 쓴다. 수치, 원본, 개인 식별자, 분석 코드와 새 평가 판정을 쓰지 않는다.
evidence_refs에는 실제로 참고한 증거 아이디를 중복 없이 적는다. 근거가 없는 현황을 사실로 쓰지 않는다."""


class StudyDecisionEvidence(Contract):
    evidence_id: str = Field(min_length=4, max_length=62)
    kind: EvidenceKind
    code: str = Field(min_length=1, max_length=48)
    value: int | float | bool | None = None

    @model_validator(mode="after")
    def bounded_fact(self):
        if not _EVIDENCE_ID.fullmatch(self.evidence_id) or self.evidence_id.split(".", 1)[1] != self.code:
            raise ValueError("Evidence ID is not a canonical phase and code.")
        spec = _CODES.get(self.code)
        if not spec or spec[0] != self.kind:
            raise ValueError("Evidence code does not belong to the allowed fact kind.")
        if spec[1] == "bool":
            if type(self.value) is not bool:
                raise ValueError("Evidence fact requires an observed boolean.")
        elif (type(self.value) not in (int, float) or not -1e12 <= self.value <= 1e12
              or not isfinite(self.value) or (spec[1] == "rate" and not 0 <= self.value <= 1)):
            raise ValueError("Evidence measure is outside the finite aggregate range.")
        return self


class StudyDecisionInput(Contract):
    phase: DecisionPhase
    evidence: list[StudyDecisionEvidence] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def consistent_snapshot(self):
        facts = self.facts()
        if len(facts) != len(self.evidence) or any(
            item.evidence_id != f"{self.phase}.{item.code}" for item in self.evidence
        ):
            raise ValueError("Evidence IDs must be unique and bound to this phase.")
        if self.phase == "input_review":
            if any(item.kind != "data_coverage" for item in self.evidence) or not any(facts.values()):
                raise ValueError("Input review requires an observed input deficiency, not evaluation evidence.")
        else:
            completed, passed = facts.get("assessment_completed"), facts.get("assessment_passed")
            if completed is None or (completed and passed is None) or (not completed and passed is True):
                raise ValueError("Assessment status is incomplete or inconsistent.")
            if self.phase == "confirmation" and (passed is True or "operational_conditions_pending" in facts):
                raise ValueError("Eligible confirmation goes to holdout before a study decision.")
            if not completed and any(item.kind == "metric_summary" for item in self.evidence):
                raise ValueError("An incomplete assessment has no score evidence.")
        return self

    def facts(self):
        return {item.code: item.value for item in self.evidence}

    def can_recommend_use(self):
        facts = self.facts()
        return (self.phase == "holdout" and facts.get("assessment_completed") is True
                and facts.get("assessment_passed") is True and facts.get("operational_conditions_pending") is False)


class StudyDecision(Contract):
    action: DecisionAction
    reason: str = Field(min_length=8, max_length=220)
    evidence_refs: list[str] = Field(min_length=1, max_length=8)

    @field_validator("reason")
    @classmethod
    def safe_reason(cls, value):
        # Measurements and approval belong to the host, not model prose.
        if (value != value.strip() or not any(ch.isalpha() for ch in value)
                or any(not (ch.isalpha() or ch in " .,;!?·-'’()") for ch in value)
                or _APPROVAL_CLAIM.search(value) or _UNSUPPORTED_NUMBER.search(value)):
            raise ValueError("Reason must be plain guidance with no score or authority claim.")
        return value

    @field_validator("evidence_refs")
    @classmethod
    def canonical_refs(cls, values):
        if len(values) != len(set(values)) or any(not _EVIDENCE_ID.fullmatch(item) for item in values):
            raise ValueError("Invalid evidence references.")
        return values


# Model-selected references can choose a grounded explanation; they cannot
# insert instructions, a threshold change, or a new measured claim.
_REASON_FACTS = {
    "baseline_improvement_observed": (
        "기존 비교 기준보다 개선됐다는 근거를 확인하지 못했습니다.",
        "기존 비교 기준보다 개선된 점은 확인했습니다.",
    ),
    "primary_metric_available": (
        "합의한 주요 지표의 결과가 확인되지 않았습니다.",
        "합의한 주요 지표의 결과는 확인했습니다.",
    ),
    "leakage_checks_passed": (
        "정보 사용 조건 검사에서 해결할 점이 남았습니다.",
        "정보 사용 조건 검사는 통과했습니다.",
    ),
    "reproducibility_passed": (
        "결과가 다시 나오는지 확인하지 못했습니다.",
        "결과가 다시 나오는지는 확인했습니다.",
    ),
    "data_coverage_incomplete": (
        "자료 범위에 부족이 있다는 결과는 기록되지 않았습니다.",
        "필요한 범위에 자료가 부족하다는 점을 확인했습니다.",
    ),
    "required_inputs_unavailable": (
        "필수 입력이 빠졌다고 확인되지 않았습니다.",
        "필요한 입력을 확보하지 못했습니다.",
    ),
}


def _unapproved_reason(packet: StudyDecisionInput, decision: StudyDecision) -> str:
    facts = packet.facts()
    if packet.phase == "input_review":
        lead = "현재 입력 조건으로는 이 연구의 모형을 업무에 사용하도록 권하지 않습니다."
    elif not facts.get("assessment_completed"):
        lead = "평가를 마치지 못해 이 연구의 모형을 업무에 사용할 근거가 없습니다."
    elif not facts.get("assessment_passed"):
        assessment = "확인 평가" if packet.phase == "confirmation" else "독립 평가"
        lead = f"{assessment} 기준을 충족하지 못해 이 연구의 모형을 업무에 사용하도록 권하지 않습니다."
    elif facts.get("operational_conditions_pending") is True:
        lead = "독립 평가 기준은 충족했지만 운영 조건이 남아 이 연구의 모형을 업무에 사용하도록 권하지 않습니다."
    else:
        lead = "운영 조건 충족 여부를 확인하지 못해 이 연구의 모형을 업무에 사용하도록 권하지 않습니다."

    by_id = {item.evidence_id: item for item in packet.evidence}
    for reference in decision.evidence_refs:
        item = by_id[reference]
        if item.code in _REASON_FACTS:
            return f"{lead} {_REASON_FACTS[item.code][int(item.value)]}"
    return lead


def validate_study_decision(packet: StudyDecisionInput, decision_dict: dict) -> StudyDecision:
    """Revalidate a saved selection against its exact evidence without contacting a model."""
    packet = StudyDecisionInput.model_validate(packet.model_dump(mode="json"))
    decision = StudyDecision.model_validate(decision_dict)
    allowed = {item.evidence_id for item in packet.evidence}
    if not set(decision.evidence_refs) <= allowed:
        raise ValueError("Decision references unknown evidence.")
    if (decision.action == "recommend_scoped_use" and
            (not packet.can_recommend_use() or "holdout.assessment_passed" not in decision.evidence_refs)):
        raise ValueError("Scoped-use advice requires a passed holdout and no pending conditions.")
    if packet.facts().get("assessment_passed") is not True and _ASSESSMENT_PASS.search(decision.reason):
        raise ValueError("Decision asserts an assessment result that was not verified.")
    validate_output(decision.model_dump(), _INSTRUCTION)
    if not packet.can_recommend_use():
        # This validated result is what both the live report builder and the
        # saved-advice recovery path publish. Raw proposal prose stays out.
        decision = StudyDecision.model_validate({
            **decision.model_dump(), "reason": _unapproved_reason(packet, decision),
        })
    return decision


def request_study_decision(transport: APITransport | None, packet: StudyDecisionInput) -> tuple[dict | None, str]:
    """Submit one isolated role message; failed advice never fabricates a decision or a score."""
    if transport is None:
        return None, "not_available"
    try:
        # Do not trust a pydantic copy with unchecked updates or a changed list.
        packet = StudyDecisionInput.model_validate(packet.model_dump(mode="json"))
        payload = packet.model_dump(mode="json")
        validate_output(payload, "")
        allowed = {item.evidence_id for item in packet.evidence}
        schema = StudyDecision.model_json_schema()
        schema["properties"]["evidence_refs"]["items"]["enum"] = sorted(allowed)
        if not packet.can_recommend_use():
            schema["properties"]["action"]["enum"].remove("recommend_scoped_use")
        role = RoleContext(
            (("system", _INSTRUCTION), ("user", canonical_json(payload))),
            "study_decision", "StudyDecision", canonical_json(schema), timeout_seconds=90, max_output_tokens=2048,
        )
    except (AttributeError, TypeError, ValueError):
        return None, "invalid_evidence"

    try:
        response = send_attempt(transport, role)
        if response.status != "completed":
            return None, response.status
        if len(response.output.encode("utf-8")) > _MAX_RESPONSE_BYTES:
            return None, "invalid_decision"
        decision = validate_study_decision(packet, _llm_json.loads(response.output))
        return decision.model_dump(mode="json"), "completed"
    except (TypeError, ValueError):
        return None, "invalid_decision"
    except Exception as error:
        # Cancellation remains a host decision; an optional role cannot suppress it.
        if status := getattr(error, "budget_status", None):
            return None, status
        if getattr(error, "host_stop", False):
            raise
        return None, "unavailable"
