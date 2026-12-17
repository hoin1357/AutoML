"""One role choice about a frozen candidate, never a scorer or training loop."""

from typing import Annotated, Literal

from pydantic import Field

from harness import _llm_json
from harness.contracts.common import Contract

from .context import RoleContext
from .injection_guard import validate_output
from .release import canonical_json
from .transport import APITransport, send_attempt


# The assembler, not the customer or dataset, generates these opaque identifiers.
CandidateID = Annotated[str, Field(pattern=r"^candidate-[0-9a-f]{24}$")]
Action = Literal["evaluate_frozen", "hold", "report", "separate_study"]


class PreHoldoutContext(Contract):
    phase: Literal["after_confirmation"] = "after_confirmation"
    candidate_id: CandidateID
    confirmation_passed: bool


class PreHoldoutDecision(Contract):
    action: Action
    candidate_id: CandidateID
    reason: Annotated[str, Field(min_length=1, max_length=400)]


_INSTRUCTION = """확인 평가가 끝났다. 합의된 연구 범위 안에서 다음 행동을 하나 고르고 그 이유를 짧게 쓴다.
evaluate_frozen은 확인을 통과한 바로 그 동결 후보에 한해 독립 평가를 한 번 요청한다. 통과가 실행 의무는 아니다.
hold는 평가 없이 보류, report는 평가 없이 현재까지 보고, separate_study는 별도 연구를 제안만 한다.
어느 선택이든 주어진 후보 ID를 그대로 쓴다. 독립 결과는 아직 없으며 같은 확인 자료로 재설계하지 않는다."""


def _packet(context):
    # A stored object or model_copy(update=...) is not itself proof of validation.
    return PreHoldoutContext.model_validate(context.model_dump(mode="json"))


def validate_pre_holdout_decision(context: PreHoldoutContext, raw: dict) -> dict:
    """Validate a reply or receipt against the exact candidate; never request work."""
    context = _packet(context)
    choice = PreHoldoutDecision.model_validate(raw)
    if (choice.candidate_id != context.candidate_id or not choice.reason.strip()
            or (choice.action == "evaluate_frozen" and not context.confirmation_passed)):
        raise ValueError("Decision does not match the frozen candidate and phase.")
    result = choice.model_dump(mode="json")
    validate_output(result, _INSTRUCTION)
    return result


def request_pre_holdout_decision(transport: APITransport | None, context: PreHoldoutContext) -> tuple[dict | None, str]:
    """Issue at most one metered request. No reply means no authority to evaluate."""
    if transport is None:
        return None, "not_available"
    try:
        context = _packet(context)
        schema = PreHoldoutDecision.model_json_schema()
        schema["properties"]["candidate_id"]["enum"] = [context.candidate_id]
        if not context.confirmation_passed:
            schema["properties"]["action"]["enum"].remove("evaluate_frozen")
        role = RoleContext(
            (("system", _INSTRUCTION), ("user", canonical_json(context.model_dump(mode="json")))),
            "pre_holdout_decision", "PreHoldoutDecision", canonical_json(schema),
            timeout_seconds=90, max_output_tokens=1024,
        )
    except (AttributeError, TypeError, ValueError):
        return None, "invalid_evidence"
    try:
        result = send_attempt(transport, role)
    except Exception as error:
        if getattr(error, "host_stop", False):
            raise
        return None, getattr(error, "budget_status", None) or "unavailable"
    if result.status != "completed":
        return None, result.status
    if transport.live and (result.input_tokens is None or result.output_tokens is None):
        return None, "usage_unconfirmed"
    try:
        if len(result.output.encode("utf-8")) > 4096:
            return None, "invalid_decision"
        return validate_pre_holdout_decision(context, _llm_json.loads(result.output)), "completed"
    except (ValueError, TypeError):
        return None, "invalid_decision"
