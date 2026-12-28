"""Fixed public diagnostics for archive freeze selection; never evaluation evidence."""
from __future__ import annotations

# Public messages are app literals. Do not interpolate a response, an error
# message, an observation, a path, or any private request/evidence hash.
_FREEZE_MESSAGES = {
    "archive_freeze_wire_invalid": "동결 선택 응답의 JSON 또는 등록된 입력 형식을 검증하지 못했어요.",
    "archive_freeze_boundary_rejected": "동결 선택 응답이 출력 안전 검사를 통과하지 못했어요.",
    "archive_freeze_evidence_invalid": "동결 선택 응답과 원래 연구 요청의 일치 근거를 확인하지 못했어요.",
    "archive_freeze_transport_unsettled": "동결 선택에 대한 원래 요청과 결합된 응답을 확인하지 못했어요.",
    "archive_freeze_timed_out": "허용된 시간 안에 동결 선택 응답을 확인하지 못했어요.",
    "archive_freeze_choice_invalid": "동결 선택이 이미 측정한 후보와 등록 비교 규칙의 조건에 맞지 않아요.",
    "archive_freeze_unverified": "동결 선택을 검증하지 못했어요.",
}
_TRANSPORT_REASONS = frozenset({
    "archive_freeze_wire_invalid", "archive_freeze_boundary_rejected",
    "archive_freeze_evidence_invalid", "archive_freeze_transport_unsettled",
    "archive_freeze_timed_out",
})
_CONTROLLER_REASONS = {
    "archive_invalid_choice": "archive_freeze_choice_invalid",
    "archive_invalid_role_response": "archive_freeze_wire_invalid",
    "archive_role_boundary_violation": "archive_freeze_boundary_rejected",
    "archive_relay_evidence_invalid": "archive_freeze_evidence_invalid",
    "archive_transport_failed": "archive_freeze_transport_unsettled",
}


def archive_freeze_failure_reason(research, transport):
    """Map the actual last freeze outcome and relay category to a fixed code.

    The controller's attempt history stays private; only the mapped reason
    can be projected. This function cannot grant a freeze or retry.
    """
    if research.status == "freeze_selected":
        # Defensive failure only if a nominal selection lacks usable evidence.
        return "archive_freeze_choice_invalid"
    attempts = research.attempts
    last = attempts[-1] if attempts else None
    if type(last) is not dict or last.get("phase") != "freeze" or last.get("outcome") != "stopped":
        return "archive_freeze_unverified"
    code = last.get("error")
    if type(code) is not str:
        return "archive_freeze_unverified"
    if code == "archive_transport_failed":
        observed = transport.freeze_failure_reason
        if type(observed) is str and observed in _TRANSPORT_REASONS:
            return observed
    return _CONTROLLER_REASONS.get(code, "archive_freeze_unverified")


def public_archive_freeze_stop(state):
    """Project only the fixed terminal diagnostic, never a permission or score."""
    if (type(state) is not dict or state.get("status") != "failed"
            or state.get("assessment_stage") != "freeze" or state.get("assessment_status") != "freeze_invalid"):
        return None
    reason = state.get("assessment_reason")
    if type(reason) is not str or reason not in _FREEZE_MESSAGES:
        reason = "archive_freeze_unverified"
    return {"stage": "freeze", "status": "freeze_invalid", "reason": reason,
            "message": "모델 동결 선택 단계: " + _FREEZE_MESSAGES[reason]
                + " 이미 사용한 실행 권한은 다시 쓰지 않아요."}
