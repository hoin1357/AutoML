"""Diagnostic-only source admission status, with a fixed public vocabulary.

The existing journal reason column can hold either its original bounded
reason code or the canonical, bounded evaluator failure envelope. No schema
migration, source authorization, unstructured exception text, or new retry.
"""
from __future__ import annotations

from ._artifact_io import json_bytes
from ._llm_json import loads

_ARCHIVE_FAILURE_VERSION = "archive-admission-acquisition-failure.v1"
_COMBINED_FAILURE_VERSION = "combined-admission-acquisition-failure.v1"
_GENERIC_ACQUIRE_CODES = frozenset({
    "evaluator_acquire_failed", "evaluator_protocol_failed", "evaluator_response_lost",
    "evaluator_response_timeout", "evaluator_unavailable",
})
_ACQUIRE_MESSAGES = {
    "archive_acquire_metadata_rejected": "승인된 원본의 메타데이터와 연구 계획의 일치 조건을 검증하지 못했어요.",
    "archive_acquire_preflight_failed": "원본 취득 전 기술 검사를 완료하지 못했어요.",
    "archive_acquire_deadline_exhausted": "원래 승인한 시간 한도 내에 원본 취득을 완료할 수 없었어요.",
    "archive_acquire_reservation_failed": "원본에 대한 일회 취득 권한을 확인하거나 예약하지 못했어요.",
    "archive_acquire_fetch_http": "승인된 제공처에서 원본 다운로드 요청에 정상적으로 응답하지 않았어요.",
    "archive_acquire_fetch_timeout": "승인된 원본 다운로드의 허용 시간이 지났어요.",
    "archive_acquire_fetch_failed": "승인된 원본의 다운로드를 완료하지 못했어요.",
    "archive_acquire_fetch_transport": "승인된 원본 다운로드 연결을 확인하지 못했어요.",
    "archive_acquire_fetch_contract": "원본 다운로드의 승인된 제공처 또는 응답 조건을 검증하지 못했어요.",
    "archive_acquire_body_protocol": "평가자에게 전달된 원본 자료의 형식이나 전송 조건을 검증하지 못했어요.",
    "archive_acquire_normalization_header": "원본 열 이름 또는 헤더 구조가 문서로 등록한 입력 계약과 일치하지 않았어요.",
    "archive_acquire_normalization_encoding": "원본 문자 인코딩을 등록한 입력 계약으로 해석하지 못했어요.",
    "archive_acquire_normalization_shape": "원본 행·열 구조 또는 입력 자료 규모가 등록한 기술 한도와 맞지 않았어요.",
    "archive_acquire_normalization_checksum": "원본 원문 또는 정규화 자료의 등록된 식별값을 확인하지 못했어요.",
    "archive_acquire_normalization_format": "원본 표기 형식을 등록한 입력 계약으로 해석하지 못했어요.",
    "archive_acquire_normalization_failed": "등록한 입력 계약으로 원본을 정규화하지 못했어요.",
    "archive_acquire_date_invalid": "기록된 관측 날짜가 등록한 날짜 형식 또는 시간순 연구 범위와 맞지 않았어요.",
    "archive_acquire_date_format_invalid": "원본의 관측 날짜를 등록한 날짜 표기법으로 읽을 수 없었어요.",
    "archive_acquire_date_coverage_invalid": "날짜 표기법은 맞지만 문서에 등록된 관측 기간 밖의 날짜가 있었어요.",
    "archive_acquire_identity_invalid": "등록한 관측 단위의 식별 조건을 검증하지 못했어요.",
    "archive_acquire_partition_shape": "등록한 기간으로 나눈 자료가 필요한 행 수 또는 구조 조건을 충족하지 않았어요.",
    "archive_acquire_partition_invalid": "등록한 탐색·확인·최종 자료의 분리 조건을 검증하지 못했어요.",
    "archive_acquire_search_numeric_invalid": "탐색에 사용할 자료가 등록한 수치 입력 조건을 충족하지 않았어요.",
    "archive_acquire_partition_failed": "등록한 시간순 자료 분리를 완료하지 못했어요.",
    "archive_acquire_seal_failed": "평가자 전용 원본 보호 처리를 확인하지 못했어요.",
    "archive_acquire_storage_failed": "원본 취득 근거를 안전하게 저장하지 못했어요.",
    "archive_acquire_commit_unconfirmed": "원본 취득 원장의 확정을 확인하지 못했어요.",
    "archive_acquire_release_failed": "확정한 탐색 자료를 연구 실행기에 전달하거나 검증하지 못했어요.",
    "archive_acquire_ipc_failed": "독립 평가자와 원본 취득 결과의 통신을 확인하지 못했어요.",
    "evaluator_acquire_failed": "독립 평가자가 원본 취득을 완료하지 못했어요.",
    "evaluator_protocol_failed": "독립 평가자의 원본 취득 응답을 검증하지 못했어요.",
    "evaluator_response_lost": "독립 평가자의 원본 취득 응답이 확인되지 않았어요.",
    "evaluator_response_timeout": "독립 평가자의 원본 취득 응답 시간이 지났어요.",
    "evaluator_unavailable": "독립 평가자의 원본 취득 연결을 확인하지 못했어요.",
}
# The shared mechanical messages have identical meaning on both paths.
# Static split diagnostics are distinct from retrospective calendar windows.
_COMBINED_MESSAGES = {
    "combined_acquire_" + k: _ACQUIRE_MESSAGES["archive_acquire_" + k] for k in (
        "metadata_rejected", "preflight_failed", "deadline_exhausted", "reservation_failed",
        "fetch_http", "fetch_timeout", "fetch_transport", "fetch_contract", "fetch_failed",
        "normalization_header", "normalization_encoding", "normalization_shape", "normalization_checksum",
        "normalization_format", "normalization_failed", "seal_failed", "storage_failed",
        "commit_unconfirmed", "ipc_failed")
}
_COMBINED_MESSAGES.update({
    "combined_acquire_partition_identity": "등록한 관측 식별자 또는 그룹 키가 비어 있거나, 고유해야 할 관측 식별자가 중복됐어요.",
    "combined_acquire_partition_overlap": "동일한 원본 행이 개발 자료와 평가 자료 양쪽에 포함되어 분할을 중단했어요.",
    "combined_acquire_partition_shape": "지정한 분할로 필요한 최소 행 수 또는 자료 구조를 확보하지 못했어요.",
    "combined_acquire_partition_schema": "원본 열이나 행을 등록한 분할 계약에 따라 읽거나 보존하지 못했어요.",
    "combined_acquire_partition_failed": "계획에 지정한 개발 자료와 평가 자료의 분리를 완료하지 못했어요.",
    "combined_acquire_release_failed": "평가자 응답에 포함된 개발 자료를 전달하거나 검증하지 못했어요.",
})
_LEDGER_MESSAGES = {
    "unattempted": "이 원본 취득 원장에는 취득 예약이 확인되지 않았어요.",
    "reserved": "원본 취득이 예약되었고 완료 여부는 확인되지 않았어요.",
    "closed_without_receipt": "원본 취득 원장이 확정 영수증 없이 종료됐어요.",
    "committed": "원본 취득 영수증은 확정됐어요. 이것은 모델 평가의 완료를 의미하지 않아요.",
    "unknown": "원본 취득 원장의 상태는 확인되지 않았어요.",
}
# Existing planning/runtime codes are already app-authored: expose only
# these known codes and never a raw LLM reason, exception or path.
_PLAN_MESSAGES = {
    "invalid_combined_plan_schema": "분할 계획 응답의 입력 형식이 등록된 계획 계약과 맞지 않았어요.",
    "combined_unknown_target": "분할 계획이 문서로 확인된 분석 대상을 지정하지 않았어요.",
    "combined_undocumented_grain": "관측 단위가 문서로 확인된 기준과 일치하지 않았어요.",
    "combined_undocumented_group": "분할 그룹이 문서로 확인된 기준과 일치하지 않았어요.",
    "combined_position_independence_unverified": "독립 관측 근거가 확인되지 않아 행 위치 기반 분할을 확정하지 못했어요.",
    "combined_scope_group_identity_conflict": "현재 평가 도구는 같은 열을 관측 식별자와 분할 그룹으로 동시에 사용할 수 없어요.",
    "combined_scope_composite_grain_unsupported": "현재 평가 도구가 지정한 복합 관측 식별 조건을 지원하지 않아요.",
    "combined_scope_composite_group_unsupported": "현재 평가 도구가 지정한 복합 분할 그룹 조건을 지원하지 않아요.",
    "invalid_archive_plan_schema": "시간순 연구 계획 응답이 등록된 입력 계약에 맞지 않았어요.",
    "archive_undocumented_date": "문서로 확인된 관측 날짜 조건을 지정하지 않았어요.",
    "archive_undocumented_target": "문서로 확인된 분석 대상을 지정하지 않았어요.",
    "archive_undocumented_feature": "문서로 확인된 입력 조건을 지정하지 않았어요.",
    "archive_undocumented_grain": "문서로 확인된 관측 단위를 지정하지 않았어요.",
    "archive_coverage_unavailable": "문서로 확인된 관측 기간 범위가 부족해 시간순 연구 계획을 확정하지 못했어요.",
    "archive_window_capacity_impossible": "문서로 확인된 관측 단위에서는 지정한 기간에 필요한 최소 자료 수를 확보할 수 없어요.",
    "archive_window_outside_coverage": "지정한 연구 기간이 문서로 확인된 관측 기간과 일치하지 않았어요.",
    "archive_plan_boundary_violation": "연구 계획 응답이 출력 안전 검사를 통과하지 못했어요.",
    "combined_plan_boundary_violation": "연구 계획 응답이 출력 안전 검사를 통과하지 못했어요.",
    "archive_relay_evidence_invalid": "연구 계획과 원래 요청의 일치 근거를 확인하지 못했어요.",
    "combined_relay_evidence_invalid": "연구 계획과 원래 요청의 일치 근거를 확인하지 못했어요.",
    "research_budget_exhausted": "승인된 연구 호출 수 또는 시간 한도 안에 실행 가능한 계획을 확정하지 못했어요.",
    "plan_recovery_exhausted": "허용된 계획 작성 횟수 안에 실행 가능한 계획을 확정하지 못했어요.",
    "transport_failed": "연구 계획 응답을 확인하지 못했어요.",
    "timeout": "연구 계획 응답 시간이 지났어요.",
    "unavailable": "연구 계획 응답 연결을 확인하지 못했어요.",
    "rejected": "연구 계획 응답을 검증하지 못했어요.",
    "evidence_invalid": "연구 계획 응답의 일치 근거를 확인하지 못했어요.",
    "boundary_violation": "연구 계획 응답이 출력 안전 검사를 통과하지 못했어요.",
    "planning_start_failed": "승인된 연구 계획 요청을 시작하지 못했어요.",
    "planning_failed": "승인된 연구 계획 처리를 완료하지 못했어요.",
    "acquiring_failed": "원본 취득을 완료하지 못했어요. 세부 실패 조건은 확인되지 않았어요.",
    "staging_failed": "탐색 자료의 연구 실행 준비를 완료하지 못했어요.",
    "interrupted": "실행이 중단되어 원래 접수를 완료하지 못했어요.",
}
_LEGACY_REASONS = frozenset(_PLAN_MESSAGES) | {"deferred", "cancelled"}


def _validated_envelope(value, *, archive):
    # Import lazily; the unchanged v1/v2 route has no dependency on an
    # archive evaluator process. These constants are the IPC contract, not
    # a vocabulary supplied by a model, client, or stored exception string.
    from .evaluator_failure import (ARCHIVE_ACQUIRE_ERROR_CODES, COMBINED_ACQUIRE_ERROR_CODES,
        ARCHIVE_SOURCE_LEDGER_STATES, EvaluatorProcessFailure)
    fields={"status","stage","error_code","ledger_status","failure_receipt_recorded","retry_permitted"}
    if (type(value) is not dict or set(value)!=fields or value["status"]!="failed" or value["stage"]!="acquire"
            or type(value["error_code"]) is not str
            or value["error_code"] not in ((ARCHIVE_ACQUIRE_ERROR_CODES|_GENERIC_ACQUIRE_CODES) if archive else COMBINED_ACQUIRE_ERROR_CODES)
            or type(value["ledger_status"]) is not str or value["ledger_status"] not in ARCHIVE_SOURCE_LEDGER_STATES
            or type(value["failure_receipt_recorded"]) is not bool or value["retry_permitted"] is not False):
        return None
    checked=EvaluatorProcessFailure.from_envelope(value,"acquire")
    if checked.envelope()!=value:
        return None
    return value


def _acquisition_journal_reason(error, *, archive):
    """Return the exact checked diagnostic envelope as a canonical reason.

    This persists only the app's finite IPC categories in the existing reason
    column. Unstructured exceptions, other stages and unknown combinations
    do not yield a diagnostic that claims an observed custody state.
    """
    from .evaluator_failure import EvaluatorProcessFailure
    if type(error) is not EvaluatorProcessFailure or error.stage!="acquire":
        return "acquiring_failed"
    envelope=_validated_envelope(error.envelope(), archive=archive)
    if envelope is None:
        return "acquiring_failed"
    version = _ARCHIVE_FAILURE_VERSION if archive else _COMBINED_FAILURE_VERSION
    return json_bytes({"schema_version":version,"failure":envelope}).decode("utf-8")


def archive_acquisition_journal_reason(error):
    return _acquisition_journal_reason(error, archive=True)


def combined_acquisition_journal_reason(error):
    return _acquisition_journal_reason(error, archive=False)


def public_admission_reason(status, reason, *, archive=False):
    """Return only a safe reason and optional exact technical detail."""
    version = _ARCHIVE_FAILURE_VERSION if archive else _COMBINED_FAILURE_VERSION
    if status=="failed" and type(reason) is str and reason.startswith("{") and len(reason)<=1024:
        try:
            doc=loads(reason)
            if (type(doc) is dict and set(doc)=={"schema_version","failure"}
                    and doc["schema_version"]==version
                    and json_bytes(doc).decode("utf-8")==reason):
                value=_validated_envelope(doc["failure"],archive=archive)
                if value is not None:
                    code=value["error_code"]
                    ledger=value["ledger_status"]
                    messages = _ACQUIRE_MESSAGES if archive else _COMBINED_MESSAGES
                    message=(messages.get(code,"독립 평가자가 원본 취득을 완료하지 못했어요.")
                             +" "+_LEDGER_MESSAGES[ledger])
                    return {"reason":code,"reason_message":message,
                            "acquisition_failure":{k:value[k] for k in (
                                "stage","error_code","ledger_status","failure_receipt_recorded","retry_permitted")}}
        except (ValueError,TypeError,KeyError,UnicodeError,RecursionError):
            pass
        # Invalid or future diagnostic formats cannot become free-text labels.
        reason="acquiring_failed"
    safe=reason if type(reason) is str and reason in _LEGACY_REASONS else None
    result={"reason":safe}
    if status=="failed" and safe in _PLAN_MESSAGES:
        result["reason_message"]=_PLAN_MESSAGES[safe]
    return result
