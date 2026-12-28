"""Finite, value-free diagnostics for native relational source admission.

The code describes a failed check, not a source/member identity, row,
score, driver message, or permission to retry. IPC vocabulary is exact and
disjoint from successful protocol frames; every frame fits the smallest
handshake read (32 bytes). Unknown frames never become text.
"""
from contextlib import contextmanager

_MESSAGES = {
    "bundle_metadata": "원본을 열기 전 승인한 자료·결합 계약을 확인하지 못했어요.",
    "bundle_fetch": "승인된 위치에서 원본을 취득하지 못했어요.",
    "bundle_bounds": "원본 또는 결합 결과가 허용된 처리 범위를 벗어났어요.",
    "bundle_zip_envelope": "ZIP 구조·압축 방식·무결성 검사를 통과하지 못했어요.",
    "bundle_declared_members": "ZIP의 파일 구성이나 내용이 승인된 파일 명세와 일치하지 않아요.",
    "bundle_csv_header": "CSV 열 이름 또는 순서가 승인된 헤더와 달라요.",
    "bundle_csv_encoding": "CSV를 지정된 UTF-8 인코딩으로 읽을 수 없어요.",
    "bundle_csv_syntax": "CSV 레코드 형식이나 열 구성이 유효하지 않아요.",
    "bundle_member_csv": "선언된 CSV 표를 검증하지 못했어요.",
    "bundle_join_key": "결합 키가 비어 있거나 참조표와 일치해야 하는 조건을 통과하지 못했어요.",
    "bundle_join_cardinality": "키가 중복되어 승인한 표 간 대응 관계를 충족하지 못했어요.",
    "bundle_join": "승인된 표 결합과 결과 구조를 검증하지 못했어요.",
    "bundle_partition": "승인된 자료 분할을 구성하거나 검증하지 못했어요.",
    "bundle_ledger_reserve": "일회 원본 취득 권한을 예약하지 못했어요.",
    "bundle_ledger_observe": "관측한 자료의 사용 이력을 원장에서 확인하지 못했어요.",
    "bundle_vault": "평가자 보관 영역을 준비하거나 봉인된 자료를 저장하지 못했어요.",
    "bundle_ledger_commit": "원본 취득 영수증을 확정하거나 검증하지 못했어요.",
    "bundle_search_release": "탐색용 자료 전달 조건을 검증하거나 전달을 마치지 못했어요.",
    "bundle_intake_unknown": "원본 접수를 완료하지 못했으며 세부 원인은 확인되지 않았어요.",
}
_PREFIX = b"\x00BI:"
_FRAMES = {_PREFIX + key.encode("ascii"): key for key in _MESSAGES}
assert all(len(frame) <= 32 for frame in _FRAMES)


class BundleExactRejected(ValueError):
    """Fixed category only; common base for materialization and prediction."""


class BundleIntakeRejected(BundleExactRejected):
    """Acquisition-only diagnostics; no raw exception arguments cross IPC."""

    def __init__(self, code):
        super().__init__(validated_intake_reason(code) or "bundle_intake_unknown")


def validated_intake_reason(value):
    return value if type(value) is str and value in _MESSAGES else None


def public_intake_reason(exc):
    if type(exc) is BundleIntakeRejected and len(exc.args) == 1:
        return validated_intake_reason(exc.args[0])
    return None


def intake_reason_message(value):
    return _MESSAGES.get(validated_intake_reason(value))


def intake_rejection_frame(exc):
    code = public_intake_reason(exc)
    return _PREFIX + code.encode("ascii") if code is not None else b"native-rejected"


def receive_intake_frame(raw):
    if len(raw) <= 32 and raw.startswith(_PREFIX):
        raise BundleIntakeRejected(_FRAMES.get(raw))


@contextmanager
def intake_step(code):
    try:
        yield
    except BundleIntakeRejected:
        raise
    except Exception:
        raise BundleIntakeRejected(code) from None


def materialization_reason(exc, stage):
    """Recognize known exception types AND fixed mechanical category tokens."""
    from .declarative_bundle_join import BundleJoinError
    from .declarative_bundle_zip import BundleZipError

    typed = public_intake_reason(exc)
    if typed is not None:
        return typed
    if type(exc) in (BundleJoinError, BundleZipError, BundleExactRejected) and len(exc.args) == 1:
        code = exc.args[0]
        if type(code) is str:
            if type(exc) is BundleJoinError:
                return {
                    "invalid_key": "bundle_join_key", "unmatched_fact_key": "bundle_join_key",
                    "duplicate_fact_key": "bundle_join_cardinality", "duplicate_lookup_key": "bundle_join_cardinality",
                    "header_mismatch": "bundle_csv_header", "invalid_csv": "bundle_csv_syntax",
                    "empty_member": "bundle_csv_syntax", "csv_encoding": "bundle_csv_encoding",
                    "csv_bounds": "bundle_bounds", "output_bounds": "bundle_bounds", "member_bounds": "bundle_bounds",
                    "member_digest": "bundle_declared_members",
                }.get(code, stage)
            if type(exc) is BundleZipError:
                if code in ("zip_member_set", "empty_zip_member", "ambiguous_zip_members", "invalid_zip_members"):
                    return "bundle_declared_members"
                return "bundle_bounds" if code == "zip_bounds" else "bundle_zip_envelope"
            return {"bundle_member_overlap": "bundle_declared_members",
                    "bundle_archive_bounds": "bundle_bounds"}.get(code, stage)
    return stage
