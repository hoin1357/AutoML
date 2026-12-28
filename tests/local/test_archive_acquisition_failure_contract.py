"""Bounded source acquisition failure IPC, never data or new authority."""
import json

import pytest

from harness.evaluator_failure import (
    ARCHIVE_ACQUIRE_ERROR_CODES, ARCHIVE_SOURCE_LEDGER_STATES,
    FINAL_ERROR_CODES, LEDGER_STATES, EvaluatorProcessFailure,
)


def test_archive_source_failure_envelope_distinguishes_source_and_scoring_states():
    assert ARCHIVE_SOURCE_LEDGER_STATES == {
        "unattempted", "reserved", "closed_without_receipt", "committed", "unknown",
    }
    assert LEDGER_STATES == {
        "unattempted", "reserved", "closed_without_result", "committed", "unknown",
    }
    # No distinction authorizes a retry, including before body reservation
    # or after source commit but before Search delivery. The failure-receipt
    # flag describes only the private diagnostic, not an evaluation receipt.
    for code in ARCHIVE_ACQUIRE_ERROR_CODES:
        for state in ARCHIVE_SOURCE_LEDGER_STATES:
            for recorded in (False, True):
                value = EvaluatorProcessFailure("acquire", code, state, recorded)
                envelope = {"status": "failed", "stage": "acquire", "error_code": code,
                    "ledger_status": state, "failure_receipt_recorded": recorded,
                    "retry_permitted": False}
                assert value.envelope() == envelope
                assert EvaluatorProcessFailure.from_envelope(envelope, "acquire").envelope() == envelope


@pytest.mark.parametrize("code", sorted(ARCHIVE_ACQUIRE_ERROR_CODES))
def test_archive_failure_code_cannot_claim_confirmation_or_final_ledger(code):
    value = EvaluatorProcessFailure("acquire", code, "closed_without_receipt", True).envelope()
    for stage in ("startup", "confirm", "final", "unknown"):
        parsed = EvaluatorProcessFailure.from_envelope({**value, "stage": stage}, stage)
        assert parsed.envelope() == {"status": "failed", "stage": stage,
            "error_code": "evaluator_protocol_failed", "ledger_status": "unknown",
            "failure_receipt_recorded": False, "retry_permitted": False}
    invalid = EvaluatorProcessFailure.from_envelope({**value, "ledger_status": "closed_without_result"}, "acquire")
    assert invalid.error_code == "evaluator_protocol_failed" and invalid.ledger_status == "unknown"


@pytest.mark.parametrize("patch", [
    {"retry_permitted": True}, {"retry_permitted": 0}, {"failure_receipt_recorded": 1},
    {"error_code": "INVENTED_PRIVATE_RAW_ROW"}, {"ledger_status": "INVENTED_PRIVATE_RAW_ROW"},
    {"protected_values": "INVENTED_PRIVATE_RAW_ROW"}, {"score": 99.0},
])
def test_archive_failure_ipc_rejects_unbounded_or_authorizing_payload(patch):
    code = next(iter(ARCHIVE_ACQUIRE_ERROR_CODES))
    value = EvaluatorProcessFailure("acquire", code, "committed", True).envelope()
    parsed = EvaluatorProcessFailure.from_envelope({**value, **patch}, "acquire")
    assert parsed.error_code == "evaluator_protocol_failed" and parsed.ledger_status == "unknown"
    assert parsed.failure_receipt_recorded is False
    assert parsed.envelope()["retry_permitted"] is False
    assert "INVENTED_PRIVATE_RAW_ROW" not in json.dumps(parsed.envelope()) + str(parsed)


def test_preexisting_final_and_generic_evaluator_failure_envelopes_unchanged():
    values = [("final", code) for code in FINAL_ERROR_CODES] + [
        ("acquire", "evaluator_acquire_failed"), ("confirm", "evaluator_confirm_failed"),
        ("startup", "evaluator_startup_failed"), ("final", "evaluator_response_timeout"),
    ]
    for stage, code in values:
        for state in LEDGER_STATES:
            expected = {"status": "failed", "stage": stage, "error_code": code,
                "ledger_status": state, "failure_receipt_recorded": True, "retry_permitted": False}
            assert EvaluatorProcessFailure(stage, code, state, True).envelope() == expected
            assert EvaluatorProcessFailure.from_envelope(expected, stage).envelope() == expected
            invalid = EvaluatorProcessFailure.from_envelope(
                {**expected, "ledger_status": "closed_without_receipt"}, stage)
            assert invalid.error_code == "evaluator_protocol_failed" and invalid.ledger_status == "unknown"
