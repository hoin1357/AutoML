import json

import pytest
from pydantic import ValidationError

from harness.broker.pre_holdout_decision import (
    PreHoldoutContext, request_pre_holdout_decision, validate_pre_holdout_decision,
)
from harness.broker.transport import TransportResult, observe_attempts

pytestmark = pytest.mark.local_contract
CANDIDATE = "candidate-" + "2a" * 12
OTHER = "candidate-" + "77" * 12


def packet(passed=True):
    return PreHoldoutContext(candidate_id=CANDIDATE, confirmation_passed=passed)


def decision(action, ident=CANDIDATE):
    return {"action": action, "candidate_id": ident, "reason": "현재 근거에 맞는 선택입니다."}


class Wire:
    live = True  # Exercise the live accounting contract; no network or credentials.
    def __init__(self, result):
        self.result, self.requests = result, []

    def send(self, context):
        self.requests.append(context)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def completed(raw):
    return TransportResult("completed", json.dumps(raw), input_tokens=25, output_tokens=17)


@pytest.mark.parametrize("action", ["evaluate_frozen", "hold", "report", "separate_study"])
def test_role_has_real_choices_single_metered_attempt(action):
    wire = Wire(completed(decision(action)))
    observed = []
    with observe_attempts(lambda context, result, elapsed, sizes: observed.append(result)):
        choice, status = request_pre_holdout_decision(wire, packet())
    assert (choice, status) == (decision(action), "completed")
    assert len(wire.requests) == len(observed) == 1
    role = wire.requests[0]
    assert (role.role, role.schema_name) == ("pre_holdout_decision", "PreHoldoutDecision")
    assert json.loads(role.messages[1][1]) == {
        "phase": "after_confirmation", "candidate_id": CANDIDATE, "confirmation_passed": True,
    }
    schema = json.loads(role.schema_json)
    assert set(schema["properties"]["action"]["enum"]) == {"evaluate_frozen", "hold", "report", "separate_study"}
    assert schema["properties"]["candidate_id"]["enum"] == [CANDIDATE]
    assert schema["additionalProperties"] is False


def test_failed_confirmation_cannot_reopen_or_authorize_an_official_score():
    for action in ("hold", "report", "separate_study"):
        assert validate_pre_holdout_decision(packet(False), decision(action))["action"] == action
    wire = Wire(completed(decision("evaluate_frozen")))
    assert request_pre_holdout_decision(wire, packet(False)) == (None, "invalid_decision")
    assert "evaluate_frozen" not in json.loads(wire.requests[0].schema_json)["properties"]["action"]["enum"]


@pytest.mark.parametrize("raw", [
    decision("evaluate_frozen", OTHER), decision("retrain_same_candidate"),
    {**decision("report"), "reason": "  "}, {**decision("hold"), "retry": True},
])
def test_invalid_or_stale_decision_not_dispatched(raw):
    assert request_pre_holdout_decision(Wire(completed(raw)), packet()) == (None, "invalid_decision")
    with pytest.raises(ValueError):
        validate_pre_holdout_decision(packet(), raw)


def test_bounded_packet_rejects_row_data_and_an_unvalidated_copy():
    with pytest.raises(ValidationError):
        PreHoldoutContext(candidate_id=CANDIDATE, confirmation_passed=True, scores=[1.0])
    wire = Wire(completed(decision("hold")))
    assert request_pre_holdout_decision(wire, packet().model_copy(update={"candidate_id": "a column name"})) == (
        None, "invalid_evidence")
    assert not wire.requests


def test_no_fallback_for_missing_provider_unmetered_call_timeout_or_duplicate_json():
    assert request_pre_holdout_decision(None, packet()) == (None, "not_available")
    body = json.dumps(decision("evaluate_frozen"))
    for response, status in [
        (TimeoutError(), "timeout"), (TransportResult("unsupported"), "unsupported"),
        (TransportResult("completed", body), "usage_unconfirmed"),
        (TransportResult("completed", '{"action":"hold",' + body[1:], input_tokens=2, output_tokens=10),
         "invalid_decision"),
    ]:
        wire = Wire(response)
        assert request_pre_holdout_decision(wire, packet()) == (None, status)
        assert len(wire.requests) == 1
