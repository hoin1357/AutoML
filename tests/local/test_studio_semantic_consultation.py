"""Exercise the interactive intake entry point with bounded test role responses."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from harness._pipeline_intake import IntakeConclusion, _run_consultation
from harness.broker import BrokerError, RoleArtifact, ScriptedTransport
from harness.contracts.common import canonical_sha256
from harness.model_lab.design_agreement import bind_customer_decision
from harness.model_lab.onboard import inspect_sources
from test_consultation_design_consent import offer, ref


pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
OPEN = "검사 전에 확인하는 온도만 보고 품질을 구별하고 싶어요. 처음에는 압력 자료는 빼 주세요."
CHANGE = "장비 접수 직전에 압력 기록도 들어오네요. 전에 빼 달라고 했던 그 값도 활용할 수 있으면 같이 보죠."
CLARIFICATION = "이제는 뺄 이유가 없어요. 온도랑 압력, 함께 고려하는 쪽으로요."
STOP = "이번 분석은 여기서 그만하기로 했어요."


def scenario(tmp_path):
    source = tmp_path / "ledger.csv"
    source.write_text("row_id,temp,pressure,settled_score,grade\n"
                      "1,18,4,0.3,good\n2,26,7,0.5,bad\n3,20,8,0.4,good\n", encoding="utf-8")
    profile = inspect_sources({"ledger": source})
    capabilities = deepcopy(profile)
    late = next(col for col in capabilities["tables"][0]["columns"] if col["name"] == "settled_score")
    late["available_before_decision"] = False
    artifact = RoleArtifact.freeze("meta", "data_profile", "synthetic", "interactive",
                                   frozenset({"consultation"}), capabilities)
    draft = offer()
    draft["payload"].update(source_turn_ids=["customer-1"], recommended_track="predictive_modeling",
                            proposed_grain="검사 기록 한 건", proposed_direction="온도로 결과를 예상합니다.",
                            questions=["이 범위로 시작할까요?"], adjustment_reason=None,
                            data_evidence_ids=["meta"],
                            excluded_inputs=["ledger.pressure", "ledger.grade", "ledger.settled_score"],
                            rejected_terms=["실제 업무 자동 적용"], rejected_external_tables=[])
    draft["payload"]["decision_terms"].update(
        original_option=OPEN.split(" 처음에는")[0], action="검사 결과 검토", decision_time="검사 직전", comparison="최빈값",
        grain_columns=[ref("row_id")], signal_columns=[ref("temp")], outcome_columns=[ref("grade")],
        rejected_external_tables=[], prediction_target="품질 종류", prediction_kind="category",
        objective_spec={"metric_id": "accuracy"}, input_scope="only_listed", miss_cost=None, false_alarm_cost=None,
    )

    class Adviser(ScriptedTransport):
        semantic_consultation = True

        def send(self, context):
            contexts.append(context)
            return super().send(context)

    contexts = []

    def run(name, replies, steps, *, attempts=1):
        directory = tmp_path / name
        directory.mkdir()
        iterator = iter(replies)
        return _run_consultation(
            card=None, profile_artifact=artifact, source_register=None, profile=profile, directory=directory,
            root=ROOT, service_client=Adviser(steps), customer_client=lambda _prompt: next(iterator),
            case_id="synthetic", episode_id="interactive", max_consultation_turns=6, intake_max_attempts=attempts,
            local_tables=[], public_research=False,
        )

    return run, draft, contexts


def edit(text, *, turn="customer-2", restore=("pressure",)):
    fields = [ref("temp"), *(ref(name) for name in restore)]
    removed = {f"ledger.{name}" for name in restore}
    return {"action": "propose_scope_adjustment", "payload": {
        "proposed_direction": "출발 제안에 새로 확인된 자료를 함께 써서 품질을 구분합니다.",
        "questions": ["바뀐 범위를 승인하시나요?"],
        "changes": [{"field": "decision_terms.signal_columns", "value": fields},
                    {"field": "excluded_inputs", "value": sorted({
                        "ledger.grade", "ledger.pressure", "ledger.settled_score",
                    } - removed)}],
        "intent": {"evidence": [{"turn_id": turn, "quote": text}],
                   "restored_inputs": [ref(name) for name in restore]},
    }}


def bind(agreement):
    return bind_customer_decision(None, consultation_receipt=agreement["consultation_receipt"],
                                  transcript=agreement["transcript"])


def test_first_offer_keeps_intended_field_even_without_physical_name_in_customer_prose(tmp_path):
    run, first, _ = scenario(tmp_path)
    agreement = run("direct", [OPEN, "수락합니다."], [first])
    decision = bind(agreement)
    assert decision.terms["signal_columns"] == [ref("temp")]
    assert "temp" not in OPEN
    assert "입력 범위 — 여기 명시한 입력만 사용" in agreement["transcript"][1]["text"]
    assert decision.handoff["excluded_inputs"] == ["ledger.pressure", "ledger.grade", "ledger.settled_score"]


def test_linked_paraphrase_can_restore_input_then_requires_exact_separate_acceptance(tmp_path):
    run, first, contexts = scenario(tmp_path)
    question = {"action": "ask_questions", "payload": {"source_turn_ids": ["customer-2"], "open_questions": [],
                                                       "questions": ["압력도 새 입력으로 포함할까요?"]}}
    revision = edit(CLARIFICATION, turn="customer-3")
    assert revision["payload"]["intent"]["restored_inputs"] == [ref("pressure")]
    agreement = run("accepted", [OPEN, CHANGE, CLARIFICATION, "수락합니다."], [first, question, revision])
    decision = bind(agreement)
    assert decision.terms["signal_columns"] == [ref("temp"), ref("pressure")]
    assert decision.terms["outcome_columns"] == [ref("grade")]
    assert set(decision.handoff["excluded_inputs"]) == {"ledger.grade", "ledger.settled_score"}
    assert decision.evidence["acceptance"]["customer_turn_id"] == "customer-4"
    assert "restored_inputs" in contexts[-1].schema_json
    assert "pressure" not in CLARIFICATION
    assert [call["envelope"]["action"] for call in agreement["consultation_receipt"]["calls"]] == [
        "propose_scope_adjustment", "ask_questions", "propose_scope_adjustment", "submit_consultation_handoff"
    ]
    assert agreement["consultation_receipt"]["calls"][2]["envelope"]["revision_intent"] == revision["payload"]["intent"]

    # Even valid renewed artifact hashes cannot substitute unrelated customer evidence.
    altered = deepcopy(agreement)
    call = altered["consultation_receipt"]["calls"][2]
    call["envelope"]["revision_intent"]["evidence"] = [{"turn_id": "customer-1", "quote": OPEN}]
    call["envelope_sha256"] = canonical_sha256(call["envelope"])
    if "receipt_sha256" in call:
        call["receipt_sha256"] = canonical_sha256({k: v for k, v in call.items() if k != "receipt_sha256"})
    with pytest.raises(ValueError, match="cannot restore"):
        bind(altered)


@pytest.mark.parametrize("violation", ["fabricated-quote", "old-turn", "late-input", "result-input", "unknown-input",
                                       "silent-drop", "outside-veto", "silent-scope-expansion"])
def test_proposal_cannot_spoof_customer_evidence_or_change_protected_inputs(tmp_path, violation):
    run, first, _ = scenario(tmp_path)
    latest = "검사 전에 필요한 범위가 달라졌어요. 아까 제외한 값을 이 분석에는 추가하고 싶어요."
    revision = edit(latest)
    changes = revision["payload"]["changes"]
    if violation == "fabricated-quote":
        revision["payload"]["intent"]["evidence"][0]["quote"] = "압력을 언제나 사용할 수 있습니다."
    if violation == "old-turn":
        revision["payload"]["intent"]["evidence"] = [{"turn_id": "customer-1", "quote": OPEN}]
    if violation == "late-input":
        revision = edit(latest, restore=["pressure", "settled_score"])
    if violation == "result-input":
        revision = edit(latest, restore=["pressure", "grade"])
    if violation == "unknown-input":
        changes[0]["value"].append(ref("not_a_field"))
    if violation == "silent-drop":
        changes[1]["value"].remove("ledger.settled_score")
    if violation == "outside-veto":
        changes.append({"field": "rejected_terms", "value": []})
    if violation == "silent-scope-expansion":
        changes.append({"field": "decision_terms.input_scope", "value": None})
    with pytest.raises(BrokerError):
        run(violation, [OPEN, latest, "수락합니다."], [first, revision])


def test_second_reversal_is_a_new_offer_not_a_mutation_of_an_accepted_plan(tmp_path):
    run, first, _ = scenario(tmp_path)
    restore = edit(CLARIFICATION)
    limit = "비교할 표에 센서 점검 날짜가 없네요. 압력은 처음처럼 빼 두죠."
    reject_again = edit(limit, turn="customer-3", restore=[])
    reject_again["payload"]["proposed_direction"] = "압력 제외 상태로 돌아가 온도로만 결과를 예상합니다."
    reject_again["payload"]["questions"] = ["압력을 돌려놓지 않는 이 범위로 진행할까요?"]
    agreement = run("reverse", [OPEN, CLARIFICATION, limit, "수락합니다."], [first, restore, reject_again])
    decision = bind(agreement)
    assert decision.terms["signal_columns"] == [ref("temp")]
    assert "ledger.pressure" in decision.handoff["excluded_inputs"]
    assert decision.evidence["acceptance"]["customer_turn_id"] == "customer-4"


def test_ambiguous_answer_to_question_does_not_accept_an_earlier_offer(tmp_path):
    run, first, _ = scenario(tmp_path)
    as_question = lambda turn, q: {"action": "ask_questions", "payload": {
        "source_turn_ids": [turn], "questions": [q], "open_questions": [],
    }}
    result = run("vague", [OPEN, "현장과 차이가 있어서 고민이에요.", "네.", "중단"], [
        first, as_question("customer-2", "비교할 입력으로 무엇을 원하세요?"),
        as_question("customer-3", "현재 입력은 유지할까요, 새 입력을 확인할까요?"),
    ])
    assert isinstance(result, IntakeConclusion) and result.status == "declined"


def _redisplay(turn):
    return {"action": "redisplay_offer", "payload": {"source_turn_ids": [turn]}}


@pytest.mark.parametrize("clarify", [False, True])
def test_contradictory_acceptance_text_requires_new_display_and_explicit_choice(tmp_path, clarify):
    run, first, contexts = scenario(tmp_path)
    # Free-form assent is not the Studio's closed accept command. Do not
    # reinterpret it as consent or make up a condition to revise.
    replies = [OPEN, "내용을 확인했습니다. 이 계획에 다른 요구 조건은 없습니다."]
    steps = [first]
    if clarify:
        steps.append({"action": "ask_questions", "payload": {
            "source_turn_ids": ["customer-2"], "questions": ["새로운 수정 조건이 있나요?"], "open_questions": [],
        }})
        replies.append("수락")  # A reply to a question cannot accept the old offer.
    last = len(replies)
    steps.append(_redisplay(f"customer-{last}"))
    replies.append("수락")  # Only this follows the newly displayed offer.
    agreement = run("redisplayed", replies, steps)
    receipt, turns = agreement["consultation_receipt"], agreement["transcript"]
    assert turns[2]["scope_response"] == {"proposal_turn_id": "consultation-1", "choice": "revise"}
    if clarify:
        assert "scope_response" not in turns[4]
    before, after, final = (receipt["calls"][i]["envelope"] for i in (0, -2, -1))
    assert after["request_id"] != before["request_id"]
    assert after["redisplayed_offer_request_id"] == before["request_id"]
    assert after["action"] == "propose_scope_adjustment"
    assert {k: v for k, v in after["payload"].items() if k != "source_turn_ids"} == {
        k: v for k, v in before["payload"].items() if k != "source_turn_ids"}
    assert turns[-2]["text"] == turns[1]["text"]
    assert turns[-1]["scope_response"] == {"proposal_turn_id": turns[-2]["turn_id"], "choice": "accept"}
    assert final["offer_request_id"] == after["request_id"]
    assert bind(agreement).evidence["acceptance"]["customer_turn_id"] == f"customer-{last + 1}"
    schema = json.loads(contexts[-1].schema_json)
    assert "redisplay_offer" in schema["properties"]["action"]["enum"]
    assert schema["properties"]["payload"]["anyOf"][0]["properties"]["changes"]["minItems"] == 1


def test_empty_revision_gives_actionable_allowlisted_feedback_and_no_approval(tmp_path):
    run, first, contexts = scenario(tmp_path)
    reply = "이 범위면 충분할 것 같습니다."
    empty = edit(reply)
    empty["payload"]["proposed_direction"] = "UNTRUSTED_REVISION_PAYLOAD"
    empty["payload"]["changes"] = []
    result = run("empty-retry", [OPEN, reply, "중단"], [first, empty, _redisplay("customer-2")], attempts=2)
    assert isinstance(result, IntakeConclusion) and result.status == "declined"
    packet = json.loads(contexts[-1].messages[1][1])
    feedback = packet["previous_validation_error"]
    assert feedback["code"] == "LLM_SCHEMA_INVALID" and feedback["reason"] == "empty_scope_revision"
    assert "ask_questions" in feedback["hint"] and "redisplay_offer" in feedback["hint"]
    assert "UNTRUSTED_REVISION_PAYLOAD" not in contexts[-1].messages[1][1]
    saved = json.loads((tmp_path / "empty-retry" / "consultation_receipt.json").read_text(encoding="utf-8"))
    assert saved["handoff_accepted"] is False
    assert saved["calls"][-1]["envelope"]["action"] == "propose_scope_adjustment"


@pytest.mark.parametrize("reply,action", [
    ("다른 조건은 없어요.", _redisplay("customer-1")),
    ("원안 유지", _redisplay("customer-2")),
    ("다른 조건은 없어요.", {"action": "redisplay_offer", "payload": {
        "source_turn_ids": ["customer-2"], "changes": [{"field": "excluded_inputs", "value": []}],
    }}),
])
def test_redisplay_cannot_change_scope_or_forge_customer_turn(tmp_path, reply, action):
    run, first, _ = scenario(tmp_path)
    with pytest.raises(BrokerError, match="LLM_SEMANTIC_INVALID") as error:
        run("invalid-redisplay", [OPEN, reply], [first, action])
    assert error.value.reason == "invalid_scope_redisplay"
    saved = json.loads((tmp_path / "invalid-redisplay" / "consultation_receipt.json").read_text(encoding="utf-8"))
    assert saved["handoff_accepted"] is False and len(saved["calls"]) == 1


@pytest.mark.parametrize("tamper", ["previous-request", "scope", "source-turn"])
def test_saved_redisplay_marker_requires_exact_prior_offer_even_with_rehashed_receipt(tmp_path, tamper):
    run, first, _ = scenario(tmp_path)
    agreement = run("verified-redisplay", [OPEN, "추가 변경 사항은 없습니다.", "수락"],
                    [first, _redisplay("customer-2")])
    altered = deepcopy(agreement)
    call = altered["consultation_receipt"]["calls"][-2]
    envelope = call["envelope"]
    if tamper == "previous-request":
        envelope["redisplayed_offer_request_id"] = "not-the-original-offer"
    elif tamper == "scope":
        envelope["payload"]["accepted_terms"] = ["새 조건을 임의로 추가"]
    else:
        envelope["payload"]["source_turn_ids"] = ["customer-1"]
    call["envelope_sha256"] = canonical_sha256(envelope)
    if "receipt_sha256" in call:
        call["receipt_sha256"] = canonical_sha256({k: v for k, v in call.items() if k != "receipt_sha256"})
    with pytest.raises(ValueError, match="redisplayed offer"):
        bind(altered)


def test_explicit_work_stop_cannot_be_overridden_and_quoted_stop_can_end_safely(tmp_path):
    run, first, contexts = scenario(tmp_path)
    stopped = run("exact", [OPEN, "이 프로젝트는 취소합니다."], [first])
    assert isinstance(stopped, IntakeConclusion) and stopped.status == "declined"
    assert len(contexts) == 1  # No role can reinterpret a direct stop command.
    result = run("quoted-end", [OPEN, STOP], [first, {"action": "end_consultation",
                                                    "payload": {"turn_id": "customer-2", "quote": STOP}}])
    assert isinstance(result, IntakeConclusion) and result.status == "declined"
    with pytest.raises(BrokerError):
        run("forged-end", [OPEN, "압력 조건을 조금 바꾸고 싶어요."],
            [first, {"action": "end_consultation", "payload": {"turn_id": "customer-2", "quote": STOP}}])
