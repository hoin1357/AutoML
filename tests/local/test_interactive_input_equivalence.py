"""Native interactive intake replays with test-only role envelopes, no live provider."""

from copy import deepcopy
from pathlib import Path

import pytest

from harness._pipeline_intake import _run_consultation
from harness.broker import BrokerError, RoleArtifact, ScriptedTransport
from harness.model_lab.design_agreement import bind_customer_decision
from harness.model_lab.onboard import inspect_sources
from test_consultation_design_consent import offer, ref


pytestmark = pytest.mark.local_contract


def test_input_withdrawal_and_same_selection_from_start_produce_equivalent_terms(tmp_path):
    source = tmp_path / "ledger.csv"
    source.write_text("row_id,quantity,age,size,weight,review_score,outcome\n"
                      "1,3,2,7,10,4,1\n2,10,5,4,5,9,0\n3,11,7,6,8,7,1\n", encoding="utf-8")
    profile = inspect_sources({"ledger": source})
    consultation_profile = deepcopy(profile)
    late = next(col for col in consultation_profile["tables"][0]["columns"] if col["name"] == "review_score")
    late["availability_basis"] = "Available only after the decision."
    late["available_before_decision"] = False
    artifact = RoleArtifact.freeze("meta", "data_profile", "synthetic", "interactive", frozenset({"consultation"}), consultation_profile)
    original_text = "접수 직후 구매 유형을 예상해 주세요."
    features = ["quantity", "age", "size", "weight"]
    blocked = ["ledger.review_score", "ledger.outcome", "ledger.row_id"]
    allowed = offer()
    allowed["payload"].update(
        source_turn_ids=["customer-1"], recommended_track="predictive_modeling", proposed_direction="quantity, age, size, weight로 구매 유형을 예상합니다.",
        adjustment_reason=None, proposed_grain="접수당 한 건", questions=["이 범위로 진행할까요?"],
        excluded_inputs=blocked, rejected_terms=["실제 운영 결정 금지"], rejected_external_tables=[],
    )
    allowed["payload"]["decision_terms"].update(
        original_option=original_text, action="구매 유형 초안 작성", decision_time="접수 직후", comparison="가장 흔한 유형",
        grain_columns=[ref("row_id")], outcome_columns=[ref("outcome")],
        signal_columns=[ref(name) for name in features], rejected_external_tables=[],
        prediction_kind="category", prediction_target="구매 유형", prediction_horizon="주문이 확인될 때",
        objective_spec={"metric_id": "accuracy"}, miss_cost=None, false_alarm_cost=None,
    )
    initial = deepcopy(allowed)
    initial["payload"].update(proposed_direction="수량과 경과 기간만 씁니다.",
                              excluded_inputs=[*blocked, "ledger.size", "ledger.weight"])
    initial["payload"]["decision_terms"]["signal_columns"] = [ref(name) for name in features[:2]]
    revised = deepcopy(allowed)
    revised["payload"].update(adjustment_reason="customer_revision", source_turn_ids=["customer-1", "customer-3"])
    clarify = {"action":"ask_questions", "payload":{
        "source_turn_ids":["customer-2"], "open_questions":[], "questions":["네 가지를 모두 사용할까요?"],
    }}
    late_explanation = " review_score는 구매가 확정된 뒤에 알 수 있어 빼 주세요."
    yes = "수락합니다."
    all_start = [original_text + " quantity를 사용해 주세요. age를 사용해 주세요. size를 사용해 주세요. "
                 "weight를 사용해 주세요." + late_explanation, yes]
    full_permission = ("네 가지를 모두 사용해 주세요. 수량(quantity), 경과 기간(age), 크기(size), 무게(weight)를 "
                       "전부 씁니다. 이전의 크기와 무게 제외 조건을 취소합니다.")
    change_start = [original_text + " quantity를 사용해 주세요. age를 사용해 주세요. "
                    " size와 weight는 처음에는 빼 주세요." + late_explanation,
                    "기존에 제외한 크기와 무게도 포함하고 나머지는 유지해 주세요. "
                    "두 항목을 빼 달라는 조건은 취소합니다.", full_permission, yes]

    def finish(namespace, customer_messages, proposals):
        steps = iter(customer_messages)
        directory = tmp_path / namespace
        directory.mkdir()
        return _run_consultation(
            card=None, profile_artifact=artifact, source_register=None, profile=profile, directory=directory,
            root=Path(__file__).resolve().parents[2], service_client=ScriptedTransport(proposals),
            customer_client=lambda _prompt: next(steps), case_id="synthetic", episode_id="interactive",
            max_consultation_turns=4, intake_max_attempts=1, local_tables=[], public_research=False,
        )

    def revision_wire(proposal):
        payload = proposal["payload"]
        return {"action": "propose_scope_adjustment", "payload": {
            "proposed_direction": payload["proposed_direction"], "questions": payload["questions"],
            "changes": [
                {"field": "excluded_inputs", "value": payload["excluded_inputs"]},
                {"field": "decision_terms.signal_columns", "value": payload["decision_terms"]["signal_columns"]},
            ],
        }}

    direct = finish("initial-consent", all_start, [allowed])
    change = finish("later-consent", change_start, [initial, clarify, revision_wire(revised)])
    choices = [bind_customer_decision(None, consultation_receipt=agreement["consultation_receipt"],
                                      transcript=agreement["transcript"]) for agreement in (direct, change)]
    assert choices[0].terms == choices[1].terms
    assert choices[0].terms["signal_columns"] == [ref(name) for name in features]
    assert choices[0].handoff["excluded_inputs"] == choices[1].handoff["excluded_inputs"] == blocked
    assert choices[0].evidence["acceptance"]["customer_turn_id"] == "customer-2"
    assert choices[1].evidence["acceptance"]["customer_turn_id"] == "customer-4"

    for index, blocked_answer in enumerate((
        full_permission + " 이 프로젝트는 취소합니다.",
        "아까 조건은 취소합니다. 네 가지 모두 알아요.",
        "두 항목을 빼 달라는 조건은 취소합니다. 네 가지 모두 사용해 주세요.",
        "두 항목을 빼 달라는 조건은 취소하지 않겠습니다. 네 가지 모두 사용해 주세요.",
        full_permission.replace("크기(size)", "크기(항목(size))"),
        full_permission.replace("크기(size)", "“크기(size)”"),
        full_permission.replace("크기(size)", "크기(weight)"),
        full_permission.replace("전부 씁니다", "전부 쓰지 않겠습니다"),
        full_permission.replace("네 가지를", "세 가지를"),
    )):
        with pytest.raises(BrokerError):
            finish(f"not-accepted-{index}", [*change_start[:2], blocked_answer, yes],
                   [initial, clarify, revision_wire(revised)])

    invalid = deepcopy(revised)
    invalid["payload"]["excluded_inputs"].remove("ledger.review_score")
    invalid["payload"]["decision_terms"]["signal_columns"].append(ref("review_score"))
    five = (full_permission.replace("네 가지를", "다섯 가지를")
            .replace("무게(weight)를", "무게(weight), 사후검토(review_score)를"))
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        finish("cutoff-violation", [*change_start[:2], five, yes], [initial, clarify, revision_wire(invalid)])
    assert error.value.reason == "invalid_scope_columns"
