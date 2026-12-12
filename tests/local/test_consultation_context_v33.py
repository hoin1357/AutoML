"""The customer's scope is kept intact across handoff and design contexts."""

import json

import pytest
from pydantic import ValidationError

from harness.broker import BrokerError, PromptRelease, RoleArtifact, RoleScope
from harness.broker.context import ContextBuilder
from harness.contracts.common import canonical_sha256
from harness.contracts.consultation import ConsultationHandoff
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import context
from harness.service_ontology.enrichment import enrich_ontology
from test_consultation_design_consent import SCOPE as CONSULTATION_SCOPE, broker_for, dispatch, exchange, handoff, offer, ref
from test_design_package import agreement, config, ontology
from test_ontology_enrichment import MODERN, _bundle, _ontology, _reference
from test_ontology_harness import (
    ROOT, SCOPE as ONTOLOGY_SCOPE, _approval, _artifact, _assert_invalid, _dispatch, _inputs, _property, _proposal,
)


pytestmark = pytest.mark.local_contract


def _handoff():
    return {
        "source_turn_ids": ["customer-1"],
        "customer_brief": "내일 많이 올 것 같으면 안내 인력을 더 배치해요.",
        "ready_for_ontology": True,
        "ready_for_training": False,
        "open_questions": [],
        "recommended_track": "predictive_modeling",
        "proposed_grain": "row",
        "decision_terms": {
            "original_option": "내일 방문자 수 예측",
            "keep_original": True,
            "action": "안내 인력을 더 배치한다",
            "decision_time": "전날 오후 5시",
            "comparison": "기존 근무표",
            "grain_columns": [{"table_id": "source", "column": "row_id"}],
            "signal_columns": [{"table_id": "source", "column": "x"}],
            "outcome_columns": [{"table_id": "source", "column": "outcome"}],
            "accepted_external_tables": [],
            "rejected_external_tables": [],
            "prediction_target": "하루 방문자 수",
            "prediction_horizon": "다음 날",
            "error_importance": "붐비는 날 인력이 모자라면 안내 대기 줄이 길어진다",
            "error_asymmetry": "실제보다 적게 예상했을 때 손해가 크다",
            "critical_slices": ["연휴 마지막 날", "봄 주말"],
        },
        "accepted_terms": ["다음 날 안내 인력 배치에 사용"],
        "rejected_terms": ["할인 효과 추정"],
        "rejected_external_tables": ["vendor"],
        "excluded_inputs": ["excluded"],
        "open_hypotheses": ["붐비는 기준을 몇 명으로 잡을지 확인"],
        "data_limitations": ["연휴 기록은 2년치뿐이다"],
    }


@pytest.mark.parametrize(("changes", "message"), [
    ({"rejected_terms": ["안내 인력을 더 배치한다"]}, "accepted term was rejected"),
    ({"rejected_external_tables": [" SOURCE "]}, "references a rejected source"),
    ({"excluded_inputs": ["SOURCE.x"]}, "accepted signal is an excluded input"),
    ({"open_hypotheses": ["다음 날 안내 인력 배치에 사용"]}, "open hypothesis"),
])
def test_handoff_rejects_contradictory_sections(changes, message):
    handoff = _handoff()
    assert ConsultationHandoff.model_validate(handoff).decision_terms.miss_cost is None
    with pytest.raises(ValidationError, match=message):
        ConsultationHandoff.model_validate({**handoff, **changes})


@pytest.mark.parametrize("costs", [{"under_cost": 3}, {"under_cost": -1, "over_cost": 1},
                                   {"under_cost": 0, "over_cost": 0}])
def test_consultation_rejects_incomplete_or_invalid_regression_costs(costs):
    handoff = _handoff()
    handoff["decision_terms"].update(costs)
    with pytest.raises(ValidationError, match="Regression costs"):
        ConsultationHandoff.model_validate(handoff)


def test_design_context_keeps_nested_customer_terms_and_open_hypotheses(monkeypatch):
    monkeypatch.setattr(context, "_runtime_context", lambda: ({}, [], "unavailable"))
    handoff = _handoff()
    package = build_design_package(ontology=ontology(), design_agreement={"handoff": handoff})
    execution = build_execution_contract(package, config())
    summary = context.build_model_design_context(package, execution)["consultation_agreement"]

    for field in ("action", "decision_time", "prediction_target", "prediction_horizon", "error_importance",
                  "error_asymmetry", "critical_slices"):
        assert summary[field] == handoff["decision_terms"][field]
    for field in ("accepted_terms", "rejected_terms", "rejected_external_tables", "excluded_inputs",
                  "open_hypotheses", "data_limitations"):
        assert summary[field] == handoff[field]
    assert "source_turn_ids" not in summary
    assert "miss_cost" not in summary

    simple = build_design_package(ontology=ontology(), design_agreement={**agreement(), "action": "Review"})
    legacy = context.build_model_design_context(simple, build_execution_contract(simple, config()))
    assert legacy["consultation_agreement"]["action"] == "Review"


def test_spoken_acceptance_goes_from_broker_receipt_to_design_package():
    handoff = {**_handoff(), "source_turn_ids": ["u1", "u2"], "data_evidence_ids": ["meta"],
               "proposed_direction": "내일 방문자 수를 예상해 안내 인력을 배치하고, 할인 효과는 다루지 않습니다."}
    handoff["decision_terms"].update(under_cost=3, over_cost=1)
    offer = {key: value for key, value in handoff.items()
             if key not in {"customer_brief", "ready_for_ontology", "ready_for_training"}}
    offer.update(source_turn_ids=["u1"], questions=["이 범위로 진행할까요?"])
    proposal = {"action": "propose_scope_adjustment", "payload": offer}
    broker = broker_for(proposal, {"action": "submit_consultation_handoff", "payload": handoff})
    sources = {"meta": {"tables": [{"table_id": "source", "status": "profiled", "columns": [
        {"name": "row_id", "availability": "static"}, {"name": "x", "availability": "known_in_advance"},
        {"name": "outcome", "availability": "after_outcome"},
    ]}]}}
    opening = {"turn_id": "u1", "role": "customer", "text": "내일 방문자 수 예측이 필요해요."}
    proposed = dispatch(broker, [opening], sources=sources)
    turns = [opening, *exchange(proposed, choice=None, text="네, 그렇게 해 주세요.")]
    final = dispatch(broker, turns, sources=sources)
    turns.append({"turn_id": "c2", "role": "consultation", "text": final["payload"]["customer_brief"]})
    receipt = {"handoff_accepted": True, "transcript_prefix_sha256": canonical_sha256(turns),
               "calls": [{"envelope": message, "envelope_sha256": canonical_sha256(message),
                          "consultation_turn_id": turn_id} for message, turn_id in ((proposed, "q1"), (final, "c2"))]}

    package = build_design_package(ontology=ontology(), consultation_receipt=receipt, transcript=turns)
    assert package.approved_inputs == ["x"]
    assert package.agreement["acceptance"]["customer_turn_id"] == "u2"
    scope = RoleScope(CONSULTATION_SCOPE.case_id, CONSULTATION_SCOPE.episode_id, "ontology", "ONTOLOGY_BUILDING")
    artifact = RoleArtifact.freeze("handoff", "consultation_handoff", scope.case_id, scope.episode_id,
                                   frozenset({scope.actor}), final)
    broker_context = ContextBuilder(PromptRelease.load(ROOT / "prompts")).build(scope, (artifact,))
    forwarded = json.loads(broker_context.messages[1][1])["artifacts"][0]["content"]["payload"]
    for field in ("error_importance", "error_asymmetry", "critical_slices", "under_cost", "over_cost"):
        assert package.decision_terms[field] == forwarded["decision_terms"][field] == handoff["decision_terms"][field]
    for field in ("open_hypotheses", "data_limitations", "rejected_terms"):
        assert getattr(package, field) == forwarded[field] == handoff[field]


def test_customer_can_accept_static_credit_validation_with_operational_clock_gaps():
    table = "credit_snapshot"
    signals = ["RevolvingUtilizationOfUnsecuredLines", "age", "NumberOfTime30-59DaysPastDueNotWorse",
               "DebtRatio", "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
               "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents"]
    outcome = "SeriousDlqin2yrs"
    opening = {"turn_id": "u1", "role": "customer", "text": (
        "심각한 연체 가능성이 높은 고객을 먼저 점검하고 싶어요. 과거 조회 시각과 자료 추출 기준은 몰라요. "
        "그 한계를 알고 정적 층화 K-fold로 검증하고, 현재 기준선보다 나으면 선별 점검에 써 주세요."
    )}
    sources = {"meta": {"tables": [{"table_id": table, "columns": ["row_id", *signals, outcome]}]}}
    proposal = offer()
    proposal["payload"].update(
        questions=["이 검증 범위로 진행할까요?"], adjustment_reason=None,
        recommended_track="predictive_modeling", proposed_grain="고객별 관측 행",
        proposed_direction="정적 층화 K-fold로 검증하고, 기준선을 이길 때만 선별 점검에 씁니다.",
        data_limitations=["당시 조회 시각과 자료 추출 기준은 미확인"],
        open_hypotheses=["실제 판단 전에 같은 속성을 조회할 수 있는지 확인"],
        accepted_terms=["정적 층화 K-fold 검증", "기준선을 이길 때만 선별 점검"],
        excluded_inputs=["row_id", outcome],
        decision_terms={
            "original_option": "심각한 연체 가능성이 높은 고객을 먼저 점검하고 싶어요.",
            "keep_original": True, "action": "우선 점검할 고객 선별", "decision_time": "고객 점검 명단을 정할 때",
            "comparison": "현재 위험 점수 기준", "prediction_horizon": "2년",
            "grain_columns": [ref("row_id", table)], "signal_columns": [ref(column, table) for column in signals],
            "outcome_columns": [ref(outcome, table)], "accepted_external_tables": [], "rejected_external_tables": [],
        },
    )
    final = handoff(proposal)
    final["payload"]["ready_for_ontology"] = True
    broker = broker_for(proposal, final)
    consultation_scope = RoleScope(ONTOLOGY_SCOPE.case_id, ONTOLOGY_SCOPE.episode_id, "consultation", "CONSULTING")
    proposed = dispatch(broker, [opening], scope=consultation_scope, sources=sources)
    accepted = dispatch(broker, [opening, *exchange(proposed, text="네, 그 범위로 진행해 주세요.")],
                        scope=consultation_scope, sources=sources)
    assert accepted["action"] == "submit_consultation_handoff"
    for field in ("data_limitations", "open_hypotheses", "accepted_terms", "decision_terms", "excluded_inputs"):
        assert accepted["payload"][field] == proposed["payload"][field]

    profile = _artifact("meta", "data_profile", sources["meta"])
    ontology_proposal = _proposal()
    ontology_payload = ontology_proposal["payload"]
    ontology_payload.update(decision_grain=accepted["payload"]["proposed_grain"], excluded_inputs=["row_id", outcome])
    ontology_payload["entities"][0].update(
        source_artifact_id="meta", source_table_id=table, key_columns=["row_id"], available_at_column=None,
        properties=[*(_property(column, availability="static") for column in signals),
                    _property(outcome, role="outcome", availability="after_outcome")],
    )
    ontology_receipt = _dispatch(ontology_proposal, (profile, _artifact("handoff", "consultation_handoff", accepted)))
    properties = ontology_receipt.envelope["payload"]["entities"][0]["properties"]
    assert [prop["column"] for prop in properties if prop["role"] == "input"] == signals


@pytest.mark.parametrize("record,table_fields", [
    pytest.param({"name": "CustomerID"}, {}, id="identifier-name"),
    pytest.param({"name": "record_seq"}, {"key_columns": ["record_seq"]}, id="source-key"),
    pytest.param({"name": "reference", "data_type": "identifier"}, {}, id="identifier-type"),
    pytest.param({"name": "recorded_when", "dtype": "datetime64[ns, UTC]"}, {}, id="timestamp-type"),
    pytest.param({"name": "release_token"}, {"published_at_column": "release_token"}, id="source-clock"),
    pytest.param({"name": "settlement", "role": "outcome"}, {}, id="source-outcome"),
    pytest.param({"name": "collection_count", "available_before_decision": False}, {}, id="post-decision"),
    pytest.param({"name": "written_off_balance", "availability_basis": "Available only after the decision."}, {},
                 id="post-decision-basis"),
])
def test_consultation_and_ontology_reject_same_invalid_signal(record, table_fields):
    table = {"table_id": "ledger", "columns": ["store_id", "dt", "units_sold", record], **table_fields}
    step = offer()
    step["payload"]["decision_terms"]["signal_columns"].append(ref(record["name"]))
    opening = {"role": "customer", "turn_id": "u1", "text": step["payload"]["decision_terms"]["original_option"]}
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker_for(step), [opening], sources={"meta": {"tables": [table]}})
    assert error.value.reason == "invalid_scope_columns"

    profile = _artifact("inputs", "data_profile", {"tables": [table]})
    proposal = _proposal()
    proposal["payload"]["entities"][0].update(
        source_table_id="ledger", key_columns=["store_id", "dt"], available_at_column=None,
        properties=[_property(record["name"], availability="static")],
    )
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        _dispatch(proposal, (profile,))
    assert error.value.reason == ("invalid_ontology_input_basis" if "availability_basis" in record
                                  else "invalid_ontology_input_clock")


@pytest.mark.parametrize("role", ["grain_columns", "outcome_columns"])
def test_consultation_does_not_offer_agreed_grain_or_outcome_as_a_signal_without_clock_metadata(role):
    step = offer()
    terms = step["payload"]["decision_terms"]
    terms[role].append(ref("status"))
    terms["signal_columns"].append(ref("status"))
    sources = {"meta": {"tables": [{"table_id": "ledger", "columns": ["store_id", "dt", "units_sold", "status"]}]}}
    opening = {"role": "customer", "turn_id": "u1", "text": terms["original_option"]}
    with pytest.raises(BrokerError, match="^LLM_SEMANTIC_INVALID$") as error:
        dispatch(broker_for(step), [opening], sources=sources)
    assert error.value.reason == "invalid_scope_columns"


def test_consultation_prompt_keeps_informed_offline_choice_and_confirmed_scope():
    prompt = (ROOT / "prompts" / "consultation.md").read_text(encoding="utf-8")
    assert len(prompt.splitlines()) <= 30
    assert "과거 조회 시각·추출 기준이 미확인" in prompt
    assert "`data_limitations`" in prompt and "`open_hypotheses`" in prompt
    assert "정적 층화 K-fold 검증을 선택하면 그 범위로 제안" in prompt
    assert "기준선을 이길 때만 선별·점검" in prompt
    assert "같은 질문으로 되돌아가지 않는다" in prompt


@pytest.mark.parametrize("field", ["rejected_external_tables", "rejected_terms"])
def test_ontology_cannot_join_a_source_rejected_in_the_handoff(field):
    proposal = _proposal(with_external=True)
    artifacts = (*_inputs(), _approval())
    assert _dispatch(proposal, artifacts).envelope["action"] == "propose_ontology"
    handoff = _artifact("handoff", "consultation_handoff", {field: ["RATES"]})
    _assert_invalid(proposal, (*artifacts, handoff))


def test_ontology_enrichment_keeps_a_rejected_source_blocked(tmp_path):
    def unexpected_fetch(url):
        pytest.fail(f"A rejected connector reached the fetcher: {url}")

    source = _ontology(_reference("public_holidays", reference_id="vendor"))
    result = enrich_ontology(source, tmp_path, country="US", fetcher=unexpected_fetch,
                             design_agreement={"handoff": _handoff()}, **MODERN)
    assert result.external_references[0].status == "blocked"
    assert not _bundle(tmp_path).requests
