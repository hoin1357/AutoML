"""Study advice and effort preferences exercised without a model or credentials."""

import json
import sys

import pytest

from harness import studio_connection, studio_worker
from harness.broker import RoleContext, TransportResult
from harness.broker.transport import observe_attempts, send_attempt
from harness.reporting.study_decision import StudyDecisionInput, request_study_decision, validate_study_decision


pytestmark = pytest.mark.local_contract


def fact(phase, code, value, kind="study_status"):
    return dict(evidence_id=f"{phase}.{code}", kind=kind, code=code, value=value)


def assessment(phase="confirmation", passed=False, pending=None):
    facts = [
        fact(phase, "assessment_completed", True),
        fact(phase, "assessment_passed", passed),
        fact(phase, "baseline_improvement_observed", False, "diagnostic"),
    ]
    if pending is not None:
        facts.append(fact(phase, "operational_conditions_pending", pending, "constraint"))
    return StudyDecisionInput(phase=phase, evidence=facts)


class Capture:
    live = False

    def __init__(self, response):
        self.response = response
        self.contexts = []

    def send(self, context):
        self.contexts.append(context)
        if isinstance(self.response, TransportResult):
            return self.response
        return TransportResult("completed", json.dumps(self.response, ensure_ascii=False))


def choice(action="close_current_study", evidence="confirmation.assessment_passed",
           reason="지금 확인한 근거로는 기존 연구를 마무리하는 편이 좋겠습니다."):
    return dict(action=action, evidence_refs=[evidence], reason=reason)


def test_failed_confirmation_asks_once_with_only_allowlisted_facts_and_references():
    packet = assessment()
    transport = Capture(choice())
    result, status = request_study_decision(transport, packet)
    assert status == "completed"
    assert result["action"] == choice()["action"] and result["evidence_refs"] == choice()["evidence_refs"]
    assert "확인 평가 기준" in result["reason"] and result["reason"] != choice()["reason"]
    context, = transport.contexts
    assert context.role == "study_decision" and context.schema_name == "StudyDecision"
    assert context.timeout_seconds == 90 and not context.brief
    assert json.loads(context.messages[1][1]) == packet.model_dump(mode="json")
    schema = json.loads(context.schema_json)
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["evidence_refs"]["items"]["enum"]) == {x.evidence_id for x in packet.evidence}
    assert "recommend_scoped_use" not in schema["properties"]["action"]["enum"]


@pytest.mark.parametrize(("pending", "passed", "expected"), [
    (None, True, "invalid_decision"), (True, True, "invalid_decision"), (False, False, "invalid_decision"),
    (False, True, "completed"),
])
def test_even_passed_holdout_needs_no_pending_conditions_for_scoped_advice(pending, passed, expected):
    transport = Capture(choice("recommend_scoped_use", "holdout.assessment_passed",
                               "합의한 범위의 제한적 활용을 담당자와 검토할 수 있습니다."))
    result, status = request_study_decision(transport, assessment("holdout", passed, pending))
    assert status == expected and bool(result) == (expected == "completed")
    assert len(transport.contexts) == 1


@pytest.mark.parametrize("response", [
    choice("recommend_scoped_use", "holdout.assessment_completed"),
    choice(evidence="holdout.invented_scope"),
    choice(reason="정확도는 99점이므로 현재 연구를 사용해도 됩니다."),
    choice(reason="현재 평가 결과를 근거로 자동으로 배포하면 됩니다."),
    {**choice(), "auto_start": True},
    {**choice(), "evidence_refs": ["confirmation.assessment_passed"] * 2},
    TransportResult("completed", '{"action":"close_current_study","action":"recommend_scoped_use"}'),
    TransportResult("completed", "x" * 4097),
])
def test_proposals_cannot_invent_evidence_actions_or_scores(response):
    transport = Capture(response)
    assert request_study_decision(transport, assessment()) == (None, "invalid_decision")
    assert len(transport.contexts) == 1


def test_saved_advice_uses_currently_sealed_packet_and_no_transport():
    approved = assessment("holdout", True, False)
    value = choice("recommend_scoped_use", "holdout.assessment_passed")
    assert validate_study_decision(approved, value).model_dump() == value
    with pytest.raises(ValueError, match="no pending"):
        validate_study_decision(assessment("holdout", True, True), value)
    with pytest.raises(ValueError, match="unknown evidence"):
        validate_study_decision(assessment(), value)


@pytest.mark.parametrize(("phase", "passed", "pending", "state", "expected"), [
    ("confirmation", False, None, "confirmation_failed", "확인 평가 기준을 충족하지 못해"),
    ("holdout", False, False, "hold_needs_data_or_enrichment", "독립 평가 기준을 충족하지 못해"),
    ("holdout", True, True, "pending_operations", "운영 조건이 남아"),
    ("holdout", True, None, "pending_operations", "운영 조건 충족 여부를 확인하지 못해"),
])
def test_unapproved_advice_cannot_publish_indirect_use_in_json_or_report(phase, passed, pending, state, expected):
    from harness.reporting.customer_report import (
        CustomerFeedbackReport, render_customer_report_html, render_customer_report_markdown,
    )

    packet = assessment(phase, passed, pending)
    raw_reason = "현재 모형을 업무에 우선 써 주세요."
    proposal = choice("request_new_information", f"{phase}.baseline_improvement_observed", raw_reason)
    transport = Capture(proposal)
    choice_for_report, status = request_study_decision(transport, packet)
    assert status == "completed" and len(transport.contexts) == 1
    assert choice_for_report["action"] == proposal["action"]
    assert choice_for_report["evidence_refs"] == proposal["evidence_refs"]
    reason = choice_for_report["reason"]
    assert expected in reason and "업무에 사용하도록 권하지 않습니다." in reason
    assert "기존 비교 기준보다 개선됐다는 근거를 확인하지 못했습니다." in reason
    # A stored raw proposal is reprojected by the same validator during recovery.
    assert validate_study_decision(packet, proposal).model_dump() == choice_for_report
    assert validate_study_decision(packet, choice_for_report).model_dump() == choice_for_report

    report = CustomerFeedbackReport(
        report_title="업무 연구", service_name="테스트", recommendation_code=state,
        recommendation_headline="결과 확인", official_model_name="모형", strongest_rule_name="기존 방식",
        primary_metric_name="오차", evaluation_window_summary="검증 구간", timestamp_notice="기록 시점",
        holdout_scored=phase == "holdout", deployment_conditions=["추가 운영 점검"] if pending else [],
        study_decision={"status":status, "phase":phase, "decision":choice_for_report},
    )
    for rendered in (report.model_dump_json(), render_customer_report_markdown(report), render_customer_report_html(report)):
        assert raw_reason not in rendered and reason in rendered


def test_unfinished_and_input_review_advice_neither_approve_use_nor_invent_gates():
    cases = (
        (StudyDecisionInput(phase="holdout", evidence=[fact("holdout", "assessment_completed", False)]),
         "holdout.assessment_completed", "평가를 마치지 못해"),
        (StudyDecisionInput(phase="input_review", evidence=[
            fact("input_review", "required_inputs_unavailable", True, "data_coverage")
        ]), "input_review.required_inputs_unavailable", "현재 입력 조건으로는"),
    )
    for packet, evidence, expected in cases:
        original = choice("request_new_information", evidence, "기존 흐름에서 바로 모형을 이용해 주세요.")
        result = validate_study_decision(packet, original)
        assert expected in result.reason and result.reason != original["reason"]
        assert result.evidence_refs == [evidence]


def test_advice_never_retries_a_provider_or_treats_missing_scope_as_evidence():
    transport = Capture(TransportResult("rate_limited"))
    assert request_study_decision(transport, assessment()) == (None, "rate_limited")
    assert len(transport.contexts) == 1
    assert request_study_decision(None, assessment()) == (None, "not_available")
    invalid = assessment()
    invalid.evidence.append(invalid.evidence[0])
    assert request_study_decision(transport, invalid) == (None, "invalid_evidence")
    assert len(transport.contexts) == 1


@pytest.mark.parametrize("invalid", [
    fact("holdout", "recall", -0.1, "metric_summary"),
    fact("holdout", "recall", False, "metric_summary"),
    fact("holdout", "candidate_primary_score", 1e13, "metric_summary"),
    fact("holdout", "candidate_primary_score", float("nan"), "metric_summary"),
    fact("holdout", "row_labels", 1, "metric_summary"),
    fact("confirmation", "primary_metric_available", True, "diagnostic"),
    {**fact("holdout", "reproducibility_passed", True, "diagnostic"), "rows": [1, 2]},
])
def test_packet_rejects_raw_or_mixed_evidence(invalid):
    packet = assessment("holdout")
    with pytest.raises(ValueError):
        StudyDecisionInput(phase="holdout", evidence=[*packet.evidence, invalid])


def test_missing_assessment_does_not_allow_scores_or_a_pass_claim():
    failed = fact("holdout", "assessment_completed", False)
    with pytest.raises(ValueError):
        StudyDecisionInput(phase="holdout", evidence=[failed, fact("holdout", "assessment_passed", True)])
    with pytest.raises(ValueError):
        StudyDecisionInput(phase="holdout", evidence=[failed, fact("holdout", "recall", 0, "metric_summary")])
    packet = StudyDecisionInput(phase="holdout", evidence=[failed])
    transport = Capture(choice("request_new_information", "holdout.assessment_completed",
                               "평가를 마치지 못한 원인을 먼저 확인하는 편이 좋겠습니다."))
    assert request_study_decision(transport, packet)[1] == "completed"
    with pytest.raises(ValueError):
        assessment(passed=True)


@pytest.mark.parametrize(("selected", "expected_brief"), [("ultra", "ultra"), ("", "low")])
def test_catalog_selected_ultra_is_used_in_every_role_dispatch(selected, expected_brief, monkeypatch, tmp_path):
    from harness.broker.codex_transport import CodexCLITransport

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AUTOML_PROVIDER", "codex-cli")
    monkeypatch.delenv("AUTOML_MODEL", raising=False)
    monkeypatch.setenv("CODEX_APP_RUNTIME_CLI_PATH", sys.executable)
    monkeypatch.setattr(studio_connection, "_codex_defaults", lambda override=None: ("gpt-6.3-astra", "ultra"))
    monkeypatch.setattr(studio_connection, "_codex_catalog", lambda: [{
        "model": "gpt-6.3-astra", "supportedReasoningEfforts": [
            {"reasoningEffort": item} for item in ("low", "medium", "ultra")
        ], "defaultReasoningEffort": "medium", "isDefault": True,
    }])
    connection = studio_connection.Connection(tmp_path)
    assert connection.models("codex-cli")["models"][0]["efforts"] == ["low", "medium", "ultra"]
    connection.connect("codex-cli", "gpt-6.3-astra" if selected else "", effort=selected)
    settings = connection.settings()
    assert settings["effort"] == "ultra" and not tuple(tmp_path.rglob("connection.json"))
    assert settings.get("allow_brief_effort", True) is (not selected)

    transport = studio_worker._transport(settings)
    assert type(transport) is CodexCLITransport
    actual = []

    def intercept(self, context):
        actual.append((context.role, context.reasoning_effort(self.run_spec()["reasoning_effort"], cli=True)))
        return TransportResult("completed", "{}", input_tokens=1, output_tokens=1)

    monkeypatch.setattr(CodexCLITransport, "send", intercept)
    folder = tmp_path / ("a" * 32)
    folder.mkdir()
    session = studio_worker._Session(
        folder, {"id": folder.name, "provider": "codex-cli", "max_seconds": None,
                 "max_tokens": None, "message": "테스트"}, transport, {"tokens": 0},
        allow_brief_effort=settings.get("allow_brief_effort", True),
    )
    wire = []
    with observe_attempts(lambda _ctx, _res, _seconds, data: wire.append(data["dispatch"])):
        for role, name, brief in (
            ("ontology_preview", "OntologyOverview", True),
            ("consultation", "ConsultationStep", False),
            ("ontology_prediction", "PredictionReview", True),
            ("study_decision", "StudyDecision", False),
        ):
            send_attempt(session, RoleContext((("system", "test only"),), role, name, "{}", brief=brief))
    assert actual == [
        ("ontology_preview", expected_brief), ("consultation", expected_brief),
        ("ontology_prediction", expected_brief), ("study_decision", "ultra"),
    ]
    assert [item["requested_effort"] for item in wire] == [value for _, value in actual]
    assert all(item["project_id"] == folder.name and item["provider"] == "codex-cli"
               and item["requested_model"] == "gpt-6.3-astra" for item in wire)
