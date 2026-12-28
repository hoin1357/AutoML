import json
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from harness.broker import TransportResult
from harness.cli import main as cli_main
from harness.model_lab._referee_evidence import released_error_examples
from harness.reporting._narrative import request_narrative
from harness.reporting.customer_report import (
    AuditReceiptItem,
    CustomerFeedbackReport,
    DecisionOverview,
    DesignJournalSummary,
    LargeErrorCase,
    MetricComparisonItem,
    OperatorRequestItem,
    SafetyGateItem,
    SearchDiagnosticItem,
    WaveSummaryItem,
    _brief,
    _purpose,
    build_consultation_report,
    build_report_from_lifecycle,
    build_report_from_run,
    find_pdf_browser,
    humanize_rule,
    render_and_export_customer_report,
    render_customer_report_html,
    render_customer_report_markdown,
)


def _sample_report(*, living: bool = True) -> CustomerFeedbackReport:
    return CustomerFeedbackReport(
        report_title="서비스 일일 수요 예측 · 고객 피드백 보고서",
        service_name="공공 운영 수요 예측",
        delivery_mode="living_ontology" if living else "single_run",
        recommendation_code="promote_challenger" if living else "deploy_ml",
        recommendation_headline="신규 AI 모델 승격 · 복합 앙상블 모델 (convex_blend)",
        holdout_scored=None if living else True,
        official_model_name="복합 앙상블 모델 (convex_blend)",
        strongest_rule_name="최근 4주 같은 요일 평균 규칙",
        primary_metric_name="평균 절대 오차",
        primary_metric_unit="건/일",
        lower_is_better=True,
        evaluation_window_summary="최종 3차 봉인 검증 구간 (122건)",
        timestamp_tier="tier_2_csv_conservative_lag",
        timestamp_notice="사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증",
        executive_points=[
            "최종 채택 모델이 최강 단순 규칙 대비 평균 오차를 35.0% 줄였습니다.",
            "기존 운영 모델과의 동일 구간 정면 비교에서도 사전 승격 기준을 넘겼습니다.",
        ],
        comparisons=[
            MetricComparisonItem(
                label="평균 절대 오차",
                model_value=130.0,
                baseline_value=200.0,
                incumbent_value=165.0 if living else None,
                unit="건/일",
                lower_is_better=True,
                is_primary=True,
            ),
            MetricComparisonItem(
                label="큰 오차 가중 오차(RMSE)",
                model_value=180.0,
                baseline_value=260.0,
                incumbent_value=210.0 if living else None,
                unit="건/일",
                lower_is_better=True,
            ),
        ],
        safety_gates=[
            SafetyGateItem(name="큰 오차 상한(RMSE)", passed=True, detail="기준 이하"),
            SafetyGateItem(name="저장·재로딩 예측 일치성", passed=True, detail="최대 차이 0.0"),
        ],
        search_diagnostics=[
            SearchDiagnosticItem(
                candidate_label="개발 탐색 최고 단일 모델 · 경량 부스팅",
                primary_score=142.0,
                gain_vs_rule=58.0,
                search_qualified=True,
                note="내부 탐색 참고 수치",
            ),
        ],
        waves=[
            WaveSummaryItem(
                wave_number=1, wave_label="1차 갱신", coverage_summary="누적 500건",
                ontology_version=1, open_gaps=["weather", "events"],
                monitoring_status="not_applicable", decision="fallback_to_rule",
            ),
            WaveSummaryItem(
                wave_number=2, wave_label="2차 갱신", coverage_summary="누적 800건",
                ontology_version=2, resolved_gaps=["weather"], open_gaps=["events"],
                monitoring_status="not_applicable", decision="promote_challenger",
                adopted_model="복합 앙상블 모델", holdout_evaluated=True,
                primary_score=145.0, baseline_score=205.0, gain_vs_rule=60.0,
            ),
            WaveSummaryItem(
                wave_number=3, wave_label="3차 갱신", coverage_summary="누적 1,100건",
                ontology_version=3, open_gaps=["events"],
                monitoring_status="drift_warning", monitoring_drift_ratio=1.24, monitoring_score=160.0,
                decision="promote_challenger", adopted_model="복합 앙상블 모델", holdout_evaluated=True,
                primary_score=130.0, baseline_score=200.0, incumbent_score=165.0,
                gain_vs_rule=70.0, gain_vs_incumbent=35.0, customer_satisfaction="partially_satisfied",
            ),
        ] if living else [],
        limitations=["특수 행사 일정이 없어 대형 행사일에는 과소예측 위험이 남습니다."],
        large_error_cases=[
            LargeErrorCase(item_id="2025-10-12", actual=900.0, predicted=650.0, absolute_error=250.0, baseline_error=310.0, note="과소예측"),
        ],
        operator_requests=[
            OperatorRequestItem(
                title="특수 행사 일정 표 연결", priority="recommended",
                why_needed="대형 행사일 급증 오차 축소", required_columns=["event_date", "published_at"],
                required_timestamp="published_at",
            ),
        ],
        action_checklist=["운영 검토 시 모델 예측과 단순 규칙을 나란히 확인하세요."],
        customer_feedback_summary="단순 규칙 대비 개선은 명확하나 행사일 과소예측 보완이 필요합니다.",
        customer_satisfaction="partially_satisfied",
        audit_receipts=[AuditReceiptItem(label="온톨로지 버전", value="v3")],
    )


def test_alternative_includes_measured_median_when_mean_is_stronger():
    from harness.model_lab.alternatives import verified_comparison
    from harness.reporting.customer_report import AlternativeComparison

    evidence = dict(search_qualified=True, gates={"leakage": True, "reproducibility": True},
                    strongest_baseline="constant_mean", metrics={"mae": .78188622},
                    baselines={"constant_mean": {"mae": 8.59197}, "constant_median": {"mae": 8.79641}})
    state = {"candidates": [{"bundle_id": "first", "search": evidence}]}
    values = verified_comparison(state, "first", "mae")
    assert values["rule"] == "constant_mean" and values["baseline"] == 8.59197
    report = _sample_report(living=False)
    report.alternative_results = [AlternativeComparison(target="다른 결과", status="search_only", **values)]
    for view in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert "전체 중앙값 8.796" in view and "전체 평균 8.592" in view
        assert "새 예측 0.7819" in view and "독립 평가 전" in view
    evidence["gates"]["leakage"] = False
    with pytest.raises(ValueError):
        verified_comparison(state, "first", "mae")


def test_supplement_stays_separate_from_primary_approval_in_both_customer_formats():
    from harness.reporting.customer_report import AlternativeComparison

    report = _sample_report(living=False)
    decision = report.recommendation_code
    report.alternative_results = [
        AlternativeComparison(target="항목<보조>", status="search_only", metric="mae", baseline=7.5, score=3.125),
        AlternativeComparison(target="비공개", status="unavailable", metric="mae", score=494.8, baseline=746.3),
    ]
    html = render_customer_report_html(report)
    assert "항목&lt;보조&gt;" in html and "항목<보조>" not in html
    for rendered in (html, render_customer_report_markdown(report)):
        assert all(s in rendered for s in ("별도 연구", "기준 7.5", "새 예측 3.125", "독립 평가 전", "비공개"))
        assert "494.8" not in rendered and "746.3" not in rendered
    assert report.recommendation_code == decision


def test_html_renders_korean_structure_svg_and_escapes_html():
    report = _sample_report(living=True)
    report.report_title = "<매장> 방문 수 예측"
    report.limitations.append("<script>alert('xss')</script> 점검 항목")
    html = render_customer_report_html(report)
    assert "<!doctype html>" in html
    assert 'lang="ko"' in html
    assert "&lt;매장&gt; 방문 수 예측" in html
    assert all(text in html for text in ("예측 결과 보고서", "확인할 점", "다음 단계", "이전 예측", "165건/일"))
    assert not any(text in html for text in ("온톨로지", "개발 탐색", "convex_blend", "RMSE", "해시"))
    assert '<svg class="art"' in html and html.count('class="bar"') == 3
    assert "<script>alert" not in html


@pytest.mark.parametrize("with_training_count", [False, True])
def test_display_accuracy_as_a_percentage_with_only_verified_overall_counts(with_training_count):
    report = _sample_report(living=False)
    if with_training_count:
        report.decision_overview = DecisionOverview(development_count=320, objective_explanation="전체 정답 비율로 비교합니다.")
    report.evaluation_count = 80
    report.comparisons = [MetricComparisonItem(
        label="전체 정답률", model_value=.875, baseline_value=.4, is_primary=True, lower_is_better=False,
        unit="비율(0~1)",
    )]
    for render in (render_customer_report_markdown, render_customer_report_html):
        output = render(report)
        assert "87.50%" in output and "40.00%" in output and "80건 중 70건 정답" in output
        report.primary_slice_id = "main"
        assert "70건 정답" not in render(report)
        report.primary_slice_id = None
        report.evaluation_count = 81
        assert "건 정답" not in render(report)
        report.evaluation_count = 80


def test_verified_alternative_does_not_claim_to_have_scored_the_original_request():
    from harness.reporting.customer_report import _consultation_summary

    report = _sample_report(living=False)
    report.consultation_summary = _consultation_summary(
        {"recommended_track": "reframed_prediction"},
        {"original_option": "안내가 실제 이용에 미치는 효과", "prediction_target": "다음 날 이용 건수"},
    )
    for render in (render_customer_report_markdown, render_customer_report_html):
        text = render(report)
        assert "별도 대안" in text and "대안에만 적용" in text
        assert "안내가 실제 이용에 미치는 효과" in text


def test_report_preserves_the_agreed_action_without_appending_another_verb():
    for action, expected in (
        ("예상 가격을 매입 여부와 매입가 판단에 참고", "활용 목적 · 예상 가격을 매입 여부와 매입가 판단에 참고"),
        ("담당자가 측정 직후 표본별로 분류합니다.", "담당자가 측정 직후 표본별로 분류합니다."),
    ):
        terms = DecisionOverview(action=action, objective_explanation="조건을 확인한 뒤 검토합니다.")
        assert _purpose(terms, "") == expected


def test_report_writer_sees_only_customer_summary_and_reuses_validated_text():
    report = _sample_report(living=False)
    report.customer_feedback_summary = "고객에게만 보이는 원문"
    reply = {
        "takeaway": "행사일에는 방문객 수를 적게 예상할 수 있습니다.",
        "prepare": "매장을 열기 전에 확인할 수 있는 정보만 준비하세요.",
        "record": "평소의 방문 예상치와 이번 예측을 따로 적어 두세요.",
        "compare": "영업 후 실제 방문객 수와 각각 얼마나 차이가 났는지 비교하세요.",
    }
    calls = []

    def send(context):
        calls.append(context)
        return TransportResult("completed", json.dumps(reply))

    prompts = Path(__file__).resolve().parents[2] / "prompts"
    report.narrative, status = request_narrative(SimpleNamespace(send=send), prompts, _brief(report))
    assert status == "accepted"
    payload = calls[0].messages[-1][1]
    assert "130.0" in payload and "200.0" in payload
    assert not any(key in payload for key in ("고객에게만 보이는 원문", "2025-10-12", "convex_blend", "published_at", "900.0"))
    saved = CustomerFeedbackReport.model_validate_json(report.model_dump_json())
    html = render_customer_report_html(saved)
    first, second = html.split('<article class="guide')
    assert html.count("<article ") == 2 and reply["takeaway"] in first and reply["prepare"] in second
    for output in (html, render_customer_report_markdown(saved)):
        assert all(output.count(value) == 1 for value in reply.values())
        assert "특수 행사 일정이 없어" in output and "기존 방식과 나란히" in output
    saved.holdout_scored = False
    assert request_narrative(SimpleNamespace(send=send), prompts, _brief(saved)) == (None, "not_approved")
    assert reply["takeaway"] not in render_customer_report_html(saved)
    assert len(calls) == 1


@pytest.mark.parametrize("outcome", ["timeout", "budget", "wrong_numbers", "technical", "malformed", "approval"])
def test_report_writer_falls_back_without_changing_measurements_or_calling_again(outcome):
    report = _sample_report(living=False)
    calls = []

    def send(context):
        calls.append(context)
        if outcome == "budget":
            from harness.studio_worker import _BudgetExhausted
            raise _BudgetExhausted("token_budget_exhausted")
        if outcome == "timeout":
            return TransportResult("timeout")
        if outcome == "malformed":
            return TransportResult("completed", "{")
        bad = {"technical": "가설을 검증한 뒤 최종 모델을 선택했습니다.",
               "wrong_numbers": "방문객 수는 평균 777명 차이가 납니다.",
               "approval": "업무에 즉시 적용하세요."}[outcome]
        return TransportResult("completed", json.dumps(dict.fromkeys(("takeaway", "prepare", "record", "compare"), bad)))

    prompts = Path(__file__).resolve().parents[2] / "prompts"
    report.narrative, status = request_narrative(SimpleNamespace(send=send), prompts, _brief(report))
    assert report.narrative is None and len(calls) == 1
    assert status == {"budget": "token_budget_exhausted", "timeout": "timeout"}.get(outcome, "invalid")
    assert "narrative" not in report.model_dump()
    html = render_customer_report_html(report)
    assert html.count("<article ") == 2 and "130건/일" in html and "새 자료로 확인하는 방법" in html


def test_export_html_pdf_and_cli_roundtrip(tmp_path):
    report = _sample_report(living=True)
    payload_path = tmp_path / "input.json"
    payload_path.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False), encoding="utf-8")
    html_out = tmp_path / "out.html"
    pdf_out = tmp_path / "out.pdf"
    json_out = tmp_path / "normalized.json"

    browser = find_pdf_browser()
    args = ["customer-report", "--input", str(payload_path), "--html", str(html_out), "--json-out", str(json_out)]
    if browser is not None:
        args.extend(["--pdf", str(pdf_out)])
    assert cli_main(args) == 0
    assert html_out.is_file() and "customer-feedback.v1" in html_out.read_text(encoding="utf-8")
    assert json_out.is_file()
    if browser is not None:
        assert pdf_out.is_file()
        pdf_bytes = pdf_out.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 5_000


def test_single_run_report_omits_wave_section(tmp_path):
    report = _sample_report(living=False)
    html_path = tmp_path / "single.html"
    res = render_and_export_customer_report(report, html_path=html_path)
    assert res["template_version"] == "customer-feedback.v1"
    html = html_path.read_text(encoding="utf-8")
    assert "온톨로지 진화 및 지속 갱신 이력" not in html
    assert "이전 예측" not in html and "새 예측" in html
    assert "200건/일" in html and "130건/일" in html


def _write_json(directory, name, payload):
    (directory / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("status, advice", [
    ("rule_first", "규칙을 시험하고"),
    ("blocked_needs_data", "자료를 먼저 확보하고"),
    ("evaluation_criteria_unresolved", "기존 절차를 유지하세요"),
])
def test_consultation_only_explains_scope_without_promising_predictions(status, advice):
    report = build_consultation_report("방문 운영", status, {
        "decision_terms": {"original_option": "<매장> 방문 수", "action": "추가 인력 배치", "decision_time": "개점 전"},
        "proposed_direction": "일별 방문 수를 확인합니다.", "adjustment_reason": "feasibility_limit",
        "infeasible_requests": ["시간별 방문 수"], "open_questions": [], "required_additional_data": ["입장 시각"],
    })
    for rendered in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert all(item in rendered for item in ("&lt;매장&gt; 방문 수", "일별 방문 수", "현재 자료로 확인할 수 있는 범위",
                                                "시간별 방문 수", "입장 시각", advice, "독립 평가를 진행하지 않았습니다"))
        assert "harness predict" not in rendered and "성적표" not in rendered


def test_temporal_caption_uses_the_registered_interval_instead_of_the_rule_name():
    key = "same_weekday_four_weeks"
    label = humanize_rule("temporal:" + key, temporal_rules={key: {"operation": "month_lag", "periods": 9}})
    assert label == "9개월 전 실적 규칙"
    assert "4주" not in humanize_rule("temporal:" + key)


def test_development_comparison_shows_evidence_but_never_grants_approval():
    report = _sample_report(living=False)
    report.recommendation_code = "search_only"
    report.holdout_scored = False
    report.comparison_stage = "개발 탐색"
    report.design_summary = DesignJournalSummary(
        status="search_only", completed_search=3, selected_bundle_id="private-identifier",
    )
    report.evaluation_count = 100
    report.comparisons = [MetricComparisonItem(
        label="전체 정답률", model_value=.875, baseline_value=.75, unit="비율(0~1)",
        lower_is_better=False, is_primary=True,
    )]
    brief = _brief(report)
    assert not brief.approved and not brief.reuse
    for text in render_customer_report_html(report), render_customer_report_markdown(report):
        for value in ("87.50%", "75.00%", "정답률", "개발 자료", "독립 평가를 실시하지 않아", "기존 업무 절차"):
            assert value in text
        for value in ("최종 평가", "검증 100건", "시범 사용 권고", "private-identifier", "입력 양식 받기"):
            assert value not in text
    report.design_summary.selected_bundle_id = None
    assert not _brief(report).values
    report.design_summary.selected_bundle_id = "private-identifier"
    report.comparison_stage = "공식 봉인 평가"
    assert not _brief(report).values


@pytest.mark.parametrize(("receipt", "explanation", "step"), [
    ("미달", "따로 남겨 둔 자료에서 기준을 통과하지 못했습니다", "새 자료"),
    ("실행 실패", "검증을 완료하지 못했습니다", "실행 기록"),
    ("기록 미확인", "검증을 완료하지 못했습니다", "실행 기록"),
    ("통과", "추가 확인이 필요합니다", "재현성"),
])
def test_pre_holdout_report_distinguishes_verification_outcomes(receipt, explanation, step):
    report = _sample_report(living=False)
    report.recommendation_code = "confirmation_failed"
    report.holdout_scored = False
    report.safety_gates = []
    report.audit_receipts = [AuditReceiptItem(label="숨은 검증", value=receipt)]
    report.design_summary = DesignJournalSummary(
        status="confirmation_failed", failure_stage="confirmation", completed_search=11,
        selected_bundle_id="model-identifier",
    )
    brief = _brief(report)
    assert not brief.values and not brief.reuse and not brief.approved
    for text in render_customer_report_html(report), render_customer_report_markdown(report):
        for value in (explanation, step, "기존 절차", "적용 보류"):
            assert value in text
        if receipt != "미달":
            assert "기준 미달" not in text
        assert "시범 사용 권고" not in text and "model-identifier" not in text


def test_blocked_research_only_lists_current_questions_after_acceptance():
    report = build_consultation_report("매출 예측", "blocked_needs_data", {
        "decision_terms": {"action": "인력 배치", "decision_time": "전날 마감 후"},
        "ready_for_ontology": True, "open_questions": ["매장별 다음 날 매출 예측에 동의하시나요?"],
        "data_limitations": ["매장 일정의 확정 시점이 불분명합니다."],
    }, unresolved=["예측할 매출 기록이 비어 있습니다."])
    assert report.limitations == ["예측할 매출 기록이 비어 있습니다.", "매장 일정의 확정 시점이 불분명합니다."]
    assert "동의하시나요" not in render_customer_report_html(report)


@pytest.mark.parametrize("verdict", ["deploy_ml", "deploy_rule"])
def test_verified_score_does_not_clear_operational_conditions(tmp_path, verdict):
    run = tmp_path / "07_design_run"
    run.mkdir()
    conditions = ["영업일 확정 시점을 확인하세요.", "전날 매출의 정정 이력을 점검하세요."]
    _write_json(tmp_path, "pipeline_summary.json", {"status": "running", "deployment_conditions": conditions})
    _write_json(run, "report.json", {"deployment_recommendation": verdict})
    evidence = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": verdict,
        "primary_metric": "mae", "strongest_baseline": "constant_mean", "metrics": {"mae": 2.0},
        "strongest_baseline_result": {"metrics": {"mae": 3.0 if verdict == "deploy_ml" else 2.0}},
        "official_gate_results": {"mean_max": True},
    }
    _write_json(run, "holdout.json", evidence)
    report = CustomerFeedbackReport.model_validate_json(build_report_from_run(run).model_dump_json())
    assert report.holdout_scored and report.comparisons[0].model_value == 2.0
    assert report.deployment_recommendation is None and report.recommendation_code == "pending_operations"
    assert report.prediction_command is None and report.prediction_template is None
    assert report.deployment_conditions == conditions
    for rendered in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert all(text in rendered for text in ("독립 평가를 통과", "업무 적용 보류", *conditions))
        assert "사용 권고" not in rendered and "input_template.csv" not in rendered
    _write_json(run, "holdout.json", {**evidence, "official_gate_results": {"mean_max": False}})
    failed = build_report_from_run(run)
    assert failed.recommendation_code == "hold_needs_data_or_enrichment"
    assert all(text in render_customer_report_markdown(failed) for text in ("기준 미달", *conditions))


@pytest.mark.parametrize("verdict, subject", [("deploy_ml", "시범 사용 권고"), ("deploy_rule", "규칙 사용 권고")])
def test_pipeline_reuse_is_limited_to_final_approval(tmp_path, verdict, subject):
    run = tmp_path / "07_design_run"
    run.mkdir()
    _write_json(run, "design_package.json", {"agreement": {"handoff": {
        "decision_terms": {"original_option": "혼잡을 줄이고 싶어요", "action": "안내 인력 배치", "decision_time": "개점 전"},
        "proposed_direction": "다음 날 방문 수 예측", "adjustment_reason": "added_value",
    }}})
    _write_json(run, "report.json", {"deployment_recommendation": verdict, "split_mode": "kfold"})
    assert build_report_from_run(run).prediction_command is None
    evidence = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": verdict,
        "primary_metric": "mae", "strongest_baseline": "constant_mean", "metrics": {"mae": 2.0},
        "strongest_baseline_result": {"metrics": {"mae": 3.0 if verdict == "deploy_ml" else 2.0}},
        "delivery_disclosure": {"availability_tier": "tier_1_observed_available_at"},
        "official_gate_results": {"mean_max": True},
    }
    _write_json(run, "holdout.json", evidence)
    report = CustomerFeedbackReport.model_validate_json(build_report_from_run(run).model_dump_json())
    assert report.prediction_command == "harness predict --run-dir <실행 폴더> --data <신규.csv> --output <예측.csv>"
    assert report.consultation_summary["처음 요청"] == "혼잡을 줄이고 싶어요"
    assert "기록된 자료 제공 시각" in report.timestamp_notice
    for rendered in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert all(item in rendered for item in ("다음 날 방문 수 예측", "개점 전", subject, "안내 인력 배치",
                                                "기존 방식과 나란히", "실제 업무에서의 효과"))
        assert not any(item in rendered for item in ("harness predict", "input_template.csv", "조정 이유"))
    template = tmp_path / "input_template.csv"
    template.write_text("date", encoding="utf-8")
    html = tmp_path / "customer_report.html"
    render_and_export_customer_report(report, html_path=html)
    assert 'href="input_template.csv" download' in html.read_text(encoding="utf-8")
    if verdict == "deploy_rule":
        assert "새 예측" not in render_customer_report_markdown(report)
        assert render_customer_report_html(report).count('class="bar"') == 1
    _write_json(run, "holdout.json", {**evidence, "official_gate_results": {"mean_max": False}})
    failed = build_report_from_run(run)
    for rendered in (render_customer_report_html(failed), render_customer_report_markdown(failed)):
        assert "기존 절차를 유지" in rendered and "허용 범위" in rendered and "harness predict" not in rendered
    render_and_export_customer_report(failed, html_path=html)
    assert "input_template.csv" not in html.read_text(encoding="utf-8")


def test_needs_enrichment_report_preserves_model_and_operator_requests(tmp_path):
    _write_json(tmp_path, "state.json", {
        "status": "needs_enrichment",
        "enrichment": {
            "missing_signals": ["행사 일정", "전날 재고"],
            "reason": "방문 증가와 공급 중단을 구분할 수 없습니다.",
        },
    })
    _write_json(tmp_path, "operator_data_requests.json", {"interim_behavior": "일정을 직접 확인합니다.", "requests": [{
        "title": "운영 행사표", "why_needed": "인력 배치 전에 방문 증가를 확인하기 위해 필요합니다.",
        "failure_cause": "공개 자료에 행사별 변경 이력이 없습니다.",
        "required_columns": ["event_date", "published_at"],
        "required_timestamp_column": "published_at",
        "expected_cadence": "daily", "interim_behavior": "일정을 직접 확인합니다.",
        "operator_action": "published_at은 시간대를 포함한 ISO 8601 형식으로 제공해 주세요.",
    }]})
    report = build_report_from_run(tmp_path, service_name="방문 운영")

    paths = render_and_export_customer_report(
        report, json_path=tmp_path / "customer.json", html_path=tmp_path / "customer.html",
        md_path=tmp_path / "customer.md",
    )
    payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert report.recommendation_code == "hold_needs_data_or_enrichment"
    assert payload["design_summary"]["enrichment"] == {
        "missing_signals": ["행사 일정", "전날 재고"],
        "reason": "방문 증가와 공급 중단을 구분할 수 없습니다.",
    }
    assert payload["operator_requests"][0]["failure_cause"] == "공개 자료에 행사별 변경 이력이 없습니다."
    assert payload["operator_requests"][0]["why_needed"] == "인력 배치 전에 방문 증가를 확인하기 위해 필요합니다."
    assert payload["operator_requests"][0]["expected_cadence"] == "daily"
    for key in ("html", "md"):
        rendered = Path(paths[key]).read_text(encoding="utf-8")
        assert all(item in rendered for item in ("추가 자료가 필요합니다", "방문 증가와 공급 중단을 구분할 수 없습니다.",
                                                  "행사 일정", "전날 재고", "적용 보류"))
        assert not any(item in rendered for item in ("published_at", "ISO 8601", "needs_enrichment", "운영 행사표"))
    assert "ISO 8601" in payload["operator_requests"][0]["operator_action"]
    assert payload["operator_requests"][0]["interim_behavior"] == "일정을 직접 확인합니다."


def test_markdown_uses_plain_language_and_averages_development_importance(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "binary", "split_mode": "stratified_kfold"})
    _write_json(tmp_path, "design_package.json", {
        "decision_terms": {"prediction_target": "당일 혼잡 발생 여부", "action": "안내 인력 배치 검토",
                           "critical_slices": ["주말"]},
        "data_limitations": ["K-fold, OOF, Leakage, ECE, RMSLE, PR-AUC, Brier, baseline_gain",
                             "정적 스냅샷으로 검증했습니다. static 입력은 언제 알 수 있었는지 확인이 필요합니다."],
        "ontology": {"entities": [{"properties": [
            {"name": "previous_demand", "meaning": "전날 수요 | 확정 실적. 정정된 기록은 별도입니다."},
            {"name": "temperature", "meaning": "관측 기온", "sources": [{"column": "temp_raw"}]},
        ]}]},
    })
    _write_json(tmp_path, "report.json", {
        "candidate_id": "linear_regularized", "primary_metric": "roc_auc", "search_qualified": True,
        "confirmation": {"evaluated": True, "passed": True}, "leakage_check": {"passed": True},
        "feature_importance": {"by_fold": {
            "fold-1": {
                "method": "search_permutation", "status": "scored", "features": [
                    {"feature": "previous_demand", "importance": 0.09},
                    {"feature": "temp_raw", "importance": 0.03},
                    *({"feature": f"입력 {i}", "importance": i / 1000} for i in range(1, 8)),
                ],
            },
            "fold-2": {
                "method": "search_permutation", "status": "scored", "features": [
                    {"feature": "previous_demand", "importance": 0.03},
                    {"feature": "temp_raw", "importance": 0.11},
                ],
            },
            "fold-3": {
                "method": "native_absolute_coefficient", "status": "scored", "features": [
                    {"feature": "행사|예약", "importance": 0.4},
                ],
            },
        }},
    })
    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "roc_auc", "strongest_baseline": "class_prior", "metrics": {"roc_auc": 0.75, "brier": 0.09},
        "strongest_baseline_result": {"metrics": {"roc_auc": 0.50, "brier": 0.18}},
        "slices": [{"slice_id": "주말", "row_count": 7, "fold_row_count": 11, "status": "scored",
                    "model_score": 0.80, "rule_score": 0.50, "strongest_rule": "class_prior"}],
    })
    report = build_report_from_run(tmp_path)
    rendered = render_customer_report_markdown(report)

    assert re.findall(r"^## (.+)$", rendered, re.MULTILINE) == ["구별 점수 0.5점 → 0.75점"]
    assert report.decision_overview.input_examples == ["관측 기온", "전날 수요 | 확정 실적", "입력 7"]
    assert report.primary_metric_name == "분류 판별력(ROC AUC)"
    assert report.feature_importance[0].features[0].importance == pytest.approx(0.09)
    assert report.feature_importance[2].features[0].feature == "행사|예약"
    assert report.comparisons[1].unit == "확률 제곱"
    restored = CustomerFeedbackReport.model_validate_json(report.model_dump_json())
    assert render_customer_report_markdown(restored) == rendered
    for output in (rendered, render_customer_report_html(restored)):
        assert all(word in output for word in ("당일 혼잡 발생 여부", "안내 인력 배치", "주말 7건", "검증 11건",
                                                "관측 기온", "전날 수요", "0.75점", "0.5점"))
        assert not re.search(r"ROC[ -]AUC|PR[ -]AUC|Brier|RMSLE?|K-fold|Holdout|Confirmation|OOF|Leakage|\bECE\b|baseline_gain|static|정적 스냅샷", output, re.I)
        assert not any(word in output for word in ("previous_demand", "temp_raw", "linear_regularized",
                                                   "행사|예약", "확률 제곱", "입력 6", "측정 구간", "중요도"))
    assert "전날 수요 \\| 확정 실적" in rendered


def test_summary_uses_agreed_unit_and_actual_rules_for_overall_and_critical_slice(tmp_path):
    run = tmp_path / "07_design_run"
    package = tmp_path / "04_package"
    run.mkdir()
    package.mkdir()
    _write_json(package, "design_package.json", {
        "decision_terms": {"prediction_target": "주문별 배달 소요 시간(분)", "critical_slices": ["주말"],
                           "action": "배차 담당자의 내부 참고용으로만 사용합니다."},
        "ontology": {"entities": [{"properties": [
            {"name": "estimate", "meaning": "접수 당시 안내 시간(분). 이후 변경 내역은 제외합니다.",
             "sources": [{"column": "initial_eta"}]},
        ]}]},
    })
    _write_json(run, "report.json", {"split_mode": "group_kfold", "candidate_id": "model_raw_id"})
    _write_json(run, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "mae", "strongest_baseline": "feature:initial_eta", "metrics": {"mae": 8.799},
        "strongest_baseline_result": {"metrics": {"mae": 11.9651}},
        "slices": [{"slice_id": "주말", "row_count": 1040, "status": "scored",
                    "model_score": 10.50, "rule_score": 13.19, "strongest_rule": "constant_median"}],
    })
    report = CustomerFeedbackReport.model_validate_json(build_report_from_run(run).model_dump_json())
    assert report.comparisons[0].model_value == 8.799
    assert report.target_unit == report.slice_comparisons[0].unit == "분"
    assert "개발 때는 자료를 시간순으로 나누지 않았습니다" in " ".join(report.executive_points)
    for summary in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert all(item in summary for item in (
            "주문별 배달 소요 시간", "접수 당시 안내 시간", "11분 58초", "8분 48초", "3분 10초", "26.5% 감소",
            "주말 1,040건", "전체 중앙값", "13분 11초", "10분 30초", "배차 담당자의 내부 참고용",
        ))
        assert not any(item in summary for item in ("feature:", "model_raw_id", "실제값 단위"))


def _named_rule_report(tmp_path, *, named="feature:count", record=True, final=True, match=True):
    from harness.contracts.common import canonical_sha256

    policy = {"comparison_rule_id": named, "allowed_fallback_rule_ids": None}
    agreement_sha256 = canonical_sha256({"receipt": "synthetic test"})
    choice = {"primary_metric": "mae", "comparison_rule_id": named, "comparison_search_score": 7.4,
              "policy_sha256": canonical_sha256(policy), "agreement_sha256": agreement_sha256 if match else "0" * 64}
    _write_json(tmp_path, "design_package.json", {
        "agreement_sha256": agreement_sha256,
        "decision_terms": {"rule_policy": policy, "prediction_target": "측정값(MPa)"},
        "ontology": {"entities": [{"properties": [{"name": "count", "meaning": "요청 건수"}]}]},
    })
    _write_json(tmp_path, "recipe.json", {"task": "regression", "target_col": "y"})
    _write_json(tmp_path, "report.json", {
        "primary_metric": "mae", "deployed_rule": "constant_mean", "strongest_baseline": "constant_median",
        "rule_choice": choice if record else None, "pre_holdout_recommendation": "deploy_rule",
    })
    if final:
        _write_json(tmp_path, "holdout.json", {
            "status": "OFFICIAL_HOLDOUT_SCORED", "pre_holdout_recommendation": "deploy_rule",
            "deployment_recommendation": "deploy_rule", "primary_metric": "mae",
            "deployed_rule": "constant_mean", "strongest_baseline": "constant_median",
            "metrics": {"mae": 3.1}, "strongest_baseline_result": {"metrics": {"mae": 2.4}},
            "registered_baseline_metrics": {"feature:count": {"mae": 6.2}},
        })
    return build_report_from_run(tmp_path)


def test_report_distinguishes_agreed_comparison_executed_rule_and_scoring_benchmark(tmp_path):
    report = CustomerFeedbackReport.model_validate_json(_named_rule_report(tmp_path).model_dump_json())
    assert report.holdout_scored
    assert report.deployment_recommendation == "deploy_rule"
    assert "전체 평균" in report.official_model_name
    assert "전체 중앙값" in report.strongest_rule_name
    assert report.comparisons[0].model_value == 3.1 and report.comparisons[0].baseline_value == 2.4
    assert report.agreed_rule_measurement.rule_id == "feature:count"
    assert report.agreed_rule_measurement.phase == "holdout" and report.agreed_rule_measurement.score == 6.2
    for render in (render_customer_report_markdown, render_customer_report_html):
        body = render(report)
        assert "합의한 비교 규칙 · 독립 평가" in body and "요청 건수" in body and "6.2MPa" in body
        assert "7.4MPa" not in body and "feature:count" not in body


@pytest.mark.parametrize("named,record,match", [(None, False, True), ("feature:unmeasured", False, True),
                                                ("feature:unmeasured", True, False)])
def test_report_does_not_turn_unmeasured_or_disagreed_comparator_into_named_score(tmp_path, named, record, match):
    report = _named_rule_report(tmp_path, named=named, record=record, match=match)
    assert report.agreed_rule_measurement is None
    assert "agreed_rule_measurement" not in report.model_dump(mode="json")
    assert "합의한 비교 규칙" not in render_customer_report_markdown(report)
    assert report.comparisons[0].baseline_value == 2.4


def test_receipted_agreed_search_score_is_not_an_official_score_or_prediction_permission(tmp_path):
    report = _named_rule_report(tmp_path, final=False)
    assert report.holdout_scored is False and report.prediction_template is None
    assert report.agreed_rule_measurement.phase == "search"
    assert report.agreed_rule_measurement.score == 7.4
    for render in (render_customer_report_markdown, render_customer_report_html):
        body = render(report)
        assert "합의한 비교 규칙 · 개발 탐색" in body and "7.4MPa" in body
        assert "이 규칙의 독립 평가 점수는 확인되지 않았습니다." in body
        assert "합의한 비교 규칙 · 독립 평가" not in body


def test_post_assessment_advice_is_labelled_separately_from_evidence_and_prediction(tmp_path):
    run = tmp_path / "07_design_run"
    run.mkdir()
    report = _named_rule_report(run)
    official = report.comparisons
    template = report.prediction_template
    report.study_decision = {"status": "completed", "decision": {
        "action": "close_current_study", "reason": "기록한 근거를 보존합니다.",
    }}
    brief = _brief(report)
    assert brief.approved and brief.reuse
    assert report.comparisons == official and report.prediction_template == template
    assert "기술 검증 통과" in brief.status and "3.1MPa" in brief.headline
    assert brief.action.startswith("AI 검토 제안: 이 연구는 여기서 마치는 것을 제안합니다.")
    assert "자동으로 시작하지 않았습니다" in brief.action


def test_failed_official_score_still_reports_named_comparison_but_never_offers_prediction(tmp_path):
    run = tmp_path / "07_design_run"
    run.mkdir()
    _named_rule_report(run)
    receipt = json.loads((run / "holdout.json").read_text(encoding="utf-8"))
    _write_json(run, "holdout.json", {
        **receipt, "deployment_recommendation": "hold_needs_data_or_enrichment",
        "official_gate_results": {"max_mean": False},
    })
    report = build_report_from_run(run)
    assert report.holdout_scored and report.agreed_rule_measurement.phase == "holdout"
    assert "합의한 비교 규칙 · 독립 평가" in render_customer_report_markdown(report)
    assert not _brief(report).approved and report.prediction_template is None


def test_secondary_reference_stays_on_its_own_evaluation_and_never_changes_the_decision(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "regression", "target_col": "y"})
    _write_json(tmp_path, "design_package.json", {"decision_terms": {"prediction_target": "측정값(MPa)"}})
    search = {
        "stage": "confirmation", "status": "QUALIFIED", "search_qualified": True,
        "primary_metric": "mae", "strongest_baseline": "constant_mean", "metrics": {"mae": 1.13},
        "baselines": {"constant_mean": {"mae": 6.30}, "constant_median": {"mae": 6.37}},
    }
    _write_json(tmp_path, "report.json", search)
    evidence = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "pre_holdout_recommendation": "deploy_ml", "primary_metric": "mae", "metrics": {"mae": 0.81},
        "strongest_baseline": "constant_mean", "strongest_baseline_result": {"metrics": {"mae": 5.38}},
    }
    _write_json(tmp_path, "holdout.json", evidence)
    old = build_report_from_run(tmp_path)
    assert old.target_unit == "MPa"
    for page in (render_customer_report_markdown(old), render_customer_report_html(old)):
        assert "개발 자료에서만 비교" in page and "전체 중앙값 6.37MPa" in page
        assert "새 예측 1.13MPa" in page and "5.24MPa 감소" in page
        assert "5.38MPa" in page and "0.81MPa" in page
    _write_json(tmp_path, "report.json", {**search, "search_qualified": False})
    assert "6.37MPa" not in render_customer_report_markdown(build_report_from_run(tmp_path))
    _write_json(tmp_path, "report.json", search)
    evidence["registered_baseline_metrics"] = {"constant_mean": {"mae": 5.38}, "constant_median": {"mae": .7}}
    _write_json(tmp_path, "holdout.json", evidence)
    new = build_report_from_run(tmp_path)
    assert old.comparisons == new.comparisons and old.recommendation_code == new.recommendation_code
    for page in (render_customer_report_markdown(new), render_customer_report_html(new)):
        assert "독립 평가 추가 비교" in page and "전체 중앙값 0.7MPa" in page and "0.11MPa 증가" in page
        assert "개발 자료에서만 비교" not in page and "6.37MPa" not in page


def test_report_never_infers_target_unit_from_columns_or_incidental_time_mentions(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "regression", "target_col": "waiting_min"})
    _write_json(tmp_path, "design_package.json", {"decision_terms": {
        "prediction_target": "15분 뒤 대기 인원(추정)", "error_asymmetry": "5분 단위로 검토합니다.",
    }})
    _write_json(tmp_path, "report.json", {"metrics": {"mae": 2.2}, "strongest_baseline_metrics": {"mae": 3.3}})
    report = build_report_from_run(tmp_path)
    assert report.target_unit == report.comparisons[0].unit == ""
    assert "실제값 단위" not in render_customer_report_markdown(report)
    assert build_report_from_run(tmp_path, metric_unit="명").comparisons[0].unit == "명"


@pytest.mark.parametrize("timing, expected", [
    ("각 달의 monthly_total이 확정됐다고 가정한 월말", "각 달의 기록값이 확정됐다고 가정한 월말"),
    ("매월 말 당월 reading 값이 확정된다고 가정한 시점", "매월 말 당월 기록값이 확정된다고 가정한 시점"),
    ("매월 말 count가 확정된 직후", "매월 말 기록값이 확정된 직후"),
    ("월말에 집계가 확정된 직후", "월말에 집계가 확정된 직후"),
])
def test_report_keeps_timing_and_assumptions_when_hiding_column_ids(tmp_path, timing, expected):
    _write_json(tmp_path, "recipe.json", {"task": "regression"})
    _write_json(tmp_path, "design_package.json", {"decision_terms": {
        "prediction_target": "다음 달 합계", "action": "기록 대조", "decision_time": timing,
    }})
    _write_json(tmp_path, "report.json", {"task": "regression"})
    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "mae", "metrics": {"mae": 3},
        "strongest_baseline_result": {"metrics": {"mae": 4}},
    })
    report = build_report_from_run(tmp_path)
    assert report.decision_overview.decision_time == timing
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert expected in output
        if timing != expected:
            assert timing not in output


def test_numeric_report_uses_published_difference_in_customer_units_and_explains_priority(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "regression", "objective_spec": {
        "metric_id": "asymmetric_cost", "params": {"under_cost": 3, "over_cost": 1},
    }})
    _write_json(tmp_path, "design_package.json", {"decision_terms": {
        "prediction_target": "다음 날 버스 이용객 수(명)", "action": "배차 계획", "decision_time": "전날 오후 5시",
    }})
    _write_json(tmp_path, "report.json", {"task": "regression"})
    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "asymmetric_cost", "strongest_baseline": "constant_mean",
        "metrics": {"asymmetric_cost": 61, "mae": 28},
        "strongest_baseline_result": {"metrics": {"asymmetric_cost": 83, "mae": 35}},
    })
    report = build_report_from_run(tmp_path, report_title="버스 배차")
    assert next(row for row in report.comparisons if row.is_primary).model_value == 61
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert all(text in output for text in (
            "다음 날 버스 이용객 수", "활용 목적 · 배차 계획", "전날 오후 5시", "평균 오차", "28명", "35명",
            "실제보다 적게 예측하는 일에 3배",
        ))
        assert "61점" not in output and "항공편" not in output


def test_customer_exports_keep_technical_details_in_json_and_prioritize_failed_checks():
    report = _sample_report(living=False)
    report.limitations = ["행사 기록이 없습니다.", "행사 기록이 없습니다", *[f"주의 {i}" for i in range(20)]]
    report.operator_requests[0].interim_behavior = "자료 요청(action-707b03f3bf8e7abbda70f074)"
    report.executive_points = ["내부 검토 내용입니다."] * 20
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert output.count("행사 기록이 없습니다") == 1
        assert not any(term in output for term in ("주의 2", "내부 검토", "convex_blend", "published_at", "action-"))
    report.safety_gates[0].passed = False
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert "기준 미달" in output and "허용 범위" in output and "시범 사용 권고" not in output
    assert "action-" in report.model_dump_json() and "published_at" in report.model_dump_json()


@pytest.mark.parametrize("metric, label", [("roc_auc", "구별 점수"), ("brier", "확률 오차")])
def test_binary_score_is_not_replaced_by_a_default_threshold(tmp_path, metric, label):
    _write_json(tmp_path, "recipe.json", {"task": "binary", "objective_spec": {"metric_id": metric}})
    _write_json(tmp_path, "report.json", {"task": "binary"})
    _write_json(tmp_path, "holdout.json", {
        "task": "binary", "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": metric, "metrics": {metric: 0.81764 if metric == "roc_auc" else 0.18236},
        "error_diagnostics": {"confusion_matrix": [[75, 5], [15, 25]]},
        "strongest_baseline": "class_prior", "strongest_baseline_result": {
            "metrics": {metric: 0.5 if metric == "roc_auc" else 0.25},
            "error_diagnostics": {"confusion_matrix": [[0, 80], [0, 40]]},
        },
    })
    report = build_report_from_run(tmp_path)
    for output in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert label in output
        assert ("0.8176" if metric == "roc_auc" else "0.1824") in output
        assert ("0.5" if metric == "roc_auc" else "0.25") in output
        assert "예측으로 고른 대상" not in output


def test_binary_tradeoff_is_displayed_only_for_matching_final_populations(tmp_path):
    _write_json(tmp_path, "recipe.json", {
        "task": "binary", "capacity": 40,
        "objective_spec": {"metric_id": "avg_decision_cost", "params": {"miss_cost": 1, "false_alarm_cost": 2}},
    })
    _write_json(tmp_path, "design_package.json", {
        "decision_terms": {"prediction_target": "호텔 예약 취소 여부", "decision_time": "입실 전"},
        "ontology": {"entities": [{"properties": [{"name": "deposit_type", "meaning": "보증금 유형"}]}]},
    })
    _write_json(tmp_path, "report.json", {
        "candidate_id": "lightgbm", "error_diagnostics": {"confusion_matrix": [[50, 10], [30, 10]]},
    })
    reference = {"metrics": {"avg_decision_cost": 0.25}, "error_diagnostics": {"confusion_matrix": [[77, 3], [24, 16]]}}
    holdout = {
        "status": "OFFICIAL_HOLDOUT_SCORED", "task": "binary", "deployment_recommendation": "deploy_ml",
        "strongest_baseline": "category_prior:deposit_type", "metrics": {"avg_decision_cost": 0.20},
        "error_diagnostics": {"confusion_matrix": [[74, 6], [12, 28]]}, "strongest_baseline_result": reference,
    }
    _write_json(tmp_path, "holdout.json", holdout)
    result = CustomerFeedbackReport.model_validate_json(build_report_from_run(tmp_path).model_dump_json())
    for output in (render_customer_report_html(result), render_customer_report_markdown(result)):
        text = re.sub("<[^>]+>", "", output).replace("**", "")
        assert all(term in text for term in (
            "호텔 예약 취소 여부", "입실 전", "최대 40건", "보증금 유형별 과거 비율", "과거 120건",
            "실제 대상 40건 중", "예측으로 고른 대상 34건 중", "12건 더", "잘못 고른 건수",
        ))
        assert ("3건 더 많음" in text or "3건 늘었습니다" in text)
        assert text.count("28건") == 2
        assert not any(term in output for term in ("deposit_type", "lightgbm", "정확도", "수익", "성적표",
                                                    "비용점/건", "매긴 점수", "100건 중", "전화"))
    for matrix in (None, [[80, 0], [1]], [[70, 0], [40, 10]], [[80, 0], [5, 4]], [[80, 0], [-1, 41]]):
        reference["error_diagnostics"]["confusion_matrix"] = matrix
        _write_json(tmp_path, "holdout.json", holdout)
        markdown = render_customer_report_markdown(build_report_from_run(tmp_path))
        assert "실제 대상 40건 중 **28건**" in markdown
        assert "보증금" not in markdown and "건 더" not in markdown


def test_customer_report_explains_phone_priority_using_two_distinct_groups(tmp_path):
    _write_json(tmp_path, "design_package.json", {"decision_terms": {
        "prediction_target": "호텔 예약 취소 여부", "action": "취소 위험이 큰 예약부터 확인 전화를 걸고 대기 손님을 받습니다.",
        "decision_time": "체크인 전",
    }})
    _write_json(tmp_path, "report.json", {"task": "binary"})
    holdout = {
        "task": "binary", "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "avg_decision_cost", "metrics": {"avg_decision_cost": 0.164587},
        "strongest_baseline_result": {"metrics": {"avg_decision_cost": 0.251570}},
        "error_diagnostics": {"confusion_matrix": [[14486, 495], [2940, 5957]]},
    }
    _write_json(tmp_path, "holdout.json", holdout)
    report = build_report_from_run(tmp_path)
    md = render_customer_report_markdown(report)
    assert md.startswith("# 호텔 예약 취소 여부")
    assert "취소 위험이 큰 예약부터 확인 전화를 걸고 대기 손님을 받습니다." in md and "체크인 전" in md
    assert "실제 대상 100건 중 **약 67건**을 찾아냈습니다." in md
    assert "예측으로 고른 대상 100건 중 **약 92건**이 실제 대상이었습니다." in md
    html = render_customer_report_html(report)
    panels = re.findall(r'<div class="marks" aria-hidden="true">(.+?)</div>', html)
    assert [panel.count('class="hit"') for panel in panels] == [67, 92]
    assert all(panel.count("</i>") == 100 for panel in panels)
    assert not any(term in html + md for term in ("정밀도", "재현율", "34.6%", "정확도"))
    holdout["error_diagnostics"]["confusion_matrix"] = [[14981, 0], [8897, 0]]
    _write_json(tmp_path, "holdout.json", holdout)
    empty = render_customer_report_markdown(build_report_from_run(tmp_path))
    assert "실제 대상 8,897건 중 **0건**" in empty and "예측으로 고른 대상" not in empty


def test_gate_report_explains_arrival_time_and_keeps_the_operational_check(tmp_path):
    _write_json(tmp_path, "design_package.json", {"decision_terms": {
        "prediction_target": "출발 게이트에서 도착 게이트까지 걸리는 시간(분)", "decision_time": "출발 알림을 받는 즉시",
        "error_importance": "마중 준비", "action": "운영 전 알림 수신 시각과 시간표를 확인합니다.",
        "critical_slices": ["출발 지연 시간이 20분 이상인 항공편"],
    }, "ontology": {"entities": [{"properties": [
        {"name": "schedule", "meaning": "시간표상 소요 시간(분)"},
    ]}]}})
    _write_json(tmp_path, "report.json", {"task": "regression"})
    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml", "primary_metric": "mae",
        "strongest_baseline": "feature:schedule", "metrics": {"mae": 4.25},
        "strongest_baseline_result": {"metrics": {"mae": 6.5}},
        "slices": [{"slice_id": "출발 지연 시간이 20분 이상인 항공편", "row_count": 204, "status": "scored",
                    "model_score": 8, "rule_score": 7, "strongest_rule": "feature:schedule"}],
    })
    report = build_report_from_run(tmp_path)
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert all(text in output for text in (
            "출발 게이트에서 도착 게이트까지 걸리는 시간(분)", "출발 알림을 받는 즉시", "예측과 실제 결과는 평균",
            "4분 15초", "6분 30초", "2분 15초", "출발 지연 시간이 20분 이상인 항공편 204건",
            "비교 기준 7분 → 새 예측 8분 (성능 하락)", "운영 전 알림 수신 시각과 시간표를 확인하세요.",
        ))
        assert not any(text in output for text in ("마중 나갈 시간", "예약", "8분 48초", "schedule", "mae"))


def test_matched_partition_supplies_sample_sizes_and_overlap_warning(tmp_path):
    run = tmp_path / "07_design_run"
    splits = tmp_path / "05_splits"
    run.mkdir()
    splits.mkdir()
    _write_json(run, "report.json", {"primary_metric": "mae"})
    _write_json(run, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "seal": {"holdout_sha256": "a" * 64}, "strongest_baseline": "constant_mean",
        "metrics": {"mae": 0.0}, "strongest_baseline_result": {"metrics": {"mae": 0.4}},
    })
    for digest, matched in (("b", False), ("a", True)):
        _write_json(splits, "data_partition.json", {"holdout_sha256": digest * 64, "holdout_rows": 50,
                                                    "development_rows": 350, "overlapping_holdout_rows": 10})
        report = build_report_from_run(run)
        for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
            for term in ("350건", "50건", "10건은 예측을 만들 때 본 자료와 조건이 같아"):
                assert (term in output) is matched
            assert "0.4" in output and "100.0% 감소" in output


def test_agreed_population_uses_scored_count_instead_of_entire_partition(tmp_path):
    run = tmp_path / "07_design_run"
    splits = tmp_path / "05_splits"
    run.mkdir()
    splits.mkdir()
    _write_json(run, "report.json", {"primary_metric": "mae"})
    _write_json(run, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "seal": {"holdout_sha256": "a" * 64}, "strongest_baseline": "constant_mean",
        "metrics": {"mae": 0.2}, "strongest_baseline_result": {"metrics": {"mae": 0.4}},
        "primary_slice_id": "결승전", "scored_rows": 12,
    })
    _write_json(splits, "data_partition.json", {"holdout_sha256": "a" * 64, "holdout_rows": 50,
                                                "development_rows": 350})
    report = build_report_from_run(run)
    assert report.evaluation_count == 12 and "결승전" in report.evaluation_window_summary
    for output in (render_customer_report_markdown(report), render_customer_report_html(report)):
        assert "결승전" in output and "12건" in output and "350건" in output


def test_transport_failed_status_is_readable_in_customer_exports(tmp_path):
    _write_json(tmp_path, "state.json", {"status": "transport_failed"})
    report = build_report_from_run(tmp_path, service_name="방문 운영")

    assert report.design_summary.status == "transport_failed"
    for rendered in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert "연결 문제로 분석을 마치지 못했습니다" in rendered
        assert "transport_failed" not in rendered


def test_markdown_only_accepts_older_report_and_escapes_untrusted_text(tmp_path):
    payload = _sample_report(living=False).model_dump(mode="json")
    for field in ("feature_importance", "validation_summary"):
        payload.pop(field)
    payload["limitations"] = ["<확인>\n## 새 제목", "<script>bad()</script>\n## Injected heading"]
    report = CustomerFeedbackReport.model_validate(payload)
    result = render_and_export_customer_report(report, md_path=tmp_path / "nested" / "report.md")

    markdown = Path(result["md"]).read_text(encoding="utf-8")
    assert markdown == render_customer_report_markdown(report)
    assert "참고한 정보" not in markdown
    assert "&lt;확인&gt; ## 새 제목" in markdown
    assert "\n## 새 제목" not in markdown and "<script>" not in markdown
    assert "html" not in result and "pdf" not in result and "json" not in result


def test_design_report_rule_preserves_decision_terms_and_operator_request(tmp_path):
    from harness.model_lab.orchestration.journal import DesignJournal

    journal = DesignJournal(tmp_path)
    journal.record({
        "status": "deploy_rule", "turns": 2, "selected_bundle_id": None, "candidates": [],
        "rule_recommendation": {
            "eligible_rule": "constant_mean", "strongest_baseline": "constant_mean", "primary_metric": "mae",
            "metrics": {"mae": 13.0}, "strongest_baseline_metrics": {"mae": 13.0},
        },
    }, "rule_recommended")
    _write_json(tmp_path, "recipe.json", {"task": "regression", "target_col": "count"})
    _write_json(tmp_path, "design_package.json", {
        "service_name": "방문 운영", "decision_terms": {
            "prediction_target": "다음 날 방문자 수", "action": "추가 안내 인력 검토",
            "error_importance": "안내 인력 혼잡 대응", "error_asymmetry": "과소 예측 부담이 더 큼",
            "critical_slices": ["행사일"],
        },
        "ontology": {"observations": [{"kind": "caveat", "summary": "행사 변경 시각이 없음"}]},
        "data_limitations": ["휴일 기록은 1년 분량입니다."],
    })
    _write_json(tmp_path, "operator_data_requests.json", {
        "interim_behavior": "행사일에는 수동 확인",
        "requests": [{
            "title": "행사 일정", "priority": "high_value_enrichment", "why_needed": "변경 일정 확인",
            "join_keys": ["date"], "required_columns": ["date", "published_at"],
            "required_timestamp_column": "published_at", "expected_cadence": "변경마다",
            "operator_action": "행사 일정 전달", "interim_behavior": "일정 수동 확인",
        }],
    })

    result = build_report_from_run(tmp_path, metric_unit="명")
    assert result.recommendation_code == "ready_for_holdout"
    assert result.pre_holdout_recommendation == "deploy_rule"
    assert result.deployment_recommendation is None
    assert result.holdout_scored is False
    assert result.design_summary.journal_entries == 1
    assert result.design_summary.recommended_rule == "constant_mean"
    assert result.audit_receipts[0].value == "통과"
    assert result.decision_overview.objective_spec.metric_id == "mae"
    assert result.operator_requests[0].priority == "high_value_enrichment"
    assert result.operator_requests[0].join_keys == ["date"]
    assert result.operator_requests[0].expected_cadence == "변경마다"
    assert result.operator_requests[0].interim_behavior == "일정 수동 확인"
    html = render_customer_report_html(result)
    assert result.operator_interim_behavior == "행사일에는 수동 확인"
    assert result.decision_overview.action == "추가 안내 인력 검토"
    assert result.decision_overview.critical_slices == ["행사일"]
    assert "적용 기준을 충족한 전체 평균 기준 규칙" in result.design_summary.selection_explanation
    for text in ("다음 날 방문자 수", "과소 예측 부담이 더 큼", "최종 평가가 남았습니다",
                 "휴일 기록은 1년 분량입니다.", "기존 절차를 유지하세요"):
        assert text in html
    assert not any(word in html for word in ("13명", "연결 키", "제공 주기", "published_at", "새 예측"))


@pytest.mark.parametrize("baseline_field", ["baselines", "baseline_metrics"])
def test_referee_report_keeps_search_and_official_scoring_separate(tmp_path, baseline_field):
    _write_json(tmp_path, "report.json", {
        "candidate_id": "linear_regularized", "primary_metric": "mae",
        "deployment_recommendation": "deploy_ml", "search_qualified": True,
        "confirmation": {"evaluated": True, "passed": True}, "leakage_checks": {"passed": True},
        "metrics": {"mae": 1.0}, baseline_field: {"constant_mean": {"mae": 2.0}},
        "strongest_baseline": "constant_mean",
    })
    _write_json(tmp_path, "recipe.json", {"task": "regression", "target_col": "count"})
    search = build_report_from_run(tmp_path, metric_unit="건")
    assert search.recommendation_code == "ready_for_holdout"
    assert search.comparison_stage == "개발 탐색"
    assert search.comparisons[0].baseline_value == 2.0

    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "primary_metric": "mae", "strongest_baseline": "constant_mean", "metrics": {"mae": 8.0},
        "strongest_baseline_result": {"metrics": {"mae": 4.0}},
        "secondary_gate_results": {"rmse_max": False},
        "slices": {"by_fold": {"holdout": [{
            "slice_id": "busy", "fold_id": "holdout", "row_count": 2, "fold_row_count": 3,
            "primary_metric": "mae", "strongest_rule": "constant_mean", "model_score": 6.0,
            "rule_score": 3.0, "status": "scored",
        }]}},
        "error_diagnostics": {"largest_errors": [{
            "row_number": 2, "actual": 20.0, "prediction": 10.0, "absolute_error": 10.0,
            "strongest_baseline_absolute_error": 3.0,
        }]},
    })
    official = build_report_from_run(tmp_path, metric_unit="건")
    assert official.holdout_scored is True
    assert official.pre_holdout_recommendation == "deploy_ml"
    assert official.recommendation_code == official.deployment_recommendation == "hold_needs_data_or_enrichment"
    assert official.comparisons[0].model_value == 8.0
    assert official.comparisons[0].baseline_value == 4.0
    assert official.slice_comparisons[0].row_count == 2
    assert official.slice_comparisons[0].partition_row_count == 3
    assert official.large_error_cases[0].baseline_error == 3.0
    assert {item.label: item.value for item in official.audit_receipts} == {
        "개발 탐색": "통과", "숨은 검증": "통과", "데이터 누수 검사": "통과",
        "재현성 검사": "미확인", "공식 봉인 평가": "채점 완료",
    }
    html = render_customer_report_html(official)
    assert "AI 모델 적용 권고" not in html
    for text in ("기준 미달", "성능 하락", "검증 3건", "일부 대상 2건", "4건", "8건", "오차 100.0% 증가"):
        assert text in html
    assert "busy" not in html and "표본 2" not in html


@pytest.mark.parametrize(("recipe", "metrics", "label", "cost_terms", "is_primary"), [
    ({"task": "binary", "miss_cost": 6, "false_alarm_cost": 0},
     {"brier": 0.1, "avg_decision_cost": 1.5}, "평균 의사결정 비용", ("놓침 비용 6", "헛경보 비용 0"), False),
    ({"task": "regression", "objective_spec": {"metric_id": "asymmetric_cost",
      "params": {"under_cost": 8, "over_cost": 1}}},
     {"asymmetric_cost": 1.5}, "과소·과대 예측 가중 비용", ("과소 예측 비용 8", "과대 예측 비용 1"), True),
])
def test_referee_report_displays_decision_cost(tmp_path, recipe, metrics, label, cost_terms, is_primary):
    _write_json(tmp_path, "recipe.json", recipe)
    _write_json(tmp_path, "report.json", {"candidate_id": "linear_regularized"})
    _write_json(tmp_path, "holdout.json", {
        "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
        "strongest_baseline": "constant_mean", "metrics": metrics,
        "strongest_baseline_result": {"metrics": {key: value * 2 for key, value in metrics.items()}},
    })

    result = build_report_from_run(tmp_path)
    cost = next(item for item in result.comparisons if item.label == label)
    assert (cost.model_value, cost.baseline_value, cost.unit, cost.is_primary) == (1.5, 3.0, "비용점/건", is_primary)
    assert all(term in result.decision_overview.objective_explanation for term in cost_terms)
    html = render_customer_report_html(result)
    if is_primary:
        assert "한 단위 적게 예측하면 8점, 많게 예측하면 1점" in html
        assert "1.5점" in html and "3점" in html
    else:
        assert "확률 오차" in html and "1.5점" not in html
    assert label not in html and "비용점/건" not in html


def test_referee_report_displays_model_cost_without_baseline_cost(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "binary", "miss_cost": 6, "false_alarm_cost": 2})
    _write_json(tmp_path, "report.json", {
        "candidate_id": "linear_regularized", "metrics": {"brier": 0.1, "avg_decision_cost": 1.25},
        "strongest_baseline_metrics": {"brier": 0.2},
    })

    result = build_report_from_run(tmp_path)
    assert result.primary_metric_name == "확률 오차(Brier)"
    assert [item.label for item in result.comparisons] == ["확률 오차(Brier)"]
    html = render_customer_report_html(result)
    assert all(term in result.decision_overview.objective_explanation for term in
               ("평균 의사결정 비용은 1.250 비용점/건", "놓침 비용 6", "헛경보 비용 2"))
    assert "1.250" not in html and "최종 결과를 확인하지 못했습니다" in html


@pytest.mark.parametrize(("recipe", "evidence"), [
    ({}, {}), ({"task": "unknown"}, {}), ({"task": "regression"}, {"primary_metric": "unknown"}),
])
def test_referee_report_has_no_primary_metric_without_registered_evidence(tmp_path, recipe, evidence):
    _write_json(tmp_path, "recipe.json", recipe)
    _write_json(tmp_path, "report.json", {
        "candidate_id": "linear_regularized", "metrics": {"mae": 1.0},
        "strongest_baseline_metrics": {"mae": 2.0}, **evidence,
    })

    result = build_report_from_run(tmp_path)
    assert result.primary_metric_name == "미기록"
    assert result.decision_overview.objective_spec is None
    assert result.decision_overview.objective_explanation == "미기록"
    assert not result.comparisons
    assert "평균 절대 오차" not in render_customer_report_html(result)


def test_lifecycle_report_keeps_cost_comparison_with_unrecorded_primary_metric(tmp_path):
    _write_json(tmp_path, "ontology_versions.jsonl", {
        "version": 1, "snapshot": "ontology.json", "ontology_sha256": "a" * 64,
    })
    _write_json(tmp_path, "promotion_ledger.jsonl", {
        "sequence": 1, "record_sha256": "b" * 64, "decision": "promote_challenger",
        "official_holdout_seal": "seal",
        "challenger": {
            "primary_metric": "unknown", "metrics": {"avg_decision_cost": 1.0, "mae": 4.0},
            "strongest_baseline_metrics": {"avg_decision_cost": 2.0, "mae": 8.0},
        },
    })
    wave = tmp_path / "wave-1"
    wave.mkdir()
    _write_json(wave, "recipe.json", {"task": "binary", "miss_cost": 7, "false_alarm_cost": 2})

    result = build_report_from_lifecycle(tmp_path)
    assert result.waves[0].primary_score is None
    assert result.primary_metric_name == "미기록"
    assert [item.label for item in result.comparisons] == ["평균 의사결정 비용"]
    assert result.comparisons[0].is_primary is False
    html = render_customer_report_html(result)
    assert all(term in result.decision_overview.objective_explanation for term in ("놓침 비용 7", "헛경보 비용 2"))
    assert "비교할 결과가 충분하지 않습니다" in html
    assert "봉인" not in html and 'class="bar"' not in html


def test_design_report_uses_selected_bundle_and_separate_checks(tmp_path):
    from harness.model_lab.orchestration.journal import DesignJournal

    DesignJournal(tmp_path).record({
        "status": "ready_for_holdout", "turns": 3, "selected_bundle_id": "bundle-12",
        "selection_audit": {"reason": "stability_preferred_within_near_tie_band"},
        "candidates": [{
            "bundle_id": "bundle-12", "family_id": "linear_regularized", "evaluation_status": "completed",
            "search": {"metrics": {"mae": 2.0}, "gates": {"search": True, "leakage": True, "reproducibility": True}},
        }],
    }, "confirmation_reserved")
    # Recover the newest state from the journal while the mirror is stale.
    _write_json(tmp_path, "orchestration_state.json", {"status": "running"})
    confirmation = tmp_path / "confirmation"
    confirmation.mkdir()
    _write_json(confirmation, "report.json", {
        "candidate_id": "bundle-12", "primary_metric": "mae", "metrics": {"mae": 2.0},
        "strongest_baseline": "constant_mean", "baseline_metrics": {"mae": 4.0},
        "confirmation": {"evaluated": True, "passed": True}, "leakage_check": {"passed": True},
        "reproducibility": {"passed": True},
    })
    _write_json(confirmation, "recipe.json", {"task": "regression", "target_col": "count", "target_unit": "명"})

    report = build_report_from_run(tmp_path)
    page = render_customer_report_html(report)
    assert report.design_summary.selected_bundle_id == "bundle-12"
    assert report.recommendation_code == "ready_for_holdout"
    assert report.comparisons[0].baseline_value == 4.0
    assert {receipt.label: receipt.value for receipt in report.audit_receipts} == {
        "개발 탐색": "통과", "숨은 검증": "통과", "데이터 누수 검사": "통과",
        "재현성 검사": "통과", "공식 봉인 평가": "채점 결과 없음",
    }
    assert "구간별 결과가 더 안정적인 후보" in report.design_summary.selection_explanation
    assert "정규화 선형 모델" in report.comparison_subject
    assert "최종 평가가 남았습니다" in page
    assert not any(term in page for term in ("bundle-12", "정규화 선형 모델", "2명", "4명"))


@pytest.mark.parametrize(("task", "targets", "predictions", "rules", "classes", "kind", "error"), [
    ("regression", [4, 12], [5, 8], [4, 10], (), "regression_error", 4),
    ("binary", ["no", "yes"], [0.2, 0.3], [0.1, 0.6], ("no", "yes"), "probability_error", 0.7),
    ("multiclass", ["a", "c"], [[0.8, 0.1, 0.1], [0.5, 0.4, 0.1]],
     [[0.9, 0.05, 0.05], [0.4, 0.2, 0.4]], ("a", "b", "c"), "true_class_probability_error", 0.9),
    ("ranking", [1, 2], [2, 1], [1, 2], (), "relative_rank_error", 0.5),
])
def test_released_holdout_error_examples_are_ranked_and_anonymous(task, targets, predictions, rules, classes, kind, error):
    frame = pd.DataFrame({"outcome": targets, "query": ["id-q", "id-q"], "secret": ["id-r1", "id-r2"]})
    recipe = SimpleNamespace(task=task, classes=classes, target_col="outcome", query_col="query")
    cases = released_error_examples(recipe, frame, predictions, rules)
    worst = cases[0]
    assert worst["absolute_error"] == pytest.approx(error)
    assert worst["row_number"] == 1
    assert worst["error_kind"] == kind
    assert "id-" not in json.dumps(cases)


@pytest.mark.parametrize("example", ["demand", "consultation", "cancellation"])
def test_design_report_prints_on_two_pages(tmp_path, example):
    browser = find_pdf_browser()
    if browser is None:
        pytest.skip("A local Chromium browser is required for PDF export")
    report = _sample_report(living=False)
    report.decision_overview = DecisionOverview(
        target="다음 날 방문객 수", action="추가 안내 인력 검토", error_importance="안내 인력 일정을 준비하는 데 씁니다.",
        error_asymmetry="과소 예측 부담이 더 큽니다.", critical_slices=["행사일"], objective_explanation="평균 절대 오차",
    )
    if example == "consultation":
        long_note = "예약 조건과 입장 시각 기록을 확인해 주세요. " * 60
        report = build_consultation_report("입장 관리", "blocked_needs_data", {
            "decision_terms": {"original_option": long_note, "action": "입장 관리", "decision_time": "개장 전"},
            "proposed_direction": long_note, "required_additional_data": [long_note], "open_questions": [],
        })
        assert long_note in render_customer_report_html(report)
    elif example == "cancellation":
        _write_json(tmp_path, "design_package.json", {"decision_terms": {
            "prediction_target": "호텔 예약 취소 여부", "action": "확인 전화", "decision_time": "체크인 전",
        }})
        _write_json(tmp_path, "report.json", {"task": "binary"})
        _write_json(tmp_path, "holdout.json", {
            "task": "binary", "status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml",
            "primary_metric": "avg_decision_cost", "metrics": {"avg_decision_cost": 0.164587},
            "strongest_baseline_result": {"metrics": {"avg_decision_cost": 0.251570},
                                          "error_diagnostics": {"confusion_matrix": [[14966, 15], [5977, 2920]]}},
            "error_diagnostics": {"confusion_matrix": [[14486, 495], [2940, 5957]]},
        })
        report = build_report_from_run(tmp_path)
        assert "3,037건 더 많음" in render_customer_report_html(report)
    html_out = tmp_path / "single.html"
    pdf_out = tmp_path / "single.pdf"
    render_and_export_customer_report(report, html_path=html_out, pdf_path=pdf_out, browser_path=browser)
    assert len(re.findall(rb"/Type\s*/Page\b", pdf_out.read_bytes())) == 2


def test_declarative_dev_report_displays_actual_fold_scores_without_deployment():
    from harness.reporting.customer_report import DeclarativeDevMeasurement
    report = _sample_report(living=False)
    report.holdout_scored = False
    report.recommendation_code = "search_only"
    report.prediction_command = report.prediction_template = None
    report.comparisons = []
    report.declarative_dev_measurements = [DeclarativeDevMeasurement(experiment_id="decl-"+"a"*24,
        estimator_id="hist_gbdt", metric_id="accuracy", minimize=False, fold_count=2, search_rows=100,
        mean_score=.75, worst_score=.5)]
    for render in (render_customer_report_markdown, render_customer_report_html):
        body = render(report)
        assert "개발 실험 1" in body and "100행" in body and "0.75" in body and "0.5" in body
        assert "공식 평가·배포 승인 아님" in body
        assert "decl-" not in body
    assert not _brief(report).approved and not _brief(report).reuse


def test_declarative_dev_report_reads_measured_receipt_without_promotion(tmp_path):
    from harness.contracts.common import canonical_sha256

    run_binding = {key: "b"*64 for key in ("development", "contract", "recipe", "engine")}
    experiment = {"estimator_id": "linear_regularized", "feature_cols": ["f"], "params": {"C": 1.0}}
    binding = {key+"_sha256": value for key,value in run_binding.items()} | {"spec_sha256": canonical_sha256(experiment)}
    ident = "decl-" + canonical_sha256(binding)[:24]
    value = {"status": "DEV_SEARCH_MEASURED", "official_evaluation": False, "execution_kind": "trusted_declarative_dev",
             "estimator_id": "linear_regularized", "metric_id": "accuracy", "minimize": False,
             "fold_count": 2, "search_rows": 100, "mean_score": .75, "worst_score": .5, "fold_scores": [.5, 1.]}
    _write_json(tmp_path, "orchestration_state.json", {"status": "search_only", "execution_kind": "trusted_declarative_dev",
        "candidates": [], "turns": 2, "binding": run_binding, "research": {"decision": {"action": "report_dev_results", "source": "researcher", "experiment_id": ident}},
        "stop_rationale": "개발 점수만 비교했습니다.", "declarative_measurements": [
        {"experiment_id": ident, "evaluation_status": "completed", "measurement": value, "binding": binding, "experiment": experiment, "measurement_sha256": canonical_sha256(value)},
        {"experiment_id": "decl-" + "c"*24, "evaluation_status": "completed", "measurement": {**value, "official_evaluation": True}, "binding": binding}]})
    report = build_report_from_run(tmp_path)
    assert report.recommendation_code == "search_only" and report.holdout_scored is False
    assert report.prediction_template is None and report.deployment_recommendation is None
    assert report.design_summary.completed_search == 1 and report.design_summary.eligible_search == 0
    item, = report.declarative_dev_measurements
    assert item.mean_score == .75
    body = render_customer_report_markdown(report)
    assert "공식 평가·배포 승인 아님" in body and "개발 점수만 비교했습니다." in body and "AI의 개발 단계 추천" in body


def test_declarative_baseline_display_is_not_model_or_official():
    from harness.reporting.customer_report import DeclarativeDevMeasurement
    report = _sample_report(living=False)
    report.holdout_scored = False
    report.recommendation_code = "search_only"
    report.prediction_command = report.prediction_template = None
    report.comparisons = []
    report.declarative_dev_measurements = [DeclarativeDevMeasurement(experiment_id="decl-"+"a"*24,
        measurement_kind="baseline", rule_id="majority_class", metric_id="accuracy", minimize=False,
        fold_count=2, search_rows=100, mean_score=.4, worst_score=.3)]
    for render in (render_customer_report_markdown, render_customer_report_html):
        body = render(report)
        assert "최빈 클래스 기준 측정" in body and "0.4" in body and "공식 평가·배포 승인 아님" in body
    assert not _brief(report).approved and not _brief(report).reuse
