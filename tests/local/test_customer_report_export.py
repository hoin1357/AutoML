import json
from pathlib import Path

import pytest

from harness.cli import main as cli_main
from harness.reporting.customer_report import (
    AuditReceiptItem,
    CustomerFeedbackReport,
    LargeErrorCase,
    MetricComparisonItem,
    OperatorRequestItem,
    SafetyGateItem,
    SearchDiagnosticItem,
    WaveSummaryItem,
    find_pdf_browser,
    render_and_export_customer_report,
    render_customer_report_html,
)


def _sample_report(*, living: bool = True) -> CustomerFeedbackReport:
    return CustomerFeedbackReport(
        report_title="서비스 일일 수요 예측 · 고객 피드백 보고서",
        service_name="공공 운영 수요 예측",
        delivery_mode="living_ontology" if living else "single_run",
        recommendation_code="promote_challenger" if living else "deploy_ml",
        recommendation_headline="신규 AI 모델 승격 · 복합 앙상블 모델 (convex_blend)",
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


def test_html_renders_korean_structure_svg_and_escapes_html():
    report = _sample_report(living=True)
    report.limitations.append("<script>alert('xss')</script> 점검 항목")
    html = render_customer_report_html(report)
    assert "<!doctype html>" in html
    assert 'lang="ko"' in html
    assert "한눈에 보는 핵심 결론" in html
    assert "최종 채택 모델 vs 단순 규칙 성과 비교" in html
    assert "온톨로지 진화 및 지속 갱신 이력" in html
    assert "[참고] 내부 개발 탐색 후보 기록 (최종 채택안과 분리)" in html
    assert "<svg " in html
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html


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
    assert "단일 구간 봉인 검증" in html
