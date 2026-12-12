import json
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from harness.cli import main as cli_main
from harness.model_lab._referee_evidence import released_error_examples
from harness.reporting.customer_report import (
    AuditReceiptItem,
    CustomerFeedbackReport,
    DecisionOverview,
    LargeErrorCase,
    MetricComparisonItem,
    OperatorRequestItem,
    SafetyGateItem,
    SearchDiagnosticItem,
    WaveSummaryItem,
    build_report_from_lifecycle,
    build_report_from_run,
    find_pdf_browser,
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


def _write_json(directory, name, payload):
    (directory / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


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
        assert all(item in rendered for item in (
            "모델 검토에 필요한 추가 자료", "방문 증가와 공급 중단을 구분할 수 없습니다.",
            "행사 일정", "전날 재고", "공개 자료에 행사별 변경 이력이 없습니다.",
            "운영 행사표", "published_at", "매일",
        ))
        assert rendered.count("일정을 직접 확인합니다.") == 1
        assert "needs_enrichment" not in rendered
    markdown = Path(paths["md"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    main, appendix = markdown.split("## [IT·운영팀 전달용] 추가 확보 요청 자료\n")
    assert "운영 행사표" not in main and "published_at" not in main
    assert "published_at은 시간대를 함께 적어 제공해 주세요." in appendix
    assert "ISO 8601" not in markdown
    assert "ISO 8601" in html and "ISO 8601" in payload["operator_requests"][0]["operator_action"]


def test_markdown_uses_plain_language_and_averages_development_importance(tmp_path):
    _write_json(tmp_path, "recipe.json", {"task": "binary", "split_mode": "stratified_kfold"})
    _write_json(tmp_path, "design_package.json", {
        "decision_terms": {"prediction_target": "당일 혼잡 발생 여부", "action": "안내 인력 배치 검토"},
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

    assert re.findall(r"^## (.+)$", rendered, re.MULTILINE) == [
        "한눈에 보는 결론", "예측 목표와 검증 방법", "성적표",
        "어떤 정보가 예측에 가장 크게 작용했나", "주의할 점과 다음에 보완할 자료",
    ]
    assert all(term in rendered for term in (
        "안내 인력 배치 검토", "발생·미발생 판별 점수", "0.7500", "0.5000", "50.0%",
        "결과 유형의 비율이 비슷한 묶음으로 나누고", "별도로 보관한 자료", "주말", "7 / 11",
        "같은 항목을 측정한 검증 구간의 결과를 평균 냈습니다.", "실제 원인과 결과는 따로 확인해야 합니다",
        "| 평가 항목 | AI 예측 모델 | 기준 규칙 | 규칙 대비 |", "한 시점의 기록으로 검증했습니다.",
        "| 예측 확률 정확도 오차 (낮을수록 정확) | 0.0900 | 0.1800 | 개선 0.0900 (50.0%) |",
        "| 1 | 관측 기온 | 0.0700 비율(0\\~1) | 2 |", "| 2 | 전날 수요 \\| 확정 실적 | 0.0600 비율(0\\~1) | 2 |",
    ))
    assert len(re.findall(r"^\| [1-8] \|", rendered, re.MULTILINE)) == 8
    assert rendered.count("| 순위 | 입력 정보 |") == 1
    assert not re.search(r"ROC[ -]AUC|PR[ -]AUC|Brier|RMSLE?|K-fold|Holdout|Confirmation|OOF|Leakage|ECE|baseline_gain|static|정적 스냅샷", rendered, re.I)
    assert not any(name in rendered for name in (
        "입력 1 |", "previous_demand", "temp_raw", "linear_regularized", "행사\\|예약", "확률 제곱",
    ))
    assert report.primary_metric_name == "분류 판별력(ROC AUC)"
    assert report.feature_importance[0].features[0].importance == pytest.approx(0.09)
    assert report.feature_importance[2].features[0].feature == "행사|예약"
    assert "_feature_meanings" not in report.model_dump(mode="json")
    html = render_customer_report_html(report)
    assert all(term in html for term in ("previous_demand", "temp_raw", "linear_regularized", "행사|예약", "확률 제곱"))
    assert report.comparisons[1].unit == "확률 제곱"


def test_markdown_deduplicates_and_caps_takeaways_and_moves_request_details():
    report = _sample_report(living=False)
    reason = "과거 변경 기록을 먼저 확인해야 합니다."
    report.limitations = [reason, "동일 항목을 다른 시스템에서 집계합니다.", "동일 항목을  다른 시스템에서 집계합니다",
                          *(f"주의 사항 {i}" for i in range(1, 7))]
    report.safety_gates[0].passed = False
    report.executive_points = ["추가로 확인한 결과입니다.", " 추가로  확인한 결과입니다 ",
                               *(f"추가 점검 결과 {i}" for i in range(1, 7))]
    report.operator_requests[0].why_needed = reason
    report.operator_requests[0].interim_behavior = (
        "자료가 준비될 때까지 해당 작업(action-707b03f3bf8e7abbda70f074, action-64c1ef98182348a7dc2b07f9)을 보류합니다."
    )

    markdown = render_customer_report_markdown(report)
    summary = markdown.split("## 예측 목표와 검증 방법", 1)[0]
    assert len(re.findall(r"^- ", summary, re.MULTILINE)) == 5
    assert summary.count("추가로 확인한 결과입니다") == 1
    assert "추가 점검 결과 4" not in summary
    caution_section, appendix = markdown.split("## 주의할 점과 다음에 보완할 자료", 1)[1].split(
        "## [IT·운영팀 전달용] 추가 확보 요청 자료", 1,
    )
    caution_bullets = re.findall(r"^- (.+)$", caution_section, re.MULTILINE)
    assert caution_bullets == [
        "미달한 평가 기준 · 큰 실수를 더 무겁게 보는 오차의 상한",
        "나중에 값을 고친 기록이 없습니다. 자료를 언제 볼 수 있었는지 보수적으로 가정해 평가했습니다.",
        "동일 항목을 다른 시스템에서 집계합니다.",
        "주의 사항 1",
        report.action_checklist[0],
    ]
    assert reason not in caution_section and appendix.count(reason) == 1
    assert "published_at" not in caution_section and "published_at" in appendix
    assert "자료가 준비될 때까지 해당 작업을 보류합니다." in markdown
    assert "action-" not in markdown and "convex_blend" not in markdown
    assert "action-" in render_customer_report_html(report)
    assert "action-" in report.model_dump_json()


def test_transport_failed_status_is_readable_in_customer_exports(tmp_path):
    _write_json(tmp_path, "state.json", {"status": "transport_failed"})
    report = build_report_from_run(tmp_path, service_name="방문 운영")

    assert report.design_summary.status == "transport_failed"
    for rendered in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert "모델 설계 요청 실패" in rendered
        assert "transport_failed" not in rendered


def test_markdown_only_accepts_older_report_and_escapes_untrusted_text(tmp_path):
    payload = _sample_report(living=False).model_dump(mode="json")
    for field in ("feature_importance", "validation_summary"):
        payload.pop(field)
    payload["limitations"] = ["<script>bad()</script>\n## Injected heading"]
    report = CustomerFeedbackReport.model_validate(payload)
    result = render_and_export_customer_report(report, md_path=tmp_path / "nested" / "report.md")

    markdown = Path(result["md"]).read_text(encoding="utf-8")
    assert markdown == render_customer_report_markdown(report)
    assert "입력별 영향을 판단할 수 있는 결과가 기록되지 않았습니다." in markdown
    assert "&lt;script&gt;bad()&lt;/script&gt;" in markdown
    assert "\n## Injected heading" not in markdown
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
    for text in ("추가 안내 인력 검토", "과소 예측 부담이 더 큼", "행사일", "행사 변경 시각이 없음",
                 "일정 수동 확인", "행사일에는 수동 확인", "공식 봉인 표본 채점 결과 없음",
                 "휴일 기록은 1년 분량입니다.", "적용 기준을 충족한 전체 평균 기준 규칙",
                 "우선 보완", "연결 키", "제공 주기"):
        assert text in html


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
    for text in ("공식 기준 미달", "악화", "2건 / 3건", "표본 2"):
        assert text in html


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
    assert all(term in render_customer_report_html(result) for term in (label, *cost_terms))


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
    assert all(term in html for term in ("평균 의사결정 비용은 1.250 비용점/건", "놓침 비용 6", "헛경보 비용 2"))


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
    assert all(term in html for term in ("평균 의사결정 비용", "놓침 비용 7", "헛경보 비용 2", "봉인 미기록"))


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
    assert "구간별 결과가 더 안정적인 후보" in page
    assert "정규화 선형 모델" in page
    assert "bundle-12" not in page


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


def test_design_report_prints_on_one_page(tmp_path):
    browser = find_pdf_browser()
    if browser is None:
        pytest.skip("A local Chromium browser is required for PDF export")
    report = _sample_report(living=False)
    report.decision_overview = DecisionOverview(
        target="다음 날 방문객 수", action="추가 안내 인력 검토", error_importance="안내 인력 일정을 준비하는 데 씁니다.",
        error_asymmetry="과소 예측 부담이 더 큽니다.", critical_slices=["행사일"], objective_explanation="평균 절대 오차",
    )
    html_out = tmp_path / "single.html"
    pdf_out = tmp_path / "single.pdf"
    render_and_export_customer_report(report, html_path=html_out, pdf_path=pdf_out, browser_path=browser)
    assert len(re.findall(rb"/Type\s*/Page\b", pdf_out.read_bytes())) == 1
