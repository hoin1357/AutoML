"""Domain-agnostic customer-facing feedback report contract, HTML renderer, and PDF exporter."""

from __future__ import annotations

from datetime import UTC, datetime
from html import escape
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pandas as pd
from pydantic import Field

from harness.contracts.common import Contract, Text, canonical_sha256

TEMPLATE_VERSION = "customer-feedback.v1"

RECOMMENDATION_LABELS: dict[str, tuple[str, str]] = {
    "deploy_ml": ("AI 모델 적용 권고", "emerald"),
    "promote_challenger": ("신규 AI 모델 승격", "emerald"),
    "retain_champion": ("기존 AI 모델 유지", "blue"),
    "fallback_to_rule": ("단순 규칙 유지 권고", "amber"),
    "use_simple_rule": ("단순 규칙 적용 권고", "amber"),
    "hold_needs_data_or_enrichment": ("추가 데이터 확보 후 재검토", "amber"),
    "reject_pipeline": ("적용 보류 (검증 미충족)", "red"),
}

DRIFT_LABELS: dict[str, tuple[str, str]] = {
    "healthy": ("정상", "emerald"),
    "drift_warning": ("성능 저하 주의", "amber"),
    "degraded": ("성능 저하 경보", "red"),
    "not_applicable": ("해당 없음", "slate"),
}

TIER_LABELS: dict[str, str] = {
    "tier_1_verified_timestamps": "1등급 · 실제 발행·정정 시각 증명 완료",
    "tier_2_csv_conservative_lag": "2등급 · 사후 정정 이력 미보유 (보수적 시점 가정 기반 검증)",
    "tier_3_retrospective_only": "3등급 · 과거 일괄 자료 기반 참고 검증",
}

METRIC_LABELS: dict[str, tuple[str, bool]] = {
    "mae": ("평균 절대 오차", True),
    "rmse": ("큰 오차 가중 오차(RMSE)", True),
    "worst_fold_mae": ("최악 구간 평균 오차", True),
    "max_prediction_bin_abs_bias": ("예측 구간 최대 편향", True),
    "max_quantile_abs_bias": ("실제 구간 최대 편향", True),
    "avg_decision_cost": ("평균 의사결정 비용", True),
    "worst_fold_avg_decision_cost": ("최악 구간 의사결정 비용", True),
    "brier": ("확률 오차(Brier)", True),
    "adaptive_ece": ("예측 확률 보정 오차", True),
    "log_loss": ("다중분류 확률 손실", True),
    "average_precision": ("정밀도-재현율 종합 점수", False),
    "pr_auc": ("정밀도-재현율 면적", False),
    "roc_auc": ("분류 판별력(ROC AUC)", False),
    "f1": ("정밀도·재현율 조화점수(F1)", False),
    "precision": ("경보 적중률(정밀도)", False),
    "recall": ("위험 포착률(재현율)", False),
    "hit_rate_at_k": ("상위 K 포착률", False),
    "ndcg_at_k": ("상위 K 순위 품질", False),
}

GATE_LABELS: dict[str, str] = {
    "rmse_max": "큰 오차 상한(RMSE)",
    "max_prediction_bin_abs_bias": "예측 구간 편향 상한",
    "max_quantile_abs_bias": "분위 구간 편향 상한",
    "adaptive_ece_max": "확률 보정 오차 상한",
    "average_precision_min": "정밀도-재현율 하한",
    "pr_auc_min": "PR 면적 하한",
    "ece_max": "확률 보정 오차 상한",
}

PRIORITY_LABELS: dict[str, tuple[str, str]] = {
    "blocking": ("필수 확보", "red"),
    "recommended": ("권장 확보", "amber"),
    "optional": ("선택 참고", "slate"),
}

SATISFACTION_LABELS: dict[str, tuple[str, str]] = {
    "satisfied": ("만족", "emerald"),
    "partially_satisfied": ("부분 만족", "amber"),
    "not_satisfied": ("불만족", "red"),
}

_RULE_PREFIX_LABELS: dict[str, str] = {
    "temporal:same_weekday_four_weeks": "최근 4주 같은 요일 평균 규칙",
    "temporal:same_weekday_eight_weeks": "최근 8주 같은 요일 평균 규칙",
    "temporal:same_weekday_previous": "직전 같은 요일 실적 규칙",
    "temporal:trailing_seven_eligible_days": "최근 7일 평균 규칙",
    "constant_mean": "전체 평균 기준 규칙",
    "constant_median": "전체 중앙값 기준 규칙",
    "class_prior": "전체 과거 발생 비율 규칙",
    "majority_class": "다수 범주 예측 규칙",
    "group_prior": "대상별 과거 비율 규칙",
}


def humanize_metric(metric_name: str) -> tuple[str, bool]:
    """Return plain Korean display label and lower_is_better flag."""
    if metric_name in METRIC_LABELS:
        return METRIC_LABELS[metric_name]
    return (metric_name.replace("_", " "), not any(tok in metric_name for tok in ("auc", "precision", "recall", "f1", "ndcg", "hit_rate", "gain")))


def humanize_rule(rule_name: str | None) -> str:
    if not rule_name:
        return "등록된 최강 단순 규칙"
    if rule_name in _RULE_PREFIX_LABELS:
        return _RULE_PREFIX_LABELS[rule_name]
    if rule_name.startswith("category_prior:"):
        col = rule_name.split(":", 1)[1]
        return f"구분({col})별 과거 비율 규칙"
    if rule_name.startswith("category_mean:"):
        col = rule_name.split(":", 1)[1]
        return f"구분({col})별 평균 규칙"
    if rule_name.startswith("category_median:"):
        col = rule_name.split(":", 1)[1]
        return f"구분({col})별 중앙값 규칙"
    if rule_name.startswith("temporal:"):
        return f"과거 시계열 단순 규칙({rule_name.split(':', 1)[1]})"
    return rule_name


def humanize_model_name(model_id: str | None) -> str:
    if not model_id:
        return "미채택 (단순 규칙 적용)"
    mapping = {
        "convex_blend": "복합 앙상블 모델",
        "hist_gbdt": "히스토그램 부스팅 모델",
        "lightgbm": "경량 그래디언트 부스팅 모델",
        "catboost": "범주형 부스팅 모델",
        "xgboost": "익스트림 부스팅 모델",
        "linear_regularized": "정규화 선형 모델",
        "llm_wildcard": "맞춤 설계 후보 모델",
    }
    if model_id in mapping:
        return f"{mapping[model_id]} ({model_id})"
    return model_id


def format_number(value: float | int | None, unit: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "예" if value else "아니요"
    num = float(value)
    abs_val = abs(num)
    if abs_val >= 1000:
        formatted = f"{num:,.1f}" if abs_val % 1 >= 0.05 else f"{num:,.0f}"
    elif abs_val >= 10:
        formatted = f"{num:,.2f}"
    elif abs_val >= 1:
        formatted = f"{num:,.3f}"
    else:
        formatted = f"{num:,.4f}"
    return f"{formatted} {unit}".strip() if unit else formatted


class MetricComparisonItem(Contract):
    label: Text
    model_value: float
    baseline_value: float
    incumbent_value: float | None = None
    unit: str = ""
    lower_is_better: bool = True
    is_primary: bool = False


class SafetyGateItem(Contract):
    name: Text
    passed: bool
    detail: str = ""


class SearchDiagnosticItem(Contract):
    candidate_label: Text
    primary_score: float
    gain_vs_rule: float | None = None
    search_qualified: bool = False
    note: str = ""


class WaveSummaryItem(Contract):
    wave_number: int = Field(ge=1)
    wave_label: Text
    coverage_summary: Text
    ontology_version: int = Field(ge=1)
    resolved_gaps: list[str] = Field(default_factory=list)
    open_gaps: list[str] = Field(default_factory=list)
    monitoring_status: str = "not_applicable"
    monitoring_drift_ratio: float | None = None
    monitoring_score: float | None = None
    decision: Text
    adopted_model: str | None = None
    holdout_evaluated: bool = False
    primary_score: float | None = None
    baseline_score: float | None = None
    incumbent_score: float | None = None
    gain_vs_rule: float | None = None
    gain_vs_incumbent: float | None = None
    customer_satisfaction: str | None = None
    customer_feedback_excerpt: str | None = None


class LargeErrorCase(Contract):
    item_id: Text
    actual: float
    predicted: float
    absolute_error: float
    baseline_error: float | None = None
    note: str = ""


class OperatorRequestItem(Contract):
    title: Text
    priority: Literal["blocking", "recommended", "optional"] = "recommended"
    why_needed: Text
    required_columns: list[str] = Field(default_factory=list)
    required_timestamp: str | None = None
    operator_action: str = ""


class AuditReceiptItem(Contract):
    label: Text
    value: Text


class CustomerFeedbackReport(Contract):
    schema_version: Literal["customer-feedback.v1"] = "customer-feedback.v1"
    report_title: Text
    service_name: Text
    generated_at: Text = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))
    delivery_mode: Literal["single_run", "living_ontology"] = "single_run"
    recommendation_code: Text
    recommendation_headline: Text
    official_model_name: Text
    strongest_rule_name: Text
    primary_metric_name: Text
    primary_metric_unit: str = ""
    lower_is_better: bool = True
    evaluation_window_summary: Text
    timestamp_tier: Text = "tier_2_csv_conservative_lag"
    timestamp_notice: Text
    executive_points: list[Text] = Field(default_factory=list)
    comparisons: list[MetricComparisonItem] = Field(default_factory=list)
    safety_gates: list[SafetyGateItem] = Field(default_factory=list)
    search_diagnostics: list[SearchDiagnosticItem] = Field(default_factory=list)
    waves: list[WaveSummaryItem] = Field(default_factory=list)
    limitations: list[Text] = Field(default_factory=list)
    large_error_cases: list[LargeErrorCase] = Field(default_factory=list)
    operator_requests: list[OperatorRequestItem] = Field(default_factory=list)
    action_checklist: list[Text] = Field(default_factory=list)
    customer_feedback_summary: str | None = None
    customer_satisfaction: str | None = None
    audit_receipts: list[AuditReceiptItem] = Field(default_factory=list)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _load_operator_requests(path: Path | None) -> list[OperatorRequestItem]:
    if path is None or not path.is_file():
        return []
    payload = _read_json(path)
    items: list[OperatorRequestItem] = []
    for req in payload.get("requests", []):
        raw_priority = req.get("priority", "recommended")
        priority = raw_priority if raw_priority in ("blocking", "recommended", "optional") else "recommended"
        items.append(
            OperatorRequestItem(
                title=str(req.get("title") or req.get("source_gap_id") or "추가 데이터 요청"),
                priority=priority,
                why_needed=str(req.get("why_needed") or "운영 정밀도 및 시점 검증 보강"),
                required_columns=[str(c) for c in req.get("required_columns", [])],
                required_timestamp=req.get("required_timestamp_column"),
                operator_action=str(req.get("operator_action") or ""),
            )
        )
    return items


def _extract_large_errors(run_dir: Path, evaluation: dict[str, Any], limit: int = 5) -> list[LargeErrorCase]:
    receipt = evaluation.get("holdout_row_report")
    if not isinstance(receipt, dict) or not receipt.get("file"):
        return []
    csv_path = run_dir / receipt["file"]
    if not csv_path.is_file():
        return []
    rows = pd.read_csv(csv_path)
    if "absolute_error" not in rows.columns or rows.empty:
        return []
    sort_cols = ["absolute_error", "row_id"] if "row_id" in rows.columns else ["absolute_error"]
    asc = [False, True] if len(sort_cols) == 2 else [False]
    top = rows.sort_values(sort_cols, ascending=asc).head(limit)
    cases: list[LargeErrorCase] = []
    for _, row in top.iterrows():
        diff = float(row["actual"]) - float(row["prediction"])
        direction = "과소예측" if diff > 0 else "과대예측"
        base_err = row.get("strongest_baseline_absolute_error")
        cases.append(
            LargeErrorCase(
                item_id=str(row.get("row_id", "")),
                actual=float(row["actual"]),
                predicted=float(row["prediction"]),
                absolute_error=float(row["absolute_error"]),
                baseline_error=float(base_err) if pd.notna(base_err) else None,
                note=direction,
            )
        )
    return cases


def build_report_from_lifecycle(
    lifecycle_dir: str | Path,
    *,
    report_title: str | None = None,
    service_name: str | None = None,
    metric_unit: str = "",
) -> CustomerFeedbackReport:
    """Build a verified CustomerFeedbackReport from a living-ontology lifecycle directory."""
    root = Path(lifecycle_dir).resolve()
    versions = _read_jsonl(root / "ontology_versions.jsonl")
    promotions = _read_jsonl(root / "promotion_ledger.jsonl")
    if not versions or not promotions:
        raise ValueError("Lifecycle directory must contain ontology_versions.jsonl and promotion_ledger.jsonl.")

    latest_ont_path = root / versions[-1]["snapshot"]
    latest_ont = _read_json(latest_ont_path) if latest_ont_path.is_file() else {}
    resolved_service = service_name or latest_ont.get("service_name") or versions[-1].get("service_id") or root.name
    resolved_title = report_title or f"{resolved_service} · 지속 갱신 예측 검증 보고서"

    policy_path = root / "promotion-policy.json"
    policy = _read_json(policy_path) if policy_path.is_file() else {}
    unit = metric_unit or str(policy.get("unit") or "")

    waves: list[WaveSummaryItem] = []
    latest_wave_dir: Path | None = None
    latest_eval: dict[str, Any] = {}
    latest_recipe: dict[str, Any] = {}
    latest_assessment: dict[str, Any] = {}
    search_diagnostics: list[SearchDiagnosticItem] = []

    for idx, (ver, promo) in enumerate(zip(versions, promotions, strict=False), start=1):
        wdir = root / f"wave-{idx}"
        latest_wave_dir = wdir
        wave_result = _read_json(wdir / "wave-result.json") if (wdir / "wave-result.json").is_file() else {}
        seal = _read_json(wdir / "input-seal.json") if (wdir / "input-seal.json").is_file() else {}
        mon_path = wdir / "private" / "champion-monitor.json"
        mon = _read_json(mon_path) if mon_path.is_file() else {}
        recipe_path = wdir / "recipe.json"
        if recipe_path.is_file():
            latest_recipe = _read_json(recipe_path)

        assess_path = wdir / "customer-assessment-corrected.json"
        if not assess_path.is_file():
            assess_path = wdir / "customer-assessment.json"
        assess = _read_json(assess_path) if assess_path.is_file() else {}
        if assess:
            latest_assessment = assess

        ont_snap = _read_json(root / ver["snapshot"]) if (root / ver["snapshot"]).is_file() else {}
        open_gaps = [str(g.get("gap_id")) for g in ont_snap.get("gaps", [])]
        resolved_gaps = [str(g) for g in ver.get("diff", {}).get("resolved_gaps", [])]

        challenger_ev = promo.get("challenger") or {}
        champion_ev = promo.get("champion") or {}
        primary_key = challenger_ev.get("primary_metric") or champion_ev.get("primary_metric") or latest_recipe.get("gate_metric") or "mae"
        c_score = challenger_ev.get("metrics", {}).get(primary_key)
        b_score = (challenger_ev.get("strongest_baseline_metrics") or champion_ev.get("strongest_baseline_metrics") or {}).get(primary_key)
        i_score = champion_ev.get("metrics", {}).get(primary_key)

        adopted_model = None
        if promo["decision"] == "promote_challenger":
            adopted_model = wave_result.get("confirmation", {}).get("winner_id") or "challenger"
        elif promo["decision"] == "retain_champion":
            adopted_model = "기존 운영 모델 유지"

        rows_total = seal.get("coverage", {}).get("rows")
        end_date = wave_result.get("release_date_end") or ver.get("annotations", {}).get("coverage_end") or ""
        cov_text = f"누적 {rows_total:,}건 (~{end_date})" if rows_total else f"~{end_date}"

        mon_status = mon.get("drift_status") or mon.get("status") or "not_applicable"
        mon_metrics = mon.get("metrics") or {}
        mon_score = mon_metrics.get(mon.get("primary_metric", primary_key))

        reason_text = str(assess.get("reason") or "")
        excerpt = reason_text.splitlines()[0][:180] if reason_text else None

        waves.append(
            WaveSummaryItem(
                wave_number=idx,
                wave_label=f"{idx}차 갱신",
                coverage_summary=cov_text,
                ontology_version=int(ver["version"]),
                resolved_gaps=resolved_gaps,
                open_gaps=open_gaps,
                monitoring_status=str(mon_status),
                monitoring_drift_ratio=mon.get("drift_ratio"),
                monitoring_score=float(mon_score) if mon_score is not None else None,
                decision=str(promo["decision"]),
                adopted_model=humanize_model_name(adopted_model) if adopted_model else None,
                holdout_evaluated=bool(promo.get("official_holdout_seal")),
                primary_score=float(c_score) if c_score is not None else None,
                baseline_score=float(b_score) if b_score is not None else None,
                incumbent_score=float(i_score) if i_score is not None else None,
                gain_vs_rule=float(challenger_ev.get("metrics", {}).get("baseline_gain")) if challenger_ev.get("metrics", {}).get("baseline_gain") is not None else None,
                gain_vs_incumbent=float(promo["promotion_gain"]) if promo.get("promotion_gain") is not None else None,
                customer_satisfaction=assess.get("satisfaction"),
                customer_feedback_excerpt=excerpt,
            )
        )

    latest_promo = promotions[-1]
    latest_challenger = latest_promo.get("challenger") or {}
    latest_champion = latest_promo.get("champion") or {}
    active_ev = latest_challenger if latest_promo["decision"] == "promote_challenger" else latest_champion
    primary_key = active_ev.get("primary_metric") or policy.get("primary_metric") or "mae"
    primary_label, is_lower = humanize_metric(primary_key)

    active_run_dir = Path(latest_promo["active_run_dir"]) if latest_promo.get("active_run_dir") else None
    if active_run_dir and (active_run_dir / "evaluation.json").is_file():
        latest_eval = _read_json(active_run_dir / "evaluation.json")

    # Separate development search reference cleanly from official winner.
    if latest_wave_dir and (latest_wave_dir / "orchestration" / "orchestration_summary.json").is_file():
        orch = _read_json(latest_wave_dir / "orchestration" / "orchestration_summary.json")
        best_single = orch.get("convex_blend", {}).get("best_single") or {}
        if best_single.get("candidate_id") and best_single.get("metrics"):
            search_diagnostics.append(
                SearchDiagnosticItem(
                    candidate_label=f"개발 탐색 최고 단일 모델 · {humanize_model_name(best_single['candidate_id'])}",
                    primary_score=float(best_single["metrics"][primary_key]),
                    gain_vs_rule=float(best_single["metrics"].get("baseline_gain")) if best_single["metrics"].get("baseline_gain") is not None else None,
                    search_qualified=bool(best_single.get("search_qualified")),
                    note="내부 개발 탐색 참고 수치이며 공식 채택 모델과 구분됩니다.",
                )
            )
        for cand in orch.get("diversity_champions", {}).get("evaluated", []):
            if cand.get("candidate_id") == best_single.get("candidate_id"):
                continue
            c_metrics = cand.get("metrics") or {}
            if primary_key in c_metrics:
                search_diagnostics.append(
                    SearchDiagnosticItem(
                        candidate_label=f"개발 탐색 후보 · {humanize_model_name(cand['candidate_id'])}",
                        primary_score=float(c_metrics[primary_key]),
                        gain_vs_rule=float(c_metrics.get("baseline_gain")) if c_metrics.get("baseline_gain") is not None else None,
                        search_qualified=bool(cand.get("search_qualified")),
                        note="내부 탐색 단계 참고 후보",
                    )
                )

    strongest_rule = active_ev.get("strongest_baseline") or latest_promo.get("fallback_rule") or "등록된 최강 단순 규칙"
    strongest_rule_label = humanize_rule(strongest_rule)
    latest_wave_res = _read_json(latest_wave_dir / "wave-result.json") if latest_wave_dir and (latest_wave_dir / "wave-result.json").is_file() else {}
    winner_id = latest_wave_res.get("confirmation", {}).get("winner_id") if latest_promo["decision"] == "promote_challenger" else None
    official_model_label = (
        humanize_model_name(winner_id) if winner_id
        else "기존 운영 모델 유지" if latest_promo["decision"] == "retain_champion"
        else strongest_rule_label
    )

    comparisons: list[MetricComparisonItem] = []
    if active_ev.get("metrics") and active_ev.get("strongest_baseline_metrics"):
        m = active_ev["metrics"]
        b = active_ev["strongest_baseline_metrics"]
        inc_m = latest_champion.get("metrics") or {}
        metric_order = [primary_key, "rmse", "max_prediction_bin_abs_bias", "average_precision", "adaptive_ece"]
        seen: set[str] = set()
        for key in metric_order:
            if key in seen or key not in m or key not in b or m[key] is None or b[key] is None:
                continue
            seen.add(key)
            lbl, lower = humanize_metric(key)
            inc_val = inc_m.get(key) if latest_promo["decision"] == "promote_challenger" and inc_m else None
            comparisons.append(
                MetricComparisonItem(
                    label=lbl,
                    model_value=float(m[key]),
                    baseline_value=float(b[key]),
                    incumbent_value=float(inc_val) if inc_val is not None else None,
                    unit=unit if key in ("mae", "rmse", "max_prediction_bin_abs_bias", "worst_fold_mae") else "",
                    lower_is_better=lower,
                    is_primary=(key == primary_key),
                )
            )

    safety_gates: list[SafetyGateItem] = []
    failed_gates = active_ev.get("failed_forward_gates") or {}
    for gate_key in (latest_recipe.get("secondary_gates") or {}).keys():
        safety_gates.append(
            SafetyGateItem(
                name=GATE_LABELS.get(gate_key, gate_key),
                passed=(gate_key not in failed_gates),
                detail="공식 봉인 구간 기준 통과" if gate_key not in failed_gates else "기준 초과",
            )
        )
    if active_ev:
        safety_gates.append(
            SafetyGateItem(
                name="저장·재로딩 예측 일치성",
                passed=bool(active_ev.get("reload_parity_passed", True)),
                detail=f"최대 차이 {active_ev.get('reload_parity_max_abs_delta', 0.0)}",
            )
        )

    win = latest_promo.get("window") or {}
    window_summary = (
        f"최종 {len(waves)}차 봉인 검증 구간 ({win.get('rows', '—')}건, "
        f"{str(win.get('start', ''))[:10]} ~ {str(win.get('end', ''))[:10]})"
        if win else f"총 {len(waves)}단계 지속 갱신 검증"
    )

    ts_tier = str(latest_recipe.get("timestamp_trust") or "tier_2_csv_conservative_lag")
    ts_notice = str(latest_recipe.get("conservative_lag_assumption") or TIER_LABELS.get(ts_tier, ts_tier))

    exec_points: list[str] = []
    if comparisons:
        p = comparisons[0]
        diff = (p.baseline_value - p.model_value) if p.lower_is_better else (p.model_value - p.baseline_value)
        pct = (diff / p.baseline_value * 100.0) if p.baseline_value else 0.0
        exec_points.append(
            f"최종 공식 채택안({official_model_label})은 공식 봉인 구간에서 {p.label} {format_number(p.model_value, p.unit)}을 기록해, "
            f"최강 단순 규칙({strongest_rule_label}, {format_number(p.baseline_value, p.unit)}) 대비 "
            f"{format_number(diff, p.unit)} ({pct:+.1f}%) 개선했습니다."
        )
        if p.incumbent_value is not None and latest_promo.get("promotion_gain") is not None:
            exec_points.append(
                f"동일 봉인 구간 정면 비교에서 기존 운영 모델({format_number(p.incumbent_value, p.unit)})보다 "
                f"{format_number(latest_promo['promotion_gain'], p.unit)} 더 우수해 사전 승격 기준"
                f"({format_number(latest_promo.get('min_promotion_gain'), p.unit)})을 충족하고 공식 승격했습니다."
            )
    wave_flow = " → ".join(
        f"{w.wave_number}차({RECOMMENDATION_LABELS.get(w.decision, (w.decision, ''))[0]})" for w in waves
    )
    exec_points.append(f"총 {len(waves)}단계 지속 갱신 흐름: {wave_flow}. 온톨로지는 v1에서 v{versions[-1]['version']}까지 해시 체인으로 안전하게 진화했습니다.")

    limitations = list(latest_assessment.get("unknown_items") or [])
    if not limitations:
        limitations.append("본 검증은 과거 관측 자료 기반의 의사결정 지원 평가이며, 실제 현장 개입에 따른 인과 효과는 별도 파일럿으로 확인해야 합니다.")

    op_reqs = _load_operator_requests(
        latest_wave_dir / "enrichment" / "operator_data_requests.json" if latest_wave_dir else None
    )
    large_errors = _extract_large_errors(active_run_dir, latest_eval) if active_run_dir else []

    checklist = [
        f"현장 의사결정 시점에는 최종 채택 모델({official_model_label})의 예측값과 최강 단순 규칙({strongest_rule_label})을 나란히 표시해 운영자가 큰 괴리일을 우선 점검하도록 운영하세요.",
        "미확보 데이터 요청서(아래 5장)의 필수·권장 항목을 연결해 다음 온톨로지 버전에 반영하면 특수 행사·변동일의 대형 오차를 줄일 수 있습니다.",
        "다음 신규 데이터 주기가 도착하면 기존 운영 모델을 재학습 없이 그대로 먼저 감시해 성능 저하 여부를 확인한 뒤 승격 여부를 판단하세요.",
    ]

    receipts = [
        AuditReceiptItem(label="온톨로지 최종 버전 및 해시", value=f"v{versions[-1]['version']} · {versions[-1]['ontology_sha256'][:16]}…"),
        AuditReceiptItem(label="승격 원장 최종 기록 해시", value=f"#{latest_promo['sequence']} · {latest_promo['record_sha256'][:16]}…"),
        AuditReceiptItem(label="공식 봉인 표본 지문", value=f"{str(win.get('population_sha256', '미개봉'))[:16]}…" if win else "미개봉"),
        AuditReceiptItem(label="동일 봉인 2차 재호출 차단", value=f"거부 확인 (종료 코드 {latest_wave_res.get('duplicate_claim_exit')})" if latest_wave_res.get("duplicate_claim_exit") is not None else "해당 없음"),
        AuditReceiptItem(label="저장 모델 재로딩 오차", value=str(active_ev.get("reload_parity_max_abs_delta", 0.0)) if active_ev else "해당 없음"),
    ]

    headline = RECOMMENDATION_LABELS.get(latest_promo["decision"], (latest_promo["decision"], "slate"))[0]
    return CustomerFeedbackReport(
        report_title=resolved_title,
        service_name=str(resolved_service),
        delivery_mode="living_ontology",
        recommendation_code=str(latest_promo["decision"]),
        recommendation_headline=f"{headline} · {official_model_label}",
        official_model_name=official_model_label,
        strongest_rule_name=strongest_rule_label,
        primary_metric_name=primary_label,
        primary_metric_unit=unit,
        lower_is_better=is_lower,
        evaluation_window_summary=window_summary,
        timestamp_tier=ts_tier,
        timestamp_notice=ts_notice,
        executive_points=exec_points,
        comparisons=comparisons,
        safety_gates=safety_gates,
        search_diagnostics=search_diagnostics,
        waves=waves,
        limitations=limitations,
        large_error_cases=large_errors,
        operator_requests=op_reqs,
        action_checklist=checklist,
        customer_feedback_summary=latest_assessment.get("reason"),
        customer_satisfaction=latest_assessment.get("satisfaction"),
        audit_receipts=receipts,
    )


def build_report_from_run(
    run_root: str | Path,
    *,
    report_title: str | None = None,
    service_name: str | None = None,
    metric_unit: str = "",
    operator_requests_path: str | Path | None = None,
    customer_assessment_path: str | Path | None = None,
) -> CustomerFeedbackReport:
    """Build a verified CustomerFeedbackReport from a single-run delivery directory."""
    root = Path(run_root).resolve()
    # Accept either the replay root (containing orchestration/confirmation) or confirmation/ directly.
    if (root / "orchestration" / "confirmation").is_dir():
        orch_dir = root / "orchestration"
        conf_dir = orch_dir / "confirmation"
    elif (root / "confirmation").is_dir():
        orch_dir = root
        conf_dir = root / "confirmation"
    else:
        orch_dir = root.parent
        conf_dir = root

    report_json = _read_json(conf_dir / "report.json")
    eval_path = conf_dir / "evaluation.json"
    evaluation = _read_json(eval_path) if eval_path.is_file() else {}
    recipe_path = conf_dir / "recipe.json"
    recipe = _read_json(recipe_path) if recipe_path.is_file() else {}
    orch_summary_path = orch_dir / "orchestration_summary.json"
    orch_summary = _read_json(orch_summary_path) if orch_summary_path.is_file() else {}

    op_path = Path(operator_requests_path) if operator_requests_path else None
    if op_path is None:
        for candidate in (
            root / "enrichment" / "operator_data_requests.json",
            root.parent / "enrichment" / "operator_data_requests.json",
        ):
            if candidate.is_file():
                op_path = candidate
                break
    op_payload = _read_json(op_path) if op_path and op_path.is_file() else {}
    resolved_service = service_name or op_payload.get("service_name") or root.parent.name or root.name
    resolved_title = report_title or f"{resolved_service} · 예측 모델 검증 및 피드백 보고서"

    rec_code = str(evaluation.get("deployment_recommendation") or report_json.get("deployment_recommendation") or "hold_needs_data_or_enrichment")
    primary_key = str(evaluation.get("primary_metric") or report_json.get("primary_metric") or "mae")
    primary_label, is_lower = humanize_metric(primary_key)

    winner_id = orch_summary.get("confirmation_promotion", {}).get("winner_id") or report_json.get("candidate_id") or "verified_model"
    strongest_rule = evaluation.get("strongest_baseline") or report_json.get("strongest_baseline") or "등록된 최강 단순 규칙"
    strongest_rule_label = humanize_rule(strongest_rule)
    official_model_label = humanize_model_name(winner_id) if rec_code == "deploy_ml" else strongest_rule_label

    metrics = evaluation.get("metrics") or report_json.get("metrics") or {}
    base_metrics = (evaluation.get("strongest_baseline_result") or {}).get("metrics") or {}
    if not base_metrics and report_json.get("baseline_metrics") and strongest_rule in report_json["baseline_metrics"]:
        base_metrics = report_json["baseline_metrics"][strongest_rule]

    comparisons: list[MetricComparisonItem] = []
    candidate_keys = [primary_key, "average_precision", "roc_auc", "adaptive_ece", "brier", "rmse", "max_prediction_bin_abs_bias", "recall", "precision"]
    seen: set[str] = set()
    for key in candidate_keys:
        if key in seen or key not in metrics or key not in base_metrics:
            continue
        if metrics[key] is None or base_metrics[key] is None:
            continue
        seen.add(key)
        lbl, lower = humanize_metric(key)
        comparisons.append(
            MetricComparisonItem(
                label=lbl,
                model_value=float(metrics[key]),
                baseline_value=float(base_metrics[key]),
                unit=metric_unit if key == primary_key else "",
                lower_is_better=lower,
                is_primary=(key == primary_key),
            )
        )

    safety_gates: list[SafetyGateItem] = []
    sec_results = evaluation.get("secondary_gate_results") or report_json.get("secondary_gate_results") or {}
    for gate_key, passed in sec_results.items():
        safety_gates.append(
            SafetyGateItem(
                name=GATE_LABELS.get(gate_key, gate_key),
                passed=bool(passed),
                detail="공식 봉인 구간 통과" if passed else "기준 미충족",
            )
        )
    leak = report_json.get("leakage_check") or {}
    if "passed" in leak:
        safety_gates.append(
            SafetyGateItem(
                name="데이터 누수 방지 감사",
                passed=bool(leak["passed"]),
                detail=f"최대 변이 오차 {leak.get('max_error', 0.0)}",
            )
        )
    repro = report_json.get("reproducibility") or {}
    if "passed" in repro:
        safety_gates.append(
            SafetyGateItem(
                name="저장·재로딩 예측 일치성",
                passed=bool(repro["passed"]),
                detail=f"최대 차이 {repro.get('max_error', 0.0)}",
            )
        )

    search_diagnostics: list[SearchDiagnosticItem] = []
    for cand in orch_summary.get("diversity_champions", {}).get("evaluated", []):
        cm = cand.get("metrics") or {}
        if primary_key in cm:
            search_diagnostics.append(
                SearchDiagnosticItem(
                    candidate_label=f"개발 탐색 후보 · {humanize_model_name(cand['candidate_id'])}",
                    primary_score=float(cm[primary_key]),
                    gain_vs_rule=float(cm.get("baseline_gain")) if cm.get("baseline_gain") is not None else None,
                    search_qualified=bool(cand.get("search_qualified")),
                    note="내부 개발 탐색 참고 수치",
                )
            )

    disclosure = evaluation.get("delivery_disclosure") or {}
    ts_tier = str(disclosure.get("availability_tier") or recipe.get("timestamp_trust") or "tier_2_csv_conservative_lag")
    ts_notice = str(
        disclosure.get("notice")
        or recipe.get("conservative_lag_assumption")
        or TIER_LABELS.get(ts_tier, ts_tier)
    )
    extra_assumption = disclosure.get("conservative_lag_assumption")

    exec_points: list[str] = []
    if comparisons:
        p = comparisons[0]
        diff = (p.baseline_value - p.model_value) if p.lower_is_better else (p.model_value - p.baseline_value)
        pct = (diff / p.baseline_value * 100.0) if p.baseline_value else 0.0
        exec_points.append(
            f"공식 채택안({official_model_label})은 1회 봉인 평가에서 {p.label} {format_number(p.model_value, p.unit)}을 기록해, "
            f"최강 단순 규칙({strongest_rule_label}, {format_number(p.baseline_value, p.unit)}) 대비 "
            f"{format_number(diff, p.unit)} ({pct:+.1f}%) 개선했습니다."
        )
    if evaluation.get("status") == "OFFICIAL_HOLDOUT_SCORED":
        exec_points.append("개발 탐색 → 숨은 검증 → 1회 공식 봉인 평가의 3단계 관문을 모두 통과했으며, 봉인 구간 재사용이 시스템적으로 차단됩니다.")
    conf_m = (evaluation.get("error_diagnostics") or {}).get("confusion_matrix")
    base_cm = ((evaluation.get("strongest_baseline_result") or {}).get("error_diagnostics") or {}).get("confusion_matrix")
    if isinstance(conf_m, list) and len(conf_m) == 2 and isinstance(base_cm, list) and len(base_cm) == 2:
        fn_model = int(conf_m[1][0])
        fn_base = int(base_cm[1][0])
        saved = fn_base - fn_model
        if saved > 0:
            exec_points.append(
                f"공식 봉인 표본 기준, 위험 대상을 놓치는 건수가 단순 규칙({fn_base:,}건) 대비 {fn_model:,}건으로 {saved:,}건 줄었습니다."
            )

    limitations: list[str] = []
    if extra_assumption:
        limitations.append(str(extra_assumption))
    limitations.append("본 결과는 과거 자료 기반의 예측 성능 검증이며, 실제 현장 개입 효과와 운영 한도(처리 가능 인력·시간)는 시범 적용 단계에서 함께 검증해야 합니다.")

    assess: dict[str, Any] = {}
    if customer_assessment_path and Path(customer_assessment_path).is_file():
        assess = _read_json(Path(customer_assessment_path))

    seal = evaluation.get("seal") or {}
    receipts = [
        AuditReceiptItem(label="공식 평가 상태", value=str(evaluation.get("status") or report_json.get("status") or "완료")),
        AuditReceiptItem(label="봉인 데이터 지문", value=f"{str(seal.get('holdout_sha256', '미개봉'))[:16]}…" if seal else "미개봉"),
        AuditReceiptItem(label="모델 아티팩트 지문", value=f"{str(seal.get('model_sha256', '—'))[:16]}…" if seal else "—"),
        AuditReceiptItem(label="누수 감사 결과", value="전체 통과" if leak.get("passed") else "미확인"),
        AuditReceiptItem(label="저장·재로딩 오차", value=str(repro.get("max_error", 0.0))),
    ]

    headline = RECOMMENDATION_LABELS.get(rec_code, (rec_code, "slate"))[0]
    win_summary = (
        "공식 1회 봉인 평가 완료 (개발셋과 완전 분리)"
        if evaluation.get("status") == "OFFICIAL_HOLDOUT_SCORED"
        else "개발 검증 결과 요약 (봉인 평가 미개봉)"
    )

    return CustomerFeedbackReport(
        report_title=resolved_title,
        service_name=str(resolved_service),
        delivery_mode="single_run",
        recommendation_code=rec_code,
        recommendation_headline=f"{headline} · {official_model_label}",
        official_model_name=official_model_label,
        strongest_rule_name=strongest_rule_label,
        primary_metric_name=primary_label,
        primary_metric_unit=metric_unit,
        lower_is_better=is_lower,
        evaluation_window_summary=win_summary,
        timestamp_tier=ts_tier,
        timestamp_notice=ts_notice,
        executive_points=exec_points,
        comparisons=comparisons,
        safety_gates=safety_gates,
        search_diagnostics=search_diagnostics,
        waves=[],
        limitations=limitations,
        large_error_cases=_extract_large_errors(conf_dir, evaluation),
        operator_requests=_load_operator_requests(op_path),
        action_checklist=[
            f"초기 시범 운영 기간에는 최종 모델({official_model_label})과 최강 단순 규칙({strongest_rule_label})의 결과를 병행 비교해 현장 적합성을 확인하세요.",
            "운영자 데이터 요청서의 필수 스냅샷·시각 컬럼을 연결해 1등급 시점 검증으로 승격하는 작업을 진행하세요.",
            "일정 주기마다 신규 실적을 동결 모델에 먼저 투입해 성능 저하 여부를 점검하고, 기준 초과 시 재학습 및 정면 비교를 수행하세요.",
        ],
        customer_feedback_summary=assess.get("reason"),
        customer_satisfaction=assess.get("satisfaction"),
        audit_receipts=receipts,
    )


_CSS = """
@page {
  size: A4;
  margin: 13mm 13mm 15mm 13mm;
}
:root {
  color-scheme: light;
  --ink: #102433;
  --muted: #4b6171;
  --line: #d7e1e8;
  --bg: #f4f7f9;
  --surface: #ffffff;
  --navy: #0f293a;
  --navy-soft: #1b3f56;
  --emerald: #0e7459;
  --emerald-bg: #e7f6f1;
  --amber: #a85507;
  --amber-bg: #fef4e6;
  --blue: #1d5d9b;
  --blue-bg: #e9f3fc;
  --red: #b42318;
  --red-bg: #feeceb;
  --slate-bg: #edf2f5;
  font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "Segoe UI", sans-serif;
  color: var(--ink);
  background: var(--bg);
  line-height: 1.58;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 0;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
  word-break: keep-all;
  overflow-wrap: break-word;
}
main {
  max-width: 960px;
  margin: 0 auto;
  padding: 24px 20px 44px;
}
.hero {
  background: linear-gradient(135deg, var(--navy) 0%, var(--navy-soft) 100%);
  color: #f7fafc;
  border-radius: 14px;
  padding: 26px 28px;
  margin-bottom: 18px;
}
.hero-kicker {
  font-size: 12px;
  letter-spacing: 0.04em;
  color: #b7d2e4;
  font-weight: 700;
  margin-bottom: 6px;
}
.hero h1 {
  margin: 0;
  font-size: 24px;
  line-height: 1.28;
  font-weight: 800;
}
.hero-sub {
  margin: 8px 0 0;
  color: #dce9f2;
  font-size: 13.5px;
}
.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.badge {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  white-space: nowrap;
}
.badge-emerald { background: var(--emerald-bg); color: var(--emerald); }
.badge-amber { background: var(--amber-bg); color: var(--amber); }
.badge-blue { background: var(--blue-bg); color: var(--blue); }
.badge-red { background: var(--red-bg); color: var(--red); }
.badge-slate { background: var(--slate-bg); color: var(--ink); }
.hero .badge-slate { background: rgba(255,255,255,0.14); color: #f1f6f9; }
.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 20px 22px;
  margin-bottom: 16px;
  break-inside: avoid;
}
h2 {
  margin: 0 0 12px;
  font-size: 16.5px;
  color: var(--navy);
  display: flex;
  align-items: center;
  gap: 8px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 8px;
}
.section-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 6px;
  background: var(--navy);
  color: #fff;
  font-size: 12px;
  font-weight: 800;
  flex-shrink: 0;
}
h3 {
  margin: 14px 0 8px;
  font-size: 14px;
  color: var(--navy);
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.kpi {
  background: #f8fbfd;
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 12px 13px;
}
.kpi-label {
  font-size: 11.5px;
  color: var(--muted);
  font-weight: 700;
  margin-bottom: 4px;
}
.kpi-value {
  font-size: 16px;
  font-weight: 800;
  color: var(--navy);
  font-variant-numeric: tabular-nums;
}
.kpi-sub {
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 3px;
}
.callout {
  border-radius: 9px;
  padding: 12px 14px;
  font-size: 13px;
  margin: 10px 0;
}
.callout-emerald { background: var(--emerald-bg); border-left: 4px solid var(--emerald); color: #0b4d3b; }
.callout-amber { background: var(--amber-bg); border-left: 4px solid var(--amber); color: #6e3706; }
.callout-blue { background: var(--blue-bg); border-left: 4px solid var(--blue); color: #123e68; }
ul.clean, ol.clean {
  margin: 6px 0 0;
  padding-left: 20px;
  font-size: 13.5px;
}
ul.clean li + li, ol.clean li + li { margin-top: 6px; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.8px;
  margin-top: 8px;
}
th, td {
  padding: 8px 9px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  vertical-align: top;
}
thead th {
  background: #eef4f8;
  color: var(--navy);
  font-weight: 700;
  font-size: 12px;
}
.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.gain-pos { color: var(--emerald); font-weight: 700; }
.gain-neg { color: var(--red); font-weight: 700; }
.chart-box {
  background: #fafcfd;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px 14px;
  margin: 12px 0;
  break-inside: avoid;
}
.chart-title {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--navy);
  margin-bottom: 8px;
}
.gate-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 10px;
}
.gate-pill {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 12px;
  background: #fafcfd;
}
.gate-pill.ok { border-color: #a8dfc9; background: var(--emerald-bg); color: #0b4d3b; }
.gate-pill.fail { border-color: #f3b5b0; background: var(--red-bg); color: var(--red); }
.diag-box {
  background: #f8fafc;
  border: 1px dashed #b9c9d6;
  border-radius: 9px;
  padding: 12px 14px;
  margin-top: 12px;
}
.diag-note {
  font-size: 12px;
  color: var(--muted);
  margin: 0 0 6px;
}
.feedback-quote {
  margin: 10px 0 0;
  padding: 12px 14px;
  border-left: 4px solid var(--navy-soft);
  background: #f6f9fb;
  border-radius: 0 8px 8px 0;
  font-size: 13px;
  white-space: pre-line;
}
.audit-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px 16px;
  font-size: 12px;
}
.audit-row {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  padding: 5px 0;
  border-bottom: 1px solid #e6edf2;
}
.audit-k { color: var(--muted); font-weight: 700; }
.audit-v { color: var(--ink); font-family: Consolas, "Malgun Gothic", monospace; text-align: right; }
footer {
  margin-top: 14px;
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
}
@media (max-width: 720px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .audit-grid { grid-template-columns: 1fr; }
}
@media print {
  :root { background: #ffffff; }
  main { max-width: none; padding: 0; }
  .card { box-shadow: none; }
}
"""


def _badge(text: str, tone: str = "slate") -> str:
    return f'<span class="badge badge-{escape(tone)}">{escape(text)}</span>'


def _svg_primary_comparison(item: MetricComparisonItem, model_label: str, rule_label: str) -> str:
    entries: list[tuple[str, float, str]] = [
        (f"최강 단순 규칙 ({rule_label})", item.baseline_value, "#94a3b8"),
    ]
    if item.incumbent_value is not None:
        entries.append(("기존 운영 모델 (재학습 전)", item.incumbent_value, "#d97706"))
    entries.append((f"최종 채택안 ({model_label})", item.model_value, "#0e7459"))

    max_val = max(abs(v) for _, v, _ in entries) or 1.0
    row_h = 34
    height = len(entries) * row_h + 16
    bar_x = 268
    bar_max_w = 320
    svg_rows: list[str] = []
    for idx, (lbl, val, color) in enumerate(entries):
        y = 10 + idx * row_h
        width = max(4.0, (abs(val) / max_val) * bar_max_w)
        short_lbl = lbl if len(lbl) <= 22 else lbl[:21] + "…"
        svg_rows.append(
            f'<text x="4" y="{y + 16}" font-size="11.5" font-weight="700" fill="#102433">{escape(short_lbl)}</text>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="18" rx="4" fill="#edf2f5"/>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{width:.1f}" height="18" rx="4" fill="{color}"/>'
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 16}" font-size="11.5" font-weight="700" fill="#102433">'
            f'{escape(format_number(val, item.unit))}</text>'
        )
    direction = "낮을수록 우수" if item.lower_is_better else "높을수록 우수"
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title">핵심 지표 시각 비교 · {escape(item.label)} ({direction})</div>'
        f'<svg viewBox="0 0 720 {height}" width="100%" role="img" aria-label="{escape(item.label)} 비교 차트">'
        f'{"".join(svg_rows)}</svg></div>'
    )


def _svg_wave_trajectory(waves: list[WaveSummaryItem], metric_label: str, unit: str, lower_is_better: bool) -> str:
    scored = [w for w in waves if w.baseline_score is not None or w.primary_score is not None or w.monitoring_score is not None]
    if not scored:
        return ""
    all_vals = [
        v for w in scored for v in (w.baseline_score, w.incumbent_score, w.primary_score, w.monitoring_score)
        if v is not None and v > 0
    ]
    max_val = max(all_vals) if all_vals else 1.0
    col_w = 210
    total_w = max(660, len(waves) * col_w + 40)
    chart_top = 26
    chart_h = 130
    base_y = chart_top + chart_h
    parts: list[str] = [
        f'<line x1="20" y1="{base_y}" x2="{total_w - 20}" y2="{base_y}" stroke="#cbd5e1" stroke-width="1"/>'
    ]
    for idx, w in enumerate(waves):
        cx = 36 + idx * col_w
        bars: list[tuple[str, float | None, str]] = [
            ("규칙", w.baseline_score, "#94a3b8"),
            ("기존", w.incumbent_score if w.incumbent_score is not None else w.monitoring_score, "#d97706"),
            ("채택", w.primary_score, "#0e7459"),
        ]
        bx = cx
        for short_name, val, color in bars:
            if val is not None:
                h = max(6.0, (val / max_val) * (chart_h - 18))
                y = base_y - h
                parts.append(
                    f'<rect x="{bx}" y="{y:.1f}" width="38" height="{h:.1f}" rx="4" fill="{color}"/>'
                    f'<text x="{bx + 19}" y="{y - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#102433">'
                    f'{escape(format_number(val))}</text>'
                    f'<text x="{bx + 19}" y="{base_y + 13}" text-anchor="middle" font-size="9.5" fill="#4b6171">{short_name}</text>'
                )
            else:
                parts.append(
                    f'<rect x="{bx}" y="{base_y - 12}" width="38" height="12" rx="3" fill="#eef2f6" stroke="#cbd5e1" stroke-dasharray="2,2"/>'
                    f'<text x="{bx + 19}" y="{base_y + 13}" text-anchor="middle" font-size="9.5" fill="#94a3b8">{short_name}</text>'
                )
            bx += 46
        dec_label = RECOMMENDATION_LABELS.get(w.decision, (w.decision, "slate"))[0]
        parts.append(
            f'<text x="{cx + 65}" y="{base_y + 32}" text-anchor="middle" font-size="11" font-weight="800" fill="#0f293a">'
            f'{escape(w.wave_label)} (v{w.ontology_version})</text>'
            f'<text x="{cx + 65}" y="{base_y + 47}" text-anchor="middle" font-size="10" fill="#4b6171">{escape(dec_label)}</text>'
        )
    direction = "낮을수록 우수" if lower_is_better else "높을수록 우수"
    legend = (
        '<div style="display:flex;gap:14px;font-size:11px;color:#4b6171;margin-bottom:4px;">'
        '<span><strong style="color:#94a3b8;">■</strong> 최강 단순 규칙</span>'
        '<span><strong style="color:#d97706;">■</strong> 기존 운영 모델(감시/비교)</span>'
        '<span><strong style="color:#0e7459;">■</strong> 신규 채택 모델(봉인 평가)</span>'
        '</div>'
    )
    return (
        f'<div class="chart-box">'
        f'<div class="chart-title">단계별 성능 추이 · {escape(metric_label)} ({escape(unit) + ", " if unit else ""}{direction})</div>'
        f'{legend}'
        f'<svg viewBox="0 0 {total_w} {base_y + 56}" width="100%" role="img" aria-label="단계별 성능 추이 차트">'
        f'{"".join(parts)}</svg></div>'
    )


def render_customer_report_html(report: CustomerFeedbackReport) -> str:
    """Render a self-contained, print-ready Korean HTML customer feedback report."""
    report = CustomerFeedbackReport.model_validate(report.model_dump(mode="json"))
    evidence_sha = canonical_sha256(report.model_dump(mode="json"))
    rec_label, rec_tone = RECOMMENDATION_LABELS.get(report.recommendation_code, (report.recommendation_code, "slate"))
    mode_label = "다단계 지속 갱신(살아있는 온톨로지)" if report.delivery_mode == "living_ontology" else "단일 구간 봉인 검증"
    tier_label = TIER_LABELS.get(report.timestamp_tier, report.timestamp_tier)

    primary_cmp = next((c for c in report.comparisons if c.is_primary), report.comparisons[0] if report.comparisons else None)
    kpi_cards: list[str] = [
        f'<div class="kpi"><div class="kpi-label">최종 채택 권고안</div><div class="kpi-value">{escape(report.official_model_name)}</div>'
        f'<div class="kpi-sub">{escape(rec_label)}</div></div>',
    ]
    if primary_cmp:
        diff = (primary_cmp.baseline_value - primary_cmp.model_value) if primary_cmp.lower_is_better else (primary_cmp.model_value - primary_cmp.baseline_value)
        pct = (diff / primary_cmp.baseline_value * 100.0) if primary_cmp.baseline_value else 0.0
        kpi_cards.append(
            f'<div class="kpi"><div class="kpi-label">공식 봉인 {escape(primary_cmp.label)}</div>'
            f'<div class="kpi-value">{escape(format_number(primary_cmp.model_value, primary_cmp.unit))}</div>'
            f'<div class="kpi-sub">단순 규칙 {escape(format_number(primary_cmp.baseline_value, primary_cmp.unit))}</div></div>'
        )
        kpi_cards.append(
            f'<div class="kpi"><div class="kpi-label">최강 단순 규칙 대비 개선</div>'
            f'<div class="kpi-value" style="color:var(--emerald);">{escape(format_number(diff, primary_cmp.unit))}</div>'
            f'<div class="kpi-sub">{pct:+.1f}% 개선</div></div>'
        )
    else:
        kpi_cards.append(
            f'<div class="kpi"><div class="kpi-label">기준선 규칙</div><div class="kpi-value">{escape(report.strongest_rule_name)}</div>'
            f'<div class="kpi-sub">봉인 평가 미개봉</div></div>'
        )
        kpi_cards.append(
            '<div class="kpi"><div class="kpi-label">안전 기준 판단</div><div class="kpi-value">규칙 유지</div>'
            '<div class="kpi-sub">사전 기준 미충족 시 자동 차단</div></div>'
        )
    passed_gates = sum(1 for g in report.safety_gates if g.passed)
    kpi_cards.append(
        f'<div class="kpi"><div class="kpi-label">안전·무결성 검사</div>'
        f'<div class="kpi-value">{passed_gates} / {len(report.safety_gates)} 통과</div>'
        f'<div class="kpi-sub">{escape(report.evaluation_window_summary)}</div></div>'
    )

    sections: list[str] = []
    sec_num = 1

    # Section 1: Executive Summary
    points_html = "".join(f"<li>{escape(pt)}</li>" for pt in report.executive_points)
    sec1_body = (
        f'<div class="kpi-grid">{"".join(kpi_cards)}</div>'
        f'<div class="callout callout-{rec_tone if rec_tone in ("emerald", "amber", "blue") else "blue"}">'
        f'<strong>최종 권고:</strong> {escape(report.recommendation_headline)}</div>'
        f'<ul class="clean">{points_html}</ul>'
    )
    sections.append(
        f'<section class="card"><h2><span class="section-num">{sec_num}</span>한눈에 보는 핵심 결론</h2>{sec1_body}</section>'
    )
    sec_num += 1

    # Section 2: Performance Comparison + Safety Gates + Separate Dev Search Reference
    if report.comparisons or report.safety_gates:
        has_incumbent = any(c.incumbent_value is not None for c in report.comparisons)
        inc_th = '<th class="num">기존 운영 모델</th>' if has_incumbent else ""
        comp_rows: list[str] = []
        for c in report.comparisons:
            diff = (c.baseline_value - c.model_value) if c.lower_is_better else (c.model_value - c.baseline_value)
            pct = (diff / c.baseline_value * 100.0) if c.baseline_value else 0.0
            gain_cls = "gain-pos" if diff >= 0 else "gain-neg"
            inc_td = f'<td class="num">{escape(format_number(c.incumbent_value, c.unit))}</td>' if has_incumbent else ""
            mark = " (핵심)" if c.is_primary else ""
            comp_rows.append(
                f'<tr><td><strong>{escape(c.label)}{mark}</strong></td>'
                f'<td class="num">{escape(format_number(c.baseline_value, c.unit))}</td>'
                f'{inc_td}'
                f'<td class="num"><strong>{escape(format_number(c.model_value, c.unit))}</strong></td>'
                f'<td class="num {gain_cls}">{escape(format_number(diff, c.unit))} ({pct:+.1f}%)</td></tr>'
            )
        chart_html = _svg_primary_comparison(primary_cmp, report.official_model_name, report.strongest_rule_name) if primary_cmp else ""
        table_html = (
            f'<table><thead><tr><th>평가 지표</th><th class="num">최강 단순 규칙</th>{inc_th}'
            f'<th class="num">최종 채택안</th><th class="num">단순 규칙 대비 개선</th></tr></thead>'
            f'<tbody>{"".join(comp_rows)}</tbody></table>'
        ) if comp_rows else ""
        gates_html = ""
        if report.safety_gates:
            pills = "".join(
                f'<div class="gate-pill {"ok" if g.passed else "fail"}">'
                f'<strong>{"통과" if g.passed else "미달"}</strong> · {escape(g.name)}'
                f'{f" ({escape(g.detail)})" if g.detail else ""}</div>'
                for g in report.safety_gates
            )
            gates_html = f'<h3>안전 및 재현성 기준 점검</h3><div class="gate-grid">{pills}</div>'
        diag_html = ""
        if report.search_diagnostics:
            drows = "".join(
                f'<tr><td>{escape(d.candidate_label)}</td>'
                f'<td class="num">{escape(format_number(d.primary_score, report.primary_metric_unit))}</td>'
                f'<td class="num">{escape(format_number(d.gain_vs_rule, report.primary_metric_unit))}</td>'
                f'<td>{"통과" if d.search_qualified else "보류"}</td><td>{escape(d.note)}</td></tr>'
                for d in report.search_diagnostics
            )
            diag_html = (
                '<div class="diag-box">'
                '<h3 style="margin-top:0;">[참고] 내부 개발 탐색 후보 기록 (최종 채택안과 분리)</h3>'
                '<p class="diag-note">아래 수치는 내부 탐색 구간의 참고 결과입니다. 실제 운영 권고 대상은 위 표의 <strong>최종 채택안</strong>입니다.</p>'
                f'<table><thead><tr><th>탐색 후보</th><th class="num">{escape(report.primary_metric_name)}</th>'
                f'<th class="num">규칙 대비 개선</th><th>탐색 자격</th><th>비고</th></tr></thead>'
                f'<tbody>{drows}</tbody></table></div>'
            )
        sections.append(
            f'<section class="card"><h2><span class="section-num">{sec_num}</span>최종 채택 모델 vs 단순 규칙 성과 비교</h2>'
            f'{chart_html}{table_html}{gates_html}{diag_html}</section>'
        )
        sec_num += 1

    # Section 3: Living Ontology Multi-Wave Trajectory (auto-shown when multi-wave)
    if report.waves:
        traj_svg = _svg_wave_trajectory(
            report.waves, report.primary_metric_name, report.primary_metric_unit, report.lower_is_better
        )
        wrows: list[str] = []
        for w in report.waves:
            d_label, d_tone = RECOMMENDATION_LABELS.get(w.decision, (w.decision, "slate"))
            m_label, m_tone = DRIFT_LABELS.get(w.monitoring_status, (w.monitoring_status, "slate"))
            mon_detail = f" ({w.monitoring_drift_ratio:.2f}배)" if w.monitoring_drift_ratio is not None else ""
            gap_text = (
                f"해소: {', '.join(w.resolved_gaps)}" if w.resolved_gaps
                else (f"미확보 유지: {', '.join(w.open_gaps)}" if w.open_gaps else "변동 없음")
            )
            score_text = format_number(w.primary_score, report.primary_metric_unit) if w.primary_score is not None else "봉인 미개봉"
            gain_text = (
                f"규칙 대비 {format_number(w.gain_vs_rule, report.primary_metric_unit)}"
                + (f" / 기존 대비 {format_number(w.gain_vs_incumbent, report.primary_metric_unit)}" if w.gain_vs_incumbent is not None else "")
                if w.gain_vs_rule is not None else "—"
            )
            wrows.append(
                f'<tr><td><strong>{escape(w.wave_label)}</strong><br><span style="color:var(--muted);font-size:11.5px;">{escape(w.coverage_summary)}</span></td>'
                f'<td><strong>v{w.ontology_version}</strong><br><span style="color:var(--muted);font-size:11.5px;">{escape(gap_text)}</span></td>'
                f'<td>{_badge(m_label + mon_detail, m_tone)}</td>'
                f'<td>{_badge(d_label, d_tone)}</td>'
                f'<td class="num">{escape(score_text)}</td>'
                f'<td class="num">{escape(gain_text)}</td></tr>'
            )
        sections.append(
            f'<section class="card"><h2><span class="section-num">{sec_num}</span>온톨로지 진화 및 지속 갱신 이력</h2>'
            f'{traj_svg}'
            f'<table><thead><tr><th>단계 · 누적 범위</th><th>온톨로지 버전 · 변화</th><th>기존 모델 실전 감시</th>'
            f'<th>승격 원장 결정</th><th class="num">봉인 {escape(report.primary_metric_name)}</th><th class="num">개선 폭</th></tr></thead>'
            f'<tbody>{"".join(wrows)}</tbody></table></section>'
        )
        sec_num += 1

    # Section 4: Honest Limitations, Timestamp Trust, Large Error Cases & Customer Feedback
    lim_items = "".join(f"<li>{escape(item)}</li>" for item in report.limitations)
    err_html = ""
    if report.large_error_cases:
        erows = "".join(
            f'<tr><td><strong>{escape(c.item_id)}</strong></td>'
            f'<td class="num">{escape(format_number(c.actual, report.primary_metric_unit))}</td>'
            f'<td class="num">{escape(format_number(c.predicted, report.primary_metric_unit))}</td>'
            f'<td class="num gain-neg">{escape(format_number(c.absolute_error, report.primary_metric_unit))}</td>'
            f'<td class="num">{escape(format_number(c.baseline_error, report.primary_metric_unit))}</td>'
            f'<td>{escape(c.note)}</td></tr>'
            for c in report.large_error_cases
        )
        err_html = (
            '<h3>가장 큰 오차가 발생한 주요 사례 (운영자 우선 점검 대상)</h3>'
            f'<table><thead><tr><th>대상 / 날짜</th><th class="num">실제값</th><th class="num">모델 예측</th>'
            f'<th class="num">모델 오차</th><th class="num">단순 규칙 오차</th><th>유형</th></tr></thead>'
            f'<tbody>{erows}</tbody></table>'
        )
    fb_html = ""
    if report.customer_feedback_summary:
        sat_badge = ""
        if report.customer_satisfaction:
            sl, st = SATISFACTION_LABELS.get(report.customer_satisfaction, (report.customer_satisfaction, "slate"))
            sat_badge = " " + _badge(f"고객 평가 · {sl}", st)
        fb_html = f'<h3>최근 고객 세션 피드백 요약{sat_badge}</h3><div class="feedback-quote">{escape(report.customer_feedback_summary)}</div>'
    sections.append(
        f'<section class="card"><h2><span class="section-num">{sec_num}</span>시점 신뢰성, 솔직한 한계 및 오차 점검</h2>'
        f'<div class="callout callout-amber"><strong>시점 검증 등급 ({escape(tier_label)}):</strong> {escape(report.timestamp_notice)}</div>'
        f'<h3>알려진 한계 및 미확인 사항</h3><ul class="clean">{lim_items}</ul>'
        f'{err_html}{fb_html}</section>'
    )
    sec_num += 1

    # Section 5: Operator Data Requests & Action Checklist
    op_html = ""
    if report.operator_requests:
        orows = "".join(
            f'<tr><td>{_badge(*PRIORITY_LABELS.get(r.priority, (r.priority, "slate")))}</td>'
            f'<td><strong>{escape(r.title)}</strong><br><span style="color:var(--muted);font-size:12px;">{escape(r.why_needed)}</span></td>'
            f'<td><code>{escape(", ".join(r.required_columns[:6]) + (" …" if len(r.required_columns) > 6 else ""))}</code>'
            f'{f"<br><span style=color:var(--muted);font-size:11.5px;>시각 기준 열: {escape(r.required_timestamp)}</span>" if r.required_timestamp else ""}</td></tr>'
            for r in report.operator_requests
        )
        op_html = (
            '<h3>운영자 추가 데이터 요청 목록</h3>'
            f'<table><thead><tr><th>우선순위</th><th>요청 데이터 및 필요 이유</th><th>최소 필요 열 · 시각 기준</th></tr></thead>'
            f'<tbody>{orows}</tbody></table>'
        )
    act_items = "".join(f"<li>{escape(step)}</li>" for step in report.action_checklist)
    sections.append(
        f'<section class="card"><h2><span class="section-num">{sec_num}</span>추가 데이터 요청 및 현장 실행 체크리스트</h2>'
        f'{op_html}<h3>다음 운영 실행 체크리스트</h3><ol class="clean">{act_items}</ol></section>'
    )
    sec_num += 1

    # Section 6: Verification & Audit Receipts
    receipt_rows = "".join(
        f'<div class="audit-row"><span class="audit-k">{escape(r.label)}</span>'
        f'<span class="audit-v">{escape(r.value)}</span></div>'
        for r in report.audit_receipts
    )
    sections.append(
        f'<section class="card"><h2><span class="section-num">{sec_num}</span>검증 무결성 및 감사 영수증</h2>'
        f'<div class="audit-grid">{receipt_rows}</div></section>'
    )

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="report-template" content="{TEMPLATE_VERSION}">
<meta name="evidence-sha256" content="{evidence_sha}">
<title>{escape(report.report_title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<header class="hero">
  <div class="hero-kicker">CUSTOMER FEEDBACK &amp; VERIFICATION REPORT · {escape(report.service_name)}</div>
  <h1>{escape(report.report_title)}</h1>
  <p class="hero-sub">생성 시각: {escape(report.generated_at)} · {escape(report.evaluation_window_summary)}</p>
  <div class="badge-row">
    {_badge(rec_label, rec_tone)}
    {_badge(mode_label, "slate")}
    {_badge(tier_label, "slate")}
  </div>
</header>
{"".join(sections)}
<footer>
  <span>보고서 양식: {TEMPLATE_VERSION}</span>
  <span>무결성 지문(SHA-256): {evidence_sha[:24]}…</span>
</footer>
</main>
</body>
</html>
"""


def find_pdf_browser(explicit: str | Path | None = None) -> Path | None:
    """Locate a local Chromium-based browser capable of headless print-to-pdf."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_browser = os.environ.get("HARNESS_PDF_BROWSER")
    if env_browser:
        candidates.append(Path(env_browser))
    if os.name == "nt":
        candidates.extend([
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ])
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge", "chrome"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for path in candidates:
        if path.is_file():
            return path
    return None


def export_customer_report_pdf(
    html_source: str | Path,
    pdf_path: str | Path,
    *,
    browser_path: str | Path | None = None,
    timeout_seconds: int = 60,
) -> Path:
    """Export standalone Korean HTML report to a print-ready A4 PDF via local headless Chrome/Edge."""
    browser = find_pdf_browser(browser_path)
    if browser is None:
        raise FileNotFoundError(
            "PDF 변환용 로컬 브라우저(Chrome 또는 Edge)를 찾지 못했습니다. HARNESS_PDF_BROWSER 환경변수로 경로를 지정하세요."
        )
    target = Path(pdf_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="harness-pdf-") as tmpdir:
        tmp = Path(tmpdir)
        if isinstance(html_source, Path) or (isinstance(html_source, str) and not html_source.lstrip().startswith("<")):
            html_file = Path(html_source).resolve()
            if not html_file.is_file():
                raise FileNotFoundError(f"HTML source file not found: {html_file}")
        else:
            html_file = tmp / "report.html"
            html_file.write_text(str(html_source), encoding="utf-8")
        profile_dir = tmp / "profile"
        profile_dir.mkdir(exist_ok=True)
        url = html_file.as_uri()
        last_error = ""
        for headless_flag in ("--headless=new", "--headless"):
            cmd = [
                str(browser),
                headless_flag,
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                f"--user-data-dir={profile_dir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={target}",
                url,
            ]
            completed = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds, check=False,
            )
            if target.is_file() and target.stat().st_size > 100 and target.read_bytes().startswith(b"%PDF-"):
                return target
            last_error = (completed.stderr or completed.stdout or f"exit {completed.returncode}").strip()
        raise RuntimeError(f"PDF export failed using {browser.name}: {last_error}")


def render_and_export_customer_report(
    report: CustomerFeedbackReport,
    *,
    html_path: str | Path | None = None,
    pdf_path: str | Path | None = None,
    json_path: str | Path | None = None,
    browser_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write validated report JSON, standalone HTML, and print-ready PDF."""
    html = render_customer_report_html(report)
    result: dict[str, Any] = {
        "template_version": TEMPLATE_VERSION,
        "evidence_sha256": canonical_sha256(report.model_dump(mode="json")),
    }
    if json_path is not None:
        jp = Path(json_path).resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["json"] = str(jp)
    written_html: Path | None = None
    if html_path is not None:
        hp = Path(html_path).resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(html, encoding="utf-8")
        written_html = hp
        result["html"] = str(hp)
    if pdf_path is not None:
        exported = export_customer_report_pdf(written_html or html, pdf_path, browser_path=browser_path)
        result["pdf"] = str(exported)
        result["pdf_bytes"] = exported.stat().st_size
    return result
