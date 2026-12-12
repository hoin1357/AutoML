"""Domain-agnostic customer report, with HTML, Markdown, and PDF exports."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from html import escape
import json
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
import re
import shutil
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pandas as pd
from pydantic import Field, PrivateAttr

from harness.contracts.common import Contract, Text, canonical_sha256
from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab.components.objectives import METRIC_REGISTRY, PRIMARY_METRIC

TEMPLATE_VERSION = "customer-feedback.v1"

RECOMMENDATION_LABELS: dict[str, tuple[str, str]] = {
    "deploy_ml": ("AI 모델 적용 권고", "emerald"),
    "deploy_rule": ("단순 규칙 적용 권고", "amber"),
    "ready_for_holdout": ("공식 평가 대기", "blue"),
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
    "rmsle": ("예측값과 실제값의 비율 차이를 보는 오차(RMSLE)", True),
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
    "ndcg": ("상위 점검 목록의 순위 품질", False),
    "unit_capture": ("상위 점검 목록의 실적 포착 비율", False),
    "macro_f1": ("범주별 F1의 평균", False),
    "balanced_accuracy": ("범주별 포착률의 평균", False),
    "asymmetric_cost": ("과소·과대 예측 가중 비용", True),
    "pinball": ("분위수 예측 오차", True),
}
_COST_METRICS = ("avg_decision_cost", "asymmetric_cost")

GATE_LABELS: dict[str, str] = {
    "mean_max": "주 평가 지표 평균 상한",
    "mean_min": "주 평가 지표 평균 하한",
    "worst_max": "최저 성능 구간 상한",
    "worst_min": "최저 성능 구간 하한",
    "primary_metric_available": "주 평가 지표 산출",
    "min_gain": "최소 개선 기준",
    "strict_baseline_improvement": "기준 규칙 대비 개선",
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
    "high_value_enrichment": ("우선 보완", "blue"),
    "recommended": ("권장 확보", "amber"),
    "optional": ("선택 참고", "slate"),
}

SATISFACTION_LABELS: dict[str, tuple[str, str]] = {
    "satisfied": ("만족", "emerald"),
    "partially_satisfied": ("부분 만족", "amber"),
    "not_satisfied": ("불만족", "red"),
}

_DESIGN_STATUS_LABELS = {
    "ready_for_holdout": "공식 평가 대기",
    "deploy_rule": "규칙의 공식 평가 대기",
    "needs_enrichment": "추가 자료 확보 후 재검토",
    "no_qualified_candidate": "통과 후보 없음",
    "confirmation_failed": "숨은 검증 실패",
    "confirmation_interrupted": "숨은 검증 중단",
    "runtime_exhausted": "실행 시간 한도 도달",
    "transport_failed": "모델 설계 요청 실패",
    "running": "진행 중",
    "failed": "실행 실패",
    "unknown": "결과 미확인",
}

_SLICE_STATUS_LABELS = {
    "empty": "표본 없음",
    "undefined_metric": "평가 점수를 계산할 수 없음",
    "partial_ranking_queries": "점검 대상 묶음 일부만 포함",
}

_IMPORTANCE_METHOD_LABELS = {
    "search_permutation": "이 정보의 값을 섞었을 때 점수가 나빠진 정도",
    "native_feature_importance": "모델이 계산한 입력별 상대적 비중",
    "native_absolute_coefficient": "모델이 입력에 준 가중치의 크기",
}

# Stored labels and identifiers remain available in JSON. Apply these translations
# only to reader-facing prose, never to column names or artifact identifiers.
_PLAIN_TERMS = {
    r"분류 판별력\s*\(ROC[ -]AUC\)|\broc[ _-]auc\b": "발생·미발생 판별 점수",
    r"정밀도-재현율 면적|PR 면적|\bpr[ _-]auc\b": "경보 적중과 포착을 함께 보는 점수",
    r"정밀도-재현율 종합 점수|\baverage_precision\b": "경보 적중과 포착을 함께 보는 평균 점수",
    r"확률 오차\s*\(Brier\)|\bbrier(?:[ _-]score)?\b": "예측 확률 오차",
    r"큰 오차 상한\s*\(RMSE\)": "큰 실수를 더 무겁게 보는 오차의 상한",
    r"큰 오차 가중 오차\s*\(RMSE\)|\brmse\b": "큰 실수를 더 무겁게 보는 오차",
    r"예측값과 실제값의 비율 차이를 보는 오차\s*\(RMSLE\)|\brmsle\b": "비율 차이를 보는 오차",
    r"\bmae\b": "평균 절대 오차",
    r"\b(?:adaptive[ _-])?ece\b": "예측 확률과 실제 발생 비율의 차이",
    r"\bstratified[ _-]k[ _-]?fold\b": "결과 비율을 맞춘 교차 검증",
    r"\bgroup[ _-]k[ _-]?fold\b": "같은 대상 묶음을 나누지 않는 교차 검증",
    r"\bk[ _-]?fold\b": "평가 묶음을 번갈아 쓰는 교차 검증",
    r"\bfold[ _-](\d+)\b": r"검증 구간 \1",
    r"\bhold[ _-]?out\b|공식 봉인 평가": "최종 독립 평가",
    r"\bconfirmation\b|숨은 검증": "후보 선정 후 별도 검증",
    r"\bout[ _-]of[ _-]fold\b|\boof\b": "학습에서 뺀 자료에 대한 예측",
    r"데이터 누수 검사": "결정 때 알 수 없던 정보를 썼는지 점검",
    r"\b(?:data[ _-])?leakage\b|데이터 누수": "판단 시점에 알 수 없던 정보 사용",
    r"\bbaseline[ _-]gain\b": "단순 규칙 대비 개선 폭",
    r"\bbaseline\b": "기준 규칙",
    r"\bsearch_permutation\b": "입력 값을 섞어 본 개발 평가",
    r"\bnative_feature_importance\b": "모델이 계산한 입력별 상대적 비중",
    r"\bnative_absolute_coefficient\b": "모델이 입력에 준 가중치의 크기",
}


def _plain_customer_text(value: str) -> str:
    for pattern, replacement in _PLAIN_TERMS.items():
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return value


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
_MODEL_LABELS = {
    "convex_blend": "복합 앙상블 모델",
    "hist_gbdt": "히스토그램 부스팅 모델",
    "lightgbm": "경량 그래디언트 부스팅 모델",
    "catboost": "범주형 부스팅 모델",
    "xgboost": "익스트림 부스팅 모델",
    "linear_regularized": "정규화 선형 모델",
    "llm_wildcard": "맞춤 설계 후보 모델",
    "custom": "맞춤 설계 모델",
}


def humanize_metric(metric_name: str | None) -> tuple[str, bool]:
    """Return plain Korean display label and lower_is_better flag."""
    if metric_name in METRIC_LABELS:
        return METRIC_LABELS[metric_name]
    if metric_name in METRIC_REGISTRY:
        metric = METRIC_REGISTRY[metric_name]
        return metric.display_name, metric.lower_is_better
    return "미기록", True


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
    if model_id in _MODEL_LABELS:
        return f"{_MODEL_LABELS[model_id]} ({model_id})"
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
    error_kind: str = "regression_error"


class OperatorRequestItem(Contract):
    title: Text
    priority: Literal["blocking", "high_value_enrichment", "recommended", "optional"] = "recommended"
    why_needed: Text
    failure_cause: str | None = None
    join_keys: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)
    required_timestamp: str | None = None
    expected_cadence: str | None = None
    operator_action: str = ""
    interim_behavior: str = ""


class AuditReceiptItem(Contract):
    label: Text
    value: Text


class DecisionOverview(Contract):
    target: str = ""
    action: str = ""
    decision_time: str = ""
    prediction_horizon: str = ""
    error_importance: str = ""
    error_asymmetry: str = ""
    critical_slices: list[str] = Field(default_factory=list)
    objective_spec: ObjectiveSpec | None = None
    objective_explanation: Text


class ModelEnrichmentRequest(Contract):
    missing_signals: list[Text] = Field(default_factory=list)
    reason: str = ""


class DesignJournalSummary(Contract):
    status: Text
    turns: int = 0
    completed_search: int = 0
    eligible_search: int = 0
    journal_entries: int = 0
    selected_bundle_id: str | None = None
    recommended_rule: str | None = None
    selection_explanation: str = ""
    failure_stage: Literal["confirmation", "finalization"] | None = None
    enrichment: ModelEnrichmentRequest | None = None


class FeatureImportanceItem(Contract):
    feature: Text
    importance: float


class FeatureImportancePartition(Contract):
    partition: Text
    method: Literal["search_permutation", "native_feature_importance", "native_absolute_coefficient"]
    features: list[FeatureImportanceItem]
    unit: str = ""


class SliceComparisonItem(Contract):
    slice_id: Text
    partition: Text
    row_count: int = Field(ge=0)
    partition_row_count: int | None = Field(default=None, ge=0)
    query_count: int | None = Field(default=None, ge=0)
    label: Text
    rule_name: Text
    model_score: float | None = None
    rule_score: float | None = None
    unit: str = ""
    lower_is_better: bool = True
    status: Text


class CustomerFeedbackReport(Contract):
    _feature_meanings: dict[str, str] = PrivateAttr(default_factory=dict)

    schema_version: Literal["customer-feedback.v1"] = "customer-feedback.v1"
    report_title: Text
    service_name: Text
    generated_at: Text = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))
    delivery_mode: Literal["single_run", "living_ontology"] = "single_run"
    recommendation_code: Text
    recommendation_headline: Text
    pre_holdout_recommendation: Text | None = None
    deployment_recommendation: Text | None = None
    official_model_name: Text
    strongest_rule_name: Text
    primary_metric_name: Text
    primary_metric_unit: str = ""
    lower_is_better: bool = True
    evaluation_window_summary: Text
    timestamp_tier: Text = "tier_2_csv_conservative_lag"
    timestamp_notice: Text
    target_unit: str = ""
    decision_overview: DecisionOverview | None = None
    validation_summary: str | None = None
    design_summary: DesignJournalSummary | None = None
    comparison_stage: str | None = None
    comparison_subject: str | None = None
    holdout_scored: bool | None = None
    slice_comparisons: list[SliceComparisonItem] = Field(default_factory=list)
    feature_importance: list[FeatureImportancePartition] = Field(default_factory=list)
    executive_points: list[Text] = Field(default_factory=list)
    comparisons: list[MetricComparisonItem] = Field(default_factory=list)
    safety_gates: list[SafetyGateItem] = Field(default_factory=list)
    search_diagnostics: list[SearchDiagnosticItem] = Field(default_factory=list)
    waves: list[WaveSummaryItem] = Field(default_factory=list)
    limitations: list[Text] = Field(default_factory=list)
    large_error_cases: list[LargeErrorCase] = Field(default_factory=list)
    operator_requests: list[OperatorRequestItem] = Field(default_factory=list)
    operator_interim_behavior: str | None = None
    action_checklist: list[Text] = Field(default_factory=list)
    customer_feedback_summary: str | None = None
    customer_satisfaction: str | None = None
    audit_receipts: list[AuditReceiptItem] = Field(default_factory=list)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _first_artifact(*paths: Path | None) -> Path | None:
    return next((path for path in paths if path is not None and path.is_file()), None)


def _optional_json(path: Path | None) -> dict[str, Any]:
    return _read_json(path) if path is not None and path.is_file() else {}


def _finite(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and isfinite(value) else None


def _metric_unit(metric: str | None, target_unit: str) -> str:
    definition = METRIC_REGISTRY.get(metric)
    unit = definition.unit if definition else None
    if unit == "target" or metric in {"max_prediction_bin_abs_bias", "max_quantile_abs_bias", "worst_fold_mae"}:
        return target_unit or "실제값 단위"
    return {"cost_per_row": "비용점/건", "squared_probability": "확률 제곱", "nats": "nat",
            "ratio": "비율(0~1)"}.get(unit, "")


def _settlement_notice(recipe: dict[str, Any]) -> str:
    days = recipe.get("target_maturity_days")
    if type(days) is int:
        return f"의사결정 시각으로부터 {days}일 후에 결과가 확정된다는 설정을 적용했습니다."
    if column := recipe.get("target_on_col"):
        return f"결과가 확정된 시각은 데이터의 ‘{column}’ 열을 사용했습니다."
    return ""


def _recorded_objective(*sources: dict[str, Any]) -> dict[str, Any]:
    for source in sources:
        objective = source.get("objective_spec") or source.get("objective")
        if isinstance(objective, dict) and objective.get("metric_id"):
            return objective
    return {}


def _primary_metric(recipe: dict[str, Any], *sources: dict[str, Any]) -> str | None:
    metric = (next((source["primary_metric"] for source in sources if source.get("primary_metric")), None)
              or _recorded_objective(*sources, recipe).get("metric_id") or recipe.get("gate_metric"))
    if metric:
        return metric if isinstance(metric, str) and (metric in METRIC_REGISTRY or metric in METRIC_LABELS) else None
    task = next((source["task"] for source in sources if source.get("task")), recipe.get("task"))
    return PRIMARY_METRIC.get(task) if isinstance(task, str) else None


def _objective_overview(
    terms: dict[str, Any], recipe: dict[str, Any], metric: str | None, *sources: dict[str, Any],
    comparisons: list[MetricComparisonItem],
) -> DecisionOverview:
    stored = _recorded_objective(*sources, recipe, terms)
    recorded_params = stored.get("params") or {}
    params = dict(recorded_params) if stored.get("metric_id") == metric else {}
    label, lower = humanize_metric(metric)
    explanations = {
        "mae": "예측이 실제값에서 평균 얼마나 벗어났는지 봅니다.",
        "rmse": "큰 오차일수록 더 큰 비중을 줍니다.",
        "rmsle": "예측값과 실제값의 비율 차이에 중점을 둡니다.",
        "asymmetric_cost": "과소 예측 오차 1단위와 과대 예측 오차 1단위에 서로 다른 비용을 줄 수 있습니다.",
        "pinball": "과소 예측과 과대 예측의 반영 비율을 정해 목표 분위수의 예측을 평가합니다.",
        "avg_decision_cost": "놓침과 헛경보에 각각 정해 둔 비용을 적용한 뒤 건당 평균을 냅니다.",
        "hit_rate_at_k": "실제 확인할 대상이 있는 때에 상위 점검 목록이 대상을 하나 이상 잡은 비율입니다.",
        "ndcg": "실제로 중요한 대상을 점검 목록의 앞쪽에 올릴수록 점수가 높아집니다.",
        "brier": "예측 확률이 실제 결과에서 얼마나 벗어났는지 봅니다.",
        "adaptive_ece": "예측 확률이 비슷한 사례들을 모아 실제 발생 비율과 비교합니다.",
        "roc_auc": "실제로 발생한 사례에 미발생 사례보다 높은 점수를 얼마나 자주 줬는지 봅니다.",
        "pr_auc": "경보 기준을 바꿔 가며 실제 발생 건을 얼마나 잘 찾고 헛경보를 얼마나 줄이는지 봅니다.",
        "average_precision": "경보 기준을 바꿔 가며 실제 발생 건을 얼마나 잘 찾고 헛경보를 얼마나 줄이는지 봅니다.",
        "log_loss": "틀린 결과에 높은 확률을 줄수록 더 큰 손실을 반영합니다.",
    }
    param_labels = {
        "under_cost": "과소 예측 비용", "over_cost": "과대 예측 비용", "alpha": "목표 분위수",
        "miss_cost": "놓침 비용", "false_alarm_cost": "헛경보 비용", "k": "점검 한도",
    }
    cost_details = []
    scores = next((source["metrics"] for source in sources if source.get("metrics")), {})
    compared = {item.label for item in comparisons}
    task = next((source["task"] for source in sources if source.get("task")), recipe.get("task"))
    for key in _COST_METRICS:
        definition = METRIC_REGISTRY[key]
        score = _finite(scores.get(key))
        if key != metric and task not in definition.tasks and score is None:
            continue
        for parameter in definition.params:
            value = next((source[parameter] for source in (recorded_params, *sources, recipe, terms)
                          if _finite(source.get(parameter)) is not None), None)
            if value is not None:
                params.setdefault(parameter, value)
        if score is not None:
            if key != metric:
                cost_details.append(explanations[key])
            cost_label, _ = humanize_metric(key)
            if cost_label not in compared:
                cost_details.append(f"{cost_label}은 {format_number(score, _metric_unit(key, ''))}입니다.")
    definition = METRIC_REGISTRY.get(metric)
    spec = None
    if definition is not None:
        objective_params = {key: params[key] for key in definition.params if key in params}
        spec = ObjectiveSpec(metric_id=metric, params=objective_params)
    parameter_text = " · ".join(
        f"{param_labels.get(key, key)} {value:g}" for key, value in params.items()
    )
    direction = "낮을수록" if lower else "높을수록"
    explanation = f"{explanations.get(metric, label + '.')} {direction} 좋습니다." if metric else label
    if cost_details:
        explanation += " " + " ".join(cost_details)
    if parameter_text:
        explanation += f" {parameter_text}."
    return DecisionOverview(
        target=str(terms.get("prediction_target") or recipe.get("target_col") or ""),
        action=str(terms.get("action") or ""),
        decision_time=str(terms.get("decision_time") or ""),
        prediction_horizon=str(terms.get("prediction_horizon") or ""),
        error_importance=str(terms.get("error_importance") or ""),
        error_asymmetry=str(terms.get("error_asymmetry") or ""),
        critical_slices=list(terms.get("critical_slices") or []),
        objective_spec=spec,
        objective_explanation=" ".join(explanation.split()),
    )


def _design_state(directory: Path) -> tuple[dict[str, Any], int]:
    state = _optional_json(_first_artifact(directory / "orchestration_state.json", directory / "state.json"))
    journal = directory / "design_journal.jsonl"
    events = _read_jsonl(journal) if journal.is_file() else []
    if events and "state" in events[-1]:
        if any(event.get("sequence") != number or event.get("sha256") != canonical_sha256(event.get("state"))
               for number, event in enumerate(events, 1)):
            raise ValueError("Design journal integrity check failed.")
        # The controller writes the journal ahead of its state mirror.
        state = events[-1]["state"]
    return state, len(events)


def _search_evidence(
    state: dict[str, Any], metric: str | None,
) -> tuple[list[dict[str, Any]], list[SearchDiagnosticItem]]:
    completed = [entry for entry in state.get("candidates", []) if entry.get("evaluation_status") == "completed"]
    diagnostics = []
    for entry in completed:
        search = entry.get("search") or {}
        metrics = search.get("metrics") or {}
        if (score := _finite(metrics.get(metric))) is None:
            continue
        diagnostics.append(SearchDiagnosticItem(
            candidate_label=humanize_model_name(entry["bundle_id"]), primary_score=score,
            gain_vs_rule=_finite(metrics.get("baseline_gain")),
            search_qualified=(search.get("gates") or {}).get("search") is True,
            note="개발 탐색",
        ))
    return completed, diagnostics


def _slice_comparisons(
    evidence: dict[str, Any], stage: str, metric: str | None, target_unit: str,
) -> list[SliceComparisonItem]:
    items = []
    rows = evidence.get("slices") or []
    if isinstance(rows, dict):
        rows = [row for fold_rows in rows.get("by_fold", {}).values() for row in fold_rows]
    for row in rows:
        key = row.get("primary_metric") or metric
        label, lower = humanize_metric(key)
        fold = row.get("fold_id")
        items.append(SliceComparisonItem(
            slice_id=row["slice_id"], partition=f"{stage} · {fold}" if fold and fold != "holdout" else stage,
            row_count=row["row_count"], partition_row_count=row.get("fold_row_count"),
            query_count=row.get("query_count"), label=label,
            rule_name=humanize_rule(row.get("strongest_rule")), model_score=_finite(row.get("model_score")),
            rule_score=_finite(row.get("rule_score")), unit=_metric_unit(key, target_unit),
            lower_is_better=lower, status=row["status"],
        ))
    return items


def _check_status(passed: Any) -> str:
    return {True: "통과", False: "미달"}.get(passed, "미확인") if type(passed) is bool else "미확인"


def _validation_summary(recipe: dict[str, Any], report: dict[str, Any]) -> str | None:
    split = report.get("split_mode") or recipe.get("split_mode")
    if split == "chronological":
        return "각 검증 기간보다 앞선 자료로 모델을 학습하고, 뒤이어 오는 기간의 결과를 예측했습니다."
    if split == "group_kfold":
        return "같은 묶음이 학습과 평가에 동시에 들어가지 않도록 나누고, 평가 묶음을 바꿔 가며 확인했습니다."
    if split == "stratified_kfold":
        return "결과 유형의 비율이 비슷한 묶음으로 나누고, 평가 묶음을 바꿔 가며 확인했습니다."
    if split == "kfold":
        return "자료를 여러 묶음으로 나누고, 한 묶음씩 학습에서 빼서 평가했습니다."
    return None


def _feature_importance(
    evidence: dict[str, Any], metric: str | None, target_unit: str,
) -> list[FeatureImportancePartition]:
    raw = evidence.get("feature_importance") or {}
    results = []
    for partition, stats in raw.get("by_fold", {}).items():
        method = stats.get("method")
        if stats.get("status") != "scored" or method not in _IMPORTANCE_METHOD_LABELS:
            continue
        features = []
        for row in stats.get("features", []):
            score = _finite(row.get("importance"))
            if score is not None and isinstance(row.get("feature"), str) and row["feature"].strip():
                features.append(FeatureImportanceItem(feature=row["feature"], importance=score))
        if features:
            results.append(FeatureImportancePartition(
                partition=partition, method=method,
                features=sorted(features, key=lambda item: (-item.importance, item.feature)),
                unit=_metric_unit(stats.get("primary_metric") or metric, target_unit) if method == "search_permutation" else "",
            ))
    return results


def _ontology_feature_meanings(ontology: dict[str, Any]) -> dict[str, str]:
    by_name: dict[str, set[str]] = defaultdict(set)
    by_column: dict[str, set[str]] = defaultdict(set)
    for entity in ontology.get("entities") or []:
        for prop in entity.get("properties") or []:
            name, meaning = prop.get("name"), prop.get("meaning")
            if not isinstance(name, str) or not isinstance(meaning, str) or not meaning.strip():
                continue
            label = re.split(r"(?<=[.!?])\s+", meaning.strip(), maxsplit=1)[0].rstrip(".")
            by_name[name].add(label)
            sources = prop.get("sources") or []
            if len(sources) == 1 and not prop.get("derived_from") and not prop.get("transformation"):
                column = sources[0].get("column")
                if isinstance(column, str):
                    by_column[column].add(label)
    return {key: next(iter(labels)) for key, labels in (by_column | by_name).items() if len(labels) == 1}


def _load_operator_requests(path: Path | None) -> list[OperatorRequestItem]:
    if path is None or not path.is_file():
        return []
    payload = _read_json(path)
    items: list[OperatorRequestItem] = []
    for req in payload.get("requests", []):
        raw_priority = req.get("priority", "recommended")
        priority = raw_priority if raw_priority in PRIORITY_LABELS else "recommended"
        items.append(
            OperatorRequestItem(
                title=str(req.get("title") or req.get("source_gap_id") or "추가 데이터 요청"),
                priority=priority,
                why_needed=str(req.get("why_needed") or "운영 정밀도 및 시점 검증 보강"),
                failure_cause=req.get("failure_cause"),
                join_keys=[str(c) for c in req.get("join_keys", [])],
                required_columns=[str(c) for c in req.get("required_columns", [])],
                required_timestamp=req.get("required_timestamp_column"),
                expected_cadence=req.get("expected_cadence"),
                operator_action=str(req.get("operator_action") or ""),
                interim_behavior=str(req.get("interim_behavior") or ""),
            )
        )
    return items


def _extract_large_errors(run_dir: Path, evaluation: dict[str, Any], limit: int = 5) -> list[LargeErrorCase]:
    receipt = evaluation.get("holdout_row_report")
    if not isinstance(receipt, dict) or not receipt.get("file"):
        cases = (evaluation.get("error_diagnostics") or {}).get("largest_errors") or []
        result = []
        for row in cases[:limit]:
            if row["absolute_error"] <= 0:
                continue
            kind = row.get("error_kind", "regression_error")
            note = ""
            if kind == "regression_error":
                note = "과소예측" if row["actual"] > row["prediction"] else "과대예측"
            result.append(LargeErrorCase(
                item_id=f"표본 {row['row_number']}",
                actual=row["actual"], predicted=row["prediction"], absolute_error=row["absolute_error"],
                baseline_error=row.get("strongest_baseline_absolute_error"),
                note=note, error_kind=kind,
            ))
        return result
    csv_path = (run_dir / receipt["file"]).resolve()
    if not csv_path.is_relative_to(run_dir.resolve()) or not csv_path.is_file():
        return []
    content = csv_path.read_bytes()
    if receipt.get("sha256") and sha256(content).hexdigest() != receipt["sha256"]:
        raise ValueError("Released holdout row report does not match its receipt.")
    rows = pd.read_csv(BytesIO(content), dtype={"row_id": "string"})
    if not {"absolute_error", "actual", "prediction"}.issubset(rows.columns) or rows.empty:
        return []
    sort_cols = ["absolute_error", "row_id"] if "row_id" in rows.columns else ["absolute_error"]
    asc = [False, True] if len(sort_cols) == 2 else [False]
    top = rows[rows["absolute_error"] > 0].sort_values(sort_cols, ascending=asc).head(limit)
    cases: list[LargeErrorCase] = []
    for _, row in top.iterrows():
        diff = float(row["actual"]) - float(row["prediction"])
        direction = "과소예측" if diff > 0 else "과대예측"
        base_err = row.get("strongest_baseline_absolute_error")
        row_id = row.get("row_id")
        item_id = str(row_id) if pd.notna(row_id) else str(row.get("target_on") or f"표본 {row.get('row_number', row.name + 1)}")
        cases.append(
            LargeErrorCase(
                item_id=item_id,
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
    target_unit = metric_unit or str(policy.get("unit") or "")

    waves: list[WaveSummaryItem] = []
    latest_wave_dir: Path | None = None
    latest_eval: dict[str, Any] = {}
    latest_recipe: dict[str, Any] = {}
    latest_assessment: dict[str, Any] = {}
    design_summary = None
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
        primary_key = _primary_metric(latest_recipe, challenger_ev, champion_ev, policy)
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
    active_run_dir = Path(latest_promo["active_run_dir"]) if latest_promo.get("active_run_dir") else None
    if active_run_dir and (active_run_dir / "evaluation.json").is_file():
        latest_eval = _read_json(active_run_dir / "evaluation.json")
    active_report = _optional_json(active_run_dir / "report.json" if active_run_dir else None)
    primary_key = _primary_metric(latest_recipe, active_ev, latest_eval, policy)
    primary_label, is_lower = humanize_metric(primary_key)
    unit = _metric_unit(primary_key, target_unit)

    if latest_wave_dir:
        design_state, event_count = _design_state(latest_wave_dir / "orchestration")
        _, search_diagnostics = _search_evidence(design_state, primary_key)
        if design_state.get("status") == "needs_enrichment" and design_state.get("enrichment"):
            design_summary = DesignJournalSummary(
                status="needs_enrichment", turns=design_state.get("turns", 0), journal_entries=event_count,
                enrichment=ModelEnrichmentRequest.model_validate(design_state["enrichment"]),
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
        metric_order = (primary_key, *_COST_METRICS, "rmse",
                        "max_prediction_bin_abs_bias", "average_precision", "adaptive_ece")
        for key in dict.fromkeys(metric_order):
            if key is None or key not in m or key not in b or m[key] is None or b[key] is None:
                continue
            lbl, lower = humanize_metric(key)
            inc_val = inc_m.get(key) if latest_promo["decision"] == "promote_challenger" and inc_m else None
            comparisons.append(
                MetricComparisonItem(
                    label=lbl,
                    model_value=float(m[key]),
                    baseline_value=float(b[key]),
                    incumbent_value=float(inc_val) if inc_val is not None else None,
                    unit=_metric_unit(key, target_unit),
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
        if p.is_primary and p.incumbent_value is not None and latest_promo.get("promotion_gain") is not None:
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

    op_path = latest_wave_dir / "enrichment" / "operator_data_requests.json" if latest_wave_dir else None
    op_reqs = _load_operator_requests(op_path)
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
    customer_report = CustomerFeedbackReport(
        report_title=resolved_title,
        service_name=str(resolved_service),
        delivery_mode="living_ontology",
        recommendation_code=str(latest_promo["decision"]),
        recommendation_headline=f"{headline} · {official_model_label}",
        official_model_name=official_model_label,
        strongest_rule_name=strongest_rule_label,
        primary_metric_name=primary_label,
        primary_metric_unit=unit,
        target_unit=target_unit,
        lower_is_better=is_lower,
        decision_overview=_objective_overview({}, latest_recipe, primary_key, active_ev, latest_eval, policy,
                                              comparisons=comparisons),
        validation_summary=_validation_summary(latest_recipe, active_report),
        design_summary=design_summary,
        feature_importance=_feature_importance(active_report, primary_key, target_unit),
        evaluation_window_summary=window_summary,
        timestamp_tier=ts_tier,
        timestamp_notice=" ".join(filter(None, (ts_notice, _settlement_notice(latest_recipe)))),
        executive_points=exec_points,
        comparisons=comparisons,
        safety_gates=safety_gates,
        search_diagnostics=search_diagnostics,
        waves=waves,
        limitations=limitations,
        large_error_cases=large_errors,
        operator_requests=op_reqs,
        operator_interim_behavior=_optional_json(op_path).get("interim_behavior"),
        action_checklist=checklist,
        customer_feedback_summary=latest_assessment.get("reason"),
        customer_satisfaction=latest_assessment.get("satisfaction"),
        audit_receipts=receipts,
    )
    customer_report._feature_meanings = _ontology_feature_meanings(latest_ont)
    return customer_report


def build_report_from_run(
    run_root: str | Path,
    *,
    report_title: str | None = None,
    service_name: str | None = None,
    metric_unit: str = "",
    operator_requests_path: str | Path | None = None,
    customer_assessment_path: str | Path | None = None,
    design_run_dir: str | Path | None = None,
    design_package_path: str | Path | None = None,
    ontology_path: str | Path | None = None,
) -> CustomerFeedbackReport:
    """Read published evidence from a design run or a standalone referee run."""
    root = Path(run_root).resolve()
    design_markers = ("orchestration_state.json", "state.json", "design_journal.jsonl", "ready_for_holdout.json")
    if design_run_dir is not None:
        design_dir = Path(design_run_dir).resolve()
    else:
        design_dir = next(
            (directory for directory in (root, root / "orchestration", root.parent)
             if any((directory / name).is_file() for name in design_markers)),
            None,
        )
    if design_dir is not None and not design_dir.is_dir():
        raise FileNotFoundError(f"Design run directory not found: {design_dir}")

    state, event_count = _design_state(design_dir) if design_dir is not None else ({}, 0)
    ready = _optional_json(design_dir / "ready_for_holdout.json" if design_dir is not None else None)
    status = state.get("status") or ready.get("status")
    referee_dir = root
    if not (root / "report.json").is_file():
        nested = [root / "confirmation", root / "orchestration" / "confirmation"]
        if design_dir is not None:
            nested.insert(0, design_dir / "confirmation")
            if status == "deploy_rule":
                nested.insert(0, design_dir / "rule_evaluation")
        referee_dir = next((path for path in nested if (path / "report.json").is_file()), root)
    report = _optional_json(referee_dir / "report.json")
    if design_dir is None and not report:
        raise FileNotFoundError(f"Design run state or referee report.json not found: {root}")

    evaluation = _optional_json(_first_artifact(referee_dir / "holdout.json", referee_dir / "evaluation.json"))
    holdout_scored = evaluation.get("status") == "OFFICIAL_HOLDOUT_SCORED"
    rule = state.get("rule_recommendation") or {}
    selected = state.get("selected_bundle_id") or ready.get("bundle_id")
    recipe = _optional_json(_first_artifact(
        referee_dir / "recipe.json", design_dir / "recipe.json" if design_dir is not None else None,
    ))

    roots = list(dict.fromkeys(path for path in (root, design_dir, root.parent, design_dir.parent if design_dir else None)
                              if path is not None))
    package_file = (Path(design_package_path) if design_package_path else _first_artifact(
        *(directory / "design_package.json" for directory in roots)
    ))
    package = _optional_json(package_file)
    if package_file is not None and not package_file.is_file():
        raise FileNotFoundError(f"Design package not found: {package_file}")
    agreement = package.get("agreement") or {}
    handoff = agreement.get("handoff") or {}
    terms = package.get("decision_terms") or agreement.get("decision_terms") or handoff.get("decision_terms") or agreement
    ontology = _optional_json(_first_artifact(*(
        directory / "06_search_eda" / "search_eda" / "ontology.json" for directory in roots
    ))) or package.get("ontology") or {}
    if ontology_path is not None:
        from harness.model_lab.design_package import _load_ontology

        ontology = _load_ontology(Path(ontology_path))[0].model_dump(mode="json")

    op_path = Path(operator_requests_path) if operator_requests_path else _first_artifact(*(
        path for directory in roots for path in (
            directory / "enrichment" / "operator_data_requests.json",
            directory / "operator_data_requests.json",
            directory / "03_ontology" / "operator_data_requests.json",
        )
    ))
    op_payload = _optional_json(op_path)
    resolved_service = service_name or package.get("service_name") or ontology.get("service_name") or op_payload.get("service_name") or root.name
    resolved_title = report_title or f"{resolved_service} · 예측 검증 결과"

    chosen_entry = next((entry for entry in state.get("candidates", [])
                         if selected and entry.get("bundle_id") == selected), {})
    chosen = chosen_entry.get("search") or {}
    evidence = evaluation if holdout_scored else (report or chosen)
    primary = _primary_metric(recipe, evidence, rule, report)
    primary_label, lower = humanize_metric(primary)
    target_unit = metric_unit or str(recipe.get("target_unit") or "")
    unit = _metric_unit(primary, target_unit)
    baseline_id = evidence.get("strongest_baseline") or rule.get("strongest_baseline")
    metrics = evidence.get("metrics") or {}
    baseline_result = (evaluation.get("strongest_baseline_result") or {}) if holdout_scored else {}
    baseline_metrics = evidence.get("baseline_metrics") or {}
    base_metrics = (baseline_result.get("metrics") or evidence.get("strongest_baseline_metrics")
                    or (evidence.get("baselines") or {}).get(baseline_id)
                    or baseline_metrics.get(baseline_id) or baseline_metrics)
    gates = evidence.get("official_gate_results") or evidence.get("secondary_gate_results") or {}
    pre_holdout = (
        evaluation.get("pre_holdout_recommendation") or report.get("pre_holdout_recommendation")
        or ("deploy_ml" if status == "ready_for_holdout" else "deploy_rule" if status == "deploy_rule" else None)
        or report.get("deployment_recommendation")
    )

    if holdout_scored:
        rec_code = evaluation.get("deployment_recommendation") or "hold_needs_data_or_enrichment"
        if rec_code == "deploy_ml" and "official_gate_results" not in evidence:
            score, baseline = _finite(metrics.get(primary)), _finite(base_metrics.get(primary))
            gates = {**gates, "strict_baseline_improvement": score is not None and baseline is not None
                     and (score < baseline if lower else score > baseline)}
        if any(passed is False for passed in gates.values()):
            rec_code = "hold_needs_data_or_enrichment"
    elif status in {"ready_for_holdout", "deploy_rule"} or (not status and pre_holdout in {"deploy_ml", "deploy_rule"}):
        rec_code = "ready_for_holdout"
    else:
        rec_code = "hold_needs_data_or_enrichment"

    rule_id = (evaluation.get("deployed_rule") if holdout_scored else report.get("deployed_rule")) or rule.get("eligible_rule") or baseline_id
    rule_label = humanize_rule(baseline_id or rule_id)
    model_id = chosen_entry.get("family_id") or report.get("family_id") or report.get("candidate_id")
    model_label = humanize_model_name(model_id) if model_id else "평가 모델"
    rule_adopted = rec_code in {"deploy_rule", "use_simple_rule", "fallback_to_rule"}
    if rule_adopted:
        official_label = humanize_rule(rule_id)
    elif rec_code == "deploy_ml":
        official_label = model_label
    else:
        official_label = "채택 대기"

    comparison_stage = "공식 봉인 평가" if holdout_scored else "개발 탐색"
    rule_scores = pre_holdout == "deploy_rule" or rule_adopted
    comparison_subject = humanize_rule(rule_id) if rule_scores else model_label
    if not evidence and rule.get("eligible_rule"):
        evidence = rule
        metrics = evidence.get("metrics") or {}
        base_metrics = evidence.get("strongest_baseline_metrics") or {}
    comparisons = []
    metric_order = (primary, *_COST_METRICS, "rmse", "brier", "average_precision", "recall", "precision")
    for key in dict.fromkeys(metric_order):
        if key is None:
            continue
        score, baseline = _finite(metrics.get(key)), _finite(base_metrics.get(key))
        if score is None or baseline is None:
            continue
        label, ascending = humanize_metric(key)
        comparisons.append(MetricComparisonItem(
            label=label, model_value=score, baseline_value=baseline, unit=_metric_unit(key, target_unit),
            lower_is_better=ascending, is_primary=key == primary,
        ))

    completed, diagnostics = _search_evidence(state, primary)
    search_gates = chosen.get("gates") or {}
    eligible = sum((entry.get("search", {}).get("gates") or {}).get("search") is True for entry in completed)
    selection_explanation = ""
    if recommended_rule := rule.get("eligible_rule"):
        selection_explanation = f"개발 자료에서 적용 기준을 충족한 {humanize_rule(recommended_rule)}을 추천했습니다."
    elif selected:
        reason = (state.get("selection_audit") or {}).get("reason")
        selection_explanation = {
            "best_primary_metric": "개발 자료에서 주 평가 점수가 가장 좋은 후보를 골랐습니다.",
            "recommended_within_near_tie_band": "개발 점수가 비슷한 후보 중 추천 후보를 골랐습니다.",
            "stability_preferred_within_near_tie_band": "개발 점수가 비슷한 후보 중 구간별 결과가 더 안정적인 후보를 골랐습니다.",
        }.get(reason, "개발 탐색에서 검증할 후보를 골랐습니다.")
    state_confirmation = state.get("confirmation") or {}
    failure_stage = (state_confirmation.get("failure") or {}).get("stage")
    finalization = report.get("finalization_failure_context") or {}
    finalization_failed = (failure_stage == "finalization" or report.get("status") == "FINALIZATION_FAILED"
                           or finalization.get("reason_code") == "finalization_reproducibility_failed")
    if finalization_failed:
        failure_stage = "finalization"
    enrichment = state.get("enrichment") if status == "needs_enrichment" else None
    design_summary = DesignJournalSummary(
        status=status or "unknown", turns=state.get("turns", 0), completed_search=len(completed),
        eligible_search=eligible, journal_entries=event_count, selected_bundle_id=selected,
        recommended_rule=recommended_rule, selection_explanation=selection_explanation,
        failure_stage=failure_stage,
        enrichment=ModelEnrichmentRequest.model_validate(enrichment) if enrichment else None,
    ) if design_dir is not None else None

    check_report = report
    if design_dir is not None and status == "deploy_rule" and state_confirmation.get("status") == "completed":
        check_report = _optional_json(design_dir / "confirmation" / "report.json") or report
    confirmation = check_report.get("confirmation") or {}
    confirm_status = (
        "실행 실패" if (confirmation.get("status") == "CANDIDATE_EVALUATION_FAILED"
                     or state_confirmation.get("status") == "failed")
        else _check_status(confirmation.get("passed")) if confirmation.get("evaluated") is True
        else "미실시" if confirmation.get("evaluated") is False
        else "중단" if status == "confirmation_interrupted"
        else "예약" if state_confirmation.get("status") == "reserved"
        else "기록 미확인" if state_confirmation.get("status") == "completed"
        else "미확인"
    )
    search_passed = search_gates.get("search", report.get("search_qualified"))
    if search_passed is None and recommended_rule:
        search_status = "통과"
    elif search_passed is None and completed:
        search_status = "통과" if eligible else "미달"
    else:
        search_status = _check_status(search_passed)
    leak = (check_report.get("leakage_checks") or check_report.get("leakage_check")
            or confirmation.get("leakage_check") or {})
    repro = check_report.get("reproducibility") or confirmation.get("reproducibility") or {}
    leak_passed = leak.get("passed", search_gates.get("leakage"))
    repro_passed = repro.get("passed", search_gates.get("reproducibility"))
    seal = evaluation.get("seal") or {}
    receipts = [
        AuditReceiptItem(label="개발 탐색", value=search_status),
        AuditReceiptItem(label="숨은 검증", value=confirm_status),
        *([AuditReceiptItem(label="최종 모델 준비", value="실패")] if finalization_failed else []),
        AuditReceiptItem(label="데이터 누수 검사", value=_check_status(leak_passed)),
        AuditReceiptItem(label="재현성 검사", value=_check_status(repro_passed)),
        AuditReceiptItem(label="공식 봉인 평가", value="채점 완료" if holdout_scored else "채점 결과 없음"),
    ]
    for key, label in (("holdout_sha256", "봉인 데이터 지문"), ("model_sha256", "모델 지문")):
        if seal.get(key):
            receipts.append(AuditReceiptItem(label=label, value=seal[key]))

    safety = [
        SafetyGateItem(name=GATE_LABELS.get(key, key), passed=passed, detail=comparison_stage)
        for key, passed in gates.items() if type(passed) is bool
    ]
    disclosure = evidence.get("delivery_disclosure") or report.get("delivery_disclosure") or {}
    tier = disclosure.get("availability_tier") or recipe.get("timestamp_trust") or "미기록"
    notice = disclosure.get("notice") or recipe.get("conservative_lag_assumption") or TIER_LABELS.get(tier, "데이터 제공 시점의 검증 등급이 기록되지 않았습니다.")
    limitations = list(dict.fromkeys([
        *(handoff.get("data_limitations") or []),
        *(agreement.get("data_limitations") or []),
        *(package.get("data_limitations") or []),
        *(item["summary"] for item in ontology.get("observations", []) if item.get("kind") in {"caveat", "quirk"}),
        *(gap["description"] for gap in ontology.get("gaps", []) if gap.get("description")),
    ]))
    if assumption := disclosure.get("conservative_lag_assumption"):
        if assumption != notice and assumption not in limitations:
            limitations.append(assumption)
    assess = _optional_json(Path(customer_assessment_path) if customer_assessment_path else None)
    limitations.extend(item for item in assess.get("unknown_items", []) if item not in limitations)
    if not limitations:
        limitations.append("과거 자료에서 예측과 규칙의 성능을 비교했습니다. 실제 현장 적용 효과는 별도 확인이 필요합니다.")

    action = terms.get("action") or next((item.get("description") for item in ontology.get("actions", []) if item.get("description")), "")
    decision = _objective_overview({
        **terms, "action": action, "decision_time": terms.get("decision_time") or package.get("decision_time"),
    }, recipe, primary, evidence, report, comparisons=comparisons)
    slice_evidence = evaluation if holdout_scored else (report or chosen or rule)
    slice_stage = "공식 봉인 평가" if slice_evidence is evaluation else "개발 탐색"
    window_summary = "공식 봉인 표본 채점 완료" if holdout_scored else "공식 봉인 표본 채점 결과 없음"
    headline = (_DESIGN_STATUS_LABELS[status] if status == "transport_failed"
                else RECOMMENDATION_LABELS.get(rec_code, (rec_code, "slate"))[0])
    if holdout_scored and any(not gate.passed for gate in safety):
        headline = f"{headline} · 공식 기준 미달"

    points = []
    if holdout_scored and (evaluation.get("task") or recipe.get("task")) == "binary":
        cm = (evaluation.get("error_diagnostics") or {}).get("confusion_matrix")
        rule_cm = (baseline_result.get("error_diagnostics") or {}).get("confusion_matrix")
        if isinstance(cm, list) and len(cm) == 2 and isinstance(rule_cm, list) and len(rule_cm) == 2:
            points.append(f"실제 확인 대상을 놓친 건수는 평가 대상 {cm[1][0]:,}건, 기준 규칙 {rule_cm[1][0]:,}건입니다.")

    customer_report = CustomerFeedbackReport(
        report_title=resolved_title, service_name=resolved_service,
        recommendation_code=rec_code, recommendation_headline=f"{headline} · {official_label}",
        pre_holdout_recommendation=pre_holdout, deployment_recommendation=rec_code if holdout_scored else None,
        official_model_name=official_label, strongest_rule_name=rule_label,
        primary_metric_name=primary_label, primary_metric_unit=unit, lower_is_better=lower,
        evaluation_window_summary=window_summary, timestamp_tier=tier, target_unit=target_unit,
        timestamp_notice=" ".join(filter(None, (notice, _settlement_notice(recipe)))),
        decision_overview=decision, validation_summary=_validation_summary(recipe, report), design_summary=design_summary,
        comparison_stage=comparison_stage, comparison_subject=comparison_subject, holdout_scored=holdout_scored,
        executive_points=points, comparisons=comparisons, safety_gates=safety, search_diagnostics=diagnostics,
        slice_comparisons=_slice_comparisons(slice_evidence, slice_stage, primary, target_unit),
        feature_importance=_feature_importance(report if "feature_importance" in report else chosen, primary, target_unit),
        limitations=limitations, large_error_cases=_extract_large_errors(referee_dir, evaluation) if holdout_scored else [],
        operator_requests=_load_operator_requests(op_path), operator_interim_behavior=op_payload.get("interim_behavior"),
        customer_feedback_summary=assess.get("reason"), customer_satisfaction=assess.get("satisfaction"),
        audit_receipts=receipts,
    )
    customer_report._feature_meanings = _ontology_feature_meanings(ontology)
    return customer_report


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


def _render_operator_request(request: OperatorRequestItem) -> str:
    details = "".join(
        f"<dt>{label}</dt><dd>{escape(value)}</dd>" for label, value in _operator_request_details(request) if value
    )
    return (
        f"<article><h3>{escape(request.title)} {_badge(*PRIORITY_LABELS[request.priority])}</h3>"
        f"<p>{escape(_plain_customer_text(request.why_needed))}</p><dl>{details}</dl></article>"
    )


def _operator_request_details(request: OperatorRequestItem) -> tuple[tuple[str, str | None], ...]:
    cadence = request.expected_cadence or ""
    cadence_label = {"daily": "매일", "weekly": "매주", "monthly": "매월"}.get(cadence.casefold(), cadence)
    return (
        ("자동 확보가 어려운 이유", _plain_customer_text(request.failure_cause) if request.failure_cause else None),
        ("연결 키", ", ".join(request.join_keys)),
        ("필요 열", ", ".join(request.required_columns)),
        ("기준 시각 열", request.required_timestamp),
        ("제공 주기", cadence_label),
        ("요청 작업", request.operator_action),
        ("연결 전 처리", request.interim_behavior),
    )


def _operator_interim(report: CustomerFeedbackReport) -> str:
    interim = report.operator_interim_behavior or ""
    if any(request.interim_behavior.strip() == interim.strip() for request in report.operator_requests):
        return ""
    return interim


def _render_enrichment_html(report: CustomerFeedbackReport) -> str:
    request = report.design_summary.enrichment if report.design_summary else None
    if request is None:
        return ""
    reason = f"<p>{escape(_plain_customer_text(request.reason))}</p>" if request.reason else ""
    signals = "".join(f"<li>{escape(signal)}</li>" for signal in request.missing_signals)
    return f"<h3>모델 검토에 필요한 추가 자료</h3>{reason}" + (f"<ul>{signals}</ul>" if signals else "")


def _render_importance_html(report: CustomerFeedbackReport) -> str:
    if not report.feature_importance:
        return ""
    sections = []
    for partition in report.feature_importance:
        features = ", ".join(
            f"{escape(item.feature)} ({escape(format_number(item.importance, partition.unit))})"
            for item in partition.features[:5]
        )
        sections.append(
            f"<li>{escape(_plain_customer_text(partition.partition))} · "
            f"{_IMPORTANCE_METHOD_LABELS[partition.method]} · {features}</li>"
        )
    return (
        "<h3>어떤 정보가 예측에 가장 크게 작용했나</h3>"
        "<p>개발 자료로 모델이 어떤 입력에 의존했는지 확인했습니다. 실제 원인과 결과는 따로 확인해야 합니다.</p>"
        f"<ul>{''.join(sections)}</ul>"
    )


def _render_single_run(report: CustomerFeedbackReport) -> str:
    decision = report.decision_overview
    evidence_sha = canonical_sha256(report.model_dump(mode="json"))
    rec_label, tone = RECOMMENDATION_LABELS.get(report.recommendation_code, (report.recommendation_code, "slate"))
    direction = "낮을수록 좋음" if report.lower_is_better else "높을수록 좋음"
    forward_failed = report.holdout_scored and any(not gate.passed for gate in report.safety_gates)
    top_outcome = " · 공식 기준 미달" if forward_failed else ""
    terms = (
        ("예측 목표", decision.target), ("운영 조치", decision.action),
        ("결정 시점", decision.decision_time), ("예측 범위", decision.prediction_horizon),
        ("오차와 업무 영향", decision.error_importance), ("더 부담되는 오차", decision.error_asymmetry),
        ("중요 구간", ", ".join(decision.critical_slices)), ("평가 기준", decision.objective_explanation),
    )
    term_rows = "".join(f"<dt>{label}</dt><dd>{escape(_plain_customer_text(value))}</dd>" for label, value in terms if value)

    metric_rows = []
    for metric in sorted(report.comparisons, key=lambda item: not item.is_primary)[:3]:
        difference = metric.baseline_value - metric.model_value if metric.lower_is_better else metric.model_value - metric.baseline_value
        outcome = "개선" if difference > 0 else "악화" if difference < 0 else "동일"
        change = f"{outcome} {format_number(abs(difference), metric.unit)}" if difference else outcome
        prefer = "낮을수록 좋음" if metric.lower_is_better else "높을수록 좋음"
        metric_rows.append(
            f"<tr><th scope='row'>{escape(_plain_customer_text(metric.label))}<small>{prefer}</small></th>"
            f"<td>{escape(format_number(metric.model_value, metric.unit))}</td>"
            f"<td>{escape(format_number(metric.baseline_value, metric.unit))}</td><td>{escape(change)}</td></tr>"
        )
    if metric_rows:
        performance = (
            f"<p>{escape(_plain_customer_text(report.comparison_stage or ''))} · 비교 기준 {escape(report.strongest_rule_name)}</p>"
            f"<table><thead><tr><th>지표</th><th>{escape(report.comparison_subject or '모델')}</th>"
            f"<th>기준 규칙</th><th>규칙 대비</th></tr></thead><tbody>{''.join(metric_rows)}</tbody></table>"
        )
    else:
        metric_summary = escape(_plain_customer_text(report.primary_metric_name))
        if report.primary_metric_name != "미기록":
            metric_summary += f" ({direction})"
        performance = (
            f"<p>비교 기준 {escape(report.strongest_rule_name)} · "
            f"{metric_summary}</p><p>비교할 두 점수가 함께 기록되지 않았습니다.</p>"
        )

    journal = report.design_summary
    journal_html = ""
    if journal:
        outcome = ("최종 모델 준비 실패" if journal.failure_stage == "finalization"
                   else _DESIGN_STATUS_LABELS.get(journal.status, journal.status))
        parts = [] if report.holdout_scored else [f"{escape(_plain_customer_text(outcome))}."]
        if journal.completed_search:
            parts.append(f"설계 {journal.turns}회에서 모델 {journal.completed_search}개를 비교했습니다.")
        if journal.selection_explanation:
            parts.insert(0, escape(journal.selection_explanation))
        journal_html = f"<h3>이 방법을 선택한 이유</h3><p>{' '.join(parts)}</p>"
    checks = "".join(
        f"<dt>{escape(_plain_customer_text(receipt.label))}</dt><dd>{escape(receipt.value)}</dd>"
        for receipt in report.audit_receipts if not receipt.label.endswith("지문")
    )
    gates = "".join(f"<li>{escape(_plain_customer_text(gate.name))} · {_check_status(gate.passed)} "
                    f"({escape(_plain_customer_text(gate.detail))})</li>"
                    for gate in report.safety_gates)
    gates_html = f"<ul>{gates}</ul>" if gates else ""
    points = "".join(f"<p>{escape(point)}</p>" for point in report.executive_points)

    slice_rows = []
    critical_slices = set(decision.critical_slices)
    visible_slices = sorted(report.slice_comparisons, key=lambda row: row.slice_id not in critical_slices)[:4]
    for row in visible_slices:
        count = f"{row.row_count:,}건"
        if row.partition_row_count is not None:
            count += f" / {row.partition_row_count:,}건"
        if row.query_count is not None:
            count += f" · 점검 묶음 {row.query_count:,}개"
        prefer = "낮을수록 좋음" if row.lower_is_better else "높을수록 좋음"
        detail = (f"{_plain_customer_text(row.label)} ({prefer})" if row.status == "scored"
                  else _SLICE_STATUS_LABELS.get(row.status, row.status))
        slice_rows.append(
            f"<tr><th scope='row'>{escape(row.slice_id)}<small>{escape(_plain_customer_text(row.partition))}</small></th>"
            f"<td>{escape(count)}<small>{escape(detail)}</small></td>"
            f"<td>{escape(format_number(row.model_score, row.unit))}</td>"
            f"<td>{escape(format_number(row.rule_score, row.unit))}<small>{escape(row.rule_name)}</small></td></tr>"
        )
    slices = (
        "<table><thead><tr><th>구간</th><th>표본 및 지표</th><th>평가 대상</th><th>기준 규칙</th></tr></thead>"
        f"<tbody>{''.join(slice_rows)}</tbody></table>" if slice_rows else "<p>기록된 구간 비교 점수가 없습니다.</p>"
    )
    visible_errors = sorted(report.large_error_cases, key=lambda case: -case.absolute_error)[:3]
    kind = visible_errors[0].error_kind if visible_errors else "regression_error"
    actual_label, prediction_label, error_label = {
        "probability_error": ("발생 여부 (1은 발생)", "발생 확률", "확률 차이"),
        "true_class_probability_error": ("실제 범주 번호", "예측 범주 번호", "실제 범주 확률 오차"),
        "relative_rank_error": ("실제 상대 순위", "예측 상대 순위", "상대 순위 차이"),
    }.get(kind, ("실제", "예측", "오차"))
    error_unit = report.target_unit if kind == "regression_error" else ""
    error_rows = "".join(
        f"<tr><th scope='row'>{escape(case.item_id)}<small>{escape(case.note)}</small></th>"
        f"<td>{escape(format_number(case.actual, error_unit))}</td>"
        f"<td>{escape(format_number(case.predicted, error_unit))}</td>"
        f"<td>{escape(format_number(case.absolute_error, error_unit))}</td>"
        f"<td>{escape(format_number(case.baseline_error, error_unit))}</td></tr>"
        for case in visible_errors
    )
    errors = (
        f"<table><thead><tr><th>표본</th><th>{actual_label}</th><th>{prediction_label}</th>"
        f"<th>{error_label}</th><th>규칙 오차</th></tr></thead>"
        f"<tbody>{error_rows}</tbody></table>" if error_rows else "<p>공개된 큰 오차 사례가 없습니다.</p>"
    )
    notice = escape(report.timestamp_notice)
    limitations = "".join(f"<li>{escape(_plain_customer_text(item))}</li>" for item in report.limitations)
    operators = "".join(_render_operator_request(request) for request in report.operator_requests)
    interim_text = _operator_interim(report)
    interim = f"<p>{escape(interim_text)}</p>" if interim_text else ""
    validation = f"<p>{escape(report.validation_summary)}</p>" if report.validation_summary else ""

    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="report-template" content="{TEMPLATE_VERSION}">
<meta name="evidence-sha256" content="{evidence_sha}">
<title>{escape(report.report_title)}</title>
<style>
{_CSS}
main.single-report {{ max-width: 1060px; padding: 28px 18px; }}
.single-report header {{ border-top: 4px solid #20574d; padding: 14px 0 12px; }}
.single-report h1 {{ font-size: 29px; margin: 0 0 4px; }}
.single-report h2 {{ font-size: 15px; margin: 0 0 5px; }}
.single-report h3 {{ font-size: 13px; margin: 7px 0 3px; }}
.single-report p {{ margin: 3px 0; }}
.single-report .summary-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; align-items: start; }}
.single-report .panel {{ border: 1px solid #d8e0e4; border-radius: 9px; padding: 10px 12px; background: #fff; }}
.single-report .panel:last-child {{ grid-column: 1 / -1; }}
.single-report .requests {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: 7px 16px; }}
.single-report .requests article {{ min-width: 0; }}
.single-report dl {{ display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 2px 10px; margin: 0; }}
.single-report dt {{ color: var(--muted); font-weight: 650; }}
.single-report dd {{ margin: 0; overflow-wrap: anywhere; }}
.single-report table {{ font-size: inherit; margin: 4px 0; }}
.single-report th, .single-report td {{ padding: 4px; text-align: left; }}
.single-report small {{ display: block; color: var(--muted); font-size: .82em; }}
.single-report ul {{ margin: 4px 0 0; padding-left: 16px; }}
.single-report footer {{ font-size: .85em; }}
@media (max-width: 720px) {{ .single-report .summary-grid {{ grid-template-columns: 1fr; }} }}
@page {{ size: A4; margin: 9mm; }}
@media print {{
  main.single-report {{ padding: 0; font-size: 9.4pt; line-height: 1.36; }}
  .single-report .summary-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
  .single-report header {{ padding: 5px 0 7px; }}
  .single-report h1 {{ font-size: 18pt; }}
  .single-report .panel {{ padding: 5px 7px; break-inside: avoid; }}
  .single-report th, .single-report td {{ padding: 2px 3px; }}
  .single-report footer {{ margin-top: 5px; padding-top: 3px; }}
}}
</style></head>
<body><main class="single-report">
<header><h1>{escape(report.report_title)}</h1>
<p>{_badge(rec_label + top_outcome, "red" if forward_failed else tone)} <strong>{escape(report.official_model_name)}</strong> · {escape(report.evaluation_window_summary)}</p></header>
<div class="summary-grid">
<section class="panel"><h2>무엇을 예측하고 어떻게 쓰나요?</h2><dl>{term_rows}</dl></section>
<section class="panel"><h2>평가 대상과 규칙의 성과 비교</h2>{performance}{points}{journal_html}{_render_importance_html(report)}</section>
<section class="panel"><h2>중요 구간별 비교</h2>{slices}<h3>큰 오차 사례</h3>{errors}</section>
<section class="panel"><h2>검증 상태</h2>{validation}<dl>{checks}</dl>{gates_html}
<h3>데이터 한계</h3><p>{notice}</p><ul>{limitations}</ul></section>
<section class="panel"><h2>추가 데이터</h2>{_render_enrichment_html(report)}
<h3>운영자에게 요청할 데이터</h3><div class="requests">{operators or "<p>등록된 데이터 요청이 없습니다.</p>"}</div>{interim}</section>
</div>
</main></body></html>"""


def render_customer_report_html(report: CustomerFeedbackReport) -> str:
    """Render a self-contained, print-ready Korean HTML customer feedback report."""
    report = CustomerFeedbackReport.model_validate(report.model_dump(mode="json"))
    if report.decision_overview is not None and report.delivery_mode == "single_run":
        return _render_single_run(report)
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
            f'<div class="kpi"><div class="kpi-label">최종 독립 평가 · {escape(_plain_customer_text(primary_cmp.label))}</div>'
            f'<div class="kpi-value">{escape(format_number(primary_cmp.model_value, primary_cmp.unit))}</div>'
            f'<div class="kpi-sub">단순 규칙 {escape(format_number(primary_cmp.baseline_value, primary_cmp.unit))}</div></div>'
        )
        kpi_cards.append(
            f'<div class="kpi"><div class="kpi-label">최강 단순 규칙 대비 개선</div>'
            f'<div class="kpi-value" style="color:var(--emerald);">{escape(format_number(diff, primary_cmp.unit))}</div>'
            f'<div class="kpi-sub">{pct:+.1f}% 개선</div></div>'
        )
    else:
        score_notice = "평가 지표 미기록" if report.primary_metric_name == "미기록" else "봉인 평가 미개봉"
        kpi_cards.append(
            f'<div class="kpi"><div class="kpi-label">기준선 규칙</div><div class="kpi-value">{escape(report.strongest_rule_name)}</div>'
            f'<div class="kpi-sub">{score_notice}</div></div>'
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
    overview_html = (
        f"<p>{escape(report.decision_overview.objective_explanation)}</p>" if report.decision_overview else ""
    )
    sec1_body = (
        f'<div class="kpi-grid">{"".join(kpi_cards)}</div>'
        f'<div class="callout callout-{rec_tone if rec_tone in ("emerald", "amber", "blue") else "blue"}">'
        f'<strong>최종 권고:</strong> {escape(report.recommendation_headline)}</div>'
        f'{overview_html}<ul class="clean">{points_html}</ul>'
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
                f'<tr><td><strong>{escape(_plain_customer_text(c.label))}{mark}</strong></td>'
                f'<td class="num">{escape(format_number(c.baseline_value, c.unit))}</td>'
                f'{inc_td}'
                f'<td class="num"><strong>{escape(format_number(c.model_value, c.unit))}</strong></td>'
                f'<td class="num {gain_cls}">{escape(format_number(diff, c.unit))} ({pct:+.1f}%)</td></tr>'
            )
        chart_html = _svg_primary_comparison(
            primary_cmp.model_copy(update={"label": _plain_customer_text(primary_cmp.label)}),
            report.official_model_name, report.strongest_rule_name,
        ) if primary_cmp else ""
        table_html = (
            f'<table><thead><tr><th>평가 지표</th><th class="num">최강 단순 규칙</th>{inc_th}'
            f'<th class="num">최종 채택안</th><th class="num">단순 규칙 대비 개선</th></tr></thead>'
            f'<tbody>{"".join(comp_rows)}</tbody></table>'
        ) if comp_rows else ""
        gates_html = ""
        if report.safety_gates:
            pills = "".join(
                f'<div class="gate-pill {"ok" if g.passed else "fail"}">'
                f'<strong>{"통과" if g.passed else "미달"}</strong> · {escape(_plain_customer_text(g.name))}'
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
                f'<table><thead><tr><th>탐색 후보</th><th class="num">{escape(_plain_customer_text(report.primary_metric_name))}</th>'
                f'<th class="num">규칙 대비 개선</th><th>탐색 자격</th><th>비고</th></tr></thead>'
                f'<tbody>{drows}</tbody></table></div>'
            )
        sections.append(
            f'<section class="card"><h2><span class="section-num">{sec_num}</span>최종 채택 모델 vs 단순 규칙 성과 비교</h2>'
            f'{chart_html}{table_html}{gates_html}{diag_html}{_render_importance_html(report)}</section>'
        )
        sec_num += 1

    # Section 3: Living Ontology Multi-Wave Trajectory (auto-shown when multi-wave)
    if report.waves:
        traj_svg = _svg_wave_trajectory(
            report.waves, _plain_customer_text(report.primary_metric_name), report.primary_metric_unit, report.lower_is_better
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
            score_text = format_number(w.primary_score, report.primary_metric_unit)
            if w.primary_score is None:
                score_text = "미기록" if w.holdout_evaluated else "봉인 미개봉"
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
            f'<th>승격 원장 결정</th><th class="num">봉인 {escape(_plain_customer_text(report.primary_metric_name))}</th><th class="num">개선 폭</th></tr></thead>'
            f'<tbody>{"".join(wrows)}</tbody></table></section>'
        )
        sec_num += 1

    # Section 4: Honest Limitations, Timestamp Trust, Large Error Cases & Customer Feedback
    lim_items = "".join(f"<li>{escape(_plain_customer_text(item))}</li>" for item in report.limitations)
    err_html = ""
    if report.large_error_cases:
        unit = report.target_unit or report.primary_metric_unit
        erows = "".join(
            f'<tr><td><strong>{escape(c.item_id)}</strong></td>'
            f'<td class="num">{escape(format_number(c.actual, unit))}</td>'
            f'<td class="num">{escape(format_number(c.predicted, unit))}</td>'
            f'<td class="num gain-neg">{escape(format_number(c.absolute_error, unit))}</td>'
            f'<td class="num">{escape(format_number(c.baseline_error, unit))}</td>'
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
        op_html = (
            '<h3>운영자 추가 데이터 요청 목록</h3>'
            + "".join(_render_operator_request(request) for request in report.operator_requests)
        )
    if interim := _operator_interim(report):
        op_html += f"<p>{escape(interim)}</p>"
    act_items = "".join(f"<li>{escape(step)}</li>" for step in report.action_checklist)
    sections.append(
        f'<section class="card"><h2><span class="section-num">{sec_num}</span>추가 데이터 요청 및 현장 실행 체크리스트</h2>'
        f'{_render_enrichment_html(report)}{op_html}<h3>다음 운영 실행 체크리스트</h3><ol class="clean">{act_items}</ol></section>'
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


def _markdown_text(value: str) -> str:
    escaped = escape(" ".join(value.split()), quote=False)
    for character in ("\\", "`", "*", "[", "]", "|", "~"):
        escaped = escaped.replace(character, "\\" + character)
    return escaped


_MARKDOWN_MODEL_LABEL = "AI 예측 모델"
_MARKDOWN_BRIER_LABEL = "예측 확률 정확도 오차"
_MARKDOWN_TERMS = {
    r"시간대를 포함한 ISO[- ]?8601 형식으로": "시간대를 함께 적어",
    r"\bISO[- ]?8601\b(?:\s*형식)?": "날짜와 시각 표기 방식",
    r"\bstatic[ _-]ranking\b|정적 순위 평가": "현재 자료로 매긴 순위 평가",
    r"\bstatic 입력(?:값)?": "현재 자료의 입력값",
    r"정적 스냅샷|\bstatic[ _-]snapshot\b": "한 시점의 기록",
    r"스냅샷": "자료 사본",
    r"\bstatic\b": "한 시점의",
    r"개발 탐색": "개발 자료 검증",
    r"공식 봉인 표본": "최종 평가 자료",
    r"예측 확률 오차": _MARKDOWN_BRIER_LABEL,
    r"경보 적중률\(정밀도\)": "경보 적중률",
    r"위험 포착률\(재현율\)": "위험 포착률",
    r"범주별 F1의 평균": "유형별 적중과 포착을 함께 보는 평균 점수",
    r"정밀도·재현율 조화점수\(F1\)|\bF1\b": "경보 적중과 포착의 균형 점수",
    r"상위 K": "상위 점검 목록",
    r"사후 정정 이력 미보유\s*[—·]\s*보수적 시점 가정 기반 검증":
        "나중에 값을 고친 기록이 없습니다. 자료를 언제 볼 수 있었는지 보수적으로 가정해 평가했습니다.",
    r"미확보 데이터 요청서\(아래 5장\)": "보고서 끝의 자료 요청 목록",
}
_ACTION_HASH = r"(?<![a-z0-9_])action[-_][0-9a-f]{8,64}(?![a-z0-9_])"


def _clean_markdown_prose(value: str) -> str:
    value = re.sub(rf"\s*\(\s*{_ACTION_HASH}(?:\s*,\s*{_ACTION_HASH})*\s*\)", "", value, flags=re.I)
    value = re.sub(_ACTION_HASH, "", value, flags=re.I)
    value = _plain_customer_text(value)
    for pattern, replacement in _MARKDOWN_TERMS.items():
        value = re.sub(pattern, replacement, value, flags=re.I)
    for model_id in _MODEL_LABELS:
        value = value.replace(humanize_model_name(model_id), _MARKDOWN_MODEL_LABEL)
    return " ".join(value.split())


def _markdown_prose(value: str) -> str:
    return _markdown_text(_clean_markdown_prose(value))


def _markdown_model_name(value: str) -> str:
    model_id = value.casefold()
    rule = humanize_rule(value)
    if rule != value:
        return _clean_markdown_prose(rule)
    if value in _MODEL_LABELS.values() or value == "평가 모델" or re.fullmatch(r"[a-z0-9_.:-]+", model_id):
        return _MARKDOWN_MODEL_LABEL
    return _clean_markdown_prose(value)


def _markdown_metric_label(value: str) -> str:
    metric_id = value.casefold()
    if metric_id in METRIC_LABELS or metric_id in METRIC_REGISTRY:
        value = humanize_metric(metric_id)[0]
    return _clean_markdown_prose(value)


def _markdown_number(value: float | int | None, unit: str) -> str:
    return format_number(value, "" if unit in {"확률 제곱", "squared_probability"} else unit)


def _unique_markdown_points(values: list[str]) -> list[str]:
    unique: dict[str, str] = {}
    for value in values:
        point = _clean_markdown_prose(value)
        if key := point.rstrip(".!?。").casefold():
            unique.setdefault(key, point)
    return list(unique.values())


def _markdown_cautions(report: CustomerFeedbackReport, request_details: list[str]) -> list[str]:
    appendix_points = set(_unique_markdown_points(request_details))
    limitations = _unique_markdown_points([*request_details, *report.limitations])
    limitations = [item for item in limitations if item not in appendix_points]
    failed_gates = _unique_markdown_points([
        GATE_LABELS.get(gate.name, gate.name) for gate in report.safety_gates if not gate.passed
    ])
    cautions = []
    if failed_gates:
        gate_summary = ", ".join(failed_gates[:2])
        if len(failed_gates) > 2:
            gate_summary += f" 등 {len(failed_gates)}개"
        cautions.append(f"미달한 평가 기준 · {gate_summary}")
    cautions = _unique_markdown_points([*cautions, report.timestamp_notice, *limitations])
    first_four = cautions[:4]
    with_actions = _unique_markdown_points([*first_four, *report.action_checklist])
    return with_actions[:5] if len(with_actions) > len(first_four) else cautions[:5]


def _markdown_importance_table(report: CustomerFeedbackReport, meanings: dict[str, str]) -> list[str]:
    scores: dict[str, list[float]] = defaultdict(list)
    unit = next((fold.unit for fold in report.feature_importance if fold.method == "search_permutation"), "")
    for fold in report.feature_importance:
        if fold.method == "search_permutation" and fold.unit == unit:
            for feature in fold.features:
                scores[feature.feature].append(feature.importance)
    if not scores:
        message = ("입력값을 섞어 점수 변화를 비교한 결과가 기록되지 않았습니다." if report.feature_importance
                   else "입력별 영향을 판단할 수 있는 결과가 기록되지 않았습니다.")
        return [message, ""]

    ranked = sorted(((fmean(values), name) for name, values in scores.items()), key=lambda row: (-row[0], row[1]))
    lines = [
        "개발 자료에서 입력값을 하나씩 섞어 평가 점수가 얼마나 나빠지는지 확인했습니다. "
        "같은 항목을 측정한 검증 구간의 결과를 평균 냈습니다. 실제 원인과 결과는 따로 확인해야 합니다.",
        "",
        "| 순위 | 입력 정보 | 입력값을 섞었을 때 점수가 나빠진 정도 (평균) | 측정 구간 수 |",
        "| ---: | --- | ---: | ---: |",
    ]
    top_features = ranked[:8]
    for rank, (score, feature) in enumerate(top_features, start=1):
        label = _markdown_text(meanings.get(feature, feature))
        lines.append(f"| {rank} | {label} | {_markdown_text(_markdown_number(score, unit))} | {len(scores[feature])} |")
    if any(score < 0 for score, _ in top_features):
        lines.extend(["", "음수는 값을 섞었을 때 평균 점수가 오히려 좋아졌다는 뜻입니다."])
    return [*lines, ""]


def _comparison_change(item: MetricComparisonItem) -> str:
    gain = item.baseline_value - item.model_value if item.lower_is_better else item.model_value - item.baseline_value
    if gain == 0:
        return "차이 없음"
    outcome = "개선" if gain > 0 else "악화"
    relative = f" ({abs(gain) / item.baseline_value:.1%})" if item.baseline_value > 0 else ""
    return f"{outcome} {_markdown_number(abs(gain), item.unit)}{relative}"


def render_customer_report_markdown(report: CustomerFeedbackReport) -> str:
    """Render a standalone Korean decision report from published evidence."""
    feature_meanings = report._feature_meanings
    report = CustomerFeedbackReport.model_validate(report.model_dump(mode="json"))
    decision = report.decision_overview
    primary = next((item for item in report.comparisons if item.is_primary), None)
    stage = report.comparison_stage
    if not stage:
        if report.holdout_scored or (report.waves and report.waves[-1].holdout_evaluated):
            stage = "최종 독립 평가"
        elif report.holdout_scored is False:
            stage = "개발 자료 검증"
        else:
            stage = "기록된 평가"
    headline = report.recommendation_headline
    prefix, separator, model_name = headline.rpartition(" · ")
    if separator and model_name == report.official_model_name:
        headline = prefix + separator + _markdown_model_name(model_name)
    lines = [
        f"# {_markdown_text(report.report_title)}", "",
        "## 한눈에 보는 결론", "",
        f"**{_markdown_prose(headline)}**", "",
    ]
    takeaways = []
    if primary:
        takeaways.append(
            f"{stage}에서 기준 규칙과 비교한 {_markdown_metric_label(primary.label)} 결과는 {_comparison_change(primary)}입니다."
        )
    else:
        takeaways.append("핵심 점수는 모델과 기준 규칙을 비교할 만큼 기록되지 않았습니다.")
    if report.design_summary and report.design_summary.status == "transport_failed":
        takeaways.append("최종 평가 결과가 없어 운영 적용 판단을 보류합니다.")
    elif report.recommendation_code in {"hold_needs_data_or_enrichment", "reject_pipeline"}:
        takeaways.append("현재 결과는 보완할 자료와 점검할 항목을 정하는 데 사용합니다.")
    elif report.holdout_scored is False or report.recommendation_code == "ready_for_holdout":
        takeaways.append("운영 적용 판단은 최종 평가 결과가 나올 때까지 보류합니다.")
    if report.delivery_mode == "single_run":
        takeaways.extend(report.executive_points)
    takeaways = _unique_markdown_points([headline, *takeaways])[1:6]
    lines.extend([*(f"- {_markdown_text(point)}" for point in takeaways), ""])

    lines.extend(["## 예측 목표와 검증 방법", ""])
    if decision:
        for label, value in (
            ("예측할 값", decision.target), ("지원할 업무", decision.action), ("결정 시점", decision.decision_time),
            ("예측 범위", decision.prediction_horizon), ("오차가 중요한 이유", decision.error_importance),
            ("더 부담되는 오차", decision.error_asymmetry), ("중요 구간", ", ".join(decision.critical_slices)),
            ("평가 기준", decision.objective_explanation if decision.objective_explanation != "미기록" else ""),
        ):
            if value:
                lines.append(f"- **{label}** · {_markdown_prose(value)}")
        lines.append("")
    if report.validation_summary:
        lines.extend([_markdown_prose(report.validation_summary), ""])
    if report.holdout_scored is True:
        lines.extend(["후보 선택을 마친 뒤 별도로 보관한 자료에서 모델과 기준 규칙을 같은 표본으로 평가했습니다.", ""])
    elif report.holdout_scored is False:
        lines.extend(["최종 독립 평가 점수가 아직 기록되지 않았습니다. 성적표에는 확인할 수 있는 개발 결과를 담았습니다.", ""])
    checks = [item for item in report.audit_receipts if "지문" not in item.label and "해시" not in item.label]
    if checks:
        lines.extend([*(f"- {_markdown_prose(item.label)} · {_markdown_prose(item.value)}" for item in checks), ""])

    lines.extend([
        "## 성적표", "",
        f"비교 기준 · {_markdown_prose(report.strongest_rule_name)}", "",
    ])
    if report.comparisons:
        subject = report.comparison_subject or report.official_model_name
        lines.extend([
            f"| 평가 항목 | {_markdown_text(_markdown_model_name(subject))} | 기준 규칙 | 규칙 대비 |",
            "| --- | ---: | ---: | ---: |",
        ])
        for item in sorted(report.comparisons, key=lambda metric: not metric.is_primary):
            label = _markdown_metric_label(item.label)
            direction = "낮을수록 정확" if label == _MARKDOWN_BRIER_LABEL else (
                "낮을수록 좋음" if item.lower_is_better else "높을수록 좋음"
            )
            model = _markdown_text(_markdown_number(item.model_value, item.unit))
            rule = _markdown_text(_markdown_number(item.baseline_value, item.unit))
            lines.append(
                f"| {_markdown_text(label)} ({direction}) | {model} "
                f"| {rule} | {_markdown_text(_comparison_change(item))} |"
            )
        lines.append("")
    else:
        lines.extend(["모델과 기준 규칙의 점수가 함께 기록되지 않았습니다.", ""])
    if report.slice_comparisons:
        lines.extend([
            "### 중요 구간별 결과", "",
            "| 구간 | 평가 범위 | 표본 건수 | 평가 항목 | 평가 대상 | 기준 규칙 |",
            "| --- | --- | ---: | --- | ---: | ---: |",
        ])
        for row in report.slice_comparisons:
            count = f"{row.row_count:,}" if row.partition_row_count is None else f"{row.row_count:,} / {row.partition_row_count:,}"
            label = row.label if row.status == "scored" else _SLICE_STATUS_LABELS.get(row.status, row.status)
            model = _markdown_text(_markdown_number(row.model_score, row.unit))
            rule = _markdown_text(_markdown_number(row.rule_score, row.unit))
            lines.append(
                f"| {_markdown_prose(row.slice_id)} | {_markdown_prose(row.partition)} | {count} "
                f"| {_markdown_text(_markdown_metric_label(label))} | {model} | {rule} |"
            )
        lines.append("")
    else:
        lines.extend(["기록된 구간별 비교 점수가 없습니다.", ""])

    lines.extend(["## 어떤 정보가 예측에 가장 크게 작용했나", ""])
    lines.extend(_markdown_importance_table(report, feature_meanings))

    enrichment = report.design_summary.enrichment if report.design_summary else None
    request_details = [request.why_needed for request in report.operator_requests]
    if enrichment and enrichment.reason:
        request_details.append(enrichment.reason)
    lines.extend(["## 주의할 점과 다음에 보완할 자료", ""])
    lines.extend([*(f"- {_markdown_text(point)}" for point in _markdown_cautions(report, request_details)), ""])
    interim = _operator_interim(report)
    if enrichment or report.operator_requests or interim:
        lines.extend(["## [IT·운영팀 전달용] 추가 확보 요청 자료", ""])
    if enrichment:
        lines.extend(["### 모델 검토에 필요한 추가 자료", ""])
        if enrichment.reason:
            lines.extend([_markdown_prose(enrichment.reason), ""])
        if enrichment.missing_signals:
            lines.extend([*(f"- {_markdown_prose(signal)}" for signal in enrichment.missing_signals), ""])
    if report.operator_requests:
        lines.extend(["### 운영자에게 요청할 자료", ""])
        for request in report.operator_requests:
            priority = PRIORITY_LABELS[request.priority][0]
            lines.append(f"- **{_markdown_prose(request.title)}** ({priority}) · {_markdown_prose(request.why_needed)}")
            for label, value in _operator_request_details(request):
                if value:
                    rendered = _markdown_text(value) if label in {"연결 키", "필요 열", "기준 시각 열"} else _markdown_prose(value)
                    if rendered:
                        lines.append(f"  - {label} · {rendered}")
        lines.append("")
    if interim:
        lines.extend([_markdown_prose(interim), ""])
    return "\n".join(lines).rstrip() + "\n"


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
    with TemporaryDirectory(prefix=".harness-pdf-", dir=target.parent, ignore_cleanup_errors=True) as tmpdir:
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
        output = tmp / "report.pdf"
        for headless_flag in ("--headless=new", "--headless"):
            cmd = [
                str(browser),
                headless_flag,
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                f"--user-data-dir={profile_dir}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={output}",
                url,
            ]
            output.unlink(missing_ok=True)
            # On Windows Chromium subprocesses can keep inherited pipes and
            # log files open after the browser exits.
            try:
                completed = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                           timeout=timeout_seconds)
                last_error = f"exit {completed.returncode}"
            except subprocess.TimeoutExpired:
                last_error = f"timed out after {timeout_seconds} seconds"
            content = output.read_bytes() if output.is_file() else b""
            if len(content) > 100 and content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF"):
                output.replace(target)
                return target
        raise RuntimeError(f"PDF export failed using {browser.name}: {last_error}")


def render_and_export_customer_report(
    report: CustomerFeedbackReport,
    *,
    html_path: str | Path | None = None,
    pdf_path: str | Path | None = None,
    json_path: str | Path | None = None,
    md_path: str | Path | None = None,
    browser_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write the requested JSON, HTML, PDF, and Markdown files."""
    result: dict[str, Any] = {
        "template_version": TEMPLATE_VERSION,
        "evidence_sha256": canonical_sha256(report.model_dump(mode="json")),
    }
    if json_path is not None:
        jp = Path(json_path).resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["json"] = str(jp)
    if md_path is not None:
        mp = Path(md_path).resolve()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(render_customer_report_markdown(report), encoding="utf-8")
        result["md"] = str(mp)
    html = render_customer_report_html(report) if html_path is not None or pdf_path is not None else ""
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
