"""Domain-agnostic customer report, with HTML, Markdown, and PDF exports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from html import escape
import json
from io import BytesIO
from math import isclose, isfinite
import os
from pathlib import Path
import re
import shutil
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pandas as pd
from pydantic import Field, model_serializer

from harness.contracts.common import Contract, Text, canonical_sha256
from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab.components.objectives import METRIC_REGISTRY, PRIMARY_METRIC
from harness.model_lab.declarative_limits import MAX_FEATURES, MAX_ROWS
from ._narrative import ReportNarrative

TEMPLATE_VERSION = "customer-feedback.v1"

RECOMMENDATION_LABELS: dict[str, tuple[str, str]] = {
    "rule_first": ("상담에서 정한 규칙 우선 검토 · 성능 평가 전", "blue"),
    "blocked_needs_data": ("자료 부족으로 예측 보류", "amber"),
    "evaluation_criteria_unresolved": ("합의한 평가 조건을 적용하지 못해 예측 보류", "amber"),
    "transport_failed": ("모델 설계 요청 실패", "amber"),
    "no_qualified_candidate": ("검증 기준을 통과한 후보가 없어 적용 보류", "amber"),
    "confirmation_failed": ("독립 검증을 통과하지 못해 적용 보류", "amber"),
    "confirmation_interrupted": ("독립 검증이 중단돼 적용 보류", "amber"),
    "failed": ("모델 설계 실행 실패", "amber"),
    "deploy_ml": ("AI 모델 시범 사용 권고", "emerald"),
    "deploy_rule": ("단순 규칙 시범 사용 권고", "blue"),
    "holdout_deferred": ("최종 독립 평가 하지 않음", "slate"),
    "pending_operations": ("독립 평가 통과 · 업무 적용 전 확인 필요", "amber"),
    "ready_for_holdout": ("공식 평가 대기", "blue"),
    "search_only": ("개발 자료 비교 완료", "blue"),
    "promote_challenger": ("신규 AI 모델 승격", "emerald"),
    "retain_champion": ("기존 AI 모델 유지", "blue"),
    "fallback_to_rule": ("단순 규칙 유지 권고", "amber"),
    "use_simple_rule": ("단순 규칙 적용 권고", "amber"),
    "hold_needs_data_or_enrichment": ("자료와 검증 조건을 보완할 때까지 적용 보류", "amber"),
    "research_budget_exhausted": ("연구 예산 한도에 도달해 적용 보류", "amber"),
    "reject_pipeline": ("적용 보류 (검증 미충족)", "red"),
}

TIER_LABELS: dict[str, str] = {
    "tier_1_observed_available_at": "기록된 자료 제공 시각을 기준으로 판단 시점에 쓸 수 있던 정보를 구분했습니다.",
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
    "accuracy": ("전체 정답률", False),
    "macro_f1": ("범주별 F1의 평균", False),
    "balanced_accuracy": ("범주별 포착률의 평균", False),
    "asymmetric_cost": ("과소·과대 예측 가중 비용", True),
    "pinball": ("분위수 예측 오차", True),
}
_COST_METRICS = ("avg_decision_cost", "asymmetric_cost")
_NUMERIC_SCORES = {"asymmetric_cost", "rmse", "rmsle", "pinball"}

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
    "constant_mean": "전체 평균 기준 규칙",
    "constant_median": "전체 중앙값 기준 규칙",
    "joint_mean": "지정한 항목의 조합별 과거 평균",
    "joint_median": "지정한 항목의 조합별 과거 중앙값",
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


def humanize_rule(rule_name: str | None, meanings: dict[str, str] | None = None, *,
                  temporal_rules: dict | None = None) -> str:
    if not rule_name:
        return "규칙 이름 미기록"
    if rule_name in _RULE_PREFIX_LABELS:
        return _RULE_PREFIX_LABELS[rule_name]
    _, _, column = rule_name.partition(":")
    col = (meanings or {}).get(column, column)
    if rule_name.startswith("feature:"):
        return f"‘{col}’ 값을 그대로 쓰는 방식"
    if rule_name.startswith("category_prior:"):
        return f"구분({col})별 과거 비율 규칙"
    if rule_name.startswith("category_mean:"):
        return f"구분({col})별 평균 규칙"
    if rule_name.startswith("category_median:"):
        return f"구분({col})별 중앙값 규칙"
    if rule_name.startswith("temporal:"):
        # The registered definition, not the model's arbitrary ID, sets the interval.
        rule = (temporal_rules or {}).get(column) or {}
        count = rule.get("periods")
        if type(count) is int and count > 0:
            label = {
                "lag": f"{count}일 전 실적",
                "month_lag": f"{count}개월 전 실적",
                "trailing_mean": f"최근 {count}회 평균",
                "same_weekday_mean": f"같은 요일 최근 {count}회 평균",
            }.get(rule.get("operation"))
            if label:
                return f"{label} 규칙"
        return "과거 실적 비교 규칙"
    return rule_name


def humanize_model_name(model_id: str | None) -> str:
    if not model_id:
        return "미채택 (단순 규칙 적용)"
    if model_id in _MODEL_LABELS:
        return f"{_MODEL_LABELS[model_id]} ({model_id})"
    return model_id


_COUNT_UNITS = {"초", "분", "시간", "일", "주", "개월", "년", "명", "건", "개", "대", "원", "만원", "회"}


_SI_SYMBOL = re.compile(r"[qryzafpnµμmcdhkMGTPEZYRQ]?(?:mol|cd|Pa|Hz|W|J|N|V|A|K|m|g|s|L|F|Ω|T|C|Wb|H|Bq|Gy|Sv|kat)|°C")


def _target_label_unit(target: str) -> str:
    # Only an explicit unit suffix on the agreed target, never a time horizon or column name.
    match = re.search(r"\(([^()]+)\)\s*$", target)
    return match[1] if match and (match[1] in _COUNT_UNITS or _SI_SYMBOL.fullmatch(match[1])) else ""


def format_number(value: float | int | None, unit: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "예" if value else "아니요"
    num = float(value)
    abs_val = abs(num)
    if unit in _COUNT_UNITS and abs_val >= 1:
        formatted = f"{num:,.2f}"
    elif abs_val >= 1000:
        formatted = f"{num:,.1f}" if abs_val % 1 >= 0.05 else f"{num:,.0f}"
    elif abs_val >= 10:
        formatted = f"{num:,.2f}"
    elif abs_val >= 1:
        formatted = f"{num:,.3f}"
    else:
        formatted = f"{num:,.4f}"
    if unit in _COUNT_UNITS:
        return formatted + unit
    return f"{formatted} {unit}".strip() if unit and unit != "실제값 단위" else formatted


class MetricComparisonItem(Contract):
    label: Text
    model_value: float
    baseline_value: float
    incumbent_value: float | None = None
    unit: str = ""
    lower_is_better: bool = True
    is_primary: bool = False


class AgreedRuleMeasurement(Contract):
    rule_id: Text
    label: Text
    phase: Literal["search", "holdout"]
    metric_id: Text
    score: float
    unit: str = ""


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


class BinaryOutcome(Contract):
    """Counts for the final decision, independent of the comparison rule."""
    found: int = Field(ge=0)
    missed: int = Field(ge=0)
    false_alarms: int = Field(ge=0)


class DecisionOverview(Contract):
    target: str = ""
    action: str = ""
    decision_time: str = ""
    prediction_horizon: str = ""
    error_importance: str = ""
    error_asymmetry: str = ""
    input_examples: list[str] = Field(default_factory=list)
    capacity: int | None = None
    development_count: int | None = None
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


class AlternativeComparison(Contract):
    target: Text
    status: Text
    metric: Literal["mae", "rmse"] | None = None
    score: float | None = None
    baseline: float | None = None
    rule: Text | None = Field(default=None, exclude_if=lambda value: value is None)
    other_baselines: dict[str, float] = Field(default_factory=dict, exclude_if=lambda values: not values)

    def note(self):
        if self.status == "search_only" and self.metric and self.score is not None and self.baseline is not None:
            measure = "평균 절대오차" if self.metric == "mae" else "제곱평균제곱근 오차"
            reference = _reference(self.rule) if self.rule else "기준"
            comparisons = [f"{reference} {self.baseline:,.4g}"]
            comparisons.extend(f"{_reference(name)} {value:,.4g}" for name, value in self.other_baselines.items())
            return (f"개발 자료의 {measure}는 {', '.join(comparisons)}, 새 예측 {self.score:,.4g}입니다. "
                    "독립 평가 전이므로 업무에 적용하지 마세요.")
        if self.status in {"budget", "runtime_exhausted", "token_budget_exhausted"}:
            return "남은 연구 예산으로 검증을 끝내지 못했습니다. 추가 연구 전까지 기존 절차를 유지하세요."
        if self.status == "unavailable":
            return "별도 연구를 완료하지 못했습니다. 실행 기록을 확인하고 다시 검증하기 전까지 사용하지 마세요."
        if self.status == "unsupported":
            return "현재 조건으로 별도 비교가 어렵습니다. 같은 시점과 단위에서 확인할 수 있는 수치 결과가 필요합니다."
        if self.status == "insufficient":
            return "결과 기록, 검증 표본 수 또는 입력의 사용 시점을 확인한 뒤 다시 비교하세요."
        return "검증을 통과한 결과가 없어 적용을 보류합니다. 기존 절차를 유지하세요."


class DeclarativeDevMeasurement(Contract):
    experiment_id: Text
    feature_count: int = Field(default=0, ge=0, le=MAX_FEATURES)
    parameters: dict[str, float] = Field(default_factory=dict)
    measurement_kind: Literal["model", "baseline"] = "model"
    estimator_id: Literal["linear_regularized", "hist_gbdt"] | None = None
    training_objective: Literal["mse", "mae", "logloss"] | None = Field(default=None, exclude_if=lambda value: value is None)
    rule_id: Literal["majority_class", "class_prior", "constant_mean", "constant_median"] | None = None
    metric_id: Text
    minimize: bool
    fold_count: int = Field(ge=2, le=5)
    search_rows: int = Field(ge=1, le=MAX_ROWS)
    mean_score: float
    worst_score: float


class CustomerFeedbackReport(Contract):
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
    evaluation_count: int | None = None
    primary_slice_id: Text | None = None
    binary_outcome: BinaryOutcome | None = None
    timestamp_tier: Text = "tier_2_csv_conservative_lag"
    timestamp_notice: Text
    target_unit: str = ""
    consultation_summary: dict[str, Text] = Field(default_factory=dict)
    prediction_command: Text | None = None
    prediction_template: Text | None = None
    prediction_guidance: Text | None = None
    decision_overview: DecisionOverview | None = None
    study_decision: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    validation_summary: str | None = None
    design_summary: DesignJournalSummary | None = None
    comparison_stage: str | None = None
    comparison_subject: str | None = None
    holdout_scored: bool | None = None
    slice_comparisons: list[SliceComparisonItem] = Field(default_factory=list)
    feature_importance: list[FeatureImportancePartition] = Field(default_factory=list)
    executive_points: list[Text] = Field(default_factory=list)
    comparisons: list[MetricComparisonItem] = Field(default_factory=list)
    agreed_rule_measurement: AgreedRuleMeasurement | None = Field(default=None, exclude_if=lambda value: value is None)
    additional_references: list[MetricComparisonItem] = Field(default_factory=list, exclude_if=lambda values: not values)
    references_development_only: bool = Field(default=False, exclude_if=lambda value: not value)
    alternative_results: list[AlternativeComparison] = Field(default_factory=list, exclude_if=lambda values: not values)
    safety_gates: list[SafetyGateItem] = Field(default_factory=list)
    search_diagnostics: list[SearchDiagnosticItem] = Field(default_factory=list)
    declarative_dev_measurements: list[DeclarativeDevMeasurement] = Field(default_factory=list, exclude_if=lambda values: not values)
    declarative_dev_advice: str | None = Field(default=None, max_length=500, exclude_if=lambda value: value is None)
    declarative_dev_recommended: str | None = Field(default=None, exclude_if=lambda value: value is None)
    waves: list[WaveSummaryItem] = Field(default_factory=list)
    limitations: list[Text] = Field(default_factory=list)
    deployment_conditions: list[Text] = Field(default_factory=list)
    large_error_cases: list[LargeErrorCase] = Field(default_factory=list)
    operator_requests: list[OperatorRequestItem] = Field(default_factory=list)
    operator_interim_behavior: str | None = None
    action_checklist: list[Text] = Field(default_factory=list)
    customer_feedback_summary: str | None = None
    customer_satisfaction: str | None = None
    narrative: ReportNarrative | None = None
    audit_receipts: list[AuditReceiptItem] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def serialize_report(self, handler):
        document = handler(self)
        if self.primary_slice_id is None:
            document.pop("primary_slice_id", None)
        if self.narrative is None:
            document.pop("narrative", None)
        if self.prediction_guidance is None:
            document.pop("prediction_guidance", None)
        if not self.deployment_conditions:
            document.pop("deployment_conditions", None)
        return document


def _consultation_summary(handoff: dict, terms: dict) -> dict[str, str]:
    reason = {
        "added_value": "업무에 더 도움이 되도록 상담에서 예측 범위를 조정했습니다.",
        "feasibility_limit": "현재 자료로 확인할 수 있는 범위에 맞췄습니다.",
        "customer_revision": "상담 중 요청하신 변경 사항을 반영했습니다.",
    }.get(handoff.get("adjustment_reason"))
    fields = {
        "처음 요청": terms.get("original_option"),
        "별도 대안": (terms.get("prediction_target") or handoff.get("proposed_direction"))
                   if handoff.get("recommended_track") == "reframed_prediction" else None,
        "상담에서 정한 방향": handoff.get("proposed_direction"),
        "조정 이유": reason,
        "현재 확인하기 어려운 요청": " · ".join(handoff.get("infeasible_requests") or []),
    }
    return {label: value for label, value in fields.items() if value and value.strip()}


def build_consultation_report(service_name, status, handoff, unresolved=()) -> CustomerFeedbackReport:
    """Summarize a closed consultation without implying any model or rule was scored."""
    terms = handoff["decision_terms"]
    next_step = {
        "rule_first": "기존 업무와 나란히 규칙을 시험하고 실제 결과를 기록해 오판이 얼마나 생기는지 확인하세요.",
        "blocked_needs_data": "필요한 자료를 먼저 확보하고, 판단 시점에 그 정보를 알 수 있었는지 확인하세요.",
        "evaluation_criteria_unresolved": "합의한 평가 조건을 자료에 적용할 수 있을 때까지 기존 절차를 유지하세요.",
    }[status]
    # After acceptance the outstanding questions come from the research stage.
    questions = () if status == "blocked_needs_data" and handoff.get("ready_for_ontology") else handoff["open_questions"]
    missing = [*unresolved, *(handoff.get("required_additional_data") or ()),
               *(handoff.get("data_limitations") or ()), *questions]
    return CustomerFeedbackReport(
        report_title=f"{service_name} · 상담 결과", service_name=service_name,
        recommendation_code=status, recommendation_headline=RECOMMENDATION_LABELS[status][0],
        official_model_name="학습하지 않음", strongest_rule_name="비교하지 않음", primary_metric_name="평가 전",
        evaluation_window_summary="모델 학습과 독립 평가를 진행하지 않았습니다.",
        timestamp_tier="not_applicable", timestamp_notice="예측 시점 검증 전", holdout_scored=False,
        consultation_summary=_consultation_summary(handoff, terms),
        executive_points=[f"결정 시점 · {terms['decision_time']}", f"지원할 업무 · {terms['action']}", next_step],
        limitations=list(dict.fromkeys(filter(None, missing))),
    )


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
        return target_unit
    return {"cost_per_row": "비용점/건", "squared_probability": "확률 제곱", "nats": "nat",
            "ratio": "비율(0~1)"}.get(unit, "")


def _settlement_notice(recipe: dict[str, Any]) -> str:
    days = recipe.get("target_maturity_days")
    if days == "month_end":
        return "기록된 날짜가 속한 달의 말일에 결과가 확정된다고 가정했습니다."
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
        capacity=recipe.get("capacity"),
        critical_slices=list(terms.get("critical_slices") or []),
        objective_spec=spec,
        objective_explanation=" ".join(explanation.split()),
    )


def _design_state(directory: Path) -> tuple[dict[str, Any], int]:
    from harness.model_lab.orchestration.journal import read_design_journal

    journal = directory / "design_journal.jsonl"
    # The controller commits the journal ahead of its state mirror.
    state, count = read_design_journal(journal, allow_legacy=True) if journal.is_file() else (None, 0)
    if state is None:
        state = _optional_json(_first_artifact(directory / "orchestration_state.json", directory / "state.json"))
    return state, count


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
    meanings: dict[str, str], temporal_rules: dict | None = None,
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
            rule_name=humanize_rule(row.get("strongest_rule"), meanings, temporal_rules=temporal_rules),
            model_score=_finite(row.get("model_score")),
            rule_score=_finite(row.get("rule_score")), unit=_metric_unit(key, target_unit),
            lower_is_better=lower, status=row["status"],
        ))
    return items


def _check_status(passed: Any) -> str:
    return {True: "통과", False: "미달"}.get(passed, "미확인") if type(passed) is bool else "미확인"


def _validation_summary(recipe: dict[str, Any], report: dict[str, Any]) -> str | None:
    split = report.get("split_mode") or recipe.get("split_mode")
    if split == "chronological":
        return "각 검증 기간보다 앞선 자료를 바탕으로 뒤이어 오는 기간의 예측 성능을 확인하는 방식입니다."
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
        if stats.get("status") != "scored" or method not in {
            "search_permutation", "native_feature_importance", "native_absolute_coefficient",
        }:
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


def _input_examples(partitions: list[FeatureImportancePartition], meanings: dict[str, str]) -> list[str]:
    """Only name inputs that measurably helped on development data and have a readable label."""
    changes = defaultdict(list)
    for partition in partitions:
        if partition.method == "search_permutation":
            for item in partition.features:
                changes[item.feature].append(item.importance)
    ranked = sorted(changes, key=lambda key: -fmean(changes[key]))
    labels = (_short(meanings.get(key, key), 24) for key in ranked if fmean(changes[key]) > 0)
    return list(dict.fromkeys(filter(None, labels)))[:3]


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
    strongest_rule_label = humanize_rule(strongest_rule, temporal_rules=latest_recipe.get("temporal_rule_baselines"))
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
    count = win.get("scored_rows", win.get("rows"))
    window_summary = (
        f"최종 {len(waves)}차 봉인 검증 구간 ({count or '—'}건, "
        f"{str(win.get('start', ''))[:10]} ~ {str(win.get('end', ''))[:10]})"
        if win else f"총 {len(waves)}단계 지속 갱신 검증"
    )
    if win.get("primary_slice_id"):
        window_summary = f"‘{win['primary_slice_id']}’ 구간만 평가 · {window_summary}"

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
        evaluation_window_summary=window_summary, evaluation_count=count, primary_slice_id=win.get("primary_slice_id"),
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
    return customer_report


def _binary_counts(result: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Return TN, FP, FN, TP only for a complete published binary table."""
    matrix = (result.get("error_diagnostics") or {}).get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != 2 or not all(
        isinstance(row, list) and len(row) == 2 and all(type(n) is int and n >= 0 for n in row)
        for row in matrix
    ):
        return None
    (tn, fp), (fn, tp) = matrix
    return tn, fp, fn, tp


def _additional_references(
    evaluation: dict, development: dict, primary: str | None, unit: str, *, exclude_rule: str | None = None,
) -> tuple[list[MetricComparisonItem], bool]:
    """Pair each extra reference with the model score from the same evidence."""
    if primary not in {"mae", "rmse"} or evaluation.get("status") != "OFFICIAL_HOLDOUT_SCORED":
        return [], False
    development_only = "registered_baseline_metrics" not in evaluation
    source = development if development_only else evaluation
    if development_only and (development.get("stage") != "confirmation" or development.get("status") != "QUALIFIED"
                             or development.get("search_qualified") is not True
                             or development.get("strongest_baseline") != evaluation.get("strongest_baseline")):
        return [], False
    score = _finite((source.get("metrics") or {}).get(primary))
    references = source.get("baselines" if development_only else "registered_baseline_metrics")
    if score is None or not isinstance(references, dict) or source.get("primary_metric") != primary:
        return [], False
    rows = []
    for name, values in references.items():
        if name in {evaluation.get("strongest_baseline"), exclude_rule} or not isinstance(values, dict):
            continue
        if (value := _finite(values.get(primary))) is not None:
            rows.append(MetricComparisonItem(label=name, model_value=score, baseline_value=value, unit=unit))
    return rows, bool(rows) and development_only


def _agreed_rule_score(terms, agreement_sha256, rule_choice, evaluation, primary):
    """Read an exact named, measured reference without supplying a replacement."""
    policy = terms.get("rule_policy")
    ident = policy.get("comparison_rule_id") if isinstance(policy, dict) else None
    if (not isinstance(ident, str) or not 0 < len(ident) <= 180 or not ident.isprintable()
            or ident.strip() != ident or primary not in METRIC_REGISTRY):
        return None
    if (evaluation.get("status") == "OFFICIAL_HOLDOUT_SCORED"
            and evaluation.get("primary_metric") == primary):
        if ident == evaluation.get("deployed_rule"):
            values = evaluation.get("metrics")
        elif ident == evaluation.get("strongest_baseline"):
            values = (evaluation.get("strongest_baseline_result") or {}).get("metrics")
        else:
            values = (evaluation.get("registered_baseline_metrics") or {}).get(ident)
        if isinstance(values, dict) and (score := _finite(values.get(primary))) is not None:
            return ident, "holdout", score
    # Without an official measurement, show a Search score only if we have
    # the exact recorded policy/research choice; never borrow an unrelated CV score.
    if (isinstance(rule_choice, dict) and isinstance(agreement_sha256, str)
            and rule_choice.get("agreement_sha256") == agreement_sha256
            and rule_choice.get("policy_sha256") == canonical_sha256(policy)
            and rule_choice.get("comparison_rule_id") == ident and rule_choice.get("primary_metric") == primary
            and (score := _finite(rule_choice.get("comparison_search_score"))) is not None):
        return ident, "search", score
    return None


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
    pipeline = _optional_json(_first_artifact(*(directory / "pipeline_summary.json" for directory in roots)))
    deployment_conditions = pipeline.get("deployment_conditions") or []
    package_file = (Path(design_package_path) if design_package_path else _first_artifact(
        *(directory / "design_package.json" for directory in roots),
        root.parent / "04_package" / "design_package.json" if root.name == "07_design_run" else None,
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
    target_unit = (metric_unit or str(recipe.get("target_unit") or "")
                   or _target_label_unit(str(terms.get("prediction_target") or "")))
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
        elif deployment_conditions and rec_code in {"deploy_ml", "deploy_rule"}:
            rec_code = "pending_operations"
    elif pipeline.get("holdout") == {"status": "skipped", "reason": "pre_holdout_decision_deferred"}:
        rec_code = "holdout_deferred"
    elif status == "search_only":
        rec_code = status
    elif status in {"ready_for_holdout", "deploy_rule"} or (not status and pre_holdout in {"deploy_ml", "deploy_rule"}):
        rec_code = "ready_for_holdout"
    elif status in {"token_budget_exhausted", "runtime_exhausted", "research_budget_exhausted"}:
        rec_code = "research_budget_exhausted"
    elif status in {"transport_failed", "no_qualified_candidate", "confirmation_failed", "confirmation_interrupted", "failed"}:
        rec_code = status
    else:
        rec_code = "hold_needs_data_or_enrichment"

    rule_id = (evaluation.get("deployed_rule") if holdout_scored else report.get("deployed_rule")) or rule.get("eligible_rule") or baseline_id
    meanings = _ontology_feature_meanings(ontology)
    temporal_rules = recipe.get("temporal_rule_baselines")
    rule_label = humanize_rule(baseline_id or rule_id, meanings, temporal_rules=temporal_rules)
    adopted_label = humanize_rule(rule_id, meanings, temporal_rules=temporal_rules)
    model_id = chosen_entry.get("family_id") or report.get("family_id") or report.get("candidate_id")
    model_label = humanize_model_name(model_id) if model_id else "평가 모델"
    rule_adopted = rec_code in {"deploy_rule", "use_simple_rule", "fallback_to_rule"}
    if rule_adopted:
        official_label = adopted_label
    elif rec_code == "deploy_ml":
        official_label = model_label
    else:
        official_label = "채택 대기"

    comparison_stage = "공식 봉인 평가" if holdout_scored else "개발 탐색"
    rule_scores = pre_holdout == "deploy_rule" or rule_adopted
    comparison_subject = adopted_label if rule_scores else model_label
    if not evidence and rule.get("eligible_rule"):
        evidence = rule
        metrics = evidence.get("metrics") or {}
        base_metrics = evidence.get("strongest_baseline_metrics") or {}
    comparisons = []
    metric_order = (primary, *_COST_METRICS, "rmse", "brier", "average_precision", "recall", "precision")
    if holdout_scored and primary in _NUMERIC_SCORES and target_unit in _COUNT_UNITS:
        metric_order += ("mae",)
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

    from harness.model_lab.declarative_dev_evidence import measured_dev_rows

    dev_measurements = [DeclarativeDevMeasurement.model_validate(row) for row in measured_dev_rows(state)] if not holdout_scored else []
    dev_advice = dev_recommended = None
    if dev_measurements and status == "search_only":
        advice = (state.get("research") or {}).get("decision") or {}
        reason, ident = state.get("stop_rationale"), advice.get("experiment_id")
        if (advice.get("action") == "report_dev_results" and advice.get("source") == "researcher"
                and isinstance(reason, str) and 0 < len(reason.strip()) <= 500
                and (ident is None or ident in {row.experiment_id for row in dev_measurements if row.measurement_kind == "model"})):
            dev_advice, dev_recommended = reason, ident
    completed, diagnostics = _search_evidence(state, primary)
    search_gates = chosen.get("gates") or {}
    eligible = sum((entry.get("search", {}).get("gates") or {}).get("search") is True for entry in completed)
    selection_explanation = ""
    if recommended_rule := rule.get("eligible_rule"):
        label = humanize_rule(recommended_rule, meanings, temporal_rules=temporal_rules)
        selection_explanation = f"개발 자료에서 적용 기준을 충족한 {label}을 추천했습니다."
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
        status=status or "unknown", turns=state.get("turns", 0), completed_search=len(completed) + sum(row.measurement_kind == "model" for row in dev_measurements),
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

    design_step = (pipeline.get("stages") or {}).get("design_splits") or {}
    if copies := design_step.get("development_duplicate_rows"):
        receipts.append(AuditReceiptItem(label="개발 자료 중복 처리", value=f"중복 {copies:,}행을 원본과 같은 묶음으로 검증"))
    if excluded := design_step.get("outcome_component_exclusions"):
        receipts.append(AuditReceiptItem(label="결과를 재구성할 수 있어 제외한 입력", value=", ".join(excluded)))

    safety = [
        SafetyGateItem(name=GATE_LABELS.get(key, key), passed=passed, detail=comparison_stage)
        for key, passed in gates.items() if type(passed) is bool
    ]
    disclosure = evidence.get("delivery_disclosure") or report.get("delivery_disclosure") or {}
    tier = disclosure.get("availability_tier") or recipe.get("availability_tier") or recipe.get("timestamp_trust") or "미기록"
    notice = disclosure.get("notice") or recipe.get("conservative_lag_assumption") or TIER_LABELS.get(tier, "데이터 제공 시점의 검증 등급이 기록되지 않았습니다.")
    limitations = list(dict.fromkeys([
        *deployment_conditions,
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
    if rec_code == "holdout_deferred":
        choice = (pipeline.get("pre_holdout_decision") or {}).get("decision") or {}
        if choice.get("action") == "separate_study":
            limitations.append("별도 연구를 제안했으며, 이번 실행에서 새 연구를 시작하지 않았습니다.")
        elif choice.get("action") == "hold":
            limitations.append("연구 AI가 최종 평가를 보류했습니다.")
        elif choice.get("action") == "report":
            limitations.append("연구 AI가 최종 평가 대신 현재까지의 결과를 보고하기로 했습니다.")
        else:
            limitations.append("최종 평가를 시작할 수 있는 결정이 확인되지 않았습니다.")
    if rec_code == "research_budget_exhausted":
        limit = {"token_budget_exhausted": "토큰", "runtime_exhausted": "시간"}.get(status, "호출·실험")
        limitations.append(f"모델 설계 {limit} 한도에 도달해 공식 검증을 마치지 못했습니다.")
    if not holdout_scored and not completed and not recommended_rule:
        limitations.append("모델과 기준 규칙의 성능 비교를 완료하지 못했습니다.")
    if recipe.get("task") == "binary" and recipe.get("capacity") is not None and (holdout_scored or comparisons):
        period = "결정 시각별" if recipe.get("origin_col") else "평가 묶음별"
        limitations.append(f"{period}로 확률 기준을 넘은 대상 중 최대 {recipe['capacity']}건까지 선정했습니다.")
    action = terms.get("action") or next((item.get("description") for item in ontology.get("actions", []) if item.get("description")), "")
    decision = _objective_overview({
        **terms, "action": action, "decision_time": terms.get("decision_time") or package.get("decision_time"),
    }, recipe, primary, evidence, report, comparisons=comparisons)
    if decision.target in meanings:
        decision.target = meanings[decision.target]
    slice_evidence = evaluation if holdout_scored else (report or chosen or rule)
    slice_stage = "공식 봉인 평가" if slice_evidence is evaluation else "개발 탐색"
    slices = _slice_comparisons(slice_evidence, slice_stage, primary, target_unit, meanings, temporal_rules)
    primary_slice_id = slice_evidence.get("primary_slice_id") or recipe.get("primary_slice_id")
    task = evaluation.get("task") or recipe.get("task") or ""
    count = None
    binary_outcome = None
    window_summary = "최종 평가 전"
    if holdout_scored:
        # Use the population tied to this evaluation, never the development row count.
        count = next((row.partition_row_count for row in slices if row.partition_row_count), None)
        if root.name == "07_design_run" and seal.get("holdout_sha256"):
            partition = _optional_json(root.parent / "05_splits" / "data_partition.json")
            if partition.get("holdout_sha256") == seal["holdout_sha256"]:
                count = partition.get("holdout_rows") or count
                decision.development_count = partition.get("development_rows")
                if overlap := partition.get("overlapping_holdout_rows"):
                    population = "전체 평가용 자료" if primary_slice_id else "결과를 확인한 자료"
                    limitations.insert(0, f"{population} 중 {overlap:,}건은 예측을 만들 때 본 자료와 조건이 같아 실제보다 잘 맞아 보일 수 있습니다.")
        if primary_slice_id:
            count = evaluation.get("scored_rows")
        if task == "binary":
            actual, reference = _binary_counts(evaluation), _binary_counts(baseline_result)
            if actual and sum(actual):
                count = sum(actual)
                _, fp, fn, tp = actual
                binary_outcome = BinaryOutcome(found=tp, missed=fn, false_alarms=fp)
                if reference and sum(reference) == count and sum(reference[2:]) == sum(actual[2:]):
                    for label, index in (("놓친 건수", 2), ("헛경보 건수", 1)):
                        comparisons.append(MetricComparisonItem(
                            label=label, model_value=actual[index], baseline_value=reference[index], unit="건",
                        ))
        window_summary = f"최종 평가 {count:,}건" if count else "별도 자료로 최종 평가"
    if primary_slice_id:
        window_summary = f"‘{primary_slice_id}’ 구간만 평가 · {window_summary}"
    headline = RECOMMENDATION_LABELS.get(rec_code, (rec_code, "slate"))[0]
    failed_gate = next((gate for gate in safety if not gate.passed), None)
    if holdout_scored and failed_gate:
        headline = "공식 기준 미달로 적용 보류"

    approved = holdout_scored and rec_code in {"deploy_ml", "deploy_rule"}
    reusable = approved and root.name == "07_design_run"
    if approved:
        agreed_use = f"{decision.action.rstrip('.')}. " if terms.get("action") else ""
        points = [f"시범 사용 · {agreed_use}결정 시점에 알 수 있는 정보만 넣어 기존 업무와 나란히 시험하고, "
                  "실제 결과가 나오면 오차를 비교하세요."]
    elif status == "needs_enrichment":
        points = ["기존 절차를 유지하고 아래에 적힌 추가 자료부터 확보하세요."]
    elif rec_code == "ready_for_holdout":
        points = ["기존 절차를 유지하세요. 별도로 보관한 자료에서 마지막 평가가 필요합니다."]
    elif holdout_scored and failed_gate:
        points = [f"기존 절차를 유지하고, 평가 기준 중 ‘{_plain_customer_text(failed_gate.name)}’에 미달한 이유를 점검하세요."]
    else:
        points = ["새 예측을 업무에 적용하지 말고 기존 절차를 유지하세요."]
    if holdout_scored:
        scope = ("개발 때는 자료를 시간순으로 나누지 않았습니다. 최종 평가는 별도 자료로 했습니다. "
                 "평가 기간 이후 시기의 성능은 확인되지 않았습니다."
                 if (report.get("split_mode") or recipe.get("split_mode")) in {"stratified_kfold", "group_kfold", "kfold"}
                 else "과거 자료에서 확인한 예측 성능입니다.")
        points.append(f"검증 범위 · {scope} 실제 업무에서 조치의 효과는 따로 확인해야 합니다.")
        scored = [row for row in slices if row.status == "scored" and row.row_count
                  and row.model_score is not None and row.rule_score is not None]
        weaker = next((row for row in scored if (row.model_score > row.rule_score if row.lower_is_better
                                                 else row.model_score < row.rule_score)), None)
        focus = weaker or next((row for row in scored if row.slice_id in decision.critical_slices), None)
        if focus and not rule_scores:
            section = f"‘{focus.slice_id}’ 구간 {focus.row_count:,}건"
            if weaker:
                points.insert(0, f"{section}에서는 {focus.label} 기준으로 {focus.rule_name}의 성적이 더 좋았습니다. "
                                 f"기준 규칙 {format_number(focus.rule_score, focus.unit)}, "
                                 f"모델 {format_number(focus.model_score, focus.unit)}입니다.")
            else:
                points.insert(0, _score_sentence(section, focus.label, focus.rule_score, focus.model_score, focus.unit,
                                                "기준 규칙" if focus.rule_name == rule_label else focus.rule_name,
                                                "AI 예측 모델"))

    importance = _feature_importance(report if "feature_importance" in report else chosen, primary, target_unit)
    if not rule_scores:
        decision.input_examples = _input_examples(importance, meanings)
    named = _agreed_rule_score(terms, package.get("agreement_sha256"), report.get("rule_choice") or state.get("rule_choice"),
                              evaluation, primary)
    named_measurement = None
    if named:
        ident, phase, score = named
        named_measurement = AgreedRuleMeasurement(
            rule_id=ident, label=humanize_rule(ident, meanings, temporal_rules=temporal_rules),
            phase=phase, metric_id=primary, score=score, unit=unit,
        )
    references, development_only = ([], False) if rule_scores else _additional_references(
        evaluation, report, primary, unit, exclude_rule=named_measurement.rule_id if named_measurement else None,
    )
    customer_report = CustomerFeedbackReport(
        agreed_rule_measurement=named_measurement,
        additional_references=references, references_development_only=development_only,
        report_title=resolved_title, service_name=resolved_service,
        recommendation_code=rec_code, recommendation_headline=f"{headline} · {official_label}" if approved else headline,
        pre_holdout_recommendation=pre_holdout, deployment_conditions=deployment_conditions,
        deployment_recommendation=rec_code if holdout_scored and rec_code != "pending_operations" else None,
        official_model_name=official_label, strongest_rule_name=rule_label,
        primary_metric_name=primary_label, primary_metric_unit=unit, lower_is_better=lower,
        evaluation_window_summary=window_summary, evaluation_count=count, binary_outcome=binary_outcome,
        primary_slice_id=primary_slice_id,
        timestamp_tier=tier, target_unit=target_unit,
        timestamp_notice=" ".join(filter(None, (notice, _settlement_notice(recipe)))),
        consultation_summary=_consultation_summary(handoff, terms),
        prediction_command="harness predict --run-dir <실행 폴더> --data <신규.csv> --output <예측.csv>" if reusable else None,
        prediction_template="08_report/input_template.csv" if reusable else None,
        decision_overview=decision, validation_summary=_validation_summary(recipe, report) if holdout_scored or comparisons else None,
        design_summary=design_summary,
        comparison_stage=comparison_stage, comparison_subject=comparison_subject, holdout_scored=holdout_scored,
        executive_points=points, comparisons=comparisons, safety_gates=safety, search_diagnostics=diagnostics,
        declarative_dev_measurements=dev_measurements, declarative_dev_advice=dev_advice,
        declarative_dev_recommended=dev_recommended,
        slice_comparisons=slices,
        feature_importance=importance,
        limitations=limitations, large_error_cases=_extract_large_errors(referee_dir, evaluation) if holdout_scored else [],
        operator_requests=_load_operator_requests(op_path), operator_interim_behavior=op_payload.get("interim_behavior"),
        customer_feedback_summary=assess.get("reason"), customer_satisfaction=assess.get("satisfaction"),
        audit_receipts=receipts,
    )
    return customer_report


def _markdown_text(value: str) -> str:
    escaped = escape(" ".join(value.split()), quote=False)
    for character in ("\\", "`", "*", "[", "]", "|", "~"):
        escaped = escaped.replace(character, "\\" + character)
    return escaped


_MARKDOWN_MODEL_LABEL = "AI 예측 모델"
_MARKDOWN_BRIER_LABEL = "예측 확률 정확도 오차"
_CUSTOMER_TERMS = {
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


def _clean_prose(value: str) -> str:
    value = re.sub(rf"\s*\(\s*{_ACTION_HASH}(?:\s*,\s*{_ACTION_HASH})*\s*\)", "", value, flags=re.I)
    value = re.sub(_ACTION_HASH, "", value, flags=re.I)
    value = _plain_customer_text(value)
    for pattern, replacement in _CUSTOMER_TERMS.items():
        value = re.sub(pattern, replacement, value, flags=re.I)
    for model_id in _MODEL_LABELS:
        value = value.replace(humanize_model_name(model_id), _MARKDOWN_MODEL_LABEL)
    return " ".join(value.split())


def _markdown_metric_label(value: str) -> str:
    metric_id = value.casefold()
    if metric_id in METRIC_LABELS or metric_id in METRIC_REGISTRY:
        value = humanize_metric(metric_id)[0]
    return _clean_prose(value)


def _markdown_number(value: float | int | None, unit: str) -> str:
    return format_number(value, "" if unit in {"확률 제곱", "squared_probability"} else unit)


def _score_sentence(stage: str, label: str, baseline: float, model: float, unit: str, rule: str, subject: str) -> str:
    metric = _markdown_metric_label(label)
    topic = "평균 오차는" if metric == "평균 절대 오차" else f"{metric} 항목을 비교했습니다."
    text = (f"{stage} · {topic} {rule}에서 {_markdown_number(baseline, unit)}, "
            f"{subject}에서 {_markdown_number(model, unit)}입니다.")
    if model == baseline:
        return f"{text} 차이가 없습니다."
    difference = abs(model - baseline)
    relative = f"({difference / baseline:.1%})" if baseline > 0 else ""
    change = "줄었습니다" if model < baseline else "늘었습니다"
    amount = _markdown_number(difference, unit)
    if unit == "분" and metric == "평균 절대 오차" and 1 / 60 <= difference < 60:
        minutes, seconds = divmod(round(difference * 60), 60)
        if seconds:
            amount = "약 " + (f"{minutes}분 " if minutes else "") + f"{seconds}초"
    return f"{text} {amount}{relative} {change}."



# The customer exports share the same short, verified statements. Detailed evidence stays in JSON.
_CONSULTATION = {"rule_first", "blocked_needs_data", "evaluation_criteria_unresolved"}
_RULES = {"deploy_rule", "use_simple_rule", "fallback_to_rule"}
_COUNT_LABELS = ("놓친 건수", "헛경보 건수")
_MEASURES = {
    "mae": "평균 오차", "rmse": "큰 실수에 더 무게를 둔 오차", "rmsle": "비율로 본 오차",
    "avg_decision_cost": "실수에 매긴 점수", "asymmetric_cost": "오차 점수",
    "brier": "확률 오차", "adaptive_ece": "예측 확률과 실제 비율의 차이",
    "roc_auc": "구별 점수", "accuracy": "정답률", "log_loss": "잘못된 확신에 매긴 벌점",
    "ndcg": "우선순위 점수", "hit_rate_at_k": "대상을 한 건 이상 찾은 비율",
    "pinball": "예측 방향에 따라 다르게 매긴 오차",
}


def _short(value: str, limit: int = 64) -> str:
    """Keep a complete customer phrase. Never truncate a qualification or expose an internal ID."""
    text = _clean_prose(value)
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        return text
    if len(text) > limit or not re.search("[가-힣]", text) or re.search(
        r"(?:[a-zA-Z0-9]+_[a-zA-Z0-9_]+|[a-zA-Z]{4,}|[a-zA-Z]:[\\/])", text
    ):
        return ""
    return text


def _reference(value: str) -> str:
    rule = humanize_rule(value)
    if rule.startswith("‘") and rule.endswith("’ 값을 그대로 쓰는 방식"):
        rule = rule.split("’", 1)[0][1:]
    rule = re.sub(r"^구분\((.+)\)별 ", r"\1별 ", rule)
    if value == "규칙 이름 미기록" or not (rule := _short(rule)):
        return "비교 규칙"
    return re.sub(r"\((?:분|초|시간|건|명|원)\)$", "", rule.removesuffix(" 기준 규칙").removesuffix(" 규칙"))


def _metric_id(label: str) -> str:
    return next((key for key, (name, _) in METRIC_LABELS.items() if name == label), label)


def _amount(value: float, unit: str, metric: str = "") -> str:
    if metric == "accuracy":
        return f"{value:.2%}"
    if unit == "분" and metric == "mae" and abs(value) < 60 and value >= 1 / 60:
        minutes, seconds = divmod(round(value * 60), 60)
        return " ".join(filter(None, [f"{minutes}분" if minutes else "", f"{seconds}초" if seconds else ""]))
    if unit == "비율(0~1)":
        unit = "점"
    elif unit in {"실제값 단위", "확률 제곱", "nat", "squared_probability"}:
        unit = ""
    if unit == "비용점/건":
        unit = "점"
    digits = 4 if 0 < abs(value) < 1 else 2
    number = f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    if value and float(number.replace(",", "")) == 0:
        return ("-" if value < 0 else "") + "0.0001" + unit + " 미만"
    return number + unit


def _result_line(item: MetricComparisonItem, name: str, metric: str, unit: str) -> str:
    before, after = item.baseline_value, item.model_value
    if metric == "mae":
        return f"예측과 실제 결과는 평균 {_amount(after, unit, metric)} 차이 났습니다"
    if before == after:
        return f"{name}에 차이가 없습니다"
    if _amount(before, unit, metric) == _amount(after, unit, metric):
        return f"{name}의 차이가 작습니다"
    change = "줄었습니다" if after < before else "늘었습니다"
    if before > 0 and metric in {"avg_decision_cost", "asymmetric_cost", "rmse", "rmsle", "brier"}:
        rate = abs(before - after) / before
        if rate >= .0005:
            return f"{name}가 {rate:.1%} {change}"
    return f"{name} {_amount(before, unit, metric)} → {_amount(after, unit, metric)}"


def _cost_note(decision: DecisionOverview | None, metric: str) -> str:
    spec = decision.objective_spec if decision else None
    if metric not in _COST_METRICS:
        return ""
    params = spec.params if spec and spec.metric_id == metric else {}
    if "miss_cost" in params and "false_alarm_cost" in params:
        return f"놓치면 {params['miss_cost']:g}점, 잘못 고르면 {params['false_alarm_cost']:g}점으로 계산했습니다."
    if "under_cost" in params and "over_cost" in params:
        return f"한 단위 적게 예측하면 {params['under_cost']:g}점, 많게 예측하면 {params['over_cost']:g}점입니다."
    return "실수의 부담을 점수로 비교했습니다. 실제 손실액은 따로 확인해야 합니다."


def _priority_note(decision: DecisionOverview) -> str:
    """Explain the agreed trade-off without requiring a customer to read cost points."""
    spec = decision.objective_spec
    if not spec or spec.metric_id not in _COST_METRICS:
        return ""
    if spec.metric_id == "avg_decision_cost":
        left, right = "miss_cost", "false_alarm_cost"
        errors = ("놓치는 일", "잘못 고르는 일")
    else:
        left, right = "under_cost", "over_cost"
        errors = ("실제보다 적게 예측하는 일", "실제보다 많이 예측하는 일")
    a, b = spec.params.get(left), spec.params.get(right)
    if a is None or b is None or a == b:
        return ""
    smaller, larger = errors if b > a else reversed(errors)
    weight = f"{max(a, b) / min(a, b):g}배의" if min(a, b) > 0 else "더 큰"
    return f"{smaller}보다 {larger}에 {weight} 무게를 뒀습니다."


@dataclass
class _Finding:
    group: str
    amount: str
    outcome: str
    ratio: float
    per_hundred: bool = False


@dataclass
class _Brief:
    title: str
    status: str
    approved: bool
    facts: list[tuple[str, str]]
    headline: str
    scope: str
    values: list[tuple[str, float]]
    unit: str
    metric: str
    errors: list[MetricComparisonItem]
    context: str
    warning: str
    action: str
    reuse: bool
    question: str = ""
    purpose: str = ""
    findings: tuple[_Finding, ...] = ()


def _finding(group: str, found: int, total: int, outcome: str) -> _Finding:
    # Show the actual small group, otherwise use a common base of 100.
    ratio = found / total
    rounded = round(ratio * 100)
    if total < 100 or rounded in {0, 100}:
        return _Finding(f"{group} {total:,}건 중", f"{found:,}건", outcome, ratio)
    return _Finding(f"{group} 100건 중", f"약 {rounded}건", outcome, ratio, per_hundred=True)


def _binary_findings(result: BinaryOutcome) -> tuple[_Finding, ...]:
    actual, chosen = result.found + result.missed, result.found + result.false_alarms
    items = []
    if actual:
        items.append(_finding("실제 대상",
                              result.found, actual, "을 찾아냈습니다"))
    if chosen:
        items.append(_finding("예측으로 고른 대상",
                              result.found, chosen, "이 실제 대상이었습니다"))
    return tuple(items)


def _comparison_note(errors: list[MetricComparisonItem], reference: str) -> str:
    if not errors:
        return ""
    missed, extra = errors
    more_found = int(missed.baseline_value - missed.model_value)
    more_false = int(extra.model_value - extra.baseline_value)
    event = "실제 대상"
    found = (f"{event}을 {abs(more_found):,}건 {'더' if more_found > 0 else '덜'} 찾았습니다."
             if more_found else "찾아낸 건수는 같았습니다.")
    if more_false:
        tradeoff = f"잘못 고른 건수는 {abs(more_false):,}건 {'늘었습니다' if more_false > 0 else '줄었습니다'}."
    else:
        tradeoff = "잘못 고른 건수는 같았습니다."
    return f"{reference}만 썼을 때보다 {found} {tradeoff}"


def _purpose(decision: DecisionOverview, target: str) -> str:
    """Keep the agreed use visible even when a separate operational check comes next."""
    sentences = re.split(r"(?<=\.)\s+", decision.action)
    use = next((text for sentence in sentences if (text := _short(sentence, 92))
                and not text.startswith(("운영 전", "적용 전", "사용 전"))), "")
    if not use or use == target:
        return ""
    if use.endswith(("다.", "요.", "다", "요")):
        return use
    return f"활용 목적 · {use.rstrip('.')}"


def _important_slice(report: CustomerFeedbackReport) -> str:
    decision = report.decision_overview
    important = decision.critical_slices if decision else []
    results = [s for s in report.slice_comparisons if s.status == "scored" and s.row_count
               and s.model_score is not None and s.rule_score is not None]
    worse = next((s for s in results if (s.model_score > s.rule_score if s.lower_is_better
                                         else s.model_score < s.rule_score)), None)
    focus = worse or next((s for s in results if s.slice_id in important), None)
    if not focus:
        missing = [label for name in important if not any(s.slice_id == name for s in results)
                   and (label := _short(name, 28))]
        return f"{'·'.join(missing[:2])}의 개별 결과는 확인되지 않았습니다." if missing else ""
    label = _short(focus.slice_id, 36) or "일부 대상"
    metric = _metric_id(focus.label)
    reference = "비교 기준" if focus.rule_name == report.strongest_rule_name else _reference(focus.rule_name)
    unit = focus.unit
    if metric == "mae" and unit in {"", "실제값 단위"} and decision:
        unit = _target_label_unit(decision.target)
    before = _amount(focus.rule_score, unit, metric)
    after = _amount(focus.model_score, unit, metric)
    message = f"{label} {focus.row_count:,}건 · {reference} {before} → 새 예측 {after}"
    return message + (" (성능 하락)" if worse else "")


def _confirmation_notice(report: CustomerFeedbackReport) -> tuple[str, str, str]:
    """Use the released decision only. Hidden scores never enter the customer view."""
    outcome = next((item.value for item in report.audit_receipts if item.label == "숨은 검증"), None)
    if outcome == "미달":
        return (
            "기준 미달 · 적용 보류", "후보 선정 후 따로 남겨 둔 자료에서 기준을 통과하지 못했습니다",
            "기존 절차를 유지하세요. 개발 자료에서 오차가 큰 경우를 점검하고 새 자료로 검증하세요.",
        )
    if outcome == "통과":
        return (
            "적용 보류", "후보 검증은 통과했지만 추가 확인이 필요합니다",
            "기존 절차를 유지하세요. 정보 누출 여부와 결과의 재현성, 적용 조건을 확인하세요.",
        )
    return (
        "적용 보류", "후보 선정 후 검증을 완료하지 못했습니다",
        "기존 절차를 유지하세요. 실행 기록에서 중단 원인과 검증 완료 여부를 확인하세요.",
    )


def _brief(report: CustomerFeedbackReport) -> _Brief:
    decision = report.decision_overview
    code = report.recommendation_code
    consultation = code in _CONSULTATION
    ruled = code in _RULES or report.pre_holdout_recommendation == "deploy_rule"
    last = report.waves[-1] if report.waves else None
    scored = report.holdout_scored is True or (report.holdout_scored is None and last and last.holdout_evaluated)
    failed = next((g for g in report.safety_gates if not g.passed), None)
    approved = bool(scored and not failed and code in {"deploy_ml", "promote_challenger", "retain_champion", *_RULES})
    blocking = any(request.priority == "blocking" for request in report.operator_requests)
    title = _short(report.report_title, 68)
    if not title or report.report_title in {
        f"{report.service_name} · 예측 검증 결과", f"{report.service_name} · 상담 결과",
        f"{report.service_name} · 지속 갱신 예측 검증 보고서",
    }:
        title = (_short(decision.target, 86) if decision else "") or _short(report.service_name, 48)
    if code == "assessment_recorded":
        # Dedicated sealed assessment adapter: a measured result is not a
        # consultation, stock qualification, deployment authorization or
        # permission to rerun the already consumed final evaluation.
        stage = (report.comparison_stage if report.comparison_stage in
                 {"합성 최종 평가", "앱 자체 최종 평가"} else "평가 기록")
        primary = next((item for item in report.comparisons if item.is_primary), None)
        values = [(_reference(report.strongest_rule_name), primary.baseline_value),
                   ("고정 후보", primary.model_value)] if primary else []
        scope = f"{report.evaluation_count:,}행 · " if report.evaluation_count else ""
        scope += "낮을수록 좋음" if report.lower_is_better else "높을수록 좋음"
        return _Brief(title=title or stage, status=stage + " 기록",
            approved=False, facts=list(report.consultation_summary.items()),
            headline=report.recommendation_headline, scope=scope, values=values,
            unit=primary.unit if primary else "", metric=report.primary_metric_name,
            errors=[], context=report.evaluation_window_summary, warning=" · ".join(report.limitations),
            action=report.executive_points[-1] if report.executive_points else "", reuse=False)
    if consultation:
        # Preserve the actual proposal and outstanding questions when no model was requested.
        return _Brief(
            title=title or "상담 결과", status="상담 제안" if code == "rule_first" else "적용 보류",
            approved=False, facts=list(report.consultation_summary.items()), headline=report.recommendation_headline,
            scope="", values=[], unit="", metric="", errors=[], context=report.evaluation_window_summary,
            warning=" · ".join(report.limitations), action=report.executive_points[-1] if report.executive_points else "",
            reuse=False,
        )
    title = title or _short(report.consultation_summary.get("상담에서 정한 방향", "")) or "예측 결과"
    condition = report.design_summary
    missing = condition.enrichment if condition else None
    reason = _short(missing.reason) if missing else ""
    needs = " · ".join(filter(None, (_short(s, 22) for s in missing.missing_signals[:3]))) if missing else ""
    limit = next((s for text in report.limitations if (s := _short(text, 74))), "")
    status = "적용 보류"
    check = ""
    action = "기존 절차를 유지하고 다시 검증한 뒤 사용하세요."
    headline = "아직 업무에 적용하기 어렵습니다"
    warning = reason or limit
    if approved:
        status = "확인 후 시범 사용" if blocking else "시범 사용 권고"
        headline = "기존 방식과 함께 시험해 보세요"
        if ruled:
            status = "규칙 사용 전 확인 필요" if blocking else "규칙 사용 권고"
            headline = "확인한 규칙으로 먼저 시작하세요"
        if code == "retain_champion":
            status, headline = "기존 방식 유지", "현재 예측 방식을 유지하세요"
        action = "기존 방식과 나란히 시험하고 실제 결과를 비교하세요."
        if blocking:
            action = "필요한 자료를 확인한 뒤 기존 방식과 나란히 시험하세요."
        if decision:
            check = next((s for s in re.split(r"(?<=\.)\s+", decision.action)
                          if s.startswith(("운영 전", "적용 전", "사용 전")) and _short(s)), "")
            if check:
                action = check.replace("확인합니다.", "확인하세요.")
        warning = limit or "과거 자료로 확인한 결과입니다. 실제 업무에서의 효과는 따로 확인하세요."
        if last and last.monitoring_status in {"drift_warning", "degraded"}:
            warning = "최근 예측의 정확도가 떨어졌습니다. 새 자료로 다시 확인하세요."
    elif code == "pending_operations":
        status, headline = "업무 적용 보류", "과거 자료로 진행한 독립 평가를 통과했습니다"
        action = report.prediction_guidance or "예측에 필요한 정보를 확인하고 기존 업무 절차를 유지하세요."
        if report.prediction_guidance and report.prediction_template:
            status = "참고용 예측 가능"
    elif condition and condition.failure_stage == "finalization":
        headline = "최종 예측을 준비하지 못했습니다"
        action = "기존 절차를 유지하고 담당자에게 재실행을 요청하세요."
    elif code == "search_only":
        status, headline = "개발 자료 비교 완료", "개발 자료로만 비교했습니다"
        warning = "독립 평가를 실시하지 않아 실제 업무에서의 성능은 확인되지 않았습니다."
        action = "개발 결과를 검토하고 기존 업무 절차를 유지하세요."
    elif code == "holdout_deferred" and not scored:
        status, headline = "최종 평가 보류", "최종 독립 평가는 진행하지 않았습니다"
        action = "기존 업무 절차를 유지하세요. 새 자료 예측은 제공하지 않습니다."
    elif code in {"ready_for_holdout", "deploy_ml", "deploy_rule"} and not scored:
        status, headline = "평가 대기", "최종 평가가 남았습니다"
        action = "별도로 남겨 둔 자료에서 결과를 확인할 때까지 기존 절차를 유지하세요."
    elif code == "confirmation_failed" and not scored and not failed:
        status, headline, action = _confirmation_notice(report)
    elif failed or code in {"no_qualified_candidate", "confirmation_failed", "reject_pipeline"}:
        status = "기준 미달 · 적용 보류"
        headline = "합의한 기준을 통과하지 못했습니다"
        if failed:
            warning = {
                "주 평가 지표 평균 상한": "평균 오차나 점수가 허용 범위를 벗어났습니다.",
                "최소 개선 기준": "기대했던 만큼 나아지지 않았습니다.",
                "기준 규칙 대비 개선": "비교한 규칙보다 좋은 결과가 나오지 않았습니다.",
                "큰 오차 상한(RMSE)": "큰 오차에 더 무게를 둔 평가에서 허용 범위를 넘었습니다.",
            }.get(failed.name, "일부 평가 항목이 정해 둔 기준에 미치지 못했습니다.")
    elif code in {"transport_failed", "failed", "confirmation_interrupted", "research_budget_exhausted"}:
        headline = {
            "transport_failed": "연결 문제로 분석을 마치지 못했습니다",
            "research_budget_exhausted": "정해진 한도 안에 평가를 마치지 못했습니다",
        }.get(code, "분석이 중단되어 결과를 확인할 수 없습니다")
        if code == "research_budget_exhausted":
            action = "기존 절차를 유지하세요. 다시 시도하려면 연구 예산을 늘리거나 분석 범위를 좁혀 주세요."
        else:
            action = "기존 절차를 유지하고 중단 원인을 확인한 뒤 다시 시도하세요."
    elif missing or not scored:
        headline = "추가 자료가 필요합니다" if missing else "최종 결과를 확인하지 못했습니다"
        if needs:
            action = f"다음 자료를 준비해 주세요. {needs}"

    if report.study_decision:
        advice = report.study_decision
        choice = advice.get("decision")
        if approved:
            status = "기술 검증 통과 · 합의 범위 예측 가능"
            headline = "독립 평가에서 기술 기준을 통과했습니다"
        action = "추가 AI 검토를 완료하지 못했습니다. 이 보고서는 업무 적용을 권고하지 않습니다."
        if advice.get("status") == "completed" and isinstance(choice, dict):
            lead = {
                "close_current_study": "이 연구는 여기서 마치는 것을 제안합니다.",
                "request_new_information": "추가 정보를 확인하는 것을 제안합니다.",
                "recommend_separate_study": "동의하시면 별도 연구를 검토할 수 있습니다.",
                "recommend_scoped_use": "이미 합의한 범위 안에서 결과 활용을 제안합니다." if approved else None,
            }.get(choice.get("action"))
            if lead and isinstance(choice.get("reason"), str):
                action = f"AI 검토 제안: {lead} {choice['reason']} 실제 적용이나 새 연구는 자동으로 시작하지 않았습니다."

    if report.deployment_conditions:
        prior_warning = [warning] if warning and warning not in report.deployment_conditions else []
        warning = " · ".join([*prior_warning, *report.deployment_conditions])

    # A development comparison is evidence about model selection only.
    # Never reuse the independent sample count, decision counts or approval.
    development = (code == "search_only" and report.holdout_scored is False
                   and report.comparison_stage == "개발 탐색" and condition is not None
                   and condition.status == code and condition.selected_bundle_id is not None
                   and not condition.failure_stage)
    primary = next((row for row in report.comparisons if row.is_primary), None) if scored or development else None
    # A measured difference in customer units is easier to use than a weighted score.
    # The agreed objective still governs approval and remains primary in the evidence.
    if primary and approved and not ruled and _metric_id(primary.label) in _NUMERIC_SCORES:
        primary = next((row for row in report.comparisons
                        if _metric_id(row.label) == "mae" and row.unit in _COUNT_UNITS), primary)
    reference = _reference(report.strongest_rule_name)
    subject = _reference(report.comparison_subject or report.official_model_name) if ruled else "새 예측"
    if code == "retain_champion":
        subject = "현재 예측"
    same_rule = ruled and (report.comparison_subject or report.official_model_name) == report.strongest_rule_name
    metric = _metric_id(primary.label) if primary else ""
    unit = primary.unit if primary else ""
    if metric == "mae" and unit in {"", "실제값 단위"} and decision:
        unit = _target_label_unit(decision.target)
    metric_label = _MEASURES.get(metric) or (_short(primary.label) if primary else "") or "평가 점수"
    target = (decision.target if decision else "") or title
    values, errors = [], []
    scope, context = "", ""
    findings = ()
    if primary:
        if not same_rule:
            values.append((reference, primary.baseline_value))
            if primary.incumbent_value is not None and code == "promote_challenger":
                values.append(("이전 예측", primary.incumbent_value))
        values.append((subject, primary.model_value))
        if approved and not same_rule and code != "retain_champion":
            headline = _result_line(primary, metric_label, metric, unit)
        scope = f"검증 {report.evaluation_count:,}건" if report.evaluation_count else "최종 평가"
        if development:
            scope = "개발 자료의 검증 묶음별 평균"
        elif metric == "accuracy" and report.evaluation_count and not report.primary_slice_id:
            hits = primary.model_value * report.evaluation_count
            if 0 <= hits <= report.evaluation_count and isclose(hits, round(hits), rel_tol=0, abs_tol=1e-8):
                scope = f"검증 {report.evaluation_count:,}건 중 {round(hits):,}건 정답"
        if not ruled and not development:
            context = _important_slice(report)
            # Counts explain a decision policy. A default threshold does not
            # describe a ranking or probability score agreed with the customer.
            if metric == "avg_decision_cost":
                counts = {row.label: row for row in report.comparisons if row.label in _COUNT_LABELS}
                if len(counts) == len(_COUNT_LABELS):
                    errors = [counts[label] for label in _COUNT_LABELS]
                if report.binary_outcome:
                    findings = _binary_findings(report.binary_outcome)
        if metric == "mae" and primary.baseline_value > 0 and not same_rule:
            gain = 1 - primary.model_value / primary.baseline_value
            if abs(gain) >= 0.0005:
                delta = _amount(abs(primary.baseline_value - primary.model_value), unit, metric)
                scope += f" · 오차 {abs(gain):.1%} {'감소' if gain > 0 else '증가'} ({delta})"
        elif not same_rule and not errors:
            scope += " · " + ("낮을수록 좋음" if primary.lower_is_better else "높을수록 좋음")
    elif approved:
        approved = False
        status, headline = "성능 확인 필요", "비교할 결과가 충분하지 않습니다"
        action = "비교 결과를 확인할 때까지 기존 절차를 유지하세요."
    if findings:
        if approved:
            headline = "실제 대상을 얼마나 잘 찾아냈나요?"
        scope = f"과거 {report.evaluation_count:,}건으로 확인" if report.evaluation_count else "과거 자료로 확인"
        comparison = _comparison_note(errors, reference)
        if comparison and "성능 하락" not in context:
            context = comparison
    question, purpose = "", ""
    facts = list(report.consultation_summary.items()) if code in {"failed", "research_budget_exhausted"} else []
    if decision:
        # A column identifier must not erase a timing assumption such as
        # "after the monthly value is assumed final". Keep the evidence verbatim.
        timing = decision.decision_time
        if not _short(timing):
            timing = re.sub(r"(?<!\S)[a-zA-Z][a-zA-Z0-9_]*(?:\s*값)?[이가](?=\s+확정)", "기록값이", timing)
        when = _short(timing) or _short(re.split(r"(?<=\.)\s+", timing)[0])
        if approved or (code == "pending_operations" and report.prediction_template):
            purpose = _purpose(decision, target)
        else:
            purpose = action
        if not question and (label := _short(target, 86)) and label not in title:
            facts.append(("예측 대상", label))
        if when:
            facts.append(("예측 시점", when))
        if decision.input_examples and not ruled:
            names = [label for name in decision.input_examples if (label := _short(name, 24))]
            if names:
                facts.append(("참고한 정보", " · ".join(names[:3])))
        if decision.capacity and not ruled:
            facts.append(("확인할 건수", f"한 번에 최대 {decision.capacity:,}건"))
        priority = _priority_note(decision) if findings or metric == "mae" else ""
        if priority:
            facts.append(("우선한 점", priority))
        elif not findings:
            explanation = _cost_note(decision, metric) or {
                "roc_auc": "실제로 발생한 사례에 더 높은 점수를 주는지 확인했습니다.",
                "brier": "예측한 확률이 실제 결과와 얼마나 다른지 확인했습니다.",
                "ndcg": "중요한 대상을 목록 앞에 놓을수록 점수가 높습니다.",
            }.get(metric)
            if explanation:
                facts.append(("평가 기준", explanation))
            elif not development and decision.development_count and report.evaluation_count:
                facts.append(("사용한 자료", f"예측을 만드는 데 {decision.development_count:,}건, 결과를 확인하는 데 {report.evaluation_count:,}건을 썼습니다."))
                if metric != "accuracy":
                    scope = scope.partition(" · ")[2] or "최종 평가"
            elif error := _short(decision.error_asymmetry, 52):
                facts.append(("평가 기준", error))
        if (period := _short(decision.prediction_horizon, 70)) and period not in {title, when}:
            facts.append(("예측 범위", period))
    if report.consultation_summary.get("별도 대안"):
        status = f"별도 대안 · {status}"
        if original := _short(report.consultation_summary.get("처음 요청", ""), 92):
            facts.insert(0, ("처음 요청", original))
        facts.insert(0, ("검증 범위", "아래 수치는 상담에서 합의한 대안에만 적용됩니다."))
    if report.primary_slice_id:
        label = _short(report.primary_slice_id, 32)
        population = f"‘{label}’ 구간만 평가" if label else "미리 정한 대상만 평가"
        scope = population + (f" · {scope}" if scope else "")
    if named := report.agreed_rule_measurement:
        stage = "독립 평가" if named.phase == "holdout" else "개발 탐색"
        label, _ = humanize_metric(named.metric_id)
        detail = f"{_reference(named.label)} · {label} {_amount(named.score, named.unit, named.metric_id)}"
        if named.phase == "search":
            detail += " (이 규칙의 독립 평가 점수는 확인되지 않았습니다.)"
        facts.append((f"합의한 비교 규칙 · {stage}", detail))
    reference_metric = _metric_id(report.primary_metric_name)
    for item in report.additional_references:
        stage = "개발 자료에서만 비교" if report.references_development_only else "독립 평가 추가 비교"
        difference = item.model_value - item.baseline_value
        change = (_amount(abs(difference), item.unit, reference_metric) + (" 증가" if difference > 0 else " 감소")
                  if difference else "차이 없음")
        measure = "평균 절대오차" if reference_metric == "mae" else "제곱평균제곱근 오차"
        baseline = _amount(item.baseline_value, item.unit, reference_metric)
        model = _amount(item.model_value, item.unit, reference_metric)
        facts.append((stage, f"{measure} · {_reference(item.label)} {baseline}, 새 예측 {model} ({change})"))
    for index, item in enumerate(report.declarative_dev_measurements, 1):
        label, _ = humanize_metric(item.metric_id)
        if item.measurement_kind == "baseline":
            family = {"majority_class": "최빈 클래스", "class_prior": "클래스 사전확률",
                      "constant_mean": "평균값", "constant_median": "중앙값"}.get(item.rule_id, "기준 규칙") + " 기준 측정"
        else:
            family = {"linear_regularized": "정규화 선형 모델", "hist_gbdt": "히스토그램 그라디언트 부스팅"}.get(item.estimator_id, "개발 모델")
        family += " (AI의 개발 단계 추천)" if item.experiment_id == report.declarative_dev_recommended else ""
        params = ", ".join(f"{key}={value:.6g}" for key, value in sorted(item.parameters.items()))
        settings = (f"입력 {item.feature_count}개 · " if item.feature_count else "") + (f"{params} · " if params else "")
        if item.measurement_kind == "model":
            loss = {"mse": "제곱오차 (mse)", "mae": "절대오차 (mae)", "logloss": "로그 손실 (logloss)"}.get(
                item.training_objective, "미기록")
            settings = f"학습 손실 {loss} · " + settings
        facts.append((f"개발 실험 {index} · {family}",
                      f"{settings}{item.search_rows:,}행, {item.fold_count}개 검증 묶음 · {label} 평균 {item.mean_score:.6g}, "
                      f"최저 성능 묶음 {item.worst_score:.6g}. 공식 평가·배포 승인 아님."))
    if report.declarative_dev_advice:
        facts.append(("AI의 개발 연구 결론", report.declarative_dev_advice))
    facts.extend((f"별도 연구 · {item.target}", item.note()) for item in report.alternative_results)
    reusable = bool(report.prediction_template and (
        approved and code in {"deploy_ml", "deploy_rule"} and report.prediction_command
        or code == "pending_operations" and scored and report.prediction_guidance))
    return _Brief(title, status, approved, facts, headline, scope, values, unit, metric, errors, context,
                  warning, action, reusable, question, purpose, findings)


def _illustration() -> str:
    """Use the same illustration for every task."""
    picture = """
        <circle cx="192" cy="54" r="35" fill="#ffcb66"/>
        <g transform="rotate(9 130 78)">
          <rect x="90" y="22" width="96" height="123" rx="10" fill="#78cabc" stroke="#125952" stroke-width="2"/>
        </g>
        <g transform="rotate(-8 104 76)">
          <rect x="53" y="18" width="109" height="126" rx="9" fill="#fff" stroke="#10544d" stroke-width="2.5"/>
          <path d="M72 39h42" stroke="#0f625a" stroke-width="6" stroke-linecap="round"/>
          <path d="M73 53h64m-64 58h61m-61 13h43" stroke="#bbe2d9" stroke-width="4" stroke-linecap="round"/>
          <path d="M72 89l20-17 17 11 31-22" fill="none" stroke="#169482" stroke-width="5" stroke-linejoin="round"/>
        </g>
        <path d="M180 115l26 25" stroke="#0b4d4a" stroke-width="13" stroke-linecap="round"/>
        <circle cx="158" cy="95" r="32" fill="#c3eee4" fill-opacity=".94" stroke="#115d57" stroke-width="7"/>
        <path d="M145 95l10 10 18-21" fill="none" stroke="#0a7a6d" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M29 66l4 11 11 4-11 4-4 11-4-11-11-4 11-4zm177 8 3 9 9 3-9 3-3 9-3-9-9-3 9-3z" fill="#149581"/>"""
    return f'<svg class="art" viewBox="0 0 250 160" aria-hidden="true">{picture}</svg>'


_ICON_PATHS = {
    "예측 시점": "M21 12a9 9 0 11-18 0 9 9 0 0118 0M12 7v5l3 2",
    "참고한 정보": "M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4",
    "평가 기준": "M4 20h16M12 4v16M4 6h16M6 6l-4 8h8zM18 6l-4 8h8z",
    "확인할 점": "M21 12a9 9 0 11-18 0 9 9 0 0118 0M12 11v5m0-9v.1",
    "다음 단계": "M3 12h17m-6-6 6 6-6 6",
    "입력 양식": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
}


def _icon(label: str) -> str:
    path = _ICON_PATHS.get(label, "M3 12l6 6L21 6")
    return (f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true" '
            f'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{path}"/></svg>')


_GUIDE_ART = """<svg class="art" viewBox="0 0 220 180" aria-hidden="true">
    <circle cx="110" cy="94" r="79" fill="#d6e4f6"/>
    <path d="M172 19v16m-8-8h16m-149 84v14m-7-7h14" fill="none" stroke="#486795" stroke-width="2.8" stroke-linecap="round"/>
    <rect x="49" y="23" width="115" height="141" rx="11" fill="#76a9d4" stroke="#163f60" stroke-width="2.6"/>
    <rect x="59" y="32" width="95" height="122" rx="5" fill="#fff" stroke="#163f60" stroke-width="2.2"/>
    <rect x="82" y="15" width="49" height="24" rx="6" fill="#ffcb66" stroke="#163f60" stroke-width="2.5"/>
    <path d="M99 27h15" stroke="#163f60" stroke-width="3" stroke-linecap="round"/>
    <path d="M74 63l5 5 9-12m-14 34 5 5 9-12m-14 34 5 5 9-12" stroke="#087a6b" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
    <path d="M101 63h39m-39 27h32m-32 27h24" stroke="#436999" stroke-width="5" stroke-linecap="round"/>
    <circle cx="160" cy="127" r="33" fill="#08796b" stroke="#12474c" stroke-width="2.6"/>
    <path d="M145 127l10 10 20-22" fill="none" stroke="#fff" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>
  </svg>"""


_CSS = """
:root{--ink:#123239;--text:#355059;--muted:#546b72;--teal:#007568;--mint:#e3f6ef;--line:#dbe6e6;--blue:#3a5d9d}
*{box-sizing:border-box}
body{margin:0;background:#e9eff0;color:var(--ink);font:16px/1.62 "Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;letter-spacing:-.033em;font-variant-numeric:tabular-nums;word-break:keep-all}
h1,h2,h3,dl,dd,p,ol{margin:0;padding:0}
article{width:210mm;min-height:296.6mm;background:white;margin:30px auto;box-shadow:0 10px 40px #1a424a12;padding:44px 56px 34px;display:flex;flex-direction:column}
.mast,header,footer,.brand,.blocktitle,.keyvalue,.tag,.step,.rule{display:flex;align-items:center}
.mast,footer,.blocktitle,.keyvalue,header{justify-content:space-between}
.mast{font-size:15px;color:var(--muted);padding-bottom:27px}
.brand{gap:10px;font-size:17px;font-weight:750;color:var(--ink)}
.mast b{font-weight:650}
.mast span{color:#91a3a6;margin:0 10px}
header{padding:28px 30px 30px 32px;min-height:240px;background:var(--mint);border-radius:19px;gap:5px}
.art{flex:0 0 32%;width:32%;max-height:165px}
.tag{gap:8px;color:#00665c;font-weight:700;font-size:15px;margin-bottom:11px}
.tag::before{content:'';border-radius:50%;height:8px;width:8px;background:#008172}
h1{font-size:36px;font-weight:790;letter-spacing:-.058em;line-height:1.27}
header p{font-size:17px;line-height:1.58;margin-top:12px;color:#284f51}
section{margin:34px 2px 0}
h2{font-size:25px;line-height:1.38;letter-spacing:-.05em;font-weight:740}
.blocktitle{align-items:baseline;flex-wrap:wrap;gap:5px}
.blocktitle span{font-size:14px;color:var(--muted)}
.intro{margin:9px 0 14px;color:var(--text);font-size:16px}
h1{text-wrap:balance}
article,dd,header p,h1,h2,.step p{overflow-wrap:anywhere}
em{font-style:normal;color:var(--teal)}
.hold .tag,.hold em{color:#984813}
.hold .tag::before{background:#d4761e}
.hold header{background:#fff4e2}
.findings{margin-top:18px;display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:16px}
.finding{background:#f1f8f6;border-radius:15px;padding:18px 21px;line-height:1.5}
.finding p{font-size:16px;color:var(--text);font-weight:570}
.finding strong{display:block;font-size:16px;letter-spacing:-.04em}
.finding em{font-size:30px;letter-spacing:-.052em;white-space:nowrap}
.finding svg,.marks{margin-top:14px;width:100%;display:block}
.marks{display:grid;grid-template-columns:repeat(20,1fr);gap:3.5px}
.marks i{aspect-ratio:1;border-radius:25%;background:#ccdedd}
.marks i.hit{background:var(--teal)}
.finding:nth-child(2){background:#f2f5fc}
.finding:nth-child(2) em{color:var(--blue)}
.finding:nth-child(2) i.hit{background:#4467a8}
.finding small{display:block;font-size:14.5px;color:var(--muted);margin-top:13px}
figure{margin-top:21px;display:grid;gap:17px}
.bar{display:grid;grid-template-columns:minmax(102px,26%) minmax(0,1fr) minmax(115px,auto);align-items:center;gap:18px}
.bar span{color:var(--muted);line-height:1.4;font-size:15px;font-weight:600;text-wrap:balance}
.bar strong{font-size:19px;line-height:1.3;text-align:right}
.bar:last-child strong{color:var(--teal)}
.track,.track i{height:14px;border-radius:4px;background:#edf2f2}
.track i{display:block;background:#8da6af}
.bar:nth-child(2) i{background:#637f91}
.bar:last-child i{background:#008576}
.hold .bar:last-child i{background:#526f7b}
.context{margin-top:18px;color:var(--muted);font-size:16px;line-height:1.6}
table{border-collapse:collapse;width:100%;margin:16px 0 0;table-layout:fixed}
th,td{padding:10px 6px;text-align:right}
th:first-child{text-align:left}
thead{font-size:14px;color:var(--muted)}
thead th{font-weight:600}
tbody tr{border-top:1px solid var(--line)}
td{font-weight:600}
.less{color:#007064}
.more{color:#a3470d}
.keyvalue{min-height:61px;border-top:1px solid var(--line);font-weight:550;padding:0 2px;font-size:17px;gap:8px}
.keyvalue:last-child{border-bottom:1px solid var(--line)}
.keyvalue dd{font-weight:760;font-size:21px;letter-spacing:-.04em}
.takeaway{margin-top:27px;background:#f1f7f6;padding:18px 19px;font-weight:570;font-size:16.5px;border-radius:12px;color:#224b4b}
.example{color:#365e98;font-size:14px;font-weight:700;letter-spacing:-.02em;margin-right:10px;padding:4px 10px;background:#edf3fa;border-radius:6px;vertical-align:3px}
footer{margin-top:auto;padding-top:24px;font-size:13px;color:var(--muted);letter-spacing:-.01em}
footer b{font-size:14px;color:var(--teal);margin-right:5px}
footer span:last-child{letter-spacing:.03em}
.guide header{background:#edf3fa}
.guide .tag{color:#385e95}
.guide .tag:before{background:#4c70ab}
.guide header p{color:#304961}
.guide .art{flex-basis:29%;width:29%}
.guide h1{font-size:33px}
.guide section{margin-top:34px}
ol{list-style:none;margin-top:18px}
.step{align-items:flex-start;gap:18px;position:relative;padding-bottom:24px}
.step:last-child{padding-bottom:0}
.step:not(:last-child):before{content:'';position:absolute;top:37px;bottom:3px;left:17px;border-left:1.5px dashed #a8cec6}
.num{background:#e0f3ee;border-radius:50%;width:35px;line-height:35px;flex-shrink:0;text-align:center;color:#00685e;font-weight:750;font-size:17px}
h3{font-weight:700;font-size:19px;letter-spacing:-.039em;line-height:1.55}
.step p,.rule p{color:var(--text);margin-top:4px;font-size:16.5px;line-height:1.6}
.rule{padding:21px 24px;gap:16px;align-items:flex-start;background:#fff6e8;border-radius:14px}
.rule svg{color:#995016;flex:none;margin-top:3px}
.rule h3{color:#814415}
.rule p{color:#684729}
.keyvalue dd{white-space:nowrap}
.conditions{margin:25px 2px 0;display:grid;gap:10px;padding-top:19px;border-top:1px solid var(--line)}
.row,dt,.download{display:flex;align-items:center;gap:10px}
.row{align-items:flex-start;gap:14px}
dt{min-width:124px;font-weight:650}
dt svg{color:var(--teal);flex:none}
.row dd{color:var(--text)}
.print-summary{display:none}
.rule{margin-top:26px}
.reuse{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin-top:20px;font-size:14px;color:var(--muted)}
.download{justify-content:center;gap:8px;padding:10px 17px;margin-left:auto;width:max-content;border-radius:8px;font-weight:700;
    text-decoration:none;color:white;background:var(--teal);font-size:15px}
.download:hover,.download:focus-visible{background:#00594e}
@page{size:A4;margin:0}
@media print{
 *{-webkit-print-color-adjust:exact;print-color-adjust:exact}
 body{background:white}
 article{margin:0;box-shadow:none;break-after:page}
 article:last-child{break-after:auto}
 .reuse,.full-text{display:none}
 .print-summary{display:inline}
 .compact{font-size:15px;padding:34px 50px 25px}
 .compact header{min-height:180px;padding:20px 26px}
 .compact header p,.compact .step p,.compact .rule p,.compact .context{font-size:15px;line-height:1.5}
 .compact h1{font-size:27px}
 .compact h2{font-size:22px}
 .compact .art{max-height:128px}
 .compact .conditions{gap:6px;margin-top:16px;padding-top:14px}
 .compact section,.compact .rule,.compact .takeaway{margin-top:18px}
 .compact .step{padding-bottom:15px}
 .compact .step:last-child{padding-bottom:0}
 .compact .keyvalue{min-height:48px}
}
@media screen and (max-width:800px){
 article{width:100%;padding:30px 5vw;min-height:0;margin:0 auto 15px}
 header{min-height:0;padding:25px 5vw}
 .finding{padding:15px}
 h1,.guide h1{font-size:clamp(25px,4vw,33px)}
 .mast{font-size:13px}.brand{font-size:15px}
}
@media screen and (max-width:640px){
 .mast span,.mast b,.art{display:none}
 h2{font-size:22px}
 section,.guide section{margin-top:25px}
 .keyvalue{font-size:15px}
 .keyvalue dd{font-size:17px}
 .step{gap:12px}
 .rule{gap:10px;padding:17px}
 .step p,.rule p,.intro{font-size:16px}
 .row{display:block}dt{margin-bottom:4px}
 .bar{grid-template-columns:1fr auto;gap:7px}
 .track{grid-column:1/-1;grid-row:2}
 th,td{padding:9px 3px;font-size:13px}
 .download{width:100%}
}
"""


def _caption(brief: _Brief) -> str:
    if brief.findings:
        return "과거 기록으로 본 결과"
    if brief.errors:
        return "실수 유형별 비교"
    if not brief.values:
        return "검토 결과"
    return _MEASURES.get(brief.metric) or _short(brief.metric) or "예측 성능"


def _error_rows(brief: _Brief) -> list[list[str]]:
    rows = [["구분", brief.values[0][0], brief.values[-1][0], "변화"]]
    for item in brief.errors:
        delta = int(item.model_value - item.baseline_value)
        change = f"{abs(delta):,}건 {'증가' if delta > 0 else '감소'}" if delta else "같음"
        rows.append(["놓친 건수" if item.label == "놓친 건수" else "잘못 고른 건수", f"{item.baseline_value:,.0f}건",
                     f"{item.model_value:,.0f}건", change])
    return rows


def _chart(brief: _Brief) -> str:
    if not brief.values:
        return ""
    if brief.findings:
        panels = []
        for item in brief.findings:
            if item.per_hundred:
                count = round(item.ratio * 100)
                marks = '<i class="hit"></i>' * count + '<i></i>' * (100 - count)
                graphic = f'<div class="marks" aria-hidden="true">{marks}</div>'
            else:
                color = "#4467a8" if item is brief.findings[-1] else "#007568"
                graphic = (f'<svg viewBox="0 0 100 6" aria-hidden="true"><rect width="100" height="6" rx="2" fill="#d0dbdf"/>'
                           f'<rect width="{item.ratio * 100:.4f}" height="6" rx="2" fill="{color}"/></svg>')
            detail = ""
            if item.per_hundred:
                other = "놓쳤습니다" if "찾아냈" in item.outcome else (
                    "취소되지 않았습니다" if "취소" in item.outcome else "실제로 일어나지 않았습니다"
                )
                detail = f"<small>나머지 약 {100 - count}건은 {other}.</small>"
            panels.append(f'<div class="finding"><p>{escape(item.group)}</p>'
                          f'<strong><em>{escape(item.amount)}</em>{escape(item.outcome)}</strong>{graphic}{detail}</div>')
        return '<div class="findings">' + "".join(panels) + '</div>'
    if brief.errors:
        headings, *rows = _error_rows(brief)
        cells = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
        body = ""
        for label, before, after, change in rows:
            tone = "more" if change.endswith("증가") else "less" if change.endswith("감소") else ""
            body += (f'<tr><th scope="row">{label}</th><td>{before}</td><td>{after}</td>'
                     f'<td class="{tone}">{change}</td></tr>')
        return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"
    maximum = max(value for _, value in brief.values)
    bars = []
    for method, value in brief.values:
        width = 100 * value / maximum if maximum > 0 and value > 0 else 0
        amount = _amount(value, brief.unit, brief.metric)
        bars.append(f'<div class="bar"><span>{escape(method)}</span>'
                    f'<div class="track" aria-hidden="true"><i style="width:{width:.4f}%"></i></div>'
                    f'<strong>{escape(amount)}</strong></div>')
    return '<figure aria-label="평가 결과">' + "".join(bars) + "</figure>"


def _comparison_html(brief: _Brief) -> str:
    """Only show a change in counts when both methods scored the same population."""
    context = f'<p class="context">{escape(brief.context)}</p>' if brief.context else ""
    if not brief.findings or not brief.errors or "성능 하락" in brief.context:
        return context
    reference = brief.values[0][0]
    missed, extra = brief.errors
    changes = (
        ("실제 대상을 찾아낸 건수",
         int(missed.baseline_value - missed.model_value)),
        ("잘못 고른 건수",
         int(extra.model_value - extra.baseline_value)),
    )
    rows = []
    for index, (label, delta) in enumerate(changes):
        tone = "less" if (delta > 0) == (index == 0) else "more"
        amount = f"{abs(delta):,}건 {'더 많음' if delta > 0 else '더 적음'}" if delta else "같음"
        rows.append(f'<div class="keyvalue"><dt>{label}</dt><dd class="{tone if delta else ""}">{amount}</dd></div>')
    return (f'<section><h2>비교 기준과 얼마나 달랐나요?</h2>'
            f'<p class="intro">같은 자료에 {escape(reference)}만 적용했을 때와 비교했습니다.</p>'
            f'<dl>{"".join(rows)}</dl></section>')


def _guide(report: CustomerFeedbackReport, brief: _Brief) -> tuple[str, str, list[tuple[str, str]]]:
    """Compose the same interpretation and three steps for print, screen and text."""
    if not brief.approved:
        if report.recommendation_code == "assessment_recorded":
            return "", "평가 기록 확인 방법", [
                ("측정한 범위를 확인하세요.", "등록한 평가 자료와 비교 기준에 해당하는 결과입니다."),
                ("예측 가능 범위를 확인하세요.", "제공되는 예측은 평가 때 사용한 동일한 고정 모델과 입력 열에 한합니다."),
                ("업무 적용 여부는 별도로 검토하세요.", "이미 수행한 최종 평가는 변경하거나 반복하지 않습니다. 실제 사용 조건은 따로 검토하세요."),
            ]
        if report.recommendation_code == "pending_operations":
            if brief.reuse:
                return "", "예측값을 참고하는 방법", [
                    ("예측을 확인하세요.", "앱에서 예측한 값을 기존 방식의 결과와 나란히 살펴보세요."),
                    ("실제 결과와 비교하세요.", "평소대로 업무를 진행하고 실제 결과와 예측의 차이를 기록하세요."),
                    ("업무에 반영하기 전에", "확인할 점을 검토한 뒤 적용 범위를 정하세요."),
                ]
            return "", "업무에 적용하기 전에", [
                ("결과의 범위를 확인하세요.", "점수는 과거 자료에서 계산한 예측 성능입니다."),
                ("실제 업무 조건을 확인하세요.", "예측할 때 필요한 정보가 그 시점에 준비되는지 점검하세요."),
                ("적용 여부를 다시 검토하세요.", "확인한 조건에 맞춰 다시 검증한 뒤 업무에 쓸지 결정하세요."),
            ]
        if report.recommendation_code == "search_only":
            return "", "업무에 적용하기 전에", [
                ("기존 업무 절차를 유지하세요.", "이번 비교에는 예측 방법을 고르는 데 쓴 자료가 포함됐습니다."),
                ("예측 시점을 확인하세요.", "그때 실제로 알 수 있었던 정보만 사용했는지 점검하세요."),
                ("독립 평가를 진행하세요.", "연구에 사용하지 않은 자료에서 같은 기준으로 한 번 확인하세요."),
            ]
        if report.recommendation_code in _CONSULTATION:
            return "", "상담 후 준비할 일", [
                ("상담에서 정한 범위를 확인하세요.", "원하는 업무와 지금 가진 자료로 확인할 수 있는 범위를 구분하세요."),
                ("필요한 자료를 점검하세요.", "판단할 때 알 수 있는 정보와 나중에 확정되는 결과를 나누어 기록하세요."),
                ("결과를 확인할 방법을 정하세요.", "평소 방식과 비교할 기준을 정하고 실제 결과를 모아 주세요."),
            ]
        return "", "다시 시작하기 전에", [
            ("기존 업무 절차를 유지하세요.", "검증을 마치고 사용 조건을 확인할 때까지 이번 결과로 결정을 바꾸지 마세요."),
            ("준비 상태를 점검하세요.", "확인할 점에 적힌 문제가 해결됐는지 살펴보세요."),
            ("같은 기준으로 다시 확인하세요.", "처음에 정한 평가 기준을 통과했는지 새 보고서에서 확인하세요."),
        ]
    narrative = report.narrative
    if narrative:
        takeaway = narrative.takeaway
        steps = [narrative.prepare, narrative.record, narrative.compare]
    else:
        takeaway = "과거 자료에서 얻은 결과가 새 자료에서도 이어지는지 확인하세요."
        steps = [
            "업무를 결정하는 시점에 알 수 있는 정보만 준비하세요.",
            "평소대로 업무를 진행하며 같은 대상에 대한 기존 판단과 이번 결과를 따로 적어 두세요.",
            "실제 결과가 확정되면 어떤 방식에서 중요한 실수가 더 적었는지 비교하세요.",
        ]
    labels = ("입력 자료 준비", "평소 방식과 함께 기록", "실제 결과와 비교")
    return takeaway, "새 자료로 확인하는 방법", list(zip(labels, steps))


def render_customer_report_html(report: CustomerFeedbackReport, *, template_available: bool = False) -> str:
    """Render two self-contained A4 sheets with no scripts or external assets."""
    report = CustomerFeedbackReport.model_validate(report.model_dump(mode="json"))
    brief = _brief(report)
    takeaway, guide_title, steps = _guide(report, brief)
    try:
        day = datetime.strptime(report.generated_at, "%Y-%m-%d %H:%M UTC").replace(tzinfo=UTC).astimezone()
        issued = f"　·　{day.year}년 {day.month}월 {day.day}일"
    except ValueError:
        issued = ""
    category = "상담 결과" if report.recommendation_code in _CONSULTATION else "예측 결과 보고서"
    title = escape(brief.title)
    question = escape(brief.question or brief.title)
    purpose = f'<p>{escape(brief.purpose)}</p>' if brief.purpose else ""

    def mast(label: str) -> str:
        topic = f"{title}<span>／</span>" if len(brief.title) <= 25 else ""
        return f"""<div class="mast"><div class="brand">
<svg width="25" height="25" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="7" fill="#007568"/>
<path d="M7 18v-3m6 3V8m6 10v-6" fill="none" stroke="white" stroke-width="3" stroke-linecap="round"/></svg>
{category}</div><div>{topic}<b>{label}</b></div></div>"""

    def footer(page: int) -> str:
        return f'<footer><span>AutoML Studio{issued}</span><span><b>0{page}</b> / 02</span></footer>'

    def consultation_text(text: str) -> str:
        # Consultation notes may span many paragraphs. Keep them in the HTML and
        # print only complete statements so a qualification is never cut in half.
        if len(text) <= 180 or (report.recommendation_code not in _CONSULTATION and not report.deployment_conditions):
            return escape(text)
        sentences = re.split(r"(?<=[.!?])\s+|\s+·\s+", text)
        summary = ""
        for sentence in sentences:
            if len(summary) + len(sentence) > 138:
                break
            summary += sentence + " "
        return (f'<span class="full-text">{escape(text)}</span>'
                f'<span class="print-summary">{escape(summary)}전체 내용은 HTML 보고서에서 확인하세요.</span>')

    facts = "".join(f'<div class="row"><dt>{_icon(label)}{escape(label)}</dt><dd>{consultation_text(text)}</dd></div>'
                    for label, text in brief.facts if text)
    conditions = f'<dl class="conditions">{facts}</dl>' if facts else ""
    interpretation = f'<p class="takeaway">{escape(takeaway)}</p>' if takeaway else ""
    download = ""
    if brief.reuse and template_available and report.prediction_template == "08_report/input_template.csv":
        download = ('<div class="reuse">입력 양식에 새 자료를 채워 예측할 수 있습니다.'
                    '<a class="download" href="input_template.csv" download>'
                    f'{_icon("입력 양식")}새 자료 입력 양식 받기</a></div>')
    headline = escape(brief.headline)
    if brief.approved and brief.metric == "mae" and brief.values:
        result = escape(_amount(brief.values[-1][1], brief.unit, brief.metric))
        headline = headline.replace(result, f"<em>{result}</em>", 1)
    elif brief.approved and brief.headline.endswith(("줄었습니다", "늘었습니다")):
        headline = re.sub(r"[\d,.]+(?:분 \d+초|[가-힣/%]+)?(?= (?:줄|늘)었습니다)", r"<em>\g<0></em>", headline)
    caption = "" if brief.findings else f'<div class="tag">{escape(_caption(brief))}</div>'
    scope = f'<span>{escape(brief.scope)}</span>' if brief.scope else ""
    caution = "새 자료로 먼저 확인하세요" if brief.approved else "사용을 보류해 주세요"
    if not brief.approved and brief.reuse:
        caution = "업무에 적용하기 전 확인할 점"
    if report.recommendation_code in _CONSULTATION:
        caution = "상담에서 확인한 범위"
    if report.recommendation_code == "assessment_recorded":
        caution = "결과의 범위를 확인하세요"
    warning = brief.warning or ("현장에서의 효과는 따로 확인해야 합니다." if brief.approved else brief.headline)
    guide = "".join(
        f'<li class="step"><span class="num">{index}</span><div><h3>{escape(label)}</h3><p>{escape(text)}</p></div></li>'
        for index, (label, text) in enumerate(steps, 1)
    )
    # Keep the agreed use, timing and main limitation ahead of the scores.
    timing = next((value for label, value in brief.facts if label == "예측 시점"), "")
    caution_text = next((part for part in re.split(r"(?<=\.)\s+|\s+·\s+", warning)
                         if _short(part, 96)), "")
    if caution_text:
        warning = warning.replace(caution_text, "", 1).strip(" ·") or brief.action
    else:
        caution_text = "사용 조건을 확인하기 전에는 기존 절차를 유지하세요."
    lead = " · ".join(filter(None, (timing, caution_text)))
    later = bool(brief.findings)
    fact_size = sum(len(value) for _, value in brief.facts)
    compact_first = len(brief.title) > 36 or len(brief.context) > 100 or (not later and fact_size > 120)
    compact_second = (later and (len(brief.facts) > 3 or fact_size > 112)) or len(warning) > 85
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="template-version" content="{TEMPLATE_VERSION}">
<meta name="evidence-sha256" content="{canonical_sha256(report.model_dump(mode="json"))}">
<title>{title} · {category}</title>
<style>{_CSS}</style>
</head>
<body><main class="{'ready' if brief.approved else 'hold'}">
<article class="summary{' compact' if compact_first else ''}">
{mast("결과 요약")}
<header><div><div class="tag">{escape(brief.status)}</div><h1>{question}</h1>{purpose}</div>{_illustration()}</header>
<p class="intro">{escape(lead)}</p>
<section>{caption}<div class="blocktitle"><h2>{headline}</h2>{scope}</div>{_chart(brief)}</section>
{_comparison_html(brief)}{'' if later else conditions}{interpretation}
{footer(1)}
</article>
<article class="guide{' compact' if compact_second else ''}">
{mast("활용 안내" if brief.approved else "확인 안내")}
<header><div><div class="tag">확인할 점</div><h1>{caution}</h1><p>{consultation_text(warning)}</p></div>{_GUIDE_ART}</header>
<section><h2><span class="example">{'활용 예시' if brief.approved else '준비 사항'}</span>{guide_title}</h2><ol>{guide}</ol></section>
{conditions if later else ''}
<div class="rule">{_icon("확인할 점")}<div><h3>다음 단계</h3><p>{escape(brief.action)}</p></div></div>
{download}{footer(2)}
</article>
</main></body></html>
"""


def render_customer_report_markdown(report: CustomerFeedbackReport) -> str:
    """Use the same customer text and measurements as the illustrated report."""
    report = CustomerFeedbackReport.model_validate(report.model_dump(mode="json"))
    brief = _brief(report)
    takeaway, guide_title, steps = _guide(report, brief)
    lines = [f"# {_markdown_text(brief.question or brief.title)}", "", f"**{brief.status}**", ""]
    if brief.purpose:
        lines.extend([_markdown_text(brief.purpose), ""])
    timing = next((value for label, value in brief.facts if label == "예측 시점"), "")
    if timing:
        lines.extend([f"**예측 시점** · {_markdown_text(timing)}", ""])
    if brief.warning:
        lines.extend([f"**확인할 점** · {_markdown_text(brief.warning)}", ""])
    lines.extend([f"## {_markdown_text(brief.headline)}", ""])
    if brief.findings:
        lines.extend([_markdown_text(brief.scope), ""])
        lines.extend(f"- {item.group} **{item.amount}**{item.outcome}." for item in brief.findings)
        lines.append("")
    elif brief.values:
        lines.extend([_markdown_text(brief.scope), ""])
        if brief.errors:
            rows = _error_rows(brief)
        else:
            rows = [["방법", _caption(brief)], *[
                [method, _amount(value, brief.unit, brief.metric)] for method, value in brief.values
            ]]
        for index, cells in enumerate(rows):
            lines.append("| " + " | ".join(_markdown_text(text) for text in cells) + " |")
            if index == 0:
                lines.append("| --- |" + " ---: |" * (len(cells) - 1))
        lines.append("")
    if brief.context:
        lines.extend([_markdown_text(brief.context), ""])
    if takeaway:
        lines.extend([_markdown_text(takeaway), ""])
    lines.extend(["---", "", f"**{guide_title}**", ""])
    for index, (label, text) in enumerate(steps, 1):
        lines.append(f"{index}. **{_markdown_text(label)}** · {_markdown_text(text)}")
    lines.append("")
    if brief.facts:
        lines.extend(f"- **{_markdown_text(label)}** · {_markdown_text(value)}" for label, value in brief.facts if label != "예측 시점")
        lines.append("")
    lines.append(f"**다음 단계** · {_markdown_text(brief.action)}")
    return "\n".join(lines) + "\n"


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
    html = ""
    if html_path is not None or pdf_path is not None:
        html = render_customer_report_html(
            report, template_available=bool(html_path and Path(html_path).with_name("input_template.csv").is_file()),
        )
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
