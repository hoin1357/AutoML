"""Read-only app-owned assessment publication and scoped frozen prediction.

Only the trusted host may assemble these inputs from its existing pins and
committed aggregate receipts. Neither a research response nor a user upload
is authority for a manifest, binding, custody store or result. This is not
the stock report/finalization route and cannot publish official evaluations.
There are deliberately no source paths, labels, decryption keys, training
data, fitting calls, evaluator calls or reservation changes in this adapter.

A host can retain the exact receipt bytes + already-frozen artifacts and
revalidate these independently on report/template/prediction requests. The
sealed source need not be mounted. Native app-owned final measurements are
distinct from synthetic fixtures. Neither implies provider authentication,
external custodian isolation or deployment authorization.
"""
from dataclasses import dataclass
import csv
import io
import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.contracts.common import Contract, SHA256, canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import declarative_judge as judge
from harness.model_lab.declarative_dev import MAX_ROWS
from harness.model_lab.declarative_frozen import predict_frozen, read_frozen_manifest
from harness.model_lab.declarative_baseline import read_baseline_manifest
from harness.model_lab._referee_data import parse_recipe
from harness.model_lab._referee_metrics import objective_for, lower_is_better
from harness.model_lab.declarative_sealed_receiver import (
    SealedFixtureFinalBinding, AppOwnedJudgeManifest, AppOwnedFinalBinding, _RESULT_SCHEMA,
    CombinedAppOwnedJudgeManifest, CombinedAppOwnedFinalBinding, _combined_receipt_fields,
    _app_confirmation_base, _verify_app_authority,
)
from .customer_report import (
    CustomerFeedbackReport, MetricComparisonItem, humanize_metric,
    render_customer_report_html, render_customer_report_markdown,
)


@dataclass(frozen=True)
class FixtureReportInputs:
    """Host-supplied, immutable publication inputs; never accept from HTTP clients."""

    manifest: judge.SyntheticJudgeManifest
    approved_manifest_sha256: str
    custody: CustodyContext
    confirmation_ledger: CustodyLedger
    recipe_bytes: bytes
    model_bytes: bytes
    baseline_bytes: bytes | None
    confirmation_receipt: bytes
    final_receipt: bytes
    sealed_binding: SealedFixtureFinalBinding | None = None
    approved_final_binding_sha256: str | None = None


@dataclass(frozen=True)
class AppAssessmentReportInputs:
    """Trusted server-owned evaluator directory; never accepted as browser data."""

    state_dir: Path
    registry: AssessmentHostRegistry
    project_id: str


@dataclass(frozen=True)
class FixtureMeasurement:
    rows: int
    score: float
    baseline_score: float | None
    baseline_gain: float | None
    absolute_passed: bool
    baseline_gain_passed: bool | None
    passed: bool


@dataclass(frozen=True)
class FixtureAssessmentEvidence:
    # These flags are not stock evaluator state or deployment authorization.
    fixture_only: Literal[True]
    synthetic: Literal[True]
    official_evaluation: Literal[False]
    provider_verified: Literal[False]
    manifest_sha256: str
    sealed_binding_sha256: str | None
    confirmation_receipt_sha256: str
    final_receipt_sha256: str
    candidate_id: str | None
    experiment_sha256: str
    model_sha256: str
    estimator_id: str
    training_objective: str
    metric_id: str
    lower_is_better: bool
    baseline_id: str | None
    baseline_rule_id: str | None
    baseline_sha256: str | None
    registered_gate: tuple[tuple[str, float], ...]
    confirmation: FixtureMeasurement
    final: FixtureMeasurement

    @property
    def fixture_prediction_available(self):
        return self.fixture_only and self.final.passed

    @property
    def prediction_available(self):
        return self.final.passed


@dataclass(frozen=True)
class AppAssessmentEvidence(FixtureAssessmentEvidence):
    """Native app-evaluator result, not stock QUALIFIED or deployment status."""

    fixture_only: bool
    synthetic: bool
    official_evaluation: bool
    custody_mode: Literal["app_owned_process"] = "app_owned_process"


@dataclass(frozen=True, kw_only=True)
class CombinedAppAssessmentEvidence(AppAssessmentEvidence):
    """Verified same-source outer-slice result, never a separate publisher test."""

    assessment_source_kind: Literal["combined-source-derived"] = "combined-source-derived"
    derivation_sha256: str
    full_source_rows: int
    development_source_rows: int
    outer_holdout_rows: int


class FixturePredictionResult(Contract):
    fixture_only: Literal[True] = True
    synthetic: Literal[True] = True
    official_evaluation: Literal[False] = False
    provider_verified: Literal[False] = False
    schema_version: Literal["synthetic-frozen-prediction.v1"] = "synthetic-frozen-prediction.v1"
    final_receipt_sha256: SHA256
    model_sha256: SHA256
    prediction_kind: Literal["numeric_value", "positive_class_probability", "class_probabilities"]
    # Values remain in frozen model order. No invented threshold/class policy.
    class_order: list[str | int | float | bool]
    predictions: list[float] | list[list[float]]


class AppAssessmentPredictionResult(Contract):
    fixture_only: bool
    synthetic: bool
    official_evaluation: bool
    provider_verified: Literal[False] = False
    schema_version: Literal["app-owned-frozen-prediction.v1"] = "app-owned-frozen-prediction.v1"
    final_receipt_sha256: SHA256
    model_sha256: SHA256
    prediction_kind: Literal["numeric_value", "positive_class_probability", "class_probabilities"]
    class_order: list[str | int | float | bool]
    predictions: list[float] | list[list[float]]

    @model_validator(mode="after")
    def matching_scope(self):
        if self.synthetic != self.fixture_only or self.official_evaluation == self.fixture_only:
            raise ValueError("Native app prediction must preserve the committed evaluation scope.")
        return self


class CombinedAppAssessmentPredictionResult(AppAssessmentPredictionResult):
    schema_version: Literal["app-owned-combined-frozen-prediction.v2"] = "app-owned-combined-frozen-prediction.v2"
    assessment_source_kind: Literal["combined-source-derived"] = "combined-source-derived"
    derivation_sha256: SHA256


def _committed(raw, ledger, frozen):
    state = ledger.state(frozen)
    if (type(raw) is not bytes or not 0 < len(raw) <= judge._MAX_RECEIPT
            or state != LedgerState("committed", sha256(raw))):
        raise ValueError("Require the exact durable ledger-committed aggregate receipt.")
    parsed = _llm_json.loads(raw)
    if type(parsed) is not dict:
        raise ValueError("Invalid aggregate receipt.")
    return parsed, state.result_sha256


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid aggregate score.")
    return float(value)


def _check_fields(receipt, fixed):
    if set(receipt) != set(fixed) or any(
        type(receipt[k]) is not type(v) or receipt[k] != v for k, v in fixed.items()
    ):
        raise ValueError("Aggregate receipt differs from its expected schema, binding or gate results.")


def _check_measurement(receipt, fixed, recipe, objective, minimize, *, comparison, final, sealed=False):
    rows = receipt.get("rows")
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError("Invalid aggregate evaluation population.")
    raw_score = receipt.get("score")
    score = _number(raw_score)
    absolute = judge._passes(recipe, score, minimize)
    expected = {**fixed, "rows": rows, "score": raw_score}
    baseline = gain = gain_passed = None
    if comparison:
        raw_baseline, raw_gain = receipt.get("baseline_score"), receipt.get("baseline_gain")
        baseline = _number(raw_baseline)
        _number(raw_gain)
        gain, gain_passed = judge._gain_and_gate(recipe, objective, score, baseline)
        if raw_gain != gain:
            raise ValueError("Aggregate comparative gain differs from the registered metric direction.")
        expected.update(baseline_score=raw_baseline, baseline_gain=raw_gain, baseline_gain_passed=gain_passed)

    passed = absolute and (not comparison or (gain_passed and (not final or gain > 0)))
    if final:
        if comparison:
            expected.update(strict_baseline_improvement=gain > 0, comparative_passed=gain_passed and gain > 0)
        if comparison or sealed:
            expected.update(absolute_gate_passed=absolute, final_gate_passed=passed)
    else:
        expected["confirmation_passed"] = passed
    _check_fields(receipt, expected)
    return FixtureMeasurement(rows, score, baseline, gain, absolute, gain_passed, passed)


def _verified(inputs):
    if type(inputs) is not FixtureReportInputs:
        raise ValueError("Require trusted fixture publication inputs.")
    manifest = inputs.manifest
    recipe, info, objective, minimize = judge._validate_host(
        manifest, inputs.approved_manifest_sha256, inputs.custody, inputs.confirmation_ledger,
        inputs.recipe_bytes, inputs.model_bytes, inputs.baseline_bytes,
    )
    comparison = manifest.baseline_rule_id is not None
    confirmation_frozen = manifest._frozen("confirmation", manifest.digest())
    confirmation, conf_sha = _committed(inputs.confirmation_receipt, inputs.confirmation_ledger, confirmation_frozen)
    conf_fixed = judge._base_receipt(manifest, "confirmation", confirmation_frozen, inputs.confirmation_ledger, objective)
    confirmed = _check_measurement(confirmation, conf_fixed, recipe, objective, minimize,
                                   comparison=comparison, final=False)
    if not confirmed.passed:
        raise ValueError("Final assessment requires the exact passing committed Confirmation.")

    binding = inputs.sealed_binding
    if binding is None:
        if inputs.approved_final_binding_sha256 is not None:
            raise ValueError("A sealed binding pin requires an exact sealed binding.")
        # Older fixture coordinator: only model experiment digest is bound
        # here, never claim an unverified selected role candidate ID.
        final_frozen = manifest._frozen("holdout", manifest.digest())
        final_fixed = judge._base_receipt(manifest, "holdout", final_frozen, inputs.custody.ledger, objective)
        final_fixed["confirmation_receipt_sha256"] = conf_sha
    else:
        if (type(binding) is not SealedFixtureFinalBinding
                or binding.digest() != judge._digest(inputs.approved_final_binding_sha256)
                or binding.manifest_sha256 != manifest.digest()
                or binding.confirmation_receipt_sha256 != conf_sha
                or (binding.baseline_id is not None) != comparison):
            raise ValueError("Require exact approved sealed final binding and corresponding Confirmation.")
        final_frozen = binding.frozen(manifest)
        final_fixed = {"schema_version": _RESULT_SCHEMA, "phase": "holdout", "fixture_only": True,
            "synthetic": True, "official_evaluation": False, "provider_verified": False,
            "final_binding_sha256": binding.digest(), "frozen_manifest_sha256": manifest.digest(),
            "model_sha256": manifest.model_sha256,
            "custody_binding_sha256": inputs.custody.binding_sha256(final_frozen),
            "source_intake_receipt_sha256": binding.intake_receipt_sha256,
            "confirmation_receipt_sha256": conf_sha, "prefinal_choice_sha256": binding.prefinal_choice_sha256,
            "metric_id": objective.metric_id}
        if comparison:
            final_fixed.update(baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
                               baseline_decision_sha256=manifest.baseline_decision_sha256)
    result, result_sha = _committed(inputs.final_receipt, inputs.custody.ledger, final_frozen)
    measured = _check_measurement(result, final_fixed, recipe, objective, minimize,
                                  comparison=comparison, final=True, sealed=binding is not None)
    evidence = FixtureAssessmentEvidence(
        fixture_only=True, synthetic=True, official_evaluation=False, provider_verified=False,
        manifest_sha256=manifest.digest(), sealed_binding_sha256=binding.digest() if binding is not None else None,
        confirmation_receipt_sha256=conf_sha, final_receipt_sha256=result_sha,
        candidate_id=binding.candidate_id if binding is not None else None,
        experiment_sha256=manifest.binding.experiment_sha256, model_sha256=manifest.model_sha256,
        estimator_id=info["estimator_id"], training_objective=info["objective"],
        metric_id=objective.metric_id, lower_is_better=minimize,
        baseline_id=binding.baseline_id if binding is not None else None,
        baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
        registered_gate=tuple(sorted(recipe.gate.items())), confirmation=confirmed, final=measured,
    )
    return evidence, info


def read_fixture_assessment(inputs: FixtureReportInputs) -> FixtureAssessmentEvidence:
    """Read verified facts only, including a measured but failing final."""
    return _verified(inputs)[0]


def _verified_app(inputs):
    """Revalidate native app-owned metadata/aggregate receipts, never source data."""
    from harness.model_lab.app_evaluator_process import load_committed_app_evaluation
    if type(inputs) is not AppAssessmentReportInputs or type(inputs.registry) is not AssessmentHostRegistry:
        raise ValueError("Require trusted native publication inputs.")
    registry = inputs.registry
    claim = registry.claimed_for_publication(inputs.project_id)
    authority = claim.authority
    loaded = load_committed_app_evaluation(inputs.state_dir, registry, inputs.project_id)
    manifest, binding = loaded["manifest"], loaded["binding"]
    combined = type(manifest) is CombinedAppOwnedJudgeManifest
    if ((type(binding) is not CombinedAppOwnedFinalBinding) if combined else (
            type(manifest) is not AppOwnedJudgeManifest or type(binding) is not AppOwnedFinalBinding)):
        raise ValueError("Require exact native app evaluator receipt schema.")
    _verify_app_authority(manifest, authority, authority.receipt, binding=binding)
    _, confirm_ledger, final_ledger = registry._ledgers()
    custody = CustodyContext(final_ledger, manifest.family, manifest.edition, manifest.aliases,
                             manifest.holdout_alias_digests)
    # This is not the evaluator process and must not pretend to have the
    # evaluator-only environment pin. Validate the already committed immutable
    # artifacts without gaining any permission to score or open the source.
    document = _llm_json.loads(loaded["recipe_bytes"])
    if (sha256(loaded["recipe_bytes"]) != manifest.recipe_file_sha256
            or canonical_sha256(document) != manifest.binding.recipe_sha256):
        raise ValueError("Native registered recipe differs from its exact frozen binding.")
    recipe = parse_recipe(document)
    info = read_frozen_manifest(loaded["model_bytes"], manifest.model_sha256, manifest.binding)
    if info.get("transform_version") != getattr(authority, "feature_transform_version", None):
        raise ValueError("Stored feature transform differs from the admitted tool profile.")
    if info.get("transform_version") is not None:
        # Report raw input names and declared kinds only. Never project
        # learned categories, training medians, coefficients, or input rows.
        info["raw_input_kinds"] = [(name, recipe.column_types[name]) for name in info["feature_cols"]]
    if (recipe.task != info["task"] or not set(info["feature_cols"]) <= set(recipe.feature_cols)
            or (recipe.classes and list(recipe.classes) != info["classes"])):
        raise ValueError("Native frozen features, task or class order differ from admitted recipe.")
    if manifest.baseline_rule_id is not None:
        comparator = read_baseline_manifest(loaded["baseline_bytes"], manifest.baseline_sha256,
            manifest.binding, manifest.baseline_rule_id, manifest.baseline_decision_sha256)
        if any(comparator[key] != info[key] for key in ("task", "classes", "training_rows", "binding")):
            raise ValueError("Native comparator differs from exact frozen training binding.")
    elif loaded["baseline_bytes"] is not None:
        raise ValueError("Unexpected unregistered native comparator.")
    objective = objective_for(recipe)
    minimize = lower_is_better(objective)
    conf_frozen = manifest._frozen("confirmation", manifest.digest())
    conf, conf_sha = _committed(json_bytes(loaded["confirmation"]), confirm_ledger, conf_frozen)
    comparison = manifest.baseline_rule_id is not None
    confirmed = _check_measurement(conf, _app_confirmation_base(
        manifest, "confirmation", conf_frozen, confirm_ledger, objective),
        recipe, objective, minimize, comparison=comparison, final=False)
    if (not confirmed.passed or conf_sha != loaded["confirmation_receipt_sha256"]
            or conf_sha != binding.confirmation_receipt_sha256):
        raise ValueError("Native assessment requires matching passing committed Confirmation.")
    frozen = binding.frozen(manifest)
    final, final_sha = _committed(json_bytes(loaded["final"]), final_ledger, frozen)
    fixed = {"schema_version": "app-owned-sealed-final-receipt.v1", "phase": "holdout",
        "fixture_only": manifest.fixture_only, "synthetic": manifest.fixture_only,
        "official_evaluation": not manifest.fixture_only, "provider_verified": False,
        "authority_sha256": authority.authority_sha256, "custody_mode": "app_owned_process",
        "final_binding_sha256": binding.digest(), "frozen_manifest_sha256": manifest.digest(),
        "model_sha256": manifest.model_sha256, "custody_binding_sha256": custody.binding_sha256(frozen),
        "source_intake_receipt_sha256": authority.receipt.receipt_sha256,
        "confirmation_receipt_sha256": conf_sha, "prefinal_choice_sha256": binding.prefinal_choice_sha256,
        "metric_id": objective.metric_id}
    if comparison:
        fixed.update(baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
                     baseline_decision_sha256=manifest.baseline_decision_sha256)
    if combined:
        fixed.update(_combined_receipt_fields(manifest))
        fixed["schema_version"] = "app-owned-combined-final-receipt.v2"
    measured = _check_measurement(final, fixed, recipe, objective, minimize, comparison=comparison,
                                  final=True, sealed=True)
    if final_sha != loaded["receipt_sha256"]:
        raise ValueError("Native final receipt differs from its committed digest.")
    combined_fields = _combined_receipt_fields(manifest) if combined else {}
    if combined and (canonical_sha256(loaded["partition"]) != binding.partition_receipt_sha256
            or measured.rows != manifest.combined_derivation.holdout_rows
            or confirmed.rows != loaded["partition"]["confirmation_rows"]
            or loaded["partition"]["training_rows"] + confirmed.rows != manifest.combined_derivation.development_rows):
        raise ValueError("Committed combined assessment population differs from its exact outer/inner partition.")
    evidence = (CombinedAppAssessmentEvidence if combined else AppAssessmentEvidence)(
        fixture_only=manifest.fixture_only, synthetic=manifest.fixture_only,
        official_evaluation=not manifest.fixture_only, provider_verified=False,
        manifest_sha256=manifest.digest(), sealed_binding_sha256=binding.digest(),
        confirmation_receipt_sha256=conf_sha, final_receipt_sha256=final_sha,
        candidate_id=manifest.candidate_id, experiment_sha256=manifest.binding.experiment_sha256,
        model_sha256=manifest.model_sha256, estimator_id=info["estimator_id"], training_objective=info["objective"],
        metric_id=objective.metric_id, lower_is_better=minimize, baseline_id=manifest.baseline_id,
        baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
        registered_gate=tuple(sorted(recipe.gate.items())), confirmation=confirmed, final=measured,
        **combined_fields,
    )
    return evidence, info, loaded


def read_app_assessment(inputs: AppAssessmentReportInputs) -> AppAssessmentEvidence:
    return _verified_app(inputs)[0]


def build_fixture_customer_report(inputs: FixtureReportInputs) -> CustomerFeedbackReport:
    """Use the existing renderer's measured assessment presentation, not stock final state.

    The synthetic receipt is published in the dedicated facts; the ordinary
    report's holdout_scored, deployment and prediction-link fields remain
    disabled. Never persist this as a stock finalized report/checkpoint.
    """
    return _customer_report(read_fixture_assessment(inputs))


def build_app_customer_report(inputs: AppAssessmentReportInputs) -> CustomerFeedbackReport:
    facts, info, _ = _verified_app(inputs)
    return _customer_report(facts, raw_input_kinds=info.get("raw_input_kinds"))


def _customer_report(facts, *, raw_input_kinds=None):
    metric, _ = humanize_metric(facts.metric_id)
    model = {"linear_regularized": "정규화 선형 모델", "hist_gbdt": "히스토그램 그라디언트 부스팅"}[facts.estimator_id]
    loss = {"mse": "제곱오차", "mae": "절대오차", "logloss": "로그 손실"}[facts.training_objective]
    baseline = {"constant_mean": "평균값", "constant_median": "중앙값", "majority_class": "최빈 클래스",
                "class_prior": "클래스 사전확률"}.get(facts.baseline_rule_id, "등록하지 않음")

    scope = "합성" if facts.fixture_only else "앱 자체"
    def measurement(item):
        detail = f"{item.rows:,}행 · {metric} · 후보 {item.score!r}"
        if item.baseline_score is not None:
            detail += f", 비교 규칙 {item.baseline_score!r}, 개선량 {item.baseline_gain!r}"
        return detail + (f" · {scope} 기준 통과" if item.passed else f" · {scope} 기준 미달")

    criteria = ", ".join(f"{name}={value!r}" for name, value in facts.registered_gate)
    comparison = (f"{baseline} ({facts.baseline_rule_id})" if facts.baseline_rule_id else baseline)
    summary = {
        "결과 범위": ("인위적으로 만든 합성 자료만 평가했습니다. 공식 평가, 실데이터 성능 보증, 배포 승인에 해당하지 않습니다."
                    if facts.fixture_only else "앱이 소유한 평가 프로세스에서 한 번 측정한 최종 결과입니다. 외부 독립 기관 평가나 배포 승인에 해당하지 않습니다."),
        "고정 후보": model + (f" ({facts.candidate_id})" if facts.candidate_id else ""),
        "학습 손실": f"{loss} ({facts.training_objective})",
        "평가 지표": f"{metric} ({facts.metric_id})",
        "합의한 비교 규칙": comparison,
        "등록 기준": criteria + ("; 최종 비교 개선량은 0보다 커야 함." if facts.baseline_rule_id else ""),
        f"독립 {scope} 확인": measurement(facts.confirmation),
        f"{scope} 최종 평가": measurement(facts.final),
        f"{scope} 예측": (("동일한 고정 모델로 입력 열만 제공하는 합성 시험 예측 가능." if facts.fixture_only
                           else "동일한 고정 모델과 동일 입력 범위로 참고용 예측 가능. 실제 업무 적용 승인 없음.")
                    if facts.prediction_available else "최종 기준 미달로 예측 제공 안 함."),
    }
    if raw_input_kinds is not None:
        summary["예측 CSV 입력"] = "양식의 원래 열 순서를 유지하세요. 학습 때 정한 빈값 처리와 범주 변환을 새 입력에 그대로 적용합니다."
        # One field per raw input avoids a long, truncated block for wide tables.
        for name, kind in raw_input_kinds:
            summary[f"입력 열 · {name}"] = "숫자" if kind in {
                "number", "numeric", "integer", "int", "real", "float", "double", "decimal"} else "범주"
    title = "합성 최종 평가 결과 · 공식 평가 아님" if facts.fixture_only else "앱 자체 최종 평가 결과 · 배포 승인 아님"
    window = ("합성 평가 기록에 한함. 공식 독립 평가 기록으로 이용하지 않습니다." if facts.fixture_only
              else "등록한 자료와 평가 조건에 국한한 실제 앱 평가 기록입니다.")
    limitations = (["합성 자료 평가 결과입니다. 실제 자료와 독립 평가 운영 환경은 검증되지 않았습니다."] if facts.fixture_only
                   else ["앱 내부 프로세스의 평가이며 별도 외부 기관·계정 격리를 입증하지 않습니다. 실제 사용 환경과 일반화 성능, 공급자 인증은 확인되지 않았습니다."])
    if type(facts) is CombinedAppAssessmentEvidence:
        title = "단일 원본 사전 분할 · " + title
        summary["자료 분리"] = (
            f"같은 하나의 원본 {facts.full_source_rows:,}행에서 원본 취득 전에 정한 분할 규칙으로 "
            f"개발 {facts.development_source_rows:,}행과 최종 평가 {facts.outer_holdout_rows:,}행을 분리했습니다. "
            "발행자가 별도로 제공한 독립 평가 자료가 아닙니다."
        )
        window += " 단일 원본에서 사전 분리해 보관한 최종 자료의 측정값으로 한정합니다."
        limitations.append("동일 원본 내 별도 분할 결과입니다. 다른 원본·기관·기간으로의 일반화는 검증하지 않았습니다.")
    elif type(facts) is AppAssessmentEvidence:
        summary["자료 분리"] = "개발에 사용한 자료와 별도 등록된 최종 평가 원본을 사용했습니다."
    return CustomerFeedbackReport(
        report_title=title,
        service_name="합성 평가 시험" if facts.fixture_only else "앱 자체 최종 평가",
        recommendation_code="assessment_recorded",
        recommendation_headline=(f"{scope} 최종 기준을 통과했습니다" if facts.final.passed else f"{scope} 최종 기준을 통과하지 못했습니다"),
        official_model_name=("없음 (합성 시험 전용)" if facts.fixture_only else "고정 평가 모델 (배포 승인 없음)"), strongest_rule_name=comparison,
        primary_metric_name=facts.metric_id, lower_is_better=facts.lower_is_better,
        comparison_stage=f"{scope} 최종 평가", evaluation_count=facts.final.rows,
        comparisons=([MetricComparisonItem(label=metric, model_value=facts.final.score,
                    baseline_value=facts.final.baseline_score, lower_is_better=facts.lower_is_better,
                    is_primary=True)] if facts.final.baseline_score is not None else []),
        evaluation_window_summary=window,
        timestamp_notice="실자료의 제공 시점 및 운영 조건은 확인되지 않았습니다.",
        holdout_scored=False, consultation_summary=summary,
        limitations=limitations,
        executive_points=["실제 업무에 적용하기 전에 운영 환경과 사용 조건을 검토하세요."],
    )


def render_fixture_assessment_html(inputs: FixtureReportInputs) -> str:
    return render_customer_report_html(build_fixture_customer_report(inputs))


def render_fixture_assessment_markdown(inputs: FixtureReportInputs) -> str:
    return render_customer_report_markdown(build_fixture_customer_report(inputs))


def render_app_assessment_html(inputs: AppAssessmentReportInputs) -> str:
    return render_customer_report_html(build_app_customer_report(inputs))


def render_app_assessment_markdown(inputs: AppAssessmentReportInputs) -> str:
    return render_customer_report_markdown(build_app_customer_report(inputs))


def fixture_prediction_template(inputs: FixtureReportInputs) -> bytes:
    """Fixture-only header; never enable the stock deployed prediction route."""
    evidence, info = _verified(inputs)
    if not evidence.fixture_prediction_available:
        raise ValueError("Committed final fixture criteria did not pass.")
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerow(info["feature_cols"])
    return stream.getvalue().encode("utf-8")


def app_prediction_template(inputs: AppAssessmentReportInputs) -> bytes:
    evidence, info, _ = _verified_app(inputs)
    if not evidence.prediction_available:
        raise ValueError("Committed app final criteria did not pass.")
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerow(info["feature_cols"])
    return stream.getvalue().encode("utf-8")


def predict_committed_fixture(inputs: FixtureReportInputs, feature_csv: bytes) -> FixturePredictionResult:
    """Reverify the bound committed final before any label-free replay."""
    evidence, info = _verified(inputs)
    if not evidence.fixture_prediction_available:
        raise ValueError("Committed final fixture criteria did not pass.")
    values = predict_frozen(inputs.model_bytes, inputs.manifest.model_sha256,
                            inputs.manifest.binding, feature_csv)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite fixture prediction.")
    return FixturePredictionResult(final_receipt_sha256=evidence.final_receipt_sha256,
        model_sha256=evidence.model_sha256,
        prediction_kind={"regression": "numeric_value", "binary": "positive_class_probability",
                         "multiclass": "class_probabilities"}[info["task"]],
        class_order=info["classes"], predictions=values.tolist())


def predict_committed_app(inputs: AppAssessmentReportInputs, feature_csv: bytes) -> AppAssessmentPredictionResult:
    evidence, info, loaded = _verified_app(inputs)
    if not evidence.prediction_available:
        raise ValueError("Committed app final criteria did not pass.")
    manifest = loaded["manifest"]
    values = predict_frozen(loaded["model_bytes"], manifest.model_sha256, manifest.binding, feature_csv)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite app assessment prediction.")
    combined = type(evidence) is CombinedAppAssessmentEvidence
    return (CombinedAppAssessmentPredictionResult if combined else AppAssessmentPredictionResult)(
        fixture_only=evidence.fixture_only, synthetic=evidence.synthetic, official_evaluation=evidence.official_evaluation,
        final_receipt_sha256=evidence.final_receipt_sha256, model_sha256=evidence.model_sha256,
        prediction_kind={"regression": "numeric_value", "binary": "positive_class_probability",
                         "multiclass": "class_probabilities"}[info["task"]],
        class_order=info["classes"], predictions=values.tolist(),
        **({"derivation_sha256": evidence.derivation_sha256} if combined else {}))
