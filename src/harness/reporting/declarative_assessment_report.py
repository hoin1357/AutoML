"""Read-only, app-owned synthetic assessment publication and fixture prediction.

Only the trusted host may assemble these inputs from its existing pins and
committed aggregate receipts. Neither a research response nor a user upload
is authority for a manifest, binding, custody store or result. This is not
the stock report/finalization route and cannot publish official evaluations.
There are deliberately no source paths, labels, decryption keys, training
data, fitting calls, evaluator calls or reservation changes in this adapter.

A host can retain the exact receipt bytes + already-frozen artifacts and
revalidate these independently on report/template/prediction requests. The
sealed source need not be mounted. Real isolated custody/provider authority
and a prospective independent population remain deployment prerequisites.
"""
from dataclasses import dataclass
import csv
import io
import math
from typing import Literal

import numpy as np

from harness import _llm_json
from harness._artifact_io import sha256
from harness.contracts.common import Contract, SHA256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import declarative_judge as judge
from harness.model_lab.declarative_dev import MAX_ROWS
from harness.model_lab.declarative_frozen import predict_frozen
from harness.model_lab.declarative_sealed_receiver import SealedFixtureFinalBinding, _RESULT_SCHEMA
from .customer_report import CustomerFeedbackReport, humanize_metric, render_customer_report_html, render_customer_report_markdown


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
        return self.final.passed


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
        estimator_id=info["estimator_id"], metric_id=objective.metric_id, lower_is_better=minimize,
        baseline_id=binding.baseline_id if binding is not None else None,
        baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
        registered_gate=tuple(sorted(recipe.gate.items())), confirmation=confirmed, final=measured,
    )
    return evidence, info


def read_fixture_assessment(inputs: FixtureReportInputs) -> FixtureAssessmentEvidence:
    """Read verified facts only, including a measured but failing final."""
    return _verified(inputs)[0]


def build_fixture_customer_report(inputs: FixtureReportInputs) -> CustomerFeedbackReport:
    """Use the existing renderer's held-use presentation, not stock final state.

    The synthetic receipt is published in the dedicated facts; the ordinary
    report's holdout_scored, deployment and prediction-link fields remain
    disabled. Never persist this as a stock finalized report/checkpoint.
    """
    facts = read_fixture_assessment(inputs)
    metric, _ = humanize_metric(facts.metric_id)
    model = {"linear_regularized": "정규화 선형 모델", "hist_gbdt": "히스토그램 그라디언트 부스팅"}[facts.estimator_id]
    baseline = {"constant_mean": "평균값", "constant_median": "중앙값", "majority_class": "최빈 클래스",
                "class_prior": "클래스 사전확률"}.get(facts.baseline_rule_id, "등록하지 않음")

    def measurement(item):
        detail = f"{item.rows:,}행 · {metric} · 후보 {item.score!r}"
        if item.baseline_score is not None:
            detail += f", 비교 규칙 {item.baseline_score!r}, 개선량 {item.baseline_gain!r}"
        return detail + (" · 합성 기준 통과" if item.passed else " · 합성 기준 미달")

    criteria = ", ".join(f"{name}={value!r}" for name, value in facts.registered_gate)
    comparison = (f"{baseline} ({facts.baseline_rule_id})" if facts.baseline_rule_id else baseline)
    summary = {
        "결과 범위": "인위적으로 만든 합성 자료만 평가했습니다. 공식 평가, 실데이터 성능 보증, 배포 승인에 해당하지 않습니다.",
        "고정 후보": model + (f" ({facts.candidate_id})" if facts.candidate_id else ""),
        "합의한 비교 규칙": comparison,
        "등록 기준": criteria + ("; 최종 비교 개선량은 0보다 커야 함." if facts.baseline_rule_id else ""),
        "독립 합성 확인": measurement(facts.confirmation),
        "합성 최종 평가": measurement(facts.final),
        "합성 예측": ("동일한 고정 모델로 입력 열만 제공하는 합성 시험 예측 가능."
                    if facts.fixture_prediction_available else "최종 기준 미달로 예측 제공 안 함."),
    }
    return CustomerFeedbackReport(
        report_title="합성 최종 평가 결과 · 공식 평가 아님", service_name="합성 평가 시험",
        recommendation_code="blocked_needs_data",
        recommendation_headline=("합성 최종 기준을 통과했습니다" if facts.final.passed else "합성 최종 기준을 통과하지 못했습니다"),
        official_model_name="없음 (합성 시험 전용)", strongest_rule_name=comparison,
        primary_metric_name=facts.metric_id, lower_is_better=facts.lower_is_better,
        evaluation_window_summary="합성 평가 기록에 한함. 공식 독립 평가 기록으로 이용하지 않습니다.",
        timestamp_notice="실자료의 제공 시점 및 운영 조건은 확인되지 않았습니다.",
        holdout_scored=False, consultation_summary=summary,
        limitations=["합성 자료 평가 결과입니다. 실제 자료와 독립 평가 운영 환경은 검증되지 않았습니다."],
        executive_points=["실제 업무에는 적용하지 말고, 검증된 독립 운영 환경과 새 자료를 먼저 확보하세요."],
    )


def render_fixture_assessment_html(inputs: FixtureReportInputs) -> str:
    return render_customer_report_html(build_fixture_customer_report(inputs))


def render_fixture_assessment_markdown(inputs: FixtureReportInputs) -> str:
    return render_customer_report_markdown(build_fixture_customer_report(inputs))


def fixture_prediction_template(inputs: FixtureReportInputs) -> bytes:
    """Fixture-only header; never enable the stock deployed prediction route."""
    evidence, info = _verified(inputs)
    if not evidence.fixture_prediction_available:
        raise ValueError("Committed final fixture criteria did not pass.")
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
