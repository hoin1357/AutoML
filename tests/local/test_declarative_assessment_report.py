"""Publication and label-free replay of actual invented-data committed receipts."""
from dataclasses import replace
import json

import numpy as np
import pytest

from harness._artifact_io import json_bytes, sha256
from harness.evaluator_reservation import CustodyLedger
from harness.model_lab import declarative_judge as judge, declarative_frozen as frozen, declarative_sealed_receiver as receiver
from harness.reporting import declarative_assessment_report as report
from test_declarative_sealed_receiver import _case
from test_declarative_assessment import _make, _freeze, _choice
from harness.model_lab.declarative_assessment import FixtureAssessmentCoordinator

pytestmark = pytest.mark.local_contract


def _no(*args, **kwargs):
    pytest.fail("No new scoring, protected file read, freeze, fit or reservation permitted")


def _sealed(tmp_path, monkeypatch, **options):
    kwargs, final, conf, _ = _case(tmp_path, monkeypatch, **options)
    result = receiver.evaluate_sealed_fixture_final(**kwargs)
    inputs = report.FixtureReportInputs(
        manifest=kwargs["manifest"], approved_manifest_sha256=kwargs["manifest"].digest(),
        custody=kwargs["custody"], confirmation_ledger=conf, recipe_bytes=kwargs["recipe_bytes"],
        model_bytes=kwargs["model_bytes"], baseline_bytes=kwargs["baseline_bytes"],
        confirmation_receipt=kwargs["confirmation_receipt_path"].read_bytes(),
        final_receipt=kwargs["result_path"].read_bytes(), sealed_binding=kwargs["binding"],
        approved_final_binding_sha256=kwargs["approved_final_binding_sha256"],
    )
    # Publication does not need protected files, keys, training or local
    # research mailbox. Make any new evaluation/read/fit an actual test failure.
    monkeypatch.setattr(judge, "_read_body", _no)
    monkeypatch.setattr(judge, "_score", _no)
    monkeypatch.setattr(receiver, "evaluate_sealed_fixture_final", _no)
    monkeypatch.setattr(frozen, "fit_frozen", _no)
    monkeypatch.setattr(frozen, "make_standard_estimator", _no)
    monkeypatch.setattr(CustodyLedger, "reserve", _no)
    monkeypatch.setattr(CustodyLedger, "finish", _no)
    return inputs, result


def test_sealed_receipt_report_and_prediction_reuse_without_source(tmp_path, monkeypatch):
    inputs, result = _sealed(tmp_path, monkeypatch)
    evidence = report.read_fixture_assessment(inputs)
    assert evidence.fixture_only and evidence.synthetic and not evidence.official_evaluation
    assert not evidence.provider_verified and evidence.final.passed and evidence.fixture_prediction_available
    assert evidence.final.rows == result["rows"]
    assert evidence.final.score == result["score"]
    assert evidence.final.baseline_score == result["baseline_score"]
    assert evidence.final.baseline_gain == result["baseline_gain"]
    assert evidence.candidate_id == inputs.sealed_binding.candidate_id
    assert evidence.baseline_id == inputs.sealed_binding.baseline_id
    assert evidence.baseline_rule_id == result["baseline_rule_id"]
    assert evidence.training_objective == "mse" and evidence.metric_id == "mae"
    assert evidence.final_receipt_sha256 == sha256(inputs.final_receipt)
    customer = report.build_fixture_customer_report(inputs)
    assert customer.holdout_scored is False and customer.prediction_template is None
    assert customer.prediction_command is None and customer.deployment_recommendation is None
    assert customer.official_model_name.startswith("없음")
    assert customer.recommendation_code == "assessment_recorded"
    for rendition in (report.render_fixture_assessment_html(inputs), report.render_fixture_assessment_markdown(inputs)):
        assert "학습 손실" in rendition and "제곱오차 (mse)" in rendition
        assert "평가 지표" in rendition and "(mae)" in rendition
        assert "공식 평가" in rendition and "합성 최종 기준을 통과했습니다" in rendition
        assert "합성 최종 평가 기록" in rendition and "평가 기록 확인 방법" in rendition
        assert "자료 부족으로 예측 보류" not in rendition and "상담 결과" not in rendition
        assert repr(evidence.final.score) in rendition
        assert repr(evidence.final.baseline_score) in rendition
        assert repr(evidence.final.baseline_gain) in rendition
        assert evidence.candidate_id in rendition and evidence.baseline_rule_id in rendition
        assert "sealed" not in rendition and "invented-" not in rendition
    assert report.fixture_prediction_template(inputs) == b"x\n"
    features = b"x\n160\n175\n"
    predicted = report.predict_committed_fixture(inputs, features)
    assert predicted.fixture_only and not predicted.official_evaluation
    assert predicted.model_sha256 == evidence.model_sha256
    assert predicted.final_receipt_sha256 == evidence.final_receipt_sha256
    assert predicted.prediction_kind == "numeric_value" and predicted.class_order == []
    assert np.array_equal(predicted.predictions, frozen.predict_frozen(
        inputs.model_bytes, inputs.manifest.model_sha256, inputs.manifest.binding, features))
    for invalid in (b"x,target\n160,0\n", b"id,x\n0,160\n", b"x\nNaN\n"):
        with pytest.raises(ValueError):
            report.predict_committed_fixture(inputs, invalid)


def test_low_committed_result_published_but_fixture_prediction_denied(tmp_path, monkeypatch):
    inputs, result = _sealed(tmp_path, monkeypatch, bad_final=True)
    assert not result["final_gate_passed"]
    evidence = report.read_fixture_assessment(inputs)
    assert evidence.final.baseline_gain < 0 and not evidence.final.passed
    assert evidence.final.score == result["score"]
    assert evidence.final.baseline_score == result["baseline_score"]
    text = report.render_fixture_assessment_markdown(inputs)
    assert "합성 최종 기준을 통과하지 못했습니다" in text
    assert "최종 기준 미달로 예측 제공 안 함" in text and repr(evidence.final.score) in text
    with pytest.raises(ValueError, match="did not pass"):
        report.fixture_prediction_template(inputs)
    with pytest.raises(ValueError, match="did not pass"):
        report.predict_committed_fixture(inputs, b"x\n1\n")


def test_absolute_and_multiclass_measurements_are_not_invented(tmp_path, monkeypatch):
    folder = tmp_path / "absolute"
    folder.mkdir()
    inputs, _ = _sealed(folder, monkeypatch, comparison=False)
    evidence = report.read_fixture_assessment(inputs)
    assert evidence.final.passed
    assert evidence.final.baseline_score is None and evidence.final.baseline_gain is None
    assert "등록하지 않음" in report.render_fixture_assessment_markdown(inputs)


def test_multiclass_probabilities_keep_frozen_class_order(tmp_path, monkeypatch):
    inputs, result = _sealed(tmp_path, monkeypatch, task="multiclass")
    evidence = report.read_fixture_assessment(inputs)
    predictions = report.predict_committed_fixture(inputs, b"x\n0\n1\n2\n")
    assert evidence.final.passed and result["metric_id"] == "accuracy"
    assert evidence.training_objective == "logloss"
    assert predictions.class_order == [2, 0, 1]
    assert predictions.prediction_kind == "class_probabilities"
    assert np.allclose(np.sum(predictions.predictions, axis=1), 1)
    assert [predictions.class_order[i] for i in np.argmax(predictions.predictions, axis=1)] == [0, 1, 2]


def test_modified_uncommitted_and_unpinned_receipt_cannot_publish_or_predict(tmp_path, monkeypatch):
    inputs, result = _sealed(tmp_path, monkeypatch)
    changed = [
        replace(inputs, final_receipt=json_bytes({**result, "score": 0})),
        replace(inputs, final_receipt=inputs.final_receipt + b" "),
        replace(inputs, confirmation_receipt=inputs.confirmation_receipt + b" "),
        replace(inputs, final_receipt=b"{}"),
        replace(inputs, approved_final_binding_sha256="0" * 64),
        replace(inputs, approved_manifest_sha256="0" * 64),
        replace(inputs, model_bytes=inputs.model_bytes + b" "),
        replace(inputs, recipe_bytes=inputs.recipe_bytes + b" "),
        replace(inputs, approved_final_binding_sha256=None),
        replace(inputs, sealed_binding=None, approved_final_binding_sha256=None),
    ]
    for bad in changed:
        with pytest.raises(ValueError):
            report.read_fixture_assessment(bad)
        with pytest.raises(ValueError):
            report.predict_committed_fixture(bad, b"x\n180\n")


@pytest.mark.parametrize("comparative", [True, False])
def test_older_fixture_coordinator_receipts_no_guess_of_candidate_id(tmp_path, monkeypatch, comparative):
    args, ids = _make(tmp_path, monkeypatch, comparative=comparative)
    coordinator = FixtureAssessmentCoordinator(**args)
    _freeze(coordinator, ids, comparative=comparative)
    coordinator.confirm()
    packet = coordinator.final_packet()
    actual = coordinator.final(_choice("evaluate_frozen", ids[0], ids[3] if comparative else None),
                               request_sha256=packet.digest())
    folder = args["output_dir"]
    inputs = report.FixtureReportInputs(coordinator._manifest, coordinator._manifest_pin,
        args["custody"], args["confirmation_ledger"], (folder / "recipe.json").read_bytes(),
        (folder / "model.json").read_bytes(), (folder / "baseline.json").read_bytes() if comparative else None,
        (folder / "confirmation_result.json").read_bytes(), (folder / "holdout_result.json").read_bytes())
    monkeypatch.setattr(judge, "_read_body", _no)
    monkeypatch.setattr(CustodyLedger, "reserve", _no)
    monkeypatch.setattr(frozen, "make_standard_estimator", _no)
    evidence = report.read_fixture_assessment(inputs)
    assert evidence.final.score == actual["score"] and evidence.final.passed
    assert evidence.candidate_id is None and evidence.baseline_id is None
    assert evidence.experiment_sha256 == coordinator._manifest.binding.experiment_sha256
    assert report.predict_committed_fixture(inputs, b"x\n180\n").predictions == pytest.approx([363])


def test_unattempted_closed_and_wrong_pinned_store_reject_publication(tmp_path, monkeypatch):
    kwargs, final, conf, _ = _case(tmp_path, monkeypatch)
    binding, manifest = kwargs["binding"], kwargs["manifest"]
    inputs = report.FixtureReportInputs(
        manifest, manifest.digest(), kwargs["custody"], conf, kwargs["recipe_bytes"],
        kwargs["model_bytes"], kwargs["baseline_bytes"],
        kwargs["confirmation_receipt_path"].read_bytes(), b"{}",
        binding, kwargs["approved_final_binding_sha256"])
    final_frozen = binding.frozen(manifest)
    assert final.state(final_frozen).status == "unattempted"
    with pytest.raises(ValueError, match="durable ledger-committed"):
        report.read_fixture_assessment(inputs)
    attempt = final.reserve(final_frozen)
    with pytest.raises(ValueError, match="durable ledger-committed"):
        report.read_fixture_assessment(inputs)
    final.finish(final_frozen, attempt)
    with pytest.raises(ValueError, match="durable ledger-committed"):
        report.predict_committed_fixture(inputs, b"x\n1\n")
    different = CustodyLedger.initialize(tmp_path / "not-admitted.sqlite")
    with pytest.raises(ValueError):
        report.read_fixture_assessment(replace(inputs, confirmation_ledger=different))


def test_absolute_low_score_still_visible_without_imaginary_comparison(tmp_path, monkeypatch):
    inputs, actual = _sealed(tmp_path, monkeypatch, comparison=False, bad_final=True)
    evidence = report.read_fixture_assessment(inputs)
    assert not evidence.final.absolute_passed and not evidence.final.passed
    assert evidence.final.score == actual["score"] and evidence.final.baseline_score is None
    assert repr(evidence.final.score) in report.render_fixture_assessment_markdown(inputs)
    with pytest.raises(ValueError, match="did not pass"):
        report.predict_committed_fixture(inputs, b"x\n1\n")
