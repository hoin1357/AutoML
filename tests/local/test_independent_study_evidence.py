"""Post-study decisions receive trusted aggregates, never labels or tuning evidence."""

import hashlib
import json

import pytest

from harness.model_lab import referee


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    train, held = tmp_path / "train.csv", tmp_path / "sealed.csv"
    train.write_text("id,risk,outcome\n" + "".join(f"t{i},{i % 2},{i % 2}\n" for i in range(40)))
    held.write_text("id,risk,outcome\nh0,0,0\nh1,1,1\n")
    document = {
        "task": "binary", "classes": [0, 1], "target_col": "outcome",
        "row_id_col": "id", "split_mode": "stratified_kfold", "feature_cols": ["risk"],
        "rule_baselines": ["risk"], "objective_spec": {"metric_id": "accuracy"},
        "confirmation_fraction": 0.2, "holdout_sha256": hashlib.sha256(held.read_bytes()).hexdigest(),
        "holdout_identity_sha256": "2" * 64,
    }
    return document, train, held


def finish_mock_confirmation(tmp_path, document, *, positive_declaration=False, completed=True):
    """Exercise the trust boundary with synthetic referee artifacts, not private data."""
    recipe = referee.parse_recipe(document)
    recipe_bytes = referee._json_bytes(document)
    snapshots = {"recipe.json": recipe_bytes, "candidate_pipeline.py": b"synthetic fixture"}
    search_run = tmp_path / "search"
    referee._commit_run(search_run, {**snapshots, "report.json": b"{}"})
    _, search_digest = referee._open_run(search_run)
    claim = referee._claim_confirmation(
        recipe, search_manifest_sha256=search_digest, recipe_sha256=referee._digest(recipe_bytes),
    )
    guard = {"passed": True, "max_error": 0.0}
    assessment = {
        "evaluated": True, "passed": positive_declaration, "leakage_check": guard, "reproducibility": guard,
        "failure_context": {"row_id": "private-id-must-not-leave"},
    }
    if completed:
        assessment.update(
            metrics={"accuracy": 0.8, "baseline_gain": 0.0, "recall": 0.0, "threshold": 0.65,
                     "rmse": 12345.0, "error_diagnostics": {"calibration": [{"count": 1, "actual": 7}]}},
            strongest_baseline_metrics={"accuracy": 0.8},
            folds=[{"fold_id": "private-fold", "metrics": {"recall": 0.0}}],
        )
    referee._write_once(claim.with_suffix(".result.json"), referee._json_bytes(assessment))
    decision = "deploy_ml" if positive_declaration else "hold_needs_data_or_enrichment"
    report = {
        "task": "binary", "stage": "confirmation", "confirmation": assessment, "status": "QUALIFIED",
        "deployment_recommendation": decision, "pre_holdout_recommendation": decision,
        "leakage_checks": guard, "reproducibility": guard,
        # Top-level legacy feedback remains Search-only, even on this snapshot.
        "primary_metric": "accuracy", "metrics": {"accuracy": 0.99},
        "error_diagnostics": {}, "folds": [],
        "strongest_baseline": "class_prior", "baselines": {"class_prior": {"accuracy": 0.91}},
    }
    run = tmp_path / "confirmation"
    referee._commit_run(run, {
        **snapshots, "report.json": referee._json_bytes(report), "model.joblib": b"not executable",
    })
    return run, claim


def test_confirmation_advice_is_aggregate_only_and_search_feedback_stays_uncontaminated(tmp_path, study):
    document, _, _ = study
    run, _ = finish_mock_confirmation(tmp_path, document)
    packet = referee.study_decision_evidence(run, phase="confirmation")
    assert all(entry.keys() == {"code", "evidence_id", "kind", "value"} for entry in packet)
    assert all(entry["evidence_id"] == "confirmation." + entry["code"] for entry in packet)
    facts = {entry["code"]: entry["value"] for entry in packet}
    assert facts == {
        "assessment_completed": True, "assessment_passed": False, "primary_metric_available": True,
        "baseline_improvement_observed": False, "leakage_checks_passed": True, "reproducibility_passed": True,
        "candidate_primary_score": 0.8, "baseline_primary_score": 0.8, "baseline_gain": 0.0,
        "recall": 0.0, "miss_rate": 1.0,
    }
    text = json.dumps(packet)
    assert not any(word in text for word in ("threshold", "actual", "private-id", "private-fold", "calibration"))
    normal = referee.build_referee_feedback(run, search_only=True)
    assert normal["metrics"] == {"accuracy": 0.99}
    assert normal["strongest_baseline_metrics"] == {"accuracy": 0.91}
    assert "confirmation" not in normal and "recall" not in json.dumps(normal)


def test_unsettled_and_corrupted_confirmation_cannot_supply_advice(tmp_path, study):
    document, _, _ = study
    run, claim = finish_mock_confirmation(tmp_path, document, completed=False)
    packet = {entry["code"]: entry["value"] for entry in referee.study_decision_evidence(run, phase="confirmation")}
    assert packet["assessment_completed"] is False and packet["assessment_passed"] is False
    assert "candidate_primary_score" not in packet
    claim.with_suffix(".result.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="trusted result"):
        referee.study_decision_evidence(run, phase="confirmation")


def test_an_inconsistent_pass_does_not_authorize_new_holdout_claim_or_same_study_rule(tmp_path, study, monkeypatch):
    document, train, _ = study
    # A rule frozen before Confirmation cannot later serve as a different
    # entrant after that assessment has been started either.
    rule_run = tmp_path / "rule"
    recommendation = referee.evaluate_search_rules(document, train)
    referee.freeze_search_rule(document, train, rule_run, expected_recommendation=recommendation)
    run, _ = finish_mock_confirmation(tmp_path, document, positive_declaration=True)

    def no_score(*args, **kwargs):
        pytest.fail("Final scoring must not start; the sealed input is also deliberately absent.")

    monkeypatch.setattr(referee, "_score_holdout", no_score)
    monkeypatch.setattr(referee.kitchen, "predict_frozen_batches", no_score)
    absent = tmp_path / "never-open"
    with pytest.raises(ValueError, match="passing the registered independent Confirmation"):
        referee.freeze_and_evaluate_holdout(run, absent)
    facts = {entry["code"]: entry["value"] for entry in referee.study_decision_evidence(run, phase="confirmation")}
    assert facts["assessment_passed"] is False
    with pytest.raises(ValueError, match="cannot replace"):
        referee.freeze_and_evaluate_holdout(rule_run, absent, approve_rule=True)
    with pytest.raises(ValueError, match="cannot replace"):
        referee.freeze_search_rule(document, train, tmp_path / "second-rule", expected_recommendation=recommendation)
    assert list((referee._ledger() / "holdouts").glob("*.json")) == []


def test_completed_holdout_advice_uses_committed_receipt_without_rescoring(tmp_path, study, monkeypatch):
    document, train, held = study
    run = tmp_path / "rule"
    recommendation = referee.evaluate_search_rules(document, train)
    referee.freeze_search_rule(document, train, run, expected_recommendation=recommendation)
    result = referee.freeze_and_evaluate_holdout(run, held, approve_rule=True)
    assert result["assessment_eligible"] is True
    held.unlink()
    monkeypatch.setattr(referee, "_score_holdout", lambda *a, **k: pytest.fail("no scoring in a review"))
    facts = {entry["code"]: entry["value"] for entry in referee.study_decision_evidence(run, phase="holdout")}
    assert facts["assessment_passed"] is True and facts["candidate_primary_score"] == result["metrics"]["accuracy"]
    assert (run / "holdout.json").read_bytes() == (run / "evaluation.json").read_bytes()
    assert len(list((referee._ledger() / "holdouts/results").glob("*/holdout.json"))) == 1
    (run / "evaluation.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="matching committed"):
        referee.study_decision_evidence(run, phase="holdout")


def test_official_holdout_failure_is_explainable_but_cannot_authorize_prediction(tmp_path, study):
    from harness.model_lab import prediction

    document, train, held = study
    held.write_text("id,risk,outcome\nh0,0,1\nh1,1,0\n")
    recipe = {**document,
              "holdout_sha256": hashlib.sha256(held.read_bytes()).hexdigest(),
              "gate": {"mean_min": 0.9, "worst_min": 0.9}}
    root = tmp_path / "pipeline"
    run = root / "07_design_run/rule_evaluation"
    recommend = referee.evaluate_search_rules(recipe, train)
    referee.freeze_search_rule(recipe, train, run, expected_recommendation=recommend)
    assessed = referee.freeze_and_evaluate_holdout(run, held, approve_rule=True)
    assert assessed["assessment_eligible"] is False
    packet = {item["code"]: item["value"] for item in referee.study_decision_evidence(run, phase="holdout")}
    assert packet["assessment_completed"] is True and packet["assessment_passed"] is False
    assert packet["candidate_primary_score"] == 0.0
    (root / "pipeline_summary.json").write_text(json.dumps({
        "status": "deploy_rule", "deployment_recommendation": "deploy_rule",
    }))
    with pytest.raises(ValueError, match="matching official deployment receipt"):
        prediction.prediction_columns(root)
