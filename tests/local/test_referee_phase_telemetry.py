from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen, referee


@pytest.fixture
def grouped_document():
    return {
        "task": "binary", "target_col": "y", "classes": [0, 1], "feature_cols": ["x"],
        "split_mode": "group_kfold", "n_splits": 3, "group_col": "group",
        "threshold_policy": "empirical_calibration", "gate_metric": "avg_decision_cost",
        "miss_cost": 2, "false_alarm_cost": 1, "holdout_sha256": "b" * 64,
        "confirmation_fraction": 0.25, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    }


@pytest.fixture
def grouped_case(grouped_document):
    row = np.arange(96)
    frame = pd.DataFrame({"x": row % 2, "y": row % 2, "group": row // 4})
    return frame, referee.parse_recipe(grouped_document)


@pytest.fixture
def refit_inputs(tmp_path, monkeypatch, grouped_case, grouped_document):
    frame, _ = grouped_case
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "def fit(train_df, target_col, context):\n    return None\n"
        "def predict(eval_df, model_state, context):\n    return eval_df['x']\n", encoding="utf-8",
    )
    recipe = {**grouped_document, "final_fit_scope": "full_development_before_holdout", "timeout": 120.0}
    return candidate, recipe, frame.to_csv(index=False).encode()


@pytest.fixture
def fit_calls(monkeypatch):
    calls = []

    def predict(source, model, batches, target_col, *, timeout):
        return [data["x"].to_numpy(dtype=float) for data, _ in batches]

    def fit(source, train, batches, target_col, context, *, timeout, verify_parity=True):
        calls.append(verify_parity)
        return kitchen.KitchenBatchResult(predict(source, b"model", batches, target_col, timeout=timeout), b"model", 0.0)

    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    return calls


def test_only_static_threshold_subfits_skip_reload(grouped_case, fit_calls):
    frame, recipe = grouped_case
    fold = referee.make_folds(frame, recipe)[0]
    referee._candidate_fold("source", frame, fold, recipe, ("x",), {"avg_decision_cost": 1.0})
    assert fit_calls == [True, True, False, False, False]

    fit_calls.clear()
    confirmation = referee._confirm_candidate(
        "source", frame, recipe, referee.make_confirmation_folds(frame, recipe), ("x",), ("x",),
    )
    assert confirmation["passed"]
    assert fit_calls == [True, True, False, False, False]

    fit_calls.clear()
    referee._freeze_state("source", frame, recipe, {"all_features": ("x",)}, "all_features", "group_prior", None, "deploy_ml")
    assert fit_calls == [True, False, False, False]


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_registered_population_preserves_wide_fit_but_scores_only_eligible_rows(
    task, tmp_path, monkeypatch, refit_inputs, fit_calls,
):
    candidate, recipe, _ = refit_inputs
    row = np.arange(96)
    # x is perfect in the agreed population and always wrong elsewhere.
    phase = row % 4 < 2
    frame = pd.DataFrame({"x": row % 2, "y": np.where(phase, row % 2, 1 - row % 2),
                          "group": row // 4, "phase": phase.astype(int)})
    held = tmp_path / "test.csv"
    frame.iloc[:16].assign(group=lambda data: data.group + 100).to_csv(held, index=False)
    registered = {"slice_id": "playoffs", "column": "phase", "op": "eq", "value": 1}
    recipe.update(
        task=task, feature_cols=["x", "phase"], primary_slice_id="playoffs",
        slice_specs=[registered, {**registered, "slice_id": "regular", "value": 0}],
        holdout_sha256=sha256(held.read_bytes()).hexdigest(),
        gate={"mean_max": 0.01, "worst_max": 0.01, "min_gain": 0},
    )
    if task == "regression":
        for key in ("classes", "threshold_policy", "gate_metric", "miss_cost", "false_alarm_cost"):
            recipe.pop(key)
        recipe.update(release_regression_holdout_rows=True, secondary_gates={"rmse_max": 0.01})

    run_batches = kitchen.run_candidate_batches

    def fit(source, train, batches, target_col, context, **kwargs):
        assert set(train.phase) == {0, 1}
        assert context["primary_slice"] == registered
        kwargs.pop("execution_profile", None)
        kwargs.pop("collect_feature_importance", None)
        return run_batches(source, train, batches, target_col, context, **kwargs)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    data = frame.to_csv(index=False).encode()
    screen = referee.quick_screen_candidate(candidate, recipe, data, include_blend_inputs=True, include_prediction_errors=True)
    assert screen["primary_score"] == 0
    assert screen["scored_rows"] == len(screen["prediction_errors"]) == len(screen["_blend_inputs"]["targets"]) == 12
    if task == "binary":
        inputs = screen["_blend_inputs"]
        assert len(inputs["calibration_targets"]) == 24
        assert inputs["calibration_targets"] == inputs["calibration_estimates"]
    run = tmp_path / "run"
    report = referee.run_development(candidate, recipe, data, run)
    assert report["scored_rows"] == 36 and report["confirmation"]["scored_rows"] == 12
    assert report["confirmation"]["passed"] and report["final_fit_rows"] == len(frame)
    result = referee.freeze_and_evaluate_holdout(run, held)
    assert result["deployment_recommendation"] == "deploy_ml"
    assert result["primary_slice_id"] == "playoffs" and result["scored_rows"] == 8
    eligible, other = result["slices"]["by_fold"]["holdout"]
    metric = result["primary_metric"]
    assert result["metrics"][metric] == eligible["model_score"] == 0 < other["model_score"]
    assert result["strongest_baseline_result"]["metrics"][metric] == eligible["rule_score"]
    if task == "regression":
        rows = pd.read_csv(run / "holdout_rows.csv")
        assert len(rows) == 8 and rows.actual.tolist() == [0, 1] * 4


@pytest.mark.parametrize("confirmation_fraction,n_splits,expected_rows,expected_timeout", [
    (0.25, 3, 48, 300.0),
    (0.5, 2, 24, 480.0),
])
def test_full_development_timeout_reaches_fit_and_calibration(
    tmp_path, monkeypatch, refit_inputs, fit_calls, confirmation_fraction, n_splits, expected_rows, expected_timeout,
):
    candidate, recipe, development = refit_inputs
    recipe.update(confirmation_fraction=confirmation_fraction, n_splits=n_splits)
    run_batches = kitchen.run_candidate_batches
    final_calls = []

    def fit(source, train, batches, target_col, context, *, timeout, verify_parity=True):
        if timeout > recipe["timeout"]:
            final_calls.append((len(train), timeout, verify_parity))
        return run_batches(source, train, batches, target_col, context, timeout=timeout, verify_parity=verify_parity)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    search_run = tmp_path / "search"
    search = referee.run_development(candidate, recipe, development, search_run, evaluate_confirmation=False)
    assert search["search_qualified"] and search["search_max_train_rows"] == expected_rows
    report = referee.run_development(candidate, recipe, development, tmp_path / "confirmed", search_run_dir=search_run)

    assert report["confirmation"]["passed"] and report["deployment_recommendation"] == "deploy_ml"
    assert report["final_fit_rows"] == 96
    calibration_train_rows = 96 - 96 // n_splits
    assert final_calls == [(96, expected_timeout, True), *[(calibration_train_rows, expected_timeout, False)] * n_splits]


@pytest.mark.parametrize("failure_phase,reason_code", [
    ("final_fit", "kitchen_worker_failed"),
    ("threshold_calibration", "kitchen_timeout"),
])
def test_finalization_failure_reports_phase_and_preserves_reproducibility(
    tmp_path, monkeypatch, refit_inputs, fit_calls, failure_phase, reason_code,
):
    candidate, recipe, development = refit_inputs
    run_batches = kitchen.run_candidate_batches

    def fit(*args, timeout, verify_parity=True):
        if timeout > recipe["timeout"] and verify_parity == (failure_phase == "final_fit"):
            cause = kitchen.SandboxError("private sandbox details", reason_code=reason_code)
            raise kitchen.KitchenExecutionError("private exception details", worker_mode="fit") from cause
        return run_batches(*args, timeout=timeout, verify_parity=verify_parity)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    run = tmp_path / "run"
    report = referee.run_development(candidate, recipe, development, run)

    assert report["status"] == "FINALIZATION_FAILED"
    assert report["confirmation"]["passed"]
    assert report["confirmation"]["reproducibility"] == report["reproducibility"] == {"passed": True, "max_error": 0.0}
    assert report["deployment_recommendation"] == report["pre_holdout_recommendation"] == "hold_needs_data_or_enrichment"
    failure = report["finalization_failure_context"]
    assert (failure["phase"], failure["reason_code"], failure["worker_mode"]) == (failure_phase, reason_code, "fit")
    assert failure["fold_id"] == "final_training" and failure["timeout_seconds"] == 300.0
    assert failure["error"] == kitchen.SandboxError(reason_code=reason_code).safe_message
    assert "private" not in (run / "report.json").read_text(encoding="utf-8")
    assert not (run / "model.joblib").exists() and not (run / "policy.pkl").exists()
    with pytest.raises(ValueError, match="requires a qualified deploy_ml"):
        referee.freeze_and_evaluate_holdout(run, tmp_path / "unopened-holdout.csv")


def test_inner_timeout_keeps_outer_fold_and_split_in_confirmation(grouped_case, fit_calls, monkeypatch):
    frame, recipe = grouped_case
    run_batches = kitchen.run_candidate_batches

    def timeout_on_second_subfit(*args, **kwargs):
        if fit_calls.count(False) == 1:
            raise kitchen.KitchenExecutionError("Kitchen timeout", worker_mode="fit")
        return run_batches(*args, **kwargs)

    monkeypatch.setattr(kitchen, "run_candidate_batches", timeout_on_second_subfit)
    result = referee._confirm_candidate(
        "source", frame, recipe, referee.make_confirmation_folds(frame, recipe), ("x",), ("x",),
    )
    assert not result["passed"]
    failure = result["failure_context"]
    assert failure["phase"] == "threshold_calibration"
    assert failure["fold_id"] == "confirmation-1"
    assert failure["calibration_fold_id"] == "fold-2"
    assert failure["calibration_split"] == 2
    assert failure["elapsed_seconds"] >= 0
    assert failure["worker_mode"] == "fit"


def test_repeat_failure_stays_in_leakage_check(grouped_case, fit_calls, monkeypatch):
    frame, recipe = grouped_case
    run_batches = kitchen.run_candidate_batches

    def reject_repeat(*args, **kwargs):
        if fit_calls == [True] and kwargs.get("verify_parity", True):
            raise kitchen.KitchenExecutionError("Kitchen timeout", worker_mode="predict")
        return run_batches(*args, **kwargs)

    monkeypatch.setattr(kitchen, "run_candidate_batches", reject_repeat)
    fold = referee.make_folds(frame, recipe)[1]
    _, checks, _ = referee._candidate_fold("source", frame, fold, recipe, ("x",), {"avg_decision_cost": 1.0})
    repeat = next(check for check in checks if check["check"] == "repeatability_baseline")
    assert not repeat["passed"]
    failure = repeat["failure_context"]
    assert (failure["phase"], failure["fold_id"], failure["worker_mode"]) == ("repeatability_baseline", fold.fold_id, "predict")
    assert failure["elapsed_seconds"] >= 0


@pytest.mark.parametrize("kitchen_error", [True, False])
def test_cli_emits_only_operational_failure_context(kitchen_error, monkeypatch, capsys):
    from harness.cli import main

    def fail(*args, **kwargs):
        error = (kitchen.KitchenExecutionError("Kitchen timeout", candidate_traceback="private-source")
                 if kitchen_error else ValueError("private-row-value"))
        error.failure_context = {
            "phase": "threshold_calibration", "fold_id": "fold-3", "calibration_fold_id": "fold-2",
            "calibration_split": 2, "elapsed_seconds": 3.25, "worker_mode": "fit",
            "error": "private-diagnostic", "unexpected": "private-field",
        }
        raise error

    monkeypatch.setattr(referee, "run_development", fail)
    result = main(["model-lab", "referee-run", "--candidate", "candidate.py", "--recipe", "recipe.json",
                   "--development", "data.csv", "--output-dir", "run", "--search-only"])
    output = capsys.readouterr()
    assert result == 2 and not output.out
    assert '"phase": "threshold_calibration"' in output.err and '"fold_id": "fold-3"' in output.err
    assert '"calibration_split": 2' in output.err and '"elapsed_seconds": 3.25' in output.err
    assert "private" not in output.err and "Traceback" not in output.err
