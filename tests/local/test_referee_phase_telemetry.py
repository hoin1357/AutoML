import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen, referee


@pytest.fixture
def grouped_case():
    row = np.arange(96)
    frame = pd.DataFrame({"x": row % 2, "y": row % 2, "group": row // 4})
    recipe = referee.parse_recipe({
        "task": "binary", "target_col": "y", "classes": [0, 1], "feature_cols": ["x"],
        "split_mode": "group_kfold", "n_splits": 3, "group_col": "group",
        "threshold_policy": "empirical_calibration", "gate_metric": "avg_decision_cost",
        "miss_cost": 2, "false_alarm_cost": 1, "holdout_sha256": "b" * 64,
        "confirmation_fraction": 0.25, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    })
    return frame, recipe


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
