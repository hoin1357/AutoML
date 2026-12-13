import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab._referee_metrics import (
    aggregate_folds, bayes_cost_threshold, build_baselines, directed_score, display_metric, fit_cost_threshold,
    lower_is_better, metric_definition,
    objective_for, prediction_errors, score_fold, score_objective, validate_objective, worst_metric,
)
from harness.model_lab.champion_challenger import _choose, _drift
from harness.model_lab.components.objectives import _pr_auc, _score_objective
from harness.model_lab.orchestration.policy import select_final_candidate
from harness.model_lab.referee import _gain


@pytest.mark.parametrize(("metric_id", "params", "expected"), [
    ("mae", {}, 2),
    ("rmse", {}, math.sqrt(5)),
    ("asymmetric_cost", {"under_cost": 4, "over_cost": 2}, 7),
    ("pinball", {"quantile": 0.75}, 1.25),
])
def test_regression_objectives_use_identical_host_and_worker_math(metric_id, params, expected):
    objective = ObjectiveSpec(metric_id=metric_id, params=params)
    actual, predicted = [4, 4], [1, 5]
    spec = objective.model_dump(mode="json")
    assert _score_objective("regression", spec, actual, predicted) == pytest.approx(expected)
    assert score_objective("regression", objective, actual, predicted) == pytest.approx(expected)
    assert lower_is_better(objective)
    assert worst_metric(objective) == f"worst_fold_{metric_id}"


def test_regression_diagnostics_use_actual_minus_prediction():
    actual, predicted = [4, 2], np.array([1, 3])
    residuals = prediction_errors("regression", actual, predicted)
    diagnostics = score_fold("regression", actual, predicted)["error_diagnostics"]
    assert residuals.tolist() == [3, -1]
    assert diagnostics["mean_residual"] == pytest.approx(residuals.mean())


@pytest.mark.parametrize(("metric_id", "params", "expected"), [
    ("brier", {}, (0.1**2 + 0.6**2 + 0.6**2 + 0.2**2) / 4),
    ("log_loss", {}, -math.log(0.9 * 0.4 * 0.4 * 0.8) / 4),
    ("avg_decision_cost", {"miss_cost": 4, "false_alarm_cost": 2}, 1.5),
    ("pr_auc", {}, 5 / 6),
    ("roc_auc", {}, 0.75),
    ("f1", {}, 0.5),
])
def test_binary_metric_uses_registered_labels_and_frozen_threshold(metric_id, params, expected):
    objective = ObjectiveSpec(metric_id=metric_id, params=params)
    groups = ("closed", "open")
    actual = ["closed", "open", "closed", "open"]
    probabilities = [0.1, 0.4, 0.6, 0.8]
    result = score_fold("binary", actual, probabilities, objective=objective, classes=groups, threshold=0.5)
    assert result[metric_id] == pytest.approx(expected)


def test_binary_capacity_limits_actions_without_changing_probability_metrics():
    args = ("binary", [1, 1, 1, 0], [.9, .8, .7, .6])
    full = score_fold(*args, threshold=.5)
    capped = score_fold(*args, threshold=.5, capacity=1)
    assert full["error_diagnostics"]["confusion_matrix"] == [[0, 1], [0, 3]]
    assert capped["error_diagnostics"]["confusion_matrix"] == [[1, 0], [2, 1]]
    assert capped["avg_decision_cost"] == .5
    assert capped["precision"] == 1 and capped["recall"] == pytest.approx(1 / 3)
    for metric in ("roc_auc", "pr_auc", "brier"):
        assert capped[metric] == full[metric]
    assert score_objective("binary", {"metric_id": "avg_decision_cost"}, *args[1:], capacity=1) == .5


def test_binary_capacity_ties_use_row_id_and_never_fill_below_threshold():
    metrics = score_fold("binary", [0, 1, 1, 0], [.8, .8, .1, .2], origins=[1, 1, 2, 2],
                         row_ids=["b", "a", "c", "d"], threshold=.5, capacity=1)
    assert metrics["error_diagnostics"]["confusion_matrix"] == [[2, 0], [1, 1]]
    # The high-scoring false alarm crowds out both positives at every threshold.
    assert fit_cost_threshold([0, 1, 1], [.9, .8, .7], capacity=1) > .9


def test_pr_auc_class_prior_matches_prevalence_and_ranked_scores_gain():
    objective = ObjectiveSpec(metric_id="pr_auc")
    recipe = SimpleNamespace(task="binary", objective_spec=objective)
    training = pd.DataFrame({"y": [1] * 3 + [0] * 22})
    evaluation = pd.DataFrame({"y": [0] + [1] * 3 + [0] * 21})
    _, class_prior = build_baselines("binary", training, evaluation, "y")["class_prior"]
    ranked_scores = [0.9] + [0.8] * 9 + [0.1] * 15

    baseline = score_fold("binary", evaluation["y"], class_prior, objective=objective, threshold=0.5)
    candidate = score_fold("binary", evaluation["y"], ranked_scores, objective=objective, threshold=0.5)

    assert baseline["pr_auc"] == pytest.approx(0.12)
    assert candidate["pr_auc"] == pytest.approx(0.30)
    baseline_gain = _gain(recipe, baseline, candidate)
    assert baseline_gain == pytest.approx(0.18)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("label", "expected"), [(0, 0.0), (1, 1.0)])
def test_binary_precision_recall_scores_single_class_folds(label, expected):
    observed, estimates = [label, label], [0.1, 0.2]
    objective = ObjectiveSpec(metric_id="pr_auc")
    assert _pr_auc(observed, estimates) == expected
    assert _score_objective("binary", objective.model_dump(), observed, estimates) == expected
    result = score_fold("binary", observed, estimates, objective=objective, threshold=0.5,
                        secondary_gates={"average_precision_min": 0.5})
    assert result["pr_auc"] == result["average_precision"] == expected
    assert result["roc_auc"] is None


def test_binary_accuracy_obeys_the_fitted_decision_and_capacity():
    objective = ObjectiveSpec(metric_id="accuracy")
    labels, probabilities = [0, 1, 1, 0], [.2, .8, .6, .1]
    assert _score_objective("binary", objective.model_dump(), labels, probabilities) == 1.
    assert score_fold("binary", labels, probabilities, objective=objective, threshold=.7)["accuracy"] == .75
    assert score_fold("binary", labels, probabilities, objective=objective, threshold=.5,
                      capacity=1, origins=[0] * 4, row_ids=list(range(4)))["accuracy"] == .75


def test_zero_miss_cost_policy_never_alerts_even_at_probability_one():
    objective = ObjectiveSpec(metric_id="avg_decision_cost", params={"miss_cost": 0, "false_alarm_cost": 2})
    observed, estimates = [0, 1], [1.0, 1.0]
    assert score_objective("binary", objective, observed, estimates) == 0.0
    for threshold in (bayes_cost_threshold(0, 2), fit_cost_threshold([0, 1], [0.1, 0.9], 0, 2)):
        result = score_fold("binary", observed, estimates, objective=objective, threshold=threshold)
        assert result["avg_decision_cost"] == 0.0
        assert result["error_diagnostics"]["confusion_matrix"] == [[1, 0], [1, 0]]


@pytest.mark.parametrize(("estimate", "expected_cost"), [(0.2, 0.0), (0.8, 1.0)])
def test_binary_cost_reduction_is_undefined_for_zero_baseline_cost(estimate, expected_cost):
    result = score_fold("binary", [0], [estimate], threshold=0.5, baseline_cost=0.0)
    assert result["avg_decision_cost"] == expected_cost
    assert result["cost_reduction_rate"] is None


def test_binary_undefined_primary_fails_the_entire_fold_aggregate():
    objective = ObjectiveSpec(metric_id="roc_auc")
    okay = score_fold("binary", [0, 1], [0.3, 0.8], objective=objective, threshold=0.5)
    undefined = score_fold("binary", [1, 1], [0.3, 0.8], objective=objective, threshold=0.5)
    aggregate = aggregate_folds("binary", [okay, undefined], objective=objective)
    assert aggregate["roc_auc"] is None
    assert aggregate["worst_fold_roc_auc"] is None
    assert directed_score(objective, None) == math.inf


@pytest.mark.parametrize(("metric_id", "expected"), [
    ("log_loss", -math.log(0.9 * 0.2 * 0.9 * 0.9) / 4),
    ("accuracy", 3 / 4),
    ("macro_f1", 7 / 9),
    ("balanced_accuracy", 5 / 6),
])
def test_multiclass_metrics_keep_registered_probability_order(metric_id, expected):
    actual = ["z", "z", "a", "b"]
    predictions = [[0.9, 0.0, 0.1], [0.2, 0.8, 0.0], [0.1, 0.9, 0.0], [0.0, 0.1, 0.9]]
    assert score_objective(
        "multiclass", ObjectiveSpec(metric_id=metric_id), actual, predictions, classes=("z", "a", "b"),
    ) == pytest.approx(expected)


def test_ranking_hit_rate_and_ndcg_use_capacity_by_origin():
    actual = [1, 0, 0, 2, 0, 0]
    predictions = [0.8, 0.7, 0.9, 0.1, 0.2, 0.4]
    groups = ["a", "a", "b", "b", "empty", "empty"]
    objective = validate_objective("ranking", {"metric_id": "hit_rate_at_k", "params": {"capacity": 1}})
    assert objective.params == {"k": 1}
    fold = score_fold("ranking", actual, predictions, objective=objective, origins=groups)
    assert fold["hit_rate_at_k"] == fold["ndcg"] == 0.5
    assert aggregate_folds("ranking", [fold], objective=objective)["worst_fold_hit_rate_at_k"] == 0.5
    assert worst_metric("ranking") == "worst_origin_capture"


@pytest.mark.parametrize(("task", "objective"), [
    ("binary", {"metric_id": "rmse"}),
    ("regression", {"metric_id": "pinball", "params": {"alpha": 1}}),
    ("regression", {"metric_id": "asymmetric_cost", "params": {"under_cost": 0, "over_cost": 0}}),
    ("ranking", {"metric_id": "ndcg", "params": {"k": 2, "capacity": 3}}),
    ("binary", {"metric_id": "brier", "params": {"unknown": 2}}),
])
def test_invalid_task_metric_or_parameters_fail_closed(task, objective):
    with pytest.raises(ValueError):
        validate_objective(task, objective)


def test_maximization_drives_search_gates_worst_fold_and_promotion():
    objective = ObjectiveSpec(metric_id="roc_auc")
    recipe = SimpleNamespace(task="binary", objective_spec=objective, gate_metric=None, secondary_gates={},
                             gate={"mean_min": 0.7, "worst_min": 0.5, "min_gain": 0})
    assert objective_for({"task": "binary", "gate_metric": "avg_decision_cost"}).metric_id == "avg_decision_cost"
    assert display_metric(objective) == "ROC AUC"
    assert metric_definition(objective).unit == "ratio"
    assert metric_definition(objective).score_range == (0, 1)
    assert not lower_is_better(objective)

    def candidate(name, score, worst):
        return {"bundle_id": name, "evaluation_status": "completed", "search": {
            "metrics": {"roc_auc": score, "worst_fold_roc_auc": worst, "baseline_gain": 0.1},
            "leakage_check": {"passed": True}, "reproducibility": {"passed": True},
            "search_qualified": True, "stage": "search",
        }}

    qualified = [candidate("first", 0.75, 0.6), candidate("second", 0.8, 0.6)]
    assert select_final_candidate([*qualified, candidate("failed", 0.9, 0.4)], recipe) is qualified[1]
    folds = [score_fold("binary", [0, 1], values, objective=objective, threshold=0.5)
             for values in ([0.4, 0.6], [0.6, 0.4])]
    assert aggregate_folds("binary", folds, objective=objective)["worst_fold_roc_auc"] == 0.0
    assert _drift(0.4, 0.8, objective, 1.2, 1.5) == (2.0, "degraded")
    champion = {"metrics": {"roc_auc": 0.7}, "safety_failures": []}
    challenger = {"metrics": {"roc_auc": 0.8}, "task": "binary", "primary_metric": "roc_auc"}
    assert _choose(champion, challenger, True, [], None, 0.05)[0] == "promote_challenger"
