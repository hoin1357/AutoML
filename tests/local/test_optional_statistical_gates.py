import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from harness.model_lab import referee
from harness.model_lab._referee_metrics import _prediction_bins


def _recipe(task, gates):
    return referee.parse_recipe({
        "task": task, "target_col": "y", "split_mode": "group_kfold", "group_col": "group",
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 20, "worst_max": 20, "min_gain": 0},
        "secondary_gates": gates,
    })


def _fold(recipe, y, predictions):
    frame = pd.DataFrame({"y": y, "group": 0})
    return referee._score(recipe, frame, predictions, threshold=0.5)


def test_prediction_bin_gate_handles_constant_forecast_and_takes_worst_fold():
    recipe = _recipe("regression", {"max_prediction_bin_abs_bias": 0, "max_quantile_abs_bias": 1})
    y = [-3, -1, 1, 3]
    centered = _fold(recipe, y, [0] * 4)
    scores = referee._aggregate(recipe, [centered])
    assert scores["max_prediction_bin_abs_bias"] == 0
    assert scores["max_quantile_abs_bias"] == 3
    assert referee._secondary_results(recipe, scores) == {
        "max_prediction_bin_abs_bias": True, "max_quantile_abs_bias": False,
    }
    shifted = _fold(recipe, y, [2] * 4)
    assert referee._aggregate(recipe, [centered, shifted])["max_prediction_bin_abs_bias"] == pytest.approx(2)
    old = _fold(_recipe("regression", {}), y, [0] * 4)
    assert "max_prediction_bin_abs_bias" not in old
    assert old["error_diagnostics"] == centered["error_diagnostics"]


def test_prediction_bins_balance_counts_without_splitting_ties():
    estimates = np.array([2, 0, 0, 2, 4, 3, 1, 2, 3, 2])
    bins = _prediction_bins(estimates, 4)
    assert len(bins) == 4
    assert sorted(np.concatenate(bins)) == list(range(len(estimates)))
    assert all(estimates[left].max() < estimates[right].min() for left, right in zip(bins, bins[1:]))
    assert [len(rows) for rows in _prediction_bins(np.arange(12), 4)] == [3] * 4
    assert len(_prediction_bins(np.zeros(100), 4)) == 1


def test_adaptive_ece_detects_cancellation_inside_first_fixed_bin():
    recipe = _recipe("binary", {"adaptive_ece_max": 0.07, "ece_max": 0.001})
    labels = [1] * 9 + [0] * 91 + [1] + [0] * 99
    estimates = [0.01] * 100 + [0.09] * 100
    fold = _fold(recipe, labels, estimates)
    scores = referee._aggregate(recipe, [fold])
    assert scores["ece"] == pytest.approx(0, abs=1e-14)
    assert scores["adaptive_ece"] == pytest.approx(0.08)
    assert referee._secondary_results(recipe, scores) == {"adaptive_ece_max": False, "ece_max": True}
    assert _fold(recipe, [0, 1], [0.25, 0.75])["adaptive_ece"] == 0  # one bin on a two-row fold
    old = _fold(_recipe("binary", {}), labels, estimates)
    assert "adaptive_ece" not in old
    assert old["error_diagnostics"]["calibration"] == fold["error_diagnostics"]["calibration"]


def test_average_precision_gate_scores_constant_predictor_at_prevalence():
    recipe = _recipe("binary", {"average_precision_min": 0.1, "pr_auc_min": 0.5})
    y, estimates = [1] + [0] * 99, [0.01] * 100
    scores = referee._aggregate(recipe, [_fold(recipe, y, estimates)])
    assert scores["average_precision"] == pytest.approx(0.01)
    assert scores["pr_auc"] == pytest.approx(0.01)
    assert referee._secondary_results(recipe, scores) == {"average_precision_min": False, "pr_auc_min": False}
    assert _fold(recipe, [1, 0], [1, 0])["average_precision"] == 1
    assert _fold(recipe, [0, 0], [0, 0])["average_precision"] == 0
    assert "average_precision" not in _fold(_recipe("binary", {}), y, estimates)


def test_precision_recall_gates_average_single_class_folds():
    recipe = _recipe("binary", {"average_precision_min": 0.5, "pr_auc_min": 0.5})
    all_negative = _fold(recipe, [0, 0], [0.2, 0.8])
    all_positive = _fold(recipe, [1, 1], [0.4, 0.6])
    scores = referee._aggregate(recipe, [all_negative, all_positive])

    assert scores["pr_auc"] == scores["average_precision"] == 0.5
    assert scores["roc_auc"] is None
    assert referee._secondary_results(recipe, scores) == {"average_precision_min": True, "pr_auc_min": True}
