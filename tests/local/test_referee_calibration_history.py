import pickle

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import kitchen, referee


@pytest.mark.parametrize("grouped", [False, True], ids=["stratified", "grouped"])
def test_empirical_threshold_uses_unseen_training_predictions_in_search_and_freeze(tmp_path, monkeypatch, grouped):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    key = np.arange(72)
    labels = key % 2
    frame = pd.DataFrame({"key": key, "hint": np.where(labels, 0.2, 0.1), "label": labels})
    document = {
        "task": "binary", "target_col": "label", "classes": [0, 1], "n_splits": 3,
        "split_mode": "group_kfold" if grouped else "stratified_kfold",
        "feature_cols": ["key", "hint"], "categorical_rule_baselines": ["key"],
        "threshold_policy": "empirical_calibration", "gate_metric": "avg_decision_cost",
        "miss_cost": 2.0, "false_alarm_cost": 1.0, "holdout_sha256": "a" * 64,
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    }
    if grouped:
        document["group_col"] = "household"
        frame["household"] = key // 4
    recipe = referee.parse_recipe(document)
    fit_calls = []

    # A memorizer returns the training label for known records, and a lower
    # probability scale on fresh records. In-sample fitting selects 1.0.
    def replay(source, model_bytes, batches, target_col, *, timeout):
        lookup = pickle.loads(model_bytes)
        return [batch["key"].map(lookup).fillna(batch["hint"]).to_numpy() for batch, _ in batches]

    def memorize(source, train, batches, target_col, context, *, timeout, verify_parity=True,
                 execution_profile="official_reproducible"):
        model_bytes = pickle.dumps(train.set_index("key")[target_col].to_dict())
        for batch, _ in batches:
            assert target_col not in batch
            fit_calls.append((set(train["key"]), set(batch["key"])))
        outputs = replay(source, model_bytes, batches, target_col, timeout=timeout)
        return kitchen.KitchenBatchResult(outputs, model_bytes, 0.0)

    monkeypatch.setattr(kitchen, "run_candidate_batches", memorize)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", replay)
    source = """\
def fit(train_df, target_col, context):
    return train_df.set_index("key")[target_col].to_dict()

def predict(eval_df, model_state, context):
    return eval_df["key"].map(model_state).fillna(eval_df["hint"]).to_numpy()
"""
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source, encoding="utf-8")
    screen = referee.quick_screen_candidate(candidate, document, frame)
    assert screen["threshold_policy"] == "empirical_calibration"
    assert screen["primary_score"] == 0.0
    features = ("key", "hint")
    fold, = referee.make_folds(frame, recipe, fold_id=screen["fold_id"])
    scored, checks, _ = referee._candidate_fold(source, frame, fold, recipe, features, {"avg_decision_cost": 1.0})
    assert scored["metrics"]["threshold"] == pytest.approx(0.2)
    assert scored["metrics"]["avg_decision_cost"] == screen["primary_score"]
    assert all(check["passed"] for check in checks)

    fit_calls.clear()
    snapshots, _, _ = referee._freeze_state(
        source, frame, recipe, {"all_features": features}, "all_features",
        "category_prior:key", None, "deploy_ml",
    )
    policy = pickle.loads(snapshots["policy.pkl"])
    assert policy["ml_threshold"] == pytest.approx(0.2)
    # Each inner fold sees fresh category keys. Its rule can only learn the class
    # prior; on its own rows its smoothed positive-category score would be 0.75.
    assert 0.4 < policy["rule_thresholds"]["category_prior:key"] < 0.6

    held_keys = []
    for fitted, held in fit_calls:
        if len(fitted) == len(frame):
            continue  # The final, full-data model runs a separate parity probe.
        assert fitted.isdisjoint(held)
        if grouped:
            assert {key // 4 for key in fitted}.isdisjoint(key // 4 for key in held)
        held_keys.extend(held)
    assert sorted(held_keys) == list(frame["key"])


@pytest.mark.parametrize(("rolling", "mae"), [(False, 20.0), (True, 40.0 / 3)])
def test_temporal_rule_only_rolls_validation_labels_after_publication(rolling, mae):
    dates = pd.date_range("2025-01-01", periods=5, tz="UTC")
    data = pd.DataFrame({
        "origin": dates, "outcome": dates, "published": dates, "value": [0, 0, 20, 20, 20],
    })
    # The first validation label becomes public exactly at the second decision.
    data.loc[2, "published"] = dates[3]
    document = {
        "task": "regression", "split_mode": "chronological", "target_col": "value",
        "origin_col": "origin", "target_on_col": "outcome", "available_on_col": "published",
        "folds": [{"train_end": "2025-01-02", "validation_start": "2025-01-03", "validation_end": "2025-01-05"}],
        "holdout_start": "2025-01-06", "holdout_sha256": "b" * 64,
        "temporal_rule_baselines": {"latest": {"operation": "trailing_mean", "periods": 1}},
        "gate": {"mean_max": 20, "worst_max": 20, "min_gain": 0},
    }
    if rolling:
        document["history_policy"] = "rolling_observed"
    recipe = referee.parse_recipe(document)
    frame = referee.prepare_frame(data, recipe)
    fold, = referee.make_folds(frame, recipe)
    rules = referee._score_rules(fold, recipe, (), frame)
    assert rules["temporal:latest"]["mae"] == pytest.approx(mae)


def _grouped_binary_recipe():
    return {
        "task": "binary", "target_col": "label", "classes": [0, 1],
        "split_mode": "group_kfold", "group_col": "group", "n_splits": 2, "feature_cols": ["x"],
        "threshold_policy": "empirical_calibration", "miss_cost": 3, "false_alarm_cost": 1,
        "holdout_sha256": "c" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    }


def test_empirical_calibration_falls_back_to_registered_costs_for_single_positive_group(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    groups = np.repeat(np.arange(4), 2)
    frame = pd.DataFrame({"group": groups, "x": np.arange(len(groups)), "label": (groups == 2).astype(int)})
    document = _grouped_binary_recipe()
    recipe = referee.parse_recipe(document)
    outer = next(fold for fold in referee.make_folds(frame, recipe) if fold.train["label"].nunique() == 2)
    fit_sizes = []

    def fit(source, train, batches, target_col, context, *, timeout, verify_parity=True,
            execution_profile="official_reproducible"):
        assert set(train[target_col]) == {0, 1}
        fit_sizes.append(len(train))
        return kitchen.KitchenBatchResult([np.full(len(batch), 0.2) for batch, _ in batches], b"model", 0.0)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    candidate = tmp_path / "candidate.py"
    source = "def fit(train_df, target_col, context): return 0.2\ndef predict(eval_df, model_state, context): return [model_state] * len(eval_df)\n"
    candidate.write_text(source, encoding="utf-8")
    screen = referee.quick_screen_candidate(candidate, document, frame, fold_id=outer.fold_id)
    assert screen["threshold_policy"] == "empirical_calibration"
    assert screen["threshold_fallback"] == "bayes_cost"

    snapshots, _, _ = referee._freeze_state(
        source, frame, recipe, {"all_features": ("x",)}, "all_features", "group_prior", None, "deploy_ml",
    )
    policy = pickle.loads(snapshots["policy.pkl"])
    assert policy["ml_threshold"] == policy["rule_thresholds"]["group_prior"] == 0.25
    assert fit_sizes == [len(outer.train), len(frame)]


def test_grouped_calibration_repartitions_one_class_training_folds():
    recipe = referee.parse_recipe(_grouped_binary_recipe())
    groups = np.repeat(np.arange(4), 2)
    frame = pd.DataFrame({"group": groups, "x": np.arange(len(groups)), "label": 0})
    # Both labels have two separate groups. Plain GroupKFold accidentally puts
    # both groups for each label on the same side.
    ordinary = referee.make_folds(frame, recipe)
    frame.loc[ordinary[0].evaluation.index, "label"] = 1
    assert all(fold.train["label"].nunique() == 1 for fold in referee.make_folds(frame, recipe))
    folds = referee._calibration_folds(frame, recipe)
    held = []
    for fold in folds:
        assert set(fold.train["label"]) == {0, 1}
        assert set(fold.train["group"]).isdisjoint(fold.evaluation["group"])
        held.extend(fold.evaluation.index)
    assert sorted(held) == list(frame.index)


def _chronological_binary_recipe(metric):
    return {
        "task": "binary", "split_mode": "chronological", "target_col": "label", "classes": [0, 1],
        "origin_col": "origin", "target_on_col": "outcome", "available_on_col": "published",
        "folds": [{"train_end": "2025-01-04", "validation_start": "2025-01-05", "validation_end": "2025-01-08"}],
        "holdout_start": "2025-01-09", "holdout_sha256": "d" * 64, "feature_cols": ["x"],
        "threshold_policy": "empirical_calibration", "gate_metric": metric,
        "miss_cost": 3, "false_alarm_cost": 1,
    }


@pytest.mark.parametrize("metric", ["roc_auc", "pr_auc"])
def test_chronological_search_scores_ranking_when_first_positive_is_at_last_training_origin(
    tmp_path, monkeypatch, metric,
):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    dates = pd.date_range("2025-01-01", periods=8, tz="UTC")
    labels = np.array([0, 0, 0, 1, 0, 1, 0, 0])
    frame = pd.DataFrame({
        "origin": dates, "outcome": dates, "published": dates,
        "label": labels, "x": np.where(labels, 0.2, 0.1),
    })
    document = _chronological_binary_recipe(metric)
    candidate = tmp_path / "candidate.py"
    source = """\
def fit(train_df, target_col, context):
    return None

def predict(eval_df, model_state, context):
    return eval_df["x"].fillna(0.1).clip(0.0, 1.0).to_numpy()
"""
    candidate.write_text(source, encoding="utf-8")

    def replay(source, model_bytes, batches, target_col, *, timeout):
        return [batch["x"].fillna(0.1).clip(0.0, 1.0).to_numpy() for batch, _ in batches]

    def fit(source, train, batches, target_col, context, *, timeout, **kwargs):
        assert list(train[target_col]) == [0, 0, 0, 1]
        estimates = replay(source, b"model", batches, target_col, timeout=timeout)
        return kitchen.KitchenBatchResult(estimates, b"model", 0.0)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", replay)

    development = tmp_path / "development.csv"
    frame.to_csv(development, index=False)
    screen = referee.quick_screen_candidate(candidate, document, development, include_blend_inputs=True)
    assert screen["primary_score"] == 1.0
    assert screen["threshold_fallback"] == "bayes_cost"
    assert screen["_blend_inputs"]["calibration_targets"] is None

    report = referee.run_development(candidate, document, development, tmp_path / "search", evaluate_confirmation=False)
    result, = report["folds"]
    assert report["leakage_check"]["passed"] is True, report["leakage_check"]
    assert report["search_qualified"] is True
    assert result["threshold_fallback"] == "bayes_cost"
    assert result["metrics"][metric] == 1.0
    assert result["metrics"]["threshold"] == 0.25

    recipe = referee.parse_recipe(document)
    training = referee.prepare_frame(frame.iloc[:4], recipe)
    snapshots, _, _ = referee._freeze_state(
        source, training, recipe, {"all_features": ("x",)}, "all_features", "class_prior", None, "deploy_ml",
    )
    policy = pickle.loads(snapshots["policy.pkl"])
    assert policy["threshold_fallback"] == "bayes_cost"
    assert policy["ml_threshold"] == policy["rule_thresholds"]["class_prior"] == 0.25


def test_chronological_calibration_requires_publication_strictly_before_evaluation():
    recipe = referee.parse_recipe(_chronological_binary_recipe("roc_auc"))
    dates = pd.date_range("2025-01-01", periods=4, tz="UTC")
    frame = referee.prepare_frame(pd.DataFrame({
        "origin": dates, "outcome": dates, "published": dates, "label": [0, 1, 0, 0], "x": 0,
    }), recipe)
    frame.loc[1, "published"] = dates[-1]
    assert referee._calibration_folds(frame, recipe) == []

    frame.loc[1, "published"] = dates[-2]
    fold, = referee._calibration_folds(frame, recipe)
    boundary = fold.evaluation["origin"].min()
    assert boundary == dates[-1]
    assert fold.train["published"].lt(boundary).all()
    assert fold.train["outcome"].lt(boundary).all()
    assert set(fold.train["label"]) == {0, 1}
    assert list(fold.evaluation["label"]) == [0]
