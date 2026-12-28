"""App-owned literal planner experiments on entirely invented DEV data."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import declarative_dev as port
from harness.model_lab import kitchen
from harness.model_lab._referee_data import make_folds, parse_recipe, prepare_frame


def _case(task="multiclass"):
    v = np.arange(150)
    data = pd.DataFrame({"id": [f"sample-{i}" for i in v],
                         "x": v % 3 if task != "regression" else v,
                         "z": (v * 7) % 17,
                         "target": v % 3 if task != "regression" else 2 * v + 3})
    raw = data.to_csv(index=False).encode()
    document = dict(task=task, target_col="target", feature_cols=["x", "z"], row_id_col="id",
                    split_mode="stratified_kfold" if task != "regression" else "kfold",
                    holdout_sha256=sha256(b"unopened synthetic placeholder").hexdigest(),
                    n_splits=3, confirmation_fraction=.2, seed=42)
    if task != "regression":
        document.update(classes=[2, 0, 1], objective_spec={"metric_id": "balanced_accuracy"})
    return parse_recipe(document), raw


def _action(estimator="linear_regularized", task="multiclass", **options):
    experiment = {"estimator_id": estimator, "objective": "mse" if task == "regression" else "logloss",
                  "feature_cols": ["x", "z"], "task": task, **options}
    return json.dumps({"action": "screen_candidate", "experiment": experiment}).encode()


def test_existing_app_role_syntax_real_models_and_metric(monkeypatch):
    recipe, raw = _case()
    # This port cannot quietly route generated Python through a different
    # runtime or request a model's pickle from an opaque untrusted caller.
    monkeypatch.setattr(kitchen, "_request", lambda *a, **k: pytest.fail("Kitchen must not run"))
    left = port.measure_declarative_dev(_action(params={"C": 10}), raw, recipe)
    right = port.measure_declarative_dev(_action("hist_gbdt", params={"max_iter": 30}), raw, recipe)
    for result in (left, right):
        assert result["status"] == "DEV_SEARCH_MEASURED"
        assert not result["official_evaluation"]
        assert result["metric_id"] == "balanced_accuracy"
        assert result["fold_count"] == 3
        assert result["search_rows"] == 120
        assert result["mean_score"] == pytest.approx(1)
        assert result["worst_score"] == min(result["fold_scores"])
        assert result["execution_kind"] == "trusted_declarative_dev"
        assert set(result) == {"status", "official_evaluation", "execution_kind", "estimator_id",
                               "training_objective", "metric_id", "minimize", "fold_count", "search_rows",
                               "mean_score", "worst_score", "fold_scores"}
    assert left["estimator_id"] != right["estimator_id"]


def test_regression_stock_split_measurement_no_confirmation_rows(monkeypatch):
    recipe, raw = _case("regression")
    search = prepare_frame(raw, recipe, search_only=True, preserve_source_rows=True)
    fold_sets = [set(f.train["x"]) for f in make_folds(search, recipe)]
    seen = []
    original = port.make_standard_estimator

    class Observed:
        def __init__(self, model):
            self.model = model

        def fit(self, x, y):
            seen.append(set(x[:, 0]))
            self.model.fit(x, y)

        def predict(self, x):
            return self.model.predict(x)

    monkeypatch.setattr(port, "make_standard_estimator",
                        lambda *a, **k: Observed(original(*a, **k)))
    score = port.measure_declarative_dev(_action(task="regression", params={"alpha": 0, "tol": 1e-8}), raw, recipe)
    assert seen == fold_sets
    assert score["metric_id"] == "mae"
    assert score["mean_score"] < 1e-5
    assert score["search_rows"] == 120


@pytest.mark.parametrize("action", [
    b'{"action":"submit_candidate","source_code":"def fit(): pass"}',
    b'{"action":"submit_candidate","experiment":{"estimator_id":"linear_regularized","feature_transform":"x"}}',
    _action("lightgbm"),
    _action(params={"callbacks": ["evil"]}),
    _action(params={"C": True}),
    _action("hist_gbdt", params={"max_iter": 100_000}),
    _action(feature_cols=["target"]),
    _action(feature_cols=["id"]),
    _action(objective="mse"),
    _action(task="regression"),
])
def test_reject_nonliteral_or_out_of_scope_actions(monkeypatch, action):
    recipe, raw = _case()
    monkeypatch.setattr(port, "make_standard_estimator", lambda *a, **k: pytest.fail("Must reject before fit"))
    with pytest.raises(ValueError):
        port.measure_declarative_dev(action, raw, recipe)


def test_reject_paths_known_holdout_and_non_numeric(monkeypatch):
    recipe, raw = _case()
    monkeypatch.setattr(port, "make_standard_estimator", lambda *a, **k: pytest.fail("Must reject before fit"))
    for bad in ("file.csv", b"unopened synthetic placeholder", raw.replace(b",0,", b",text,")):
        with pytest.raises(ValueError):
            port.measure_declarative_dev(_action(), bad, recipe)



def test_binary_uses_registered_class_order_and_real_probability_metric():
    v = np.arange(120)
    data = pd.DataFrame({"x": v % 2, "z": (v * 3) % 7, "target": v % 2})
    raw = data.to_csv(index=False).encode()
    recipe = parse_recipe(dict(task="binary", target_col="target", feature_cols=["x", "z"],
                               classes=[1, 0], split_mode="stratified_kfold", n_splits=3,
                               confirmation_fraction=.25, holdout_sha256="b" * 64,
                               objective_spec={"metric_id": "brier"}))
    score = port.measure_declarative_dev(_action(task="binary", params={"C": 10}), raw, recipe)
    assert score["metric_id"] == "brier"
    assert score["mean_score"] < .01
    assert score["search_rows"] == 90


def test_estimator_errors_never_return_raw_observation_values(monkeypatch):
    recipe, raw = _case()
    def fail(*args, **kwargs):
        raise ValueError("synthetic private observation")
    monkeypatch.setattr(port, "make_standard_estimator", fail)
    with pytest.raises(ValueError, match="App DEV estimator") as caught:
        port.measure_declarative_dev(_action(), raw, recipe)
    assert "synthetic private observation" not in str(caught.value)
    assert caught.value.__suppress_context__
