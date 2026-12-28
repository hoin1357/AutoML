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
                               "mean_score", "worst_score", "fold_scores", "class_resolution_sha256", "class_count"}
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


def test_mechanical_class_order_from_original_search_does_not_include_confirmation():
    from harness.contracts.common import canonical_sha256
    from harness.model_lab._referee_data import static_confirmation_indices

    v = np.arange(150)
    frame = pd.DataFrame({"id": [f"sample-{i}" for i in v], "x": v % 3, "z": v % 17,
                          "target": v % 3})
    document = dict(task="multiclass", target_col="target", feature_cols=["x", "z"],
                    row_id_col="id", split_mode="kfold", confirmation_fraction=.2, seed=42,
                    n_splits=3, holdout_sha256="b" * 64, objective_spec={"metric_id": "balanced_accuracy"})
    original = parse_recipe(document)
    train, confirmation = static_confirmation_indices(frame, original)
    # These values exist only in the app's locked Confirmation rows.
    frame.loc[confirmation, "target"] = 99
    raw = frame.to_csv(index=False).encode()
    resolution = port.resolve_declarative_class_order(raw, original)
    assert resolution == {"source": "search_only", "classes": [0, 1, 2],
                          "search_rows": len(train), "development_sha256": sha256(raw).hexdigest()}
    assert original.classes == ()
    measured = port.measure_declarative_dev(_action(), raw, original)
    assert measured["class_count"] == 3
    assert measured["class_resolution_sha256"] == canonical_sha256(resolution)
    assert "classes" not in measured
    assert measured["search_rows"] == len(train)
    # A different approved explicit order is preserved, never sorted again.
    registered = parse_recipe({**document, "classes": [2, 0, 1]})
    explicit = port.resolve_declarative_class_order(raw, registered)
    assert explicit["source"] == "registered"
    assert explicit["classes"] == [2, 0, 1]
    assert canonical_sha256(explicit) != canonical_sha256(resolution)
    # Changing source bytes changes the mapping commitment even when labels stay the same.
    frame.loc[train[0], "z"] += 1
    assert canonical_sha256(port.resolve_declarative_class_order(frame.to_csv(index=False).encode(), original)) != canonical_sha256(resolution)


@pytest.mark.parametrize("task, labels, explicit", [
    ("binary", [0, 1, 2], []),
    ("multiclass", [0, 1], []),
    ("multiclass", list(range(17)), []),
    ("multiclass", [0, 1, 2], [0, 1, 2, 3]),
])
def test_invalid_class_population_rejected_before_fit(task, labels, explicit, monkeypatch):
    v = np.arange(200)
    frame = pd.DataFrame({"x": v, "z": v % 7, "target": [labels[i % len(labels)] for i in v]})
    raw = frame.to_csv(index=False).encode()
    recipe = parse_recipe(dict(task=task, target_col="target", feature_cols=["x", "z"],
                               split_mode="kfold", n_splits=3, confirmation_fraction=.2,
                               classes=explicit, holdout_sha256="b" * 64))
    monkeypatch.setattr(port, "make_standard_estimator", lambda *args, **kwargs: pytest.fail("Must reject invalid classes before fitting"))
    with pytest.raises(ValueError, match="Search class order"):
        port.resolve_declarative_class_order(raw, recipe)
    with pytest.raises(ValueError, match="Search class order"):
        port.measure_declarative_dev(_action(task=task), raw, recipe)
