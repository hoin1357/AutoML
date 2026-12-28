"""An explicit static training loss is independent of scoring. Invented CSVs only."""
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from threadpoolctl import threadpool_limits

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_dev as dev, declarative_frozen as frozen, referee
from harness.model_lab._referee_data import make_folds, parse_recipe, prepare_frame


def _sha(data):
    return sha256(data).hexdigest()


def _inputs():
    i = np.arange(150)
    x, z = (i * 11) % 19, (i * 17) % 23
    source = pd.DataFrame({"x": x, "z": z, "y": 2*x - z + (i % 9 == 0)*80}).to_csv(index=False).encode()
    document = {"task": "regression", "target_col": "y", "feature_cols": ["x", "z"],
                "split_mode": "kfold", "n_splits": 3, "seed": 42, "confirmation_fraction": .2,
                "objective_spec": {"metric_id": "rmse"}, "holdout_sha256": "a"*64}
    return source, document


def _action(experiment):
    return json_bytes({"action": "submit_candidate", "experiment": experiment})


@pytest.mark.parametrize("estimator,params", [
    ("linear_regularized", {"alpha": .025}),
    ("hist_gbdt", {"max_iter": 8, "max_depth": 3, "max_leaf_nodes": 5, "min_samples_leaf": 3,
                   "learning_rate": .15, "l2_regularization": .25}),
])
def test_mae_training_rmse_scoring_search_freeze_and_native_prediction(estimator, params, monkeypatch):
    source, document = _inputs()
    recipe = parse_recipe(document)
    experiment = {"estimator_id": estimator, "feature_cols": ["x", "z"], "objective": "mae", "params": params}
    action = _action(experiment)
    search = prepare_frame(source, recipe, search_only=True, preserve_source_rows=True)
    def fit_reference(rows):
        # Independent explicit sklearn configuration, not an assertion about factory names.
        ref = (QuantileRegressor(quantile=.5, solver="highs", solver_options={"threads": 1}, **params)
               if estimator == "linear_regularized" else HistGradientBoostingRegressor(
                   loss="absolute_error", early_stopping=False, random_state=42, **params))
        return ref.fit(rows[["x", "z"]].to_numpy(), rows["y"].to_numpy())
    measured = dev.measure_declarative_dev(action, source, recipe)
    with threadpool_limits(limits=1):
        expected_scores = []
        for fold in make_folds(search, recipe):
            pred = fit_reference(fold.train).predict(fold.evaluation[["x", "z"]].to_numpy())
            expected_scores.append(np.mean((pred - fold.evaluation["y"].to_numpy())**2)**.5)
    assert measured["training_objective"] == "mae" and measured["metric_id"] == "rmse"
    assert measured["fold_scores"] == pytest.approx(expected_scores)
    assert measured["search_rows"] == len(search) == 120 and measured["official_evaluation"] is False

    training = search.to_csv(index=False).encode()
    binding = frozen.FrozenTrainingBinding(_sha(source), _sha(training), canonical_sha256(document),
        referee._engine_digest(), canonical_sha256(experiment), _sha(b"invented decision"), canonical_sha256([]))
    artifact = frozen.fit_frozen(action, training, json_bytes(document), binding)
    digest = _sha(artifact)
    manifest = frozen.read_frozen_manifest(artifact, digest, binding)
    assert manifest["binding"] == asdict(binding)
    assert manifest["objective"] == "mae" and manifest["training_rows"] == len(search)
    assert manifest["parity_max_error"] <= 1e-9
    probes = pd.DataFrame({"x": [-1.5, .25, 8.25, 21.5], "z": [11.2, -1.4, 5.5, 22.5]})
    with threadpool_limits(limits=1):
        native = fit_reference(search).predict(probes.to_numpy())
    monkeypatch.setattr(frozen, "make_standard_estimator", lambda *a, **k: pytest.fail("No replay refit"))
    np.testing.assert_allclose(frozen.predict_frozen(artifact, digest, binding, probes.to_csv(index=False).encode()),
                               native, rtol=1e-9, atol=1e-9)
    # Changing either just the claim, or the chosen loss and its digest, cannot replay this artifact.
    payload = _llm_json.loads(artifact)
    modified = json_bytes({**payload, "objective": "mse"})
    with pytest.raises(ValueError):
        frozen.read_frozen_manifest(modified, _sha(modified), binding)
    other = replace(binding, experiment_sha256=canonical_sha256({**experiment, "objective": "mse"}))
    with pytest.raises(ValueError):
        frozen.read_frozen_manifest(artifact, digest, other)


@pytest.mark.parametrize("task,estimator,changes", [
    ("binary", "hist_gbdt", {"objective": "mae"}),
    ("multiclass", "linear_regularized", {"objective": "mae"}),
    ("regression", "linear_regularized", {}),
    ("regression", "linear_regularized", {"objective": "huber"}),
    ("regression", "hist_gbdt", {"objective": "quantile"}),
    ("regression", "linear_regularized", {"objective": "mae", "params": {"alpha": -1}}),
    ("regression", "linear_regularized", {"objective": "mae", "params": {"alpha": True}}),
    ("regression", "linear_regularized", {"objective": "mae", "params": {"max_iter": 20}}),
    ("regression", "linear_regularized", {"objective": "mae", "params": {"tol": .01}}),
    ("regression", "linear_regularized", {"objective": "mae", "params": {"quantile": .3}}),
    ("regression", "hist_gbdt", {"objective": "mae", "params": {"loss": "squared_error"}}),
])
def test_invalid_static_training_choice_rejected_before_search(task, estimator, changes, monkeypatch):
    _, document = _inputs()
    document["task"] = task
    document.pop("objective_spec")
    recipe = parse_recipe(document)
    experiment = {"estimator_id": estimator, "feature_cols": ["x", "z"], **changes}
    monkeypatch.setattr(dev, "_search_layout", lambda *a, **k: pytest.fail("Must reject before reading Search"))
    with pytest.raises(ValueError):
        dev.measure_declarative_dev(_action(experiment), b"unused", recipe)


@pytest.mark.parametrize("objectives", [
    b'"objective":"mse","objective":"mae"',
    b'"objective":"mae","objective":"mse"',
    b'"objective":"mae","objective":"mae"',
])
def test_ambiguous_literal_objective_rejected_before_search(objectives, monkeypatch):
    _, document = _inputs()
    recipe = parse_recipe(document)
    ambiguous = (b'{"action":"submit_candidate","experiment":{"estimator_id":"linear_regularized",'
                 + objectives + b',"feature_cols":["x","z"]}}')
    monkeypatch.setattr(dev, "_search_layout", lambda *a, **k: pytest.fail("Must reject before reading Search"))
    with pytest.raises(_llm_json.InvalidResponseJSON):
        dev.measure_declarative_dev(ambiguous, b"unused", recipe)
