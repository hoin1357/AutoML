"""Actual trusted estimator fit and inert artifact replay, invented inputs only."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_frozen as frozen, referee
from harness.model_lab._referee_data import parse_recipe, prepare_frame, resolve_classes
from harness.model_lab.components.estimators import make_standard_estimator
from harness.model_lab.declarative_dev import _numeric


def _sha(raw):
    return sha256(raw).hexdigest()


def _case(task="multiclass", estimator="hist_gbdt", *, inferred=False):
    v = np.arange(180)
    data = pd.DataFrame({"x": v % 9, "z": (v * 3) % 13})
    if task == "regression":
        data["target"] = data["x"] * 2 + data["z"] / 3
        classes = []
    elif task == "binary":
        data["target"] = v % 2
        classes = [1, 0]
    else:
        data["target"] = v % 3
        classes = [2, 0, 1]
    source = data.to_csv(index=False).encode()
    document = dict(task=task, target_col="target", feature_cols=["x", "z"], classes=[] if inferred else classes,
                    split_mode="kfold", confirmation_fraction=.2, n_splits=3, seed=42,
                    holdout_sha256="a" * 64)
    recipe = parse_recipe(document)
    # The app owns the split. The final-fit function receives only this
    # immutable Search CSV, not the original source or any evaluation input.
    search = prepare_frame(source, recipe, search_only=True, preserve_source_rows=True)
    admitted = search.to_csv(index=False).encode()
    classes = list(resolve_classes(recipe, search).classes)
    params = ({"max_iter": 12, "max_depth": 3, "min_samples_leaf": 3} if estimator == "hist_gbdt"
              else {"alpha": .1, "tol": 1e-8} if task == "regression" else {"C": 2, "tol": 1e-8})
    experiment = {"estimator_id": estimator, "objective": "mse" if task == "regression" else "logloss",
                  "feature_cols": ["x", "z"], "params": params}
    action = json_bytes({"action": "submit_candidate", "experiment": experiment})
    binding = frozen.FrozenTrainingBinding(
        _sha(source), _sha(admitted), canonical_sha256(document), referee._engine_digest(),
        canonical_sha256(experiment), _sha(b"invented explicit app role choice"), canonical_sha256(classes),
    )
    probe = pd.DataFrame({"x": [0., .75, 4., 9., -.1, 17.], "z": [5., 3., 12., 0., -2., 25.]})
    return action, admitted, json_bytes(document), binding, recipe, experiment, classes, probe


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("estimator", ["linear_regularized", "hist_gbdt"])
def test_real_fit_and_exact_inert_replay(task, estimator, monkeypatch):
    action, admitted, document, binding, recipe, spec, classes, probe = _case(task, estimator)
    seen = []
    def watch(data, recipe, *args, **kwargs):
        assert data == admitted and not kwargs.get("search_only", False)
        seen.append(True)
        return prepare_frame(data, recipe, *args, **kwargs)
    monkeypatch.setattr(frozen, "prepare_frame", watch)
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    digest = _sha(artifact)
    manifest = frozen.read_frozen_manifest(artifact, digest, binding)
    assert seen == [True]
    assert manifest["classes"] == classes
    assert manifest["training_rows"] == 144
    assert manifest["parity_max_error"] <= 1e-9
    assert "model" not in manifest
    # Compare with a genuine native estimator trained on exactly the same
    # Search snapshot. The artifact replay does not train/load an estimator.
    train = prepare_frame(admitted, recipe)
    X = _numeric(train, ("x", "z"))
    y = train.target if task == "regression" else [classes.index(label) for label in train.target]
    native = make_standard_estimator(estimator, task=task, objective=spec["objective"], seed=42, params=spec["params"])
    native.fit(X, y)
    expected = native.predict(probe.to_numpy()) if task == "regression" else native.predict_proba(probe.to_numpy())
    if task == "binary":
        expected = expected[:, 1]
    monkeypatch.setattr(frozen, "make_standard_estimator", lambda *a, **k: pytest.fail("Prediction must not refit."))
    actual = frozen.predict_frozen(artifact, digest, binding, probe.to_csv(index=False).encode())
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def test_inferred_class_order_and_wrong_training_recipe_or_decision_bindings():
    action, admitted, document, binding, *_ = _case(inferred=True)
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    manifest = frozen.read_frozen_manifest(artifact, _sha(artifact), binding)
    assert manifest["classes"] == [0, 1, 2]
    for changed in (
        replace(binding, training_sha256="b"*64),
        replace(binding, source_sha256=binding.training_sha256),
        replace(binding, recipe_sha256="b"*64),
        replace(binding, experiment_sha256="b"*64),
        replace(binding, class_order_sha256="b"*64),
        replace(binding, engine_sha256="b"*64),
    ):
        with pytest.raises(ValueError):
            frozen.fit_frozen(action, admitted, document, changed)
    # A different final decision receipt may not load an already-frozen artifact.
    with pytest.raises(ValueError):
        frozen.read_frozen_manifest(artifact, _sha(artifact), replace(binding, decision_sha256="b"*64))


def test_frozen_digest_strict_feature_only_and_input_limits():
    action, admitted, document, binding, *_, probe = _case("regression", "linear_regularized")
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    for data in (
        b"x,z,target\n1,2,3\n", b"z,x\n1,2\n", b"x\n1\n", b"x,z\nInfinity,2\n",
        b"x,z\n1e123,2\n", b"x,z\na,2\n", b"x,z\n",
    ):
        with pytest.raises(ValueError):
            frozen.predict_frozen(artifact, _sha(artifact), binding, data)
    with pytest.raises(ValueError):
        frozen.predict_frozen(artifact, "b"*64, binding, probe.to_csv(index=False).encode())


def _repeated_csv(rows, columns, cell=b"1"):
    header = b",".join(f"c{i}".encode() for i in range(columns)) + b"\n"
    return header + (b",".join([cell] * columns) + b"\n") * rows


def test_expanded_label_free_batch_predicts_without_refitting(monkeypatch):
    action, admitted, document, binding, *_ = _case("regression", "linear_regularized")
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    digest = _sha(artifact)
    expected = frozen.predict_frozen(artifact, digest, binding, b"x,z\n1,2\n")
    monkeypatch.setattr(frozen, "make_standard_estimator", lambda *a, **k: pytest.fail("Prediction must not refit."))
    prediction = frozen.predict_frozen(artifact, digest, binding, b"x,z\n" + b"1,2\n" * 50_000)
    assert prediction.shape == (50_000,)
    np.testing.assert_allclose(prediction, expected[0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("rows, columns, cell, message", [
    (50_001, 2, b"1", "dimensions"),
    (20_001, 64, b"1", "Expanded CSV cell count"),
    (20_000, 64, b"0" * 14, "Expanded CSV cell count"),
])
def test_over_budget_input_rejected_before_full_csv_materialization(monkeypatch, rows, columns, cell, message):
    original = frozen.csv.reader
    passes = []
    def watch(*args, **kwargs):
        passes.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(frozen.csv, "reader", watch)
    with pytest.raises(ValueError, match=message):
        frozen._read_csv(_repeated_csv(rows, columns, cell))
    # The shared preflight alone inspects the rejected input; the subsequent
    # full row-list parser must not run.
    assert passes == [True]


def test_legacy_rectangle_expanded_bytes_and_original_csv_field_rules():
    header, records = frozen._read_csv(_repeated_csv(20_000, 64))
    assert len(header) == 64 and len(records) == 20_000 and records[-1] == ["1"] * 64
    raw = _repeated_csv(17_000, 1, b"0" * 1024)
    assert len(raw) > 16 * 1024**2
    header, records = frozen._read_csv(raw)
    assert header == ["c0"] and len(records) == 17_000 and records[-1] == ["0" * 1024]
    raw = b'\xef\xbb\xbf ,"' + b'x' * 1024 + b'"\r\n"1","2\r\n3"\r\n'
    assert frozen._read_csv(raw) == ([" ", "x" * 1024], [["1", "2\r\n3"]])
    for invalid in (
        b"\n1\n", b"c,c\n1,2\n", b"x" * 1025 + b"\n1\n",
        b"x\n\n1\n", b"x\n" + b"1" * 1025 + b"\n",
    ):
        with pytest.raises(ValueError):
            frozen._read_csv(invalid)


def test_engine_mismatch_never_uses_frozen_input_or_refits(monkeypatch):
    action, admitted, document, binding, *_ = _case("regression", "linear_regularized")
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    digest = _sha(artifact)
    monkeypatch.setattr(referee, "_engine_digest", lambda: "b" * 64)
    monkeypatch.setattr(frozen, "_read_csv", lambda *a, **k: pytest.fail("Mismatched engine must not read features."))
    monkeypatch.setattr(frozen, "make_standard_estimator", lambda *a, **k: pytest.fail("Mismatched engine must not refit."))
    with pytest.raises(ValueError, match="exact current pinned evaluation engine"):
        frozen.read_frozen_manifest(artifact, digest, binding)
    with pytest.raises(ValueError, match="exact current pinned evaluation engine"):
        frozen.predict_frozen(artifact, digest, binding, b"x,z\n1,2\n")


@pytest.mark.parametrize("damage", ["cycle", "shared", "unreachable", "feature", "width", "nonnumeric"])
def test_artifact_tree_topology_rejected_even_with_matching_bytes_digest(damage):
    action, admitted, document, binding, *_ = _case("multiclass", "hist_gbdt")
    artifact = frozen.fit_frozen(action, admitted, document, binding)
    modified = frozen._llm_json.loads(artifact)
    model = modified["model"]
    tree = model["iterations"][0][0]
    assert len(tree[0]) == 4
    if damage == "cycle":
        tree[0][2] = 0
    elif damage == "shared":
        tree[0][2] = tree[0][3]
    elif damage == "unreachable":
        tree.append([0.])
    elif damage == "feature":
        tree[0][0] = 1000
    elif damage == "width":
        model["iterations"][0].append(deepcopy(tree))
    else:
        tree[0][1] = "bad"
    raw = json_bytes(modified)
    with pytest.raises(ValueError):
        frozen.predict_frozen(raw, _sha(raw), binding, b"x,z\n1,2\n")
