"""Invented fold-local feature experiments and inert model round trips, not official runs."""
import csv
import io
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from statistics import median

import numpy as np
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_dev as dev, declarative_frozen as frozen, referee
from harness.model_lab import declarative_feature_transform as tx
from harness.model_lab._referee_data import parse_recipe, prepare_frame
from harness.model_lab.components.estimators import make_standard_estimator
from harness.model_lab.declarative_partition import materialize_static_dev_partitions


def _sha(raw):
    return sha256(raw).hexdigest()


def _csv(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode()


def _case(task="regression", estimator="linear_regularized", unknown="all_zero"):
    classes = [1, 0] if task == "binary" else [2, 0, 1] if task == "multiclass" else []
    document = {"task": task, "target_col": "y", "feature_cols": ["color", "x"], "row_id_col": "id",
                "column_types": {"color": "categorical", "x": "number"}, "classes": classes, "seed": 42,
                "split_mode": "kfold", "n_splits": 3, "confirmation_fraction": .2, "holdout_sha256": "a" * 64}
    features = {"color": {"kind": "one_hot", "missing_tokens": [""], "missing": "bucket", "unknown": unknown},
                "x": {"kind": "numeric", "missing_tokens": ["", "?"], "impute": "median", "constant": None}}
    params = ({"max_iter": 7, "max_depth": 2, "min_samples_leaf": 3} if estimator == "hist_gbdt"
              else {"alpha": .1} if task == "regression" else {"C": 2})
    exp = {"estimator_id": estimator, "objective": "mse" if task == "regression" else "logloss",
           "feature_cols": ["color", "x"], "params": params,
           "preprocessing": {"version": tx.TRANSFORM_VERSION, "features": features}}
    rows = [[f"t{i}", ["NA", "001", "1", "", "quote,\nnext", "자두"][i % 6],
             "?" if i % 7 == 0 else str(i), i % (len(classes) or 13)] for i in range(150)]
    header = ["id", "color", "x", "y"]
    raw = _csv(header, rows)
    recipe = parse_recipe(document)
    search = prepare_frame(raw, recipe, search_only=True, preserve_source_rows=True)
    for i in set(range(len(rows))) - set(search.index):
        rows[i][1:3] = ["confirmation-only", "not a number"]
    # One rare category among the actual Search rows. It must not enter any
    # vocabulary in which its row belongs to validation.
    rows[int(search.index[3])][1] = "rare"
    raw = _csv(header, rows)
    action = json_bytes({"action": "submit_candidate", "experiment": exp})
    return recipe, document, rows, raw, action, exp


def _admit(recipe, doc, raw, exp):
    part = materialize_static_dev_partitions(raw, json_bytes(doc), expected_development_sha256=_sha(raw),
                                            expected_recipe_sha256=canonical_sha256(doc))
    binding = frozen.FrozenTrainingBinding(_sha(raw), _sha(part.training_csv), canonical_sha256(doc),
                                           referee._engine_digest(), canonical_sha256(exp), _sha(b"choice"),
                                           canonical_sha256(list(recipe.classes)))
    return part, binding


def test_each_fold_fits_only_its_own_exact_raw_lexemes(monkeypatch):
    recipe, _, rows, raw, action, exp = _case()
    _, _, _, folds, _ = dev._search_layout(raw, recipe)
    seen = []
    fit = tx.fit_transform_state
    def watch(spec, names, types, train_rows):
        state = fit(spec, names, types, train_rows)
        seen.append((train_rows, state))
        return state
    monkeypatch.setattr(tx, "fit_transform_state", watch)
    result = dev.measure_declarative_dev(action, raw, recipe, feature_transform_version=tx.TRANSFORM_VERSION)
    assert result["official_evaluation"] is False and result["fold_count"] == 3
    assert result["feature_transform_version"] == tx.TRANSFORM_VERSION
    assert result["preprocessing_sha256"] == canonical_sha256(exp["preprocessing"])
    assert len(seen) == len(folds)
    for (train_rows, state), fold in zip(seen, folds):
        assert train_rows == [tuple(rows[i][1:3]) for i in fold.train.index]
        words = {item["value"] for item in state["columns"][0]["vocabulary"] if item["tag"] == "value"}
        assert {"001", "1", "NA", "자두", "quote,\nnext"} <= words
        assert "confirmation-only" not in words
        assert ("rare" in words) == any(row[0] == "rare" for row in train_rows)
        assert state["columns"][1]["fill"] == median(float(v) for _,v in train_rows if v not in ("", "?"))
    assert "rare" not in repr(result) and "vocabulary" not in result


def test_unknown_validation_category_policy_is_not_changed_automatically():
    recipe, _, _, raw, action, _ = _case(unknown="reject")
    with pytest.raises(ValueError, match="DEV estimator"):
        dev.measure_declarative_dev(action, raw, recipe, feature_transform_version=tx.TRANSFORM_VERSION)


@pytest.mark.parametrize("estimator", ["linear_regularized", "hist_gbdt"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_static_transformed_artifact_native_parity_and_no_refit(task, estimator, monkeypatch):
    recipe, doc, _, raw, action, exp = _case(task, estimator)
    parts, binding = _admit(recipe, doc, raw, exp)
    artifact = frozen.fit_frozen(action, parts.training_csv, json_bytes(doc), binding,
                                 feature_transform_version=tx.TRANSFORM_VERSION)
    digest = _sha(artifact)
    payload = _llm_json.loads(artifact)
    manifest = frozen.read_frozen_manifest(artifact, digest, binding)
    assert manifest["schema_version"] == frozen.TRANSFORMED_MODEL_SCHEMA
    assert manifest["feature_cols"] == ["color", "x"] and manifest["encoded_width"] > len(manifest["feature_cols"])
    assert manifest["transform_sha256"] == tx.transform_state_sha256(payload["transform_state"])
    assert "confirmation-only" not in repr(payload)
    assert "rare" not in repr(manifest) and "transform_state" not in manifest
    assert manifest["training_rows"] == 120 and manifest["parity_max_error"] <= 1e-9
    header, rows = frozen._read_csv(parts.training_csv)
    proj = [[row[header.index(key)] for key in exp["feature_cols"]] for row in rows]
    state = tx.fit_transform_state(exp["preprocessing"], exp["feature_cols"], recipe.column_types, proj)
    labels = [int(r[-1]) for r in rows]
    y = labels if task == "regression" else [recipe.classes.index(v) for v in labels]
    X = tx.apply_transform_state(state, proj)
    native = make_standard_estimator(estimator, task=task, objective=exp["objective"], seed=42, params=exp["params"])
    native.fit(X, y)
    probe = [["001", ""], ["1", "?"], ["NA", "17.1"], ["", "-2.1"], ["unseen", "1"], ["quote,\nnext", "88"]]
    X_test = tx.apply_transform_state(state, probe)
    expected = native.predict(X_test) if task == "regression" else native.predict_proba(X_test)
    if task == "binary":
        expected = expected[:, 1]
    monkeypatch.setattr(tx, "fit_transform_state", lambda *a, **kw: pytest.fail("Prediction cannot refit transforms."))
    monkeypatch.setattr(frozen, "make_standard_estimator", lambda *a, **kw: pytest.fail("Prediction cannot refit."))
    outputs = frozen.predict_frozen(artifact, digest, binding, _csv(exp["feature_cols"], probe))
    np.testing.assert_allclose(outputs, expected, atol=1e-9, rtol=1e-9)
    for invalid in (b"color,x,y\n001,1,0\n", b"x,color\n1,001\n", b"color,x\n001,rubbish\n"):
        with pytest.raises(ValueError):
            frozen.predict_frozen(artifact, digest, binding, invalid)


def test_default_path_rejects_policy_and_profile_requires_exact_role_plan():
    recipe, doc, _, raw, action, exp = _case()
    parts, binding = _admit(recipe, doc, raw, exp)
    with pytest.raises(ValueError):
        dev.measure_declarative_dev(action, raw, recipe)
    with pytest.raises(ValueError):
        frozen.fit_frozen(action, parts.training_csv, json_bytes(doc), binding)
    for field in ("preprocessing", "column", "category_type", "clock", "profile", "id", "target"):
        new = deepcopy(exp); r = recipe; version = tx.TRANSFORM_VERSION
        if field == "preprocessing":
            del new[field]
        elif field == "column":
            del new["preprocessing"]["features"]["color"]
        elif field == "category_type":
            r = replace(r, column_types={"color": "number", "x": "number"})
        elif field == "clock":
            r = replace(r, origin_col="x")
        elif field == "profile":
            version = "unrecognized"
        else:
            new["feature_cols"][0] = "id" if field == "id" else "y"
        with pytest.raises(ValueError):
            dev.measure_declarative_dev(json_bytes({"action": "submit_candidate", "experiment": new}), raw, r,
                                        feature_transform_version=version)


@pytest.mark.parametrize("damage", ["width", "coef", "hash", "median", "schema", "policy", "legacy-field"])
def test_state_or_field_tampering_even_with_recomputed_outer_digest(damage):
    recipe, doc, _, raw, action, exp = _case()
    parts, binding = _admit(recipe, doc, raw, exp)
    art = frozen.fit_frozen(action, parts.training_csv, json_bytes(doc), binding,
                            feature_transform_version=tx.TRANSFORM_VERSION)
    p = _llm_json.loads(art)
    if damage == "width": p["encoded_width"] += 1
    elif damage == "coef": p["model"]["coef"][0].pop()
    elif damage == "hash": p["transform_sha256"] = "a" * 64
    elif damage == "median": p["transform_state"]["columns"][1]["fill"] += 1
    elif damage == "schema": p["schema_version"] = "trusted-numeric-model.v1"
    elif damage == "policy":
        p["transform_state"]["spec"]["features"]["color"]["unknown"] = "reject"
        p["transform_sha256"] = canonical_sha256(p["transform_state"])
    else:
        p["schema_version"] = "trusted-numeric-model.v1"
        for key in ("encoded_width","transform_sha256","transform_version","transform_state"):
            p.pop(key)
    changed = json_bytes(p)
    with pytest.raises(ValueError):
        frozen.read_frozen_manifest(changed, _sha(changed), binding)
