from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import referee
from harness.model_lab._referee_data import Fold, make_confirmation_folds, make_folds, parse_recipe, prepare_frame
from harness.model_lab._referee_evidence import (
    score_search_slices, scoring_population, search_native_importance, search_permutation_importance,
)
from harness.model_lab._referee_metrics import score_fold
from harness.model_lab.components._importance import native_feature_importance, sanitize_native_importance
from harness.model_lab.components.pipeline import ModularPipeline
from harness.model_lab.oof_cache import SearchOOFCache


IDENTITY = {"contract_id": "contract", "data_sha256": "b" * 64, "bundle_id": "bundle"}


@pytest.mark.parametrize("stage", ["confirmations", "holdouts"])
def test_search_restart_checks_frozen_recipe_without_writing_registry(tmp_path, monkeypatch, stage):
    ledger = tmp_path / "registry"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    document = {"task": "regression", "target_col": "sales", "split_mode": "kfold",
                "holdout_sha256": "a" * 64, "holdout_identity_sha256": "b" * 64}
    recipe = parse_recipe(document)
    digests = recipe.holdout_digests
    development = "c" * 64
    assert referee.registered_recipe(digests, development) is None
    referee.check_registered_recipe(digests, development, document)
    assert not ledger.exists()
    with pytest.raises(ValueError, match="reserved evaluation"):
        referee.register_search_recipe([digests[0]], development, document)
    assert not ledger.exists()
    referee.register_search_recipe(digests, development, document)
    referee.register_search_recipe(digests, development, document)
    with pytest.raises(ValueError, match="preregistered"):
        referee.register_search_recipe(digests, development, {**document, "target_col": "returns"})
    assert not (ledger / "confirmations").exists() and not (ledger / "holdouts").exists()
    before = {path: path.read_bytes() for path in ledger.rglob("*.json")}
    assert referee.registered_recipe(digests, development) == document
    assert referee.registered_recipe([digests[1]], development) == document
    referee.check_registered_recipe(digests, development, document)
    with pytest.raises(ValueError, match="preregistered"):
        referee.check_registered_recipe(digests, development, {**document, "target_col": "returns"})
    with pytest.raises(ValueError, match="preregistered"):
        referee.registered_recipe(digests, "d" * 64)
    with pytest.raises(ValueError, match="preregistered"):
        referee.registered_recipe([*digests, "e" * 64], development)
    assert {path: path.read_bytes() for path in ledger.rglob("*.json")} == before

    claim = ledger / stage / f"{digests[0]}.json"
    claim.parent.mkdir()
    claim.write_bytes(b"{}")
    with pytest.raises(ValueError, match="claimed"):
        referee.registered_recipe([digests[1]], development)
    claim.unlink()
    alias = ledger / "preregistrations" / f"{digests[1]}.json"
    alias.write_bytes(before[alias] + b" ")
    with pytest.raises(ValueError, match="preregistered"):
        referee.registered_recipe(digests, development)
    alias.unlink()
    with pytest.raises(ValueError, match="preregistered"):
        referee.registered_recipe(digests, development)
    assert not alias.exists()


def _search(task="binary", **overrides):
    document = {
        "task": task, "target_col": "y", "feature_cols": ["x"], "row_id_col": "row_id",
        "origin_col": "origin", "target_on_col": "target_on", "available_on_col": "released_on",
        "feature_available_on": {"x": "feature_ready"}, "split_mode": "chronological",
        "holdout_start": "2025-01-13", "holdout_sha256": "d" * 64,
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        "folds": [
            {"fold_id": "first", "train_end": "2025-01-03", "validation_start": "2025-01-04", "validation_end": "2025-01-06"},
            {"fold_id": "second", "train_end": "2025-01-07", "validation_start": "2025-01-08", "validation_end": "2025-01-10"},
        ],
        **overrides,
    }
    if task == "binary":
        document["classes"] = ["no", "yes"]
    elif task == "multiclass":
        document["classes"] = ["one", "two", "three"]
    dates = pd.date_range("2025-01-01", periods=12, tz="UTC")
    values = np.arange(12)
    labels = [document["classes"][i % len(document["classes"])] for i in values] if "classes" in document else values
    frame = pd.DataFrame({"row_id": [f"row-{i}" for i in values], "origin": dates, "y": labels, "x": values,
                          "target_on": dates, "released_on": dates, "feature_ready": dates})
    return parse_recipe(document), frame


def test_primary_population_cannot_use_late_or_unapproved_values():
    registered = {"slice_id": "high", "column": "x", "op": "ge", "value": 4}
    settings = {"slice_specs": [registered], "primary_slice_id": "high"}
    recipe, frame = _search(**settings)
    frame.loc[4, "feature_ready"] = frame.loc[5, "origin"]
    selected, mask = scoring_population(recipe, frame.iloc[3:6])
    assert selected.x.tolist() == [5] and mask.tolist() == [False, False, True]
    with pytest.raises(ValueError, match="no visible rows"):
        scoring_population(recipe, frame.iloc[3:5])
    with pytest.raises(ValueError, match="matching registered slice"):
        _search(primary_slice_id="unknown", slice_specs=[registered])
    with pytest.raises(ValueError, match="approved predictor"):
        _search(primary_slice_id="high", slice_specs=[{**registered, "column": "origin"}])
    with pytest.raises(ValueError, match="without capacity"):
        _search(capacity=3, **settings)
    with pytest.raises(ValueError, match="supports regression or binary"):
        _search("multiclass", **settings)


def test_search_oof_round_trip_returns_only_mature_external_train_rows():
    recipe, frame = _search()
    # This Search prediction was issued before the outer cutoff, but the label was still unavailable.
    frame.loc[4, "released_on"] = frame.loc[8, "released_on"]
    prepared = prepare_frame(frame, recipe)
    first, second = make_folds(prepared, recipe)
    cache = SearchOOFCache(classes=recipe.classes, **IDENTITY)
    cache.add_fold(first, recipe, [0.1, 0.2, 0.3])
    cache.add_fold(second, recipe, [0.4, 0.5, 0.6])
    restored = SearchOOFCache.from_bytes(cache.to_bytes())
    outer = replace(second, train=second.train.iloc[::-1])
    received = restored.load_training_rows(outer, recipe, **IDENTITY)
    assert received.row_ids == ("row-5", "row-3")
    assert received.predictions.tolist() == [0.3, 0.1]
    assert restored.load_training_rows(first, recipe, **IDENTITY).row_ids == ()
    for key in IDENTITY:
        with pytest.raises(ValueError, match="identity"):
            restored.load_training_rows(second, recipe, **{**IDENTITY, key: "other"})
    with pytest.raises(ValueError, match="registered recipe"):
        restored.load_training_rows(second, replace(recipe, contract_id="other"), **IDENTITY)
    with pytest.raises(ValueError, match="class order"):
        restored.load_training_rows(second, replace(recipe, classes=recipe.classes[::-1]), **IDENTITY)
    shrunk = replace(second, train=second.train.iloc[1:])
    assert restored.load_training_rows(shrunk, recipe, **IDENTITY).row_ids == ()


def test_search_oof_rejects_same_row_in_fit_and_evaluation_and_tampered_boundaries():
    recipe, frame = _search(task="multiclass")
    first, second = make_folds(prepare_frame(frame, recipe), recipe)
    cache = SearchOOFCache(classes=recipe.classes, **IDENTITY)
    estimates = np.asarray([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    cache.add_fold(first, recipe, estimates)
    bad_outer = replace(second, evaluation=second.train.iloc[:1])
    with pytest.raises(ValueError, match="disjoint"):
        cache.load_training_rows(bad_outer, recipe, **IDENTITY)
    malformed = json.loads(cache.to_bytes())
    malformed["folds"][0]["rows"][0]["row_id"] = first.train.iloc[0]["row_id"]
    with pytest.raises(ValueError, match="Invalid host Search OOF artifact"):
        SearchOOFCache.from_bytes(json.dumps(malformed).encode())
    untagged = json.loads(cache.to_bytes())
    untagged.pop("provenance")
    with pytest.raises(ValueError, match="provenance tag"):
        SearchOOFCache.from_bytes(json.dumps(untagged).encode())
    before_boundary = replace(second, train_end=first.train_end)
    with pytest.raises(ValueError, match="mature and published"):
        cache.load_training_rows(before_boundary, recipe, **IDENTITY)
    received = cache.load_training_rows(second, recipe, **IDENTITY)
    np.testing.assert_array_equal(received.predictions, estimates)


def test_search_oof_excludes_predictions_with_a_rolling_input_outside_external_train():
    recipe, frame = _search(
        history_policy="rolling_observed", cohort_on_col="cohort", cohort_max_lead_days=2,
        folds=[
            {"fold_id": "first", "train_end": "2025-01-01", "validation_start": "2025-01-04", "validation_end": "2025-01-06"},
            {"fold_id": "second", "train_end": "2025-01-06", "validation_start": "2025-01-09", "validation_end": "2025-01-11"},
        ],
    )
    frame["cohort"] = frame["origin"]
    # This older row could be used by rolling prediction history once published,
    # but belongs to an external evaluation cohort and is outside its train scope.
    frame.loc[4, "cohort"] = frame.loc[6, "cohort"]
    prepared = prepare_frame(frame, recipe)
    first, second = make_folds(prepared, recipe)
    cache = SearchOOFCache(classes=recipe.classes, **IDENTITY)
    cache.add_fold(first, recipe, [0.2, 0.3], history_source=prepared)
    received = cache.load_training_rows(second, recipe, **IDENTITY)
    assert received.row_ids == ("row-3",)


def test_static_oof_requires_a_registered_split_and_complete_producer_training_inside_outer_train():
    recipe = parse_recipe({
        "task": "binary", "target_col": "y", "classes": [0, 1], "feature_cols": ["x"],
        "row_id_col": "row_id", "split_mode": "stratified_kfold", "n_splits": 3,
        "holdout_sha256": "d" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
    })
    rows = np.arange(12)
    frame = prepare_frame(pd.DataFrame({"row_id": [f"row-{i}" for i in rows], "x": rows, "y": rows % 2}), recipe)
    first, second, third = make_folds(frame, recipe)
    cache = SearchOOFCache(classes=recipe.classes, **IDENTITY)
    with pytest.raises(ValueError, match="official Search partition"):
        cache.add_fold(first, recipe, [0.1] * 4)
    forged = replace(first, train=first.train.iloc[1:])
    with pytest.raises(ValueError, match="registered Search split"):
        cache.add_fold(forged, recipe, [0.1] * 4, history_source=frame)
    cache.add_fold(first, recipe, [0.1, 0.2, 0.3, 0.4], history_source=frame)
    cache.add_fold(second, recipe, [0.5, 0.6, 0.7, 0.8], history_source=frame)
    cache = SearchOOFCache.from_bytes(cache.to_bytes())
    assert cache.load_training_rows(third, recipe, **IDENTITY).row_ids == ()
    outer = Fold("external", pd.concat([first.train, first.evaluation.iloc[:1]]), first.evaluation.iloc[1:])
    received = cache.load_training_rows(outer, recipe, **IDENTITY)
    assert received.row_ids == (first.evaluation.iloc[0]["row_id"],)
    assert received.predictions.tolist() == [0.1]


@pytest.mark.parametrize("split_mode", ["kfold", "stratified_kfold", "group_kfold"])
def test_static_confirmation_oof_covers_all_search_training_rows(split_mode):
    recipe = parse_recipe({
        "task": "binary", "target_col": "y", "classes": [0, 1], "feature_cols": ["x"],
        "row_id_col": "row_id", "split_mode": split_mode, "n_splits": 3,
        "confirmation_fraction": 0.25,
        "holdout_sha256": "d" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        **({"group_col": "group"} if split_mode == "group_kfold" else {}),
    })
    rows = np.arange(24)
    frame = prepare_frame(pd.DataFrame({"row_id": [f"row-{i}" for i in rows], "x": rows,
                                        "y": rows % 2, "group": rows // 2}), recipe)
    confirmation, = make_confirmation_folds(frame, recipe)
    search_folds = make_folds(confirmation.train, recipe)
    cache = SearchOOFCache(classes=recipe.classes, **IDENTITY)
    for fold in search_folds:
        cache.add_fold(fold, recipe, fold.evaluation["x"] / len(rows), history_source=confirmation.train)
    restored = SearchOOFCache.from_bytes(cache.to_bytes())

    outer = replace(confirmation, train=confirmation.train.iloc[::-1])
    received = restored.load_training_rows(outer, recipe, **IDENTITY)
    assert received.row_ids == tuple(outer.train["row_id"])
    np.testing.assert_array_equal(received.predictions, outer.train["x"] / len(rows))
    assert set(received.row_ids).isdisjoint(outer.evaluation["row_id"])
    assert all(not restored.load_training_rows(fold, recipe, **IDENTITY).row_ids for fold in search_folds)
    with pytest.raises(ValueError, match="requires static Confirmation"):
        restored.load_training_rows(replace(outer, fold_id="external"), recipe, **IDENTITY)


def _score(recipe, frame, predictions, threshold=None, baseline_cost=None):
    return score_fold(recipe.task, frame[recipe.target_col], predictions, threshold=threshold,
                      classes=recipe.classes, baseline_cost=baseline_cost)


def test_search_slices_report_counts_and_scores_using_asof_features():
    specs = [
        {"slice_id": "above", "column": "x", "op": "ge", "value": 4},
        {"slice_id": "unknown", "column": "x", "op": "is_missing"},
        {"slice_id": "empty", "column": "x", "op": "gt", "value": 100},
    ]
    recipe, frame = _search(task="regression", slice_specs=specs)
    frame.loc[4, "feature_ready"] = frame.loc[6, "feature_ready"]
    first, _ = make_folds(prepare_frame(frame, recipe), recipe)
    rows = score_search_slices(recipe, first, recipe.slice_specs, [3, 3, 3], [0, 0, 0],
                               approved_features=("x",), model_threshold=None, rule_threshold=None,
                               strongest_rule="constant_mean", score=_score)
    assert [(row["row_count"], row["model_score"], row["rule_score"], row["status"]) for row in rows] == [
        (1, 2.0, 5.0, "scored"), (1, 1.0, 4.0, "scored"), (0, None, None, "empty"),
    ]
    assert rows[0]["improvement"] == 3.0
    with pytest.raises(ValueError, match="approved predictor"):
        _search(task="regression", slice_specs=[{**specs[0], "column": "y"}])


def test_binary_slices_keep_allocations_from_full_decision_batch():
    from harness.model_lab.referee import _score as official_score

    recipe, frame = _search(capacity=1, gate_metric="avg_decision_cost",
                            slice_specs=[{"slice_id": "subset", "column": "x", "op": "ge", "value": 4}])
    first, _ = make_folds(prepare_frame(frame, recipe), recipe)
    first.evaluation["origin"] = first.evaluation["origin"].max()
    # Row 3 is outside the slice and uses the only model slot; the rule selects row 5.
    model = [.9, .7, .8]
    rule = [.6, .7, .9]
    results = score_search_slices(recipe, first, recipe.slice_specs, model, rule, approved_features=("x",),
                                  model_threshold=.5, rule_threshold=.5, strongest_rule="prior", score=official_score)
    assert results[0]["model_score"] == .5 and results[0]["rule_score"] == 0
    assert _search()[0].capacity is None


def test_search_permutation_batches_same_origin_and_preserves_missingness():
    recipe, _ = _search(task="regression")
    context = {"history_df": pd.DataFrame({"y": [7]})}
    first = pd.DataFrame({"x": [2.0, np.nan, 9.0]})
    second = pd.DataFrame({"x": [11.0]})
    batches = [(first, context), (second, context)]
    calls = []

    def predict_scores(perturbations):
        calls.append(perturbations)
        [(changed, carried_context), (unchanged, _)] = perturbations[0]
        assert carried_context is context
        assert unchanged is second
        assert changed["x"].iloc[[0, 2]].tolist() == [9.0, 2.0]
        assert pd.isna(changed["x"].iloc[1])
        return [8.0]

    importance = search_permutation_importance(recipe, batches, ("x",), 2.0, primary_metric="mae",
                                               predict_scores=predict_scores)
    assert len(calls) == 1
    assert importance["features"] == [{"feature": "x", "changed_rows": 2, "permuted_score": 8.0, "importance": 6.0}]


def test_native_importance_maps_one_hot_and_missing_indicator_coefficients_to_original_columns():
    recipe, _ = _search(task="regression")
    frame = pd.DataFrame({"x": [12, 8, 3, 4, np.nan, 7], "kind": list("aaabcc"), "y": [3, 3, 3, 1, 6, 7]})
    model = ModularPipeline("regression", ["x", "kind"], estimator_id="linear_regularized",
                            preprocessing={"encoding": "onehot", "max_categories": 2})
    fitted = model.fit(frame, "y")
    native = native_feature_importance(fitted, ["x", "kind"])
    coefficient = np.abs(fitted["estimator"].coef_)
    assert native["method"] == "native_absolute_coefficient"
    assert native["transformed_feature_count"] == 4
    assert {item["feature"]: item["importance"] for item in native["features"]} == pytest.approx({
        "x": coefficient[:2].sum(), "kind": coefficient[2:].sum(),
    })
    assert [item["feature"] for item in search_native_importance(native, ["x"], recipe)["features"]] == ["x"]
    assert sanitize_native_importance(native, ["x"]) is None
    assert native_feature_importance({**fitted, "feature_columns": ["x"]}, ["x"]) is None
