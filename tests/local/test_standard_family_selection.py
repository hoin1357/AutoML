"""Data-dependent choices and referee guardrails for the generated standard pipelines."""

from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from harness.model_lab import referee
from harness.model_lab._referee_metrics import fit_cost_threshold, score_fold
from harness.model_lab._standard_families import (
    STANDARD_FAMILIES, build_convex_blend_source, build_standard_family_source,
)


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


def _recipe(task, *, dates=None, **options):
    document = {
        "task": task, "target_col": "y", "feature_cols": ["x", "z"], "seed": 13,
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 10, "worst_max": 10, "min_gain": 0},
    }
    if task == "ranking":
        document.update(capacity=2, gate={"mean_min": 0, "worst_min": 0, "min_gain": 0})
    if task in {"binary", "multiclass"}:
        document["classes"] = list(range(3 if task == "multiclass" else 2))
    if dates is not None:
        document.update(
            split_mode="chronological", origin_col="origin", target_on_col="outcome",
            available_on_col="available", history_policy="rolling_observed",
            holdout_start=(dates[-1] + pd.Timedelta(days=4)).isoformat(),
            folds=[{"train_end": dates[-8].isoformat(), "validation_start": dates[-6].isoformat(),
                    "validation_end": dates[-1].isoformat()}],
        )
    elif task in {"binary", "multiclass"}:
        document.update(split_mode="stratified_kfold", n_splits=3)
    else:
        document.update(split_mode="group_kfold", group_col="group", n_splits=3)
    return referee.parse_recipe({**document, **options})


def _pipeline(family, recipe):
    if family in {"lightgbm", "catboost", "xgboost"}:
        pytest.importorskip(family)
    namespace = {}
    exec(build_standard_family_source(family, recipe), namespace)
    return namespace


@pytest.mark.parametrize("family", STANDARD_FAMILIES)
def test_identical_inputs_and_row_count_select_different_parameters_for_signal_and_noise(family):
    rng = np.random.default_rng(76)
    x, z = rng.uniform(-1, 1, size=(2, 1200))
    frame = pd.DataFrame({"x": x, "z": z, "group": np.arange(len(x)) % 80})
    if family == "linear_regularized":
        # With many independent covariates, regularization can suppress accidental noise correlations.
        frame = frame.assign(**{f"noise_{j}": rng.normal(size=len(x)) for j in range(24)})
    noise = rng.normal(size=len(x))
    signal = 3 * x - z if family == "linear_regularized" else np.sin(10 * x) * np.cos(7 * z)
    recipe = _recipe("regression", feature_cols=[name for name in frame if name != "group"])
    pipeline = _pipeline(family, recipe)
    context = referee.candidate_context(recipe)
    noise_state = pipeline["fit"](frame.assign(y=noise), "y", context)
    signal_state = pipeline["fit"](frame.assign(y=signal), "y", context)
    assert noise_state["selected_hyperparameters"] != signal_state["selected_hyperparameters"]
    if family == "linear_regularized":
        assert noise_state["model"].alpha_ > signal_state["model"].alpha_
    else:
        # Check the actual refitted estimator too, independently of the persisted selection record.
        assert noise_state["model"].get_params() != signal_state["model"].get_params()


def test_binary_regularization_changes_when_the_same_features_become_predictive():
    rng = np.random.default_rng(31)
    x, z = rng.normal(size=(2, 1200))
    frame = pd.DataFrame({"x": x, "z": z})
    recipe = _recipe("binary")
    pipeline = _pipeline("linear_regularized", recipe)
    context = referee.candidate_context(recipe)
    noisy = pipeline["fit"](frame.assign(y=rng.integers(2, size=len(x))), "y", context)
    separable = pipeline["fit"](frame.assign(y=(x > z).astype(int)), "y", context)
    assert noisy["selected_hyperparameters"]["C"] < separable["selected_hyperparameters"]["C"]
    for state in (noisy, separable):
        assert state["model"].C == state["selected_hyperparameters"]["C"]


def test_inner_training_excludes_equal_and_late_outcome_and_publication_times():
    dates = pd.date_range("2023-01-01", periods=180, tz="UTC")
    recipe = _recipe("regression", dates=dates)
    pipeline = _pipeline("hist_gbdt", recipe)
    origins = dates.repeat(2)
    frame = pd.DataFrame({"origin": origins, "outcome": origins, "available": origins,
                          "x": 0, "z": 1, "y": np.arange(len(origins))})
    _, valid = pipeline["inner_split"](frame, "y", recipe.seed)
    cutoff = frame.origin.iloc[valid].min()
    frame.loc[[0, 1], "outcome"] = [cutoff, cutoff + pd.Timedelta(days=1)]
    frame.loc[[2, 3], "available"] = [cutoff, cutoff + pd.Timedelta(days=1)]
    train, valid = pipeline["inner_split"](frame, "y", recipe.seed)
    assert frame.origin.iloc[valid].min() == cutoff
    assert len(train) and len(valid)
    assert frame.iloc[train][["origin", "outcome", "available"]].lt(cutoff).all().all()
    assert set(train).isdisjoint(valid)


def test_grouped_binary_cost_selection_keeps_calibration_and_scoring_groups_disjoint():
    recipe = _recipe("binary", split_mode="group_kfold", group_col="group",
                     gate_metric="avg_decision_cost", miss_cost=5)
    pipeline = _pipeline("linear_regularized", recipe)
    frame = pd.DataFrame({"group": np.repeat(np.arange(72), 6), "y": np.tile([0, 1], 216)})
    train, valid = pipeline["inner_split"](frame, "y", recipe.seed)
    validation = frame.iloc[valid]
    calibration, scoring = pipeline["inner_scoring_rows"](validation, "y", recipe.seed)
    assert len(calibration) and len(scoring)
    assert set(frame.group.iloc[train]).isdisjoint(validation.group)
    assert set(validation.group.iloc[calibration]).isdisjoint(validation.group.iloc[scoring])
    for positions in (calibration, scoring):
        assert set(validation.y.iloc[positions]) == {0, 1}
    # Reverse the signal in the scoring rows. An oracle threshold tuned there would lower the cost.
    labels = validation.y.to_numpy()
    probabilities = np.where(labels == 1, 0.8, 0.2)
    probabilities[scoring] = 1 - probabilities[scoring]
    threshold = fit_cost_threshold(labels[calibration], probabilities[calibration], recipe.miss_cost,
                                   recipe.false_alarm_cost, positive_class=recipe.classes[1])
    expected = score_fold("binary", labels[scoring], probabilities[scoring], classes=recipe.classes,
                          miss_cost=recipe.miss_cost, false_alarm_cost=recipe.false_alarm_cost,
                          threshold=threshold)["avg_decision_cost"]
    assert pipeline["inner_loss"](validation, probabilities, recipe.classes, calibration, scoring) == expected


def test_ranking_search_budget_retains_complete_queries():
    recipe = _recipe("ranking")
    pipeline = _pipeline("hist_gbdt", recipe)
    frame = pd.DataFrame({"group": np.repeat(np.arange(90), 7), "y": np.tile(np.arange(7), 90)})
    frame = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    chosen = pipeline["bounded_inner_rows"](frame, np.arange(len(frame)), 100, recipe.seed)
    assert 0 < len(chosen) <= 100
    assert frame.iloc[chosen].group.value_counts().eq(7).all()
    # Tied scores and an all-zero query exercise the referee's tie rule and NDCG denominator.
    validation = frame.iloc[chosen].copy()
    validation.loc[validation.group.eq(validation.group.iloc[0]), "y"] = 0
    predictions = np.arange(len(validation)) % 3
    expected = score_fold("ranking", validation.y, predictions, capacity=recipe.capacity,
                          origins=validation.group)["ndcg"]
    loss = pipeline["inner_loss"](validation, predictions, (), np.array([], dtype=int), np.arange(len(validation)))
    assert -loss == pytest.approx(expected, abs=1e-12, rel=0)


def test_linear_regression_validates_log_target_and_reverses_transform_at_prediction():
    rng = np.random.default_rng(8)
    x = rng.uniform(0, 1, 600)
    frame = pd.DataFrame({"x": x, "z": 0, "group": np.arange(len(x)) % 40})
    recipe = _recipe("regression")
    pipeline = _pipeline("linear_regularized", recipe)
    context = referee.candidate_context(recipe)
    targets = np.expm1(7 * x)
    state = pipeline["fit"](frame.assign(y=targets), "y", context)
    assert state["target_mode"] == "log1p"
    evaluation = frame.iloc[:20]
    predictions = pipeline["predict"](evaluation, state, context)
    matrix = pipeline["transform_preprocessing"](evaluation, state["preprocessing"])
    np.testing.assert_allclose(predictions, np.expm1(state["model"].predict(matrix)), atol=1e-12, rtol=0)

    # A negative value seen only at validation cannot screen out a trial based on the training slice.
    signed = frame.assign(y=targets)
    train, valid = pipeline["inner_split"](signed, "y", recipe.seed)
    signed.loc[valid[0], "y"] = -5.0
    trial = pipeline["ridge_trial"]
    responses = []

    def record_response(matrix, response, *args):
        responses.append(response.copy())
        return trial(matrix, response, *args)

    pipeline["ridge_trial"] = record_response
    state = pipeline["fit"](signed, "y", context)
    assert any(np.array_equal(response, np.log1p(targets[train])) for response in responses)
    assert state["target_mode"] == "raw"


def test_static_feature_mask_learns_constants_and_keeps_informative_missingness():
    row = np.arange(240)
    frame = pd.DataFrame({
        "x": np.sin(row), "multi_category": pd.Categorical(np.where(row % 2, "a", "b")),
        "flat": 5.0, "empty_numeric": np.nan, "flat_category": pd.Categorical(["only"] * len(row)),
        "empty_category": pd.Categorical([None] * len(row)),
        "value_or_missing": np.where(row % 3, 1.0, np.nan),
        "category_or_missing": pd.Categorical(np.where(row % 3, "one", None)),
        "holdout_signal": 0.0, "group": row % 30, "y": np.sin(row) + (row % 3 == 0),
    })
    features = [name for name in frame if name not in {"group", "y"}]
    recipe = _recipe("regression", feature_cols=features)
    pipeline = _pipeline("hist_gbdt", recipe)
    fold = referee.make_folds(frame, recipe)[0]
    train, evaluation = fold.train.copy(), fold.evaluation
    _, held = pipeline["inner_split"](train, "y", recipe.seed)
    train.loc[train.index[held], "holdout_signal"] = 1.0
    preprocessing = pipeline["fit_preprocessing"]
    fitted_columns = []

    def record_columns(features):
        fitted_columns.append(set(features))
        return preprocessing(features)

    pipeline["fit_preprocessing"] = record_columns
    state = pipeline["fit"](train, "y", referee.candidate_context(recipe))
    expected = {"x", "multi_category", "value_or_missing", "category_or_missing", "holdout_signal"}
    assert fitted_columns[:-1] and all("holdout_signal" not in cols for cols in fitted_columns[:-1])
    assert fitted_columns[-1] == expected
    assert set(state["active_features"]) == expected
    numeric, categorical = state["preprocessing"][:2]
    assert set(numeric) | set(categorical) == expected
    original = pipeline["predict"](evaluation, state, {})
    changed = evaluation.assign(flat=np.arange(len(evaluation)), empty_numeric=99.0,
                                flat_category="now different", empty_category="now present")
    np.testing.assert_array_equal(pipeline["predict"](changed, state, {}), original)


@pytest.mark.parametrize("days, keep_annual", [(60, False), (375, False), (760, True)])
def test_history_mask_depends_on_training_coverage_and_variance(days, keep_annual):
    dates = pd.date_range("2021-01-01", periods=days, tz="UTC")
    recipe = _recipe("regression", dates=dates, history_feature_cols=["z"])
    pipeline = _pipeline("linear_regularized", recipe)
    frame = pd.DataFrame({"origin": dates, "outcome": dates, "available": dates,
                          "x": np.arange(days), "z": 0, "y": np.arange(days) - 30.0})
    state = pipeline["fit"](frame, "y", referee.candidate_context(recipe))
    kept = set(state["active_history_features"])
    assert kept == {name for name in state["preprocessing"][0] if name.startswith("history__")}
    assert "history__y__latest" in kept
    assert "z" in pipeline["HISTORY_COLUMNS"]
    assert not any(name.startswith("history__z__") for name in kept)
    for name in ("lag_365d", "lag_364d", "same_nth_weekday_prev_year"):
        assert (f"history__y__{name}" in kept) == keep_annual


def _local_standard_request(source):
    # Use only this test's trusted standard source. The referee constructs all mutations and
    # the Kitchen still compares in-memory predictions with independent joblib replays.
    code = compile(source, "candidate_pipeline.py", "exec")

    def request(payload, timeout):
        assert payload["source"] == source
        namespace = {}
        exec(code, namespace)
        artifact = BytesIO()
        if payload["mode"] == "fit":
            state = namespace["fit"](payload["train"], payload["target_col"], payload["context"])
            joblib.dump(state, artifact)
        predictions = []
        for frame, context in payload["batches"]:
            if payload["mode"] == "predict":
                state = joblib.load(BytesIO(payload["model"]))
            predictions.append(namespace["predict"](frame, state, context))
        return predictions, artifact.getvalue(), None

    return request


@pytest.mark.parametrize("family, task, chronological", [
    ("linear_regularized", "regression", True),
    ("lightgbm", "binary", False),
    ("hist_gbdt", "multiclass", False),
    ("catboost", "ranking", False),
    ("xgboost", "ranking", True),
])
def test_standard_selection_passes_referee_probes_and_joblib_reload(monkeypatch, family, task, chronological):
    if family in {"lightgbm", "catboost", "xgboost"}:
        pytest.importorskip(family)
    rng = np.random.default_rng(81)
    dates = pd.date_range("2024-01-01", periods=75, tz="UTC") if chronological else None
    options = {"gate_metric": "avg_decision_cost", "miss_cost": 3} if task == "binary" else {}
    recipe = _recipe(task, dates=dates, **options)
    x, z = rng.uniform(-1, 1, size=(2, 300))
    frame = pd.DataFrame({"x": x, "z": z, "group": np.arange(len(x)) // 4})
    if chronological:
        origins = dates.repeat(4)
        frame = frame.assign(origin=origins, outcome=origins + pd.Timedelta(hours=1), available=origins)
    if task == "ranking":
        frame["y"] = (x + 1) ** 2
    elif task in {"binary", "multiclass"}:
        frame["y"] = np.digitize(x + z, [-0.3, 0.3] if task == "multiclass" else [0])
    else:
        frame["y"] = x - z + np.sin(np.arange(len(x)) / 7)
    _assert_referee_probes(monkeypatch, family, recipe, frame)


def _assert_referee_probes(monkeypatch, family, recipe, frame):
    full = referee.prepare_frame(frame, recipe)
    fold = referee.make_folds(full, recipe)[0]
    source = build_standard_family_source(family, recipe)
    monkeypatch.setattr(referee.kitchen, "_request", _local_standard_request(source))
    baselines = referee._score_rules(fold, recipe, recipe.feature_cols, full)
    _, checks, parity = referee._candidate_fold(source, full, fold, recipe, recipe.feature_cols,
                                                next(iter(baselines.values())))
    by_name = {item["check"]: item for item in checks}
    for name in ("repeatability_baseline", "future_mutation", "batch_and_other_row_mutation",
                 "training_boundary_mutation"):
        assert by_name[name]["passed"] and by_name[name]["max_error"] <= 1e-12, by_name[name]
    assert by_name["future_mutation"]["applicable"] is recipe.chronological
    assert by_name["training_boundary_mutation"]["model_state_equal"]
    assert parity <= 1e-12


def test_chronological_log_ridge_replays_after_extreme_future_input_mutations(monkeypatch):
    dates = pd.date_range("2021-01-01", periods=130, tz="UTC")
    x = np.random.default_rng(7111).uniform(0, 1, len(dates))
    recipe = _recipe("regression", dates=dates)
    frame = pd.DataFrame({"origin": dates, "outcome": dates, "available": dates,
                          "x": x, "z": 0, "y": np.expm1(7 * x)})
    fold = referee.make_folds(referee.prepare_frame(frame, recipe), recipe)[0]
    train, context = referee._candidate_fit_inputs(fold.train, recipe, recipe.feature_cols, fold.train_end)
    pipeline = _pipeline("linear_regularized", recipe)
    state = pipeline["fit"](train, "y", context)
    assert state["target_mode"] == "log1p"
    extreme = fold.evaluation.iloc[:2].assign(x=[1e12, -1e12])[["x", "z", "origin"]]
    assert np.isfinite(pipeline["predict"](extreme, state, context)).all()
    _assert_referee_probes(monkeypatch, "linear_regularized", recipe, frame)


def test_three_standard_family_blend_preserves_component_history_and_predictions():
    pytest.importorskip("lightgbm")
    dates = pd.date_range("2023-02-01", periods=38, tz="UTC")
    recipe = _recipe("binary", dates=dates, feature_available_on={"x": "available", "z": "available"})
    rng = np.random.default_rng(83)
    x, z = rng.normal(size=(2, len(dates)))
    frame = pd.DataFrame({"origin": dates, "outcome": dates, "available": dates, "x": x, "z": z,
                          "y": (2 * x > z).astype(int)})
    sources = [
        build_standard_family_source(family, recipe, history_feature_cols=columns)
        for family, columns in (("linear_regularized", ("x",)), ("hist_gbdt", ("z",)), ("lightgbm", ()))
    ]
    blend = {}
    source = build_convex_blend_source(sources, recipe)
    assert len(source.encode("utf-8")) <= 128 * 1024
    exec(source, blend)
    train, test = frame.iloc[:-4], frame.iloc[-4:][["x", "z", "origin"]]
    context = referee.candidate_context(recipe, history=train)
    state = blend["fit"](train, "y", context)
    independent = []
    for code, fitted in zip(sources, state["states"], strict=True):
        component = {}
        exec(code, component)
        individual = component["fit"](train, "y", context)
        assert fitted["selected_hyperparameters"] == individual["selected_hyperparameters"]
        assert fitted["active_history_features"] == individual["active_history_features"]
        independent.append(component["predict"](test, individual, context))
    expected = np.column_stack(independent) @ state["blend_weights"]
    np.testing.assert_allclose(blend["predict"](test, state, context), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("days", [120, 840])
def test_temporal_blend_weight_sample_preserves_maturity_horizon_and_whole_queries(days):
    dates = pd.date_range("2021-01-01", periods=days, tz="UTC")
    recipe = _recipe("ranking", dates=dates)
    sources = [build_standard_family_source(family, recipe) for family in ("linear_regularized", "hist_gbdt")]
    blend = {}
    exec(build_convex_blend_source(sources, recipe), blend)
    origins = dates.repeat(1 + np.arange(days) % 5)
    row = np.arange(len(origins))
    frame = pd.DataFrame({
        "origin": origins, "outcome": origins + pd.to_timedelta(row % 3, unit="D"),
        "available": origins + pd.to_timedelta(row % 4, unit="D"), "y": row % 9,
    }).sample(frac=1, random_state=42)
    splits = blend["internal_splits"](frame, "y", recipe.seed)
    for block, (train, valid, cutoff) in zip(np.array_split(dates[days // 2:], 3), splits, strict=True):
        assert cutoff == block[0]
        mature = frame[["origin", "outcome", "available"]].lt(cutoff).all(axis=1)
        np.testing.assert_array_equal(train, np.flatnonzero(mature))
        kept = pd.DatetimeIndex(frame["origin"].iloc[valid].unique()).sort_values()
        assert len(kept) == min(64, len(block))
        assert kept[0] == block[0] and kept[-1] == block[-1]
        steps = np.diff(block.get_indexer(kept))
        assert np.min(steps) > 0 and np.ptp(steps) <= 1
        np.testing.assert_array_equal(valid, np.flatnonzero(frame["origin"].isin(kept)))
