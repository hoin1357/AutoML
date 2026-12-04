"""Check standard families against unseen clocks, less data, and frozen models."""

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import referee
from harness.model_lab._standard_families import build_standard_family_source


FEATURES = ("signal",)


def _case(dates, *, rolling=True, limit=None, group_col=None):
    recipe = referee.parse_recipe({
        "task": "regression", "target_col": "y", "feature_cols": list(FEATURES),
        "split_mode": "chronological", "origin_col": "origin", "target_on_col": "outcome",
        "available_on_col": "available", "feature_available_on": {"signal": "published"},
        "holdout_start": (dates[-1] + pd.Timedelta(days=1)).isoformat(), "holdout_sha256": "a" * 64,
        "folds": [{
            "train_end": dates[-14].isoformat(), "validation_start": dates[-12].isoformat(),
            "validation_end": dates[-1].isoformat(),
        }],
        "gate": {"mean_max": 100, "worst_max": 100, "min_gain": 0},
        **({"history_policy": "rolling_observed"} if rolling else {}),
        **({"history_max_origins": limit} if limit is not None else {}),
        **({"group_col": group_col} if group_col else {}),
    })
    values = np.arange(len(dates), dtype=float)
    frame = pd.DataFrame({
        "origin": dates, "outcome": dates, "available": dates, "published": dates,
        "signal": 2 * values, "y": values,
    })
    return recipe, frame


def _namespace(recipe, family="linear_regularized"):
    namespace = {}
    exec(build_standard_family_source(family, recipe), namespace)
    return namespace


def _features(namespace, frame, history, state):
    columns = [*FEATURES, "origin"]
    return namespace["feature_frame"](frame.loc[:, columns], {"history_df": history}, state["resolution"])


def test_daily_fit_resolution_and_strict_history_clocks():
    dates = pd.date_range("2023-01-01", periods=401, tz="UTC")
    recipe, frame = _case(dates)
    namespace = _namespace(recipe)
    train, evaluation = frame.iloc[:-1], frame.iloc[[-1]]
    state = namespace["fit"](train, "y", referee.candidate_context(recipe))
    assert state["resolution"][0] == "daily"
    expected = _features(namespace, evaluation, train, state)
    assert expected.iloc[0].loc[
        ["history__y__latest", "history__y__lag_1d", "history__y__lag_7d",
         "history__y__same_weekday_mean_4", "history__y__trailing_mean_7",
         "history__y__trailing_mean_28", "history__y__lag_365d", "history__y__delta_latest_mean_28"]
    ].tolist() == [399, 399, 393, 382.5, 396, 385.5, 35, 13.5]

    # Both the independent clocks and equal-origin peers must be strictly earlier.
    for clock in ("outcome", "available"):
        poison = train.iloc[[-1]].assign(**{clock: dates[-1]}, y=1e9, signal=1e9)
        contaminated = pd.concat([train, poison])
        pd.testing.assert_frame_equal(_features(namespace, evaluation, contaminated, state), expected)
    poison = evaluation.assign(y=1e9, signal=1e9)
    pd.testing.assert_frame_equal(_features(namespace, evaluation, pd.concat([train, poison]), state), expected)
    poison = train.iloc[[-1]].assign(published=dates[-1], signal=1e9)
    pd.testing.assert_frame_equal(_features(namespace, evaluation, pd.concat([train, poison]), state), expected)


@pytest.mark.parametrize("origin, prior", [
    ("2024-10-13", "2023-10-08"),  # Second Sunday, 53 weeks back.
    ("2024-11-28", "2023-11-23"),  # Fourth Thursday, across leap day.
    ("2024-02-29", None),          # No fifth Thursday in the previous February.
    ("2025-10-30", "2024-10-31"),  # Fifth Thursday exists in both years.
    ("2024-11-03", "2023-11-05"),  # DST transition in the serving timezone.
])
def test_annual_lags_use_utc_calendar_dates(origin, prior):
    end = pd.Timestamp(origin, tz="UTC") + pd.Timedelta(minutes=30)
    dates = pd.date_range(end=end, periods=380, freq="D")
    recipe, frame = _case(dates)
    namespace = _namespace(recipe)
    state = {"resolution": namespace["detect_resolution"](frame)}
    history, evaluation = frame.iloc[:-1], frame.iloc[[-1]]
    expected = _features(namespace, evaluation, history, state)
    local = evaluation.assign(origin=evaluation.origin.dt.tz_convert("America/New_York"))
    pd.testing.assert_frame_equal(_features(namespace, local, history, state), expected)
    current = expected.iloc[0]
    assert len(expected.columns) == len(FEATURES) + 10 * len(namespace["HISTORY_COLUMNS"])
    assert current["history__y__lag_365d"] == len(history) - 365
    assert current["history__y__lag_364d"] == len(history) - 364
    nth = "history__y__same_nth_weekday_prev_year"
    if prior is None:
        assert np.isnan(current[nth])
    else:
        slot = dates.get_loc(pd.Timestamp(prior, tz="UTC") + pd.Timedelta(minutes=30))
        assert current[nth] == history.y.iloc[slot]
        missing = history.drop(history.index[slot])
        assert np.isnan(_features(namespace, evaluation, missing, state).iloc[0][nth])


def test_annual_lags_enforce_release_and_origin_retention_boundaries():
    dates = pd.date_range(end="2024-11-28", periods=380, tz="UTC", unit="ns")
    recipe, frame = _case(dates, limit=371)
    namespace = _namespace(recipe)
    state = {"resolution": namespace["detect_resolution"](frame)}
    history, evaluation = frame.iloc[:-1], frame.iloc[[-1]]
    annual = ["lag_364d", "same_nth_weekday_prev_year"]
    targets = ["history__y__" + name for name in annual]
    signals = ["history__signal__" + name for name in annual]
    row = _features(namespace, evaluation, history, state).iloc[0]
    assert row[targets].tolist() == [15, 8]  # Includes the oldest retained origin.
    assert row[signals].tolist() == [30, 16]

    for clock in ("outcome", "available", "published"):
        late = history.copy()
        late.loc[[15, 8], clock] = [dates[-1], dates[-1] + pd.Timedelta(nanoseconds=1)]
        row = _features(namespace, evaluation, late, state).iloc[0]
        assert row[signals].isna().all()
        if clock == "published":
            assert row[targets].tolist() == [15, 8]
        else:
            assert row[targets].isna().all()

    for limit, missing in ((370, [False, True]), (364, [False, True]), (363, [True, True])):
        recipe, _ = _case(dates, limit=limit)
        row = _features(_namespace(recipe), evaluation, history, state).iloc[0]
        assert row[targets].isna().tolist() == missing


def test_hourly_fit_resolution_and_same_weekday_hour_windows():
    dates = pd.date_range("2025-01-01", periods=9 * 168 + 1, freq="h", tz="UTC")
    recipe, frame = _case(dates)
    namespace = _namespace(recipe)
    train, evaluation = frame.iloc[:-1], frame.iloc[[-1]]
    state = namespace["fit"](train, "y", referee.candidate_context(recipe))
    assert state["resolution"][0] == "sub_daily"
    end = len(train)
    # The t-3 observation is missing. Two equally close slots remain eligible.
    history = train.drop(train.index[-3])
    features = _features(namespace, evaluation, history, state).iloc[0]
    assert features["history__y__latest"] == end - 1
    assert features["history__y__lag_3h"] == end - 4
    assert features["history__y__lag_24h"] == end - 24
    assert features["history__y__lag_168h"] == end - 168
    assert features["history__y__same_weekday_hour_mean_4"] == end - 2.5 * 168
    assert features["history__y__same_weekday_hour_mean_8"] == end - 4.5 * 168
    assert features["history__y__trailing_24h_mean"] == history["y"].iloc[-23:].mean()
    # Prediction retains the trained resolution even if serving receives daily inputs.
    daily = evaluation.assign(origin=dates[-1] + pd.Timedelta(days=1))
    inputs = pd.concat([evaluation, daily])
    assert _features(namespace, inputs, history, state).columns.tolist() == features.index.tolist()


def test_staggered_daily_groups_keep_daily_resolution():
    dates = pd.date_range("2025-01-01", periods=28, freq="12h", tz="UTC")
    recipe, frame = _case(dates, group_col="panel")
    namespace = _namespace(recipe)
    context = referee.candidate_context(recipe)
    panels = np.arange(len(frame)) % 2
    state = namespace["fit"](frame.assign(panel=panels), "y", context)
    assert state["resolution"][0] == "daily"
    state = namespace["fit"](frame.assign(panel=np.arange(len(frame))), "y", context)
    assert state["resolution"][0] == "sub_daily"


def test_subhour_peer_and_elapsed_24_hour_window():
    origin = pd.Timestamp("2025-03-12 15:30", tz="UTC")
    train_dates = pd.date_range(end=origin, periods=49, freq="30min")
    recipe, frame = _case(train_dates)
    namespace = _namespace(recipe)
    state = namespace["fit"](frame.iloc[:-1], "y", referee.candidate_context(recipe))
    assert state["resolution"][0] == "sub_daily"

    historical_dates = [origin - pd.Timedelta(weeks=week) for week in (4, 3, 2, 1)]
    historical_dates.extend([origin - pd.Timedelta(hours=24, minutes=10),
                             origin - pd.Timedelta(hours=24), origin - pd.Timedelta(minutes=30)])
    history = pd.DataFrame({
        "origin": historical_dates, "outcome": historical_dates, "available": historical_dates,
        "published": historical_dates, "signal": 0.0, "y": [1, 2, 3, 4, 900, 11, 999],
    })
    features = _features(namespace, frame.iloc[[-1]], history, state).iloc[0]
    assert features["history__y__latest"] == 999
    assert features["history__y__same_weekday_hour_mean_4"] == 2.5
    assert features["history__y__same_weekday_hour_mean_8"] == 2.5
    assert features["history__y__trailing_24h_mean"] == 505.0


def test_weekly_spacing_and_history_origin_limit():
    dates = pd.date_range("2025-01-01", periods=18, freq="7D", tz="UTC")
    recipe, frame = _case(dates, limit=5)
    namespace = _namespace(recipe)
    train, evaluation = frame.iloc[:-1], frame.iloc[[-1]]
    state = namespace["fit"](train, "y", referee.candidate_context(recipe))
    assert state["resolution"][0] == "weekly_plus"
    complete = _features(namespace, evaluation, train, state).iloc[0]
    assert complete["history__y__lag_1_period"] == 16
    assert complete["history__y__lag_4_periods"] == 13
    # The four observations with the most recent origins mature after evaluation, so
    # retention must look past them to find all five active origins.
    history = train.copy()
    history.loc[history.index[-4:], "outcome"] = dates[-1]
    features = _features(namespace, evaluation, history, state).iloc[0]
    assert features["history__y__latest"] == 12
    assert np.isnan(features["history__y__lag_1_period"])
    assert np.isnan(features["history__y__lag_4_periods"])
    assert features["history__y__trailing_mean_4"] == 10.5
    assert features["history__y__trailing_mean_12"] == 10


def _assert_passes_referee(recipe, frame, fold):
    baseline = referee._score_rules(fold, recipe, FEATURES, frame)["constant_median"]
    _, checks, parity = referee._candidate_fold(
        build_standard_family_source("linear_regularized", recipe), frame, fold, recipe, FEATURES, baseline,
    )
    required = {"repeatability_baseline", "future_mutation", "batch_and_other_row_mutation", "training_boundary_mutation"}
    assert required <= {check["check"] for check in checks if check["passed"] and check["max_error"] == 0.0}
    assert parity == 0.0


@pytest.mark.parametrize("shift, mode", [(False, "raw"), (True, "residual")])
def test_residual_selection_is_training_only_and_passes_referee(shift, mode):
    dates = pd.date_range("2025-01-01", periods=90, tz="UTC")
    recipe, frame = _case(dates)
    frame = referee.prepare_frame(frame.assign(signal=0.0, y=20.0 + 100.0 * (shift & (np.arange(90) >= 60))), recipe)
    fold, = referee.make_folds(frame, recipe)
    train, context = referee._candidate_fit_inputs(fold.train, recipe, FEATURES, fold.train_end)
    namespace = _namespace(recipe)
    state = namespace["fit"](train, "y", context)
    assert state["target_mode"] == mode
    assert state["model"].alpha_ in (0.5, 2.0, 8.0, 32.0)
    if mode == "residual":
        evaluation = fold.evaluation.iloc[[0]].loc[:, [*FEATURES, "origin"]]
        unanchored = _features(namespace, evaluation, None, state)
        matrix = namespace["transform_preprocessing"](unanchored, state["preprocessing"])
        assert np.array_equal(
            namespace["predict"](evaluation, state, {}),
            state["model"].predict(matrix) + train["y"].median(),
        )

    _assert_passes_referee(recipe, frame, fold)


def test_nonconstant_annual_history_passes_referee():
    dates = pd.date_range("2025-01-01", periods=90, tz="UTC")
    targets = np.tile(np.random.default_rng(17).uniform(10, 30, len(dates)), 2)
    recipe, frame = _case((dates - pd.Timedelta(weeks=52)).append(dates))
    frame = referee.prepare_frame(frame.assign(signal=0.0, y=targets), recipe)
    fold, = referee.make_folds(frame, recipe)
    namespace = _namespace(recipe)
    resolution = namespace["detect_resolution"](fold.train)
    annual = _features(namespace, fold.evaluation, fold.train, {"resolution": resolution})
    for name in ("lag_364d", "same_nth_weekday_prev_year"):
        assert annual[f"history__y__{name}"].nunique() > 1
    _assert_passes_referee(recipe, frame, fold)


@pytest.mark.parametrize("family", ["hist_gbdt", "lightgbm", "catboost", "xgboost"])
def test_tree_parameters_scale_with_training_rows(family):
    if family != "hist_gbdt":
        pytest.importorskip(family)
    recipe, _ = _case(pd.date_range("2025-01-01", periods=20, tz="UTC"), rolling=False)
    namespace = _namespace(recipe, family)
    rounds_key = {"hist_gbdt": "max_iter", "catboost": "iterations"}.get(family, "n_estimators")
    depth_key = "depth" if family == "catboost" else "max_depth"
    for rows, expected_rounds, expected_depth in ((200, 96, 4), (1500, 224, 5), (20_000, 224, 5), (20_001, 336, 7)):
        params = namespace["make_estimator"]({"rows": rows, "seed": 19}).get_params()
        assert (params[rounds_key], params[depth_key]) == (expected_rounds, expected_depth)
