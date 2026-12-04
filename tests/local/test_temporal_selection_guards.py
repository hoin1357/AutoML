"""Regression tests for train-time temporal choices in generated standard models."""

import numpy as np
import pandas as pd

from harness.model_lab import referee
from harness.model_lab._standard_families import build_standard_family_source


def _rolling_case(frequency):
    dates = pd.date_range("2025-01-01", periods=36, freq=frequency, tz="UTC")
    recipe = referee.parse_recipe({
        "task": "regression", "target_col": "y", "feature_cols": ["signal"],
        "split_mode": "chronological", "origin_col": "origin", "target_on_col": "outcome",
        "available_on_col": "available", "history_policy": "rolling_observed",
        "holdout_start": (dates[-1] + pd.Timedelta(days=1)).isoformat(),
        "holdout_sha256": "a" * 64,
        "folds": [{"train_end": dates[-12].isoformat(), "validation_start": dates[-10].isoformat(),
                   "validation_end": dates[-1].isoformat()}],
        "gate": {"mean_max": 100, "worst_max": 100, "min_gain": 0},
    })
    frame = pd.DataFrame({"origin": dates, "outcome": dates, "available": dates,
                          "signal": 0.0, "y": 100.0 + np.arange(len(dates))})
    pipeline = {}
    exec(build_standard_family_source("hist_gbdt", recipe), pipeline)
    return frame, referee.candidate_context(recipe), pipeline


def test_three_hour_lag_discards_months_old_observation():
    train, context, pipeline = _rolling_case("h")
    state = pipeline["fit"](train, "y", context)
    future = train.iloc[[-1]][["signal", "origin"]].copy()
    future["origin"] += pd.Timedelta(days=90)
    fields = pipeline["feature_frame"](future, {"history_df": train}, state["resolution"]).iloc[0]
    assert fields["history__y__latest"] == train["y"].iloc[-1]
    assert np.isnan(fields["history__y__lag_3h"])


def test_three_hour_lag_tolerance_follows_training_spacing():
    # Both models receive the same observation, two hours away from the desired t-3.
    origin = pd.Timestamp("2025-04-10", tz="UTC")
    prior = origin - pd.Timedelta(hours=5)
    history = pd.DataFrame({"origin": [prior], "outcome": [prior], "available": [prior], "y": [9.0]})
    current = pd.DataFrame({"origin": [origin], "signal": [0.0]})
    lags = []
    for frequency in ("h", "3h"):
        train, _, pipeline = _rolling_case(frequency)
        resolution = pipeline["detect_resolution"](train)
        fields = pipeline["feature_frame"](current, {"history_df": history}, resolution)
        lags.append(fields["history__y__lag_3h"].iat[0])
    assert np.isnan(lags[0])
    assert lags[1] == 9.0


def test_raw_residual_trials_cover_three_mature_blocks_at_full_tree_capacity():
    train, context, pipeline = _rolling_case("D")
    dates = train["origin"]
    train.loc[5, "outcome"] = dates.iat[9]
    train.loc[8, "available"] = dates.iat[18]
    factory = pipeline["make_estimator"]
    validations = []

    class RecordingEstimator:
        def __init__(self, settings):
            self.rounds = factory(settings).get_params()["max_iter"]

        def fit(self, matrix, targets):
            self.targets = np.asarray(targets).copy()
            return self

        def predict(self, matrix):
            validations.append((self.targets, len(matrix), self.rounds))
            return np.full(len(matrix), self.targets.mean())

    pipeline["make_estimator"] = RecordingEstimator
    pipeline["fit"](train, "y", context)

    # Predictions are recorded for the internal raw and residual fits, never the final refit.
    assert len(validations) == 6
    raw_trials = [trial for trial in validations if np.min(trial[0]) >= 100]
    assert len(raw_trials) == 3
    for (targets, block_size, _), cutoff_index in zip(raw_trials, (9, 18, 27), strict=True):
        cutoff = dates.iat[cutoff_index]
        eligible = train[["origin", "outcome", "available"]].lt(cutoff).all(axis=1)
        np.testing.assert_array_equal(targets, train.loc[eligible, "y"])
        assert block_size == 9
    assert {rounds for _, _, rounds in validations} == {factory({"rows": len(train), "seed": 0}).max_iter}
