import pytest


pd = pytest.importorskip("pandas")

from harness.model_lab._referee_data import _history, _view, candidate_batches, parse_recipe


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 20])
@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("ordering", ["chronological", "shuffled", "delayed"])
def test_batch_projection_matches_point_in_time_reference(limit, rolling, ordering):
    def clock(hours):
        return pd.Timestamp("2025-01-01T00:00Z") + pd.to_timedelta(hours, unit="h")

    source = pd.DataFrame({
        "origin": clock([0, 1, 1, 4, 6, 7]),
        "target_on": clock([1, 2, 3, 5, 7, 8]),
        "available_on": clock([0, 1, 3, 4, 6, 7]),
        "x_published": clock([0, 1, 5, 5, 6, 10]),
        "z_published": clock([0, 1, 3, 4, 6, 7]),
        "x": [1, 4, 9, 2, 7, 3],
        "z": [0, 2, 1, 5, 6, 8],
        "valid": pd.array([True, True, False, True, False, True], dtype="boolean"),
        "y": [0, 1, 0, None, 1, 0],
    })
    if ordering == "shuffled":
        source = source.iloc[[4, 2, 0, 3, 1, 5]]
        # In this duplicate-origin group target times are still in order.
        source.loc[2, "target_on"] = clock(2)
        source.loc[2, "available_on"] = clock(1)
    if ordering == "delayed":
        source.loc[0, "target_on"] = clock(6)
    evaluation = source.iloc[[5, 1, 2, 4, 3]].copy()
    evaluation.loc[3, "origin"] = clock(3)
    recipe = parse_recipe({
        "task": "binary", "target_col": "y", "split_mode": "chronological",
        "origin_col": "origin", "target_on_col": "target_on", "available_on_col": "available_on",
        "holdout_start": "2025-01-04", "holdout_sha256": "a" * 64,
        "folds": [{"train_end": "2025-01-01", "validation_start": "2025-01-02",
                   "validation_end": "2025-01-03"}],
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        "feature_available_on": {"x": "x_published", "z": "z_published"}, "history_max_origins": limit,
        **({"history_policy": "rolling_observed"} if rolling else {}),
    })
    features = ("x", "origin", "valid")
    assert candidate_batches(evaluation.iloc[:0], source, recipe, features) == ([], [])
    batches, positions = candidate_batches(evaluation, source, recipe, features)
    origins = evaluation["origin"]
    for (origin, rows), (frame, context), selected in zip(
        origins.groupby(origins, sort=True).indices.items(), batches, positions, strict=True,
    ):
        assert rows.tolist() == selected.tolist()
        pd.testing.assert_frame_equal(frame, _view(evaluation.iloc[rows], recipe, features, include_target=False))
        history = context["history_df"]
        pd.testing.assert_frame_equal(history, _history(source, recipe, features, origin))
        assert "x_published" not in frame and "z_published" not in history
        if rolling:
            assert history["x_published"].dropna().lt(origin).all()
            assert history["x_published"].isna().equals(history["x"].isna())
        else:
            assert "x_published" not in history
