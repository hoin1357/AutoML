import io
import json
import pickle
import struct
from textwrap import dedent

import pytest


pd = pytest.importorskip("pandas")

from harness.model_lab import _kitchen_worker, kitchen
from harness.model_lab._referee_data import _history, _view, candidate_batches, parse_recipe


def _recipe(**overrides):
    return parse_recipe({
        "task": "binary", "target_col": "y", "split_mode": "chronological",
        "origin_col": "origin", "target_on_col": "target_on", "available_on_col": "available_on",
        "holdout_start": "2025-01-04", "holdout_sha256": "a" * 64,
        "folds": [{"train_end": "2025-01-01", "validation_start": "2025-01-02",
                   "validation_end": "2025-01-03"}],
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        **overrides,
    })


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 20])
@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("ordering", ["chronological", "shuffled", "delayed"])
@pytest.mark.parametrize("strict_history", [False, True])
def test_batch_projection_matches_point_in_time_reference(limit, rolling, ordering, strict_history):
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
    recipe = _recipe(
        feature_available_on={"x": "x_published", "z": "z_published"}, history_max_origins=limit,
        **({"history_policy": "rolling_observed"} if rolling else {}),
    )
    features = ("x", "origin", "valid")
    assert candidate_batches(evaluation.iloc[:0], source, recipe, features) == ([], [])
    batches, positions = candidate_batches(evaluation, source, recipe, features, strict_history=strict_history)
    origins = evaluation["origin"]
    for (origin, rows), (frame, context), selected in zip(
        origins.groupby(origins, sort=True).indices.items(), batches, positions, strict=True,
    ):
        assert rows.tolist() == selected.tolist()
        pd.testing.assert_frame_equal(frame, _view(evaluation.iloc[rows], recipe, features, include_target=False))
        history = context["history_df"]
        pd.testing.assert_frame_equal(history, _history(source, recipe, features, origin, strict_history=strict_history))
        assert "x_published" not in frame and "z_published" not in history
        if rolling:
            assert history["x_published"].dropna().lt(origin).all()
            assert history["x_published"].isna().equals(history["x"].isna())
        else:
            assert "x_published" not in history


def test_worker_slices_and_isolates_history_for_each_fit_and_frozen_prediction():
    dates = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "origin": dates, "target_on": dates, "available_on": dates,
        "published": dates[[1, 3, 2, 3]], "x": [1., 2., 3., 4.], "y": [10., 20., 30., 40.],
    })
    recipe = _recipe(history_policy="rolling_observed", feature_available_on={"x": "published"})
    batches, _ = candidate_batches(frame.iloc[1:], frame, recipe, ("x",))
    # Reuse the first context with a different frame, as the future mutation probe does.
    batches.append((batches[-1][0], batches[0][1]))
    source = dedent("""
        def fit(train_df, target_col, context):
            return None

        def predict(eval_df, model_state, context):
            assert isinstance(context, dict)
            assert "table" not in context
            history = context["history_df"]
            assert list(history) == ["x", "origin", "y", "target_on", "available_on", "published"]
            score = history["y"].sum() + history["x"].fillna(0).sum()
            history.loc[:, "y"] = -1000.
            return [score] * len(eval_df)
    """)

    result = kitchen.run_candidate_batches(source, frame.iloc[:1], batches, "y", {})
    assert [values.tolist() for values in result.predictions] == [[10.], [31.], [64.], [10.]]
    assert result.parity_max_error == 0.
    assert frame["y"].tolist() == [10., 20., 30., 40.]


def test_chronological_wire_payload_grows_with_rows_and_origins(monkeypatch):
    request_sizes = {"fit": [], "predict": []}

    def fail_materialization(*_):
        pytest.fail("The host materialized per-origin history")

    def capture_worker(payload, _timeout):
        stream = io.BytesIO(payload)
        request = pickle.load(stream)
        mode = request["mode"]
        batches = pickle.load(stream) if mode == "fit" else request["batches"]
        shared = batches[0][2][0]
        assert len(shared["table"]) == len(batches) - 1
        assert all(history[0] is shared and context["history_df"] is None for _, context, history in batches)
        assert "hidden" not in shared["table"]
        request_sizes[mode].append(len(payload))
        metadata = json.dumps({"predictions": [[0.]] * len(batches)}).encode()
        return struct.pack("!Q", len(metadata)) + metadata + (b"artifact" if mode == "fit" else b"")

    monkeypatch.setattr(_kitchen_worker, "_materialize_history", fail_materialization)
    monkeypatch.setattr(kitchen, "run_worker", capture_worker)
    source = "def fit(train_df, target_col, context): return None\ndef predict(eval_df, model_state, context): return [0.]\n"
    recipe = _recipe(history_policy="rolling_observed")
    for count in (500, 1000):
        dates = pd.date_range("2025-01-01", periods=count, freq="min", tz="UTC")
        frame = pd.DataFrame({
            "origin": dates, "target_on": dates, "available_on": dates, "x": 1., "y": 0., "hidden": "excluded",
        })
        batches, _ = candidate_batches(frame, frame, recipe, ("x",))
        kitchen.run_candidate_batches(source, frame.iloc[:1], batches, "y", {})

    for smaller, larger in request_sizes.values():
        assert smaller < larger < 2.2 * smaller
