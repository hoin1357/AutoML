"""Search projection must stay independent of withheld values as the CSV grows."""

import csv
import io
import pickle

import numpy as np
import pandas as pd
import pytest

from harness.model_lab import _kitchen_worker, kitchen
from harness.model_lab import _referee_data as referee


pytestmark = pytest.mark.local_contract


def _recipe(**changes):
    if changes.get("split_mode") != "chronological":
        changes["confirmation_fraction"] = 0.25
    return referee.parse_recipe({
        "task": "regression", "target_col": "y", "split_mode": "kfold",
        "holdout_sha256": "d" * 64,
        "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        **changes,
    })


@pytest.mark.parametrize("mode", ["kfold", "stratified_kfold", "group_kfold"])
def test_only_search_rows_reach_type_inference_after_disk_spill(tmp_path, monkeypatch, mode):
    recipe = _recipe(task="binary", classes=[0, 1], split_mode=mode, row_id_col="id",
                     **({"group_col": "store"} if mode == "group_kfold" else {}))
    frame = pd.DataFrame({
        "id": [f"{n:04d}" for n in range(40)], "store": ["NA", "001", "1", "010", "02"] * 8,
        "x": range(40), "y": [0, 1] * 20, "name": ["a,\nb", 'c"d'] * 20,
    })
    search, hidden = referee.static_confirmation_indices(frame, recipe)
    frame = frame.astype({"x": object, "y": object})
    frame.loc[hidden, "x"] = "unseen"
    if mode != "stratified_kfold":
        frame.loc[hidden, "y"] = "unseen"
    path = tmp_path / "development.csv"
    text = frame.to_csv(index=False, lineterminator="\r\n").replace("\r\n", "\r\n\r\n")
    path.write_bytes(text.encode("utf-8-sig"))

    spools = []
    spool = referee.tempfile.SpooledTemporaryFile

    def spill(**kwargs):
        file = spool(**{**kwargs, "max_size": 64})
        spools.append(file)
        return file

    monkeypatch.setattr(referee.tempfile, "SpooledTemporaryFile", spill)
    actual = referee._read_frame(path, recipe, search_only=True, preserve_source_rows=True)
    assert len(spools) == 1 and spools[0]._rolled and spools[0].closed
    assert actual.index.tolist() == search.tolist()
    assert actual.id.tolist() == frame.id.iloc[search].tolist()
    assert actual.name.tolist() == frame.name.iloc[search].tolist()
    assert pd.api.types.is_integer_dtype(actual.x) and pd.api.types.is_integer_dtype(actual.y)
    assert actual.x.tolist() == search.tolist()
    if mode == "group_kfold":
        assert actual.store.tolist() == frame.store.iloc[search].tolist()


def test_temporal_search_masks_cross_block_boundaries_without_hidden_dtype_inference(monkeypatch):
    recipe = _recipe(
        split_mode="chronological", origin_col="origin", target_on_col="settled",
        holdout_start="2026-01-07", confirmation_folds=[
            {"train_end": "2026-01-04", "validation_start": "2026-01-05", "validation_end": "2026-01-06"}
        ], folds=[{"train_end": "2026-01-02", "validation_start": "2026-01-03", "validation_end": "2026-01-04"}],
    )
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["origin", "settled", "x", "y"])
    writer.writerows(["2026-01-01", "2026-01-03", i, 1] for i in range(32767))
    writer.writerow(["2026-01-02", "2026-01-05", "hidden", "hidden"])
    writer.writerow(["2026-01-05", "unreadable", "hidden", "hidden"])
    writer.writerow(["2026-01-03", "2026-01-04", 32769, 1])

    mask = referee._chronological_search_mask
    block_sizes = []

    def checked_mask(frame, *args, **kwargs):
        assert list(frame.columns) == ["origin", "settled"]
        block_sizes.append(len(frame))
        return mask(frame, *args, **kwargs)

    monkeypatch.setattr(referee, "_chronological_search_mask", checked_mask)
    actual = referee._read_frame(stream.getvalue().encode(), recipe, search_only=True, preserve_source_rows=True)
    assert len(block_sizes) > 1 and sum(block_sizes) == 32770
    assert len(actual) == 32768 and actual.index[-1] == 32769
    assert actual.x.tolist() == actual.index.tolist() and (actual.y == 1).all()


@pytest.mark.parametrize("search_only", [False, True])
@pytest.mark.parametrize(("data", "error"), [
    (b"x,y,x\n0,1,2\n", "unique column names"),
    (b"x,y\n1,1\n2,2\n3,3\n4,5,6\n", "header width"),
    (b"x,y\n1,1\n2,2\n3,3\n4\n", "header width"),
    (b'x,y\n1,1\n2,2\n3,3\n4,"unterminated', "valid UTF-8 CSV"),
])
def test_invalid_csv_is_rejected_before_projecting(data, error, search_only):
    with pytest.raises(ValueError, match=error):
        referee._read_frame(data, _recipe(), search_only=search_only)


def test_adjacent_probes_share_work_but_not_candidate_mutations(monkeypatch):
    recipe = _recipe(
        split_mode="chronological", origin_col="origin", target_on_col="settled",
        history_policy="rolling_observed", feature_available_on={"x": "published"},
        holdout_start="2026-01-06",
        folds=[{"train_end": "2026-01-02", "validation_start": "2026-01-03", "validation_end": "2026-01-04"}],
    )
    days = pd.date_range("2026-01-01", periods=4, tz="UTC")
    frame = pd.DataFrame({
        "origin": days[[1, 0, 2, 3]], "settled": days[[1, 0, 2, 3]], "published": days[[3, 0, 2, 3]],
        "x": [10., 20., 30., 40.], "y": [1., 2., 3., 4.],
    })
    batches, _ = referee.candidate_batches(frame.tail(2), frame, recipe, ("x",))
    expected = [context["history_df"] for _, context in batches]
    assert expected[0].y.tolist() == [1., 2.] and pd.isna(expected[0].x.iloc[0])
    sequence = [0] * 5 + [1] * 2 + [0]
    prepared = pickle.loads(pickle.dumps(kitchen._batches([batches[i] for i in sequence], "y")))
    materialize = _kitchen_worker._materialize_history
    calls = []

    def observe(shared, cutoff, bounds):
        calls.append(cutoff)
        return materialize(shared, cutoff, bounds)

    class MutatingCandidate:
        @staticmethod
        def predict(data, index, context):
            history = context["history_df"]
            pd.testing.assert_frame_equal(history, expected[sequence[index]])
            history.loc[:, "y"] = -1.
            history.loc[:, "x"] = 99.
            history.columns = list(reversed(history.columns))
            return [index]

    monkeypatch.setattr(_kitchen_worker, "_materialize_history", observe)
    output = _kitchen_worker.predict_batches(lambda i: (MutatingCandidate, i), prepared, np)
    assert output == [[i] for i in range(len(sequence))]
    assert calls == [days[2], days[3], days[2]]
    assert frame.y.tolist() == [1., 2., 3., 4.]
