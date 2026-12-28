"""Synthetic scale-profile boundary and exact membership regressions."""
import csv
import io
import json
from hashlib import sha256

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_dev as dev, declarative_partition as partition
from harness.model_lab import declarative_limits as limits
from harness.model_lab._referee_data import parse_recipe, prepare_frame


def _repeated_csv(rows, columns, cell=b'1'):
    header = b','.join(f'c{i}'.encode() for i in range(columns)) + b'\n'
    row = b','.join([cell] * columns) + b'\n'
    return header + row * rows


def _doc():
    return {"task": "regression", "target_col": "y", "feature_cols": ["x"], "row_id_col": "rid",
            "split_mode": "kfold", "n_splits": 3, "confirmation_fraction": .2, "seed": 42,
            "holdout_sha256": sha256(b"unopened synthetic marker").hexdigest()}


def _parts(raw, doc):
    return partition.materialize_static_dev_partitions(
        raw, json.dumps(doc).encode(), expected_development_sha256=sha256(raw).hexdigest(),
        expected_recipe_sha256=canonical_sha256(doc))


def test_legacy_and_expanded_rectangles():
    assert (limits.MAX_ROWS, limits.MAX_DATA_BYTES, limits.MAX_COLS, limits.MAX_FEATURES) == (
        50_000, 32 * 1024**2, 256, 64)
    # Preserve the full old rectangle even where its total cells exceed
    # the expansion-only budget. The new bounds do not subsample it.
    limits.validate_shape_bounds(20_000, 256, 16 * 1024**2)
    limits.validate_shape_bounds(50_000, 20, 32 * 1024**2)
    for shape in (
        (20_001, 51, 100),                 # rows activate expansion
        (20_000, 51, 16 * 1024**2 + 1),    # bytes activate expansion
        (50_001, 1, 100),
        (1, 257, 100),
        (1, 1, 32 * 1024**2 + 1),
        (0, 1, 100),
        (True, 1, 100),
    ):
        with pytest.raises(ValueError):
            limits.validate_shape_bounds(*shape)
    assert limits.validate_csv_bounds(_repeated_csv(20_000, 256)) == 20_000
    assert limits.validate_csv_bounds(_repeated_csv(50_000, 20)) == 50_000
    with pytest.raises(ValueError, match="Expanded CSV cell count"):
        limits.validate_csv_bounds(_repeated_csv(20_001, 51))
    with pytest.raises(ValueError, match="Expanded CSV cell count"):
        limits.validate_csv_bounds(_repeated_csv(20_000, 100, b'12345678'))


def test_streaming_bounds_for_quoted_logical_records():
    # Worst-case doubled quotes satisfy the per-field limit;
    # UTF-8 and quoted physical newlines remain ordinary field contents.
    field = '"' * 1024
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(["a", "b"])
    writer.writerow([field, "한글\nnext, value"])
    writer.writerow([])
    writer.writerow(["", "end"])
    raw = stream.getvalue().encode("utf-8-sig")
    assert limits.validate_csv_bounds(raw, skip_blank_rows=True) == 2
    with pytest.raises(ValueError):
        limits.validate_csv_bounds(raw)
    for invalid in (b"a,a\n1,2\n", b"a\n", b"a\n\xff\n", b"a\n\"unfinished",
                    b"a\n" + b"x" * 1025 + b"\n", b"a,b\n" + b"," * 1_000_000):
        with pytest.raises(ValueError):
            limits.validate_csv_bounds(invalid)
    # The frozen-reader legacy policy accepts nonempty whitespace names
    # while bounding name lengths. Preserve that policy independently.
    assert limits.validate_csv_bounds(b" ,b\n1,2\n", allow_whitespace_header=True,
                                      max_header_chars=1024) == 1
    with pytest.raises(ValueError):
        limits.validate_csv_bounds(b" ,b\n1,2\n")
    with pytest.raises(ValueError):
        limits.validate_csv_bounds(b"x" * 1025 + b"\n1\n", max_header_chars=1024)


def test_expansion_rejected_before_frame_or_partition(monkeypatch):
    raw = _repeated_csv(20_001, 51)
    def forbidden(*args, **kwargs):
        pytest.fail("Frame parsing must not start before capacity validation.")
    monkeypatch.setattr(dev, "prepare_frame", forbidden)
    monkeypatch.setattr(partition, "prepare_frame", forbidden)
    with pytest.raises(ValueError, match="Expanded CSV cell count"):
        dev._development_search(raw, parse_recipe(_doc()))
    with pytest.raises(ValueError):
        _parts(raw, _doc())


def test_partition_streaming_keeps_original_membership_and_bytes():
    doc = _doc()
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(["rid", "x", "y", "note"])
    for i in range(90):
        writer.writerow([i, i, 2 * i, f"메모 {i}, \"quoted\"\nnext"])
        if i % 10 == 0:
            writer.writerow([])
    raw = out.getvalue().encode("utf-8-sig")
    recipe = parse_recipe(doc)
    search = prepare_frame(raw, recipe, search_only=True, preserve_source_rows=True)
    indices = list(map(int, search.index))
    selected = set(indices)
    other = [i for i in range(90) if i not in selected]
    # Reference previous materialization semantics (small fixture only).
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header, rows = next(reader), [row for row in reader if row]
    def encode(ids):
        stream = io.StringIO(newline="")
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows[i] for i in ids)
        return stream.getvalue().encode()

    parts = _parts(raw, doc)
    assert parts.training_csv == encode(indices)
    assert parts.confirmation_csv == encode(other)
    assert parts.receipt["search_membership_sha256"] == canonical_sha256(indices)
    assert parts.receipt["confirmation_membership_sha256"] == canonical_sha256(other)


def test_expanded_rows_and_bytes_run_exact_registered_dev_folds():
    doc = _doc()
    stream = io.BytesIO()
    stream.write(b"rid,x,y,note\n")
    pad = b"a" * 360
    for i in range(50_000):
        x = i % 257
        stream.write(f"{i},{x},{3*x - 2},".encode() + pad + b"\n")
    raw = stream.getvalue()
    assert 16 * 1024**2 < len(raw) <= 32 * 1024**2
    assert limits.validate_csv_bounds(raw) == 50_000
    parts = _parts(raw, doc)
    assert parts.receipt["training_rows"] == 40_000
    assert parts.receipt["confirmation_rows"] == 10_000
    assert not parts.receipt["official_holdout_read"]
    assert not parts.receipt["scored"]
    action = {"action": "screen_candidate", "experiment": {
        "estimator_id": "linear_regularized", "objective": "mse", "feature_cols": ["x"],
        "params": {"alpha": 0}}}
    model = dev.measure_declarative_dev(json.dumps(action).encode(), raw, parse_recipe(doc))
    baseline = dev.measure_declarative_baseline(b'{"action":"measure_baseline","experiment":{"rule_id":"constant_mean"}}',
                                              raw, parse_recipe(doc))
    assert model["fold_count"] == baseline["fold_count"] == 3
    assert model["search_rows"] == baseline["search_rows"] == 40_000
    assert model["search_folds_sha256"] == baseline["search_folds_sha256"]
    assert model["mean_score"] < baseline["mean_score"]
    assert not model["official_evaluation"] and not baseline["official_evaluation"]
