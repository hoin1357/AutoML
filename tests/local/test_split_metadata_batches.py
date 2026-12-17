"""Differential checks against the original eager parser, synthetic data only."""
import csv
from io import BytesIO, StringIO
import json

import pandas as pd
import pytest

from harness.model_lab import _referee_data, split_designer
from harness.model_lab.design_package import build_design_package
from test_design_package import agreement, ontology
from test_split_designer import PROMPTS, RecordingTransport, chronological_config, chronological_plan, wire


pytestmark = pytest.mark.local_contract


@pytest.fixture
def package():
    return build_design_package(ontology=ontology(), design_agreement=agreement())


def _legacy(content, package, *, origin_col=None, group_col=None):
    converters = {group_col: _referee_data._lexical_value} if group_col is not None else None
    frame = pd.read_csv(BytesIO(content), converters=converters)
    return split_designer.build_split_metadata(frame, package, origin_col=origin_col, group_col=group_col)


def _content(columns, values):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(values)
    return buffer.getvalue().encode("utf-8-sig")


@pytest.mark.parametrize("batch", [1, 3, 50])
@pytest.mark.parametrize("axes", [{}, {"group_col": "key"}, {"origin_col": "date"},
                                  {"origin_col": "date", "group_col": "key"}])
def test_binary_equal_metadata_for_multiple_csv_chunks(package, monkeypatch, batch, axes):
    monkeypatch.setattr(split_designer, "_SPLIT_METADATA_BATCH_ROWS", batch)
    stamps = ["2025-12-31T23:30:00.000000001Z", "2026-01-01T08:30:00.000000001+09:00",
              "2026-01-01T00:00:00.000000003+00:00", "2026-01", "2026-01-31",
              "2026-02-01 01:23:45+00:00", "2024-02", "2025-12-31T23:30:00.000000002Z"]
    keys = ["001", "1", "NA", "NULL", "", " ", "한글, A", 'A"\r\nB']
    content = _content(("data", "date", "outcome", "key", "feature"),
                       [('따옴표,\r\n"inside"', stamp, "OUTCOME_VALUE_MUST_STAY_HIDDEN", key, "RAW_FEATURE")
                        for stamp, key in zip(stamps, keys, strict=True)])
    expected = _legacy(content, package, **axes)
    actual = split_designer._split_metadata_from_csv(content, package, **axes)
    assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
    assert actual["total_rows"] == 8
    assert "OUTCOME_VALUE_MUST_STAY_HIDDEN" not in str(actual)
    if "group_col" in axes:
        assert actual["n_groups"] == 6  # preserve eager NA handling and distinct "001" vs "1"
    if "origin_col" in axes:
        assert actual["distinct_origins"] == 6  # identical absolute nanosecond, and January end duplicated


@pytest.mark.parametrize("datum,axes", [
    (b"date,x\n2026-01-01,2\n01/02/2026,4\n", {"origin_col": "date"}),
    (b"date,x\n2026-01-01,2\n2026-02-30,4\n", {"origin_col": "date"}),
    (b"date,x\n2026-01-01,2\n,4\n", {"origin_col": "date"}),
    (b"date,x\n2026-01-01,2\n20260102,4\n", {"origin_col": "date"}),
    (b"date,x\n2026-01-01,3\n2026-01-02,4,extra\n", {"origin_col": "date"}),
    (b"date,x\n2026-01-01,2\n" + b'"bad', {}),
    (b"date,x\n2026-01-01,2\n", {"origin_col": "missing"}),
    (b"date,x\n2026-01-01,2\n", {"group_col": "missing"}),
    (b"date,outcome\n2026-01-01,2\n", {"origin_col": "outcome"}),
    (b"", {}),
])
def test_invalid_and_ambiguous_inputs_match_error_type_and_reason(package, monkeypatch, datum, axes):
    monkeypatch.setattr(split_designer, "_SPLIT_METADATA_BATCH_ROWS", 1)
    with pytest.raises(Exception) as eager:
        _legacy(datum, package, **axes)
    with pytest.raises(type(eager.value)) as batch:
        split_designer._split_metadata_from_csv(datum, package, **axes)
    assert str(batch.value) == str(eager.value)


@pytest.mark.parametrize("axes", [{}, {"origin_col": "clock", "group_col": "group"}])
def test_header_only_metadata_matches_existing_route(package, axes):
    content = b"clock,group,other\r\n"
    assert split_designer._split_metadata_from_csv(content, package, **axes) == _legacy(content, package, **axes)


def test_only_axes_retained_and_no_eager_read_for_initial_metadata(package, monkeypatch):
    monkeypatch.setattr(split_designer, "_SPLIT_METADATA_BATCH_ROWS", 4)
    original_csv_read = pd.read_csv
    shapes = []

    def watch_csv(*args, **kwargs):
        assert kwargs["chunksize"] == 4
        return original_csv_read(*args, **kwargs)

    def inspect(frame, *args, **kwargs):
        shapes.append((len(frame), list(frame.columns)))
        report = {"total_rows": len(frame)}
        return report

    content = _content(("clock", "group", "target", "raw"),
                       [("2026-01-01", "001", "SECRET", "raw example")] * 13)
    monkeypatch.setattr(pd, "read_csv", watch_csv)
    monkeypatch.setattr(split_designer, "build_split_metadata", inspect)
    for axes in ({}, {"origin_col": "clock", "group_col": "group"}):
        assert split_designer._split_metadata_from_csv(content, package, **axes)["total_rows"] == 13
    assert shapes == [(13, []), (13, ["clock", "group"])]


def test_actual_split_role_payload_and_compiled_assignment_are_unchanged(package, tmp_path, monkeypatch):
    monkeypatch.setattr(split_designer, "_SPLIT_METADATA_BATCH_ROWS", 7)
    path = tmp_path / "synthetic-development.csv"
    dates = pd.date_range("2023-01-01", "2025-01-01", tz="UTC", inclusive="left")
    frame = pd.DataFrame({"origin": dates, "target_on": dates, "x": 7.5,
                          "outcome": list(range(len(dates))), "group": ["01"] * len(dates)})
    frame.to_csv(path, index=False)
    plan = wire(chronological_plan())
    fold_membership = []
    original_folds = _referee_data._make_time_folds

    def record_folds(*args, **kwargs):
        folds = original_folds(*args, **kwargs)
        fold_membership.extend((fold.fold_id, tuple(fold.train.index), tuple(fold.evaluation.index)) for fold in folds)
        return folds

    monkeypatch.setattr(_referee_data, "_make_time_folds", record_folds)

    def call(transport):
        return split_designer.design_splits_with_llm(
            transport, package=package, data_path=path, base_config=chronological_config(), prompts_dir=PROMPTS,
        )
    prototype = RecordingTransport([plan])
    batched = call(prototype)
    actual_folds = tuple(fold_membership)
    fold_membership.clear()
    monkeypatch.setattr(split_designer, "_split_metadata_from_csv", _legacy)
    baseline = RecordingTransport([plan])
    eager = call(baseline)
    assert prototype.contexts == baseline.contexts
    assert batched == eager
    assert actual_folds and tuple(fold_membership) == actual_folds
    # Only the immutable plan compiler runs here, no evaluator or fit.
    assert prototype.contexts[0].role == "split_designer"
    assert batched["recipe"] == eager["recipe"]
