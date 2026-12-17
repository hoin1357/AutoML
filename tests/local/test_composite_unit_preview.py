"""Preview-only checks; verify aggregate geometry without reserving/scoring units."""
import csv
from hashlib import sha256

import pytest

from harness.composite_units import KEY_VERSION, UNIT, preview_group_geometry, tuple_id
from harness.studio_parquet import prepare_parquet

pytestmark = pytest.mark.local_contract
COLS = ["district", "variant"]
HEADER = [*COLS, "sensor", "result", "receipt"]


def write(path, rows, header=HEADER):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def stage(tmp, storage, rows, name="data"):
    source = write(tmp / f"{name}.csv", rows)
    if storage == "parquet":
        staged = tmp / f"{name}.parquet"
        prepare_parquet([source], staged)
        return staged
    return source


def preview(path, **overrides):
    return preview_group_geometry(path, **({"columns": COLS, "target": "result", "row_id_column": "receipt"}
                                           | overrides))


@pytest.mark.parametrize("storage", ["csv", "parquet"])
def test_preview_only_reports_counts_and_survives_reorder_and_outcome_change(tmp_path, storage):
    rows = [("long|x", "a", 1, 3, "r1"), ("long", "x|a", 200, 8, "r2"),
            ("long|x", "a", 0, 0, "r3"), ("long", "a\nz", 7, 12, "r4")]
    source = stage(tmp_path, storage, rows)
    changed = stage(tmp_path, storage,
                    [(left, right, x + 1, -label, f"changed-{row_id}")
                     for left, right, x, label, row_id in reversed(rows)], "changed")
    expected = {"row_count": 4, "unit_count": 3, "repeated_row_count": 1, "key_version": KEY_VERSION}
    sha = sha256(source.read_bytes()).digest()
    files_before = set(tmp_path.rglob("*"))
    assert preview(source) == expected
    assert preview(changed) == expected
    assert sha256(source.read_bytes()).digest() == sha
    assert set(tmp_path.rglob("*")) == files_before


@pytest.mark.parametrize("storage", ["csv", "parquet"])
def test_same_tuple_counts_once_across_preview_batch_boundary(tmp_path, storage):
    rows = [("001", "v", i, i, f"r{i}") for i in range(8193)] + [("01", "v", 7, 9, "last")]
    source = stage(tmp_path, storage, rows)
    assert preview(source) == {
        "row_count": 8194, "unit_count": 2, "repeated_row_count": 8192, "key_version": KEY_VERSION,
    }


def test_tuple_encoding_preserves_lexical_values_and_positions():
    cases = [("ab", "c"), ("a", "bc"), ("a|b", "c"), ("a", "b|c"), ("a", "b\nc"),
             ("1.0", "p"), ("1", "p"), ("01", "p"), ("P", "01"), ("01", "P"),
             ("1e0", "p"), ("\u00e9", "b"), ("e\u0301", "b"), ("\N{SNOWMAN}", "c")]
    assert len({tuple_id(x) for x in cases}) == len(cases)
    assert tuple_id(cases[0]) == tuple_id(iter(cases[0]))


@pytest.mark.parametrize("key", ["", "  ", " leading", "trailing "])
@pytest.mark.parametrize("storage", ["csv", "parquet"])
def test_missing_or_ambiguous_cell_fails_without_creating_files(tmp_path, key, storage):
    source = stage(tmp_path, storage, [(key, "v", 0, 3, "id1"), ("other", "v", 1, 4, "id2")])
    files_before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="Composite identifiers"):
        preview(source)
    assert set(tmp_path.rglob("*")) == files_before


def test_parquet_null_is_not_an_implicit_unit(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "null.parquet"
    pq.write_table(pa.table({"district": pa.array(["d1", None, "d2"], type=pa.string()),
                             "variant": ["v1", "v1", "v1"], "result": ["a", "b", "c"]}), path)
    with pytest.raises(ValueError, match="Composite identifiers"):
        preview(path)


@pytest.mark.parametrize("options", [
    {"target": None}, {"target": "missing"}, {"columns": []}, {"columns": ["district"]},
    {"columns": ["district", "district"]}, {"columns": ["district", "DISTRICT"]},
    {"columns": ["district", "absent"]}, {"columns": ["district", "result"]},
    {"columns": ["district", "receipt"]}, {"excluded": ["variant"]},
])
def test_approval_must_select_distinct_physical_eligible_columns(tmp_path, options):
    source = stage(tmp_path, "csv", [("d", "v", 0, 2, "r1"), ("other", "v", 1, 3, "r2")])
    with pytest.raises(ValueError, match="composite_group_columns|physical target"):
        preview(source, **options)


@pytest.mark.parametrize("duplicate", [UNIT.upper(), "DISTRIct"])
def test_header_ambiguity_or_reserved_name_rejected(tmp_path, duplicate):
    source = write(tmp_path / "raw.csv", [("d", "v", 0, 2, "r", "extra")], header=HEADER + [duplicate])
    with pytest.raises(ValueError, match="unambiguous|reserved"):
        preview(source)


def test_preview_rejects_single_unit(tmp_path):
    source = stage(tmp_path, "csv", [("d", "v", 0, 2, "r1"), ("d", "v", 1, 3, "r2")])
    with pytest.raises(ValueError, match="at least two distinct units"):
        preview(source)
