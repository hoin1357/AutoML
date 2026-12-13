import csv
from datetime import date
from decimal import Decimal
import json

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from harness.studio_columnar import stage_columnar


pytestmark = pytest.mark.local_contract


def _read(source):
    target = source.parent / "stage.csv"
    stage_columnar(source, target)
    with target.open(encoding="utf8", newline="") as stream:
        return list(csv.reader(stream))


@pytest.mark.parametrize("suffix", [".JSON", ".jsonl"])
def test_json_keeps_late_fields_text_and_number_precision(tmp_path, suffix):
    source = tmp_path / ("선택 [1]" + suffix)
    records = ['{"id":"007","value":12345678901234567890.0100}', '{"value":null,"id":"002"}']
    records += [json.dumps({"id": "003", "value": "가" * 70_000}, ensure_ascii=False)]
    records += ['{"extra":"한글,\\n표","id":"004"}']
    line = "\n".join(records) if suffix == ".jsonl" else "[\n" + ",\n".join(records) + "\n]\n"
    source.write_text(line, encoding="utf-8-sig")
    (tmp_path / ("선택 1" + suffix)).write_text("wrong", encoding="utf8")
    assert _read(source) == [
        ["id", "value", "extra"], ["007", "12345678901234567890.0100", ""],
        ["002", "", ""], ["003", "가" * 70_000, ""], ["004", "", "한글,\n표"]]


@pytest.mark.parametrize("data", [
    "[]", "{}", "[null]", "[{}]", '[{"":1}]', '[{"id":1,"id":2}]', '[{"id":1},{"ID":2}]',
    '[{"x": [1]}]', '[{"x":{"y":1}}]', '[{"x":NaN}]', '[{"x":"private"}] more',
    '[{"x":"private"}', '[{"x":1},]', '[{"x":1} {"x":2}]',
])
def test_invalid_json_does_not_expose_input(tmp_path, data):
    path = tmp_path / "private.json"
    path.write_text(data, encoding="utf8")
    with pytest.raises(ValueError) as error:
        _read(path)
    assert "private" not in str(error.value) and str(tmp_path) not in str(error.value)


def test_parquet_streams_groups_and_keeps_types(tmp_path):
    source = tmp_path / "items.parquet"
    table = pa.table({"code": ["0001", "002"], "when": [date(2026, 1, 2), None],
                      "value": [Decimal("123.40"), Decimal("1.05")], "text": ['한,구"절', "a\nb"]})
    parquet.write_table(table, source, row_group_size=1)
    assert _read(source) == [["code", "when", "value", "text"],
                             ["0001", "2026-01-02", "123.40", '한,구"절'], ["002", "", "1.05", "a\nb"]]


@pytest.mark.parametrize("values", [[[1, 2]], [b"private"]])
def test_parquet_requires_flat_textual_values(tmp_path, values):
    source = tmp_path / "unsupported.parquet"
    parquet.write_table(pa.table({"x": values}), source)
    with pytest.raises(ValueError, match="일반 열"):
        _read(source)
