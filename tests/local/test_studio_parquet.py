import csv

import duckdb
import pytest

from harness.studio_parquet import prepare_parquet


pytestmark = pytest.mark.local_contract


def _csv(path, text):
    path.write_text(text, encoding="utf-8-sig", newline="")
    return path


def _read(path):
    with duckdb.connect() as db:
        return db.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchall()


def test_append_csv_by_name_rechecks_id_beyond_first_100_rows(tmp_path):
    first = _csv(tmp_path / "1.csv", "id,when,v\n" + "".join(f"{i:03},2026-01-01,0\n" for i in range(120)))
    second = _csv(tmp_path / "2.CSV", '\n v, id ,when\n"세종,서울",000,\n')
    dest = tmp_path / "full.parquet"
    result = prepare_parquet([first, second], dest)
    assert result["columns"] == ["id", "when", "v"]
    assert result["rows"] == 121 and result["ids"] == [] and result["dates"] == ["when"]
    assert "이어 붙" in str(result["warnings"])
    rows = _read(dest)
    assert rows[0] == ("000", "2026-01-01", "0")
    assert rows[-1] == ("000", "", "세종,서울")


def test_lookup_preserves_text_order_and_quoted_names(tmp_path):
    key = '매장"코드; DROP TABLE ref0; --'
    first = tmp_path / "판매 [3월] ' 자료.csv"
    with first.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["id", key, "item", "_studio_order"], ["02", "1", "B", "x"],
                                 ["01", "01", "A", "y"], ["03", "1", "A", "x"]])
    lookup = tmp_path / "shop.csv"
    with lookup.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["city", key], ["London", "01"], ["Seoul", "1"]])
    items = _csv(tmp_path / "items.csv", "item,value\nA,10\nB,20\n")
    dest = tmp_path / "full.parquet"
    result = prepare_parquet([first, lookup, items], dest)
    assert result["columns"] == ["id", key, "item", "_studio_order", "city", "value"]
    assert result["rows"] == 3 and result["ids"] == ["id"]
    assert "London" not in str(result)
    assert _read(dest) == [("02", "1", "B", "x", "Seoul", "20"),
                           ("01", "01", "A", "y", "London", "10"),
                           ("03", "1", "A", "x", "Seoul", "10")]


@pytest.mark.parametrize("texts", [
    ["id,ID\n1,2"], ["a,\nx,y"], ["x,y\n"], ["x,y\nsecret"], ["x,y\nx,\x00"],
    ["key,id\na,01", "key,city\nb,x"], ["key,id\na,01", "key,city\na,x\na,y"],
    ["key,id\na,01", "key,city\na,x\n\t,y"], ["key,id\na,01", "key,id,x\na,01,x"],
    ["key,id\na,01", "key,city\na,x", "id,CITY\n01,y"],
    ["key,id\na,01", "id,key\n02,a", "key,city\na,x"],
    ["key,id\na,01", "key,id\n"], ["key,id\na,01", "unrelated,city\na,x"],
])
def test_invalid_csv_is_atomic_and_does_not_expose_rows(tmp_path, texts):
    files = [_csv(tmp_path / f"{i}.csv", text) for i, text in enumerate(texts)]
    dest = tmp_path / "full.parquet"
    dest.write_bytes(b"prior")
    with pytest.raises(ValueError) as exc:
        prepare_parquet(files, dest)
    assert "secret" not in str(exc.value) and str(tmp_path) not in str(exc.value)
    assert dest.read_bytes() == b"prior"
    assert set(tmp_path.iterdir()) == {*files, dest}


def test_source_protection_and_bounded_disk_import(tmp_path, monkeypatch):
    source = _csv(tmp_path / "single.csv", "id,v\n0001,10\n")
    with pytest.raises(ValueError):
        prepare_parquet([source], source)
    with pytest.raises(ValueError):
        prepare_parquet([], tmp_path / "none.parquet")
    with pytest.raises(ValueError):
        prepare_parquet([tmp_path / "missing.xlsx"], tmp_path / "none.parquet")
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", 1)
    dest = tmp_path / "result.parquet"
    profile = prepare_parquet([source], dest)
    assert profile == dict(columns=["id", "v"], rows=1, ids=["id"], dates=[], warnings=[])
    assert _read(dest) == [("0001", "10")]
