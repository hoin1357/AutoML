import csv
from datetime import date

import duckdb
import pytest

from harness.studio_parquet import prepare_parquet
from harness.studio_desktop import prepare_selected


pytestmark = pytest.mark.local_contract


def _csv(path, text):
    path.write_text(text, encoding="utf-8-sig", newline="")
    return path


def _read(path):
    with duckdb.connect() as db:
        return db.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchall()


def test_mixed_delimiters_on_disk_preserve_quoted_values_and_names(tmp_path):
    first = _csv(tmp_path / "one.csv", '\nid;tag;value\n001;"left;right";"1,5"\n')
    second = _csv(tmp_path / "two.csv", 'tag\tvalue\tid\n"q\tq"\t3\t002\n')
    dest = tmp_path / "result.parquet"
    assert prepare_parquet([first, second], dest)["columns"] == ["id", "tag", "value"]
    assert _read(dest) == [("001", "left;right", "1,5"), ("002", "q\tq", "3")]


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


def test_csv_filename_is_literal_when_a_pattern_also_matches(tmp_path):
    source = _csv(tmp_path / "sales [1].csv", "id,value\n1,chosen\n")
    _csv(tmp_path / "sales 1.csv", "id,value\n2,other\n")
    dest = tmp_path / "result.parquet"
    prepare_parquet([source], dest)
    assert _read(dest) == [("1", "chosen")]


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


def test_desktop_combined_size_switches_excel_and_csv_to_disk(tmp_path, monkeypatch):
    excel = pytest.importorskip("openpyxl")
    source = tmp_path / "매장.XLSX"
    book = excel.Workbook()
    sheet = book.create_sheet("정보")
    sheet.append(["store", "opened"])
    sheet.append([7, date(2020, 1, 2)])
    sheet["A2"].number_format = "000"
    book.save(source)
    sales = _csv(tmp_path / "sales.csv", "store,sales\n007,100\n007,200\n")
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", source.stat().st_size)
    result = prepare_selected([sales, source], tmp_path)
    assert result["storage"] == "parquet" and result["rows"] == 2 and result["dates"] == ["opened"]
    assert "정보" in str(result["warnings"])
    dest = tmp_path / "input.parquet"
    assert _read(dest) == [("007", "100", "2020-01-02T00:00:00"), ("007", "200", "2020-01-02T00:00:00")]
    assert set(tmp_path.iterdir()) == {source, sales, dest}


def test_excel_expansion_retries_only_on_desktop_and_checks_cells(tmp_path, monkeypatch):
    excel = pytest.importorskip("openpyxl")
    source = tmp_path / "orders.xlsx"
    book = excel.Workbook()
    book.active.append(["product"])
    for _ in range(100):
        book.active.append(["x" * 100])
    book.save(source)
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", source.stat().st_size + 1)
    with pytest.raises(ValueError, match="70MB"):
        prepare_selected([source], tmp_path, desktop=False)
    assert prepare_selected([source], tmp_path)["rows"] == 100
    dest = tmp_path / "input.parquet"
    assert len(_read(dest)) == 100
    book.active["A2"] = "=1+1"
    book.save(source)
    with pytest.raises(ValueError, match="수식"):
        prepare_selected([source], tmp_path)
    assert len(_read(dest)) == 100
    assert set(tmp_path.iterdir()) == {source, dest}
