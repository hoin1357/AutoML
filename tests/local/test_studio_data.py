import csv
from datetime import date, timedelta
from zipfile import ZipFile

import pytest

from harness._pipeline_partition import partition_dataset
from harness.studio_data import build_config, prepare_data


pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("encoding", ["cp949", "utf-8-sig"])
def test_normalize_upload_without_returning_records(tmp_path, encoding):
    source, dest = tmp_path / "sample.CSV", tmp_path / "input.csv"
    source.write_text('\n 주문번호 ,고객ID,거래일,주소\n001,A,2026-01-02,"비공개,1"\n\n002,A,2026-01-03,B\n',
                      encoding=encoding)
    profile = prepare_data(source, dest)
    assert profile["columns"] == ["주문번호", "고객ID", "거래일", "주소"]
    assert profile["rows"] == 2 and profile["dates"] == ["거래일"] and profile["ids"] == ["주문번호"]
    assert "비공개" not in str(profile)
    assert bool(profile["warnings"]) == (encoding == "cp949")
    with dest.open(encoding="utf8", newline="") as stream:
        _, first, second = list(csv.reader(stream))
    assert first == ["001", "A", "2026-01-02", "비공개,1"] and second[0] == "002"


def test_use_first_nonempty_sheet_with_excel_ids_and_sparse_rows(tmp_path):
    excel = pytest.importorskip("openpyxl")
    source, dest = tmp_path / "sample.xlsx", tmp_path / "input.csv"
    book = excel.Workbook()
    data = book.create_sheet("매출")
    data.append(["ID", "when", "value"])
    data.append([123, date(2025, 4, 1)])
    data["A2"].number_format = "00000"
    data.append(["00124", date(2025, 4, 2), 0])
    book.create_sheet("other").append(["다른 자료"])
    book.save(source)
    profile = prepare_data(source, dest)
    assert "매출" in profile["warnings"][0] and profile["dates"] == ["when"]
    assert profile["ids"] == ["ID"] and profile["rows"] == 2
    lines = dest.read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("00123,2025-04-01") and lines[1].endswith(",") and lines[2].endswith(",0")
    assert len(lines) == 3
    data["C2"] = "=1+2"
    book.save(source)
    with pytest.raises(ValueError, match="수식"):
        prepare_data(source, dest)
    assert dest.read_text(encoding="utf-8").splitlines() == lines


@pytest.mark.parametrize("data", ["", "\n", "a,a\n1,2", "a,\n1,2", "a,b\n", "a,b\n1", 'a,b\n1,"2', "a\x00,b\n1,2"])
def test_invalid_csv_does_not_overwrite_existing_data(tmp_path, data):
    source, dest = tmp_path / "sample.csv", tmp_path / "input.csv"
    source.write_text(data, encoding="utf8")
    dest.write_text("keep", encoding="utf8")
    with pytest.raises(ValueError):
        prepare_data(source, dest)
    assert dest.read_text(encoding="utf8") == "keep"


def test_invalid_excel_does_not_expose_parser_details(tmp_path):
    pytest.importorskip("openpyxl")
    source = tmp_path / "bad.xlsx"
    with ZipFile(source, "w") as packed:
        packed.writestr("xl/sharedStrings.xml", "<!DOCTYPE foo><foo/>")
    with pytest.raises(ValueError, match="엑셀"):
        prepare_data(source, tmp_path / "input.csv")


@pytest.mark.parametrize("column", ["거래일", "date", "주문일자", "origin", "시간정보"])
def test_no_calendar_is_silently_split_at_random(tmp_path, column):
    source, dest = tmp_path / "sample.csv", tmp_path / "input.csv"
    rows = [f"{date(2026, 1, 1) + timedelta(days=i)},A,{i}" for i in range(20)]
    source.write_text(f"{column},매장,매출\n" + "\n".join(rows), encoding="utf8")
    profile = prepare_data(source, dest)
    with pytest.raises(ValueError, match="시간순"):
        build_config(profile, {})
    config = build_config(profile, {"mode": "time", "origin": column, "lag": 1})
    assert "target_col" not in config
    partition = partition_dataset(dest, tmp_path / "run", time_column=config["origin_col"],
                                  split_mode=config["split_mode"], target_maturity_days=config["target_maturity_days"])
    assert partition.metadata["strategy"] == "chronological"
    assert partition.metadata["crossing_rows_excluded"] == 1
    assert partition.metadata["holdout_rows"] == 4


def test_choose_split_with_explicit_clocks_and_group_roles():
    profile = {"columns": ["ID", "매장", "예측일", "확정일"], "rows": 50, "dates": []}
    assert build_config(profile, {}) == {}
    assert build_config(profile, {"mode": "static"}) == {"split_mode": "kfold"}
    assert build_config(profile, {"mode": "group", "group": "매장", "id": "ID"}) == {
        "split_mode": "group_kfold", "group_col": "매장", "row_id_col": "ID",
    }
    timed = {"mode": "time", "origin": "예측일"}
    assert build_config(profile, {**timed, "lag": 0})["target_maturity_days"] == 0
    assert build_config(profile, {**timed, "settled": "확정일"})["target_on_col"] == "확정일"
    for bad in (timed, {**timed, "lag": -1}, {**timed, "lag": True}, {**timed, "settled": "예측일"},
                {**timed, "settled": "확정일", "lag": 3}, {"mode": "group", "group": "X"},
                {"mode": "group", "id": "매장", "group": "매장"}, {"mode": "other"}):
        with pytest.raises(ValueError):
            build_config(profile, bad)


def test_single_prediction_record_is_allowed_but_cannot_be_split(tmp_path):
    source, dest = tmp_path / "single.csv", tmp_path / "input.csv"
    source.write_text("feature\n120", encoding="utf8")
    profile = prepare_data(source, dest)
    assert profile["rows"] == 1
    with pytest.raises(ValueError, match="학습용"):
        build_config(profile, {})
