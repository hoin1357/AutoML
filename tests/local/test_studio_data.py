import csv
from datetime import date, timedelta
from zipfile import ZipFile

import pytest

from harness._pipeline_partition import partition_dataset
from harness.studio_data import build_config, prepare_data, prepare_tables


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


def test_anonymous_static_upload_keeps_original_seal_and_avoids_key_collisions(tmp_path):
    import hashlib
    from harness._pipeline_partition import index_observations

    raw = tmp_path / "source.csv"
    raw.write_text("Observation_ID,origin,amount\n" + "".join(
        f"A,Seoul,{i}\n" for i in range(80)), encoding="utf8")
    source = tmp_path / "input.csv"
    assert prepare_data(raw, source)["dates"] == []
    partition = partition_dataset(source, tmp_path / "run", split_mode="kfold", target="amount")
    indexed = index_observations(partition)
    assert indexed.metadata["observation_key"] == "auto_observation_id"
    assert indexed.metadata["holdout_identity_sha256"] == hashlib.sha256(partition.holdout_path.read_bytes()).hexdigest()
    assert indexed.holdout_sha256 == hashlib.sha256(indexed.holdout_path.read_bytes()).hexdigest()
    for kind in ("development_path", "holdout_path"):
        before = list(csv.reader(getattr(partition, kind).read_text(encoding="utf-8-sig").splitlines()))
        after = list(csv.reader(getattr(indexed, kind).read_text(encoding="utf-8-sig").splitlines()))
        assert [row[1:] for row in after] == before
        assert len({row[0] for row in after[1:]}) == len(after) - 1


@pytest.mark.parametrize("separator", [";", "\t", "|", ","])
def test_alternate_delimiters_preserve_quotes_and_empty_fields(tmp_path, separator):
    source, dest = tmp_path / "source.csv", tmp_path / "input.csv"
    columns = ["id", "a, description", "count", "name" * 60]
    rows = [["0001", "inside; quotes, yes", "", "A"], ["0002", "first\nsecond", "2", "B"]]
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream, delimiter=separator).writerows([[], columns, *rows])
    assert prepare_data(source, dest)["columns"] == columns
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.reader(stream)) == [columns, *rows]


def test_alternate_delimiter_never_hides_malformed_row(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("key;amount\none;1\ntwo;2;3\n")
    with pytest.raises(ValueError):
        prepare_data(source, tmp_path / "out.csv")


def test_month_labels_are_evaluated_at_period_end_and_keep_original_seal(tmp_path):
    from harness._pipeline_partition import index_observations

    raw, source = tmp_path / "source.csv", tmp_path / "input.csv"
    raw.write_text("period,count\n" + "".join(f"2024-{month:02},1\n" for month in range(1, 11)))
    assert prepare_data(raw, source)["dates"] == ["period"]
    original = partition_dataset(source, tmp_path / "run", target_maturity_days=0)
    assert original.holdout_start.startswith("2024-09-30")
    indexed = index_observations(original)
    assert "2024-02-29" in indexed.development_path.read_text()
    assert "2024-09-30" in indexed.holdout_path.read_text()
    assert "2024-09,1" in original.holdout_path.read_text(encoding="utf-8-sig")
    assert indexed.metadata["holdout_identity_sha256"] == original.holdout_sha256


def test_calendar_is_derived_from_registered_clock_not_future_outcome(tmp_path):
    from harness._pipeline_partition import index_observations

    source = tmp_path / "observations.csv"
    source.write_text("logged,calendar_month,measurement\n" + "".join(
        f"{date(2024, 1, 1) + timedelta(i)},0,{100 - i}\n" for i in range(45)))
    original = partition_dataset(source, tmp_path / "run", time_column="logged", target_maturity_days=0)
    indexed = index_observations(original)
    assert indexed.metadata["calendar_inputs"] == {"auto_calendar_month": "month", "calendar_iso_weekday": "iso_weekday"}
    assert indexed.metadata["holdout_identity_sha256"] == original.holdout_sha256
    with indexed.development_path.open(encoding="utf8") as rows:
        for row in csv.DictReader(rows):
            day = date.fromisoformat(row["logged"])
            assert int(row["auto_calendar_month"]) == day.month
            assert int(row["calendar_iso_weekday"]) == day.isoweekday()
            assert row["calendar_month"] == "0"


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


def test_append_csv_and_excel_reorders_columns_and_rechecks_ids(tmp_path):
    excel = pytest.importorskip("openpyxl")
    first, second, dest = tmp_path / "one.csv", tmp_path / "two.xlsx", tmp_path / "result.csv"
    first.write_text("주문번호,when,금액\n01,,110\n", encoding="cp949")
    book = excel.Workbook()
    book.active.append(["when", "금액", "주문번호"])
    book.active.append([date(2026, 4, 2), 120, "01"])
    book.save(second)
    profile = prepare_tables([first, second], dest)
    assert profile["rows"] == 2 and not profile["ids"] and profile["dates"] == ["when"]
    assert "이어 붙" in str(profile["warnings"]) and "UTF-8" in str(profile["warnings"])
    assert dest.read_text(encoding="utf-8").splitlines() == [
        "주문번호,when,금액", "01,,110", "01,2026-04-02T00:00:00,120"]


def test_join_multiple_lookups_preserves_base_rows_and_exact_text(tmp_path):
    base, centers, meals, dest = [tmp_path / name for name in ("train.csv", "centers.csv", "meals.csv", "out.csv")]
    base.write_text("id,center_id,meal_id\n4,01,A\n2,1,B\n1,01,B\n", encoding="utf-8")
    centers.write_text("city,center_id\n서울,1\n원주,01\n", encoding="utf-8")
    meals.write_text('meal_id,menu,when\nB,순대,2026-01-03\nA,"빵,우유",2026-01-01\n', encoding="utf-8")
    profile = prepare_tables([base, centers, meals], dest)
    assert profile["rows"] == 3 and profile["ids"] == ["id"] and profile["dates"] == ["when"]
    assert "center_id, meal_id" in str(profile["warnings"]) and "원주" not in str(profile)
    assert dest.read_text(encoding="utf-8").splitlines() == [
        "id,center_id,meal_id,city,menu,when", '4,01,A,원주,"빵,우유",2026-01-01',
        "2,1,B,서울,순대,2026-01-03", "1,01,B,원주,순대,2026-01-03"]


@pytest.mark.parametrize("others", [
    ["other,menu\n1,A"], ["id,store,extra\n1,A,B"], ["store\nA"], ["store,city\nA,X\nA,Y"],
    ["store,city\nA,X\n ,Y"], ["store,city\nC,X"], ["store,city\nA,X", "id,city\n1,X"],
    ["store,city\nA,X", "id,store\n2,A"], ["id,store\n2,A", "store,city\nA,X"],
    ["id,store\n2,A", "id,store\n3"], ["store,city\nA,X", "store,city2\n"], ["id,store\n\x00,A"],
])
def test_unsafe_table_combinations_leave_destination_untouched(tmp_path, others):
    sources = []
    for i, text in enumerate(["id,store\nsecret,A", *others]):
        source = tmp_path / f"{i}.csv"
        source.write_text(text, encoding="utf-8")
        sources.append(source)
    dest = tmp_path / "input.csv"
    dest.write_bytes(b"keep")
    with pytest.raises(ValueError) as error:
        prepare_tables(sources, dest)
    assert "secret" not in str(error.value) and dest.read_bytes() == b"keep"


def test_merged_size_limit_and_original_protection(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", 50)
    base, stores = tmp_path / "one.csv", tmp_path / "two.csv"
    base.write_bytes(b"id,store\n1,A\n2,A\n3,A\n")
    stores.write_bytes(b"store,city\nA,SomeLongTownName\n")
    with pytest.raises(ValueError, match="70MB"):
        prepare_tables([base, stores], tmp_path / "merged.csv")
    with pytest.raises(ValueError, match="원본"):
        prepare_tables([base, stores], stores)
    assert not (tmp_path / "merged.csv").exists()
    assert prepare_tables([base], tmp_path / "single.csv")["rows"] == 3
