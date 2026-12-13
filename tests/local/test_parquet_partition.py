import csv
from dataclasses import replace

import pytest

from harness import _parquet_partition
from harness._pipeline_intake import _key_frame, resolve_sources
from harness._pipeline_partition import partition_dataset
from harness.studio_parquet import prepare_parquet


pytestmark = pytest.mark.local_contract


@pytest.fixture
def staged(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "date", "settled", "매장", "x", "y"])
        for i in range(33):
            day = i % 15 + 1
            writer.writerow([f"{i:04}", f"{i % 6:02}", f"2026-02-{day:02}", f"2026-02-{day+1:02}",
                             '서울, "역"\r\n1' if i % 2 else "", i % 7, i])
    destination = tmp_path / "sales [1].parquet"
    prepare_parquet([source], destination)
    plan = _parquet_partition.plan_resources
    monkeypatch.setattr(_parquet_partition, "plan_resources",
                        lambda *a, **kw: replace(plan(*a, **kw), batch_rows=4))
    return source, destination


@pytest.mark.parametrize("options", [
    dict(split_mode="kfold"),
    dict(split_mode="kfold", row_id_column="id", target="y", duplicate_group_columns=["x"]),
    dict(split_mode="group_kfold", group_column="group", row_id_column="id"),
    dict(split_mode="group_kfold", group_column="group", task="ranking", target="y"),
    dict(split_mode="chronological", time_column="date", target_maturity_days=0),
    dict(time_column="date", target_maturity_days=2, row_id_column="id"),
    dict(time_column="date", target_on_column="settled", holdout_start="2026-02-10"),
])
def test_parquet_preserves_all_csv_partition_bytes_and_metadata(staged, tmp_path, options):
    csv_path, parquet_path = staged
    expected = partition_dataset(csv_path, tmp_path / "csv", **options)
    actual = partition_dataset(parquet_path, tmp_path / "parquet", **options)
    assert actual.metadata == expected.metadata
    assert actual.development_path.read_bytes() == expected.development_path.read_bytes()
    assert actual.holdout_path.read_bytes() == expected.holdout_path.read_bytes()


def test_unknown_outcome_keeps_identical_source_records_in_one_partition(tmp_path):
    source = tmp_path / "anonymous.csv"
    source.write_text("reading,zone\n" + "".join(f"{i % 23},A\n" for i in range(230)))
    parquet = tmp_path / "anonymous.parquet"
    prepare_parquet([source], parquet)
    for path in (source, parquet):
        result = partition_dataset(path, tmp_path / path.suffix[1:], split_mode="kfold")
        assert result.metadata["overlapping_holdout_rows"] == 0
        development = result.development_path.read_text().splitlines()[1:]
        held = result.holdout_path.read_text().splitlines()[1:]
        assert len(development) + len(held) == 230
        assert not set(development).intersection(held)
        assert len(held) == 10 * len(set(held))


def test_development_key_projection_preserves_leading_zeros_and_checks_digest(staged, tmp_path):
    _, source = staged
    with pytest.raises(ValueError, match="development CSV"):
        resolve_sources(sources={"lookup": source})
    partition = partition_dataset(source, tmp_path / "run", split_mode="kfold")
    path, digest = partition.development_path, partition.metadata["development_sha256"]
    keys = _key_frame(path, digest, {"id", "group"})
    assert list(keys) == ["id", "group"] and keys["id"].str.len().eq(4).all()
    with path.open("ab") as stream:
        stream.write(b"\r\n")
    with pytest.raises(ValueError, match="changed after profiling"):
        _key_frame(path, digest, {"id"})


@pytest.mark.parametrize("options,why", [
    (dict(split_mode="kfold", row_id_column="group"), "present and unique"),
    (dict(split_mode="group_kfold", group_column="매장"), "must be present"),
    (dict(time_column="date", target_on_column="id"), "ISO calendar dates"),
    (dict(time_column="settled", target_on_column="date"), "on or after"),
    (dict(split_mode="kfold", holdout_sha256="0" * 64), "registered SHA-256"),
])
def test_parquet_invalid_input_leaves_no_partial_data(staged, tmp_path, options, why):
    run = tmp_path / "run"
    with pytest.raises(ValueError, match=why):
        partition_dataset(staged[1], run, **options)
    assert not list(run.rglob("*.csv"))


def test_parquet_does_not_overwrite_a_sealed_file(staged, tmp_path):
    run = tmp_path / "run"
    private = run / "private"
    private.mkdir(parents=True)
    held = private / "holdout.csv"
    held.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        partition_dataset(staged[1], run, split_mode="kfold")
    assert held.read_bytes() == b"existing"
    assert not (run / "05_splits/development.csv").exists()


def test_parquet_groups_equivalent_timezones_and_preserves_nanoseconds(tmp_path):
    source = tmp_path / "dates.csv"
    source.write_text("id,date\n"
                      "1,2026-01-01T00:00:00.000000001Z\n"
                      "2,2026-01-01T00:00:00.000000002Z\n"
                      "3,2026-01-01T09:00:00.000000002+09:00\n", encoding="utf-8")
    table = tmp_path / "input.parquet"
    prepare_parquet([source], table)
    expected = partition_dataset(source, tmp_path / "csv", target_maturity_days=0)
    saved = partition_dataset(table, tmp_path / "disk", target_maturity_days=0)
    assert saved.metadata == expected.metadata
    assert saved.metadata["holdout_rows"] == 2


def test_parquet_checks_space_and_rejects_separate_holdout(staged, tmp_path, monkeypatch):
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="supplied holdout"):
        partition_dataset(staged[1], run, split_mode="kfold", holdout_path=staged[0])

    def full(folder, required):
        assert required > 0
        raise OSError("full")

    monkeypatch.setattr(_parquet_partition, "check_disk_space", full)
    with pytest.raises(OSError, match="full"):
        partition_dataset(staged[1], run, split_mode="kfold")
    assert not list(run.rglob("*.csv"))
