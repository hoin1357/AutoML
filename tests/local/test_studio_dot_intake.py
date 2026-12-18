"""Check the real Studio intake before any server, carrier or model execution."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import UploadFile
from openpyxl import Workbook

from harness import studio, studio_data, studio_desktop, studio_dot_assisted


class _IntakeOnly(Exception):
    """Stop at the mailbox boundary, after preparation and before any listeners."""


def _staged_project(tmp_path, source, monkeypatch):
    run = tmp_path / "hosted"
    run.mkdir()
    create_child = studio_dot_assisted._new_child

    def before_mailbox(path):
        if path == run / "mailbox":
            raise _IntakeOnly
        create_child(path)

    monkeypatch.setattr(studio_dot_assisted, "_new_child", before_mailbox)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "unused-original-ledger"))
    with pytest.raises(_IntakeOnly):
        studio_dot_assisted._run(run, source, "개발 자료 검토", 2, 120, None)
    project, = (run / "projects").iterdir()
    return project, studio.read_json(project / "meta.json")


def _source(tmp_path, suffix, *, rows=None, width=3):
    path = tmp_path / ("observations" + suffix)
    columns = ["item_id", "day", "units"] + [f"measurement_{i}" for i in range(width - 3)]
    if suffix == ".csv":
        path.write_bytes(b"item_id,day,units\n001,2026-01-01,2\n007,2026-01-02,3\n")
    else:
        book = Workbook(write_only=True)
        sheet = book.create_sheet("observed")
        sheet.append(columns)
        for i in range(rows if rows is not None else 2):
            sheet.append([f"{i:05}", "2026-01-01", i + 2] + [0.25] * (width - 3))
        book.create_sheet("ignored").append(["not part of the dataset"])
        book.save(path)
    return path


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("use_disk", [False, True], ids=["normal-csv", "planned-parquet"])
def test_studio_dot_intake_matches_web_with_stock_csv_or_parquet(tmp_path, monkeypatch, suffix, use_disk):
    source = _source(tmp_path, suffix)
    decisions = []

    def plan(rows, columns, *, size_bytes):
        decisions.append((rows, columns, size_bytes))
        return SimpleNamespace(use_disk=use_disk)

    monkeypatch.setattr(studio_desktop, "plan_resources", plan)
    project, meta = _staged_project(tmp_path, source, monkeypatch)
    browser = tmp_path / "browser"
    browser.mkdir()
    raw = source.read_bytes()
    normal = studio._ingest([UploadFile(BytesIO(raw), size=len(raw), filename=source.name)], browser)
    assert dict(normal, filename=source.name, id=project.name) == meta["profile"]
    assert all(rows == 2 and columns == 3 and size > 0 for rows, columns, size in decisions)
    assert len(decisions) == 2
    assert meta["message"] == "개발 자료 검토"
    assert (meta["provider"], meta["model"], meta["effort"]) == ("dot_assisted", "gpt-6.2-astra", "ultra")
    assert meta["search_only"] is True and meta["public_research"] is False and meta["max_tokens"] is None
    table = studio_desktop.input_name(meta["profile"])
    if use_disk:
        from pyarrow import parquet

        expected = parquet.read_table(browser / table)
        assert table == "input.parquet" and not (project / "input.csv").exists()
        assert parquet.read_table(project / table).equals(expected)
        expected_id = "001" if suffix == ".csv" else "00000"
        assert expected.column("item_id")[0].as_py() == expected_id
    else:
        assert table == "input.csv" and not (project / "input.parquet").exists()
        assert (project / table).read_bytes() == (browser / table).read_bytes()
    if suffix == ".xlsx":
        warning, = normal.get("warnings", [])
        assert "‘observed’" in warning and "ignored" not in warning
    assert not (project / "run").exists()


def test_hosted_workbook_same_shape_keeps_the_exact_prior_csv_bytes(tmp_path, monkeypatch):
    # Synthetic workbook with the pinned fixture's dimensions; no private or publisher bytes read.
    import hashlib

    free = 512_000_000
    monkeypatch.setattr("harness._resources.psutil.virtual_memory", lambda: SimpleNamespace(available=free))
    source = _source(tmp_path, ".xlsx", rows=13_611, width=17)
    project, meta = _staged_project(tmp_path, source, monkeypatch)
    profile = meta["profile"]
    assert profile["rows"] == 13_611 and len(profile["columns"]) == 17
    name = studio_desktop.input_name(profile)
    assert name == "input.csv"
    previous = tmp_path / "prior.csv"
    prior = studio_data.prepare_data(source, previous)
    assert prior == {k: v for k, v in profile.items() if k not in {"id", "filename"}}
    assert hashlib.sha256(previous.read_bytes()).digest() == hashlib.sha256((project / name).read_bytes()).digest()


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_oversize_input_never_reaches_parquet_spill(tmp_path, monkeypatch, suffix):
    source = _source(tmp_path, suffix)
    monkeypatch.setattr(studio_data, "_MAX_BYTES", 10)
    monkeypatch.setattr(studio_desktop, "plan_resources", lambda *_a, **_kw: pytest.fail("uncapped storage fallback"))
    with pytest.raises(ValueError, match="70MB"):
        _staged_project(tmp_path, source, monkeypatch)
    project, = (tmp_path / "hosted" / "projects").iterdir()
    assert list(project.iterdir()) == []


def test_above_stock_row_limit_imports_as_parquet_without_model_work(tmp_path, monkeypatch):
    from pyarrow import parquet

    from harness.model_lab.rows import MAX_ROWS

    free = 2_000_000_000  # Keep the row threshold, not low RAM, responsible for this decision.
    monkeypatch.setattr("harness._resources.psutil.virtual_memory", lambda: SimpleNamespace(available=free))
    source = tmp_path / "many-observations.csv"
    source.write_bytes(b"day,units\n" + b"2026-01-01,2\n" * (MAX_ROWS + 1))
    project, meta = _staged_project(tmp_path, source, monkeypatch)
    name = studio_desktop.input_name(meta["profile"])
    assert name == "input.parquet" and not (project / "input.csv").exists()
    assert meta["profile"]["rows"] == parquet.ParquetFile(project / name).metadata.num_rows == MAX_ROWS + 1
    assert meta["profile"]["columns"] == ["day", "units"]
    assert not (project / "run").exists()


def test_excel_expansion_limit_is_not_a_license_for_streaming_spill(tmp_path, monkeypatch):
    source = tmp_path / "compressed.xlsx"
    book = Workbook(write_only=True)
    sheet = book.create_sheet("source")
    sheet.append(["units", "record"])
    for i in range(300):
        sheet.append([i, "x" * 100])
    book.save(source)
    assert source.stat().st_size < 15_000  # The source fits but its normalized CSV does not.
    monkeypatch.setattr(studio_data, "_MAX_BYTES", 15_000)
    monkeypatch.setattr(studio_desktop, "plan_resources", lambda *_a, **_kw: pytest.fail("uncapped storage fallback"))
    with pytest.raises(ValueError, match="변환한 CSV"):
        _staged_project(tmp_path, source, monkeypatch)
    project, = (tmp_path / "hosted" / "projects").iterdir()
    assert list(project.iterdir()) == []
