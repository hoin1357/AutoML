"""Check real native HTTP intake without starting any worker or prediction."""

import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

from fastapi import HTTPException
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from starlette.datastructures import UploadFile

from harness import studio, studio_desktop
from harness import studio_native_parquet as native
from test_studio_desktop import _client

pytestmark = pytest.mark.local_contract


def _table(path, *, numeric=False):
    table = pa.table({
        "code": [1, 2, 3] if numeric else ["001", "020", "000"],
        "date": ["2020-01-01", "2021-01-01", "2021-01-02"],
        "text": ["", "NULL", "쉼표,\n여러 줄"],
    })
    pq.write_table(table, path, row_group_size=2)
    return table


def _select(client, count=1, *, mode="inspect_parquet"):
    listing = client.post("/api/desktop/pick", json={"mode": mode})
    assert listing.is_success
    return {"ticket": listing.json()["ticket"], "indices": list(range(count))}


@pytest.fixture
def desktop_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    monkeypatch.setattr(studio, "_start_worker", lambda *a, **kw: pytest.fail("no worker may start"))
    source = tmp_path / "observed-source.parquet"
    _table(source)
    monkeypatch.setattr(studio_desktop, "_choose", lambda _: [str(source)])
    return source


def test_native_http_keeps_approved_parquet_as_exact_bytes_without_reading_any_values(
        tmp_path, monkeypatch, desktop_fixture):
    source = desktop_fixture
    expected = source.read_bytes()
    owner = tmp_path / "projects"
    with monkeypatch.context() as m:
        def forbidden(*args, **kwargs):
            pytest.fail("inspection must not decode pages, reserialize the table, or expand a CSV")

        m.setattr(studio_desktop, "_stage_table", forbidden)
        m.setattr(studio_desktop, "prepare_upload", forbidden)
        for method in ("read", "read_row_group", "iter_batches"):
            m.setattr(pq.ParquetFile, method, forbidden)
        m.setattr(pq, "read_table", forbidden)
        orig = Path.read_bytes

        def reject_full_read(path):
            if path.suffix.lower() == ".parquet":
                forbidden()
            return orig(path)

        m.setattr(Path, "read_bytes", reject_full_read)
        with _client(tmp_path) as client:
            opts = _select(client)
            assert client.post("/api/desktop/import", json={**opts, "ticket": "not-approved"}).status_code == 400
            assert client.post("/api/desktop/import", json={**opts, "path": "/unapproved.parquet"}).status_code == 422
            answer = client.post("/api/desktop/import", json=opts)
            assert answer.status_code == 200, answer.text
            p = answer.json()
            assert str(tmp_path) not in answer.text
            assert p["columns"] == ["code", "date", "text"] and p["rows"] == 3 and p["storage"] == "parquet"
            assert p["dates"] == p["ids"] == []
            assert p["local_parquet_inspection"]["status"] == "metadata_only"
            assert p["local_parquet_inspection"]["row_groups"] == 2
            assert p["local_parquet_inspection"]["source_bytes"] == len(expected)
            assert p["local_parquet_inspection"]["source_sha256"] == hashlib.sha256(expected).hexdigest()
            deny = client.post("/api/projects", json={"draft": p["id"], "name": "synthetic",
                               "message": "Never exercise a model", "consent": True})
            assert deny.status_code == 400 and "최종평가" in deny.text
            assert not (owner / p["id"]).exists()
    draft = owner / ".drafts" / p["id"]
    assert {entry.name for entry in draft.iterdir()} == {"profile.json", "input.parquet"}
    original = draft / "input.parquet"
    assert original.read_bytes() == expected == source.read_bytes()
    assert pq.ParquetFile(original).read().to_pydict() == {
        "code": ["001", "020", "000"], "date": ["2020-01-01", "2021-01-01", "2021-01-02"],
        "text": ["", "NULL", "쉼표,\n여러 줄"],
    }
    with _client(tmp_path) as client:
        assert client.post("/api/discard/" + p["id"]).is_success
    assert not draft.exists() and source.read_bytes() == expected


def test_small_typed_parquet_still_uses_existing_native_path(tmp_path, desktop_fixture):
    source = desktop_fixture
    _table(source, numeric=True)
    with _client(tmp_path) as client:
        result = client.post("/api/desktop/import", json=_select(client, mode="files"))
        assert result.is_success, result.text
        p = result.json()
        assert "local_parquet_inspection" not in p and p["rows"] == 3


def test_existing_browser_cap_and_zip_type_are_not_widened(tmp_path, desktop_fixture):
    oversized = UploadFile(io.BytesIO(b"unused"), size=70_000_001, filename="small.csv")
    with pytest.raises(HTTPException, match="70MB"):
        studio._ingest([oversized], tmp_path, native=True)
    zip_upload = UploadFile(io.BytesIO(b"unused"), size=6, filename="small.zip")
    with pytest.raises(HTTPException, match="CSV"):
        studio._ingest([zip_upload], tmp_path, native=True)
    assert [x.name for x in tmp_path.iterdir()] == [desktop_fixture.name]


def test_inspection_rejects_multiple_sources_before_open(tmp_path, monkeypatch, desktop_fixture):
    second = tmp_path / "another.csv"
    second.write_bytes(b"other\nnot-read\n")
    monkeypatch.setattr(studio_desktop, "_choose", lambda _: list(map(str, (desktop_fixture, second))))
    monkeypatch.setattr(studio_desktop, "selected_file_identity", lambda *a: pytest.fail("no file should be opened"))
    with _client(tmp_path) as client:
        result = client.post("/api/desktop/pick", json={"mode": "inspect_parquet"})
        assert result.status_code == 400 and "파일 하나" in result.text and "another" not in result.text
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_inspection_never_expands_zip_and_ordinary_zip_import_is_unchanged(tmp_path, monkeypatch, desktop_fixture):
    data = tmp_path / "synthetic.zip"
    with ZipFile(data, mode="w") as bundle:
        bundle.write(desktop_fixture, arcname="member.parquet")
    monkeypatch.setattr(studio_desktop, "_choose", lambda _: [str(data)])
    with _client(tmp_path) as client:
        with monkeypatch.context() as m:
            m.setattr(studio_desktop, "unpack_selected", lambda *a: pytest.fail("the archive must not expand"))
            preview = client.post("/api/desktop/pick", json={"mode": "inspect_parquet"})
            assert preview.status_code == 400 and "압축하지 않은" in preview.text
        ordinary = client.post("/api/desktop/import", json=_select(client, mode="files"))
        assert ordinary.status_code == 200, ordinary.text
        assert ordinary.json()["rows"] == 3 and "local_parquet_inspection" not in ordinary.json()
    assert data.is_file()


@pytest.mark.parametrize(("limit", "value", "message"), [
    ("_MAX_FILE", 20, "지원 범위"),
    ("_MAX_FOOTER", 8, "지원 범위"),
    ("_MAX_ROWS", 2, "지원 범위"),
    ("_MAX_GROUP_BYTES", 1, "지원 범위"),
    ("_MAX_CHUNKS", 1, "지원 범위"),
    ("_MIN_RAM", 2**62, "메모리"),
    ("_MIN_DISK", 2**62, "디스크"),
    ("_MAX_SECONDS", 0, "시간"),
])
def test_native_large_limits_fail_before_any_draft_or_worker(tmp_path, monkeypatch, desktop_fixture, limit, value, message):
    expected = desktop_fixture.read_bytes()
    monkeypatch.setattr(native, limit, value)
    with _client(tmp_path) as client:
        result = client.post("/api/desktop/import", json=_select(client))
        assert result.status_code == 400 and message in result.text and str(tmp_path) not in result.text
    assert desktop_fixture.read_bytes() == expected
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_native_large_typed_or_external_column_reference_is_not_read(tmp_path, monkeypatch, desktop_fixture):
    source = desktop_fixture
    _table(source, numeric=True)
    with _client(tmp_path) as client:
        typed = client.post("/api/desktop/import", json=_select(client))
        assert typed.status_code == 400 and "지원 범위" in typed.text
        meta = pq.read_metadata(source)
        schema = pq.read_schema(source)
        meta.set_file_path("not-approved.parquet")
        pq.write_metadata(schema, source, metadata_collector=[meta])
        external = client.post("/api/desktop/import", json=_select(client))
        assert external.status_code == 400 and "지원 범위" in external.text
        assert "not-approved" not in external.text
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_native_path_identity_replacement_is_rejected_even_with_same_size_and_mtime(
        tmp_path, monkeypatch, desktop_fixture):
    source = desktop_fixture
    with _client(tmp_path) as client:
        opts = _select(client)
        old = source.stat()
        outgoing = source.with_name("original.parquet")
        source.rename(outgoing)
        source.write_bytes(outgoing.read_bytes())
        os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert source.stat().st_size == old.st_size and source.stat().st_mtime_ns == old.st_mtime_ns
        assert source.stat().st_ino != old.st_ino
        monkeypatch.setattr(native, "open_approved", lambda *a, **kw: pytest.fail("do not open the swapped file"))
        result = client.post("/api/desktop/import", json=opts)
        assert result.status_code == 400 and "바뀌었거나" in result.text
    assert outgoing.read_bytes() == source.read_bytes() and not list((tmp_path / "projects" / ".drafts").iterdir())


def test_native_interrupted_copy_never_publishes_partial_file(tmp_path, monkeypatch, desktop_fixture):
    source = native.ApprovedParquet(desktop_fixture, native.selected_file_identity(desktop_fixture))
    folder = tmp_path / "draft"
    folder.mkdir()
    monkeypatch.setattr(native, "_COPY_BYTES", 16)
    with native.inspection() as deadline, native.open_approved(source, deadline) as (handle, size):
        meta = native.inspect_metadata(source, handle, size, deadline)
        checks = iter([True, True, False])

        def check(_deadline):
            if not next(checks):
                raise ValueError("test interruption")

        monkeypatch.setattr(native, "_check_resources", check)
        with pytest.raises(ValueError, match="test interruption"):
            native.copy_for_inspection(source, handle, size, meta, folder, deadline)
    assert not list(folder.iterdir()) and desktop_fixture.stat().st_size == size


def test_native_second_inspection_does_not_open_approved_source_in_parallel(tmp_path, monkeypatch, desktop_fixture):
    monkeypatch.setattr(native, "open_approved", lambda *a, **kw: pytest.fail("another inspection owns the gate"))
    with _client(tmp_path) as client, native.inspection():
        result = client.post("/api/desktop/import", json=_select(client))
        assert result.status_code == 400 and "확인 중" in result.text
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_native_symlink_after_approval_is_rejected_before_open(tmp_path, monkeypatch, desktop_fixture):
    source = desktop_fixture
    with _client(tmp_path) as client:
        opts = _select(client)
        keep = tmp_path / "replacement-target.parquet"
        source.rename(keep)
        try:
            source.symlink_to(keep)
        except OSError:
            pytest.skip("symlink creation not available")
        monkeypatch.setattr(native, "open_approved", lambda *a, **kw: pytest.fail("do not open the symlink"))
        result = client.post("/api/desktop/import", json=opts)
        assert result.status_code == 400 and "replacement-target" not in result.text
    assert keep.is_file() and not list((tmp_path / "projects" / ".drafts").iterdir())


def test_windows_identity_keeps_creation_and_real_change_separate(monkeypatch):
    from types import SimpleNamespace

    from harness import studio_win_file_identity as win

    basic = SimpleNamespace(creation=100, write=200, change=250, attributes=0)
    size = SimpleNamespace(size=80, directory=False, delete_pending=False)
    ident = SimpleNamespace(volume=4, id=(123 << 64 | 42).to_bytes(16, "little"))
    monkeypatch.setattr(win, "_kernel", lambda: SimpleNamespace(GetFileType=lambda _: 1))
    monkeypatch.setattr(win, "_information", lambda handle, key, result: {0: basic, 1: size, 18: ident}[key])
    expected = win._identity(1)
    assert expected == (4, 123 << 64 | 42, 80, 200, 100, 250)
    basic.change = 251
    assert win._identity(1) == expected[:-1] + (251,)
    assert win._identity(1) != expected
    for volume, index, change, reparse in [(0, 42, 251, 0), (4, 0, 251, 0), (4, 42, 0, 0), (4, 42, 251, 1024)]:
        ident.volume = volume
        ident.id = index.to_bytes(16, "little")
        basic.change, basic.attributes = change, reparse
        with pytest.raises(OSError, match="identity is unavailable"):
            win._identity(1)


@pytest.mark.skipif(os.name != "nt", reason="requires real Windows handle metadata")
def test_windows_native_picker_and_open_file_share_exact_ntfs_identity(tmp_path, desktop_fixture):
    from harness import studio_win_file_identity as win

    source = desktop_fixture
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    path_identity = win.path_identity(source)
    assert len(path_identity) == 6
    with win.open_read(source) as file:
        assert win.stream_identity(file) == path_identity == win.path_identity(source)
        assert file.read(4) == b"PAR1"
    with _client(tmp_path) as client:
        response = client.post("/api/desktop/import", json=_select(client))
    assert response.status_code == 200, response.text
    assert response.json()["local_parquet_inspection"]["source_sha256"] == expected
    draft_dir = tmp_path / "projects" / ".drafts" / response.json()["id"]
    assert hashlib.sha256((draft_dir / "input.parquet").read_bytes()).hexdigest() == expected


@pytest.mark.skipif(os.name != "nt", reason="requires real Windows ChangeTime")
def test_windows_modified_same_file_with_original_size_and_write_time_is_rejected(
        tmp_path, monkeypatch, desktop_fixture):
    from time import sleep

    from harness import studio_win_file_identity as win

    source = desktop_fixture
    before = win.path_identity(source)
    original_times = (source.stat().st_atime_ns, source.stat().st_mtime_ns)
    with _client(tmp_path) as client:
        selected = _select(client)
        sleep(.1)
        with source.open("r+b") as output:
            output.seek(5)
            old = output.read(1)
            output.seek(5)
            output.write(bytes([old[0] ^ 1]))
        os.utime(source, ns=original_times)
        after = win.path_identity(source)
        assert after[:5] == before[:5] and after[-1] != before[-1]
        monkeypatch.setattr(native, "open_approved", lambda *a: pytest.fail("modified source cannot enter the inspection"))
        rejected = client.post("/api/desktop/import", json=selected)
        assert rejected.status_code == 400 and "다시 선택" in rejected.text
    assert list((tmp_path / "projects" / ".drafts").iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="requires Windows picker metadata hook")
def test_windows_failed_identity_lookup_rejects_and_keeps_original(tmp_path, monkeypatch, desktop_fixture):
    from harness import studio_win_file_identity as win

    source = desktop_fixture
    expected = source.read_bytes()
    with _client(tmp_path) as client:
        selected = _select(client)

        def unavailable(*args, **kwargs):
            raise OSError("mocked query failure")

        monkeypatch.setattr(win, "path_identity", unavailable)
        monkeypatch.setattr(native, "open_approved", lambda *a: pytest.fail("absent identity may not be ignored"))
        rejected = client.post("/api/desktop/import", json=selected)
        assert rejected.status_code == 400 and "다시 선택" in rejected.text
    assert not list((tmp_path / "projects" / ".drafts").iterdir())
    assert source.read_bytes() == expected


def test_explicit_dialog_cannot_be_replaced_by_an_http_path(tmp_path, monkeypatch, desktop_fixture):
    modes = []

    def cancelled(mode):
        modes.append(mode)
        return []

    monkeypatch.setattr(studio_desktop, "_choose", cancelled)
    with _client(tmp_path) as client:
        cancel = client.post("/api/desktop/pick", json={"mode": "inspect_parquet", "path": str(desktop_fixture)})
        assert cancel.status_code == 200 and cancel.json() == {"ticket": "", "entries": []}
        assert modes == ["inspect_parquet"]
        assert client.post("/api/desktop/import", json={"ticket":"guessed","indices":[0]}).status_code == 400
        assert client.post("/api/desktop/import", json={
            "ticket":"guessed","indices":[0],"path":str(desktop_fixture)
        }).status_code == 422
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_preview_capability_works_once_and_cannot_be_used_for_prediction_or_folder(
        tmp_path, monkeypatch, desktop_fixture):
    ident = "a"*32
    with _client(tmp_path) as client:
        saved = tmp_path / "projects" / ident
        saved.mkdir()
        monkeypatch.setattr(studio, "_details", lambda *a: {"can_predict": True})
        approved = _select(client)
        response = client.post("/api/projects/"+ident+"/desktop-predict", json=approved)
        assert response.status_code == 400 and "예측에 사용할 수 없어요" in response.text
        for mode in ("folder","drop","inspect_parquet"):
            response = client.post("/api/desktop/pick", json={"mode":mode,"ticket":approved["ticket"]})
            assert response.status_code == 400
        browser = client.post("/api/upload", json=approved)
        assert browser.status_code == 400
        preview = client.post("/api/desktop/import", json=approved)
        assert preview.status_code == 200 and preview.json()["local_parquet_inspection"]["status"] == "metadata_only"
        assert client.post("/api/desktop/import", json=approved).status_code == 400
    assert not list(saved.iterdir())


def test_preview_rejects_expiry_and_wrong_index_before_any_open(tmp_path, monkeypatch, desktop_fixture):
    now = [0]
    monkeypatch.setattr(studio_desktop, "monotonic", lambda: now[0])
    monkeypatch.setattr(native, "open_approved", lambda *a: pytest.fail("invalid approval cannot open a source"))
    with _client(tmp_path) as client:
        approved = _select(client)
        now[0] = 300
        expired = client.post("/api/desktop/import", json=approved)
        assert expired.status_code == 400 and "만료" in expired.text
        approved = _select(client)
        malformed = client.post("/api/desktop/import", json={**approved,"indices":[0,1]})
        assert malformed.status_code == 400
        assert client.post("/api/desktop/import", json=approved).status_code == 400
    assert not list((tmp_path / "projects" / ".drafts").iterdir())


def test_ordinary_large_typed_and_mixed_table_intake_do_not_enter_preview(tmp_path, monkeypatch, desktop_fixture):
    import numpy as np

    typed = tmp_path / "typed.parquet"
    count = 500_001
    pq.write_table(pa.table({"code": np.arange(count,dtype=np.int32), "value": np.arange(count,dtype=np.int32)%17}),
                   typed, row_group_size=16_384)
    extra = tmp_path / "secondary.csv"
    extra.write_text("x\n3\n4\n", encoding="utf-8")
    monkeypatch.setattr(studio_desktop, "inspect_selected", lambda *a: pytest.fail("ordinary picker is not a preview"))
    with _client(tmp_path) as client:
        monkeypatch.setattr(studio_desktop, "_choose", lambda _: [str(typed)])
        approved = _select(client, mode="files")
        assert client.post("/api/desktop/import", json={**approved, "inspect_parquet": True}).status_code == 422
        result = client.post("/api/desktop/import?inspect_parquet=true", json=approved)
        assert result.status_code == 200, result.text
        assert (result.json()["rows"],result.json()["columns"],result.json()["storage"]) == (count,["code","value"],"parquet")
        assert "local_parquet_inspection" not in result.json()
        monkeypatch.setattr(studio_desktop, "_choose", lambda _: [str(typed),str(extra)])
        mult = client.post("/api/desktop/import", json=_select(client,2,mode="files"))
        assert mult.status_code == 200, mult.text
        assert [p["rows"] for p in mult.json()["tables"]] == [count,2]
        assert "local_parquet_inspection" not in mult.json()


def test_explicit_approval_inspects_a_real_over_70mb_file_with_no_decoder_or_worker(
        tmp_path, monkeypatch, desktop_fixture):
    source = desktop_fixture
    table = pa.table({"text": pa.array(["abcde" * 200_000]*16)})
    with pq.ParquetWriter(source, table.schema, compression="NONE", use_dictionary=False,
                          write_statistics=False) as out:
        for _ in range(5):
            out.write_table(table,row_group_size=4)
    del table
    assert source.stat().st_size > 70_000_000
    with source.open("rb") as data:
        original = hashlib.file_digest(data,"sha256").hexdigest()

    def no_decode(*args,**kwargs):
        pytest.fail("explicit inspection cannot use data rows")

    for method in ("read", "read_row_group", "iter_batches"):
        monkeypatch.setattr(pq.ParquetFile, method, no_decode)
    monkeypatch.setattr(pq,"read_table",no_decode)
    monkeypatch.setattr(studio_desktop,"prepare_upload",no_decode)
    with _client(tmp_path) as client:
        preview = client.post("/api/desktop/import", json=_select(client))
        assert preview.status_code == 200, preview.text
        info = preview.json()
        assert info["rows"] == 80 and info["columns"] == ["text"]
        assert info["local_parquet_inspection"]["source_sha256"] == original
        assert info["local_parquet_inspection"]["source_bytes"] == source.stat().st_size
        denied = client.post("/api/projects", json={"draft":info["id"],"name":"metadata only",
                             "message":"Never run","consent":True})
        assert denied.status_code == 400 and "최종평가" in denied.text
        draft=tmp_path/"projects"/".drafts"/info["id"]
        with (draft/"input.parquet").open("rb") as copied:
            assert hashlib.file_digest(copied,"sha256").hexdigest() == original
        assert not (tmp_path/"projects"/info["id"]).exists()
        assert client.post("/api/discard/"+info["id"]).is_success and not draft.exists()
    with source.open("rb") as data:
        assert hashlib.file_digest(data,"sha256").hexdigest() == original
