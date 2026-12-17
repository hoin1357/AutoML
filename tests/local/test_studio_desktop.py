"""Desktop-only endpoints, separation from the browser, and disk-backed project lifecycle."""
import csv
import gzip
import io
import json
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import duckdb
from fastapi.testclient import TestClient
import pytest

from harness import studio, studio_desktop, studio_large, studio_worker
from harness.studio_parquet import prepare_parquet

pytestmark = pytest.mark.local_contract
ORIGIN = "http://127.0.0.1:41951"


def _client(tmp_path, **events):
    pipe = b"".join((json.dumps({"id": key, "paths": list(map(str, paths))}, ensure_ascii=False) + "\n").encode()
                    for key, paths in events.items())
    drops = studio_desktop.NativeDrops(io.BytesIO(pipe)) if pipe else None
    client = TestClient(studio.create_app(tmp_path / "projects", ORIGIN, "launch", root=tmp_path, drops=drops),
                        base_url=ORIGIN, headers={"X-Studio": "1"})
    assert client.post("/api/session", headers={"X-Launch": "launch"}).is_success
    return client


def _sample(tmp_path):
    folder = tmp_path / "주문"
    folder.mkdir()
    data = folder / "sales.csv"
    with data.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "week", "x", "revenue"])
        for n in range(2000):
            writer.writerow([n, n % 9, n // 100, n % 100, 5 * (n % 100)])
    (folder / "secret.txt").write_text("private", encoding="utf-8")
    return data


def test_native_picker_disabled_in_browser(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOML_DESKTOP", raising=False)
    with _client(tmp_path) as client:
        assert not client.get("/api/desktop").json()["enabled"]
        assert client.post("/api/desktop/pick", json={"mode": "files"}).status_code == 403
        assert client.post("/api/desktop/pick", json={"mode": "drop", "drop_id": "a"}).status_code == 403
        assert client.post("/api/desktop/import", json={"ticket": "test", "indices": [0]}).status_code == 403
        url = "/api/projects/" + "0" * 32 + "/desktop-predict"
        assert client.post(url, json={"ticket": "test", "indices": [0]}).status_code == 403


def test_native_drop_only_accepts_pipe_paths_once_and_appends_to_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: pytest.fail("Unexpected native dialog"))
    data = _sample(tmp_path)
    first, last = tmp_path / "첫 파일.csv", tmp_path / "추가.csv"
    for path in (first, last):
        path.write_bytes(data.read_bytes())
    endpoint = "/api/desktop/pick"
    with _client(tmp_path, start=[first, data.parent, data], add=[first, last]) as client:
        drop = {"mode": "drop", "drop_id": "start"}
        listing = client.post(endpoint, json=drop).json()
        assert str(tmp_path) not in str(listing)
        assert [(e["folder"], e["name"]) for e in listing["entries"]] == [("", first.name), ("주문", data.name)]
        assert client.post(endpoint, json={**drop, "paths": [str(last)]}).status_code == 400
        result = client.post(endpoint, json={"mode": "drop", "drop_id": "add", "ticket": listing["ticket"]}).json()
        assert result["entries"][:2] == listing["entries"]
        assert [e["name"] for e in result["entries"][2:]] == [last.name]
        monkeypatch.setattr("harness.studio_data._MAX_BYTES", data.stat().st_size)
        choice = {"ticket": result["ticket"], "indices": [2, 1]}
        profile = client.post("/api/desktop/import", json=choice).json()
        assert profile["files"] == [last.name, data.name] and profile["rows"] == 4000
        assert [t["rows"] for t in profile["tables"]] == [2000, 2000]
        draft = tmp_path / "projects" / ".drafts" / profile["id"]
        selected = [draft / "sources" / studio_desktop.source_name(i, t) for i, t in enumerate(profile["tables"])]
        assert studio_desktop.prepare_selected(selected, tmp_path)["storage"] == "parquet"


def test_native_progress_weights_files_and_waits_for_draft(tmp_path, monkeypatch):
    from harness.studio_progress import current_upload

    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", 1)
    first = _sample(tmp_path)
    second = tmp_path / "second.csv"
    second.write_bytes(first.read_bytes() * 3)
    start = studio_desktop.prepare_selected
    save = studio._save
    observed = []

    def prepare(*args, **kwargs):
        observed.append(current_upload.get().read())
        return start(*args, **kwargs)

    def write(path, value):
        observed.append(current_upload.get().read())
        return save(path, value)

    monkeypatch.setattr(studio_desktop, "prepare_selected", prepare)
    monkeypatch.setattr(studio, "_save", write)
    with _client(tmp_path, files=[first, second]) as client:
        ticket = client.post("/api/desktop/pick", json={"mode": "drop", "drop_id": "files"}).json()["ticket"]
        key = "a" * 32
        result = client.post("/api/desktop/import?progress=" + key, json={"ticket": ticket, "indices": [0, 1]})
        assert result.is_success and all(t["storage"] == "parquet" for t in result.json()["tables"])
        assert observed == [0, 25, 99]
        assert client.get("/api/progress/" + key).json() == {"percent": 100}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows standard input pipe")
def test_native_pipe_allows_delayed_numpy_import(tmp_path):
    # Keep the writer open like the desktop host. A blocking stdin reader used to deadlock
    # the first import of NumPy after a drop on Windows.
    code = """
import sys
from harness.studio_desktop import NativeDrops, drop_messages
drops = NativeDrops(drop_messages(sys.stdin.buffer))
assert drops.take('first') == [sys.argv[1]]
import numpy
assert drops.take('second') == [sys.argv[1]]
"""
    path = str(tmp_path / "한글 자료.csv")
    with subprocess.Popen([sys.executable, "-X", "utf8", "-c", code, path], stdin=subprocess.PIPE) as child:
        try:
            for key in ("first", "second"):
                child.stdin.write((json.dumps({"id": key, "paths": [path]}, ensure_ascii=False) + "\n").encode())
            child.stdin.flush()
            assert child.wait(timeout=20) == 0
        finally:
            if child.poll() is None:
                child.kill()


def test_native_ticket_checks_paths_and_rejects_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    data = _sample(tmp_path)
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: [str(data.parent)])
    with _client(tmp_path) as client:
        selection = client.post("/api/desktop/pick", json={"mode": "folder"}).json()
        assert [e["name"] for e in selection["entries"]] == ["sales.csv"]
        assert str(tmp_path) not in str(selection)
        opts = {"ticket": selection["ticket"], "indices": [0]}
        for bad in ({"ticket": "wrong"}, {"indices": [-1]}, {"indices": [0, 0]}, {"indices": [1]}):
            assert client.post("/api/desktop/import", json={**opts, **bad}).status_code == 400
        small = client.post("/api/desktop/import", json=opts).json()
        assert small["rows"] == 2000 and not small.get("large")
        assert client.post("/api/discard/" + small["id"]).is_success
        data.write_bytes(b"changed")
        assert client.post("/api/desktop/import", json=opts).status_code == 400


def test_native_multiple_folders_deduplicate_and_keep_parent_names_private(tmp_path, monkeypatch):
    first = tmp_path / "private-a" / "주문"
    second = tmp_path / "private-b" / "주문"
    child = first / "상반기"
    for folder in (child, second):
        folder.mkdir(parents=True)
        (folder / "sales.csv").write_text("id,value\n1,2\n", encoding="utf8")
        (folder / "~$sales.xlsx").touch()
    selected = [child, first, first, second]
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: [str(p) for p in selected])
    picker = studio_desktop.Picker()
    result = picker.pick("folder")
    assert [(e["folder"], e["name"]) for e in result["entries"]] == [
        ("주문/상반기", "sales.csv"), ("주문 (2)", "sales.csv")]
    assert "private-" not in str(result)
    choice = studio_desktop.Selection(ticket=result["ticket"], indices=[1, 0])
    assert picker.resolve(choice) == [second / "sales.csv", child / "sales.csv"]
    selected.clear()
    assert picker.pick("folder") == {"ticket": "", "entries": []}
    with pytest.raises(studio_desktop.HTTPException, match="목록"):
        picker.resolve(choice)


def test_native_add_folder_keeps_indices_and_original_file_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    first = _sample(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    second = _sample(other)
    choices = iter([[str(first.parent)], [], [str(first.parent), str(second.parent)]])
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: next(choices))
    with _client(tmp_path) as client:
        endpoint = "/api/desktop/pick"
        start = client.post(endpoint, json={"mode": "folder"}).json()
        add = {"mode": "folder", "ticket": start["ticket"]}
        assert client.post(endpoint, json=add).json() == start  # Cancel
        first.write_bytes(b"changed")
        result = client.post(endpoint, json=add).json()
        assert result["entries"][0] == start["entries"][0]
        assert [e["folder"] for e in result["entries"]] == ["주문", "주문 (2)"]
        assert client.post(endpoint, json=add).status_code == 400  # Stale ticket
        body = {"ticket": result["ticket"], "indices": [0]}
        assert client.post("/api/desktop/import", json=body).status_code == 400
        body["indices"] = [1]
        assert client.post("/api/desktop/import", json=body).json()["rows"] == 2000


def test_native_zip_lists_tables_and_extracts_only_selected_files(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    data = tmp_path / "주문.zip"
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("1월/sales.csv.gz", gzip.compress(b"id,y\n001,2\n"))
        z.writestr("2월/sales.csv", b"id,y\n002,4\n")
        z.writestr("unused/test.csv", b"not a table")
        for name in ("../other.csv", "/private.csv", "C:\\secret.csv", ".hidden/a.csv", "nested.zip", "note.txt"):
            z.writestr(name, b"ignored")
        link = ZipInfo("symlink.csv")
        link.external_attr = 0o120777 << 16
        z.writestr(link, b"secret")
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: [str(data)])
    opened = []
    original = ZipFile.open

    def track(self, info, *args, **kwargs):
        opened.append(info.filename)
        return original(self, info, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", track)
    with _client(tmp_path) as client:
        picked = client.post("/api/desktop/pick", json={"mode": "files"}).json()
        assert not opened and str(tmp_path) not in str(picked)
        assert [(f["folder"], f["name"]) for f in picked["entries"]] == [
            ("주문.zip/1월", "sales.csv.gz"), ("주문.zip/2월", "sales.csv"), ("주문.zip/unused", "test.csv")]
        assert picked["entries"][1]["size"] == len(b"id,y\n002,4\n")
        monkeypatch.setattr("harness.studio_data._MAX_BYTES", 8)
        body = {"ticket": picked["ticket"], "indices": [1, 0]}
        key = "d" * 32
        info = client.post("/api/desktop/import?progress=" + key, json=body).json()
        assert client.get("/api/progress/" + key).json() == {"percent": 100}
        assert opened == ["2월/sales.csv", "1월/sales.csv.gz"]
        assert info["files"] == ["sales.csv", "sales.csv.gz"] and info["rows"] == 2
        draft = tmp_path / "projects" / ".drafts" / info["id"]
        assert {p.name for p in draft.iterdir()} == {"profile.json", "sources"}
        assert [table["storage"] for table in info["tables"]] == ["parquet", "parquet"]
        with duckdb.connect() as db:
            assert [db.execute("select id from read_parquet(?)", [str(draft / f"sources/{i}.parquet")]).fetchone()
                    for i in range(2)] == [("002",), ("001",)]
        data.write_bytes(b"changed")
        assert client.post("/api/desktop/import", json=body).status_code == 400


def test_native_bad_zip_fails_privately_and_preserves_ticket(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    data = _sample(tmp_path)
    bad = tmp_path / "private"
    bad.mkdir()
    (bad / "secret.zip").write_bytes(b"invalid")
    choices = iter([[str(data)], [str(bad)]])
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: next(choices))
    with _client(tmp_path) as client:
        picked = client.post("/api/desktop/pick", json={"mode": "files"}).json()
        ticket = picked["ticket"]
        response = client.post("/api/desktop/pick", json={"mode": "folder", "ticket": ticket})
        assert response.status_code == 400 and "ZIP" in response.text and "secret" not in response.text
        assert client.post("/api/desktop/import", json={"ticket": ticket, "indices": [0]}).json()["rows"] == 2000


def test_tsv_and_gzip_switch_to_disk_after_expansion(tmp_path, monkeypatch):
    first, second = tmp_path / "매출.TSV", tmp_path / "매출.CSV.GZ"
    first.write_text('id\titem\n001\t"과일, 빵\t우유"\n', encoding="utf-8-sig")
    second.write_bytes(gzip.compress(b"id,item\n" + b"002,tea\n" * 100))
    monkeypatch.setattr("harness.studio_data._MAX_BYTES", first.stat().st_size + second.stat().st_size)
    profile = studio_desktop.prepare_selected([first, second], tmp_path)
    assert profile["storage"] == "parquet" and profile["rows"] == 101
    dest = tmp_path / "input.parquet"
    with duckdb.connect() as db:
        assert db.execute("SELECT * FROM read_parquet(?) LIMIT 2", [str(dest)]).fetchall() == [
            ("001", "과일, 빵\t우유"), ("002", "tea")]
    assert set(tmp_path.iterdir()) == {first, second, dest}


@pytest.mark.parametrize("suffix,content", [("csv.gz", b"broken"), ("tsv", b'a\tb\n1\t"broken')])
def test_bad_compressed_or_tabular_input_leaves_no_partial_data(tmp_path, suffix, content):
    source = tmp_path / ("private." + suffix)
    source.write_bytes(content)
    with pytest.raises(ValueError, match=suffix.upper()) as error:
        studio_desktop.prepare_selected([source], tmp_path)
    assert "private" not in str(error.value) and "broken" not in str(error.value)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("mode,key", [("time", "week"), ("group", "group"), ("static", None)])
def test_large_partition_preserves_every_row_and_boundaries(tmp_path, mode, key):
    data = _sample(tmp_path)
    src, train, holdout = (tmp_path / (name + ".parquet") for name in ["all", "dev", "holdout"])
    profile = prepare_parquet([data], src)
    cfg = studio_large.large_config(profile, dict(mode=mode, target="revenue", features=["id", "group", "week"],
                                                   task="regression", origin="week", group="group"))
    split = studio_large._split(src, train, holdout, cfg)
    assert split["train_rows"] + split["holdout_rows"] == 2000
    with duckdb.connect() as db:
        def field(path, name, where=""):
            return {int(row[0]) for row in db.execute(f'SELECT "{name}" FROM read_parquet(?) {where}',
                                                       [str(path)]).fetchall()}
        assert field(train, "id").isdisjoint(field(holdout, "id"))
        if key:
            fit = field(train, key, "WHERE NOT __studio_valid")
            valid = field(train, key, "WHERE __studio_valid")
            final = field(holdout, key)
            assert fit.isdisjoint(valid) and final.isdisjoint(fit | valid)
            if mode == "time":
                assert max(fit) < min(valid) and max(valid) < min(final)


def test_legacy_local_project_preserves_report_and_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    data = _sample(tmp_path)
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: [str(data)])
    monkeypatch.setattr(studio_worker, "_transport", lambda *a: pytest.fail("Unexpected network request"))
    monkeypatch.setattr("harness.studio_large_model._gpu_memory", lambda: 0)

    low, high, invalid = tmp_path / "low.tsv", tmp_path / "high.csv.gz", tmp_path / "invalid.csv"
    low.write_bytes(b"x\n1\n")
    high.write_bytes(gzip.compress(b"x\n95\n"))
    invalid.write_bytes(b"x\n1\nbad-number\n")
    with _client(tmp_path, new=[high, low, invalid]) as client:
        ticket = client.post("/api/desktop/pick", json={"mode": "files"}).json()["ticket"]
        monkeypatch.setattr("harness.studio_data._MAX_BYTES", 100)
        opts = {"ticket": ticket, "indices": [0]}
        profile = client.post("/api/desktop/import", json=opts).json()
        assert profile["storage"] == "parquet" and "large" not in profile
        draft = tmp_path / "projects" / ".drafts" / profile["id"]
        assert (draft / "input.parquet").is_file() and not (draft / "input.csv").exists()
        config = dict(mode="time", origin="week", features=["x"], target="revenue", task="regression")
        body = dict(draft=profile["id"], name="test", message="predict", consent=True,
                    max_seconds=900, max_tokens=20000)
        # New projects may not bypass consultation via the obsolete local training settings.
        assert client.post("/api/projects", json={**body, "options": config}).status_code == 400
        folder = tmp_path / "projects" / profile["id"]
        folder.mkdir()
        (draft / "input.parquet").rename(folder / "input.parquet")
        profile.pop("storage")
        profile["large"] = True
        meta = dict(**body, id=profile["id"], profile=profile, large=True, filename=profile["filename"],
                    config=studio_large.large_config(profile, config), created=1)
        studio._save(folder / "meta.json", meta)
        session = studio_worker._Session(folder, meta, None, dict(status="running", tokens=0, messages=[]))
        studio_large.run_large(session)
        session.publish(status="completed")
        project = client.get("/api/projects/" + profile["id"]).json()
        assert project["status"] == "completed" and project["report"] and project["can_predict"]
        assert project["large_result"]["train_rows"] == 1600
        base = "/api/projects/" + project["id"]
        assert "revenue" in client.get(base + "/files/report").text
        assert client.get(base + "/files/template").content.decode("utf-8-sig").strip() == "x"
        upload = {"file": ("new.csv", b"x\n1\n95\n")}
        prediction = client.post(base + "/predict", files=upload).json()
        assert prediction["rows"] == 2
        expected = client.get(base + "/files/" + prediction["id"]).content
        assert len(set(expected.splitlines())) == 3
        endpoint = base + "/desktop-predict"
        assert client.post(endpoint, json=opts).status_code == 400  # Wrong columns
        listing = client.post("/api/desktop/pick", json={"mode": "drop", "drop_id": "new"}).json()
        choice = {"ticket": listing["ticket"], "indices": [1, 0]}
        monkeypatch.setattr("harness.studio_data._MAX_BYTES", 4)
        assert client.post(endpoint, json={**choice, "indices": [2]}).status_code == 400
        saved = tmp_path / "projects" / project["id"] / "predictions"
        assert list(saved.iterdir()) == [saved / (prediction["id"] + ".csv")]
        for response in (client.post(endpoint, json=choice), client.post(base + "/predict", files=upload)):
            result = response.json()
            assert result["rows"] == 2
            assert client.get(base + "/files/" + result["id"]).content == expected


def test_advisor_only_receives_development_aggregates(tmp_path):
    src, train, holdout = (tmp_path / (name + ".parquet") for name in ["all", "dev", "holdout"])
    data = tmp_path / "sales.csv"
    data.write_text("date,store,y\n" + "".join(
        f"{i},private-{i},{10 if i < 8 else 9999}\n" for i in range(10)), encoding="utf8")
    profile = prepare_parquet([data], src)
    cfg = studio_large.large_config(profile, dict(mode="time", target="y", origin="date",
                                                  features=["store"], task="regression", advice=True))
    studio_large._split(src, train, holdout, cfg)

    def respond(context):
        text = context.messages[1][1]
        assert "private-" not in text and "9999" not in text
        assert json.loads(text)["training_mean"] == 10
        assert json.loads(text)["training_rows"] == 8
        return SimpleNamespace(status="completed", output='{"advice":"checked"}')

    session = SimpleNamespace(meta={"message": "predict sales"}, send=respond)
    assert studio_large._advice(session, cfg, train) == "checked"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Store runtime discovery")
def test_browser_and_desktop_prefer_bundled_codex_but_respect_explicit_cli(tmp_path, monkeypatch):
    from harness import studio_desktop as runtime
    monkeypatch.delenv("AUTOML_DESKTOP", raising=False)
    monkeypatch.delenv("AUTOML_PROVIDER", raising=False)
    monkeypatch.delenv("CODEX_APP_RUNTIME_CLI_PATH", raising=False)
    cli = tmp_path / "app" / "resources" / "codex.exe"
    cli.parent.mkdir(parents=True)
    cli.touch()
    monkeypatch.setattr(runtime, "_command", lambda _: str(tmp_path))
    monkeypatch.setattr(runtime.shutil, "which", lambda path: path)
    runtime.configure_desktop()
    assert runtime.os.environ["CODEX_APP_RUNTIME_CLI_PATH"] == str(cli)
    assert "AUTOML_PROVIDER" not in runtime.os.environ
    monkeypatch.setenv("CODEX_APP_RUNTIME_CLI_PATH", "explicit-cli")
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    runtime.configure_desktop()
    assert runtime.os.environ["CODEX_APP_RUNTIME_CLI_PATH"] == "explicit-cli"
    assert runtime.os.environ["AUTOML_PROVIDER"] == "codex-cli"
