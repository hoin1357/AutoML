"""Desktop-only endpoints, separation from the browser, and disk-backed project lifecycle."""
import csv
import json
import os
from types import SimpleNamespace

import duckdb
from fastapi.testclient import TestClient
import pytest

from harness import studio, studio_desktop, studio_large, studio_worker
from harness.studio_parquet import prepare_parquet

pytestmark = pytest.mark.local_contract
ORIGIN = "http://127.0.0.1:41951"


def _client(tmp_path):
    client = TestClient(studio.create_app(tmp_path / "projects", ORIGIN, "launch", root=tmp_path),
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
        assert client.post("/api/desktop/import", json={"ticket": "test", "indices": [0]}).status_code == 403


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


def test_large_project_local_training_report_and_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    data = _sample(tmp_path)
    monkeypatch.setattr(studio_desktop, "_choose", lambda mode: [str(data)])
    monkeypatch.setattr(studio_worker, "_transport", lambda *a: pytest.fail("Unexpected network request"))
    monkeypatch.setattr("harness.studio_large_model._gpu_memory", lambda: 0)

    def launch(folder, settings):
        assert settings["provider"] == "local" and "key" not in settings
        assert studio_worker.run(folder, settings) == 0
        return SimpleNamespace(pid=os.getpid(), poll=lambda: 0)

    monkeypatch.setattr(studio, "_launch", launch)
    with _client(tmp_path) as client:
        ticket = client.post("/api/desktop/pick", json={"mode": "files"}).json()["ticket"]
        opts = {"ticket": ticket, "indices": [0], "large": True}
        profile = client.post("/api/desktop/import", json=opts).json()
        assert profile["large"]
        draft = tmp_path / "projects" / ".drafts" / profile["id"]
        assert (draft / "input.parquet").is_file() and not (draft / "input.csv").exists()
        config = dict(mode="time", origin="week", features=["x"], target="revenue", task="regression")
        body = dict(draft=profile["id"], name="test", message="predict", consent=True,
                    max_seconds=900, max_tokens=20000)
        for bad in (dict(features=["revenue"]), dict(features=["x", "x"]), dict(origin="revenue"),
                    dict(features=["does_not_exist"]), dict(advice="no")):
            assert client.post("/api/projects", json={**body, "options": {**config, **bad}}).status_code == 400
        project = client.post("/api/projects", json={**body, "options": config}).json()
        assert project["status"] == "completed" and project["report"] and project["can_predict"]
        assert project["large_result"]["train_rows"] == 1600
        base = "/api/projects/" + project["id"]
        assert "revenue" in client.get(base + "/files/report").text
        assert client.get(base + "/files/template").content.decode("utf-8-sig").strip() == "x"
        prediction = client.post(base + "/predict", files={"file": ("new.csv", b"x\n1\n2\n")}).json()
        assert prediction["rows"] == 2
        assert len(client.get(base + "/files/" + prediction["id"]).text.splitlines()) == 3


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
