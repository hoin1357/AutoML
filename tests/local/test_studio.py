"""Local browser API contracts. No live model, OS credentials or spawned processes."""

import csv
import json
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from harness import studio, studio_connection, studio_worker
from test_step5_run_pipeline import _write_dataset, design_context
from test_studio_worker import _research_service


pytestmark = pytest.mark.local_contract
ORIGIN = "http://127.0.0.1:41911"
TEST_KEY = "private-test-credential"


@pytest.fixture
def browser(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(studio_connection, "verify_openai", lambda *args, **kw: {"status": "VERIFIED_MODEL_ACCESS"})
    app = studio.create_app(tmp_path / "projects", ORIGIN, "launch-code", root=tmp_path)
    with TestClient(app, base_url=ORIGIN) as client:
        yield client


def _unlock(client):
    client.headers.update({"X-Studio": "1"})
    response = client.post("/api/session", headers={"X-Launch": "launch-code"})
    assert response.status_code == 200 and "httponly" in response.headers["set-cookie"].lower()


def test_session_and_local_request_boundaries(browser):
    assert browser.get("/api/settings").status_code == 401
    assert browser.post("/api/session", headers={"X-Studio": "1", "X-Launch": "wrong"}).status_code == 403
    assert browser.post("/api/session", headers={"X-Launch": "launch-code"}).status_code == 400
    _unlock(browser)
    assert browser.get("/api/projects").json() == []
    for headers in ({"Origin": "https://example.org"}, {"host": "example.org"}, {"sec-fetch-site": "cross-site"}):
        assert browser.get("/api/projects", headers=headers).status_code == 403
    invalid = browser.post("/api/settings", json={"model": "bad name", "provider": "openai", "key": TEST_KEY})
    assert invalid.status_code == 422 and TEST_KEY not in invalid.text
    assert browser.get("/api/projects/unknown").status_code == 404
    assert browser.post("/api/upload", files={"file": ("broken.txt", b"one,two")}).status_code == 400


def test_folder_upload_creates_one_draft_with_all_parts(browser, tmp_path):
    _unlock(browser)
    files = [("file", ("../jan/sales.csv", b"id,sales\n01,15\n")),
             ("file", ("feb/sales.csv", b"sales,id\n25,02\n"))]
    profile = browser.post("/api/upload", files=files).json()
    assert profile["files"] == ["sales.csv", "sales.csv"]
    assert profile["rows"] == 2 and profile["ids"] == ["id"]
    drafts = tmp_path / "projects" / ".drafts"
    draft = drafts / profile["id"]
    assert list(drafts.iterdir()) == [draft]
    assert sorted(p.name for p in draft.iterdir()) == ["input.csv", "profile.json"]
    assert (draft / "input.csv").read_text(encoding="utf8").splitlines() == ["id,sales", "01,15", "02,25"]
    assert browser.post("/api/discard/" + profile["id"]).is_success
    assert not list(drafts.iterdir())


def test_folder_upload_checks_all_files_and_cleans_failed_attempts(browser, tmp_path):
    _unlock(browser)
    base = ("file", ("train.csv", b"store,sales\nA,10\nA,20\n"))
    for extra in [("invalid.txt", b"abc"), ("empty.xlsx", b""),
                  ("store.csv", b"store,city\nA,NY\nA,LA\n")]:
        response = browser.post("/api/upload", files=[base, ("file", extra)])
        assert response.status_code == 400
        assert not list((tmp_path / "projects" / ".drafts").iterdir())
    profile = browser.post("/api/upload", files=[base, ("file", ("store.csv", b"store,city\nA,NY\n"))]).json()
    assert profile["rows"] == 2 and profile["columns"] == ["store", "sales", "city"]
    assert profile["files"] == ["train.csv", "store.csv"]


@pytest.fixture
def prepared(browser, tmp_path, monkeypatch):
    _unlock(browser)
    launched = []

    def capture(folder, settings):
        launched.append((folder, settings))
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(studio, "_launch", capture)
    monkeypatch.setattr(studio, "_stop", lambda folder: None)
    path = tmp_path / "events.csv"
    _write_dataset(path, model=False, outcome_delay=2)
    profile = browser.post("/api/upload", files={"file": ("업무.csv", path.read_bytes())}).json()
    assert profile["rows"] == 80 and "day" in profile["dates"]
    body = dict(draft=profile["id"], name="처리량", message="점검할 대기열을 정하고 싶어요.",
                options=dict(mode="time", origin="day", settled="done_on"), consent=True,
                max_seconds=600, max_tokens=200_000)
    assert browser.post("/api/projects", json=body).status_code == 400
    response = browser.post("/api/settings", json={"provider": "openai", "model": "test", "key": TEST_KEY})
    assert response.json()["ready"] and TEST_KEY not in response.text
    return body, launched


def test_local_flow_through_approved_report_and_repeat_prediction(browser, prepared, tmp_path, monkeypatch):
    body, launched = prepared
    assert browser.post("/api/projects", json={**body, "consent": False}).status_code == 400
    assert browser.post("/api/projects", json={**body, "options": {}}).status_code == 400
    assert launched == []
    project = browser.post("/api/projects", json=body).json()
    assert project["research_mode"] == "guided"
    url = "/api/projects/" + project["id"]
    folder, settings = launched[0]
    assert settings["key"] == TEST_KEY and TEST_KEY not in (folder / "meta.json").read_text(encoding="utf-8")
    assert browser.post("/api/projects", json=body).status_code == 404
    assert browser.get(url + "/files/report").status_code == 404
    rows = {"file": ("예측.csv", b"day,known_on,count\n2025-05-01,2025-05-01,3\n")}
    assert browser.post(url + "/predict", files=rows).status_code == 409

    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service("2025-03-06")  # Final 20% of the 80-day example.
    monkeypatch.setattr(studio_worker, "_transport", lambda settings: service)
    turns = []

    def respond(_):
        state = browser.get(url).json()
        turns.append((state["turn"], state["offer"]))
        answer = {"turn": state["turn"], "text": "수락" if state["offer"] else "아침 7시에 최대 3건을 점검합니다."}
        assert browser.post(url + "/reply", json=answer).is_success
        assert browser.post(url + "/reply", json=answer).status_code == 409

    monkeypatch.setattr(studio_worker, "sleep", respond)
    assert studio_worker.run(folder, settings) == 0
    assert turns == [(1, False), (2, True)]
    detail = browser.get(url).json()
    assert detail["report"] and detail["can_predict"]
    assert detail["progress"]["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert browser.get(url + "/events").text.startswith("data: ")
    assert browser.get("/api/projects").json()[0]["status"] == "completed"
    assert browser.get(url + "/files/report").headers["content-disposition"].startswith("attachment")
    assert browser.get(url + "/files/report?inline=true").headers["content-type"].startswith("text/html")
    assert browser.get(url + "/files/markdown").is_success
    assert browser.get(url + "/files/template").content.decode("utf-8-sig").strip() == "day,known_on,count"
    assert browser.get(url + "/files/input").status_code == 404
    assert TEST_KEY not in json.dumps(detail)

    assert browser.post("/api/clear").is_success
    assert browser.post(url + "/predict", files={"file": ("wrong.csv", b"a,b\n1,2\n")}).status_code == 400
    result = browser.post(url + "/predict", files=rows).json()
    assert result["rows"] == 1 and browser.get(url).json()["predictions"][0]["id"] == result["id"]
    output = browser.get(url + "/files/" + result["id"])
    assert float(next(csv.DictReader(output.text.splitlines()))["prediction"]) == 10
    assert len(service.contexts) == 7


@pytest.mark.parametrize("mode", ["team", "legacy"])
def test_studio_persists_research_strategy_without_changing_budget(browser, prepared, mode):
    body, launched = prepared
    assert browser.post("/api/projects", json={**body, "research_mode": "unknown"}).status_code == 422
    assert not launched
    project = browser.post("/api/projects", json={**body, "research_mode": mode}).json()
    folder, _ = launched[0]
    meta = studio.read_json(folder / "meta.json")
    assert project["research_mode"] == meta["research_mode"] == mode
    assert "research_mode" not in meta["config"]
    assert meta["max_tokens"] == body["max_tokens"] and meta["max_seconds"] == body["max_seconds"]


def test_cancel_and_prepare_new_project(browser, prepared):
    body, launched = prepared
    project = browser.post("/api/projects", json=body).json()
    url = "/api/projects/" + project["id"]
    assert browser.post(url + "/retry").status_code == 409
    assert browser.post(url + "/cancel").json()["status"] == "cancelled"
    assert (launched[0][0] / "cancel").exists()
    draft = browser.post(url + "/retry").json()
    assert draft["id"] != project["id"] and draft["rows"] == 80
    assert browser.post("/api/discard/" + draft["id"]).is_success
    assert browser.get(url).json()["status"] == "cancelled"


def test_search_scores_only_expose_comparable_metrics(tmp_path):
    folder = tmp_path / "07_design_run"
    folder.mkdir()
    stage = {"stages": {"design_run": {}}}
    assert studio._experiments(tmp_path, stage) == []
    candidate = {"family_id": "ridge", "source_code": "PRIVATE", "bundle_id": "abc",
                 "search": {"primary_metric": "mae", "search_qualified": True,
                            "metrics": {"mae": 4.2}, "folds": ["PRIVATE"]}}
    studio._save(folder / "orchestration_state.json", {
        "selected_bundle_id": "abc", "candidates": [{"search": None}, candidate]})
    assert studio._experiments(tmp_path, stage) == [
        {"number": 2, "family": "ridge", "metric": "mae", "score": 4.2, "qualified": True, "selected": True}]


@pytest.mark.skipif(os.name != "nt", reason="Windows temporary journal locks")
def test_journal_retry_outlasts_short_viewer_lock(tmp_path, monkeypatch):
    from harness import _artifact_io

    path = tmp_path / "journal"
    path.write_bytes(b"old")
    replace = os.replace
    sleeps = []

    def temporarily_busy(source, target):
        if sum(sleeps) < 4.5:
            assert path.read_bytes() == b"old"
            raise PermissionError
        replace(source, target)
    monkeypatch.setattr(_artifact_io, "sleep", sleeps.append)
    monkeypatch.setattr(_artifact_io.os, "replace", temporarily_busy)
    _artifact_io.write_atomic_bytes(path, b"new")
    assert path.read_bytes() == b"new"
