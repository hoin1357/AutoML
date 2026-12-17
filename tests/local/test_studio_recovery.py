"""Fault injection for Studio; subprocesses use deterministic transports, never a live provider."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import duckdb
from fastapi.testclient import TestClient
import psutil
import pytest

from harness import studio, studio_lifecycle as lifecycle, studio_parquet, studio_worker
from harness._artifact_io import read_json
from harness.model_lab import referee
from test_studio import ORIGIN, _unlock
from test_studio_worker import _project, _research_service, design_context


pytestmark = pytest.mark.local_contract


def _folder(tmp_path):
    folder = tmp_path / "projects" / ("a" * 32)
    folder.mkdir(parents=True)
    meta = dict(_project(folder), resume_contract=lifecycle.resume_contract(), id=folder.name,
                name="자동 복구", created=1, provider="codex-cli", model="test", profile={})
    lifecycle.save(folder / "meta.json", meta)
    return folder


def test_launch_registers_actual_worker_before_work_without_credentials_at_rest(tmp_path):
    folder = _folder(tmp_path)
    (folder / "cancel").touch()
    generation = "b" * 32
    settings = dict(provider="codex-cli", model="test", key="test-secret-not-for-disk")
    process = studio._start_worker(folder, settings, generation)
    assert process.wait(timeout=45) == 0
    assert read_json(folder / "state.json")["status"] == "cancelled"
    assert lifecycle.worker_ref(folder)["generation"] == generation
    assert all(settings["key"] not in path.read_text(encoding="utf8") for path in folder.glob("*.json"))


def test_only_one_resume_wins_and_no_credentials_are_journaled(tmp_path, monkeypatch):
    folder = _folder(tmp_path)
    (folder / "run").mkdir()
    lifecycle.save(folder / "state.json", {"status": "failed", "tokens": 0})
    monkeypatch.setattr(studio.desktop, "input_name", lambda _: "input.csv")
    def prior(*args):
        return dict(progress={"tokens": 0}, prefix={})
    monkeypatch.setattr(studio, "_consultation_checkpoint", prior)
    launched = []

    def launch(folder, settings):
        launched.append(settings)
        return SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(studio, "_launch", launch)

    def attempt(_):
        try:
            studio._resume_project(folder, dict(provider="codex-cli", model="test", key="no-disk"))
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt, range(2))) == 1
    assert len(launched) == 1
    assert b"no-disk" not in (folder / "restart.pending.json").read_bytes()
    with pytest.raises(ValueError, match="generation"):
        lifecycle.check_worker(folder, "c" * 32)


def _pause(folder):
    lifecycle.save(folder / "kill-here.json", dict(pid=os.getpid(), born=psutil.Process().create_time()))
    time.sleep(90)
    raise RuntimeError("Test parent did not terminate the fault-injection subprocess.")


def _child(folder, boundary):
    """Only the test's own Python child may stop here. No inherited user project or live AI."""
    generation = "d" * 32
    if boundary == "archive":
        lifecycle.begin_restart(folder, generation)
        archive = folder / ("interrupted-" + generation)
        (folder / "run").rename(archive)
        (folder / "cancel").rename(archive / "cancel")
        lifecycle.save(folder / "state.json", {"status": "running"})
        _pause(folder)
    lifecycle.register(folder, os.getpid(), generation)
    service = _research_service()
    studio_worker._transport = lambda _: service
    design_context._runtime_context = lambda: ({}, [], "unavailable")

    def answer(_):
        state = read_json(folder / "state.json")
        text = "수락" if state["offer"] else "아침 7시에 최대 3건을 점검합니다."
        lifecycle.save(folder / f"reply-{state['turn']}.json", dict(text=text))

    studio_worker.sleep = answer
    original = referee._score_holdout

    def score(*args, **kwargs):
        # A second invocation would fail even in the same worker.
        (folder / "score-once").touch(exist_ok=False)
        if boundary == "unknown":
            _pause(folder)
        return original(*args, **kwargs)

    referee._score_holdout = score
    evaluate = referee.freeze_and_evaluate_holdout

    def after_commit(*args, **kwargs):
        receipt = evaluate(*args, **kwargs)
        if boundary == "receipt":
            _pause(folder)
        return receipt

    referee.freeze_and_evaluate_holdout = after_commit
    save = studio_worker.atomic_json

    def before_snapshot(path, payload):
        if path == folder / "state.json" and payload.get("status") == "completed":
            _pause(folder)
        save(path, payload)

    studio_worker.atomic_json = before_snapshot
    raise SystemExit(studio_worker.run(folder, dict(generation=generation)))


def _terminate_test_worker(folder, boundary):
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "HARNESS_PROJECT_ROOT": str(root)}
    env.pop("OPENAI_API_KEY", None)
    with subprocess.Popen([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), str(folder), boundary],
                          cwd=root, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        marker = folder / "kill-here.json"
        started = time.monotonic()
        while not marker.exists() and child.poll() is None and time.monotonic() - started < 75:
            time.sleep(0.05)
        assert marker.exists(), f"Test worker ended before {boundary}: {child.poll()}"
        ref = read_json(marker)
        worker = psutil.Process(ref["pid"])
        assert worker.create_time() == ref["born"]
        assert worker.pid == child.pid or worker.ppid() == child.pid  # Windows venv redirector
        worker.kill()
        child.wait(timeout=15)


def test_restart_after_host_kill_restores_previous_run_and_cancel_marker(tmp_path):
    folder = _folder(tmp_path)
    (folder / "run").mkdir()
    (folder / "run/evidence").write_bytes(b"old")
    (folder / "cancel").touch()
    lifecycle.save(folder / "state.json", {"status": "cancelled", "tokens": 413})
    _terminate_test_worker(folder, "archive")
    studio.create_app(folder.parent, ORIGIN, "launch-code", root=tmp_path)
    assert (folder / "run/evidence").read_bytes() == b"old"
    assert (folder / "cancel").exists() and not (folder / "restart.pending.json").exists()
    assert read_json(folder / "state.json") == {"status": "cancelled", "tokens": 413}


@pytest.mark.parametrize("boundary", ["unknown", "receipt", "snapshot"])
def test_real_worker_kill_never_repeats_scoring_and_sse_stays_open(tmp_path, monkeypatch, boundary):
    folder = _folder(tmp_path)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    _terminate_test_worker(folder, boundary)
    assert (folder / "score-once").exists()
    original = studio._finish_interrupted_report
    if boundary == "receipt":
        def delayed(project):
            time.sleep(6)
            return original(project)
        monkeypatch.setattr(studio, "_finish_interrupted_report", delayed)
    def forbidden(*args, **kwargs):
        pytest.fail("Recovery must not run a model or call the provider")
    monkeypatch.setattr(referee, "_score_holdout", forbidden)
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", forbidden)
    monkeypatch.setattr(studio, "_launch", forbidden)
    path = folder / "run/08_report/customer_report.html"
    before = path.read_bytes() if path.exists() else None
    app = studio.create_app(folder.parent, ORIGIN, "launch-code", root=tmp_path)
    with TestClient(app, base_url=ORIGIN) as client:
        _unlock(client)
        url = "/api/projects/" + folder.name
        stream = client.get(url + "/events").text
        events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
        assert events
        last = events[-1]
        if boundary == "unknown":
            assert last["status"] == "failed" and not last["can_resume"] and not last["can_predict"]
            assert not path.exists()
            return
        if boundary == "receipt":
            assert events[0]["status"] == "recovering" and events[0]["running"]
            assert all(event["status"] != "failed" for event in events)
        assert last["status"] == "completed" and last["report_recovered"] and last["can_predict"]
        assert last["progress"]["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
        if before:
            assert path.read_bytes() == before
        assert client.get(url + "/files/template").is_success
        rows = {"file": ("예측.csv", b"day,known_on,count\n2025-05-01,2025-05-01,3\n")}
        assert client.post(url + "/predict", files=rows).json()["rows"] == 1


@pytest.mark.parametrize("exc, expected", [(duckdb.OutOfMemoryException, "메모리"), (duckdb.IOException, "저장 공간")])
def test_storage_failure_is_not_an_ontology_retry(tmp_path, monkeypatch, exc, expected):
    data = tmp_path / "test.csv"
    data.write_bytes(b"key,value\n1,3\n")
    def unavailable(**kwargs):
        raise exc("private input")
    monkeypatch.setattr(duckdb, "connect", unavailable)
    calls = []
    def choose(*args):
        calls.append("prepare")
        return studio_parquet.prepare_parquet([data], tmp_path / "out.parquet")
    monkeypatch.setattr(studio_worker, "prepare_choice", choose)
    meta = dict(max_seconds=None, message="분석", profile={"tables": [{}, {}]})
    session = studio_worker._Session(tmp_path, meta, None, {"messages": []})
    monkeypatch.setattr(session, "overview", lambda *a, **kw: {"indices": [0, 1], "strategy": "join"})
    with pytest.raises(studio_parquet.TableResourceError, match=expected) as error:
        session.select_tables()
    assert "private input" not in str(error.value) and len(calls) == 1


if __name__ == "__main__":
    _child(Path(sys.argv[1]), sys.argv[2])
