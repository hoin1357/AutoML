"""Real loopback Uvicorn and production Studio auth, with only synthetic scripted roles."""
from contextlib import contextmanager
import json
import secrets
import socket
from threading import Thread
import time

import httpx
import pytest
import uvicorn

from harness._artifact_io import sha256
from harness.studio_observed_pilot_app import create_observed_pilot_app
from test_studio_observed_pilot import RoleFixture

BASE = "/api/observed-pilot/projects"


@contextmanager
def serve(workspace, roles):
    workspace.mkdir(mode=0o700)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = "http://127.0.0.1:" + str(sock.getsockname()[1])
        nonce = secrets.token_urlsafe(32)
        hard_end = time.monotonic() + 45
        def bounded():
            if time.monotonic() > hard_end:
                raise TimeoutError("Test session ended.")
        app = create_observed_pilot_app(workspace, origin, nonce, transport=roles, check_limits=bounded)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            start = time.monotonic() + 10
            while not server.started and thread.is_alive() and time.monotonic() < start:
                time.sleep(.02)
            assert server.started
            with httpx.Client(base_url=origin, trust_env=False, timeout=12,
                              headers={"Origin": origin, "X-Studio": "1"}) as client:
                yield client, nonce
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def unlock(http, nonce):
    assert http.post("/api/session", json={}, headers={"X-Launch": "incorrect"}).status_code == 403
    http.post("/api/session", json={}, headers={"X-Launch": nonce}).raise_for_status()


@pytest.mark.parametrize("action", ["report", "hold"])
def test_actual_stock_auth_synthetic_analysis_with_no_other_program(tmp_path, monkeypatch, action):
    workspace = (tmp_path / "pilot").resolve()
    ledger = tmp_path / "must-remain-empty"
    ledger.mkdir()
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    roles = RoleFixture(disposition=action)
    req = {"goal": "Compare generated observations.", "action": "generate_grouped_synthetic_description_only"}
    with serve(workspace, roles) as (http, nonce):
        assert http.post(BASE, json=req, headers={"X-Principal": "12" * 32}).status_code == 401
        assert http.get(BASE + "/" + "a" * 32).status_code == 401
        unlock(http, nonce)
        for path in ("/api/settings", "/api/projects", "/api/upload", "/api/projects/" + "a" * 32 + "/files/report"):
            assert http.get(path).status_code == http.post(path, json={}).status_code == 404
        for invalid in (
            {"goal": req["goal"]},
            {"goal": req["goal"], "generate_synthetic_only": True},
            {**req, "action": "predictive_research"},
            {**req, "principal_sha256": "ff" * 32},
        ):
            assert http.post(BASE, json=invalid).status_code == 422
        assert roles.calls == []
        assert not (workspace / ".observed-synthetic-originals-v1").exists()
        assert not any((workspace / "observed-pilot-projects").iterdir())
        started = http.post(BASE, json=req).raise_for_status().json()
        assert http.post(BASE, json=req).status_code == 409
        assert started["status"] == "awaiting_approval" and started["source_action"] == req["action"]
        project = started["project_id"]
        offer = started["offer"]
        assert offer["plan"]["measures"] == ["metric_three", "metric_one"]
        assert offer["plan"]["statistics"] == ["range", "median"]
        route = BASE + "/" + project
        answer = {k: offer[k] for k in ("turn", "offer_sha256", "token")} | {"choice": "accept"}
        assert "token" not in http.get(route).json()
        assert http.post(route + "/decision", json=answer | {"token": "ff" * 32}).status_code == 409
        assert http.post(route + "/decision", json=answer | {"turn": 2}).status_code == 409
        assert http.get(route + "/files/observed-report").status_code == 404
        assert roles.calls == ["observed_grouped_selection"]
        terminal = http.post(route + "/decision", json=answer).raise_for_status().json()
        assert terminal["status"] == ("reported" if action == "report" else "held"), terminal
        assert http.post(route + "/decision", json=answer).status_code == 409
        assert http.post(route + "/predict", json={}).status_code == 404
        assert http.get(route + "/files/report").status_code == 404
        assert http.get(route + "/files/observed-report.json").status_code == 404
        file = http.get(route + "/files/observed-report")
        project_dir = workspace / "observed-pilot-projects" / project
        if action == "report":
            assert file.status_code == 200 and "attachment" in file.headers["Content-Disposition"]
            assert "4.5" in file.text and "3.5" in file.text and "예측은 없습니다" in file.text
            document = (project_dir / "run" / "observed-report.v1.json").read_bytes()
            assert sha256(document) == terminal["report_sha256"]
            built = json.loads(document)
            assert built["model_created"] is built["official_evaluation"] is built["prediction"] is False
            assert roles.calls == ["observed_grouped_selection", "observed_grouped_disposition", "observed_pilot_narrative"]
        else:
            assert file.status_code == 404 and not (project_dir / "run").exists()
            assert roles.calls == ["observed_grouped_selection", "observed_grouped_disposition"]
        with serve((tmp_path / "foreign-pilot").resolve(), RoleFixture()) as (other, other_nonce):
            unlock(other, other_nonce)
            assert other.get(route).status_code == other.get(route + "/files/observed-report").status_code == 404
        assert not any(workspace.rglob("*.csv"))
        assert not any(ledger.iterdir())
