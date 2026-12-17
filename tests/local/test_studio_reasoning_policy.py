"""Project reasoning-policy snapshots, with no Codex process, fit, or scoring."""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from harness import pipeline, studio, studio_connection, studio_worker as worker
from harness._artifact_io import read_json
from harness.broker import RoleContext
from harness.broker import codex_transport
from harness.broker.transport import observe_attempts, send_attempt
from harness.reporting import customer_report
from harness.service_ontology import prediction_review
from test_studio import browser, prepared

pytestmark = pytest.mark.local_contract
MODEL = "fixture-model"
PREVIEW = RoleContext((("user", "synthetic"),), "ontology_preview", "OntologyOverview", "{}", brief=True)
PREDICTION = RoleContext((("user", "synthetic"),), "ontology_prediction", "PredictionReview", "{}", brief=True)


@pytest.fixture
def local_cli(monkeypatch):
    calls = []

    def invoke(args, **kwargs):
        choice = next(opt.split('"')[1] for opt in args if opt.startswith("model_reasoning_effort="))
        calls.append((args[args.index("-m") + 1], choice))
        Path(args[args.index("--output-last-message") + 1]).write_text("{}", encoding="utf-8")
        events = [dict(type="thread.started", thread_id=f"fixture-turn-{len(calls)}"),
                  dict(type="turn.completed", usage=dict(input_tokens=10, output_tokens=4))]
        return subprocess.CompletedProcess(args, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr(codex_transport.shutil, "which", lambda _: __file__)
    monkeypatch.setattr(codex_transport.subprocess, "run", invoke)
    return calls


def observe_role(session, role):
    observed = []
    with observe_attempts(lambda *attempt: observed.append(attempt)):
        result = send_attempt(session, role)
    assert result.status == "completed" and (result.input_tokens, result.output_tokens) == (10, 4)
    assert result.actual_model is None  # An intended CLI model is not provider attestation.
    return observed[0][3]["dispatch"]


@pytest.mark.parametrize("choice, policy, effort", [
    ("", "adaptive", "ultra"), ("max", "adaptive", "max"), ("ultra", "as_selected", "ultra"),
])
def test_new_project_saves_connection_policy_not_a_caller_override(browser, prepared, monkeypatch,
                                                                  choice, policy, effort):
    body, launched = prepared
    monkeypatch.setattr(studio_connection, "_codex_available", lambda: True)
    monkeypatch.setattr(studio_connection, "_codex_defaults", lambda override=None: (override or MODEL, "ultra"))
    monkeypatch.setattr(studio_connection, "_codex_catalog", lambda: [dict(
        model=MODEL, isDefault=True, supportedReasoningEfforts=[
            dict(reasoningEffort=e) for e in ("low", "max", "ultra")])])
    assert browser.post("/api/models", json={"provider": "codex-cli"}).is_success
    assert browser.post("/api/settings", json={"provider": "codex-cli", "model": MODEL, "effort": choice}).is_success
    forged = browser.post("/api/projects", json={**body, "reasoning_effort_policy": "as_selected"})
    assert forged.status_code == 422
    response = browser.post("/api/projects", json=body)
    assert response.is_success
    folder, settings = launched[0]
    assert read_json(folder / "meta.json")["reasoning_effort_policy"] == response.json()["reasoning_effort_policy"] == policy
    assert settings["effort"] == response.json()["effort"] == effort
    assert "actual_model" not in response.json()


@pytest.mark.parametrize("fixed, current_brief, expected", [(True, True, "ultra"), (False, False, "low")])
def test_resume_uses_stored_effort_policy_with_current_connection_changed(tmp_path, monkeypatch, local_cli,
                                                                    fixed, current_brief, expected):
    parent = tmp_path / ("a" * 32)
    parent.mkdir()
    (parent / "input.csv").write_bytes(b"x,y\n1,2\n")
    (parent / "run").mkdir()
    meta = dict(id=parent.name, model=MODEL, provider="codex-cli", effort="ultra", name="fixture", created=1,
                profile={}, message="", max_tokens=None, max_seconds=None,
                reasoning_effort_policy="as_selected" if fixed else "adaptive")
    studio._save(parent / "meta.json", meta)
    studio._save(parent / "state.json", dict(status="failed", tokens=0))
    # Test actual resume plumbing without requiring prior datasets or sealed artifacts.
    monkeypatch.setattr(studio, "_consultation_checkpoint", lambda *a: dict(progress={}, prefix={}, attempts=[]))
    launch = []

    def no_spawn(folder, settings):
        launch.append(settings)
        return SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(studio, "_launch", no_spawn)
    settings = dict(provider="codex-cli", model=MODEL, key="", effort="max", allow_brief_effort=current_brief)
    with pytest.raises(ValueError, match="모델"):
        studio._resume_project(parent, {**settings, "model": "wrong"})
    assert not launch
    studio._resume_project(parent, settings)
    task = launch[0]
    prior = task.pop("prior_intake")
    assert task["effort"] == "ultra" and task["allow_brief_effort"] is current_brief

    observed = []

    def no_study(*args, service_client, **kwargs):
        sent = observe_role(service_client, PREVIEW)
        observed.append((service_client.run_spec().get("reasoning_effort_policy"), sent["requested_effort"]))
        return {"status": "completed"}

    monkeypatch.setattr(worker, "run_pipeline", no_study)
    assert worker.run(parent, task, prior_intake=prior) == 0
    assert local_cli == [(MODEL, expected)]
    assert observed == [(meta["reasoning_effort_policy"], expected)]
    assert read_json(parent / "meta.json") == meta


@pytest.mark.parametrize("policy, current_brief, expected", [
    ("as_selected", True, "ultra"), ("adaptive", False, "low"), (None, True, "low"), (None, False, "ultra"),
])
def test_prediction_review_uses_snapshot_and_keeps_existing_usage_and_model_guards(
        tmp_path, monkeypatch, local_cli, policy, current_brief, expected):
    project = tmp_path / ("a" * 32)
    report_dir = project / "run/08_report"
    report_dir.mkdir(parents=True)
    state = dict(status="completed", tokens=0)
    meta = dict(id=project.name, provider="codex-cli", model=MODEL, effort="ultra",
                message="", max_seconds=None, max_tokens=None)
    if policy is not None:
        meta["reasoning_effort_policy"] = policy
    studio._save(project / "meta.json", meta)
    studio._save(project / "state.json", state)
    studio._save(project / "run/pipeline_summary.json",
                 dict(status="pending_operations", llm_usage={"total": pipeline._empty_usage(), "by_schema": {}},
                      stages={}))
    studio._save(report_dir / "customer_report.json", {})
    monkeypatch.setattr(customer_report.CustomerFeedbackReport, "model_validate",
                        lambda payload: SimpleNamespace(prediction_template=False))
    monkeypatch.setattr(customer_report, "render_and_export_customer_report", lambda *a, **kw: None)

    def no_predict(session, output, summary, report, staged):
        assert session.run_spec()["reasoning_effort_policy"] == policy
        assert observe_role(session, PREDICTION)["requested_effort"] == expected
        summary["prediction_review"] = {"fixture": True}
        return "test_only"

    monkeypatch.setattr(prediction_review, "review_prediction", no_predict)
    settings = dict(provider="codex-cli", model=MODEL, key="", effort="max", allow_brief_effort=current_brief)
    with pytest.raises(ValueError, match="cannot be reviewed"):
        worker.review_completed_prediction(project, {**settings, "model": "wrong"})
    studio._save(project / "state.json", dict(state, usage_missing=True))
    with pytest.raises(ValueError, match="unconfirmed AI usage"):
        worker.review_completed_prediction(project, settings)
    assert not local_cli
    studio._save(project / "state.json", state)
    worker.review_completed_prediction(project, settings)
    assert local_cli == [(MODEL, expected)]
    assert read_json(project / "meta.json") == meta


def test_legacy_policy_is_displayed_as_unrecorded_and_invalid_policy_is_not_inferred(tmp_path):
    studio._save(tmp_path / "meta.json", {})
    assert studio._details(tmp_path)["reasoning_effort_policy"] is None
    with pytest.raises(ValueError, match="Invalid project reasoning effort policy"):
        worker._Session(tmp_path, {"reasoning_effort_policy": "tampered"}, None, {})


def test_snapshot_does_not_replace_configured_sdk_model_with_returned_identity(tmp_path):
    from harness.broker import OpenAIResponsesTransport

    calls = []

    def fake_create(**params):
        calls.append(params)
        return SimpleNamespace(status="completed", model="provider-fixture-revision", _request_id="fixture-request",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=4),
                               output=[SimpleNamespace(type="message", status="completed", content=[
                                   SimpleNamespace(type="output_text", text="{}")])])

    transport = OpenAIResponsesTransport(MODEL, max_output_tokens=100, reasoning_effort="ultra",
                                         client_factory=lambda **_: SimpleNamespace(
                                             responses=SimpleNamespace(create=fake_create)))
    session = worker._Session(tmp_path, dict(reasoning_effort_policy="as_selected", message="",
                                             max_tokens=None, max_seconds=None), transport, {"tokens": 0})
    result = session.send(PREVIEW)
    request, = calls
    assert request["model"] == MODEL and request["reasoning"] == {"effort": "ultra"}
    assert result.actual_model == "provider-fixture-revision"
    assert result.provider_request_id == "fixture-request" and session.state["tokens"] == 14
