"""Exercise the Studio worker against the actual consultation and report pipeline."""

import json

import pytest

from harness import studio_worker as worker
from harness._artifact_io import read_json
from harness.broker import TransportResult
from harness.broker.context import RoleContext
from harness.model_lab.orchestration.journal import atomic_json
from test_step5_run_pipeline import (
    RecordingTransport, _config, _customer_offer, _ontology_response, _split_response, _write_dataset,
    design_context, eda_turn,
)


pytestmark = pytest.mark.local_contract


def _project(project):
    _write_dataset(project / "input.csv", model=False, outcome_delay=2)
    meta = dict(message="점검할 대기열을 정하고 싶어요.", config=_config(model=False),
                max_tokens=500, max_seconds=100)
    atomic_json(project / "meta.json", meta)
    return meta


def _research_service(holdout_start=None):
    offer = _customer_offer("customer-2")
    offer["payload"].update(proposed_grain="item and day", excluded_inputs=[])
    for field in ("critical_slices", "error_asymmetry"):
        offer["payload"]["decision_terms"].pop(field)
    split = _split_response()
    if holdout_start is not None:
        split["holdout_start"] = holdout_start
    responses = [
        {"action": "ask_questions", "payload": {"source_turn_ids": ["customer-1"],
                                               "questions": ["언제 몇 건을 점검하시나요?"], "open_questions": []}},
        offer, _ontology_response(), split,
        eda_turn("read_file", path="search_data.csv", end_line=3), eda_turn("finish"), {"action": "deploy_rule"},
    ]
    return RecordingTransport(
        TransportResult("completed", json.dumps(item).replace("events", "input"), input_tokens=60, output_tokens=7)
        for item in responses
    )


def test_studio_conversation_confirm_then_report(tmp_path, monkeypatch):
    meta = _project(tmp_path)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service()
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    now = [1]
    monkeypatch.setattr(worker, "monotonic", lambda: now[0])
    replies = ["아침 7시에 최대 3건을 점검합니다.", "수락"]
    waiting = []

    def answer(_):
        now[0] += 600  # Human input time does not exhaust the research budget.
        state = read_json(tmp_path / "state.json")
        waiting.append(state)
        atomic_json(tmp_path / f"reply-{state['turn']}.json", {"text": replies[len(waiting) - 1]})

    monkeypatch.setattr(worker, "sleep", answer)
    assert worker.run(tmp_path, {}) == 0
    assert [(item["status"], item["offer"], item["turn"]) for item in waiting] == [
        ("waiting", False, 1), ("waiting", True, 2)]
    assert "item and day" in waiting[-1]["messages"][-1]["text"]
    result = read_json(tmp_path / "state.json")
    assert result["tokens"] == 469 and result["status"] == "completed"
    assert [m["text"] for m in result["messages"] if m["role"] == "user"] == [meta["message"], *replies]
    assert (tmp_path / "run/08_report/customer_report.html").is_file()
    summary = read_json(tmp_path / "run/pipeline_summary.json")
    assert summary["status"] == "deploy_rule" and summary["holdout"]["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert (tmp_path / "run/08_report/input_template.csv").is_file()
    receipt = read_json(tmp_path / "run/02_consultation/consultation_receipt.json")
    assert receipt["handoff_accepted"] and receipt["customer_source"] == "human"


@pytest.mark.parametrize("mode", [None, "team", "legacy"])
def test_studio_budget_accounts_for_retries_and_limits_design(tmp_path, mode):
    service = RecordingTransport([
        TransportResult("incomplete", input_tokens=90, output_tokens=15),
        TransportResult("completed", "{}", input_tokens=400, output_tokens=4),
    ])
    context = RoleContext((), "consultation", "ConsultationStep", "{}")
    meta = _project(tmp_path)
    if mode:
        meta["research_mode"] = mode
    session = worker._Session(tmp_path, meta, service, {"tokens": 0})
    session.send(context)
    budget = session.design_budget()
    assert budget.research_mode == (mode or "guided")
    assert budget.max_tokens == 395 and 0 < budget.max_runtime_seconds <= 100
    assert not budget.allow_library_install
    session.send(context)
    with pytest.raises(worker._Stopped, match="토큰"):
        session.send(context)
    assert len(service.contexts) == 2 and service.contexts[-1].max_output_tokens == 395


def test_cancel_before_first_call(tmp_path, monkeypatch):
    _project(tmp_path)
    service = RecordingTransport([])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    (tmp_path / "cancel").touch()
    assert worker.run(tmp_path, {}) == 0
    assert not service.contexts
    assert read_json(tmp_path / "state.json")["status"] == "cancelled"


def test_studio_quota_error_is_actionable(tmp_path, monkeypatch):
    _project(tmp_path)
    service = RecordingTransport([TransportResult("quota_exceeded")])
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    assert worker.run(tmp_path, {}) == 1
    state = read_json(tmp_path / "state.json")
    assert "잔액" in state["error"] and len(service.contexts) == 1


def test_key_and_exception_details_never_reach_files(tmp_path, monkeypatch):
    _project(tmp_path)
    secret = "private-credential-not-in-artifacts"

    def fail(**kwargs):
        assert kwargs["service_client"].run_spec()["provider"] == "openai_responses"
        raise RuntimeError(secret)

    monkeypatch.setattr(worker, "run_pipeline", fail)
    assert worker.run(tmp_path, {"provider": "openai", "model": "sample", "key": secret}) == 1
    assert read_json(tmp_path / "state.json")["status"] == "failed"
    assert all(secret.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
