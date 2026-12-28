"""Synthetic transport regression; no provider call, model fit or scoring."""

import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker import ContextBuilder, PromptRelease, RoleArtifact, RoleContext, RoleScope, TransportResult
from harness.broker.dot_transport import DotAgentMailboxTransport, DotDevMailboxTransport
from harness.broker.transport import is_dot_dev_runtime, send_attempt


pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]


def context():
    scope = RoleScope("dev-mailbox-fixture", "episode", "consultation", "CONSULTING")
    transcript = RoleArtifact.freeze("transcript", "transcript", scope.case_id, scope.episode_id,
        frozenset({"consultation"}), {"turns": [
            {"turn_id": "u0", "role": "customer", "text": "예측 서비스를 알아보고 싶어요. 아직 자료는 없습니다."}]})
    return ContextBuilder(PromptRelease.load(ROOT / "prompts")).build(scope, (transcript,))


def transport(mailbox, timeout=5):
    return DotAgentMailboxTransport(mailbox, model="gpt-6.2-astra", reasoning_effort="ultra",
                                    dev_only=True, timeout_seconds=timeout)


def await_request(mailbox):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        paths = list(mailbox.glob("*/request.json"))
        if paths:
            path = paths[0]
            return path, json.loads(path.read_bytes())
        sleep(0.02)
    raise AssertionError("Mail request was not published")


@pytest.mark.parametrize("mode, status, diagnostic", [
    ("invalid_schema", "usage_unconfirmed", "raw_response_received"),
    ("valid_schema", "usage_unconfirmed", "raw_response_received"),
    ("invalid_json", "usage_unconfirmed", "raw_response_received"),
    ("wrong_digest", "rejected", "invalid_envelope"),
    ("forged_receipt", "rejected", "invalid_envelope"),
])
def test_exact_app_mailbox_correlation_and_no_research_authority(tmp_path, mode, status, diagnostic):
    mailbox = tmp_path / "mailbox"
    provider = transport(mailbox)
    role = context()
    outcomes = []
    t = Thread(target=lambda: outcomes.append(send_attempt(provider, role)))
    t.start()
    try:
        request_path, request = await_request(mailbox)
        assert request['messages'] == [list(item) for item in role.messages]
        assert request['requested_model'] == "gpt-6.2-astra"
        assert request['requested_effort'] == "ultra"
        digest = request.pop("request_sha256")
        assert digest == sha256(json_bytes(request))
        raw = '{}'
        if mode == "valid_schema":
            raw = json.dumps({"action": "ask_questions", "payload": {"source_turn_ids": ["u0"],
                              "questions": ["어떤 자료가 있나요?"], "open_questions": []}}, ensure_ascii=False)
        if mode == "invalid_json": raw = '{"a":1,"a":2}'
        response = {"request_id": request["request_id"], "request_sha256": digest, "raw_response": raw}
        if mode == "wrong_digest": response["request_sha256"] = "0" * 64
        if mode == "forged_receipt": response["input_tokens"] = 1
        write_atomic_bytes(request_path.parent / "response.json", json_bytes(response))
    finally:
        t.join(6)
    assert not t.is_alive()
    result = outcomes[0]
    assert result.status == status
    assert result.output is result.provider_request_id is result.actual_model is None
    assert result.input_tokens is result.output_tokens is None
    info = json.loads((request_path.parent / "diagnostic.json").read_bytes())
    assert info["relay_status"] == diagnostic
    assert info["provider_verified"] is info["research_action_authorized"] is False
    if mode == "invalid_schema": assert info["schema_status"] == "schema_invalid"
    if mode == "valid_schema": assert info["schema_status"] == "schema_valid"
    if mode == "invalid_json": assert info["schema_status"] == "invalid_json"
    assert provider.send(role).status == "unsupported"
    assert len(list(mailbox.glob("*/request.json"))) == 1


def test_timeout_and_nonconsultation_do_not_authorize(tmp_path):
    from dataclasses import replace
    provider = transport(tmp_path / "mailbox", timeout=0.05)
    role = context()
    assert provider.send(replace(role, role="model_design")).status == "unsupported"
    assert not (tmp_path / "mailbox").exists()
    assert provider.send(role).status == "timeout"
    info = json.loads(next((tmp_path / "mailbox").glob("*/diagnostic.json")).read_bytes())
    assert info["relay_status"] == "timeout" and info["research_action_authorized"] is False
    assert provider.send(role).status == "unsupported"
    with pytest.raises(ValueError):
        DotAgentMailboxTransport(tmp_path, model="gpt-6.2-astra", reasoning_effort="ultra", dev_only=False)


def dev_transport(mailbox, *, max_calls=1, max_response_bytes=1024):
    return DotDevMailboxTransport(mailbox, model="gpt-6.2-astra", reasoning_effort="ultra", dev_only=True,
                                  max_calls=max_calls, max_seconds=5, max_response_bytes=max_response_bytes)


@pytest.mark.parametrize("oversize", [False, True])
def test_bounded_dev_model_design_response_not_metered_or_provider_verified(tmp_path, oversize):
    provider = dev_transport(tmp_path / "mailbox")
    # Local transport regression only; no LLM, training, or final score.
    role = RoleContext((("system", "test fixture"), ("user", "example")), "model_design", "Fixture",
                       '{"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}')
    outcomes = []
    t = Thread(target=lambda: outcomes.append(send_attempt(provider, role)))
    t.start()
    try:
        path, request = await_request(tmp_path / "mailbox")
        raw = json.dumps({"x": "x" * 2048 if oversize else "valid"})
        response = {"request_id": request["request_id"], "request_sha256": request["request_sha256"],
                    "raw_response": raw}
        write_atomic_bytes(path.parent / "response.json", json_bytes(response))
    finally:
        t.join(6)
    assert not t.is_alive()
    result = outcomes[0]
    assert result.status == ("rejected" if oversize else "completed")
    assert result.output == (None if oversize else raw)
    assert result.input_tokens is result.output_tokens is result.actual_model is result.provider_request_id is None
    info = json.loads((path.parent / "diagnostic.json").read_bytes())
    assert info["official_action_authorized"] is info["provider_authenticated_authority"] is False
    if not oversize: assert info["dev_response_eligible"] is True
    assert provider.live is True and is_dot_dev_runtime(provider)
    assert provider.remaining_calls == 0
    assert provider.send(role).status == "unsupported"
    assert len(list((tmp_path / "mailbox").glob("*/request.json"))) == 1
    with pytest.raises(FileExistsError): dev_transport(tmp_path / "mailbox")


def test_fake_dev_spec_does_not_relax_stock_unmetered_guard():
    class Fake:
        live = True
        def run_spec(self): return {"provider": "dot-dev-mailbox", "dev_only": True, "search_only": True}
        def send(self, context): return TransportResult("completed", "{}")
    role = RoleContext((("user", "fixture"),), "model_design", "Fixture", "{}")
    assert not is_dot_dev_runtime(Fake())
    assert send_attempt(Fake(), role).status == "usage_unconfirmed"


def test_dev_controller_never_enters_confirmation_or_resumes(tmp_path):
    from harness.model_lab.orchestration import DesignBudget, IterativeDesignController
    transport = dev_transport(tmp_path / "mailbox")
    for changes, resume in [({"search_only": False}, False), ({}, True), ({"allow_library_install": True}, False)]:
        budget = DesignBudget(max_turns=1, max_runtime_seconds=5, max_tokens=None, allow_library_install=False,
                              search_only=True).model_copy(update=changes)
        controller = IterativeDesignController(transport, prompts_dir=ROOT / "prompts", budget=budget,
                                               llm_owned_research=True)
        with pytest.raises(ValueError, match="fresh bounded Search-only"):
            controller.run(None, None, None, None, resume=resume)


def test_dev_session_unknown_usage_is_not_zero_total_and_budget_is_finite(tmp_path):
    from harness.studio_worker import _DotDevSession, _Stopped
    provider = dev_transport(tmp_path / "mailbox", max_calls=2)
    meta = {"dev_only": True, "search_only": True, "max_tokens": None,
            "reasoning_effort_policy": "as_selected", "max_seconds": 5, "message": "fixture"}
    state = {"tokens": 0}
    session = _DotDevSession(tmp_path, meta, provider, state)
    assert is_dot_dev_runtime(session) and session.live
    assert session.state["total_tokens"] is session.state["provider_cost"] is None
    assert session.state["usage_missing"] is True
    assert session.design_budget().search_only and session.design_budget().max_turns == 2
    role = context()
    raw = json.dumps({"action": "ask_questions", "payload": {"source_turn_ids": ["u0"],
                      "questions": ["자료가 있나요?"], "open_questions": []}}, ensure_ascii=False)
    for i in range(2):
        outcomes = []
        t = Thread(target=lambda: outcomes.append(send_attempt(session, role)))
        t.start()
        deadline = monotonic() + 4
        try:
            while monotonic() < deadline:
                pending = [p for p in (tmp_path / "mailbox").glob("*/request.json") if not (p.parent / "response.json").exists()]
                if pending: break
                sleep(0.02)
            assert pending
            path = pending[0]
            request = json.loads(path.read_bytes())
            write_atomic_bytes(path.parent / "response.json", json_bytes({"request_id": request["request_id"],
                "request_sha256": request["request_sha256"], "raw_response": raw}))
        finally:
            t.join(6)
        assert outcomes[0].status == "completed"
        assert session.state["unknown_usage_calls"] == i + 1
        assert session.state["total_tokens"] is None and session.state["provider_cost"] is None
        assert session.state["dev_calls_remaining"] == 1 - i
    with pytest.raises(_Stopped, match="호출 수 한도"):
        session.send(role)
