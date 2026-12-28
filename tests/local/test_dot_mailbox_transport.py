"""Synthetic transport regression; no provider call, model fit or scoring."""

import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker import ContextBuilder, PromptRelease, RoleArtifact, RoleScope
from harness.broker.dot_transport import DotAgentMailboxTransport
from harness.broker.transport import send_attempt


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
