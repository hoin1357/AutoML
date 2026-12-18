"""Bounded mailbox contracts with fixture replies. No subagent, provider or model launch."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from time import monotonic, sleep

import pytest

from harness._artifact_io import read_json, sha256
from harness.broker import RoleContext
from harness.broker import dot_assisted_transport as relay

pytestmark = pytest.mark.local_contract
CONTEXT = RoleContext((("system", "정확한 앱 지시"), ("user", '{"facts":["합성"]}')),
                      "model_design", "CandidateDesignTurn", '{ "type": "object" }')


def mailbox(tmp_path, **options):
    path = tmp_path / "private"
    if os.name == "nt":
        with relay.dot_windows_private.private_directory(path, create=True):
            pass
    else:
        path.mkdir(mode=0o700)
    return path, relay.DotAssistedTransport(path, project_id="a" * 32, **options)


def waiting(path):
    stop = monotonic() + 3
    while monotonic() < stop:
        result = relay.pending(path)
        if result:
            return result["ticket"]
        sleep(.02)
    pytest.fail("App did not publish a request.")


def test_two_distinct_app_calls_exact_bytes_and_immutable_unmetered_receipts(tmp_path):
    root, adapter = mailbox(tmp_path, max_calls=2)
    assert adapter.live and adapter.run_spec()["provider_verified"] is False
    paths = []
    with ThreadPoolExecutor(1) as pool:
        for seq in range(2):
            call = pool.submit(adapter.send, CONTEXT)
            ticket = waiting(root)
            directory = root / ticket
            paths.append(directory)
            request_bytes = (directory / "request.json").read_bytes()
            request = json.loads(request_bytes)
            assert request["messages"] == [list(m) for m in CONTEXT.messages]
            assert request["schema_json"] == CONTEXT.schema_json and request["role"] == CONTEXT.role
            assert request["model"] == relay.MODEL and request["effort"] == relay.EFFORT
            digest = sha256(request_bytes)
            if os.name == "nt":
                with pytest.raises(ValueError, match="structured"):
                    relay.claim(root, ticket)
                assert not (directory / "dispatch.txt").exists()
                assert relay.claim_envelope(root, ticket) == (request_bytes, digest)
            elif seq == 0:
                assert relay.claim(root, ticket).encode() == (directory / "dispatch.txt").read_bytes()
            else:
                assert relay.claim_envelope(root, ticket) == (request_bytes, digest)
            with pytest.raises(ValueError, match="claimed"):
                relay.claim_envelope(root, ticket)
            with pytest.raises(ValueError, match="does not match"):
                relay.submit(root, ticket, "wrong", b"{}")
            payload = b' {"valid":true}\n'
            relay.submit(root, ticket, digest, payload)
            with pytest.raises(ValueError):
                relay.submit(root, ticket, digest, b"{}")
            answer = call.result(timeout=3)
            assert answer.status == "completed" and answer.output.encode() == payload
            assert answer.input_tokens is answer.output_tokens is answer.actual_model is answer.provider_request_id is None
            assert read_json(directory / "terminal.json")["response_sha256"] == sha256(payload)
            assert read_json(root / "run.json")["calls"] == seq + 1
    assert len(set(paths)) == 2 and adapter.send(CONTEXT).status == "rejected"
    with pytest.raises(ValueError, match="cannot resume"):
        relay.DotAssistedTransport(root, project_id="a" * 32)


def test_cancel_after_claim_refuses_late_reply_without_second_dispatch(tmp_path):
    root, adapter = mailbox(tmp_path)
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(adapter.send, CONTEXT)
        ticket = waiting(root)
        directory = root / ticket
        digest = sha256((directory / "request.json").read_bytes())
        relay.claim_envelope(root, ticket)
        relay.cancel(root)
        with pytest.raises(ValueError, match="no longer accepts"):
            relay.submit(root, ticket, digest, b"{}")
        assert call.result(timeout=3).status == "incomplete"
    assert adapter.send(CONTEXT).status == "rejected" and read_json(root / "run.json")["calls"] == 1
    assert not (directory / "reply.json").exists()


def test_timeout_never_retries_even_if_app_asks(tmp_path):
    root, adapter = mailbox(tmp_path, max_seconds=.25)
    assert adapter.send(CONTEXT).status == "timeout"
    assert adapter.send(CONTEXT).status == "rejected"
    assert read_json(root / "run.json")["calls"] == 1


def test_byte_caps_leave_requested_limits_and_reject_oversized_reply(tmp_path):
    root, adapter = mailbox(tmp_path, max_request_bytes=1024, max_response_bytes=1024)
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(adapter.send, CONTEXT)
        ticket = waiting(root)
        request = (root / ticket / "request.json").read_bytes()
        assert len(request) < 1024
        relay.claim_envelope(root, ticket)
        with pytest.raises(ValueError, match="oversized"):
            relay.submit(root, ticket, sha256(request), b"x" * 1025)
        relay.cancel(root)
        assert call.result(timeout=3).status == "incomplete"
    assert adapter.send(CONTEXT).status == "rejected"
