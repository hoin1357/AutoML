"""Authenticated stock Studio ASGI probe with synthetic persisted consultation only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import time_ns

from fastapi.testclient import TestClient
import pytest

from harness import studio, studio_lifecycle
from harness._artifact_io import json_bytes, read_json, write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.hosted_clarification import CLAIM
from harness.studio_clarification_http import StudioClarificationContext


SITE = "http://127.0.0.1:19361"
LAUNCH = "synthetic-launch"
HEADERS = {"x-studio": "1", "content-type": "application/json"}


@pytest.fixture
def fixture(tmp_path):
    preset = json.loads((Path(__file__).resolve().parents[1] / "fixtures/hosted_clarification_v1.json").read_bytes())
    project_id = preset["question"]["project_id"]
    storage = tmp_path.resolve() / "projects"
    project = storage / project_id
    consult = project / "run" / "02_consultation"
    storage.mkdir(mode=0o700)
    project.mkdir(mode=0o700)
    consult.mkdir(parents=True, mode=0o700)
    generation = "9" * 32
    studio_lifecycle.register(project, os.getpid(), generation)
    meta = {
        "id": project_id, "name": "synthetic", "created": 0, "provider": "dot_assisted",
        "model": "gpt-6.2-astra", "effort": "ultra", "search_only": True, "public_research": False,
        "resume_contract": studio_lifecycle.resume_contract(),
    }
    text = preset["question"]["question_text"]
    envelope = {"actor":"consultation","action":"ask_questions","payload":{"questions":text.split("\n")}}
    call = {"envelope":envelope,"envelope_sha256":canonical_sha256(envelope),"consultation_turn_id":"consultation-1"}
    call["receipt_sha256"] = canonical_sha256(call)
    transcript = [{"role":"customer","text":"Synthetic question setup","turn_id":"customer-1"},
                  {"role":"consultation","text":text,"turn_id":"consultation-1"}]
    receipt = {"customer_source":"human","handoff_accepted":False,"calls":[call],
               "transcript_prefix_sha256":canonical_sha256(transcript)}
    state = {"status":"waiting","offer":False,"turn":2,"generation":generation,
             "messages":[{"role":"assistant","text":text}]}
    for path, content in ((project/"meta.json",meta), (project/"state.json",state),
                          (consult/"transcript.json",transcript), (consult/"consultation_receipt.json",receipt)):
        write_atomic_bytes(path,json_bytes(content))
    run_deadline = time_ns() // 1_000_000 + 60_000
    scope = {**preset["scope"],"expires_ms":run_deadline}
    question = {**preset["question"], "scope":scope,"expires_ms":run_deadline,"receipt_sha256":call["receipt_sha256"]}
    question_raw = json_bytes(question)
    answer = {**preset["answer"],"scope":scope,"question_packet_sha256":sha256(question_raw).hexdigest()}
    answer_raw = json_bytes(answer)

    def synthetic_endorsement(q, a, bound):
        # No production verifier, provider or GitHub call is installed by this fixture.
        return q == question_raw and a == answer_raw and bound == scope

    context = StudioClarificationContext(question_raw,scope,generation,synthetic_endorsement,1)
    return storage, project, consult, context, answer, answer_raw


def build(fixture, *, enabled=True, context=None):
    storage, project, _, original, _, _ = fixture
    if not enabled:
        return studio.create_app(storage,SITE,LAUNCH,dot_only=True)
    return studio.create_app(storage,SITE,LAUNCH,dot_only=True,
                             clarification_authority=lambda folder: (original if context is None else context)
                             if folder == project else None)


def _unlock(browser):
    assert browser.post("/api/session",json={},headers={**HEADERS,"x-launch":LAUNCH}).status_code == 200


def _url(fixture, path="clarification-reply"):
    return f"/api/projects/{fixture[1].name}/{path}"


def _untouched(project):
    assert not (project / CLAIM).exists()
    assert not (project / "reply-2.json").exists()


def test_route_absent_by_default_and_normal_dot_reply_unchanged(fixture):
    _, project, _, _, _, raw = fixture
    with TestClient(build(fixture, enabled=False),base_url=SITE) as browser:
        _unlock(browser)
        assert browser.post(_url(fixture),content=raw,headers=HEADERS).status_code == 403
        _untouched(project)
        response = browser.post(_url(fixture,"reply"),json={"turn":2,"text":"  ordinary reply  "},headers=HEADERS)
        assert response.status_code == 200
    assert read_json(project / "reply-2.json") == {"text":"ordinary reply"}
    assert not (project / CLAIM).exists()


def test_real_http_auth_and_wrong_kind_never_authorize(fixture):
    _, project, _, context, answer, raw = fixture
    with TestClient(build(fixture),base_url=SITE) as browser:
        assert browser.post(_url(fixture),content=raw,headers=HEADERS).status_code == 401
        _unlock(browser)
        assert browser.post(_url(fixture),content=raw,headers={**HEADERS,"origin":"http://127.0.0.1:19362"}).status_code == 403
        assert browser.post(_url(fixture,"reply"),json={"turn":2,"text":"수락"},headers=HEADERS).status_code == 409
        for change in ({"kind":"operator-decision","choice":"accept"},{"choice":"decline"},{"turn":1},
                       {"question_packet_sha256":"f"*64},{"human_authorization_sha256":"f"*64}):
            edited = json_bytes(answer | change)
            assert browser.post(_url(fixture),content=edited,
                                headers={**HEADERS,"x-verified-clarification":"true"}).status_code == 409
        assert browser.post(_url(fixture),content=raw+b" " * 196_608,headers=HEADERS).status_code == 413
    # Server-side verifier absence/failure and cap=0 cannot be overridden by body/headers.
    for reduced in (replace(context,verify_authenticated_answer=lambda *_:False), replace(context,max_clarifications=0)):
        with TestClient(build(fixture,context=reduced),base_url=SITE) as browser:
            _unlock(browser)
            assert browser.post(_url(fixture),content=raw,headers=HEADERS).status_code == 409
    _untouched(project)


@pytest.mark.parametrize("damage", ["receipt", "visible_question", "generation", "offer", "expired_context"])
def test_exact_persisted_question_not_merely_signed_text(fixture, damage):
    _, project, consult, context, _, raw = fixture
    if damage == "receipt":
        path = consult/"consultation_receipt.json"
        receipt = read_json(path)
        receipt["calls"][-1]["receipt_sha256"] = "f"*64
        write_atomic_bytes(path,json_bytes(receipt))
    elif damage == "expired_context":
        question = json.loads(context.question_raw)
        question["expires_ms"] = time_ns() // 1_000_000 - 1
        context = replace(context,question_raw=json_bytes(question))
    else:
        path = project/"state.json"
        state = read_json(path)
        if damage == "visible_question":
            state["messages"][-1]["text"] = "Changed after being offered"
        elif damage == "generation":
            state["generation"] = "a"*32
        else:
            state["offer"] = True
        write_atomic_bytes(path,json_bytes(state))
    with TestClient(build(fixture,context=context),base_url=SITE) as browser:
        _unlock(browser)
        assert browser.post(_url(fixture),content=raw,headers=HEADERS).status_code == 409
    _untouched(project)


def test_real_authenticated_http_three_parallel_endorsed_replies_only_one_is_written(fixture):
    _, project, _, _, answer, raw = fixture
    with TestClient(build(fixture),base_url=SITE) as browser:
        _unlock(browser)
        def reply(_):
            return browser.post(_url(fixture),content=raw,headers=HEADERS)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(reply,range(3)))
        assert sorted(r.status_code for r in results) == [200,409,409]
        assert next(r for r in results if r.status_code == 200).json() == {"ok":True}
        assert all(answer["answer_text"].strip() not in r.text for r in results)
    assert studio._status(project)[1]["status"] == "running"
    assert read_json(project / "reply-2.json") == {"text":answer["answer_text"].strip()}
    assert read_json(project / CLAIM)["answer_packet_sha256"] == sha256(raw).hexdigest()
