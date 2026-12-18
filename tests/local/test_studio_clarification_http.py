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

def test_opt_in_private_pipe_to_authenticated_studio_http_preserves_exact_answer(fixture):
    from base64 import b64decode, b64encode
    from concurrent.futures import Future
    from io import BytesIO

    from harness.broker.hosted_dot_sidecar import BridgeStopped, PipeCarrier
    from harness.hosted_clarification import read_verified_clarification
    from harness.studio_hosted_clarification_binding import HostedClarificationBinding

    storage, project, _, fixture_context, example_answer, _ = fixture
    scope = {**fixture_context.expected_scope, "commit": "d" * 40, "run_id": 12291}
    init = json_bytes({"op": "clarification-init", "projectId": project.name, "scope": scope}) + b"\n"
    pending = Future()

    class SyntheticParent:
        """The real private pipe DTO; stand in only for parent decryption/owner proof."""

        def readline(self, amount):
            if not hasattr(self, "initialized"):
                self.initialized = True
                return BytesIO(init).readline(amount)
            return BytesIO(pending.result(timeout=3)).readline(amount)

        def write(self, frame):
            decoded = json.loads(frame)
            raw = b64decode(decoded["requestBase64"], validate=True)
            question = json.loads(raw)
            assert decoded["op"] == "clarification-question"
            assert question["scope"] == scope and question["project_id"] == project.name and question["turn"] == 2
            assert question["receipt_sha256"] == json.loads(fixture_context.question_raw)["receipt_sha256"]
            assert question["question_text"] == json.loads(fixture_context.question_raw)["question_text"]
            assert decoded["requestSha256"] == sha256(raw).hexdigest()
            assert decoded["expiresAt"] == question["expires_ms"]
            answer = json_bytes({**example_answer, "scope": scope, "ticket": question["ticket"],
                                 "question_packet_sha256": sha256(raw).hexdigest()})
            self.exact_answer = answer
            pending.set_result(json_bytes({"op": "clarification-reply", "ticket": question["ticket"],
                                           "requestSha256": decoded["requestSha256"],
                                           "responseBase64": b64encode(answer).decode("ascii")}) + b"\n")

        def flush(self):
            pass

    parent = SyntheticParent()
    transport = PipeCarrier(parent, parent, max_clarifications=1)
    deadline_ms = scope["expires_ms"] - 1000
    project_id, trusted_scope = transport.read_clarification_init(deadline_ms)
    binding = HostedClarificationBinding(project_id, trusted_scope)
    binding.bind(project, fixture_context.generation)
    app = studio.create_app(storage, SITE, LAUNCH, dot_only=True, clarification_authority=binding.authority,
                            clarification_project_id=project.name)
    with TestClient(app, base_url=SITE) as browser:
        _unlock(browser)
        # Cannot race the legacy reply before either the parent response or context is present.
        assert browser.post(_url(fixture, "reply"), json={"turn": 2, "text": "premature"},
                            headers=HEADERS).status_code == 409
        assert browser.post(_url(fixture), content=json_bytes(example_answer), headers=HEADERS).status_code == 409
        _untouched(project)

        class LocalPost:
            def reply_to_clarification(self, exact):
                assert exact == parent.exact_answer
                response = browser.post(_url(fixture), content=exact, headers=HEADERS)
                assert response.status_code == 200 and response.json() == {"ok": True}
                assert example_answer["answer_text"].strip() not in response.text

        client = LocalPost()
        client.project = project
        binding.deliver(transport, client, observed_turn=2, deadline=deadline_ms / 1000, should_stop=lambda: False)
        assert binding.authority(project) is None
        assert read_verified_clarification(project, 2) == {"text": example_answer["answer_text"].strip()}
        assert read_json(project / CLAIM)["answer_packet_sha256"] == sha256(parent.exact_answer).hexdigest()
        assert browser.post(_url(fixture), content=parent.exact_answer, headers=HEADERS).status_code == 409
        with pytest.raises(BridgeStopped):
            transport.clarification_reply(fixture_context.question_raw, should_stop=lambda: False)


@pytest.mark.parametrize("wrong", ["wrong_kind", "duplicate_key", "foreign_run_shape", "expired", "zero_cap"])
def test_private_clarification_bootstrap_is_exact_and_fails_closed(fixture, wrong):
    from io import BytesIO
    from harness.broker.hosted_dot_sidecar import BridgeStopped, PipeCarrier

    _, project, _, context, _, _ = fixture
    scope = context.expected_scope.copy()
    init = {"op": "clarification-init", "projectId": project.name, "scope": scope}
    deadline = scope["expires_ms"] - 1000
    if wrong == "wrong_kind":
        init["op"] = "operator-offer"
    elif wrong == "foreign_run_shape":
        scope["attempt"] = 2
    elif wrong == "expired":
        deadline = time_ns() // 1_000_000 - 1
    raw = json_bytes(init)
    if wrong == "duplicate_key":
        raw = b'{"op":"clarification-init",' + raw[1:]
    stream = BytesIO(raw + b"\n")
    pipe = PipeCarrier(stream, BytesIO(), max_clarifications=0 if wrong == "zero_cap" else 1)
    if wrong == "zero_cap":
        assert pipe.read_clarification_init(deadline) is None and stream.tell() == 0
        return
    with pytest.raises(BridgeStopped):
        pipe.read_clarification_init(deadline)
    with pytest.raises(BridgeStopped):
        pipe.read_clarification_init(deadline)
