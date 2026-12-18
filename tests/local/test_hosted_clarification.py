"""Synthetic compatibility and one-shot publication tests for the unrouted lane."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from harness import hosted_clarification as lane
from harness._artifact_io import json_bytes


def fixture():
    return json.loads((Path(__file__).resolve().parents[1] / "fixtures/hosted_clarification_v1.json").read_bytes())


def test_cross_language_fixture_and_disjoint_types():
    f = fixture()
    question, answer = map(json_bytes, (f["question"], f["answer"]))
    assert sha256(question).hexdigest() == f["question_packet_sha256"]
    assert sha256(answer).hexdigest() == f["answer_packet_sha256"]
    assert lane.parse_question(question, expected_scope=f["scope"], now_ms=f["now_ms"]) == f["question"]
    assert lane.parse_answer(answer, question_raw=question, expected_scope=f["scope"], now_ms=f["now_ms"]) == f["answer"]
    for changed in ({"app_action": "propose_scope_adjustment"}, {"turn": True}, {"question_text": "altered"},
                    {"scope": {**f["scope"], "run_id": 654321}}, {"expires_ms": 2001}):
        with pytest.raises(lane.ClarificationRejected):
            lane.parse_question(json_bytes(f["question"] | changed), expected_scope=f["scope"], now_ms=f["now_ms"])
    for changed in ({"status":"accepted"}, {"choice":"accept"}, {"choice":"decline"}, {"turn":True},
                    {"answer_text":"not signed"}, {"ticket":"f"*32}, {"project_id":"f"*32},
                    {"question_packet_sha256":"f"*64}, {"scope":{**f["scope"], "commit":"b"*40}},
                    {"human_authorization_sha256":""}):
        with pytest.raises(lane.ClarificationRejected):
            lane.parse_answer(json_bytes(f["answer"] | changed), question_raw=question,
                              expected_scope=f["scope"], now_ms=f["now_ms"])
    for malformed in (answer+b"\n", answer.replace(b'"turn":2', b'"turn":2,"turn":2'), b'{"bad":"\xff"}'):
        with pytest.raises(lane.ClarificationRejected):
            lane.parse_answer(malformed, question_raw=question, expected_scope=f["scope"], now_ms=f["now_ms"])
    with pytest.raises(lane.ClarificationRejected):
        lane.parse_answer(answer, question_raw=question, expected_scope=f["scope"], now_ms=1750)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    f = fixture()
    project = tmp_path.resolve() / f["question"]["project_id"]
    project.mkdir(mode=0o700)
    monkeypatch.setattr(lane, "time_ns", lambda: f["now_ms"] * 1_000_000)
    question, answer = map(json_bytes, (f["question"], f["answer"]))
    live = lane.PendingClarification(question, "waiting", False, "ask_questions")

    def test_verifier(q, a, scope):
        return q == question and a == answer and scope == f["scope"]

    return project, f, live, {
        "question_raw": question, "answer_raw": answer, "expected_scope": f["scope"], "max_clarifications": 1,
        "read_pending": lambda: live, "verify_authenticated_answer": test_verifier,
    }


def test_new_slot_zero_by_default_and_requires_current_auth(prepared):
    project, f, live, good = prepared
    for changed in ({"max_clarifications":0}, {"max_clarifications":True}, {"max_clarifications":2},
                    {"verify_authenticated_answer":None}, {"verify_authenticated_answer":lambda *a:False},
                    {"read_pending":lambda: replace(live, offer=True)},
                    {"read_pending":lambda: replace(live, status="completed")},
                    {"read_pending":lambda: replace(live, action="propose_scope_adjustment")},
                    {"read_pending":lambda: replace(live, question_raw=b"superseded")}):
        with pytest.raises(lane.ClarificationRejected):
            lane.submit_clarification(project, **(good | changed))
    assert not (project / lane.CLAIM).exists()
    assert not (project / "reply-2.json").exists()
    lane.submit_clarification(project, **good)
    assert json.loads((project / "reply-2.json").read_bytes()) == {"text":f["answer"]["answer_text"].strip()}
    assert "관측된" not in (project / lane.CLAIM).read_text(encoding="utf-8")
    if os.name == "posix":
        assert (project / "reply-2.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(lane.ClarificationRejected):
        lane.submit_clarification(project, **good)


def test_rechecks_pending_after_authentication(prepared):
    project, _, live, good = prepared
    states = iter([live, replace(live, status="running")])
    with pytest.raises(lane.ClarificationRejected):
        lane.submit_clarification(project, **(good | {"read_pending":lambda: next(states)}))
    assert not (project / lane.CLAIM).exists()


def test_legacy_reply_is_never_overwritten(prepared):
    project, _, _, good = prepared
    old = project / "reply-2.json"
    old.write_bytes(b'{"text":"legacy"}')
    with pytest.raises(lane.ClarificationRejected):
        lane.submit_clarification(project, **good)
    assert old.read_bytes() == b'{"text":"legacy"}'
    assert not (project / lane.CLAIM).exists()


def test_concurrent_replies_only_publish_once(prepared):
    project, f, _, good = prepared

    def attempt():
        try:
            lane.submit_clarification(project, **good)
            return True
        except lane.ClarificationRejected:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _:attempt(),range(8)))
    assert results.count(True) == 1
    assert json.loads((project / "reply-2.json").read_bytes()) == {"text":f["answer"]["answer_text"].strip()}


def test_ambiguous_reply_failure_leaves_claim_and_denies_retry(prepared, monkeypatch):
    project, _, _, good = prepared
    publish = lane._publish_new

    def fail_after_claim(path, raw):
        if path.name.startswith("reply-"):
            assert (project / lane.CLAIM).is_file()
            raise OSError("simulated interruption")
        publish(path, raw)

    monkeypatch.setattr(lane, "_publish_new", fail_after_claim)
    with pytest.raises(lane.ClarificationRejected, match="uncertain"):
        lane.submit_clarification(project, **good)
    assert (project / lane.CLAIM).is_file()
    assert not (project / "reply-2.json").exists()
    monkeypatch.setattr(lane, "_publish_new", publish)
    with pytest.raises(lane.ClarificationRejected, match="already reserved"):
        lane.submit_clarification(project, **good)
