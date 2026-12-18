"""Synthetic Windows QA: native ACL, exclusive reply and stock loopback wait.

No model transport, remote calls, study input, Search, report or Holdout.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from hashlib import sha256
from http.client import HTTPConnection
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
from threading import Barrier, Event, Thread
from time import monotonic, sleep, time_ns
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from harness import dot_windows_private as private
from harness import hosted_clarification as lane
from harness import studio, studio_lifecycle
from harness._artifact_io import json_bytes, read_json, write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.studio_clarification_http import StudioClarificationContext
from harness.studio_worker import _DotSearchSession
import uvicorn


def _status(name):
    print(f"PASS: {name}", flush=True)


def _sha(raw):
    return sha256(raw).hexdigest()


def _denied(call, error=OSError):
    try:
        call()
    except error:
        return
    raise AssertionError("Expected native rejection")


def _strict_acl(path, expected):
    # Same explicit owner/protected DACL and single-link Windows check as private
    # Dot mailbox IO, not a POSIX mode assertion or ACL mock.
    try:
        got = private.read_bytes(path, limit=16_384)
    except (OSError, ValueError):
        return False
    assert got == expected
    return True


def _probe_native(base):
    native = base / "native"
    with private.private_directory(native, create=True, parent_private=True):
        reference = native / "private-reference.json"
        private.write_bytes(reference, b'{"verified":true}')
        assert _strict_acl(reference, b'{"verified":true}')
        ordinary = native / "inherited"
        ordinary.mkdir()
        _denied(lambda: _verify_inherited(ordinary))
        inherited_record = native / "inherited-record.json"
        inherited_record.write_bytes(b'{"authorized":false}')
        assert not _strict_acl(inherited_record, b'{"authorized":false}')
        original = native / "reply-probe.json"
        events = []
        fsync = os.fsync
        link = os.link

        def flush(fd):
            fsync(fd)
            events.append("real-file-fsync")

        def publish(source, target):
            assert events[-1] == "real-file-fsync"
            assert _strict_acl(source, source.read_bytes())
            events.append("real-ntfs-link")
            link(source, target)

        with patch.object(lane.os, "fsync", flush), patch.object(lane.os, "link", publish):
            lane._publish_new(original, b"synthetic original bytes")
            before = original.stat()
            _denied(lambda: lane._publish_new(original, b"must never replace"))
        assert events == ["real-file-fsync", "real-ntfs-link"] * 2
        assert os.path.samestat(before, original.stat()) and original.stat().st_nlink == 1
        assert original.read_bytes() == b"synthetic original bytes"
        assert not list(native.glob(".clarification-*"))
        _status("current private directory policy; real file flush and NTFS link refused replacement")
        return _strict_acl(original, b"synthetic original bytes")


def _verify_inherited(directory):
    with private.private_directory(directory, parent_private=True):
        pass


def _question(project, generation):
    f = json.loads((ROOT / "tests/fixtures/hosted_clarification_v1.json").read_bytes())
    consult = project / "run" / "02_consultation"
    consult.mkdir(parents=True)
    studio_lifecycle.register(project, os.getpid(), generation)
    meta = {"id": project.name, "name": "synthetic clarification QA", "created": 0,
            "provider": "dot_assisted", "model": "gpt-6.2-astra", "effort": "ultra",
            "search_only": True, "public_research": False, "message": "Synthetic QA only.",
            "resume_contract": studio_lifecycle.resume_contract(), "max_seconds": 40}
    text = f["question"]["question_text"]
    envelope = {"actor": "consultation", "action": "ask_questions", "payload": {"questions": text.split("\n")}}
    call = {"envelope": envelope, "envelope_sha256": canonical_sha256(envelope), "consultation_turn_id": "consultation-1"}
    call["receipt_sha256"] = canonical_sha256(call)
    turns = [{"role": "customer", "text": "Synthetic QA only.", "turn_id": "customer-1"},
             {"role": "consultation", "text": text, "turn_id": "consultation-1"}]
    receipt = {"customer_source": "human", "handoff_accepted": False, "calls": [call],
               "transcript_prefix_sha256": canonical_sha256(turns)}
    for p, v in ((project / "meta.json", meta), (consult / "transcript.json", turns),
                 (consult / "consultation_receipt.json", receipt)):
        write_atomic_bytes(p, json_bytes(v))
    deadline = time_ns() // 1_000_000 + 60_000
    scope = {**f["scope"], "expires_ms": deadline}
    question = {**f["question"], "project_id": project.name, "scope": scope,
                "receipt_sha256": call["receipt_sha256"], "expires_ms": deadline}
    question_raw = json_bytes(question)
    answer = {**f["answer"], "project_id": project.name, "scope": scope, "question_packet_sha256": _sha(question_raw)}
    answer_raw = json_bytes(answer)

    def qa_only_verifier(q, a, s):
        # Deliberately synthetic local endorsement, never a production/authenticated-run claim.
        return q == question_raw and a == answer_raw and s == scope

    return meta, StudioClarificationContext(question_raw, scope, generation, qa_only_verifier, 1), answer, answer_raw


def _http(port, path, *, raw=b"", cookie=None, launch=None):
    headers = {"x-studio": "1", "content-type": "application/json"}
    if cookie is not None:
        headers["Cookie"] = cookie
    if launch is not None:
        headers["x-launch"] = launch
    conn = HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        conn.request("POST", path, body=raw, headers=headers)
        response = conn.getresponse()
        return response.status, response.getheader("Set-Cookie", ""), response.read(16_385)
    finally:
        conn.close()


class _NoProvider:
    live = False

    def send(self, _):
        raise AssertionError("A synthetic waiting-only probe must never dispatch a role")


def _probe_http(storage, project):
    generation = "9" * 32
    meta, context, answer, answer_raw = _question(project, generation)
    initial = {"status": "running", "offer": False, "turn": 1, "generation": generation,
               "messages": [{"role": "user", "text": "Synthetic QA only."}], "tokens": 0, "waited_seconds": 0}
    worker = _DotSearchSession(project, meta, _NoProvider(), initial)
    worker.first_message = None
    launch = secrets.token_urlsafe(32)
    ready = None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, ThreadPoolExecutor(max_workers=4) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        app = studio.create_app(storage, origin, launch, dot_only=True,
                                clarification_authority=lambda candidate: context if candidate == project else None)
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, log_level="critical", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            ready = pool.submit(worker.answer, "synthetic ignored argument")
            cap = monotonic() + 12
            while monotonic() < cap and not ready.done():
                if server.started and (project / "state.json").exists() and read_json(project / "state.json")["status"] == "waiting":
                    break
                sleep(0.025)
            observed = read_json(project / "state.json")
            assert server.started and not ready.done() and observed["status"] == "waiting"
            assert observed["offer"] is False and observed["turn"] == 2
            route = f"/api/projects/{project.name}/clarification-reply"
            assert _http(port, route, raw=answer_raw)[0] == 401
            status, header, _ = _http(port, "/api/session", launch=launch)
            assert status == 200
            cookie = SimpleCookie(header)
            key = f"studio_{port}"
            assert set(cookie) == {key}
            value = f"{key}={cookie[key].value}"
            assert _http(port, f"/api/projects/{project.name}/reply",
                         raw=json_bytes({"turn": 2, "text": "not a scope approval"}), cookie=value)[0] == 409
            wrong = json_bytes({**answer, "human_authorization_sha256": "f" * 64})
            assert _http(port, route, raw=wrong, cookie=value)[0] == 409
            assert not (project / lane.CLAIM).exists()
            together = Barrier(3)

            def deliver(_):
                together.wait(timeout=5)
                return _http(port, route, raw=answer_raw, cookie=value)

            at_final_check, allow_final_check = Event(), Event()
            checked_read = private.read_bytes
            reply_path = project / "reply-2.json"

            def block_final_acl(path, *, limit):
                if path == reply_path and not at_final_check.is_set():
                    at_final_check.set()
                    assert allow_final_check.wait(5)
                return checked_read(path, limit=limit)

            # The actual name is already visible while the publisher's final
            # checker is blocked. The worker must remain in the same wait.
            with patch.object(private, "read_bytes", block_final_acl):
                pending_http = [pool.submit(deliver, index) for index in range(3)]
                try:
                    assert at_final_check.wait(5) and reply_path.exists()
                    sleep(0.35)
                    assert not ready.done()
                finally:
                    allow_final_check.set()
                results = [result.result(timeout=8) for result in pending_http]
            assert sorted(result[0] for result in results) == [200, 409, 409]
            assert json.loads(next(result[2] for result in results if result[0] == 200)) == {"ok": True}
            expected = answer["answer_text"].strip()
            assert all(expected.encode("utf-8") not in result[2] for result in results)
            assert ready.result(timeout=8) == expected
            assert read_json(project / "reply-2.json") == {"text": expected}
            assert read_json(project / lane.CLAIM)["answer_packet_sha256"] == _sha(answer_raw)
            assert read_json(project / "state.json")["status"] == "running"
            assert not any((project / "run" / name).exists()
                           for name in ("05_splits", "07_design_run", "08_report"))
        finally:
            if ready is not None and not ready.done():
                (project / "cancel").touch()
                with suppress(Exception):
                    ready.result(timeout=8)
            server.should_exit = True
            thread.join(timeout=8)
        assert not thread.is_alive()
    lane.clear_clarification_release(project)
    _status("stock worker wait, authenticated loopback: one physical reply, two denials, no model or evaluation")
    claim, reply = project / lane.CLAIM, project / "reply-2.json"
    return _strict_acl(claim, claim.read_bytes()), _strict_acl(reply, reply.read_bytes())


def _probe_failed_claim(project, *, leave_visible_reply):
    _, context, _, answer_raw = _question(project, "8" * 32)
    pending = lane.PendingClarification(context.question_raw, "waiting", False, "ask_questions")
    reply = project / "reply-2.json"
    claim = project / lane.CLAIM

    def submit():
        lane.submit_clarification(
            project, question_raw=context.question_raw, answer_raw=answer_raw,
            expected_scope=context.expected_scope, read_pending=lambda: pending,
            verify_authenticated_answer=context.verify_authenticated_answer, max_clarifications=1,
        )

    publish = lane._publish_new

    def interrupt(path, raw):
        if path != reply:
            return publish(path, raw)
        assert _strict_acl(claim, claim.read_bytes())
        if leave_visible_reply:
            publish(path, raw)
        raise OSError("Synthetic interruption around reply publication, after the actual native claim")

    with patch.object(lane, "_publish_new", interrupt):
        _denied(submit, lane.ClarificationRejected)
    before = claim.stat()
    raw = claim.read_bytes()
    assert read_json(claim)["answer_packet_sha256"] == _sha(answer_raw)
    assert _strict_acl(claim, raw)
    assert reply.exists() is leave_visible_reply
    if leave_visible_reply:
        assert _strict_acl(reply, reply.read_bytes())
    assert lane.read_verified_clarification(project, 2) is None
    _denied(submit, lane.ClarificationRejected)
    assert os.path.samestat(before, claim.stat()) and claim.read_bytes() == raw
    assert not list(project.glob(".clarification-*"))
    _status("uncertain reply retains native protected claim and cannot release or reapply")


def main():
    if sys.platform != "win32" or os.getenv("RUNNER_ENVIRONMENT") != "github-hosted":
        sys.exit("Not run: native GitHub Windows QA required.")
    stage = "isolated app environment"
    try:
        assert os.getenv("HARNESS_KITCHEN_BACKEND") == "windows_guarded"
        assert not any(value and any(word in name.upper() for word in ("TOKEN", "PASSWORD", "API_KEY", "SECRET"))
                       for name,value in os.environ.items())
        assert not os.getenv("CODEX_HOME")
        with tempfile.TemporaryDirectory(prefix="clarification-qa-") as scratch:
            parent = Path(scratch).resolve(strict=True)
            with private.private_directory(parent / "qa-owner", create=True) as root:
                stage = "native ACL and exclusive link"
                fs_acl = _probe_native(root)
                stage = "stock waiting Studio clarification"
                with private.private_directory(root / "projects", create=True, parent_private=True) as storage:
                    with private.private_directory(storage / uuid4().hex, create=True, parent_private=True) as project:
                        claim_acl, reply_acl = _probe_http(storage, project)
                    stage = "failed-claim retention and final verification fence"
                    for visible in (False, True):
                        with private.private_directory(storage / uuid4().hex, create=True, parent_private=True) as project:
                            _probe_failed_claim(project, leave_visible_reply=visible)
            if not all((fs_acl, claim_acl, reply_acl)):
                print("GATE: strict private file ACL probe/link/claim/reply must use the stock protected file policy.", flush=True)
                print(f"verified protected ACL: link={fs_acl} claim={claim_acl} reply={reply_acl}", flush=True)
                sys.exit(1)
        _status("published link, claim and reply also passed stock protected-file ACL checks")
    except Exception as exc:
        sys.exit(f"FAIL: {stage} ({type(exc).__name__}).")


if __name__ == "__main__":
    main()
