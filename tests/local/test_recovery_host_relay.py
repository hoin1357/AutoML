"""Invented metadata and native-shaped in-memory tool results only."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
from threading import Event, Thread
import time

import pytest

from harness._artifact_io import json_bytes
from harness.recovery_epoch_guard import HistoricalExclusion, RecoveryEpochBinding, RecoveryEpochManifest
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
from harness.recovery_host_relay import HostRequest, LibraryHostRelay
from harness.recovery_library_operator import (
    PrivateLibraryPin, ReviewedTransition, prepare_library_checkpoint,
)
from harness.source_intake_reservation import ApprovedSource

M = RecoveryEpochManifest("2"*32, ("1"*32,), 1,
                         (HistoricalExclusion("old", "completed_report", (), (), "invented"),))
B = RecoveryEpochBinding(M.epoch_id, M.sha256, "3"*32, "4"*32, "5"*32, "6"*32, "a"*64, "b"*64)
J = RecoveryCheckpointJournal(M.epoch_id, M.sha256, B.sha256)
A = ApprovedSource("synthetic:invented", "synthetic:fixture", (),
                   "https://invented.invalid/meta", "c"*64, "d"*64)
P = PrivateLibraryPin("lib-invented", "invented-stable.json", "personal-root:v1", 0, J.sha256)
CREATE = {"structuredContent": dict(
    operation="create_library_file", status="succeeded", library_file_id=P.library_file_id,
    file_name=P.basename, directory_id=P.directory_id, current_version_number=0,
    external_connectors_accessed=False,
)}
META = dict(kind="file", surface="library", model_generated=True, mime_type="application/json",
            name=P.basename, path="/"+P.basename, library_file_id=P.library_file_id,
            file_id="file-0", version_id="0", size_bytes=len(J.bytes))


class Library:
    """No connector. Intact native-shaped results including uninterpreted fields."""
    def __init__(self):
        self.v, self.raw, self.writes, self.reads = 0, J.bytes, 0, 0

    def replace(self, args):
        self.writes += 1
        path = Path(args["file"])
        assert args == dict(library_file_id=P.library_file_id, file=str(path),
                            expected_current_version=0)
        assert path.is_absolute() and path.name == P.basename and self.v == 0
        self.v += 1
        self.raw = path.read_bytes()
        return {
            "isError": False,
            "content": [{"type": "text", "text": "opaque native tool content"}],
            "structuredContent": dict(
                operation="replace_library_file", status="succeeded", library_file_id=P.library_file_id,
                file_name=P.basename, directory_id=P.directory_id, file_id=f"file-{self.v}",
                file_size_bytes=len(self.raw), current_version_number=self.v,
                external_connectors_accessed=False,
                xattrs=[{"name": "user.library-file-version", "value": str(self.v)}],
            ),
        }

    def read(self, args):
        self.reads += 1
        assert args == P.read_args()
        return {
            "content": [{"type": "text", "text": "opaque current read"}],
            "structuredContent": {"results": [dict(
                version_id=str(self.v), name=P.basename, size_bytes=len(self.raw),
                library_file_id=P.library_file_id, file_id=f"file-{self.v}",
                start_line=1, end_line=1, total_lines=1, has_more=False,
                warnings=[], content=[self.raw.decode("utf-8")],
            )]},
        }


@pytest.fixture
def prepared(tmp_path):
    d, staging = tmp_path/"checkpoint", tmp_path/"staging"
    staging.mkdir(mode=0o700)
    stop, got, rejected = Event(), [], []
    gate = RecoveryCheckpointMailbox(
        d, binding=B, expected_binding_sha256=B.sha256, manifest=M,
        expected_store_identity_sha256=B.sha256, initial_version=0, initial_journal_bytes=J.bytes,
        expected_initial_checkpoint_sha256=J.sha256, timeout_seconds=10, poll_seconds=.005,
        cancelled=stop.is_set,
    )
    def app():
        try:
            got.append(gate.checkpoint(source=A, phase="source", evidence_sha256="1"*64))
        except (RuntimeError, TimeoutError, ValueError) as exc:
            rejected.append(exc)
    t = Thread(target=app)
    t.start()
    try:
        until = time.monotonic()+2
        while not list(d.glob("*.request.json")) and time.monotonic() < until:
            time.sleep(.005)
        request, = d.glob("*.request.json")
        lib = Library()
        op = prepare_library_checkpoint(
            request, staging_directory=staging, pin=P, prior_current_read=lib.read(P.read_args()),
            binding=B, expected_binding_sha256=B.sha256, manifest=M,
            reviewed_transition=ReviewedTransition(A.binding_sha256, "source", "1"*64),
            fixture_source=A,
            creation_result=CREATE, native_metadata=META,
            current_private_scope=lambda pin, content_file_id: pin == P and content_file_id == "file-0",
        )
        yield op, lib, d, got, t
    finally:
        stop.set()
        t.join(2)
        assert not t.is_alive()


def no_ack(d, got):
    assert not got and not list(d.glob("*.response.json"))


def begin(relay):
    request = HostRequest.read(relay.begin())
    assert request.step == "replace"
    return request


def test_one_native_replace_one_current_read_and_no_ack_until_finish(prepared):
    op, lib, d, got, worker = prepared
    # Capture what the original transaction receives. Do not return fake
    # grants; both captured objects still go through its real validators.
    received = []
    original_readback, original_finish = op.readback_args, op.finish
    def readback(r):
        received.append(deepcopy(r))
        return original_readback(r)
    def finish(r):
        received.append(deepcopy(r))
        return original_finish(r)
    op.readback_args, op.finish = readback, finish
    relay = LibraryHostRelay(op)
    r1 = begin(relay)
    replacement = lib.replace(r1.args)
    no_ack(d, got)
    r2 = HostRequest.read(relay.accept_result(r1.result_bytes(replacement)))
    assert r2.step == "read" and r2.nonce == r1.nonce and r2.args == P.read_args()
    no_ack(d, got)
    result = lib.read(r2.args)
    # The trusted bridge may have a different JSON encoder for the native
    # result; inner key order and whitespace are retained as data, not a grant.
    envelope = json.loads(r2.result_bytes(result))
    envelope["native_result_json"] = json.dumps(result, indent=2, ensure_ascii=False)
    response, pin = relay.accept_result(json_bytes(envelope))
    worker.join(2)
    assert response.exists() and got[0].checkpoint_sha256 == pin.checkpoint_sha256
    assert pin.version == lib.v == lib.writes == 1 and lib.reads == 2  # includes prior read
    assert received == [replacement, result]
    assert relay.state == "done" and not worker.is_alive()
    for fn in (relay.begin, lambda: relay.accept_result(r2.result_bytes(result))):
        with pytest.raises(ValueError): fn()
    assert relay.state == "done" and lib.writes == 1


@pytest.mark.parametrize("fault", [
    "nonce", "step", "duplicate-key", "trailing", "unstructured", "native-error",
    "wrong-file", "wrong-version", "empty", "malformed-inner", "nonfinite-inner",
])
def test_bad_replacement_result_never_reads_or_acks(prepared, fault):
    op, lib, d, got, _ = prepared
    relay = LibraryHostRelay(op)
    r1 = begin(relay)
    result = lib.replace(r1.args)
    good = r1.result_bytes(result)
    bad = json.loads(good)
    if fault == "nonce": bad["nonce"] = "f"*32
    elif fault == "step": bad["step"] = "read"
    elif fault == "malformed-inner": bad["native_result_json"] = "{"
    elif fault == "nonfinite-inner": bad["native_result_json"] = '{"structuredContent":{"bad":1e999}}'
    elif fault == "unstructured": bad["native_result_json"] = "{}"
    elif fault == "native-error": bad["native_result_json"] = '{"isError":true,"structuredContent":{}}'
    elif fault in ("wrong-file", "wrong-version"):
        result["structuredContent"]["file_name" if fault == "wrong-file" else "current_version_number"] = (
            "wrong.json" if fault == "wrong-file" else 2
        )
        bad["native_result_json"] = json_bytes(result).decode()
    raw = json_bytes(bad)
    if fault == "duplicate-key": raw = good[:-1]+b',"step":"replace"}'
    elif fault == "trailing": raw = good+b" "
    elif fault == "empty": raw = b""
    with pytest.raises(ValueError):
        relay.accept_result(raw)
    assert relay.state == "blocked" and lib.reads == 1 and lib.writes == 1
    no_ack(d, got)
    with pytest.raises(ValueError): relay.accept_result(good)
    with pytest.raises(ValueError): relay.begin()
    with pytest.raises(ValueError): LibraryHostRelay(op)


@pytest.mark.parametrize("fault", ["replay-replace", "read-file", "stale", "clipped", "EOF"])
def test_bad_current_read_or_replayed_replace_never_acks(prepared, fault):
    op, lib, d, got, _ = prepared
    relay = LibraryHostRelay(op)
    r1 = begin(relay)
    replace_result = r1.result_bytes(lib.replace(r1.args))
    r2 = HostRequest.read(relay.accept_result(replace_result))
    read = lib.read(r2.args)
    row = read["structuredContent"]["results"][0]
    if fault == "read-file": row["file_id"] = "wrong-content-file"
    elif fault == "stale":
        row["content"], row["size_bytes"] = [J.bytes.decode()], len(J.bytes)
    elif fault == "clipped": row["has_more"] = True
    raw = r2.result_bytes(read)
    if fault == "replay-replace": raw = replace_result
    elif fault == "EOF": raw = b""
    with pytest.raises(ValueError): relay.accept_result(raw)
    no_ack(d, got)
    assert relay.state == "blocked" and lib.writes == 1
    with pytest.raises(ValueError): relay.accept_result(r2.result_bytes(lib.read(r2.args)))


@pytest.mark.parametrize("when", ["before", "after-replace", "before-finish"])
def test_cancellation_is_terminal(prepared, when):
    op, lib, d, got, _ = prepared
    cancelled = Event()
    relay = LibraryHostRelay(op, cancelled=cancelled.is_set)
    if when == "before":
        cancelled.set()
        with pytest.raises(ValueError): relay.begin()
        assert lib.writes == 0
    else:
        r1 = begin(relay)
        replay = r1.result_bytes(lib.replace(r1.args))
        if when == "after-replace":
            cancelled.set()
            with pytest.raises(ValueError): relay.accept_result(replay)
        else:
            r2 = HostRequest.read(relay.accept_result(replay))
            current = r2.result_bytes(lib.read(r2.args))
            cancelled.set()
            with pytest.raises(ValueError): relay.accept_result(current)
        assert lib.writes == 1
    no_ack(d, got)
    assert relay.state == "blocked"
    with pytest.raises(ValueError): LibraryHostRelay(op)


@pytest.mark.parametrize("when", ["before", "after-replace"])
def test_expired_relay_cannot_retry_or_ack(prepared, when):
    op, lib, d, got, _ = prepared
    relay = LibraryHostRelay(op, timeout_seconds=.2)
    if when == "before":
        time.sleep(.25)
        with pytest.raises(ValueError): relay.begin()
    else:
        r1 = begin(relay)
        result = r1.result_bytes(lib.replace(r1.args))
        time.sleep(.25)
        with pytest.raises(ValueError): relay.accept_result(result)
    assert relay.state == "blocked"
    no_ack(d, got)


def test_abort_duplicate_dispatch_and_no_serialized_resume(prepared):
    op, lib, d, got, _ = prepared
    relay = LibraryHostRelay(op)
    with pytest.raises(TypeError): pickle.dumps(relay)
    with pytest.raises(ValueError): LibraryHostRelay(op)
    first = begin(relay)
    with pytest.raises(ValueError): relay.begin()
    assert relay.state == "blocked" and lib.writes == 0
    # Even if a bridge lost contact after it had dispatched, there is no new
    # relay, new token or accepted result for this operation.
    result = lib.replace(first.args)
    relay.abort()
    with pytest.raises(ValueError): relay.accept_result(first.result_bytes(result))
    with pytest.raises(ValueError): LibraryHostRelay(op)
    assert lib.writes == 1
    no_ack(d, got)


@pytest.mark.parametrize("mutation", ["method", "extra-arg", "bool-version", "unsafe-version",
                                     "relative-path", "read-version", "read-bool-line"])
def test_exact_allowlisted_request_frames(mutation):
    if mutation.startswith("read-"):
        host = HostRequest("1"*32, "read", P.library_file_id)
    else:
        host = HostRequest("1"*32, "replace", P.library_file_id, "/tmp/invented.json", 0)
    d = json.loads(host.bytes)
    if mutation == "method": d["step"] = "delete"
    elif mutation == "extra-arg": d["args"]["directory_id"] = "unreviewed"
    elif mutation == "bool-version": d["args"]["expected_current_version"] = True
    elif mutation == "unsafe-version": d["args"]["expected_current_version"] = (1 << 53)-1
    elif mutation == "relative-path": d["args"]["file"] = "relative.json"
    elif mutation == "read-version": d["args"]["read"][0]["version_id"] = "0"
    elif mutation == "read-bool-line": d["args"]["read"][0]["start_line"] = True
    with pytest.raises(ValueError): HostRequest.read(json_bytes(d))


def test_native_result_payload_is_json_only_and_bounded(monkeypatch):
    import harness.recovery_host_relay as module
    h = HostRequest("a"*32, "read", P.library_file_id)
    with pytest.raises(ValueError): h.result_bytes({"x": ("not", "native", "list")})
    with pytest.raises(ValueError): h.result_bytes({"x": float("nan")})
    with pytest.raises(ValueError): h.result_bytes({"x": 1 << 53})
    monkeypatch.setattr(module, "_NATIVE_LIMIT", 100)
    with pytest.raises(ValueError): h.result_bytes({"x": "a"*101})
