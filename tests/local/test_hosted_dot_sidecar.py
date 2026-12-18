"""Exercise the existing mailbox, using an offline private protocol peer."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from threading import Event
from time import time

import pytest

from harness.broker import RoleContext
from harness.broker.hosted_dot_sidecar import BridgeStopped, PipeCarrier, supervise

from test_dot_assisted_transport import mailbox, waiting

pytestmark = pytest.mark.local_contract
CONTEXT = RoleContext((("system", "앱 원문"), ("user", "exact text")),
                      "consultation", "ConsultationStep", '{ "type":"object" }')


class PrivatePeer:
    def __init__(self, directory, *, corrupt=False):
        self.directory = directory
        self.corrupt = corrupt
        self.frame = None
        self.answer = b' { "test_transport_only": true }\n'
        self.finishes = []

    def write(self, body):
        frame = json.loads(body)
        if frame["op"] == "finish":
            self.finishes.append(frame)
        else:
            assert self.frame is None
            raw = base64.b64decode(frame["requestBase64"], validate=True)
            assert raw == (self.directory / frame["ticket"] / "request.json").read_bytes()
            self.frame = frame

    def flush(self):
        pass

    def readline(self, cap):
        frame = self.frame
        return json.dumps({"op": "reply", "ticket": frame["ticket"],
                           "requestSha256": "a" * 64 if self.corrupt else frame["requestSha256"],
                           "responseBase64": base64.b64encode(self.answer).decode()}).encode() + b"\n"


def test_worker_claims_and_submits_exact_original_bytes(tmp_path):
    folder, transport = mailbox(tmp_path, max_calls=1)
    done = Event()
    peer = PrivatePeer(folder)
    carrier = PipeCarrier(peer, peer)
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(transport.send, CONTEXT)
        waiting(folder)
        bridge = pool.submit(supervise, folder, carrier, should_stop=done.is_set, max_calls=1, deadline=time()+8)
        try:
            result = running.result(timeout=3)
            assert result.status == "completed" and result.output.encode() == peer.answer
            assert result.actual_model is result.provider_request_id is result.input_tokens is result.output_tokens is None
        finally:
            done.set()
        outcome = bridge.result(timeout=3)
        assert outcome.calls == 1
        carrier.finish(calls=outcome.calls, status="reported", phase="report", report_created=True)
        assert peer.finishes == [{"op": "finish", "calls": 1, "operatorReplies": 0, "evidence": None, "status": "reported", "reportCreated": True,
                                 "phase": "report", "officialEvaluation": False}]
    with pytest.raises(BridgeStopped):
        carrier.finish(calls=1, status="reported", phase="report", report_created=True, official_evaluation=True)


def test_incorrect_response_binding_stops_without_retry_or_made_up_receipt(tmp_path):
    folder, transport = mailbox(tmp_path, max_calls=2)
    peer = PrivatePeer(folder, corrupt=True)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(transport.send, CONTEXT)
        ticket = waiting(folder)
        with pytest.raises(BridgeStopped):
            supervise(folder, PipeCarrier(peer, peer), should_stop=lambda: False, max_calls=2, deadline=time()+8)
        assert running.result(timeout=3).status == "incomplete"
    assert not (folder / ticket / "reply.json").exists()
    assert transport.send(CONTEXT).status == "rejected"
    assert peer.finishes == []


def test_non_json_or_oversized_response_never_becomes_an_app_reply():
    for blob in (b'x\n', b'{' + b'x' * 525_400 + b'}\n', b'{"op":"abort"}\n', b''):
        with pytest.raises(BridgeStopped):
            PipeCarrier(BytesIO(blob), BytesIO()).exchange("a"*32, "b"*64, b"test", time()+2, lambda: False)


def test_single_signed_operator_choice_is_a_separate_idle_event(tmp_path):
    from hashlib import sha256

    class OperatorPeer:
        def write(self, data):
            self.frame = json.loads(data)

        def flush(self):
            pass

        def readline(self, _maximum):
            assert self.frame["op"] == "operator-offer"
            offer = json.loads(base64.b64decode(self.frame["requestBase64"], validate=True))
            answer = {key: offer[key] for key in ("ticket", "project_id", "turn", "offer_sha256")}
            answer["choice"] = "accept"
            return json.dumps({"op": "operator-reply", "ticket": offer["ticket"],
                               "requestSha256": self.frame["requestSha256"],
                               "responseBase64": base64.b64encode(json.dumps(answer).encode()).decode()}).encode() + b"\n"

    folder, transport = mailbox(tmp_path, max_calls=2)
    peer = OperatorPeer()
    carrier = PipeCarrier(peer, peer, max_operator_replies=1)
    offer = '{"question":"확인해 주세요"}'.encode()
    fields = dict(project_id="a"*32, turn=1, offer_utf8=offer, offer_digest=sha256(offer).hexdigest(),
                  deadline=time()+4, should_stop=lambda: False)
    with pytest.raises(BridgeStopped):
        PipeCarrier(peer, peer).operator_reply(**fields)

    def idle():
        assert carrier.operator_reply(**fields) == "accept"
        with pytest.raises(BridgeStopped):
            carrier.operator_reply(**fields)
        return False

    result = supervise(folder, carrier, should_stop=lambda: False, on_idle=idle, max_calls=2, deadline=time()+4)
    assert result.calls == 0 and carrier.operator_replies == 1
    assert transport.initial_state()["calls"] == 0


@pytest.mark.parametrize("fits, folds, selected, last_attempt", [
    (None, None, False, "unknown"),
    (1, 3, True, "completed"),
])
def test_terminal_search_facts_survive_stop_without_any_report(fits, folds, selected, last_attempt):
    # Host deadline/cancellation must not erase committed Search measurements.
    # With no validated receipts, never imply that unknown counts are zero.
    sink = BytesIO()
    carrier = PipeCarrier(BytesIO(), sink)
    evidence = {"completed_search_fits": fits, "completed_search_folds": folds,
                "selected_candidate": selected, "last_search_attempt": last_attempt}
    carrier.finish(calls=7, status="stopped", report_created=False, phase="report",
                   stop_reason="deadline", search=evidence)
    result = json.loads(sink.getvalue())
    assert result["reportCreated"] is False and result["evidence"] is None
    assert result["stopReason"] == "deadline" and result["search"] == evidence


def test_terminal_rejects_new_raw_fields_and_unverified_types_before_output():
    output = BytesIO()
    carrier = PipeCarrier(BytesIO(), output)
    facts = {"completed_search_fits": None, "completed_search_folds": 0,
             "selected_candidate": False, "last_search_attempt": "reserved"}
    for invalid in ({"stop_reason": "/private/error"}, {"stop_reason": []},
                    {"search": {**facts, "candidate": "private"}},
                    {"search": {**facts, "completed_search_fits": True}},
                    {"search": {**facts, "completed_search_folds": "0"}},
                    {"search": {**facts, "last_search_attempt": "trace"}}):
        with pytest.raises(BridgeStopped):
            carrier.finish(calls=0, status="failed", report_created=False, **invalid)
    assert output.getvalue() == b""


def test_optional_report_archive_only_passes_private_pipe_of_an_actual_report_frame():
    output = BytesIO()
    carrier = PipeCarrier(BytesIO(), output)
    synthetic = b'{"private_fixture":"preserved only inside the input pipe"}'
    facts = {"report_sha256": "a" * 64, "report_bytes": 24, "holdout_scored": False, "selected_candidate": False,
             "completed_search_fits": None, "completed_search_folds": None}
    for status, created, evidence, raw in (
            ("stopped", False, None, synthetic), ("reported", True, None, synthetic),
            ("reported", True, facts, b"x" * 352_001)):
        with pytest.raises(BridgeStopped):
            carrier.finish(calls=1, status=status, report_created=created, evidence=evidence, report_archive=raw)
    assert output.getvalue() == b""
    carrier.finish(calls=1, status="reported", phase="report", report_created=True, evidence=facts,
                   report_archive=synthetic)
    frame = json.loads(output.getvalue())
    assert frame["evidence"] == facts and base64.b64decode(frame["reportArchiveBase64"], validate=True) == synthetic


def test_static_date_split_terminal_is_only_a_redacted_stop():
    output = BytesIO()
    carrier = PipeCarrier(BytesIO(), output)
    terminal = {"calls": 4, "phase": "split", "status": "stopped", "report_created": False,
                "stop_reason": "static_active_date_inputs"}
    facts = {"completed_search_fits": None, "completed_search_folds": None,
             "selected_candidate": False, "last_search_attempt": "unknown"}
    for wrong in ({"phase": "report"}, {"status": "failed"}, {"report_created": True},
                  {"stop_reason": "unrecognized_private_reason"}, {"search": facts},
                  {"report_archive": b"not a verified report"}):
        with pytest.raises(BridgeStopped):
            carrier.finish(**{**terminal, **wrong})
    assert not output.getvalue()
    carrier.finish(**terminal)
    assert json.loads(output.getvalue()) == {
        "op": "finish", "calls": 4, "operatorReplies": 0, "phase": "split", "status": "stopped",
        "reportCreated": False, "stopReason": "static_active_date_inputs",
        "officialEvaluation": False, "evidence": None,
    }
