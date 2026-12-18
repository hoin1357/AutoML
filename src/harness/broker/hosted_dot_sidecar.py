"""Private pipe adapter for the optional, bounded GitHub Dot Search runner."""
import base64
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import queue
import re
from threading import Lock, Thread
from time import sleep, time
from uuid import uuid4

from . import dot_assisted_transport as relay
from ..hosted_clarification import MAX_PACKET, _scope, parse_answer, parse_question

MAX_REQUEST = 524_288
MAX_RESPONSE = 262_144
MAX_OFFER = 32_768
MAX_REPORT_ARCHIVE = 352_000
_FRAME_BYTES = MAX_RESPONSE * 2 + 1024
_STOP_REASONS = {
    "startup_failed", "await_operator", "operator_declined", "deadline", "search_runtime_exhausted",
    "search_transport_failed", "search_candidate_failed", "search_complete_no_report", "report_failed",
    "static_active_date_inputs", "unknown",
}
_SEARCH_ATTEMPTS = {"reserved", "completed", "failed", "runtime_exhausted", "unknown"}


class BridgeStopped(RuntimeError):
    """A redacted relay error; never include the app request or reply in it."""


class PipeCarrier:
    """Read and write actual Studio packets on private, parent-owned binary pipes."""

    def __init__(self, read, write, *, max_operator_replies=0, max_clarifications=0):
        if (type(max_operator_replies) is not int or not 0 <= max_operator_replies <= 1
                or type(max_clarifications) is not int or max_clarifications not in (0, 1)):
            raise ValueError("Invalid operator or clarification relay cap.")
        self._read, self._write = read, write
        self._lock = Lock()
        self._failed = False
        self._operator_cap = max_operator_replies
        self._operator_turns = set()
        self._clarification_cap = max_clarifications
        self._clarification_init = None
        self._clarification_reserved = False

    def read_clarification_init(self, hard_deadline_ms):
        """Consume the exact parent-owned bootstrap before startup; no client fields."""
        if self._clarification_cap == 0:
            return None
        with self._lock:
            if self._failed or self._clarification_init is not None:
                raise BridgeStopped("Hosted clarification initialization closed.")
            self._failed = True
            try:
                raw = self._read.readline(4097)
                if not raw.endswith(b"\n") or len(raw) > 4096:
                    raise ValueError
                frame = json.loads(raw, object_pairs_hook=_unique_keys)
                if (type(frame) is not dict or set(frame) != {"op", "projectId", "scope"}
                        or frame["op"] != "clarification-init" or type(frame["projectId"]) is not str
                        or not re.fullmatch(r"[a-f0-9]{32}", frame["projectId"])
                        or not _scope(frame["scope"]) or type(hard_deadline_ms) is not int
                        or not int(time() * 1000) < hard_deadline_ms <= frame["scope"]["expires_ms"]):
                    raise ValueError
                self._clarification_init = frame
                self._failed = False
                return frame["projectId"], frame["scope"].copy()
            except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
                raise BridgeStopped("Hosted clarification initialization was not accepted.") from None

    @property
    def operator_replies(self):
        return len(self._operator_turns)

    def _write_frame(self, frame):
        body = json.dumps(frame, separators=(",", ":")).encode("ascii") + b"\n"
        self._write.write(body)
        self._write.flush()

    def exchange(self, ticket, digest, raw, expires_at, should_stop):
        with self._lock:
            return self._exchange("turn", ticket, digest, raw, expires_at, should_stop)

    def _exchange(self, op, ticket, digest, raw, expires_at, should_stop, *, expires_ms=None):
        if self._failed or should_stop() or time() >= expires_at:
            raise BridgeStopped("Hosted relay closed.")
        self._failed = True  # Unknown dispatch state cannot ever authorize a second exchange.
        self._write_frame({"op": op, "ticket": ticket, "requestSha256": digest,
                           "requestBase64": base64.b64encode(raw).decode("ascii"),
                           "expiresAt": int(expires_at * 1000) if expires_ms is None else expires_ms})
        answer = queue.Queue(maxsize=1)

        def receive():
            try:
                answer.put(self._read.readline(_FRAME_BYTES + 1))
            except (OSError, ValueError):
                answer.put(b"")

        Thread(target=receive, daemon=True).start()
        while not should_stop() and time() < expires_at:
            try:
                frame = answer.get(timeout=0.10)
            except queue.Empty:
                continue
            try:
                if not frame.endswith(b"\n") or len(frame) > _FRAME_BYTES:
                    raise ValueError
                response = json.loads(frame)
                if (set(response) != {"op", "ticket", "requestSha256", "responseBase64"}
                        or response["op"] != {"turn": "reply", "operator-offer": "operator-reply",
                                              "clarification-question": "clarification-reply"}[op]
                        or response["ticket"] != ticket
                        or response["requestSha256"] != digest):
                    raise ValueError
                value = base64.b64decode(response["responseBase64"], validate=True)
                if not value.strip() or len(value) > MAX_RESPONSE:
                    raise ValueError
                value.decode("utf-8", errors="strict")
                self._failed = False
                return value
            except (UnicodeError, ValueError, TypeError):
                raise BridgeStopped("Hosted relay reply was not accepted.") from None
        raise BridgeStopped("Hosted relay was stopped or expired.")

    def operator_reply(self, *, project_id, turn, offer_utf8, offer_digest, deadline, should_stop):
        if (not isinstance(project_id, str) or not re.fullmatch(r"[a-f0-9]{32}", project_id)
                or type(turn) is not int or not 1 <= turn <= (1 << 53) - 1
                or not isinstance(offer_utf8, bytes) or not 0 < len(offer_utf8) <= MAX_OFFER
                or sha256(offer_utf8).hexdigest() != offer_digest):
            raise BridgeStopped("Invalid bounded operator offer.")
        with self._lock:
            if self.operator_replies >= self._operator_cap or (project_id, turn) in self._operator_turns:
                raise BridgeStopped("Operator offer not enabled or already reserved.")
            self._operator_turns.add((project_id, turn))
            ticket = uuid4().hex
            offer = {"kind": "operator-offer", "ticket": ticket, "project_id": project_id, "turn": turn,
                     "offer_sha256": offer_digest, "offer_text": offer_utf8.decode("utf-8"), "expires_at": deadline}
            raw = json.dumps(offer, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            reply = json.loads(self._exchange("operator-offer", ticket, sha256(raw).hexdigest(),
                                               raw, deadline, should_stop))
            if (not isinstance(reply, dict)
                    or set(reply) != {"ticket", "project_id", "turn", "offer_sha256", "choice"}
                    or any(reply[key] != offer[key] for key in ("ticket", "project_id", "turn", "offer_sha256"))
                    or reply["choice"] not in {"accept", "decline"} or should_stop() or time() >= deadline):
                self._failed = True
                raise BridgeStopped("Operator decision not valid for this exact offer.")
            return reply["choice"]

    def clarification_reply(self, question_raw, *, should_stop):
        """Accept only bytes delivered by the parent after authenticated decryption."""
        with self._lock:
            if self._clarification_init is None or self._clarification_reserved or self._failed:
                raise BridgeStopped("Hosted clarification slot is not available.")
            self._clarification_reserved = True
            scope = self._clarification_init["scope"]
            try:
                question = parse_question(question_raw, expected_scope=scope, now_ms=int(time() * 1000))
                if question["project_id"] != self._clarification_init["projectId"]:
                    raise ValueError
                expires_ms = question["expires_ms"]
                raw = self._exchange("clarification-question", question["ticket"],
                                     sha256(question_raw).hexdigest(), question_raw, expires_ms / 1000,
                                     should_stop, expires_ms=expires_ms)
                if len(raw) > MAX_PACKET or should_stop():
                    raise ValueError
                parse_answer(raw, question_raw=question_raw, expected_scope=scope, now_ms=int(time() * 1000))
                return raw
            except (BridgeStopped, OSError, ValueError, TypeError):
                self._failed = True
                raise BridgeStopped("Hosted clarification relay stopped; no retry.") from None

    def finish(self, *, calls, status, report_created, phase="unknown", official_evaluation=False, evidence=None,
               stop_reason=None, search=None, report_archive=None):
        if (type(calls) is not int or not 0 <= calls <= 18 or status not in {"reported", "stopped", "failed"}
                or type(report_created) is not bool or (status == "reported" and not report_created)
                or phase not in {"startup", "intake", "consultation", "awaiting_user", "ontology", "split",
                                 "search", "report", "unknown"} or official_evaluation is not False
                or (evidence is not None and (not report_created or not _report_facts(evidence)))
                or (stop_reason is not None and (not isinstance(stop_reason, str) or stop_reason not in _STOP_REASONS
                                                or status == "reported"))
                or (stop_reason == "static_active_date_inputs" and (
                    status != "stopped" or phase != "split" or report_created or evidence is not None
                    or search is not None))
                or (search is not None and not _search_facts(search))
                or (report_archive is not None and (status != 'reported' or evidence is None
                    or type(report_archive) is not bytes or not 0 < len(report_archive) <= MAX_REPORT_ARCHIVE))):
            raise BridgeStopped("Hosted relay terminal facts were not accepted.")
        self._write_frame({"op": "finish", "calls": calls, "operatorReplies": self.operator_replies,
                           "status": status, "reportCreated": report_created, "phase": phase,
                           "officialEvaluation": False, "evidence": evidence,
                           **({"stopReason": stop_reason} if stop_reason is not None else {}),
                           **({"search": search} if search is not None else {}),
                           **({"reportArchiveBase64": base64.b64encode(report_archive).decode("ascii")}
                              if report_archive is not None else {})})


def _unique_keys(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate private initialization field.")
    return out


def _search_facts(search):
    return (type(search) is dict and set(search) == {"selected_candidate", "completed_search_fits",
                                                   "completed_search_folds", "last_search_attempt"}
            and type(search["selected_candidate"]) is bool
            and isinstance(search["last_search_attempt"], str) and search["last_search_attempt"] in _SEARCH_ATTEMPTS
            and all(search[key] is None or (type(search[key]) is int and 0 <= search[key] <= 1_000_000)
                    for key in ("completed_search_fits", "completed_search_folds")))


def _report_facts(evidence):
    return (isinstance(evidence, dict) and set(evidence) == {"report_sha256", "report_bytes", "holdout_scored",
             "selected_candidate", "completed_search_fits", "completed_search_folds"}
            and isinstance(evidence["report_sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", evidence["report_sha256"])
            and type(evidence["report_bytes"]) is int and 0 < evidence["report_bytes"] <= 33_554_432
            and evidence["holdout_scored"] is False and type(evidence["selected_candidate"]) is bool
            and all(evidence[key] is None or (type(evidence[key]) is int and 0 <= evidence[key] <= 1_000_000)
                    for key in ("completed_search_fits", "completed_search_folds")))

@dataclass(frozen=True)
class RelaySummary:
    calls: int


def supervise(mailbox: Path, carrier: PipeCarrier, *, should_stop, max_calls: int, deadline: float, on_idle=None):
    """Exchange app-owned turns only; the app still performs schema and Search policy checks.

    Return on authoritative app completion. Any uncertain turn stops the mailbox; no retry,
    fabricated usage, action proposals, or report data are added here.
    """
    if type(max_calls) is not int or not 1 <= max_calls <= 18 or not time() < deadline <= time() + 7200:
        raise ValueError("Invalid hosted relay bounds.")
    calls = 0
    try:
        while not should_stop():
            if time() >= deadline:
                raise BridgeStopped("Hosted relay expired.")
            pending = relay.pending(mailbox)
            if pending is None:
                if on_idle is not None and on_idle() is False:
                    break
                sleep(0.10)
                continue
            ticket = pending["ticket"]
            if (calls >= max_calls or (pending["model"], pending["effort"]) != (relay.MODEL, relay.EFFORT)
                    or pending["role"] not in {"consultation", "ontology", "ontology_preview", "split_designer",
                                               "ontology_search_eda", "model_design", "model_lab_advisor", "customer_report"}):
                raise BridgeStopped("Hosted relay call or role not admitted.")
            expires_at = min(pending["expires_at"], deadline)
            if time() >= expires_at:
                raise BridgeStopped("Hosted relay turn expired.")
            raw, digest = relay.claim_envelope(mailbox, ticket)
            calls += 1
            if not raw or len(raw) > MAX_REQUEST or sha256(raw).hexdigest() != digest:
                raise BridgeStopped("Hosted relay request was not admitted.")
            response = carrier.exchange(ticket, digest, raw, expires_at, should_stop)
            if should_stop() or time() >= expires_at:
                raise BridgeStopped("Hosted relay turn closed before submission.")
            relay.submit(mailbox, ticket, digest, response)
        return RelaySummary(calls)
    except (OSError, ValueError, BridgeStopped):
        try:
            relay.cancel(mailbox)
        except (OSError, ValueError):
            pass
        raise BridgeStopped("Hosted Dot relay stopped without retry.") from None
