"""Unrouted clarification lane. No model calls, network, or scope approval.

Packets are canonical *inner* plaintext. A future carrier must first verify the
pinned signed/encrypted outer reply and authorized human provenance. None of
the packet hashes or textual fields alone is an authorization.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time_ns

from ._append_ledger import ledger_lock
from ._artifact_io import json_bytes, read_artifact_bytes, read_json, require_plain

VERSION = "studio-clarification.v1"
MAX_QUESTION = 32_768
MAX_ANSWER = 4_096
MAX_PACKET = 196_608
MAX_INT = (1 << 53) - 1
CLAIM = "hosted-clarification-claim.v1.json"
_SCOPE = ("repository", "branch", "workflow", "commit", "run_id", "attempt", "nonce", "runner_sha256", "expires_ms")
_Q = ("version", "kind", "scope", "project_id", "turn", "ticket", "expires_ms", "app_action",
      "receipt_sha256", "question_sha256", "question_text")
_A = ("version", "kind", "scope", "project_id", "turn", "ticket", "question_sha256",
      "question_packet_sha256", "answer_sha256", "answer_text", "human_authorization_sha256")


class ClarificationRejected(ValueError):
    """Fixed messages only; don't put plaintext or transport errors into logs."""


def _check(ok):
    if not ok:
        raise ClarificationRejected("Hosted consultation clarification not accepted.")


def _hex(value, size=64):
    return type(value) is str and re.fullmatch("[0-9a-f]{" + str(size) + "}", value) is not None


def _integer(value, low=1, high=MAX_INT):
    return type(value) is int and low <= value <= high


def _keys(obj, fields):
    return type(obj) is dict and obj.keys() == set(fields)


def _sha(raw):
    return sha256(raw).hexdigest()


def _text(value, bound):
    try:
        raw = value.encode("utf-8", errors="strict") if type(value) is str else b""
        return 0 < len(raw) <= bound and b"\x00" not in raw and bool(value.strip())
    except UnicodeError:
        return False


def _object(raw):
    _check(type(raw) is bytes and 0 < len(raw) <= MAX_PACKET)
    try:
        value = json.loads(raw.decode("utf-8", errors="strict"))
        _check(type(value) is dict and json_bytes(value) == raw)
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ClarificationRejected("Hosted consultation clarification not accepted.") from None


def _scope(scope):
    return (_keys(scope, _SCOPE) and scope["repository"] == "hoin1357/AutoML"
            and scope["branch"] == "ci/automl-hosted-dot-studio" and scope["workflow"] == "hosted-dot-studio.yml"
            and _hex(scope["commit"], 40) and _hex(scope["nonce"], 32) and _hex(scope["runner_sha256"])
            and _integer(scope["run_id"]) and _integer(scope["attempt"], 1, 1)
            and _integer(scope["expires_ms"]))


def parse_question(raw, *, expected_scope, now_ms):
    question = _object(raw)
    _check(_keys(question, _Q) and _scope(expected_scope) and _scope(question["scope"])
           and question["scope"] == expected_scope and question["version"] == VERSION
           and question["kind"] == "clarification-question" and question["app_action"] == "ask_questions"
           and _hex(question["project_id"], 32) and _hex(question["ticket"], 32)
           and _integer(question["turn"]) and _integer(now_ms, 0) and _integer(question["expires_ms"])
           and now_ms < question["expires_ms"] <= expected_scope["expires_ms"]
           and _hex(question["receipt_sha256"]) and _text(question["question_text"], MAX_QUESTION)
           and question["question_sha256"] == _sha(question["question_text"].encode("utf-8")))
    return question


def parse_answer(raw, *, question_raw, expected_scope, now_ms):
    question = parse_question(question_raw, expected_scope=expected_scope, now_ms=now_ms)
    answer = _object(raw)
    _check(_keys(answer, _A) and answer["version"] == VERSION and answer["kind"] == "clarification-answer"
           and _scope(answer["scope"]) and _integer(answer["turn"])
           and all(answer[k] == question[k] for k in ("scope", "project_id", "turn", "ticket", "question_sha256"))
           and answer["question_packet_sha256"] == _sha(question_raw)
           and _hex(answer["human_authorization_sha256"]) and _text(answer["answer_text"], MAX_ANSWER)
           and answer["answer_sha256"] == _sha(answer["answer_text"].encode("utf-8")))
    return answer


@dataclass(frozen=True)
class PendingClarification:
    """Read from the still-current app state under the same lock; never client input."""

    question_raw: bytes
    status: str
    offer: bool
    action: str


def _publish_new(path, raw):
    """Publish a complete 0600 file without replacing an existing path."""
    if os.name == "nt":
        from . import dot_windows_private

        dot_windows_private.write_new_bytes(path, raw)
        return
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".clarification-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class _ReleasedClarification:
    turn: int
    expires_ms: int
    claim_sha256: str
    reply_sha256: str
    consumed: bool = False


# Intentionally not persisted: the opted-in Dot server and its worker must
# be co-located. A restart loses release authority rather than trusting a file
# that could have been published just before an error or cancellation.
_release_lock = Lock()
_released: dict[Path, _ReleasedClarification] = {}


def clear_clarification_release(project: Path):
    with _release_lock:
        _released.pop(project, None)


def _read_clarification_record(path):
    if os.name == "nt":
        from . import dot_windows_private

        return dot_windows_private.read_bytes(path, limit=16_384)
    return read_artifact_bytes(path, limit=16_384)


def read_verified_clarification(project: Path, turn: int):
    """Worker-side release fence; must not treat an unverified file as a reply."""
    with ledger_lock(project / "hosted-clarification"):
        with _release_lock:
            release = _released.get(project)
        if release is None:
            return None
        if (project / "cancel").exists() or (not release.consumed and time_ns() // 1_000_000 >= release.expires_ms):
            clear_clarification_release(project)
            return None
        _check(_sha(_read_clarification_record(project / CLAIM)) == release.claim_sha256)
        reply = project / f"reply-{turn}.json"
        if release.turn < turn:
            # A previously consumed clarification cannot grant, replace or
            # reinterpret a distinct subsequent ordinary/approval reply.
            _check(release.consumed)
            return read_json(reply)
        _check(turn == release.turn and not release.consumed)
        raw = _read_clarification_record(reply)
        _check(_sha(raw) == release.reply_sha256)
        answer = _object(raw)
        _check(_keys(answer, ("text",)) and _text(answer["text"], MAX_ANSWER))
        with _release_lock:
            _check(_released.get(project) is release)
            _released[project] = _ReleasedClarification(
                release.turn, release.expires_ms, release.claim_sha256, release.reply_sha256, consumed=True)
        return answer



def submit_clarification(project: Path, *, question_raw: bytes, answer_raw: bytes, expected_scope: dict,
                         read_pending, verify_authenticated_answer, max_clarifications=0):
    """Inactive host adapter. The future endpoint and state transitions must use this lock.

    The verifier must validate the pinned signature/decryption and actual human
    authorization bound to these exact bytes, not just return a packet hash.
    The caller must close the run on any ambiguous failure; never replay its POST.
    """
    _check(_integer(max_clarifications, 1, 1) and callable(verify_authenticated_answer)
           and callable(read_pending) and _scope(expected_scope)
           and project.is_absolute() and project.resolve(strict=True) == project)
    expected_scope = expected_scope.copy()
    info = require_plain(project)
    _check(stat.S_ISDIR(info.st_mode) and (os.name != "posix" or (
        info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)))
    anchor = project / "hosted-clarification"
    lock = anchor.with_name(f".{anchor.name}.lock")
    try:
        _check(stat.S_ISREG(require_plain(lock).st_mode))
    except FileNotFoundError:
        pass
    with ledger_lock(anchor):
        try:
            (project / CLAIM).lstat()
        except FileNotFoundError:
            pass
        else:
            raise ClarificationRejected("Hosted consultation clarification already reserved.")
        # Recheck live phase and exact displayed bytes under the same lock used to claim.
        pending = read_pending()
        _check(type(pending) is PendingClarification and pending.status == "waiting"
               and pending.offer is False and pending.action == "ask_questions" and pending.question_raw == question_raw)
        received = parse_answer(answer_raw, question_raw=question_raw, expected_scope=expected_scope,
                                now_ms=time_ns() // 1_000_000)
        _check(received["project_id"] == project.name)
        # Scope/run/question/answer and human identity proof must all match; no default verifier.
        _check(verify_authenticated_answer(question_raw, answer_raw, expected_scope) is True)
        # Recheck expiry after external authentication, before publishing any file.
        question = parse_question(question_raw, expected_scope=expected_scope, now_ms=time_ns() // 1_000_000)
        _check(read_pending() == pending)
        destination = project / f"reply-{received['turn']}.json"
        try:
            destination.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ClarificationRejected("Hosted consultation reply already exists.")
        # Preserve the existing Studio reply semantics, but never overwrite the reply.
        text = received["answer_text"].strip()
        claim = {"version": VERSION, "scope_sha256": _sha(json_bytes(expected_scope)),
                 "question_packet_sha256": received["question_packet_sha256"],
                 "answer_packet_sha256": _sha(answer_raw),
                 "human_authorization_sha256": received["human_authorization_sha256"],
                 "posted_text_sha256": _sha(text.encode("utf-8")), "turn": received["turn"]}
        claim_raw, reply_raw = json_bytes(claim), json_bytes({"text": text})
        try:
            _publish_new(project / CLAIM, claim_raw)
            # Failure after the claim is ambiguous and permanent for the project.
            _publish_new(destination, reply_raw)
        except OSError:
            raise ClarificationRejected("Hosted consultation clarification publication uncertain; do not retry.") from None
        _check(not (project / "cancel").exists() and time_ns() // 1_000_000 < question["expires_ms"])
        with _release_lock:
            _check(project not in _released)
            _released[project] = _ReleasedClarification(received["turn"], question["expires_ms"],
                                                       _sha(claim_raw), _sha(reply_raw))
