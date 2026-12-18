"""Opt-in, co-located hosted Studio clarification binding. No human-answer producer."""
from __future__ import annotations

from hashlib import sha256
from threading import Lock
from time import time_ns
from uuid import uuid4

from ._append_ledger import ledger_lock
from ._artifact_io import json_bytes
from .hosted_clarification import VERSION, ClarificationRejected, _scope, parse_answer, parse_question
from .studio_clarification_http import StudioClarificationContext, read_pending_ask


class HostedClarificationBinding:
    """A one-shot child-side attachment to the already authenticated parent pipe."""

    def __init__(self, project_id, scope):
        import re

        if type(project_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", project_id) or not _scope(scope):
            raise ClarificationRejected("Invalid private Studio clarification scope.")
        self._project_id = project_id
        self._scope = scope.copy()
        self._lock = Lock()
        self._project = self._generation = self._turn = self._active = None

    @property
    def project_id(self):
        return self._project_id

    @property
    def turn(self):
        with self._lock:
            return self._turn

    def bind(self, project, generation):
        with self._lock:
            if (self._project is not None or not project.is_absolute() or project.name != self.project_id
                    or project.resolve(strict=True) != project):
                raise ClarificationRejected("Invalid private Studio project binding.")
            self._project, self._generation = project, generation

    def authority(self, project):
        with self._lock:
            return self._active if project == self._project else None

    def deliver(self, carrier, studio_client, *, observed_turn, deadline, should_stop):
        from .studio import _status

        with self._lock:
            project, generation = self._project, self._generation
            if project is None or studio_client.project != project or self._turn is not None:
                raise ClarificationRejected("Hosted clarification slot is not available.")
            self._turn = observed_turn  # failures also close the one slot
        scope = self._scope.copy()
        with ledger_lock(project / "supervisor"):
            turn, receipt, question_text = read_pending_ask(project, generation, read_status=_status)
        if type(observed_turn) is not int or turn != observed_turn or should_stop():
            raise ClarificationRejected("Hosted Studio consultation is no longer current.")
        question = {
            "version": VERSION, "kind": "clarification-question", "ticket": uuid4().hex,
            "project_id": project.name, "turn": turn, "scope": scope,
            "expires_ms": min(scope["expires_ms"], int(deadline * 1000)),
            "app_action": "ask_questions", "receipt_sha256": receipt,
            "question_text": question_text, "question_sha256": sha256(question_text.encode("utf-8")).hexdigest(),
        }
        raw = json_bytes(question)
        now_ms = lambda: time_ns() // 1_000_000
        parse_question(raw, expected_scope=scope, now_ms=now_ms())
        # Only PipeCarrier can supply these bytes in the hosted entry point. Its
        # actual parent authenticated the root signature, question, owner and exact response.
        answer = carrier.clarification_reply(raw, should_stop=should_stop)
        parse_answer(answer, question_raw=raw, expected_scope=scope, now_ms=now_ms())

        def verified(question_raw, answer_raw, expected_scope):
            return (question_raw == raw and answer_raw == answer and expected_scope == scope
                    and now_ms() < question["expires_ms"] and not should_stop())

        if should_stop():
            raise ClarificationRejected("Hosted Studio consultation is no longer current.")
        with self._lock:
            self._active = StudioClarificationContext(raw, scope.copy(), generation, verified, 1)
        try:
            # Do not re-serialize, alter or reinterpret authenticated bytes.
            studio_client.reply_to_clarification(answer)
        finally:
            with self._lock:
                self._active = None
