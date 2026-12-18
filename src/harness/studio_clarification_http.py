"""Opt-in Studio HTTP adapter for a verified hosted consultation answer.

Only a trusted server may inject a context resolver and authenticated-answer
verifier. This module never chooses an app response.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import time_ns
from typing import Callable

from . import studio_lifecycle
from ._artifact_io import read_artifact_bytes, require_plain
from .contracts.common import canonical_sha256
from .hosted_clarification import ClarificationRejected, PendingClarification, parse_question

_STATE_BYTES = 4_000_000


@dataclass(frozen=True)
class StudioClarificationContext:
    question_raw: bytes
    expected_scope: dict
    generation: str
    verify_authenticated_answer: Callable[[bytes, bytes, dict], bool]
    max_clarifications: int = 0


def _require(ok):
    if not ok:
        raise ClarificationRejected("The pending Studio consultation could not be verified.")


def read_pending_ask(project: Path, generation: str, *, read_status):
    """Read the app-authored question and broker receipt, never a transport guess."""
    _require(type(generation) is str and re.fullmatch(r"[0-9a-f]{32}", generation) is not None)
    meta, state = read_status(project)
    _require(meta.get("id") == project.name and meta.get("provider") == "dot_assisted"
             and meta.get("model") == "gpt-6.2-astra" and meta.get("effort") == "ultra"
             and meta.get("search_only") is True and meta.get("public_research") is False
             and meta.get("resume_contract") == studio_lifecycle.resume_contract()
             and not (project / "restart.pending.json").exists()
             and state.get("status") == "waiting" and state.get("offer") is False
             and type(state.get("turn")) is int and state["turn"] > 0
             and state.get("generation") == generation
             and studio_lifecycle.worker_ref(project).get("generation") == generation)
    run = project / "run"
    consult = run / "02_consultation"
    for folder in (run, consult):
        require_plain(folder)
    turns = json.loads(read_artifact_bytes(consult / "transcript.json", limit=_STATE_BYTES))
    receipt = json.loads(read_artifact_bytes(consult / "consultation_receipt.json", limit=_STATE_BYTES))
    messages = state.get("messages")
    _require(type(turns) is list and len(turns) > 0 and type(turns[-1]) is dict
             and type(receipt) is dict and receipt.get("customer_source") == "human"
             and receipt.get("handoff_accepted") is False
             and receipt.get("transcript_prefix_sha256") == canonical_sha256(turns)
             and type(receipt.get("calls")) is list and len(receipt["calls"]) > 0
             and type(messages) is list and len(messages) > 0 and type(messages[-1]) is dict)
    final = receipt["calls"][-1]
    _require(type(final) is dict and type(final.get("envelope")) is dict)
    envelope = final["envelope"]
    _require(envelope.get("actor") == "consultation" and envelope.get("action") == "ask_questions"
             and final.get("envelope_sha256") == canonical_sha256(envelope)
             and type(final.get("receipt_sha256")) is str
             and final["receipt_sha256"] == canonical_sha256({k: v for k, v in final.items() if k != "receipt_sha256"})
             and type(final.get("consultation_turn_id")) is str
             and final["consultation_turn_id"] == turns[-1].get("turn_id")
             and turns[-1].get("role") == "consultation" and messages[-1].get("role") == "assistant"
             and type(envelope.get("payload")) is dict)
    questions = envelope["payload"].get("questions")
    _require(type(questions) is list and 1 <= len(questions) <= 2 and all(type(x) is str and x.strip() for x in questions))
    text = "\n".join(questions)
    _require(text == turns[-1].get("text") == messages[-1].get("text"))
    return state["turn"], final["receipt_sha256"], text


def load_pending_clarification(project: Path, context: StudioClarificationContext, *, read_status):
    """Revalidate the exact question under the project lock at publication."""
    _require(type(context) is StudioClarificationContext)
    question = parse_question(context.question_raw, expected_scope=context.expected_scope,
                              now_ms=time_ns() // 1_000_000)
    _require(question["project_id"] == project.name and read_pending_ask(
             project, context.generation, read_status=read_status) ==
             (question["turn"], question["receipt_sha256"], question["question_text"]))
    return PendingClarification(context.question_raw, "waiting", False, "ask_questions")
