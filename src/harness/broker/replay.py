"""Replay the consultation fixture through the live-path contract without a provider."""

from pathlib import Path

from .context import RoleArtifact, RoleScope
from .release import PromptRelease
from .service import AutoMessageBroker
from .transport import ScriptedTransport


def replay_consultation(
    transcript: dict, *, fixture_handoff: dict | None = None, prompt_root: Path,
    metadata: tuple[RoleArtifact, ...] = (), scripted_steps: list[dict] | None = None,
) -> list[dict]:
    if transcript.get("artifact_scope") != "test_only":
        raise ValueError("Scripted consultation requires a test-only transcript")
    release = PromptRelease.load(prompt_root)
    scope = RoleScope(transcript["case_id"], transcript["episode_id"], "consultation", "CONSULTING")
    turns = transcript["turns"]
    if not turns or len(turns) % 2 != 1:
        raise ValueError("Consultation fixture must start and end with customer turns")
    if any(turn["role"] != ("consultation" if index % 2 else "customer") for index, turn in enumerate(turns)):
        raise ValueError("Consultation fixture turns must alternate")
    source_ids = [turn["turn_id"] for turn in turns[::2]]
    if fixture_handoff is not None:
        handoff = fixture_handoff["payload"]
    else:
        handoff = {
            "source_turn_ids": source_ids,
            "customer_brief": turns[0]["text"],
            "ready_for_ontology": True,
            "ready_for_training": False,
            "open_questions": [],
        }

    questions = []
    for question_index in range(1, len(turns), 2):
        questions.append({
            "action": "ask_questions",
            "payload": {
                "source_turn_ids": [turns[question_index - 1]["turn_id"]],
                "questions": [turns[question_index]["text"]],
                "customer_brief": None,
                "ready_for_ontology": None,
                "ready_for_training": None,
                "open_questions": [],
            },
        })
    handoff_proposal = {
        "action": "submit_consultation_handoff",
        "payload": {**handoff, "questions": None},
    }
    if scripted_steps is None:
        scripted_steps = [*questions, handoff_proposal]
    elif (len(scripted_steps) != len(questions) + 1
          or scripted_steps[-1]["action"] != "submit_consultation_handoff"
          or any(step["action"] not in {"ask_questions", "propose_scope_adjustment"} for step in scripted_steps[:-1])):
        raise ValueError("Provide one question or scope proposal per exchange, then one handoff.")
    else:
        for step, turn in zip(scripted_steps[:-1], turns[1::2], strict=True):
            if any(question not in turn["text"] for question in (step["payload"].get("questions") or [])):
                raise ValueError("Scripted question does not match the visible consultation turn.")
            if step["action"] == "propose_scope_adjustment" and (
                    step["payload"].get("proposed_direction") or "") not in turn["text"]:
                raise ValueError("The proposed direction must be shown to the customer.")
    broker = AutoMessageBroker(release, ScriptedTransport(scripted_steps))
    envelopes = []
    for exchange, visible_turn_count in enumerate(range(1, len(turns) + 1, 2)):
        current_transcript = {**transcript, "turns": turns[:visible_turn_count]}
        ref = RoleArtifact.freeze(
            "fixture_transcript", "transcript", scope.case_id, scope.episode_id,
            frozenset({"consultation"}), current_transcript,
        )
        state = {
            "case_id": scope.case_id,
            "episode_id": scope.episode_id,
            "workflow_state": scope.stage,
            "last_turn_id": turns[visible_turn_count - 1]["turn_id"],
            "consultation_exchanges": exchange,
        }
        index = exchange + 1
        request_id = f"{scope.episode_id}-request-{index:03}"
        role_session_id = f"{scope.episode_id}-consultation-call-{index:03}"
        if fixture_handoff is not None and visible_turn_count == len(turns):
            request_id = fixture_handoff["request_id"]
            role_session_id = fixture_handoff["role_session_id"]
        receipt = broker.dispatch(
            scope, state, (ref, *metadata), request_id=request_id, role_session_id=role_session_id,
        )
        envelopes.append(receipt.envelope)
    if fixture_handoff is not None and fixture_handoff != envelopes[-1]:
        raise ValueError("Scripted handoff did not match the v2.2 broker fixture")
    return envelopes
