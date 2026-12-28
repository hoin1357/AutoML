"""Studio's durable handoff protocol. No credentials are part of the journal."""
from __future__ import annotations

from contextlib import suppress
from functools import lru_cache
import os
from pathlib import Path
import re
import time

import psutil

from ._artifact_io import read_json, require_plain, sha256, write_atomic_bytes, json_bytes
from .paths import project_root


@lru_cache(maxsize=1)
def resume_contract():
    # Package version and prompt release number alone do not distinguish local builds.
    root = project_root()
    modules = Path(__file__).parent
    bindings = {"schema": "studio-resume.v1", "manifest": sha256((root / "prompts/manifest.json").read_bytes())}
    for source in sorted(modules.rglob("*.py")):
        bindings[source.relative_to(modules).as_posix()] = sha256(source.read_bytes())
    return sha256(json_bytes(bindings))


def save(path, payload):
    write_atomic_bytes(path, json_bytes(payload))


def worker_ref(folder):
    try:
        return read_json(folder / "worker.json")
    except FileNotFoundError:
        return {}


def register(folder, pid, generation, *, assessment=False):
    ref = dict(pid=pid, born=psutil.Process(pid).create_time(), generation=generation)
    if assessment:
        ref["kind"] = "assessment"
    save(folder / "worker.json", ref)


def check_worker(folder, generation):
    ref = worker_ref(folder)
    worker = psutil.Process()
    # Windows venv launchers own the stdin pipe but run Python as their direct child.
    owner = worker if ref.get("pid") == os.getpid() else worker.parent()
    # Do not start even the first RPC if the host changed its mind before the handoff.
    if (not isinstance(generation, str) or not re.fullmatch("[0-9a-f]{32}", generation)
            or ref.get("generation") != generation or owner is None or ref.get("pid") != owner.pid
            or ref.get("born") != owner.create_time()
            or read_json(folder / "meta.json").get("resume_contract") != resume_contract()):
        raise ValueError("Invalid Studio worker generation.")
    if owner.pid != worker.pid:
        register(folder, worker.pid, generation)


def active_process(folder):
    ref = worker_ref(folder)
    if type(ref.get("pid")) is int and ref["pid"] > 0:
        with suppress(psutil.NoSuchProcess):
            proc = psutil.Process(ref["pid"])
            if (proc.create_time() == ref.get("born") and proc.is_running()
                    and proc.status() != psutil.STATUS_ZOMBIE):
                return proc
    return None


def begin_restart(folder, generation):
    """Write intent first. The existing state and cancel marker belong to the old generation."""
    save(folder / "restart.pending.json", {
        "generation": generation, "previous": worker_ref(folder), "state": read_json(folder / "state.json"),
        "created": time.time(),
    })


def reconcile_restart(folder):
    """Called with the project lock held, never while a worker of either generation is active."""
    marker = folder / "restart.pending.json"
    if not marker.exists() or active_process(folder):
        return
    entry = read_json(marker)
    generation = entry["generation"]
    if not re.fullmatch("[0-9a-f]{32}", generation):
        raise ValueError("Invalid restart generation.")
    ref = worker_ref(folder)
    if ref and ref != entry["previous"] and ref.get("generation") != generation:
        raise ValueError("Restart record belongs to another worker.")
    archive, run = folder / ("interrupted-" + generation), folder / "run"
    if archive.exists():
        require_plain(archive)
        if run.exists():
            # The new pipeline may already have issued calls. Never rewind its usage.
            require_plain(run)
            if read_json(folder / "state.json").get("generation") != generation:
                raise ValueError("Ambiguous restart ownership.")
            marker.unlink()
            return
        if (archive / "cancel").exists():
            if (folder / "cancel").exists():
                raise ValueError("Conflicting cancellation markers.")
            (archive / "cancel").rename(folder / "cancel")
        archive.rename(run)
    require_plain(run)
    # Idempotent if interrupted between restoring the original tree and the final unlink.
    save(folder / "state.json", entry["state"])
    save(folder / "worker.json", entry["previous"])
    marker.unlink()


def assessment_reply_path(folder, generation, turn):
    if (type(generation) is not str or not re.fullmatch(r"[a-f0-9]{32}", generation)
            or type(turn) is not int or not 1 <= turn <= 24):
        raise ValueError("Invalid assessment reply identity.")
    return folder / f"assessment-reply-{generation}-{turn}.json"


def _assessment_text(text):
    # The displayed card must preserve the exact validated proposal. Reject
    # malformed/control text rather than silently changing the user's scope.
    if (type(text) is not str or not text.strip() or len(text.encode("utf-8")) > 32768
            or any(not (c.isprintable() or c in "\n\t") for c in text)):
        raise ValueError("Invalid bounded consultation text.")
    return text


def assessment_card(folder, generation, turn):
    """Read only the current, rendered consultation scope/question, never raw role artifacts.

    Bind the exact displayed text to the broker's receipt and project generation.
    No source identity, private capability, paths, ledger IDs or other state
    fields are part of this browser projection.
    """
    from ._artifact_io import read_artifact_bytes
    from .contracts.common import canonical_sha256
    from .contracts.consultation import render_consultation_offer
    from .broker.dto import ConsultationStep
    from .model_lab.design_agreement import _checked_envelope
    import json

    assessment_reply_path(folder, generation, turn)
    if worker_ref(folder).get("generation") != generation:
        raise ValueError("Assessment consultation generation changed.")
    directory = folder / "run" / "02_consultation"
    for path in (folder, directory.parent, directory):
        require_plain(path)
    transcript = json.loads(read_artifact_bytes(directory / "transcript.json", limit=2_000_000))
    receipt = json.loads(read_artifact_bytes(directory / "consultation_receipt.json", limit=16_000_000))
    if (type(transcript) is not list or len(transcript) != 2 * turn
            or type(receipt) is not dict or receipt.get("customer_source") != "human"
            or receipt.get("handoff_accepted") is not False
            or receipt.get("transcript_prefix_sha256") != canonical_sha256(transcript)
            or receipt.get("customer_turn_hashes") != [canonical_sha256(t) for t in transcript[::2]]
            or type(receipt.get("calls")) is not list or len(receipt["calls"]) != turn):
        raise ValueError("Assessment consultation transcript differs from its receipt.")
    last, call = transcript[-1], receipt["calls"][-1]
    if (type(last) is not dict or last.get("role") != "consultation"
            or last.get("turn_id") != f"consultation-{turn}"
            or call.get("consultation_turn_id") != last["turn_id"]
            or type(call.get("receipt_sha256")) is not str):
        raise ValueError("Assessment consultation turn differs from its receipt.")
    envelope = _checked_envelope(call, "consultation")
    action, payload = envelope.get("action"), envelope.get("payload")
    if action not in ("ask_questions", "propose_scope_adjustment"):
        raise ValueError("No pending assessment consultation question.")
    # Same schema and renderer the normal pipeline used. Do not expose the
    # underlying envelope or any free-form worker state as public metadata.
    ConsultationStep.model_validate({"action": action, "payload": payload})
    kind = "scope_offer" if action == "propose_scope_adjustment" else "question"
    shown = render_consultation_offer(payload) if kind == "scope_offer" else "\n".join(payload["questions"])
    if shown != last.get("text"):
        raise ValueError("Displayed assessment consultation text changed.")
    public = {"generation": generation, "turn": turn, "kind": kind, "text": _assessment_text(shown)}
    return {**public, "card_sha256": canonical_sha256({
        "schema_version": "assessment-consultation-card.v1", "project": folder.name,
        "transcript_sha256": receipt["transcript_prefix_sha256"], "receipt_sha256": call["receipt_sha256"],
        **public,
    })}


def assessment_reply_record(card, text):
    """Bind an authored answer using stock exact acceptance/revision semantics."""
    from .contracts.consultation import explicit_acceptance
    from .broker.consultation_intent import stop_command

    text = _assessment_text(text.strip())
    # A reply to a clarification is never scope acceptance. For a displayed
    # offer this is the exact stock _customer_reply classification, not a
    # semantic guess or automatic research approval.
    choice = None
    if card["kind"] == "scope_offer":
        choice = ("accept" if explicit_acceptance(text) else
                  "keep_original" if text == "원안 유지" else
                  "decline" if stop_command(text) else "revise")
    return {"schema_version": "assessment-consultation-reply.v1",
            "generation": card["generation"], "turn": card["turn"],
            "card_sha256": card["card_sha256"], "choice": choice, "text": text}


def current_assessment_card(folder, state):
    """Find a current verified waiting turn, or fail closed."""
    card = assessment_card(folder, state.get("generation"), state.get("turn"))
    if (state.get("status") != "waiting" or state.get("assessment_card_sha256") != card["card_sha256"]
            or state.get("offer") is not (card["kind"] == "scope_offer")):
        raise ValueError("Assessment consultation is not waiting for this exact card.")
    path = assessment_reply_path(folder, card["generation"], card["turn"])
    if path.exists() or path.is_symlink():
        raise ValueError("Assessment consultation answer already recorded.")
    return card
