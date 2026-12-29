"""Loopback-only Studio. The browser controls a local harness, never a shell."""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from contextlib import contextmanager, suppress
from functools import lru_cache
from importlib import import_module
from typing import Literal

import psutil
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from . import _dashboard, studio_desktop as desktop, studio_lifecycle as lifecycle
from ._append_ledger import ledger_lock
from ._artifact_io import ArtifactIntegrityError, read_artifact_bytes, read_json, require_plain, write_atomic_bytes
from .model_lab.declarative_limits import MAX_DATA_BYTES
from .paths import project_root
from .studio_connection import Connection
from .studio_data import build_config, prepare_data
from .studio_progress import Uploads


class Settings(BaseModel):
    provider: str = Field(pattern="^(openai|codex-cli)$")
    model: str = Field(default="", pattern=r"^(?:[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127})?$")
    effort: str = Field(default="", pattern="^[a-z]{0,24}$")
    key: SecretStr = Field(default=SecretStr(""), max_length=1024)
    save: bool = False


class DotDevStart(BaseModel):
    """Explicit, per-project diagnostics. Never a saved provider connection."""
    model_config = ConfigDict(extra="forbid")
    provider: Literal["dot-dev-mailbox"]
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
    effort: str
    max_calls: int = Field(strict=True, ge=1, le=24)
    max_response_bytes: int = Field(strict=True, ge=1024, le=2_000_000)
    execution_kind: Literal["kitchen", "trusted_declarative_dev"] = "kitchen"


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft: str
    name: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1)
    options: dict | None = None
    research_mode: str = Field(default="guided", pattern="^(guided|team|legacy)$")
    max_tokens: int | None = Field(default=None, ge=10000, le=2**53 - 1)
    max_seconds: int | None = Field(default=None, ge=60, le=2**53 - 1)
    input_price: float | None = Field(default=None, ge=0, le=100000)
    output_price: float | None = Field(default=None, ge=0, le=100000)
    consent: bool
    public_research: bool = Field(default=False, strict=True)
    search_only: bool = Field(default=False, strict=True)
    dot_dev: DotDevStart | None = None
    assessment_handle: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$", strict=True)

    @model_validator(mode="before")
    @classmethod
    def assessment_consent_is_explicit(cls, value):
        if isinstance(value, dict) and value.get("assessment_handle") is not None and type(value.get("consent")) is not bool:
            raise ValueError("Prospective assessment requires an explicit consent value.")
        return value


class CombinedStart(BaseModel):
    """Browser requests one host-approved metadata card, never a source body."""
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=4000)
    research_mode: str = Field(pattern="^(guided|team|legacy)$")
    consent: bool


def assessment_scope_sha256(message: str, research_mode: str) -> str:
    """Canonical browser goal to match a separately approved host scope.

    Display name is not research authority. Never accept a caller-provided
    digest in place of the independently approved actual goal and mode.
    """
    from .contracts.common import canonical_sha256
    if (type(message) is not str or not message.strip() or type(research_mode) is not str
            or research_mode not in {"guided", "team", "legacy"}):
        raise ValueError("Invalid prospective assessment scope.")
    return canonical_sha256({"schema_version": "studio-assessment-scope.v1", "goal": message.strip(),
                             "research_mode": research_mode})


def _is_assessment(meta):
    return (meta.get("assessment_mode") is True
            or meta.get("execution_kind") == "trusted_declarative_assessment"
            or meta.get("provider") == "dot-assessment-research-mailbox")


def _is_temporal_assessment(meta):
    return (meta.get("temporal_fixture") is True and meta.get("assessment_mode") is True
            and meta.get("execution_kind") == "trusted_temporal_fixture_assessment"
            and meta.get("provider") == "dot-temporal-research-mailbox")


def _is_native_loop(meta):
    return (meta.get("assessment_mode") is True
            and meta.get("native_loop_version") == "studio-native-research-loop.v2"
            and meta.get("execution_kind") == "trusted_native_loop_assessment"
            and meta.get("provider") == "dot-native-loop-mailbox")


def _is_bundle_assessment(meta):
    return (meta.get("bundle_assessment") is True and meta.get("assessment_mode") is True
            and meta.get("execution_kind") == "trusted_bundle_assessment"
            and meta.get("provider") == "dot-bundle-native-mailbox")


def _is_equivalence_assessment(meta):
    return (meta.get("equivalence_assessment") is True and meta.get("assessment_mode") is True
            and meta.get("execution_kind") == "trusted_equivalence_assessment"
            and meta.get("provider") == "dot-equivalence-research-mailbox")


def _is_archive_assessment(meta):
    return (meta.get("archive_assessment") is True and meta.get("assessment_mode") is True
            and meta.get("execution_kind") == "trusted_archive_assessment"
            and meta.get("provider") == "dot-archive-research-mailbox")


def _dot_dev_settings(body: Start, profile: dict):
    """Validate the app's explicit DEV-only launch before claiming the draft."""
    if body.dot_dev is None:
        return None
    from .broker.codex_transport import CODEX_EFFORTS

    mode = body.dot_dev
    if os.environ.get("HARNESS_STUDIO_DOT_DEV_MAILBOX") != "1":
        raise ValueError("Dot DEV 실행은 관리자가 명시적으로 켠 경우에만 가능합니다.")
    if (not body.search_only or body.public_research or body.max_tokens is not None
            or body.max_seconds is None or not 60 <= body.max_seconds <= 1800
            or body.input_price is not None or body.output_price is not None
            or profile.get("tables")
            or set(body.options or {}) - {"mode", "id", "group", "origin", "settled", "lag"}
            or mode.model.lower().startswith("sk-") or mode.model == "codex-default"
            or mode.effort not in CODEX_EFFORTS):
        raise ValueError("Dot DEV는 명시적 모델·추론 설정, 호출·시간 한도와 단일 개발 자료만 사용합니다. 공식 평가와 외부 자료는 사용할 수 없습니다.")
    return {**mode.model_dump(), "max_seconds": body.max_seconds, "dev_only": True,
            "allow_brief_effort": False}


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn: int = Field(ge=1)
    text: str = Field(min_length=1)

    generation: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$", strict=True)
    card_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$", strict=True)

    @model_validator(mode="before")
    @classmethod
    def explicit_assessment_reply(cls, value):
        if isinstance(value, dict) and ("generation" in value or "card_sha256" in value):
            if (type(value.get("generation")) is not str or type(value.get("card_sha256")) is not str
                    or type(value.get("turn")) is not int or type(value.get("text")) is not str):
                raise ValueError("Assessment reply requires both exact card identifiers and authored text.")
        return value


def _save(path, value):
    write_atomic_bytes(path, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def _get(path, default):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _checked(base, name):
    if not re.fullmatch("[a-f0-9]{32}", name) or not (base / name).is_dir() or (
        base / name
    ).resolve() != base.resolve() / name:
        raise HTTPException(404, "프로젝트를 찾지 못했습니다.")
    return base / name


def _draft_data(profile):
    return "sources" if profile.get("tables") else desktop.input_name(profile)


def _input_files(folder, profile):
    data = folder / _draft_data(profile)
    require_plain(data)
    if not profile.get("tables"):
        return [data]
    files = [data / desktop.source_name(i, table) for i, table in enumerate(profile["tables"])]
    for path in files:
        require_plain(path)
    return files


def _discard_draft(draft):
    profile = read_json(draft / "profile.json")
    for path in _input_files(draft, profile):
        path.unlink()
    if profile.get("tables"):
        (draft / "sources").rmdir()
    (draft / "profile.json").unlink()
    draft.rmdir()


def _ingest(files: list[UploadFile], temp: Path, *, native=False, prediction=False):
    if prediction and any(not f.size for f in files):
        raise HTTPException(400, "예측할 파일에 데이터가 없습니다.")
    if not prediction and (any(not f.size for f in files) or sum(f.size for f in files) > 70_000_000):
        raise HTTPException(400, "빈 파일은 제외하고 합계 70MB 이하로 선택하세요.")
    sources = []
    for index, file in enumerate(files):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".xlsx", ".csv"}:
            raise HTTPException(400, "CSV 또는 Excel(.xlsx) 파일을 선택하세요.")
        # Client paths are display metadata only, including for duplicate basenames.
        source = temp / f"source-{index}{suffix}"
        with source.open("xb") as target:
            shutil.copyfileobj(file.file, target)
        sources.append(source)
    try:
        if prediction:
            return desktop.prepare_selected(sources, temp)
        return desktop.prepare_upload(sources, temp, desktop=native)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


def _launch(folder, settings):
    # Credentials travel once by pipe. Never put them on the command line or in a project.
    env = {k: v for k, v in os.environ.items() if k.upper() != "OPENAI_API_KEY"}
    process = subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", "-m", "harness.studio_worker", str(folder)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        with process.stdin as pipe:
            # The child cannot see credentials or start work until a durable PID/birth binding exists.
            lifecycle.register(folder, process.pid, settings["generation"])
            pipe.write(json.dumps(settings).encode() + b"\n")
    except (OSError, psutil.Error, ValueError):
        with suppress(OSError):
            process.terminate()
        process.wait()
        raise
    return process


def _start_worker(folder, settings, generation):
    process = _launch(folder, {**settings, "generation": generation})
    # In-process test/embedded hosts can also supply a launcher with an already running PID.
    if lifecycle.worker_ref(folder).get("generation") != generation:
        lifecycle.register(folder, process.pid, generation)
    return process


_process = lifecycle.active_process


def _stop(folder):
    # Let the worker end between requests. A cancelled training job must not keep spending.
    proc = _process(folder)
    if not proc or not (folder / "cancel").exists():
        return
    time.sleep(2)
    if not proc.is_running():
        return
    with suppress(psutil.Error):
        # The separately spawned assessment child is identified by its
        # host-registered exact PID/birth/generation; ordinary workers retain
        # the existing command-line validation.
        ref = lifecycle.worker_ref(folder)
        assessment_child = (_is_assessment(read_json(folder / "meta.json"))
                            and ref.get("kind") == "assessment"
                            and ref.get("pid") == proc.pid and ref.get("born") == proc.create_time()
                            and ref.get("generation") == read_json(folder / "state.json").get("generation"))
        if not assessment_child and not any("harness.studio_worker" in p.cmdline() for p in [proc, *proc.children()]):
            return
        tree = [*reversed(proc.children(recursive=True)), proc]
        for child in tree:
            with suppress(psutil.Error):
                child.terminate()
        _, alive = psutil.wait_procs(tree, timeout=3)
        for child in alive:
            with suppress(psutil.Error):
                child.kill()


def _status(folder):
    meta = read_json(folder / "meta.json")
    state = _get(folder / "state.json", {"status": "running", "messages": [], "tokens": 0})
    if state["status"] in ("running", "waiting"):
        if (folder / "cancel").exists():
            state.update(status="cancelled", offer=False)
        elif (meta.get("resume_contract") or (folder / "worker.json").exists()) and not _process(folder):
            state.update(status="failed", offer=False, error="실행 프로세스가 종료됐습니다. 자료와 설정을 확인하고 다시 시작하세요.")
        elif state["status"] == "waiting":
            if _is_assessment(meta):
                with suppress(ValueError, KeyError, TypeError):
                    path = lifecycle.assessment_reply_path(folder, state["generation"], state["turn"])
                    if path.exists() or path.is_symlink():
                        state.update(status="running", offer=False)
            elif (folder / f"reply-{state['turn']}.json").exists():
                state.update(status="running", offer=False)
    return meta, state


def _registered_study(folder, prefix):
    """Bind a restart to this project's first registered design, even after a failed retry."""
    from .model_lab.design_agreement import _checked_envelope
    from .model_lab.referee import registered_recipe

    partition = prefix["partition"]
    modeling = _get(folder / "run/05_splits/modeling_partition.json", partition)
    recipe = registered_recipe({partition.get("holdout_identity_sha256"), partition["holdout_sha256"], modeling["holdout_sha256"]},
                               modeling["development_sha256"])
    if recipe is None:
        return None
    for run in (folder / "run", *folder.glob("interrupted-*")):
        if run.name != "run" and not re.fullmatch("interrupted-[0-9a-f]{32}", run.name):
            continue
        require_plain(run)
        splits = run / "05_splits"
        if not splits.exists():
            continue
        require_plain(splits)
        if _get(splits / "recipe.json", None) != recipe:
            continue
        for directory in ("02_consultation", "03_ontology"):
            require_plain(run / directory)
        if (read_json(splits / "data_partition.json") != partition
                or read_json(run / "02_consultation/design_agreement.json") != prefix["agreement"]):
            continue
        ontology = run / "03_ontology"
        before = ontology / "before_review.json"
        original = _checked_envelope(read_json(before), "ontology") if before.exists() else None
        if prefix.get("prior_ontology") != original:
            continue
        proposal = _checked_envelope(read_json(ontology / "ontology_receipt.json"), "ontology")
        if proposal["action"] != "propose_ontology":
            continue
        return {"ontology": proposal, "plan": read_json(splits / "split_plan.json"),
                "contract": read_json(splits / "execution_contract.json"), "recipe": recipe}
    raise ValueError("Missing matching registered research in this project.")


def _consultation_checkpoint(folder, meta, state):
    """Resume a verified interview or restart accepted research before confirmation."""
    from .studio_grouped_preview import INTENT, BOUND, FROZEN
    if _is_assessment(meta) or meta.get("dev_only") is True or meta.get("provider") == "dot-dev-mailbox":
        return None
    if any((folder / marker).exists() for marker in (INTENT, BOUND, FROZEN)):
        return None
    if meta.get("resume_contract") != lifecycle.resume_contract():
        return None
    cancelled = state["status"] == "cancelled"
    if (state["status"] not in {"failed", "completed", "cancelled"} or cancelled != (folder / "cancel").exists()
            or meta.get("id") != folder.name or (folder / f"reply-{state['turn'] + 1}.json").exists()):
        return None
    from .contracts.common import canonical_sha256
    from .model_lab.design_agreement import _checked_envelope

    run = folder / "run"
    consult = run / "02_consultation"
    ontology = run / "03_ontology"
    blocked = state["status"] == "completed"
    restarting = not blocked and (consult / "design_agreement.json").exists()
    reviewing = blocked or restarting
    for directory in (folder, run, consult, run / "01_profile", run / "05_splits"):
        require_plain(directory)
    summary = read_json(run / "pipeline_summary.json")
    step = summary["stages"].get("intake", {})
    design = run / "07_design_run"
    resume_design = False
    can_skip_comparisons = False
    # A skipped stage is not by itself a score. The design/journal checks below still
    # forbid any confirmed, frozen or selected candidate and any untrusted stage.
    holdout = summary["stages"].get("holdout")
    if (holdout is not None and not (holdout.get("status") == "completed"
            and holdout.get("evaluation_status") == "skipped"
            and summary.get("holdout", {}).get("status") == "skipped"
            and not holdout.get("receipt"))) or (design.exists() and not restarting):
        return None
    ended = state.get("ended")
    design_step = summary["stages"].get("design_run", {})
    retry_initial_transport = (
        not cancelled and bool(ended) and state["status"] == "failed"
        and summary["status"] == "transport_failed" and design_step.get("status") == "completed"
        and design_step.get("outcome") == "transport_failed"
        and holdout is not None
        and summary.get("holdout") == {"status": "skipped",
                                       "reason": "disabled" if meta.get("search_only") else "transport_failed"}
        and "alternative_research" not in summary["stages"]
        and bool(meta.get("model")) and meta["model"] != "codex-default"
    )
    if restarting:
        if ((summary["status"] not in {"running", "failed"} and not retry_initial_transport)
                or (summary.get("holdout") or {}).get("status") not in (None, "skipped")):
            return None
        if design.exists():
            require_plain(design)
            journal = read_json(design / "orchestration_state.json")
            if (journal["confirmation"] is not None or journal["selected_bundle_id"] is not None
                    or journal["phase"] in {"CONFIRM_ONCE", "FREEZE"}
                    or any((design / name).exists() for name in (
                        "confirmation", "rule_evaluation", "ready_for_holdout.json"))
                    or (design / "design_result.json").exists() != retry_initial_transport):
                return None
            if (retry_initial_transport or (not ended and summary["status"] == "running" and design_step.get("status") == "running")
                    or design_step.get("error_type") == "MemoryError"):
                from .model_lab import referee
                from .model_lab.orchestration.journal import read_design_journal

                events = design / "design_journal.jsonl"
                require_plain(events)
                saved, _ = read_design_journal(events)
                if (not saved or saved.get("confirmation") is not None or saved.get("selected_bundle_id")
                        or (not retry_initial_transport
                            and saved["phase"] in {"CONFIRM_ONCE", "FREEZE", "FAILED", "DONE", "STOPPED"})):
                    return None
                if retry_initial_transport:
                    from hashlib import sha256

                    from .broker.release import autonomous_model_design_instruction
                    from .pipeline import retryable_initial_transport
                    from .report_recovery import report_inputs

                    result = read_json(design / "design_result.json")
                    instruction = autonomous_model_design_instruction(project_root() / "prompts")
                    if (sha256(instruction.encode()).hexdigest() != saved["binding"]["instruction"]
                            or saved != journal or not retryable_initial_transport(saved)
                            or result.get("status") != "transport_failed"
                            or result.get("transport_status") != saved["transport_status"]
                            or design_step.get("transport_status") != saved["transport_status"]
                            or design_step.get("report_inputs") != report_inputs(run, summary)):
                        return None
                resume_design = saved["binding"]["engine"] == referee._engine_digest()
        if not ended:
            ended = require_plain(folder / ("cancel" if cancelled else "state.json")).st_mtime
    elif not ended or cancelled:
        return None
    elif blocked:
        if (summary["status"] != "blocked_needs_data" or step.get("status") != "completed"
                or summary.get("holdout") != {"status": "skipped", "reason": "blocked_needs_data"}
                or (ontology / "before_review.json").exists() or (run / "04_package").exists()):
            return None
        require_plain(ontology)
    elif (summary["status"] != "failed" or step.get("status") != "failed"
          or step.get("error_type") not in {"BrokerError", "TransportFailure"}
          or (consult / "design_agreement.json").exists() or ontology.exists()):
        return None
    receipt = read_json(consult / "consultation_receipt.json")
    turns = read_json(consult / "transcript.json")
    calls = receipt["calls"]
    if (receipt.get("handoff_accepted") is not reviewing or receipt.get("customer_source") != "human"
            or receipt["transcript_prefix_sha256"] != canonical_sha256(turns)
            or receipt["customer_turn_hashes"] != [canonical_sha256(t) for t in turns[::2]]):
        return None
    profile = read_json(run / "01_profile/source_profile.json")
    prefix = dict(partition=read_json(run / "05_splits/data_partition.json"), profile_sha256=canonical_sha256(profile))
    if reviewing:
        from ._pipeline_intake import _prepared_agreement

        agreement = _prepared_agreement(read_json(consult / "design_agreement.json"))
        if (agreement["transcript"] != turns or agreement["consultation_receipt"] != receipt
                or agreement["source_profile"] != profile or not turns
                or (turns[-1].get("scope_response") or {}).get("choice") != "accept"
                or agreement["handoff"]["recommended_track"] not in {"predictive_modeling", "reframed_prediction"}):
            return None
        # Recompute all research decisions. Only the original concerns, if any,
        # may be passed back to the ontology agent.
        first = ontology / ("before_review.json" if restarting else "ontology_receipt.json")
        prior = None
        if blocked or first.exists():
            require_plain(ontology)
            prior = _checked_envelope(read_json(first), "ontology")
            if prior["action"] not in {"request_clarification", "propose_ontology"}:
                return None
        prefix.update(agreement=agreement, prior_ontology=prior)
        if restarting and (registration := _registered_study(folder, prefix)):
            prefix["registration"] = registration
            if resume_design and read_json(run / "05_splits/recipe.json") == registration["recipe"]:
                prefix["resume_design"] = canonical_sha256(saved)
                can_skip_comparisons = any(trial["status"] == "pending"
                                           for trial in saved["research"].get("comparisons", ()))
    else:
        if (len(turns) != 2 * len(calls) + 1 or len(calls) > state["turn"]
                or any(t["role"] != "customer" or t.get("scope_response") for t in turns[::2])):
            return None
        for turn, call in zip(turns[1::2], calls, strict=True):
            envelope = _checked_envelope(call, "consultation")
            if (envelope["action"] != "ask_questions" or turn["role"] != "consultation"
                    or turn["turn_id"] != call["consultation_turn_id"]
                    or turn["text"] != "\n".join(envelope["payload"]["questions"])):
                return None
        prefix.update(turns=turns, calls=calls)
    if retry_initial_transport and not prefix.get("resume_design"):
        return None  # No matching current registration and validated checkpoint.
    from ._llm_usage import settled_usage

    attempts = [json.loads(line) for line in read_artifact_bytes(run / "llm_attempts.jsonl").splitlines()]
    allowed = {"intake", "design_splits", "search_eda", "design_run"} if restarting else {"intake"}
    if ((not restarting and len(attempts) != step["llm_usage"]["calls"])
            or any(a["stage"] not in allowed for a in attempts) or not settled_usage(state, attempts)):
        return None
    if retry_initial_transport:
        spent = max(0., ended - state["started"] - state["waited_seconds"])
        if (not attempts or attempts[-1]["stage"] != "design_run" or attempts[-1]["role"] != "model_design"
                or attempts[-1]["transport_status"] != saved["transport_status"]
                or (meta.get("max_seconds") is not None and spent >= meta["max_seconds"])
                or (meta.get("max_tokens") is not None and state["tokens"] >= meta["max_tokens"])):
            return None
        prefix["retry_initial_transport"] = True
    progress = {k: state[k] for k in ("turn", "messages", "started", "tokens", "waited_seconds", "review",
                                       "recoveries", "worker_recoveries") if k in state}
    progress["waited_seconds"] += max(0, time.time() - ended)
    if restarting:
        attempts = [dict(a, previous_run=True) for a in attempts]
    return dict(progress=progress, prefix=prefix, attempts=attempts, can_skip_comparisons=can_skip_comparisons)


def _recovery_event(folder, meta, state, prior):
    """Only retry verified work before any private evaluation, once per advance."""
    raw = read_json(folder / "state.json")
    diagnostic = raw.get("diagnostic") or {}
    memory = diagnostic.get("memory_exhausted") is True or diagnostic.get("kind") == "MemoryError"
    if (state["status"] != "failed" or raw.get("llm_in_flight") or "agreement" not in prior["prefix"]
            or not (memory or raw["status"] == "running") or (folder / "cancel").exists()):
        return None
    spent = time.time() - state["started"] - state["waited_seconds"]
    if ((meta.get("max_seconds") is not None and spent >= meta["max_seconds"])
            or (meta.get("max_tokens") is not None and state["tokens"] >= meta["max_tokens"])):
        return None
    run = folder / "run"
    steps = read_json(run / "pipeline_summary.json")["stages"]
    stage = next((name for name, step in steps.items() if step["status"] in {"running", "failed"}), None)
    if stage not in {"intake", "build_package", "design_splits", "search_eda", "design_run"}:
        return None
    completed = 0
    if (run / "07_design_run").exists():
        if not prior["prefix"].get("resume_design"):
            return None
        journal = read_json(run / "07_design_run/orchestration_state.json")
        completed = sum(entry["evaluation_status"] == "completed"
                        for key in ("candidates", "screened_candidates") for entry in journal.get(key, []))
    if any(e["stage"] == stage and e["completed"] >= completed for e in state.get("worker_recoveries", [])):
        return None
    return dict(reason="memory" if memory else "worker_exit", stage=stage, completed=completed)


def _resume_project(folder, settings, *, skip_remaining_comparisons=False, automatic=False):
    with ledger_lock(folder / "supervisor"):
        lifecycle.reconcile_restart(folder)
        return _restart(folder, settings, skip_remaining_comparisons, automatic)


def _restart(folder, settings, skip_remaining_comparisons, automatic):
    meta, state = _status(folder)
    if _process(folder) or not (prior := _consultation_checkpoint(folder, meta, state)):
        raise ValueError("지금은 이 상담을 이어서 진행할 수 없어요.")
    if settings["provider"] != meta["provider"] or settings["model"] != meta["model"]:
        raise ValueError("기존 상담에서 사용한 AI 계정 종류와 모델을 선택해 주세요.")
    if automatic:
        event = _recovery_event(folder, meta, state, prior)
        if not event:
            raise ValueError("안전하게 자동 복구할 수 있는 지점이 없습니다.")
        prior["progress"].update(waited_seconds=state["waited_seconds"],
                                 recoveries=state.get("recoveries", 0) + 1,
                                 worker_recoveries=[*state.get("worker_recoveries", []), event])
    if skip_remaining_comparisons:
        if not prior["can_skip_comparisons"]:
            raise ValueError("추가 비교 중 중단된 연구만 최종 평가로 이어갈 수 있어요.")
        prior["prefix"]["skip_remaining_comparisons"] = True
    require_plain(folder / desktop.input_name(meta["profile"]))
    # The pipeline only writes to a fresh directory. Retain the failed run and
    # its original usage and evidence alongside the new one for diagnosis.
    run = folder / "run"
    generation = uuid.uuid4().hex
    archive = folder / ("interrupted-" + generation)
    if run.resolve().parent != folder.resolve() or archive.resolve().parent != folder.resolve():
        raise ValueError("저장된 프로젝트 경로를 확인해 주세요.")
    lifecycle.begin_restart(folder, generation)
    try:
        run.rename(archive)
        if state["status"] == "cancelled":
            (folder / "cancel").rename(archive / "cancel")
        if prior["prefix"].get("resume_design"):
            prior["prefix"]["design_archive"] = archive.name
        _save(archive / "studio_state.json", state)
        _save(folder / "state.json", dict(prior["progress"], status="running", offer=False, error="", ended=None))
        return _start_worker(folder, {**settings, "effort": meta.get("effort", ""), "prior_intake": prior}, generation)
    except Exception:
        lifecycle.reconcile_restart(folder)
        raise


def _experiments(run, snapshot):
    """Expose comparable Search scores, never generated code or evaluation rows."""
    if "design_run" not in snapshot.get("stages", {}):
        return []
    state = _get(run / "07_design_run/orchestration_state.json", {})
    if state.get("execution_kind") == "trusted_declarative_dev":
        from .model_lab.declarative_dev_evidence import measured_dev_rows
        from .model_lab.orchestration.journal import read_design_journal

        journal = run / "07_design_run/design_journal.jsonl"
        if journal.is_file():
            try:
                state, _ = read_design_journal(journal)
            except (OSError, ValueError):
                return []  # May be a concurrent append; do not substitute unverified scores.
        return [{"number": index, "family": row.get("estimator_id") or row["rule_id"], "measurement_kind": row["measurement_kind"], "metric": row["metric_id"],
                 "score": row["mean_score"], "qualified": False, "selected": False,
                 "development_measured": True, "fold_count": row["fold_count"],
                 "search_rows": row["search_rows"], "worst_score": row["worst_score"],
                 "feature_count": row["feature_count"], "parameters": row["parameters"],
                 **({"training_objective": row["training_objective"]} if "training_objective" in row else {})}
                for index, row in enumerate(measured_dev_rows(state), 1)]
    trials = []
    for index, row in enumerate(state.get("candidates", []), 1):
        search = row.get("search") or {}
        name = search.get("primary_metric")
        value = (search.get("metrics") or {}).get(name)
        if not name or type(value) not in (float, int) or not math.isfinite(value):
            continue
        trials.append({"number": index, "family": row.get("family_id") or "custom",
                       "metric": name, "score": value, "qualified": search.get("search_qualified") is True,
                       "selected": row.get("bundle_id") == state.get("selected_bundle_id")})
        failures = (search.get("leakage_check") or {}).get("failed_checks", [])
        if any(item.get("reason_code") in ("kitchen_timeout", "kitchen_timeout_or_resource_limit")
               for item in failures):
            trials[-1]["incomplete_check"] = True
    return trials


@lru_cache(maxsize=16)
def _column_coverage(path, modified_ns):
    """Cache the small display summary across event polls, keyed by the profile revision."""
    table, = read_json(path)["tables"]
    rows, columns = table["rows"], table["columns"]
    if table["table_id"] != "input" or type(rows) is not int or rows <= 0 or not columns:
        return None
    missing = []
    for column in columns:
        name, rate = column["name"], column["missing_rate"]
        if not isinstance(name, str) or type(rate) not in (float, int) or not 0 <= rate <= 1:
            return None
        if rate:
            missing.append({"name": name, "rate": rate})
    missing.sort(key=lambda item: item["rate"], reverse=True)
    return {"rows": rows, "columns": len(columns), "missing": missing}


_DEV_TERMINAL = "development_report_completed"
_DEV_FORMATS = ("development_report", "development_markdown")


def _assessment_details(meta, state, *, folder=None, verified_publication=None, verified_development=None):
    """Public assessment dialogue and independently verified publication.

    A worker assertion or filename is never an evaluator result. Only the
    host-owned receipt-only publication service may project verified measured
    aggregate evidence, with synthetic results explicitly distinct.
    """
    worker_status = state.get("status", "failed")
    if type(worker_status) is not str or worker_status not in {"running", "waiting", "completed", "failed", "cancelled", _DEV_TERMINAL}:
        worker_status = "failed"
    # The legacy UI's completed status means the study is complete. Keep an
    # unverified terminal worker separate; its own completed flag is not proof.
    status = "failed" if worker_status in ("completed", _DEV_TERMINAL) else worker_status
    assessment_status = {"completed": "worker_ended_unverified", "failed": "launch_or_worker_failed",
                         _DEV_TERMINAL: "development_report_unverified",
                         "cancelled": "cancelled_unverified"}.get(worker_status, "admitted_pending_verification")
    public = {name: meta[name] for name in ("id", "name", "filename", "message", "created", "research_mode", "model",
        "effort", "max_calls", "max_seconds", "max_response_bytes", "final_capable") if name in meta}
    # A combined worker debits pre-admission calls before launch. The stored
    # max_calls/max_seconds are the remaining internal bounds; show the
    # original approved totals only for the explicitly recorded host mode.
    total_calls, admission_calls, total_seconds = (meta.get(k) for k in
        ("combined_total_calls","combined_admission_calls","combined_total_seconds"))
    if (type(total_calls) is int and type(admission_calls) is int
            and 1 <= admission_calls <= 3 and admission_calls < total_calls <= 24
            and meta.get("max_calls") == total_calls-admission_calls
            and type(total_seconds) in (int,float) and math.isfinite(total_seconds)
            and 60 <= total_seconds <= 1800):
        public.update(max_calls=total_calls, max_seconds=total_seconds, combined_admission_calls=admission_calls)
    profile = meta.get("profile", {})
    public["profile"] = {name: profile[name] for name in ("id", "filename", "columns", "rows", "warnings", "dates", "ids")
                         if name in profile}
    from .studio_worker import (public_assessment_failure, public_assessment_stage,
                               public_assessment_stage_label, public_assessment_stop)
    failure = (public_assessment_failure(state.get("diagnostic"))
               if worker_status in ("failed", "cancelled") else None)
    stage = public_assessment_stage(state.get("assessment_stage"))
    if failure is not None:
        stage = failure["stage"]
    stop = public_assessment_stop(state) if worker_status == "failed" else None
    if worker_status == "failed" and _is_archive_assessment(meta):
        from .archive_progress import public_archive_freeze_stop
        stop = public_archive_freeze_stop(state) or stop
    if (stop is not None and failure is not None
            and (failure["stage"] != stop["stage"] or failure["kind"] not in ("_Stopped", "_BudgetExhausted"))):
        # Do not disguise a technical exception as a prior research decision.
        stop = None
    error = ("개발 보고서 기록을 검증하지 못해 표시하지 않습니다." if worker_status == _DEV_TERMINAL else
             "실행은 끝났지만 검증된 평가 결과는 아직 없습니다." if worker_status == "completed" else
             "평가 작업을 시작하거나 확인하지 못했습니다. 이미 사용한 실행 권한은 다시 쓰지 않아요." if status == "failed" else "")
    if stop is not None:
        assessment_status, error = stop["status"], stop["message"]
    elif worker_status == "failed" and public_assessment_stage_label(stage) is not None:
        error = (f"{public_assessment_stage_label(stage)} 단계에서 작업이 중단됐어요. "
                 "이미 사용한 실행 권한은 다시 쓰지 않아요.")
    # The only model-authored browser message is the exact displayed question
    # reconstructed from the current verified consultation receipt. Never merge
    # arbitrary worker state or expose a private claim or source locator.
    goal = public.get("message", "")
    messages = [{"role": "user", "text": goal}] if goal else []
    card = None
    if worker_status == "waiting" and folder is not None:
        with suppress(OSError, ArtifactIntegrityError, ValueError, TypeError, KeyError, AttributeError):
            card = lifecycle.current_assessment_card(folder, state)
        if card is not None:
            messages.append({"role": "assistant", "text": card["text"]})
            assessment_status = "consultation_waiting"
        else:
            # Do not make a malformed or stale card actionable.
            status, assessment_status = "running", "consultation_card_unverified"
    view = {**public, "provider": "dot-assessment-research-mailbox", "execution_kind": "trusted_declarative_assessment",
            "assessment_mode": True, "assessment_status": assessment_status, "worker_status": worker_status,
            "assessment_stage": stage, "assessment_reason": stop["reason"] if stop is not None else None,
            "assessment_verified": False, "official_evaluation_authorized": False,
            "provider_verified": False, "usage_available": False, "usage_missing": True,
            "usage_accounting": "unknown", "tokens": 0, "total_tokens": None, "known_provider_tokens": 0,
            "provider_cost": None, "cost": None, "max_tokens": None, "input_price": None, "output_price": None,
            "status": status, "messages": messages, "assessment_card": card, "assessment_failure": failure,
            "turn": card["turn"] if card else 0, "offer": bool(card and card["kind"] == "scope_offer"),
            "error": error,
            "progress": {"status": status, "stages": {}}, "report": False, "can_predict": False,
            "evaluation_attempt": None, "can_review_prediction": False, "prediction_guidance": None,
            "reference_only": False, "can_forecast": False, "public_research_summary": None, "can_resume": False,
            "resume_research": False, "resume_design": False, "can_skip_comparisons": False,
            "coverage": None, "experiments": [], "predictions": [], "reasoning_effort_policy": "as_selected",
            "official_evaluation": False, "assessment_prediction_available": False,
            "fixture_prediction_available": False, "report_formats": []}
    if _is_temporal_assessment(meta):
        view.update(provider="dot-temporal-research-mailbox",execution_kind="trusted_temporal_fixture_assessment",
                    fixture_only=True,synthetic=True)
    if _is_archive_assessment(meta):
        view.update(provider="dot-archive-research-mailbox",execution_kind="trusted_archive_assessment",
                    study_mode="retrospective_same_period_archive",can_forecast=False)
    # Explicit host verifier only; never infer a measurement or authorization
    # from worker state or files. Keep native and synthetic receipts distinct.
    publication = verified_publication
    if publication is None and type(verified_development) is dict:
        dev = verified_development
        # Different service, schema, links, and completion label. Nothing
        # here is evidence for Confirmation, Final, or a deployable model.
        # Restore after a child exit from the private receipt, never state.
        if (worker_status in ("completed", "failed", "cancelled", _DEV_TERMINAL)
                and dev.get("development_report_verified") is True
                and dev.get("development_action") in ("report", "hold", "separate_study", "report_dev_results")
                and dev.get("official_evaluation") is False and dev.get("provider_verified") is False
                and type(dev.get("fixture_only")) is bool
                and dev.get("development_report_formats") == list(_DEV_FORMATS)
                and not _is_temporal_assessment(meta) and not _is_archive_assessment(meta)):
            view.update(status=_DEV_TERMINAL, assessment_status=_DEV_TERMINAL,
                        progress={"status": _DEV_TERMINAL, "stages": {}},
                        assessment_stage="search" if dev["development_action"] == "report_dev_results" else "freeze",
                        assessment_reason=dev["development_action"], development_action=dev["development_action"],
                        development_report_verified=True, report=True, report_formats=list(_DEV_FORMATS),
                        fixture_only=dev["fixture_only"], synthetic=dev["fixture_only"],
                        error="", assessment_failure=None, offer=False)
        return view
    if type(publication) is not dict:
        return view
    fixture = (publication.get("assessment_status") == "fixture_final_committed"
               and publication.get("fixture_only") is True and publication.get("synthetic") is True
               and publication.get("official_evaluation") is False)
    native = (publication.get("assessment_status") == "app_owned_final_committed"
              and publication.get("fixture_only") is False and publication.get("synthetic") is False
              and publication.get("official_evaluation") is True)
    result = publication.get("assessment_result")
    available = publication.get("assessment_prediction_available")
    fixture_available = publication.get("fixture_prediction_available")
    formats = publication.get("report_formats")
    predictions = publication.get("predictions")
    # This is a public-shape check after the independently verified receipt
    # reader, not a second score or approval computation. Contradictory flags
    # or malformed aggregates fail closed (including a failed gate with a
    # claimed prediction capability). A measured failing gate still publishes.
    valid_aggregate = (type(result) is dict and set(result) == {
        "metric_id", "lower_is_better", "rows", "score", "baseline_rule_id",
        "baseline_score", "baseline_gain", "passed"}
        and type(result["metric_id"]) is str and bool(result["metric_id"])
        and type(result["lower_is_better"]) is bool and type(result["rows"]) is int and result["rows"] > 0
        and type(result["score"]) in (int, float) and math.isfinite(result["score"])
        and type(result["passed"]) is bool
        and (result["baseline_rule_id"] is None and result["baseline_score"] is None and result["baseline_gain"] is None
             or result["baseline_rule_id"] in ("constant_mean", "constant_median", "majority_class", "class_prior")
             and all(type(result[k]) in (int, float) and math.isfinite(result[k])
                     for k in ("baseline_score", "baseline_gain"))))
    if not (publication.get("assessment_verified") is True and publication.get("report") is True
            and publication.get("provider_verified") is False and (fixture or native)
            and valid_aggregate and type(available) is bool and type(fixture_available) is bool
            and available is result["passed"] and fixture_available is (fixture and available)
            and formats == ["report", "markdown"] + (["template"] if available else [])
            and type(predictions) is list and (available or not predictions)
            and all(type(item) is dict and set(item) == {"id", "created"}
                    and type(item["id"]) is str and re.fullmatch(r"[a-f0-9]{32}", item["id"])
                    and type(item["created"]) in (int, float) and math.isfinite(item["created"]) for item in predictions)):
        return view
    # Source-kind appears only on the independently verified publication, not
    # on the mutable worker state or pre-admission draft profile.
    source_kind = publication.get("assessment_source_kind")
    source_rows = publication.get("assessment_source_rows")
    if source_kind == "combined-source-derived":
        if (type(source_rows) is not dict or set(source_rows) != {"full","development","outer_holdout"}
                or any(type(x) is not int or x <= 0 for x in source_rows.values())
                or source_rows["full"] != source_rows["development"] + source_rows["outer_holdout"]
                or source_rows["outer_holdout"] != result["rows"]):
            return view
        view.update(assessment_source_kind=source_kind, assessment_source_rows=source_rows)
    elif source_kind == "separate-publisher-holdout" and source_rows is None:
        view["assessment_source_kind"] = source_kind
    elif source_kind == "temporal-publisher-separated" and source_rows is None and _is_temporal_assessment(meta) and fixture:
        view["assessment_source_kind"] = source_kind
    elif (source_kind == "retrospective-archive-derived" and source_rows is None and _is_archive_assessment(meta)
            and publication.get("claim_scope")=="retrospective_same_period_archive"):
        from .model_lab.declarative_archive_plan import ARCHIVE_OBSERVATION_DAY_FORMATS
        if publication.get("archive_clock_format") not in ARCHIVE_OBSERVATION_DAY_FORMATS:
            return view
        view.update(assessment_source_kind=source_kind,study_mode="retrospective_same_period_archive",
                    claim_scope="retrospective_same_period_archive",
                    archive_clock_format=publication["archive_clock_format"])
    elif source_kind is not None or source_rows is not None:
        return view
    for key in ("assessment_verified", "assessment_status", "fixture_only", "synthetic", "official_evaluation",
                "report", "assessment_prediction_available", "fixture_prediction_available", "report_formats",
                "predictions", "assessment_result"):
        view[key] = publication[key]
    # A verified committed publication supersedes any unverified stop reason.
    view.update(assessment_stage="publication", assessment_reason=None)
    if native:
        view["evaluation_attempt"] = "score_recorded"
    if worker_status in ("completed", "failed", "cancelled", _DEV_TERMINAL):
        # Recovery publishes the committed aggregate, never reruns. Assessment
        # prediction is always routed to the verified frozen assessment model;
        # only a native passing receipt may expose generic can_predict.
        view.update(status="completed", error="", progress={"status": "completed", "stages": {}},
                    can_predict=bool(native and available))
    return view


def _details(folder, assessment_publication=None, temporal_publication=None, archive_publication=None, development_publication=None, equivalence_publication=None, bundle_publication=None, native_loop_publication=None):
    meta, state = _status(folder)
    if _is_native_loop(meta):
        view = _assessment_details(meta,state,folder=folder)
        view.update(provider="dot-native-loop-mailbox",execution_kind="trusted_native_loop_assessment",
                    study_mode="native_research_loop",counts_toward_100=False)
        if native_loop_publication is not None and meta.get("id")==folder.name:
            from .studio_native_loop_publication import NativeLoopPublication
            if type(native_loop_publication) is NativeLoopPublication:
                with suppress(OSError,ValueError,KeyError,TypeError,ArtifactIntegrityError):
                    native_loop_publication.update_view(folder.name,view)
        return view
    if _is_bundle_assessment(meta):
        from .studio_bundle_publication import BundlePublication
        # Never trust flags, model bytes or scores in the user project.
        view=_assessment_details(meta,state,folder=folder)
        view.update(provider="dot-bundle-native-mailbox",execution_kind="trusted_bundle_assessment",
                    study_mode="static_lookup_bundle",counts_toward_100=False)
        if type(bundle_publication) is BundlePublication and meta.get("id")==folder.name:
            with suppress(OSError,ValueError,KeyError,TypeError,ArtifactIntegrityError):
                observed=bundle_publication.runtime.status(folder.name)
                phase=observed["stage"]
                view.update(assessment_stage=phase,assessment_reason=None)
                # A claimed DEV-only report has its own committed digest and
                # no Final reader/prediction capability. Display it on restart
                # even if the ordinary project state wasn't written.
                dev=bundle_publication.development_details(folder.name)
                if dev is not None:
                    view.update(dev,status=_DEV_TERMINAL,error="",assessment_failure=None,
                                progress={"status":_DEV_TERMINAL,"stages":{}})
                    return view
                saved=bundle_publication.details(folder.name)
                if saved is not None:
                    view.update(saved,status="completed",error="",assessment_failure=None,
                                progress={"status":"completed","stages":{}})
                elif phase=="reported":
                    view.update(status="failed",assessment_status="development_report_unverified",
                                error="개발 결과의 결정과 기록을 함께 검증하지 못했습니다. 다시 채점하지 않습니다.")
                elif phase=="deferred":
                    view.update(status="research_stopped",assessment_status=phase,error="",assessment_failure=None,
                                progress={"status":"research_stopped","stages":{}})
                elif phase in ("failed","cancelled","completed"):
                    view.update(status="cancelled" if phase=="cancelled" else "failed",
                                assessment_status=phase if phase!="completed" else "completion_unverified")
                    if phase=="failed" and observed.get("reason_message"):
                        view.update(assessment_reason=observed["reason"],error=observed["reason_message"])
                else:
                    view.update(status="running",error="",progress={"status":"running","stages":{}})
        return view
    if _is_equivalence_assessment(meta):
        from .studio_equivalence_publication import EquivalencePublication
        # Never trust flags, model bytes or scores in the user project.
        view=_assessment_details(meta,state,folder=folder)
        view.update(provider="dot-equivalence-research-mailbox",execution_kind="trusted_equivalence_assessment",
                    study_mode="full_predictor_tuple_equivalence",counts_toward_100=False)
        if type(equivalence_publication) is EquivalencePublication and meta.get("id")==folder.name:
            with suppress(OSError,ValueError,KeyError,TypeError,ArtifactIntegrityError):
                observed=equivalence_publication.runtime.status(folder.name)
                phase=observed["stage"]
                view.update(assessment_stage=phase,assessment_reason=None)
                saved=equivalence_publication.details(folder.name)
                if saved is not None:
                    view.update(saved,status="completed",error="",assessment_failure=None,
                                progress={"status":"completed","stages":{}})
                elif phase in ("deferred","reported"):
                    view.update(status="research_stopped",assessment_status=phase,error="",assessment_failure=None,
                                progress={"status":"research_stopped","stages":{}})
                elif phase in ("failed","cancelled","completed"):
                    view.update(status="cancelled" if phase=="cancelled" else "failed",
                                assessment_status=phase if phase!="completed" else "completion_unverified")
                else:
                    view.update(status="running",error="",progress={"status":"running","stages":{}})
        return view
    if _is_assessment(meta):
        from .studio_assessment_publication import AssessmentPublication
        publication = None
        if _is_archive_assessment(meta):
            if archive_publication is not None:
                from .studio_archive_publication import ArchivePublication
                if type(archive_publication) is ArchivePublication:
                    with suppress(OSError,ArtifactIntegrityError,ValueError,KeyError,TypeError):
                        publication=archive_publication.details(folder.name)
        elif _is_temporal_assessment(meta):
            if temporal_publication is not None:
                from .studio_temporal_publication import TemporalFixturePublication
                if type(temporal_publication) is TemporalFixturePublication:
                    with suppress(OSError,ArtifactIntegrityError,ValueError,KeyError,TypeError):
                        publication=temporal_publication.details(folder.name)
        elif type(assessment_publication) is AssessmentPublication:
            with suppress(OSError, ArtifactIntegrityError, ValueError, KeyError, TypeError):
                publication = assessment_publication.details(folder.name)
        dev = None
        if (development_publication is not None and publication is None
                and state.get("status") not in ("running", "waiting")
                and meta.get("provider") == "dot-assessment-research-mailbox"
                and meta.get("execution_kind") == "trusted_declarative_assessment"
                and meta.get("assessment_mode") is True and meta.get("id") == folder.name):
            from .studio_development_publication import DevelopmentPublication
            if type(development_publication) is DevelopmentPublication:
                with suppress(OSError, ArtifactIntegrityError, ValueError, KeyError, TypeError):
                    dev = development_publication.details(folder.name)
        return _assessment_details(meta, state, folder=folder, verified_publication=publication, verified_development=dev)
    run = folder / "run"
    summary = _get(run / "pipeline_summary.json", None)
    interrupted = state["status"] == "failed" and (summary or {}).get("status") == "running"
    snapshot = _dashboard._snapshot(summary, run, interrupted) if summary else {}
    report_dir = run / "08_report"
    complete = state["status"] == "completed"
    rendered = snapshot.get("stages", {}).get("customer_report", {}).get("status") == "completed"
    report = (complete or rendered) and (report_dir / "customer_report.html").is_file()
    pending = complete and report and snapshot.get("status") == "pending_operations"
    review = None
    automatic = False
    if pending:
        from .service_ontology.prediction_review import automatic_forecast, passed_decision
        pending = bool(passed_decision(summary))
        review = summary.get("prediction_review") if pending else None
        automatic = automatic_forecast(review)
    reference = bool(review and review.get("mode") in ("new_rows", "next_period", "next_day"))
    dev_only = meta.get("dev_only") is True or meta.get("provider") == "dot-dev-mailbox"
    if dev_only:
        pending = reference = automatic = False
        review = None
    can_predict = not dev_only and complete and report and (report_dir / "input_template.csv").is_file() and (
        meta.get("large") or snapshot.get("deployment_recommendation") in ("deploy_ml", "deploy_rule") or reference
    )
    results = []
    for path in sorted((folder / "predictions").glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        if re.fullmatch("[a-f0-9]{32}", path.stem):
            results.append({"id": path.stem, "created": path.stat().st_mtime})
    if snapshot.get("stages", {}).get("intake", {}).get("status") == "running":
        snapshot["researching"] = (run / "02_consultation/design_agreement.json").is_file()
        snapshot["rechecking"] = (run / "03_ontology/development_checks.json").is_file()
    usage = (summary or {}).get("llm_usage", {}).get("total", {})
    cost = None
    if (not dev_only and meta.get("input_price") is not None and meta.get("output_price") is not None
            and not (state.get("llm_in_flight") or state.get("usage_missing"))
            and usage.get("unknown_usage_calls") == 0 and usage.get("known_tokens") == state.get("tokens")):
        cost = (usage["input_tokens"] * meta["input_price"] + usage["output_tokens"] * meta["output_price"]) / 1e6
    coverage = None
    # Only the development profile is eligible. Older projects may not have one.
    profile = run / "01_profile" / "source_profile.json"
    with suppress(OSError, ArtifactIntegrityError, KeyError, TypeError, ValueError):
        coverage = _column_coverage(profile, require_plain(profile).st_mtime_ns)
    research = (_get(run / "03_ontology/public_research_summary.json", None)
                if meta.get("public_research") is True else None)
    checkpoint = None
    if state["status"] in ("failed", "cancelled") or snapshot.get("status") == "blocked_needs_data":
        with suppress(OSError, ArtifactIntegrityError, ValueError, KeyError, TypeError):
            checkpoint = _consultation_checkpoint(folder, meta, state)
    can_resume = checkpoint is not None
    # A missing result is unknown, not evidence of a skipped evaluation.
    attempt = None
    held = snapshot.get("holdout", {})
    if state.get("evaluation_attempt") == "reserved_score_unconfirmed" and state["status"] == "failed":
        attempt = "reserved_score_unconfirmed"
    elif held.get("status") == "OFFICIAL_HOLDOUT_SCORED" and "score" in held:
        attempt = "score_recorded"  # The dashboard actually read the published numeric result.
    elif held.get("status") == "skipped":
        attempt = "not_attempted"
    return {**meta, **state, "progress": snapshot, "report": report, "can_predict": can_predict,
            "evaluation_attempt": attempt,
            "reasoning_effort_policy": meta.get("reasoning_effort_policy"),
            "can_review_prediction": bool(pending and not review and not state.get("usage_missing")
                                          and not state.get("llm_in_flight")),
            "prediction_guidance": review.get("reason") if review else None,
            "reference_only": reference, "can_forecast": bool(can_predict and automatic),
            "public_research_summary": research, "can_resume": can_resume,
            "resume_research": can_resume and (run / "02_consultation/design_agreement.json").is_file(),
            "resume_design": bool(checkpoint and checkpoint["prefix"].get("resume_design")),
            "can_skip_comparisons": bool(checkpoint and checkpoint["can_skip_comparisons"]),
            "coverage": coverage,
            "experiments": _experiments(run, snapshot), "cost": cost, "predictions": results}


_RECOVERY_ERRORS = (OSError, psutil.Error, ArtifactIntegrityError, ValueError, KeyError, TypeError)


def _finish_interrupted_report(folder):
    """Redeem only a durable result. No consultation, fit, evaluation or remote calls here."""
    meta = read_json(folder / "meta.json")
    if _is_assessment(meta) or meta.get("dev_only") is True or meta.get("provider") == "dot-dev-mailbox":
        return False
    state = _get(folder / "state.json", {})
    if (meta.get("resume_contract") != lifecycle.resume_contract()
            or state.get("status") not in {"running", "failed"}
            or (folder / "cancel").exists()):
        return False
    output = folder / "run"
    if "holdout" not in _get(output / "pipeline_summary.json", {}).get("stages", {}):
        return False
    from .model_lab.referee import ReservedWithoutScoreReceipt
    from .report_recovery import recover_report

    try:
        summary = recover_report(output, state["tokens"], search_only=meta.get("search_only", False),
                                 unsettled_advice=bool(state.get("llm_in_flight") or state.get("usage_missing")))
    except ReservedWithoutScoreReceipt:
        # Recovery verified the bound reservation, not whether computation finished.
        # This is terminal without an official result; never enter worker restart.
        state.update(status="failed", ended=state.get("ended") or time.time(), offer=False,
                     evaluation_attempt="reserved_score_unconfirmed",
                     error="최종 평가 기회 1회를 사용했지만 공식 점수 기록은 확인되지 않았어요. 같은 자료는 다시 채점하지 않아요.")
        _save(folder / "state.json", state)
        return True
    if summary is None:
        return False
    state.update(status="completed", ended=time.time(), offer=False, error="", report_recovered=True)
    _save(folder / "state.json", state)
    return True


class RunSupervisor:
    """Keep one watcher per live generation, including workers surviving an app restart."""

    def __init__(self, lock, in_use, settings, projects, assessment_publication=None, temporal_publication=None, archive_publication=None, development_publication=None, equivalence_publication=None, bundle_publication=None, native_loop_publication=None):
        self.lock, self.in_use = lock, in_use
        self.settings, self.projects = settings, projects
        self.assessment_publication = assessment_publication
        self.temporal_publication = temporal_publication
        self.archive_publication = archive_publication
        self.development_publication = development_publication
        self.native_loop_publication = native_loop_publication
        self.bundle_publication = bundle_publication
        self.equivalence_publication = equivalence_publication
        self.watching = {}

    def watch(self, folder, process):
        if process is not None and not callable(getattr(process, "wait", None)):
            return
        generation = lifecycle.worker_ref(folder)["generation"]
        self.watching[folder.name] = generation
        threading.Thread(target=self._monitor, args=(folder, process, generation), daemon=True).start()

    def reattach(self, storage):
        for folder in storage.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", folder.name):
                continue
            with suppress(*_RECOVERY_ERRORS):
                require_plain(folder)
                meta = read_json(folder / "meta.json")
                if meta.get("id") != folder.name or meta.get("resume_contract") != lifecycle.resume_contract():
                    continue
                if _is_assessment(meta):
                    continue  # Assessment needs a separately verified recovery receiver.
                with ledger_lock(folder / "supervisor"):
                    lifecycle.reconcile_restart(folder)
                    state = _get(folder / "state.json", {})
                    ref = lifecycle.worker_ref(folder)
                    if (state.get("status", "running") not in {"running", "waiting"}
                            or not re.fullmatch("[a-f0-9]{32}", ref.get("generation", ""))
                            or (folder / "cancel").exists()):
                        continue
                    process = _process(folder)
                    if process and "harness.studio_worker" not in process.cmdline():
                        continue
                    self.watch(folder, process)

    def _monitor(self, folder, process, generation):
        ident = folder.name
        try:
            while True:
                if process is not None:
                    with suppress(psutil.NoSuchProcess):
                        process.wait()
                with self.lock:
                    if (self.watching.get(ident) != generation or ident in self.in_use
                            or not folder.is_dir() or (folder / "cancel").exists()):
                        return
                    with ledger_lock(folder / "supervisor"):
                        if lifecycle.worker_ref(folder).get("generation") != generation:
                            return
                        if (process := _process(folder)) is not None:
                            # A Windows launcher may exit before its registered Python child.
                            continue
                        if _is_assessment(read_json(folder / "meta.json")):
                            return  # Never enter ordinary recovery for a consumed host claim.
                        lifecycle.reconcile_restart(folder)
                        if (lifecycle.worker_ref(folder).get("generation") != generation
                                or _finish_interrupted_report(folder)):
                            return
                        if (_status(folder)[1]["status"] != "failed"
                                or any(p["id"] != ident and p["status"] in ("running", "recovering")
                                       for p in self.projects())):
                            return
                        meta = read_json(folder / "meta.json")
                        if meta.get("dev_only") is True or meta.get("provider") == "dot-dev-mailbox":
                            return  # No replay of a possibly executed external agent call.
                        process = _restart(folder, self.settings(), False, True)
                        generation = lifecycle.worker_ref(folder)["generation"]
                        self.watching[ident] = generation
        except _RECOVERY_ERRORS:
            # An uncertain bill, receipt or generation must remain interrupted.
            return
        finally:
            with self.lock:
                if self.watching.get(ident) == generation:
                    self.watching.pop(ident, None)

    def visible(self, folder, read):
        # Re-read after a concurrent generation change, instead of publishing a stale
        # terminal event that would disconnect the browser before the restart.
        while True:
            generation = self.watching.get(folder.name)
            data = read(folder)
            if generation == self.watching.get(folder.name):
                break
        if generation and data["status"] == "failed" and not _is_assessment(read_json(folder / "meta.json")):
            data.update(status="recovering", running=True, error="", offer=False, can_resume=False)
        return data

    def details(self, folder):
        if (self.assessment_publication is None and self.temporal_publication is None
                and self.archive_publication is None and self.development_publication is None and self.equivalence_publication is None and self.bundle_publication is None and self.native_loop_publication is None):
            return self.visible(folder, _details)
        return self.visible(folder, lambda project: _details(project, self.assessment_publication, self.temporal_publication, self.archive_publication, self.development_publication, self.equivalence_publication, self.bundle_publication, self.native_loop_publication))


def create_recovery_publication_app(storage: Path, origin: str, token: str, *,
                                    assessment_registry, native_loop_admission, project_id: str, root=None):
    """Explicit restarted publication-only service. No worker or connection setup.

    This is a separate minimal HTTP surface, not a sandbox bypass that merely
    hides normal Studio buttons. A trusted host must reopen the original
    marked registry against independently checked external checkpoint bytes
    and select exactly one original project. No startup draft cleanup, saved
    provider load/connect, mutable project path, or role/admission endpoint is
    registered. Only authenticated verified reads can leave this app.
    """
    import sqlite3
    from urllib.parse import quote
    from fastapi.responses import Response
    from .assessment_host import AssessmentHostRegistry
    from .native_loop_admission_runtime import NativeLoopAdmissionRuntime
    from .recovery_runtime_gate import NativeLoopRecoveryConfig, recovery_marked
    from .studio_native_loop_publication import NativeLoopPublication
    from .recovery_publication_backup import _prediction_inventory
    from ._artifact_io import sha256

    invalid=(OSError, ValueError, KeyError, TypeError, AttributeError, IndexError,
             ArtifactIntegrityError, sqlite3.Error, HTTPException)
    def need(ok):
        if not ok:
            raise ValueError("Require one original independently verified recovery publication.")
    try:
        need(type(origin) is str and re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}",origin) is not None
             and 1 <= int(origin.rsplit(":",1)[-1]) <= 65535)
        need(type(token) is str and 0 < len(token) <= 1024 and token.isascii()
             and type(project_id) is str and re.fullmatch("[a-f0-9]{32}",project_id) is not None)
        storage=Path(storage).absolute()
        require_plain(storage)
        need(storage.is_dir() and storage.resolve()==storage)
        rt=native_loop_admission
        need(type(assessment_registry) is AssessmentHostRegistry
             and type(rt) is NativeLoopAdmissionRuntime and rt.registry is assessment_registry
             and type(rt._recovery) is NativeLoopRecoveryConfig
             and not rt._cards and not rt._gates and not rt._used_pin
             and recovery_marked(assessment_registry)
             and not rt.private_root.is_relative_to(storage) and not storage.is_relative_to(rt.private_root)
             and not assessment_registry.path.resolve().is_relative_to(storage)
             and all(not ld.path.resolve().is_relative_to(storage) for ld in assessment_registry._ledgers()))
        rt._recovery.verify_local(assessment_registry)
        folder=_checked(storage,project_id)
        require_plain(folder)
        meta_pin=sha256(read_artifact_bytes(folder/"meta.json"))
        state_pin=sha256(read_artifact_bytes(folder/"state.json"))
        meta=read_json(folder/"meta.json")
        need(meta.get("id")==project_id and _is_native_loop(meta))
        state=rt.status(project_id)
        need(state["stage"]=="completed" and state["recovery_guarded"] is True
             and state["checkpoint_waiting_phase"] is None and not state["cancel_requested"]
             and state["checkpoint_phase"] in ("final_committed","completed"))
        publication=NativeLoopPublication(rt)
        def strict_prediction_pins(saved):
            ids=_prediction_inventory(publication,project_id,saved)
            snap=publication._snapshot(project_id,saved)
            result={}
            for ident in sorted(ids):
                record=snap._record(snap._pred_dir(project_id)/(ident+".json"),saved)
                result[ident]=(record["created"],record["digest"])
            return result
        original=publication.read(project_id)
        final_pin=original["final"].receipt_sha256
        record_pins=strict_prediction_pins(original)
        del original
        initial=_details(folder,native_loop_publication=publication)
        need(initial.get("id")==project_id and initial.get("assessment_verified") is True
             and initial.get("report") is True and initial.get("status")=="completed"
             and initial.get("counts_toward_100") is False)
        history=tuple((r["id"],r["created"]) for r in initial["predictions"])
        prediction_ids=frozenset(p for p,_ in history)
        need(len(prediction_ids)==len(history) and prediction_ids==record_pins.keys()
             and all(re.fullmatch("[a-f0-9]{32}",p) and record_pins[p][0]==created for p,created in history))
        allowed_files=frozenset(("report","markdown","template"))|prediction_ids
        # Pin exact bytes, not a cached copy: rendering must still use the
        # verified original app publication on each request and match this
        # opening snapshot. A mutable rehashed local prediction is not safe.
        file_pins={kind:sha256(publication.report(project_id,kind)[0]) for kind in allowed_files}
    except invalid:
        raise ValueError("Require one original independently verified recovery publication.") from None

    # Bind the returned HTTP data to the same original verified project. A
    # subsequently changed local record cannot stand in for the restarted
    # report; no cached response or generic filesystem fallback is permitted.
    def verified_view():
        try:
            require_plain(storage)
            need(storage.resolve()==storage and _checked(storage,project_id)==folder
                 and not rt._cards and not rt._gates and not rt._used_pin)
            require_plain(folder)
            need(sha256(read_artifact_bytes(folder/"meta.json"))==meta_pin
                 and sha256(read_artifact_bytes(folder/"state.json"))==state_pin)
            state=rt.status(project_id)
            need(state["stage"]=="completed" and state["recovery_guarded"] is True
                 and state["checkpoint_waiting_phase"] is None and not state["cancel_requested"]
                 and state["checkpoint_phase"] in ("final_committed","completed"))
            saved=publication.read(project_id)
            need(saved["final"].receipt_sha256==final_pin and strict_prediction_pins(saved)==record_pins)
            del saved
            view=_details(folder,native_loop_publication=publication)
            need(view.get("id")==project_id and view.get("status")=="completed"
                 and view.get("assessment_verified") is True and view.get("report") is True
                 and view.get("counts_toward_100") is False
                 and tuple((r["id"],r["created"]) for r in view["predictions"])==history)
            # The saved model/results remain evidence, not permission to run
            # a new prediction, score or project from this publication process.
            view.update(publication_only=True,can_predict=False,can_review_prediction=False,
                        can_forecast=False,can_resume=False,can_skip_comparisons=False,
                        new_prediction_allowed=False)
            return view
        except invalid:
            raise HTTPException(404,"검증된 복구 게시 결과가 없습니다.") from None

    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,redirect_slashes=False)
    session=secrets.token_urlsafe(32)
    host=origin.removeprefix("http://")
    cookie="studio_"+origin.rsplit(":",1)[-1]
    prefix="/api/projects/"+project_id
    files=prefix+"/files/"
    reads=frozenset(("/api/health",prefix))|frozenset(files+k for k in allowed_files)

    @app.middleware("http")
    async def publication_guard(request: Request, call_next):
        path,method=request.url.path,request.method
        def reject(code):
            return JSONResponse({"detail":"허용된 읽기 전용 게시 경로를 사용하세요."},code)
        if (request.headers.get("host")!=host or request.headers.get("origin",origin)!=origin
                or request.headers.get("sec-fetch-site")=="cross-site"):
            response=reject(403)
        elif method=="POST" and path=="/api/session":
            length=request.headers.get("content-length","")
            if (request.url.query or request.headers.get("x-studio")!="1" or not length.isascii()
                    or not length.isdecimal() or len(length)>4 or int(length)>4096
                    or "transfer-encoding" in request.headers):
                response=reject(400)
            else:
                response=await call_next(request)
        elif method!="GET" or path not in reads:
            # Refuse arbitrary methods and path aliases before any body parse.
            response=reject(403 if method!="GET" else 404)
        elif not secrets.compare_digest(request.cookies.get(cookie,"").encode("utf-8"),session.encode("ascii")):
            response=reject(401)
        elif request.headers.get("content-length","") not in ("","0") or "transfer-encoding" in request.headers:
            response=reject(400)
        elif request.url.query and not (path==files+"report" and request.url.query in ("inline=true","inline=false")):
            response=reject(400)
        else:
            response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Content-Security-Policy"]=("default-src 'none'; style-src 'unsafe-inline'; "
                  "img-src data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        return response

    @app.post("/api/session")
    def unlock(request: Request):
        # A separate publication session cannot reuse the old Studio cookie.
        if not secrets.compare_digest(request.headers.get("x-launch","").encode("utf-8"),token.encode("ascii")):
            raise HTTPException(403,"시작 창의 주소로 다시 열어 주세요.")
        response=JSONResponse({"ok":True})
        response.set_cookie(cookie,session,httponly=True,samesite="strict")
        return response

    @app.get("/api/health")
    def health():
        verified_view()
        return {"ok":True,"publication_only":True}

    @app.get(prefix)
    def project():
        return verified_view()

    @app.get(files+"{kind}")
    def download(kind: str, inline: bool=False):
        verified_view()
        if kind not in allowed_files:
            raise HTTPException(404,"검증된 게시 파일이 없습니다.")
        try:
            content,media,name=publication.report(project_id,kind)
            need(type(content) is bytes and sha256(content)==file_pins[kind])
        except invalid:
            raise HTTPException(404,"검증된 게시 파일이 없습니다.") from None
        headers={} if inline and kind=="report" else {"Content-Disposition":"attachment; filename*=UTF-8''"+quote(name)}
        return Response(content,media_type=media,headers=headers)

    return app


def create_app(storage: Path, origin: str, token: str, *, root=None, drops=None,
               assessment_registry=None, assessment_launcher=None, assessment_publication=None, combined_admission=None,
               temporal_admission=None, temporal_publication=None, archive_admission=None, archive_publication=None, equivalence_admission=None, bundle_admission=None, native_loop_admission=None,
               recovery_publication_only_project=None):
    if recovery_publication_only_project is not None:
        # Branch before any normal app initialization or cleanup. No legacy
        # launcher/provider/drafts or parallel admission can be attached.
        if any(x is not None for x in (drops,assessment_launcher,assessment_publication,combined_admission,
                    temporal_admission,temporal_publication,archive_admission,archive_publication,
                    equivalence_admission,bundle_admission)):
            raise ValueError("Publication-only Studio cannot attach active launch dependencies.")
        return create_recovery_publication_app(storage,origin,token,assessment_registry=assessment_registry,
                 native_loop_admission=native_loop_admission,project_id=recovery_publication_only_project,root=root)
    # No default host or evaluator: CLI, native and ordinary DEV launch have
    # no assessment authority. Only a trusted host explicitly injecting both
    # dependencies can claim a handle. The callback owns registration of the
    # worker generation before releasing its private launch capability.
    root = root or project_root()
    web = root / "web" / "public"
    from .assessment_host import AssessmentHostRegistry
    from .recovery_runtime_gate import recovery_marked

    def marked_registry(registry):
        return type(registry) is AssessmentHostRegistry and recovery_marked(registry)

    # A new recovery epoch has no legacy launch compatibility. Refuse old
    # admissions, even synthetic-looking cards on that registry, while the
    # normal unmarked host and non-assessment Studio have their original flow.
    legacy_admissions=(combined_admission,temporal_admission,archive_admission,
                       equivalence_admission,bundle_admission)
    if ((assessment_launcher is not None and marked_registry(assessment_registry))
            or any(marked_registry(getattr(rt,"registry",None)) for rt in legacy_admissions if rt is not None)):
        raise ValueError("Recovery-marked stores require checkpoint-guarded native v2 admission.")

    def reject_legacy_recovery(runtime=None):
        registry=getattr(runtime,"registry",assessment_registry)
        if marked_registry(registry):
            raise HTTPException(409,"복구 세대는 독립 저장 확인이 있는 승인된 반복 탐색 접수만 허용합니다.")

    native_loop_publication=None
    if native_loop_admission is not None:
        from .native_loop_admission_runtime import NativeLoopAdmissionRuntime
        from .studio_native_loop_publication import NativeLoopPublication
        if (type(native_loop_admission) is not NativeLoopAdmissionRuntime
                or native_loop_admission.registry is not assessment_registry
                or native_loop_admission.private_root.is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(native_loop_admission.private_root)
                or assessment_registry.path.resolve().is_relative_to(storage.resolve())
                or any(ld.path.resolve().is_relative_to(storage.resolve()) for ld in assessment_registry._ledgers())):
            raise ValueError("Require explicitly approved native loop custody outside Studio storage.")
        native_loop_publication=NativeLoopPublication(native_loop_admission)
    bundle_publication=None
    if bundle_admission is not None:
        from .bundle_admission_runtime import BundleAdmissionRuntime
        from .studio_bundle_publication import BundlePublication
        if (type(bundle_admission) is not BundleAdmissionRuntime
                or bundle_admission.registry is not assessment_registry
                or bundle_admission.private_root.resolve().is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(bundle_admission.private_root.resolve())
                or assessment_registry.path.resolve().is_relative_to(storage.resolve())
                or any(ld.path.resolve().is_relative_to(storage.resolve()) for ld in assessment_registry._ledgers())):
            raise ValueError("Require explicitly approved, private bundle custody outside Studio storage.")
        bundle_publication=BundlePublication(bundle_admission)
    equivalence_publication=None
    if equivalence_admission is not None:
        from .equivalence_admission_runtime import EquivalenceAdmissionRuntime
        from .studio_equivalence_publication import EquivalencePublication
        if (type(equivalence_admission) is not EquivalenceAdmissionRuntime
                or equivalence_admission.registry is not assessment_registry
                or equivalence_admission.private_root.resolve().is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(equivalence_admission.private_root.resolve())
                or assessment_registry.path.resolve().is_relative_to(storage.resolve())
                or any(ld.path.resolve().is_relative_to(storage.resolve()) for ld in assessment_registry._ledgers())):
            raise ValueError("Require explicitly approved, private equivalence custody outside Studio storage.")
        equivalence_publication=EquivalencePublication(equivalence_admission)
    storage.mkdir(parents=True, exist_ok=True)
    if combined_admission is not None:
        from .combined_admission_runtime import CombinedAdmissionRuntime
        if (type(combined_admission) is not CombinedAdmissionRuntime
                or combined_admission.registry is not assessment_registry
                or combined_admission.private_root.resolve().is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(combined_admission.private_root.resolve())):
            raise ValueError("Require private, explicitly host-approved combined admission outside Studio storage.")
    if temporal_admission is not None:
        from .temporal_admission_runtime import TemporalAdmissionRuntime
        if (type(temporal_admission) is not TemporalAdmissionRuntime
                or temporal_admission.private_root.resolve().is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(temporal_admission.private_root.resolve())
                or (assessment_registry is not None and temporal_admission.registry is not assessment_registry)):
            raise ValueError("Require private fixture-only temporal admission outside Studio storage.")
    if temporal_publication is not None:
        from .studio_temporal_publication import TemporalFixturePublication
        if (type(temporal_publication) is not TemporalFixturePublication
                or (temporal_admission is not None and temporal_publication.registry is not temporal_admission.registry)):
            raise ValueError("Require fixture-only temporal publication bound to its registry.")
    if archive_admission is not None:
        from .archive_admission_runtime import ArchiveAdmissionRuntime
        if (type(archive_admission) is not ArchiveAdmissionRuntime
                or archive_admission.private_root.resolve().is_relative_to(storage.resolve())
                or storage.resolve().is_relative_to(archive_admission.private_root.resolve())
                or (assessment_registry is not None and archive_admission.registry is not assessment_registry)):
            raise ValueError("Require private, explicitly approved archive admission outside Studio storage.")
    if archive_publication is not None:
        from .studio_archive_publication import ArchivePublication
        if (type(archive_publication) is not ArchivePublication
                or (archive_admission is not None and archive_publication.registry is not archive_admission.registry)):
            raise ValueError("Require archive publication bound to its approved registry.")
    session = secrets.token_urlsafe(32)
    drafts = storage / ".drafts"
    drafts.mkdir(exist_ok=True)
    require_plain(drafts)
    # Expire abandoned uploads without touching saved projects.
    for draft in drafts.iterdir():
        if re.fullmatch("[a-f0-9]{32}", draft.name):
            with suppress(OSError, ValueError, ArtifactIntegrityError):
                require_plain(draft)
                if require_plain(draft / "profile.json").st_mtime < time.time() - 86400:
                    _discard_draft(draft)
    native = os.getenv("AUTOML_DESKTOP") == "1"
    picker = desktop.Picker(drops) if native else None
    uploads = Uploads()
    conn = Connection(root)
    if native and conn.provider == "codex-cli" and conn.public()["codex"]:
        conn.connect("codex-cli")
    lock = threading.Lock()
    pdf_lock = threading.Lock()
    in_use = set()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    cookie = "studio_" + origin.rsplit(":", 1)[-1]

    @contextmanager
    def use_project(ident):
        # Keep the project in place while copying sources or writing new outputs.
        with lock:
            folder = _checked(storage, ident)
            if ident in in_use:
                raise HTTPException(409, "이 프로젝트에서 파일을 처리하고 있어요. 잠시 뒤 다시 시도하세요.")
            in_use.add(ident)
        try:
            yield folder
        finally:
            with lock:
                in_use.remove(ident)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        if request.headers.get("host") != origin.removeprefix("http://") or (
            request.headers.get("origin", origin) != origin
        ) or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "이 PC에서 실행한 창을 사용하세요."}, 403)
        if path.startswith("/api/"):
            length = request.headers.get("content-length", "")
            if request.method == "POST" and (request.headers.get("x-studio") != "1" or
                                             not length.isdecimal() or len(length) > 19):
                return JSONResponse({"detail": "허용된 파일 크기나 요청 형식을 확인하세요."}, 400)
            if path != "/api/session" and not secrets.compare_digest(request.cookies.get(cookie, ""), session):
                return JSONResponse({"detail": "시작 창의 주소로 다시 열어 주세요."}, 401)
            if (request.method == "POST" and (path.startswith("/api/combined-sources/") or
                    path.startswith("/api/combined-admissions/") or path.startswith("/api/temporal-sources/") or
                    path.startswith("/api/temporal-admissions/") or path.startswith("/api/archive-sources/") or
                    path.startswith("/api/archive-admissions/")) and int(length) > 32_768):
                return JSONResponse({"detail":"자료 설명과 명시적 동의만 전송할 수 있어요."}, 400)
            if request.method == "POST" and int(length) > 71_000_000:
                if not re.fullmatch(r"/api/projects/[a-f0-9]{32}/predict", path):
                    return JSONResponse({"detail": "허용된 파일 크기를 확인하세요."}, 400)
                # Multipart uploads spool to disk before the prediction working copy is created.
                if int(length) > min(shutil.disk_usage(tempfile.gettempdir()).free, shutil.disk_usage(storage).free) // 2:
                    return JSONResponse({"detail": "예측 자료를 준비할 디스크 공간이 부족해요."}, 413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        return JSONResponse({"detail": "모델 이름이나 입력 값의 길이와 범위를 확인하세요."}, 422)

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    @app.get("/app.js")
    def script():
        return FileResponse(web / "app.js", media_type="text/javascript")

    @app.get("/app.css")
    def style():
        return FileResponse(web / "app.css", media_type="text/css")

    @app.post("/api/session")
    def unlock(request: Request):
        if not secrets.compare_digest(request.headers.get("x-launch", ""), token):
            raise HTTPException(403, "시작 창의 주소로 다시 열어 주세요.")
        response = JSONResponse({"ok": True})
        response.set_cookie(cookie, session, httponly=True, samesite="strict")
        return response

    @app.get("/api/settings")
    def settings():
        return conn.public()

    @app.post("/api/models")
    def models(options: Settings):
        try:
            return conn.models(options.provider, options.key.get_secret_value())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/settings")
    def configure(options: Settings):
        try:
            with lock:
                return conn.connect(options.provider, options.model, options.key.get_secret_value(),
                                    options.effort, options.save)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/clear")
    def disconnect():
        try:
            with lock:
                return conn.clear()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    def save_draft(folder, info, names):
        filename = names[0]
        if len(names) > 1:
            filename = f"{Path(filename).stem[:130]} 외 {len(names) - 1}개"
            info["files"] = names
        draft = drafts / uuid.uuid4().hex
        profile = {**info, "id": draft.name, "filename": filename}
        data = _draft_data(info)
        _save(folder / "profile.json", profile)
        draft.mkdir()
        (folder / data).rename(draft / data)
        (folder / "profile.json").rename(draft / "profile.json")
        return profile

    @app.get("/api/desktop")
    def hardware():
        return desktop.hardware(native)

    @app.post("/api/desktop/pick")
    def pick_files(request: desktop.Pick):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        return picker.pick(request.mode, request.ticket, request.drop_id)

    def import_selection(request, folder, *, prediction=False):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        sources = picker.resolve(request, allow_inspection=not prediction)
        try:
            if not prediction and isinstance(sources[0], desktop.ApprovedParquet):
                info = desktop.inspect_selected(sources[0], folder)
            else:
                paths = desktop.unpack_selected(sources, folder)
                info = desktop.prepare_selected(paths, folder) if prediction else desktop.prepare_upload(paths, folder)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError:
            raise HTTPException(400, "선택 파일과 사용 가능한 디스크 공간을 확인하세요.") from None
        return info, [s.name[:150] for s in sources]

    @app.get("/api/progress/{key}")
    def upload_progress(key: str):
        return {"percent": uploads.percent(key)}

    @app.post("/api/desktop/import")
    def native_upload(request: desktop.Selection, progress: str | None = None):
        with uploads.track(progress), tempfile.TemporaryDirectory(dir=drafts) as tmp:
            folder = Path(tmp)
            info, names = import_selection(request, folder)
            return save_draft(folder, info, names)

    @app.post("/api/upload")
    def upload(file: list[UploadFile] | None = None, demo: bool = False, progress: str | None = None):
        with uploads.track(progress), tempfile.TemporaryDirectory(dir=drafts) as tmp:
            folder = Path(tmp)
            if demo:
                info = prepare_data(root / "benchmarks/studio_example.csv", folder / "input.csv")
                names = ["예시 자료.csv"]
            elif file:
                info = _ingest(file, folder, native=native)
                names = [Path(item.filename.replace("\\", "/")).name[:150] for item in file]
            else:
                raise HTTPException(400, "자료를 첨부하세요.")
            return save_draft(folder, info, names)

    @app.post("/api/discard/{ident}")
    def discard(ident: str):
        with lock:
            draft = _checked(drafts, ident)
            try:
                _discard_draft(draft)
            except (OSError, ArtifactIntegrityError, ValueError):
                raise HTTPException(400, "첨부 자료의 저장 상태를 확인하세요.") from None
        return {"ok": True}


    @app.get("/api/projects")
    def projects():
        items = []
        for folder in storage.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", folder.name) or not (folder / "meta.json").is_file():
                continue
            with suppress(OSError, KeyError, ValueError):
                meta = read_json(folder / "meta.json")
                state = supervisor.visible(folder, lambda project: _status(project)[1])
                public_status = supervisor.details(folder)["status"] if _is_assessment(meta) else state["status"]
                items.append({"id": folder.name, "name": meta["name"], "created": meta["created"],
                              "status": public_status})
        return sorted(items, key=lambda r: r["created"], reverse=True)

    development_publication = None
    if assessment_registry is not None:
        from .assessment_host import AssessmentHostRegistry
        if type(assessment_registry) is AssessmentHostRegistry:
            from .studio_development_publication import DevelopmentPublication
            development_publication = DevelopmentPublication(assessment_registry, storage)
    supervisor = RunSupervisor(lock, in_use, conn.settings, projects, assessment_publication, temporal_publication, archive_publication, development_publication, equivalence_publication, bundle_publication, native_loop_publication)
    supervisor.reattach(storage)

    def start_assessment(body: Start, draft, profile, *, combined_launcher=None):
        """Claim one exact normalized draft and pass the private ticket only to the host launcher."""
        from .assessment_host import AssessmentHostRegistry, ClaimedAssessmentHost
        from .combined_assessment_authority import CombinedAssessmentHostAuthority
        reject_legacy_recovery()
        launcher = assessment_launcher if combined_launcher is None else combined_launcher
        combined = combined_launcher is not None
        # Never allow browser controls to override a prospective host scope.
        if (type(assessment_registry) is not AssessmentHostRegistry or not callable(launcher)
                or (profile.get("combined_admission_only") is True) != combined
                or body.dot_dev is not None or body.search_only or body.public_research
                or body.options is not None or any(value is not None for value in (
                    body.max_tokens, body.max_seconds, body.input_price, body.output_price))
                or profile.get("id") != body.draft or profile.get("tables")
                or profile.get("local_parquet_inspection") or _draft_data(profile) != "input.csv"):
            raise HTTPException(409, "이 평가 작업은 별도로 승인된 연결과 단일 개발 CSV가 필요합니다.")
        folder = storage / body.draft  # Studio project identity equals its draft identity.
        if folder.exists() or any(p["status"] in ("running", "recovering") for p in projects()):
            raise HTTPException(409, "다른 작업이 처리 중이거나 프로젝트가 이미 있습니다.")
        try:
            require_plain(draft)
            data, = _input_files(draft, profile)
            # Studio has retained the normalized staged CSV, not the raw
            # original upload. Both registered digests must match these exact
            # immutable bytes; different raw/transform bindings fail closed.
            content = read_artifact_bytes(data, limit=MAX_DATA_BYTES)
            claim = assessment_registry.claim(body.assessment_handle, draft_id=body.draft, project_id=body.draft,
                upload_bytes=content, development_bytes=content,
                approved_scope_sha256=assessment_scope_sha256(body.message, body.research_mode))
            if (type(claim) is not ClaimedAssessmentHost
                    or (type(claim.authority) is CombinedAssessmentHostAuthority) != combined):
                raise ValueError("Invalid host launch ticket.")
        except Exception:
            # Host errors may contain private source/store information. An
            # uncertain registry commit remains spent; never retry or fallback.
            raise HTTPException(409, "승인된 평가 작업과 입력 자료 또는 실행 범위를 확인할 수 없습니다.") from None
        authority = claim.authority
        # Claim is durable at this point. Preserve draft on failure and never
        # rerun the handle. Store only the public capability description; no
        # handle, claim ID, vault/key/path, private receipt or authority object.
        meta = {"id": folder.name, "name": body.name.strip(), "filename": profile["filename"],
                "message": body.message.strip(), "profile": profile, "created": time.time(),
                "resume_contract": lifecycle.resume_contract(), "research_mode": body.research_mode,
                "model": authority.model, "effort": authority.effort, "provider": "dot-assessment-research-mailbox",
                "execution_kind": "trusted_declarative_assessment", "assessment_mode": True,
                "max_calls": authority.max_calls, "max_seconds": authority.max_seconds,
                "max_response_bytes": authority.max_response_bytes, "final_capable": authority.final_capable,
                "provider_verified": False, "usage_available": False, "official_evaluation_authorized": False,
                "reasoning_effort_policy": "as_selected"}
        if combined:
            meta.update(combined_admission_calls=authority.admission_calls,
                        combined_total_calls=authority.planning.max_calls,
                        combined_total_seconds=authority.planning.max_seconds)
        generation = uuid.uuid4().hex
        try:
            folder.mkdir(mode=0o700)
            write_atomic_bytes(folder / "input.csv", content)
            if read_artifact_bytes(folder / "input.csv", limit=MAX_DATA_BYTES) != content:
                raise ValueError("Claimed normalized data changed during staging.")
            _save(folder / "meta.json", meta)
            _save(folder / "state.json", {"status": "running", "messages": [], "tokens": 0, "turn": 0,
                                          "offer": False, "generation": generation, "usage_missing": True})
            # An external mutation must not be discarded as the approved draft.
            if read_artifact_bytes(data, limit=MAX_DATA_BYTES) != content:
                raise ValueError("Draft changed after the host claim.")
            _discard_draft(draft)
            with ledger_lock(folder / "supervisor"):
                process = launcher(folder, claim, generation)
                ref = lifecycle.worker_ref(folder)
                if (not callable(getattr(process, "wait", None)) or type(getattr(process, "pid", None)) is not int
                        or ref.get("pid") != process.pid or ref.get("generation") != generation
                        or type(ref.get("born")) not in (int, float) or not 0 < ref["born"] or not math.isfinite(ref["born"])):
                    raise ValueError("Assessment launcher did not register the exact generation.")
                supervisor.watch(folder, process)
        except Exception:
            # No automatic retry even if the host launch outcome is unknown.
            # If staging did produce a project, retain the facts and request
            # cooperative cancellation; otherwise return a sanitized failure.
            if not (folder / "meta.json").is_file():
                raise HTTPException(409, "평가 실행 권한이 사용되었지만 프로젝트를 준비하지 못했습니다.") from None
            with suppress(OSError):
                (folder / "cancel").touch()
            _save(folder / "state.json", {"status": "failed", "messages": [], "turn": 0, "tokens": 0,
                                          "offer": False, "usage_missing": True, "generation": generation})
        return supervisor.details(folder)

    def _stage_start_combined(prepared):
        # Host-only coordinator callback: preserve exact DEV bytes, register
        # approved residual authority, then use normal assessment launch.
        with lock:
            draft, profile = combined_admission.stage_development(drafts, prepared)
            handle = combined_admission.register_launch(prepared)
            body = Start(draft=prepared.id, name=prepared.name, message=prepared.goal,
                         research_mode=prepared.research_mode, consent=True, assessment_handle=handle)
            view = start_assessment(body, draft, profile, combined_launcher=combined_admission.launcher(prepared))
            if view.get("worker_status") == "failed":
                raise ValueError("Combined launch did not register a live worker.")

    @app.get("/api/combined-sources")
    def combined_sources():
        if marked_registry(getattr(combined_admission,"registry",None)):
            return {"enabled":False,"sources":[]}
        if combined_admission is None:
            return {"enabled": False, "sources": []}
        try:
            return {"enabled": True, "sources": combined_admission.cards()}
        except Exception:
            return {"enabled": False, "sources": []}

    @app.post("/api/combined-sources/{handle}/start")
    def combined_source_start(handle: str, body: CombinedStart):
        reject_legacy_recovery(combined_admission)
        if combined_admission is None:
            raise HTTPException(409, "승인된 단일 원본 평가 연결이 준비되지 않았습니다.")
        try:
            with lock:
                if ((native_loop_admission is not None and native_loop_admission.active())
                        or (bundle_admission is not None and bundle_admission.active())
                        or (equivalence_admission is not None and equivalence_admission.active())
                        or any(p["status"] in ("running","recovering") for p in projects())
                        or (temporal_admission is not None and temporal_admission.active())
                        or (archive_admission is not None and archive_admission.active())):
                    raise ValueError("Another project is processing.")
                return combined_admission.begin(handle, name=body.name, message=body.message,
                    research_mode=body.research_mode, consent=body.consent, stage_and_start=_stage_start_combined)
        except Exception:
            raise HTTPException(409, "승인된 원본과 연구 범위를 확인하세요. 이미 사용한 원본 접수는 다시 시작하지 않아요.") from None

    @app.get("/api/combined-admissions/{ident}")
    def combined_admission_status(ident: str):
        if combined_admission is None:
            raise HTTPException(404, "단일 원본 접수를 찾지 못했습니다.")
        try:
            return combined_admission.status(ident)
        except Exception:
            raise HTTPException(404, "단일 원본 접수를 찾지 못했습니다.") from None

    @app.post("/api/combined-admissions/{ident}/cancel")
    def combined_admission_cancel(ident: str):
        if combined_admission is None:
            raise HTTPException(404, "단일 원본 접수를 찾지 못했습니다.")
        try:
            return combined_admission.cancel(ident)
        except Exception:
            raise HTTPException(409, "단일 원본 접수 상태를 확인하세요.") from None

    def _stage_start_temporal(prepared):
        with lock:
            # Private evaluator Search-only delivery; no normal upload/draft.
            temporal_admission.stage_and_launch(storage,prepared,supervisor)

    @app.get("/api/temporal-sources")
    def temporal_sources():
        if marked_registry(getattr(temporal_admission,"registry",None)):
            return {"enabled":False,"sources":[]}
        if temporal_admission is None:
            return {"enabled":False,"sources":[]}
        try:return {"enabled":True,"sources":temporal_admission.cards()}
        except Exception:return {"enabled":False,"sources":[]}

    @app.post("/api/temporal-sources/{handle}/start")
    def temporal_source_start(handle:str,body:CombinedStart):
        reject_legacy_recovery(temporal_admission)
        if temporal_admission is None:
            raise HTTPException(409,"승인된 시계열 합성 시험 연결이 준비되지 않았습니다.")
        try:
            with lock:
                if ((native_loop_admission is not None and native_loop_admission.active())
                        or (bundle_admission is not None and bundle_admission.active())
                        or (equivalence_admission is not None and equivalence_admission.active())
                        or any(p["status"] in ("running","recovering") for p in projects())
                        or (combined_admission is not None and combined_admission.active())
                        or (archive_admission is not None and archive_admission.active())):
                    raise ValueError("Another project is processing.")
                return temporal_admission.begin(handle,name=body.name,message=body.message,
                    research_mode=body.research_mode,consent=body.consent,stage_and_start=_stage_start_temporal)
        except Exception:
            raise HTTPException(409,"승인된 시계열 합성 자료와 연구 범위를 확인하세요. 이미 사용한 접수는 재시작하지 않아요.") from None

    @app.get("/api/temporal-admissions/{ident}")
    def temporal_admission_status(ident:str):
        if temporal_admission is None:raise HTTPException(404,"시계열 합성 접수를 찾지 못했습니다.")
        try:return temporal_admission.status(ident)
        except Exception:raise HTTPException(404,"시계열 합성 접수를 찾지 못했습니다.") from None

    @app.post("/api/temporal-admissions/{ident}/cancel")
    def temporal_admission_cancel(ident:str):
        if temporal_admission is None:raise HTTPException(404,"시계열 합성 접수를 찾지 못했습니다.")
        try:return temporal_admission.cancel(ident)
        except Exception:raise HTTPException(409,"시계열 합성 접수 상태를 확인하세요.") from None

    def _stage_start_archive(prepared):
        with lock:
            # Private evaluator Search-only delivery; no normal upload/draft.
            archive_admission.stage_and_launch(storage,prepared,supervisor)

    @app.get("/api/archive-sources")
    def archive_sources():
        if marked_registry(getattr(archive_admission,"registry",None)):
            return {"enabled":False,"sources":[]}
        if archive_admission is None:
            return {"enabled":False,"sources":[]}
        try:return {"enabled":True,"sources":archive_admission.cards()}
        except Exception:return {"enabled":False,"sources":[]}

    @app.post("/api/archive-sources/{handle}/start")
    def archive_source_start(handle:str,body:CombinedStart):
        reject_legacy_recovery(archive_admission)
        if archive_admission is None:
            raise HTTPException(409,"승인된 회고적 시계열 연결이 준비되지 않았습니다.")
        try:
            with lock:
                if ((native_loop_admission is not None and native_loop_admission.active())
                        or (bundle_admission is not None and bundle_admission.active())
                        or (equivalence_admission is not None and equivalence_admission.active())
                        or any(p["status"] in ("running","recovering") for p in projects())
                        or (combined_admission is not None and combined_admission.active())
                        or (temporal_admission is not None and temporal_admission.active())):
                    raise ValueError("Another project is processing.")
                return archive_admission.begin(handle,name=body.name,message=body.message,
                    research_mode=body.research_mode,consent=body.consent,stage_and_start=_stage_start_archive)
        except Exception:
            raise HTTPException(409,"승인된 회고적 시계열 자료와 연구 범위를 확인하세요. 이미 사용한 접수는 재시작하지 않아요.") from None

    @app.get("/api/archive-admissions/{ident}")
    def archive_admission_status(ident:str):
        if archive_admission is None:raise HTTPException(404,"회고적 시계열 접수를 찾지 못했습니다.")
        try:return archive_admission.status(ident)
        except Exception:raise HTTPException(404,"회고적 시계열 접수를 찾지 못했습니다.") from None

    @app.post("/api/archive-admissions/{ident}/cancel")
    def archive_admission_cancel(ident:str):
        if archive_admission is None:raise HTTPException(404,"회고적 시계열 접수를 찾지 못했습니다.")
        try:return archive_admission.cancel(ident)
        except Exception:raise HTTPException(409,"회고적 시계열 접수 상태를 확인하세요.") from None

    @app.get("/api/bundle-sources")
    def bundle_sources():
        if marked_registry(getattr(bundle_admission,"registry",None)):
            return {"enabled":False,"sources":[]}
        if bundle_admission is None:
            return {"enabled":False,"sources":[]}
        try:
            return {"enabled":True,"sources":bundle_admission.cards()}
        except Exception:
            return {"enabled":False,"sources":[]}

    @app.post("/api/bundle-sources/{handle}/start")
    def bundle_start(handle:str,body:CombinedStart):
        reject_legacy_recovery(bundle_admission)
        if bundle_admission is None:
            raise HTTPException(409,"승인된 참조표 결합 연구 연결이 없습니다.")
        try:
            with lock:
                if any(rt is not None and rt.active() for rt in (native_loop_admission,equivalence_admission,combined_admission,temporal_admission,archive_admission)) or any(
                        p["status"] in ("running","recovering") for p in projects()):
                    raise ValueError("another_run_active")
                return bundle_admission.begin(handle,name=body.name,message=body.message,
                    research_mode=body.research_mode,consent=body.consent,storage=storage)
        except Exception:
            raise HTTPException(409,"승인 범위와 접수 상태를 확인하세요. 사용된 권한은 재발급되지 않습니다.") from None

    @app.get("/api/bundle-admissions/{ident}")
    def bundle_status(ident:str):
        try:
            return bundle_admission.status(ident)
        except Exception:
            raise HTTPException(404,"해당 참조표 연구 접수 기록이 없습니다.") from None

    @app.post("/api/bundle-admissions/{ident}/cancel")
    def bundle_cancel(ident:str):
        try:
            return bundle_admission.cancel(ident)
        except Exception:
            raise HTTPException(409,"해당 참조표 연구 접수 상태를 확인하세요.") from None

    @app.get("/api/equivalence-sources")
    def equivalence_sources():
        if marked_registry(getattr(equivalence_admission,"registry",None)):
            return {"enabled":False,"sources":[]}
        if equivalence_admission is None:
            return {"enabled":False,"sources":[]}
        try:
            return {"enabled":True,"sources":equivalence_admission.cards()}
        except Exception:
            return {"enabled":False,"sources":[]}

    @app.post("/api/equivalence-sources/{handle}/start")
    def equivalence_start(handle:str,body:CombinedStart):
        reject_legacy_recovery(equivalence_admission)
        if equivalence_admission is None:
            raise HTTPException(409,"승인된 튜플 분리 연구 연결이 없습니다.")
        try:
            with lock:
                if any(rt is not None and rt.active() for rt in (native_loop_admission,bundle_admission,combined_admission,temporal_admission,archive_admission)) or any(
                        p["status"] in ("running","recovering") for p in projects()):
                    raise ValueError("another_run_active")
                return equivalence_admission.begin(handle,name=body.name,message=body.message,
                    research_mode=body.research_mode,consent=body.consent,storage=storage)
        except Exception:
            raise HTTPException(409,"승인 범위와 접수 상태를 확인하세요. 사용된 권한은 재발급되지 않습니다.") from None

    @app.get("/api/equivalence-admissions/{ident}")
    def equivalence_status(ident:str):
        try:
            return equivalence_admission.status(ident)
        except Exception:
            raise HTTPException(404,"해당 튜플 연구 접수 기록이 없습니다.") from None

    @app.post("/api/equivalence-admissions/{ident}/cancel")
    def equivalence_cancel(ident:str):
        try:
            return equivalence_admission.cancel(ident)
        except Exception:
            raise HTTPException(409,"해당 튜플 연구 접수 상태를 확인하세요.") from None

    @app.get("/api/native-loop-sources")
    def native_loop_sources():
        if native_loop_admission is not None:
            with suppress(Exception):
                return {"enabled":True,"sources":native_loop_admission.cards()}
        return {"enabled":False,"sources":[]}

    @app.post("/api/native-loop-sources/{handle}/start")
    def native_loop_start(handle: str, body: CombinedStart):
        if native_loop_admission is None:
            raise HTTPException(409,"승인된 반복 탐색 연구 연결이 없습니다.")
        try:
            with lock:
                if any(rt is not None and rt.active() for rt in (bundle_admission,equivalence_admission,combined_admission,temporal_admission,archive_admission)) or any(
                        p["status"] in ("running","recovering") for p in projects()):
                    raise ValueError("another_run_active")
                return native_loop_admission.begin(handle,name=body.name,message=body.message,
                    research_mode=body.research_mode,consent=body.consent,storage=storage)
        except Exception:
            raise HTTPException(409,"승인 범위와 접수 상태를 확인하세요. 이미 사용한 권한은 재발급하지 않습니다.") from None

    @app.get("/api/native-loop-admissions/{ident}")
    def native_loop_status(ident: str):
        try:
            return native_loop_admission.status(ident)
        except Exception:
            raise HTTPException(404,"해당 반복 탐색 연구 접수가 없습니다.") from None

    @app.post("/api/native-loop-admissions/{ident}/cancel")
    def native_loop_cancel(ident: str):
        try:
            return native_loop_admission.cancel(ident)
        except Exception:
            raise HTTPException(409,"해당 반복 탐색 연구 접수 상태를 확인하세요.") from None

    @app.post("/api/projects")
    def start(body: Start):
        if not body.consent or not body.message.strip() or not body.name.strip():
            raise HTTPException(400, "분석 목표와 프로젝트 이름을 입력하고 전송 범위를 확인하세요.")
        with lock:
            if native_loop_admission is not None and native_loop_admission.active():
                raise HTTPException(409,"승인된 반복 탐색 연구를 처리 중이에요.")
            if bundle_admission is not None and bundle_admission.active():
                raise HTTPException(409,"승인된 참조표 결합 연구를 처리 중이에요.")
            if equivalence_admission is not None and equivalence_admission.active():
                raise HTTPException(409,"승인된 튜플 분리 연구를 처리 중이에요.")
            if combined_admission is not None and combined_admission.active():
                raise HTTPException(409, "승인된 단일 원본 접수를 처리 중이에요.")
            if temporal_admission is not None and temporal_admission.active():
                raise HTTPException(409,"승인된 시계열 합성 접수를 처리 중이에요.")
            if archive_admission is not None and archive_admission.active():
                raise HTTPException(409,"승인된 회고적 시계열 접수를 처리 중이에요.")
            if body.assessment_handle is not None and (assessment_registry is None or assessment_launcher is None):
                raise HTTPException(409, "별도로 승인된 평가 연결이 아직 준비되지 않았습니다.")
            draft = _checked(drafts, body.draft)
            profile = read_json(draft / "profile.json")
            if (profile.get("combined_admission_only") is True
                    or (combined_admission is not None and combined_admission.managed(body.draft))):
                raise HTTPException(409, "단일 원본에서 분리한 자료는 승인된 평가 접수로만 실행할 수 있어요.")
            if body.assessment_handle is not None:
                return start_assessment(body, draft, profile)
            if "local_parquet_inspection" in profile:
                from .studio_native_parquet import _CHECK_MESSAGE

                raise HTTPException(400, _CHECK_MESSAGE)
            try:
                from .studio_composite_contract import reject_unapproved_composite_options

                reject_unapproved_composite_options(body.options)
                diagnostic = _dot_dev_settings(body, profile)
                cfg = {} if body.options is None or profile.get("tables") else build_config(profile, body.options)
                settings = diagnostic if diagnostic is not None else conn.settings()
                _input_files(draft, profile)
            except (OSError, ArtifactIntegrityError):
                raise HTTPException(400, "첨부한 파일을 확인할 수 없어요. 다시 첨부하세요.") from None
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            if any(p["status"] in ("running", "recovering") for p in projects()):
                raise HTTPException(409, "다른 프로젝트가 처리 중이에요. 답변 대기 상태가 되거나 작업이 끝나면 시작할 수 있어요.")
            folder = storage / body.draft
            folder.mkdir()
            meta = {"id": folder.name, "name": body.name.strip(), "filename": profile["filename"],
                    "resume_contract": lifecycle.resume_contract(),
                    "message": body.message.strip(), "profile": profile, "config": cfg, "created": time.time(),
                    "research_mode": body.research_mode, "max_tokens": body.max_tokens, "max_seconds": body.max_seconds,
                    "input_price": body.input_price, "output_price": body.output_price,
                    "public_research": body.public_research, "search_only": body.search_only,
                    "model": settings["model"], "provider": settings["provider"], "effort": settings.get("effort", ""),
                    "reasoning_effort_policy": ("adaptive" if settings.get("allow_brief_effort", True)
                                                else "as_selected")}
            if diagnostic is not None:
                meta.update(dev_only=True, provider_verified=False, usage_available=False,
                            dot_dev=body.dot_dev.model_dump(), execution_kind=diagnostic["execution_kind"],
                            max_calls=diagnostic["max_calls"], max_response_bytes=diagnostic["max_response_bytes"])
            if profile.get("tables"):
                meta.update(source_profile=profile, desktop=native)
            data = _draft_data(profile)
            (draft / data).rename(folder / data)
            _save(folder / "meta.json", meta)
            (draft / "profile.json").unlink()
            draft.rmdir()
            try:
                with ledger_lock(folder / "supervisor"):
                    process = _start_worker(folder, settings, uuid.uuid4().hex)
                    supervisor.watch(folder, process)
            except (OSError, psutil.Error):
                if not (folder / "state.json").is_file():
                    _save(folder / "state.json", {"status": "failed", "messages": [], "tokens": 0,
                          "error": "프로그램을 시작하지 못했습니다. 설치 상태와 디스크 공간을 확인하세요."})
            return supervisor.details(folder)

    @app.get("/api/projects/{ident}")
    def project(ident: str):
        return supervisor.details(_checked(storage, ident))

    @app.get("/api/projects/{ident}/events")
    async def events(ident: str):
        folder = _checked(storage, ident)

        async def watch():
            previous = ""
            while True:
                data = await asyncio.to_thread(supervisor.details, folder)
                encoded = json.dumps(data, ensure_ascii=False)
                if previous != encoded:
                    yield f"data: {encoded}\n\n"
                    previous = encoded
                if data["status"] not in ("running", "waiting", "recovering"):
                    break
                await asyncio.sleep(1)
        return StreamingResponse(watch(), media_type="text/event-stream")

    @app.post("/api/projects/{ident}/reply")
    def reply(ident: str, body: Reply):
        folder = _checked(storage, ident)
        with lock:
            meta, state = _status(folder)
            if _is_assessment(meta):
                try:
                    if not body.generation or not body.card_sha256:
                        raise ValueError("Assessment reply missing exact card.")
                    with ledger_lock(folder / "assessment-dialogue"):
                        # Re-read under cross-process lock, never overwrite an
                        # already authored answer, even during worker handoff.
                        meta, state = _status(folder)
                        card = lifecycle.current_assessment_card(folder, state)
                        if (body.generation != card["generation"] or body.turn != card["turn"]
                                or not secrets.compare_digest(body.card_sha256, card["card_sha256"])):
                            raise ValueError("Assessment reply belongs to another card.")
                        if any(p["id"] != ident and p["status"] in ("running", "recovering") for p in projects()):
                            raise ValueError("Another project is running.")
                        path = lifecycle.assessment_reply_path(folder, card["generation"], card["turn"])
                        _save(path, lifecycle.assessment_reply_record(card, body.text))
                except (OSError, ArtifactIntegrityError, KeyError, TypeError, ValueError, AttributeError):
                    raise HTTPException(409, "이미 답했거나 상담 질문이 바뀌었습니다. 최신 평가 질문을 확인하세요.") from None
                return {"ok": True}
            if body.generation is not None or body.card_sha256 is not None:
                raise HTTPException(422, "일반 상담에는 평가 전용 답변 식별자를 사용하지 않습니다.")
            answer = {"text": body.text.strip()}
            if state["status"] != "waiting" or body.turn != state["turn"] or not answer["text"]:
                raise HTTPException(409, "이미 답한 질문이거나 빈 답변입니다. 최신 질문을 확인하세요.")
            if any(p["id"] != ident and p["status"] in ("running", "recovering") for p in projects()):
                raise HTTPException(409, "다른 프로젝트가 처리 중이에요. 답변 대기 상태가 되거나 작업이 끝나면 보내세요.")
            _save(folder / f"reply-{body.turn}.json", answer)
        return {"ok": True}

    @app.post("/api/projects/{ident}/cancel")
    def cancel(ident: str):
        folder = _checked(storage, ident)
        if _is_native_loop(read_json(folder / "meta.json")):
            native_loop_cancel(ident)
            return supervisor.details(folder)
        if _is_bundle_assessment(read_json(folder / "meta.json")):
            bundle_cancel(ident)
            return supervisor.details(folder)
        if _is_equivalence_assessment(read_json(folder / "meta.json")):
            equivalence_cancel(ident)
            return supervisor.details(folder)
        with lock:
            if supervisor.visible(folder, lambda project: _status(project)[1])["status"] in ("running", "waiting", "recovering"):
                (folder / "cancel").touch()
                threading.Thread(target=_stop, args=(folder,), daemon=True).start()
        return _details(folder)

    @app.post("/api/projects/{ident}/delete")
    def delete_project(ident: str):
        with lock:
            folder = _checked(storage, ident)
            try:
                require_plain(folder)
                meta, state = _status(folder)
                if meta.get("id") != ident:
                    raise HTTPException(404, "프로젝트를 찾지 못했습니다.")
                if state["status"] not in {"completed", "failed", "cancelled", _DEV_TERMINAL}:
                    raise HTTPException(409, "상담이나 연구를 마치거나 중단한 뒤 삭제하세요.")
                if ident in in_use or _process(folder) or ident in supervisor.watching:
                    raise HTTPException(409, "작업을 정리하고 있어요. 잠시 뒤 다시 삭제하세요.")
                # Never traverse a linked directory or a Windows junction into an original data location.
                for directory, subdirs, _ in os.walk(folder):
                    for child in subdirs:
                        require_plain(Path(directory) / child)
                shutil.rmtree(folder)
            except (OSError, ArtifactIntegrityError, ValueError, KeyError):
                raise HTTPException(409, "프로젝트 폴더와 사용 중인 파일을 확인한 뒤 다시 삭제하세요.") from None
        return {"ok": True}

    @app.post("/api/projects/{ident}/resume")
    def resume(ident: str, skip_remaining_comparisons: bool = False):
        with lock:
            folder = _checked(storage, ident)
            if _is_assessment(read_json(folder / "meta.json")):
                raise HTTPException(409, "이미 사용된 평가 실행 권한은 재개하거나 다시 실행하지 않아요.")
            if (folder / "cancel").exists() and _process(folder):
                raise HTTPException(409, "이전 연구를 중단하고 있어요. 잠시 후 다시 시도하세요.")
            if ident in in_use or any(p["status"] in ("running", "recovering") for p in projects()):
                raise HTTPException(409, "다른 작업을 처리하고 있어요. 잠시 뒤 다시 시도하세요.")
            try:
                process = _resume_project(folder, conn.settings(), skip_remaining_comparisons=skip_remaining_comparisons)
                supervisor.watch(folder, process)
            except (OSError, psutil.Error, ArtifactIntegrityError, ValueError, KeyError, TypeError):
                raise HTTPException(409, "기존 상담 기록과 해당 AI 모델의 연결 상태를 확인하세요.") from None
            return supervisor.details(folder)

    @app.post("/api/projects/{ident}/retry")
    def retry(ident: str):
        with use_project(ident) as folder:
            return copy_for_retry(folder)

    def copy_for_retry(folder):
        meta, state = _status(folder)
        if _is_assessment(meta):
            raise HTTPException(409, "이미 사용된 평가 실행 권한은 재시도하거나 복제하지 않아요.")
        if meta.get("dev_only") is True or meta.get("provider") == "dot-dev-mailbox":
            raise HTTPException(409, "Dot DEV 응답 확인 기록은 재시도하거나 복제하지 않아요.")
        if state["status"] not in ("failed", "cancelled"):
            raise HTTPException(409, "중단된 의뢰만 다시 준비할 수 있습니다.")
        profile = meta.get("source_profile", meta["profile"]).copy()
        if meta.get("large"):
            # Retrying an older local-only project now starts a regular consultation.
            profile.pop("large", None)
            profile["storage"] = "parquet"
        try:
            files = _input_files(folder, profile)
            with tempfile.TemporaryDirectory(dir=drafts) as tmp:
                staged = Path(tmp)
                if profile.get("tables"):
                    (staged / "sources").mkdir()
                for path in files:
                    shutil.copyfile(path, staged / path.relative_to(folder))
                return save_draft(staged, profile, [profile.get("filename", meta["filename"])])
        except (OSError, ArtifactIntegrityError):
            raise HTTPException(400, "프로젝트의 원본 자료와 디스크 공간을 확인하세요.") from None

    def report_files(ident):
        folder = _checked(storage, ident)
        detail = _details(folder)
        if not detail["report"]:
            raise HTTPException(404, "보고서가 아직 준비되지 않았습니다.")
        directory = folder / "run/08_report"
        if directory.resolve() != folder.resolve() / "run/08_report":
            raise HTTPException(404, "보고서 경로를 확인하세요.")
        return folder, detail, directory

    @app.post("/api/projects/{ident}/pdf")
    def prepare_pdf(ident: str):
        # Only a Studio action may launch a browser. Keep downloads same-origin for WebView2.
        from .reporting.customer_report import export_customer_report_pdf

        if _is_assessment(read_json(_checked(storage, ident) / "meta.json")):
            raise HTTPException(409, "평가 보고서는 검증된 HTML 또는 Markdown으로만 제공됩니다.")
        _, _, directory = report_files(ident)
        source = directory / "customer_report.html"
        target = directory / "customer_report.pdf"
        with pdf_lock, use_project(ident):
            if source.is_symlink() or target.is_symlink():
                raise HTTPException(404, "보고서 경로를 확인하세요.")
            try:
                if not target.is_file() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
                    export_customer_report_pdf(source, target)
            except (OSError, RuntimeError):
                raise HTTPException(503, "PDF를 만들지 못했어요. HTML을 받아 Chrome이나 Edge에서 인쇄 후 PDF로 저장하세요.") from None
        return {"ok": True}

    @app.get("/api/projects/{ident}/files/{kind}")
    def download(ident: str, kind: str, inline: bool = False):
        meta = read_json(_checked(storage,ident)/"meta.json")
        if _is_assessment(meta):
            from urllib.parse import quote
            from fastapi.responses import Response

            publication_service=(native_loop_publication if _is_native_loop(meta) else
                bundle_publication if _is_bundle_assessment(meta) else
                equivalence_publication if _is_equivalence_assessment(meta) else
                archive_publication if _is_archive_assessment(meta) else
                temporal_publication if _is_temporal_assessment(meta) else assessment_publication)
            with use_project(ident) as folder:
                if kind in _DEV_FORMATS:
                    # An independent Final, if present, takes precedence on
                    # every surface; never reinterpret its normal report URL.
                    service=(native_loop_publication if _is_native_loop(meta) else bundle_publication if _is_bundle_assessment(meta) else development_publication)
                    if service is None or not supervisor.details(folder).get("development_report_verified"):
                        raise HTTPException(404, "검증된 개발 보고서가 없습니다.")
                    publication_service = service
                if publication_service is None:
                    raise HTTPException(404, "검증된 평가 결과가 아직 없습니다.")
                try:
                    content, media, name = publication_service.report(ident, kind)
                except (OSError, ValueError, ArtifactIntegrityError):
                    raise HTTPException(404, "검증된 평가 파일이 아직 없습니다.") from None
                headers = {} if inline and kind in ("report", "development_report") else {
                    "Content-Disposition": "attachment; filename*=UTF-8''" + quote(name)}
                return Response(content, media_type=media, headers=headers)
        folder, detail, directory = report_files(ident)
        if kind == "report":
            return FileResponse(directory / "customer_report.html", media_type="text/html",
                                filename=None if inline else "분석보고서.html")
        if kind == "pdf":
            target = directory / "customer_report.pdf"
            if not target.is_file() or target.is_symlink():
                raise HTTPException(404, "PDF가 아직 준비되지 않았습니다.")
            return FileResponse(target, media_type="application/pdf", filename="분석보고서.pdf")
        if kind == "markdown":
            return FileResponse(directory / "customer_report.md", filename="분석보고서.md")
        if kind in ("template", "input_template.csv") and detail["can_predict"]:
            return FileResponse(directory / "input_template.csv", filename="입력양식.csv")
        if kind in (item["id"] for item in detail["predictions"]) and detail["can_predict"]:
            return FileResponse(folder / "predictions" / f"{kind}.csv", filename="예측결과.csv")
        raise HTTPException(404, "파일을 찾지 못했습니다.")

    @app.post("/api/projects/{ident}/review-prediction")
    def review_prediction(ident: str):
        from .studio_worker import _Stopped, review_completed_prediction

        with use_project(ident) as folder:
            if not _details(folder)["can_review_prediction"]:
                raise HTTPException(409, "독립 평가를 통과하고 예측 범위를 아직 검토하지 않은 연구만 가능해요.")
            try:
                review_completed_prediction(folder, conn.settings())
            except _Stopped as error:
                raise HTTPException(409, str(error)) from None
            except (OSError, ValueError, ArtifactIntegrityError):
                raise HTTPException(409, "기존 AI 모델의 연결과 평가 기록을 확인하세요. 원래 평가 결과는 유지됩니다.") from None
            return supervisor.details(folder)

    @app.post("/api/projects/{ident}/predict-current")
    def predict_current(ident: str):
        from .studio_prediction import forecast_next_period

        with use_project(ident) as folder:
            detail = _details(folder)
            if not detail["can_forecast"]:
                raise HTTPException(409, "현재 자료로 합의한 기간을 예측할 수 있는지 먼저 검토하세요.")
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                result = Path(tmp) / "result.csv"
                try:
                    summary = forecast_next_period(folder / "run", folder / desktop.input_name(detail["profile"]), result)
                except (OSError, ValueError, RuntimeError, ArtifactIntegrityError):
                    raise HTTPException(400, "최근 자료에서 날짜와 고정 속성을 확인하지 못했어요. 입력 양식에 예측할 값을 넣어 주세요.") from None
                return publish_prediction(folder, result, summary)

    @app.post("/api/projects/{ident}/predict-bundle-fact")
    def predict_bundle_fact(ident: str, file: UploadFile):
        with use_project(ident) as folder:
            meta=read_json(folder/"meta.json")
            service=native_loop_publication if _is_native_loop(meta) else bundle_publication if _is_bundle_assessment(meta) else None
            if service is None:
                raise HTTPException(409,"검증된 참조표 결합 평가가 필요합니다.")
            try:
                return service.predict_new_fact(ident,file.file.read(MAX_DATA_BYTES+1))
            except (OSError, ValueError, ArtifactIntegrityError):
                raise HTTPException(409,"새 사실표의 입력 양식 또는 보관된 참조표를 확인하세요. 같은 판본의 원본 참조표를 포함한 ZIP도 사용할 수 있습니다.") from None

    @app.post("/api/projects/{ident}/predict-bundle")
    def predict_bundle(ident: str, file: UploadFile):
        with use_project(ident) as folder:
            meta=read_json(folder/"meta.json")
            service=native_loop_publication if _is_native_loop(meta) else bundle_publication if _is_bundle_assessment(meta) else None
            if service is None:
                raise HTTPException(409,"검증된 참조표 결합 평가가 필요합니다.")
            try:
                return service.predict_bundle(ident,file.file.read(MAX_DATA_BYTES+1))
            except (OSError, ValueError, ArtifactIntegrityError):
                raise HTTPException(409,"타깃 없는 새 사실표와 같은 판본의 원본 참조표를 담은 ZIP을 확인하세요.") from None

    @app.post("/api/projects/{ident}/predict")
    def predict(ident: str, file: UploadFile):
        with use_project(ident) as folder:
            return run_prediction(folder, file=file)

    @app.post("/api/projects/{ident}/desktop-predict")
    def desktop_predict(ident: str, request: desktop.Selection):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        with use_project(ident) as folder:
            return run_prediction(folder, selection=request)

    def run_prediction(folder, *, file=None, selection=None):
        meta=read_json(folder/"meta.json")
        if _is_bundle_assessment(meta):
            raise HTTPException(409,"참조표 결합 연구의 새 입력은 ZIP 묶음으로 받습니다.")
        if _is_assessment(meta):
            publication_service=(native_loop_publication if _is_native_loop(meta) else
                equivalence_publication if _is_equivalence_assessment(meta) else
                archive_publication if _is_archive_assessment(meta) else
                temporal_publication if _is_temporal_assessment(meta) else assessment_publication)
            if selection is not None or file is None:
                raise HTTPException(409, "검증된 평가의 입력 양식에 맞는 CSV 파일을 첨부하세요.")
            if publication_service is None:
                raise HTTPException(409, "검증된 평가 결과가 아직 없습니다.")
            try:
                # Read the bounded original feature-only CSV. Never run the
                # stock ingestion/auto-column transform or joblib predictor.
                data = file.file.read(MAX_DATA_BYTES + 1)
                if len(data) > MAX_DATA_BYTES:
                    raise ValueError("Assessment prediction exceeds its input limit.")
                return publication_service.predict(folder.name, data)
            except (OSError, ValueError, ArtifactIntegrityError):
                raise HTTPException(409, "검증된 평가 결과와 입력 양식에 맞는 수치 CSV를 확인하세요.") from None
        if not _details(folder)["can_predict"]:
            raise HTTPException(409, "독립 평가에서 사용이 승인된 프로젝트가 필요합니다.")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp)
            if selection is not None:
                profile, _ = import_selection(selection, temp, prediction=True)
            else:
                profile = _ingest([file], temp, prediction=True)
            data = temp / desktop.input_name(profile)
            with (folder / "run/08_report/input_template.csv").open(encoding="utf-8-sig", newline="") as f:
                expected = set(next(csv.reader(f)))
            columns = set(profile["columns"])
            if expected != columns:
                missing = ", ".join(sorted(expected-columns)[:10])
                extra = ", ".join(sorted(columns-expected)[:10])
                raise HTTPException(400, f"입력 양식과 열이 다릅니다. 빠진 열은 {missing or '없음'}, 추가된 열은 {extra or '없음'}입니다.")
            result = temp / "result.csv"
            try:
                meta = read_json(folder / "meta.json")
                if meta.get("large"):
                    from .studio_large_model import predict_large
                    summary = {"rows": predict_large(folder / "run/model", data, result)}
                else:
                    from .studio_prediction import predict_new_data
                    summary = predict_new_data(folder / "run", data, result,
                                               observed_source=folder / desktop.input_name(meta["profile"]))
                if summary["rows"] != profile["rows"]:
                    raise ValueError("Prediction row count mismatch.")
            except Exception:
                raise HTTPException(400, "값의 형식과 날짜, 중복 ID를 확인하세요. 연구 당시 설치 환경과 승인 기록도 필요합니다.") from None
            return publish_prediction(folder, result, summary)

    def publish_prediction(folder, result, summary):
        name = uuid.uuid4().hex
        out = folder / "predictions"
        out.mkdir(exist_ok=True)
        require_plain(out)
        result.rename(out / f"{name}.csv")
        return {"id": name, "rows": summary["rows"], "actions": summary.get("actions"),
                **({"date": summary["date"]} if "date" in summary else {})}

    return app


def _warm_windows_inference(platform):
    """Load native inference dependencies on the process thread before HTTP handlers."""
    if platform != "win32":
        return
    try:
        import_module(".studio_prediction", __package__)
    except ModuleNotFoundError as error:
        # Studio's standalone install need not include the model-lab extra.
        optional = {"duckdb", "numpy", "pandas", "pyarrow", "pandera", "scipy", "sklearn"}
        if error.name not in optional:
            raise


def main():
    import uvicorn
    # The source launcher also needs the current Codex runtime. A legacy PATH
    # binary may not support app-server --stdio or the selected reasoning effort.
    desktop.configure_desktop()
    # On Windows, a cold DLL load from an AnyIO request thread can hang
    # the first completed-study GET (and the following prediction request).
    _warm_windows_inference(sys.platform)
    root = project_root()
    storage = Path(os.getenv("AUTOML_STUDIO_DIR") or Path.home() / ".harness" / "studio" / "projects").resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        token = secrets.token_urlsafe(32)
        url = f"{origin}/#launch={token}"
        drops = None
        if os.getenv("AUTOML_DESKTOP") == "1" and os.getenv("AUTOML_DESKTOP_PARENT_PID") and sys.stdin:
            drops = desktop.NativeDrops(desktop.drop_messages(sys.stdin.buffer))
        app = create_app(storage, origin, token, root=root, drops=drops)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        if os.getenv("AUTOML_DESKTOP") == "1":
            desktop.watch_parent(server)

        def open_window():
            while not server.started and not server.should_exit:
                time.sleep(.1)
            if server.started:
                print(f"\nAutoML이 준비됐습니다. 이 창을 열어 두세요.\n{url}\n주소를 공유하지 마세요.\n"
                      f"내 프로젝트 폴더  {storage}\n", flush=True)
                if not os.environ.get("AUTOML_NO_BROWSER"):
                    webbrowser.open(url)
        threading.Thread(target=open_window, daemon=True).start()
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
