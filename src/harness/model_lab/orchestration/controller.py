"""Persistent, budgeted candidate design with a single private promotion."""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from harness.broker import APITransport, RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import autonomous_model_design_instruction, canonical_json
from harness.contracts.common import canonical_sha256

from .. import components, kitchen, referee
from ..candidates import CandidateDesignTurn, assemble_candidate, load_bundle, save_bundle, validate_library_request
from ..design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract, execution_contract_to_referee_recipe,
)
from .context import (build_model_design_context, build_search_data_profile, candidate_memory,
                      project_search_feedback, safe_error, safe_error_fields)
from .journal import DesignJournal, atomic_json
from .policy import DesignBudget, preserves_secondary_gates, select_final_candidate
from .schema import candidate_design_schema, decode_candidate_turn


def _load(value, model):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text(encoding="utf-8-sig"))
    if isinstance(value, model):
        value = value.model_dump(mode="json")
    return model.model_validate(value)


def _package_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _import_available(name):
    # Only a validated top-level name reaches find_spec; no package __init__ runs.
    return importlib.util.find_spec(name) is not None


def _install(package_name, *, timeout_seconds):
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-input", "--", package_name], shell=False, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_seconds)


class _LibraryDenied(ValueError):
    """Carries only a host-defined public reason code, never provider output."""


class IterativeDesignController:
    """Evaluator injections follow referee.run_development's call signature.

    Runtime limits are admission limits for synchronous transports/evaluators: an
    in-flight call may finish after the deadline, but no subsequent work starts.
    Interrupted evaluation reservations are never replayed (at-most-once). A crash
    after an external effect and before its result commits stops that evaluation.
    """

    def __init__(self, transport: APITransport, *, prompts_dir: Path, budget: DesignBudget | None = None,
                 evaluator=None, library_installer=None):
        self.transport = transport
        self.prompts_dir = Path(prompts_dir)
        self.budget = budget or DesignBudget()
        self.evaluator = evaluator or referee.run_development
        self.library_installer = library_installer or _install

    def run(self, design_package, execution_contract, development_path, output_dir, *, resume=False) -> dict:
        package = _load(design_package, ValidatedDesignPackage)
        contract = _load(execution_contract, ExecutionContract)
        rebuilt = build_execution_contract(package, contract.model_dump(mode="json"))
        if rebuilt != contract:
            raise ValueError("ExecutionContract differs from the validated design package.")
        if not (contract.confirmation_folds or contract.confirmation_fraction is not None):
            raise ValueError("Design runs require a locked Confirmation partition.")
        development_path, output_dir = Path(development_path).resolve(), Path(output_dir).resolve()
        instruction = autonomous_model_design_instruction(self.prompts_dir)
        # Hash bytes locally; neither the bytes nor their path enter an LLM request.
        binding = {"package": canonical_sha256(package.model_dump(mode="json")),
                   "contract": canonical_sha256(contract.model_dump(mode="json")),
                   "development": hashlib.sha256(development_path.read_bytes()).hexdigest(),
                   "instruction": hashlib.sha256(instruction.encode()).hexdigest(),
                   "budget": canonical_sha256(self.budget.model_dump(mode="json"))}
        journal = DesignJournal(output_dir)
        with journal.exclusive():
            if resume:
                state = journal.restore()
                if state["binding"] != binding:
                    raise ValueError("Resume inputs, instructions or budget differ from the saved run.")
                if state["phase"] in {"DONE", "STOPPED", "FAILED"}:
                    return self._result(state, output_dir)
                # A killed process cannot report its last call's duration. Charge
                # the unaccounted wall interval conservatively, including downtime.
                state["elapsed_seconds"] += max(0., time.time() - state["checkpoint_at"])
                for entry in state["candidates"]:
                    if entry["evaluation_status"] == "reserved":
                        entry["evaluation_status"] = "interrupted"
                if state["confirmation"] is not None:
                    if state["confirmation"]["status"] == "completed" and state["status"] == "ready_for_holdout":
                        self._freeze(output_dir, state["selected_bundle_id"], contract)
                        state["phase"] = "DONE"
                        journal.record(state, "freeze_recovered")
                        return self._result(state, output_dir)
                    # Includes the ambiguous crash window after evaluator return.
                    state.update(phase="STOPPED", status="confirmation_interrupted")
                    journal.record(state, "confirmation_not_replayed")
                    return self._result(state, output_dir)
            else:
                if journal.journal_path.exists() or journal.state_path.exists() or (output_dir / "recipe.json").exists():
                    raise ValueError("Design output already exists; use resume=True.")
                state = {"version": 1, "binding": binding, "phase": "VALIDATE_DESIGN", "status": "running",
                         "turns": 0, "candidate_attempts": 0, "inspect_turns": 0, "library_requests": 0,
                         "elapsed_seconds": 0., "checkpoint_at": time.time(),
                         "extra_allowed_modules": [], "inspected_components": [],
                         "feedback": [], "candidates": [], "confirmation": None, "selected_bundle_id": None}
                journal.record(state, "validated")
            recipe = execution_contract_to_referee_recipe(contract)
            search_data_profile = build_search_data_profile(development_path, contract)
            recipe_path = output_dir / "recipe.json"
            atomic_json(recipe_path, recipe)
            started = time.monotonic()
            previous_elapsed = state["elapsed_seconds"]

            def checkpoint(phase, event=None):
                state["phase"] = phase
                state["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
                state["checkpoint_at"] = time.time()
                journal.record(state, event or phase)

            def remaining():
                elapsed = previous_elapsed + time.monotonic() - started
                return {"turns": max(0, self.budget.max_turns - state["turns"]),
                        "candidates": max(0, self.budget.max_candidates - state["candidate_attempts"]),
                        "inspect_turns": max(0, self.budget.max_inspect_turns - state["inspect_turns"]),
                        "library_requests": max(0, self.budget.max_library_requests - state["library_requests"]),
                        "runtime_seconds": max(0., self.budget.max_runtime_seconds - elapsed)}

            def feedback(action, status, code, **details):
                item = {"action": action, "status": status, "code": code, **details}
                validate_output(item, instruction)
                state["feedback"].append(item)
                checkpoint("RETURN_FEEDBACK")

            try:
                while (state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}
                       and remaining()["turns"] and remaining()["candidates"] and remaining()["runtime_seconds"]):
                    checkpoint("PREPARE_CONTEXT")
                    context = build_model_design_context(
                        package, contract, extra_allowed_modules=state["extra_allowed_modules"],
                        inspected_components=state["inspected_components"], candidates=state["candidates"],
                        remaining_budget=remaining(), feedback=state["feedback"], system_instruction=instruction,
                        search_data_profile=search_data_profile,
                    )
                    request = RoleContext(messages=(("system", instruction), ("user", canonical_json(context))),
                                          role="model_design", schema_name="CandidateDesignTurn",
                                          schema_json=canonical_json(candidate_design_schema()))
                    state["turns"] += 1
                    checkpoint("WAIT_FOR_DESIGN", "turn_reserved")
                    action = "invalid"
                    try:
                        response = self.transport.send(request)
                        if response.status != "completed" or not response.output:
                            feedback(action, "rejected", "transport_not_completed")
                            continue
                        if len(response.output.encode("utf-8")) > 1024 * 1024:
                            raise ValueError("Design response exceeds the size limit.")
                        raw = json.loads(response.output)
                        if not isinstance(raw, dict):
                            raise ValueError("Expected one candidate action.")
                        action = raw.get("action")
                        if action not in {"inspect_component", "request_library", "submit_candidate",
                                          "needs_enrichment", "stop_and_promote"}:
                            action = "invalid"
                        # Charge attempts before semantic/static validation, including dangerous requests.
                        counter, limit = {
                            "submit_candidate": ("candidate_attempts", self.budget.max_candidates),
                            "inspect_component": ("inspect_turns", self.budget.max_inspect_turns),
                            "request_library": ("library_requests", self.budget.max_library_requests),
                        }.get(action, (None, None))
                        if counter:
                            if state[counter] >= limit:
                                feedback(action, "denied", "action_budget_exhausted")
                                continue
                            state[counter] += 1
                        checkpoint("VALIDATE_CANDIDATE", "action_reserved")
                        raw = decode_candidate_turn(raw)
                        validate_output(raw, instruction)
                        turn = CandidateDesignTurn.model_validate(raw)
                        if turn.execution_contract_id != contract.contract_id:
                            raise ValueError("Execution contract mismatch.")
                        if not remaining()["runtime_seconds"]:
                            break
                        if action == "inspect_component":
                            inspected = [components.inspect_component(name) for name in turn.component_ids]
                            by_id = {item["component_id"]: item for item in state["inspected_components"]}
                            by_id.update({item["component_id"]: item for item in inspected})
                            state["inspected_components"] = list(by_id.values())
                            feedback(action, "completed", "component_source_available")
                        elif action == "request_library":
                            self._request_library(turn, state, remaining()["runtime_seconds"])
                            feedback(action, "approved", "import_approved")
                        elif action == "needs_enrichment":
                            state["enrichment"] = {"missing_signals": turn.missing_signals, "reason": turn.reason}
                            state["status"] = "needs_enrichment"
                            checkpoint("STOPPED")
                            return self._result(state, output_dir)
                        elif action == "stop_and_promote":
                            checkpoint("SELECT_FINAL")
                            break
                        elif action == "submit_candidate":
                            parent = None
                            if turn.patch:
                                parent_entry = next((c for c in state["candidates"]
                                                     if c["bundle_id"] == turn.patch.parent_bundle_id), None)
                                if parent_entry is None:
                                    raise ValueError("Unknown patch parent.")
                                parent = load_bundle(output_dir / "bundles" / parent_entry["bundle_id"])
                            bundle = assemble_candidate(turn, contract, parent_bundle=parent,
                                                        extra_allowed_modules=state["extra_allowed_modules"])
                            if any(c["bundle_id"] == bundle.bundle_id or c["source_sha256"] == bundle.source_sha256
                                   for c in state["candidates"]):
                                feedback(action, "skipped", "candidate_already_reserved_or_evaluated")
                                continue
                            bundle_dir = output_dir / "bundles" / bundle.bundle_id
                            save_bundle(bundle, bundle_dir)
                            entry = {**candidate_memory(bundle), "evaluation_status": "reserved"}
                            validate_output(entry, instruction)
                            state["candidates"].append(entry)
                            checkpoint("SEARCH_EVALUATE", "search_reserved")
                            try:
                                report = self.evaluator(
                                    bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                                    output_dir / "search" / bundle.bundle_id, evaluate_confirmation=False,
                                    extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                                    candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                                )
                                entry["search"] = project_search_feedback(report, recipe)
                                entry["evaluation_status"] = "completed"
                                if parent is not None and "search" in parent_entry:
                                    entry["preserves_secondary_gates"] = preserves_secondary_gates(
                                        parent_entry["search"], entry["search"], recipe)
                            except Exception as error:
                                entry["evaluation_status"] = "failed"
                                feedback(action, "rejected", safe_error(error), **safe_error_fields(error, bundle.source_code))
                                continue
                            feedback(action, "completed", "search_feedback_available")
                    except Exception as error:
                        code = str(error) if isinstance(error, _LibraryDenied) else safe_error(error)
                        feedback(action, "denied" if action == "request_library" else "rejected", code,
                                 **safe_error_fields(error))
                checkpoint("SELECT_FINAL")
                selected = select_final_candidate(state["candidates"], recipe)
                if selected is None or not remaining()["runtime_seconds"]:
                    state["status"] = "runtime_exhausted" if not remaining()["runtime_seconds"] else "no_qualified_candidate"
                    checkpoint("STOPPED")
                    return self._result(state, output_dir)
                state["selected_bundle_id"] = selected["bundle_id"]
                state["confirmation"] = {"bundle_id": selected["bundle_id"], "status": "reserved"}
                checkpoint("CONFIRM_ONCE", "confirmation_reserved")
                bundle = load_bundle(output_dir / "bundles" / selected["bundle_id"])
                report = self.evaluator(
                    output_dir / "bundles" / bundle.bundle_id / "candidate_pipeline.py", recipe_path,
                    development_path, output_dir / "confirmation", evaluate_confirmation=True,
                    search_run_dir=output_dir / "search" / bundle.bundle_id,
                    extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                    candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                )
                passed = (report.get("confirmation", {}).get("evaluated") is True
                          and report["confirmation"].get("passed") is True
                          and report.get("status") == "QUALIFIED"
                          and report.get("deployment_recommendation") == "deploy_ml"
                          and report.get("reproducibility", {}).get("passed") is True
                          and report.get("leakage_checks", report.get("leakage_check", {})).get("passed") is True)
                # No private metrics are persisted in the design journal or sent back to the LLM.
                state["confirmation"]["status"] = "completed"
                state["status"] = "ready_for_holdout" if passed else "confirmation_failed"
                if passed:
                    checkpoint("FREEZE")
                    self._freeze(output_dir, bundle.bundle_id, contract)
                checkpoint("DONE" if passed else "STOPPED")
            except Exception as error:
                state["status"] = "failed"
                state["error"] = safe_error(error)
                checkpoint("FAILED")
            except BaseException:
                # Keep the active phase for resume while accounting elapsed runtime.
                checkpoint(state["phase"], "interrupted")
                raise
            return self._result(state, output_dir)

    def _request_library(self, turn, state, runtime_seconds):
        validate_library_request(turn.package_name, turn.import_name)
        kitchen.validate_extra_allowed_modules((turn.import_name,))
        if not _import_available(turn.import_name):
            allowed = {_package_name(name) for name in self.budget.approved_installable_packages}
            if not self.budget.allow_library_install:
                raise _LibraryDenied("library_install_disabled")
            if _package_name(turn.package_name) not in allowed:
                raise _LibraryDenied("package_not_approved_for_install")
            self.library_installer(turn.package_name, timeout_seconds=runtime_seconds)
            importlib.invalidate_caches()
            if not _import_available(turn.import_name):
                raise _LibraryDenied("installed_package_missing_requested_import")
        state["extra_allowed_modules"] = list(kitchen.validate_extra_allowed_modules(
            (*state["extra_allowed_modules"], turn.import_name)))

    @staticmethod
    def _freeze(output_dir, bundle_id, contract):
        bundle = load_bundle(output_dir / "bundles" / bundle_id)
        atomic_json(output_dir / "ready_for_holdout.json", {
            "status": "ready_for_holdout", "bundle_id": bundle.bundle_id,
            "source_sha256": bundle.source_sha256, "contract_id": contract.contract_id,
            "holdout_sha256": contract.holdout_sha256, "run_dir": str(output_dir / "confirmation"),
            "extra_allowed_modules": bundle.extra_allowed_modules,
        })

    @staticmethod
    def _result(state, output_dir):
        return {"status": state["status"], "phase": state["phase"],
                "selected_bundle_id": state["selected_bundle_id"],
                "turns": state["turns"], "candidate_attempts": state["candidate_attempts"],
                "confirmation_attempts": int(state["confirmation"] is not None),
                "extra_allowed_modules": state["extra_allowed_modules"], "output_dir": str(output_dir),
                **({"enrichment": state["enrichment"]} if "enrichment" in state else {})}
