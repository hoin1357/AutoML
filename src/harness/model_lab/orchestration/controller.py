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
                      clear_runtime_inventory_cache, project_quick_screen_feedback, project_search_feedback,
                      safe_error, safe_error_fields)
from .journal import DesignJournal, atomic_json
from .policy import DesignBudget, select_final_candidate
from .schema import candidate_design_schema, decode_candidate_turn
from .workspace import SearchWorkspace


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
                 evaluator=None, screener=None, library_installer=None):
        self.transport = transport
        self.prompts_dir = Path(prompts_dir)
        self.budget = budget or DesignBudget()
        self.evaluator = evaluator or referee.run_development
        self.screener = screener
        self.library_installer = library_installer or _install

    def run(self, design_package, execution_contract, development_path, output_dir, *, resume=False) -> dict:
        try:
            package = _load(design_package, ValidatedDesignPackage)
            contract = _load(execution_contract, ExecutionContract)
            rebuilt = build_execution_contract(package, contract.model_dump(mode="json"))
            if rebuilt != contract:
                raise ValueError("ExecutionContract differs from the validated design package.")
            if not (contract.confirmation_folds or contract.confirmation_fraction is not None):
                raise ValueError("Design runs require a locked Confirmation partition.")
        except ValueError:
            if resume:
                raise ValueError("Resume inputs, instructions or budget differ from the saved run.") from None
            raise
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
                saved_budget = state.get("budget")
                current_budget = self.budget.model_dump(mode="json")
                expandable = {"max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts",
                              "max_inspect_turns", "max_explore_turns", "max_library_requests", "max_runtime_seconds"}
                budget_matches = state["binding"]["budget"] == binding["budget"]
                if saved_budget is not None:
                    budget_matches = (canonical_sha256(saved_budget) == state["binding"]["budget"]
                                      and saved_budget.keys() == current_budget.keys()
                                      and all(current_budget[key] >= value if key in expandable
                                              else current_budget[key] == value
                                              for key, value in saved_budget.items()))
                if (any(state["binding"].get(key) != binding[key]
                        for key in ("package", "contract", "development", "instruction")) or not budget_matches):
                    raise ValueError("Resume inputs, instructions or budget differ from the saved run.")
                expanded = state["binding"]["budget"] != binding["budget"]
                state.update(binding=binding, budget=current_budget)
                for key in ("failed_attempts", "screen_attempts", "explore_turns"):
                    state.setdefault(key, 0)
                for key in ("screened_candidates", "inspected_candidates", "workspace_results"):
                    state.setdefault(key, [])
                # Only budget-stopped Search may reopen. Private evaluation locks
                # and explicit enrichment stops remain terminal even after expansion.
                if (expanded and state["phase"] == "STOPPED" and state["confirmation"] is None
                        and state["status"] in {"no_qualified_candidate", "runtime_exhausted"}):
                    state.update(phase="PREPARE_CONTEXT", status="running")
                if expanded:
                    journal.record(state, "budget_expanded")
                if state["phase"] in {"DONE", "STOPPED", "FAILED"}:
                    return self._result(state, output_dir)
                # A killed process cannot report its last call's duration. Charge
                # the unaccounted wall interval conservatively, including downtime.
                state["elapsed_seconds"] += max(0., time.time() - state["checkpoint_at"])
                for entry in [*state["candidates"], *state["screened_candidates"]]:
                    if entry["evaluation_status"] == "reserved":
                        entry["evaluation_status"] = "interrupted"
                        state["failed_attempts"] += 1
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
                         "failed_attempts": 0, "screen_attempts": 0, "explore_turns": 0,
                         "workspace_results": [], "budget": self.budget.model_dump(mode="json"),
                         "elapsed_seconds": 0., "checkpoint_at": time.time(),
                         "extra_allowed_modules": [], "inspected_components": [],
                         "screened_candidates": [], "inspected_candidates": [],
                         "feedback": [], "candidates": [], "confirmation": None, "selected_bundle_id": None}
                journal.record(state, "validated")
            recipe = execution_contract_to_referee_recipe(contract)
            workspace = SearchWorkspace(output_dir / "search_workspace", development_path, package, contract)
            for entry in state["candidates"]:
                if entry["evaluation_status"] == "completed":
                    workspace.sync_candidate(load_bundle(output_dir / "bundles" / entry["bundle_id"]),
                                             entry["search"], recipe, output_dir / "search" / entry["bundle_id"])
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
                        "failed_attempts": max(0, self.budget.max_failed_attempts - state["failed_attempts"]),
                        "screen_attempts": max(0, self.budget.max_screen_attempts - state["screen_attempts"]),
                        "inspect_turns": max(0, self.budget.max_inspect_turns - state["inspect_turns"]),
                        "explore_turns": max(0, self.budget.max_explore_turns - state["explore_turns"]),
                        "library_requests": max(0, self.budget.max_library_requests - state["library_requests"]),
                        "runtime_seconds": max(0., self.budget.max_runtime_seconds - elapsed)}

            def feedback(action, status, code, **details):
                item = {"action": action, "status": status, "code": code, **details}
                validate_output(item, instruction)
                state["feedback"].append(item)
                checkpoint("RETURN_FEEDBACK")

            def saved_bundle(bundle_id):
                # Resolve only host-recorded IDs; never form paths from an unknown request.
                for collection, directory in (("candidates", "bundles"), ("screened_candidates", "screen_bundles")):
                    for entry in state[collection]:
                        if entry["bundle_id"] == bundle_id:
                            return load_bundle(output_dir / directory / entry["bundle_id"])
                raise ValueError("Unknown saved candidate bundle.")

            try:
                while (state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}
                       and remaining()["turns"] and remaining()["candidates"]
                       and remaining()["failed_attempts"] and remaining()["runtime_seconds"]):
                    checkpoint("PREPARE_CONTEXT")
                    context = build_model_design_context(
                        package, contract, extra_allowed_modules=state["extra_allowed_modules"],
                        inspected_components=state["inspected_components"], candidates=state["candidates"],
                        screened_candidates=state["screened_candidates"],
                        inspected_candidates=state["inspected_candidates"],
                        remaining_budget=remaining(), feedback=state["feedback"], system_instruction=instruction,
                        search_data_profile=search_data_profile,
                        workspace_results=state["workspace_results"], workspace_files=workspace.list_files()["files"],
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
                            state["failed_attempts"] += 1
                            feedback(action, "rejected", "transport_not_completed")
                            continue
                        if len(response.output.encode("utf-8")) > 1024 * 1024:
                            raise ValueError("Design response exceeds the size limit.")
                        raw = json.loads(response.output)
                        if not isinstance(raw, dict):
                            raise ValueError("Expected one candidate action.")
                        proposed_action = raw.get("action")
                        if type(proposed_action) is str and proposed_action in {
                            "inspect_component", "inspect_candidate", "request_library", "submit_candidate",
                            "screen_candidate", "needs_enrichment", "stop_and_promote", "explore_workspace",
                        }:
                            action = proposed_action
                        # Inspection/library requests reserve their own budgets up front.
                        # Candidate/screen budgets count only completed evaluations.
                        counter, limit = {
                            "inspect_component": ("inspect_turns", self.budget.max_inspect_turns),
                            "inspect_candidate": ("inspect_turns", self.budget.max_inspect_turns),
                            "request_library": ("library_requests", self.budget.max_library_requests),
                            "explore_workspace": ("explore_turns", self.budget.max_explore_turns),
                        }.get(action, (None, None))
                        if counter:
                            if state[counter] >= limit:
                                feedback(action, "denied", "action_budget_exhausted")
                                continue
                            state[counter] += 1
                        if action == "screen_candidate" and not remaining()["screen_attempts"]:
                            feedback(action, "denied", "action_budget_exhausted")
                            continue
                        checkpoint("VALIDATE_CANDIDATE", "action_reserved")
                        raw = decode_candidate_turn(raw)
                        validate_output(raw, instruction)
                        turn = CandidateDesignTurn.model_validate(raw)
                        if turn.execution_contract_id != contract.contract_id:
                            raise ValueError("Execution contract mismatch.")
                        if not remaining()["runtime_seconds"]:
                            break
                        if action == "explore_workspace":
                            request = turn.workspace
                            if request.operation == "list_files":
                                result = workspace.list_files()
                            elif request.operation == "read_file":
                                result = workspace.read_file(request.path, request.start_line, request.end_line)
                            else:
                                result = workspace.run_python(request.code, timeout_seconds=min(
                                    60.0, remaining()["runtime_seconds"]))
                            result = workspace.sanitize(result)
                            validate_output(result, instruction)
                            state["workspace_results"] = [*state["workspace_results"], {
                                "operation": request.operation, "result": result}][-8:]
                            if result.get("exit_code", 0) != 0:
                                state["failed_attempts"] += 1
                                feedback(action, "rejected", "workspace_execution_failed")
                            else:
                                feedback(action, "completed", "workspace_result_available")
                        elif action == "inspect_component":
                            inspected = [components.inspect_component(name) for name in turn.component_ids]
                            by_id = {item["component_id"]: item for item in state["inspected_components"]}
                            by_id.update({item["component_id"]: item for item in inspected})
                            state["inspected_components"] = list(by_id.values())
                            feedback(action, "completed", "component_source_available")
                        elif action == "inspect_candidate":
                            inspected = []
                            for bundle_id in turn.bundle_ids:
                                bundle = saved_bundle(bundle_id)
                                item = {**candidate_memory(bundle), "source_code": bundle.source_code}
                                validate_output(item, instruction)
                                inspected.append(item)
                            by_id = {item["bundle_id"]: item for item in state["inspected_candidates"]}
                            by_id.update({item["bundle_id"]: item for item in inspected})
                            state["inspected_candidates"] = list(by_id.values())
                            feedback(action, "completed", "candidate_source_available")
                        elif action == "request_library":
                            self._request_library(turn, state, remaining()["runtime_seconds"])
                            feedback(action, "approved", "import_approved")
                        elif action == "needs_enrichment":
                            state["enrichment"] = {"missing_signals": turn.missing_signals, "reason": turn.reason}
                            state["status"] = "needs_enrichment"
                            checkpoint("STOPPED")
                            return self._result(state, output_dir)
                        elif action == "stop_and_promote":
                            state["llm_recommended_bundle_id"] = turn.recommended_bundle_id
                            checkpoint("SELECT_FINAL")
                            break
                        elif action in {"submit_candidate", "screen_candidate"}:
                            parent = None
                            if turn.patch:
                                try:
                                    parent = saved_bundle(turn.patch.parent_bundle_id)
                                except ValueError:
                                    raise ValueError("Unknown patch parent.")
                            bundle = assemble_candidate(turn, contract, parent_bundle=parent,
                                                        extra_allowed_modules=state["extra_allowed_modules"])
                            screening = action == "screen_candidate"
                            collection = state["screened_candidates" if screening else "candidates"]
                            if any(c["bundle_id"] == bundle.bundle_id or c["source_sha256"] == bundle.source_sha256
                                   for c in collection):
                                feedback(action, "skipped", "candidate_already_reserved_or_evaluated")
                                continue
                            bundle_dir = output_dir / ("screen_bundles" if screening else "bundles") / bundle.bundle_id
                            save_bundle(bundle, bundle_dir)
                            entry = {**candidate_memory(bundle), "evaluation_status": "reserved"}
                            validate_output(entry, instruction)
                            collection.append(entry)
                            checkpoint("SCREEN_EVALUATE" if screening else "SEARCH_EVALUATE",
                                       "screen_reserved" if screening else "search_reserved")
                            try:
                                if screening:
                                    report = self._screen(contract,
                                        bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                                        include_prediction_errors=False, include_blend_inputs=False,
                                        extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                                        candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                                    )
                                    projected = project_quick_screen_feedback(report, recipe)
                                else:
                                    report = self.evaluator(
                                        bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                                        output_dir / "search" / bundle.bundle_id, evaluate_confirmation=False,
                                        extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                                        candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                                    )
                                    projected = project_search_feedback(report, recipe)
                                    workspace.sync_candidate(bundle, projected, recipe, output_dir / "search" / bundle.bundle_id)
                                validate_output(projected, instruction)
                                entry["quick_screen" if screening else "search"] = projected
                                entry["evaluation_status"] = "completed"
                                state["screen_attempts" if screening else "candidate_attempts"] += 1
                            except Exception as error:
                                entry["evaluation_status"] = "failed"
                                state["failed_attempts"] += 1
                                feedback(action, "rejected", safe_error(error), **safe_error_fields(error, bundle.source_code))
                                continue
                            feedback(action, "completed", "screen_feedback_available" if screening else "search_feedback_available")
                    except Exception as error:
                        state["failed_attempts"] += 1
                        code = str(error) if isinstance(error, _LibraryDenied) else safe_error(error)
                        feedback(action, "denied" if action == "request_library" else "rejected", code,
                                 **safe_error_fields(error))
                checkpoint("SELECT_FINAL")
                selected, state["selection_audit"] = select_final_candidate(
                    state["candidates"], recipe, recommended_bundle_id=state.get("llm_recommended_bundle_id"),
                    near_tie_tolerance_ratio=self.budget.near_tie_tolerance_ratio, return_audit=True)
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

    def _screen(self, contract, candidate, recipe, development, **kwargs):
        if self.screener is not None:
            return self.screener(candidate, recipe, development, **kwargs)
        ids = ([fold["fold_id"] for fold in contract.folds] if contract.folds
               else [f"fold-{i + 1}" for i in range(contract.n_splits)])
        requested = contract.screen_fold_ids or ([ids[0], ids[-1]] if len(contract.folds) >= 2 else [ids[0]])
        started = time.monotonic()
        folds = [referee.quick_screen_candidate(candidate, recipe, development,
                 fold_index=ids.index(fold_id), **kwargs) for fold_id in requested]
        result = {"stage": "quick_screen", "primary_metric": folds[0]["primary_metric"],
                  "elapsed_seconds": time.monotonic() - started, "folds": folds,
                  "error_diagnostics": {"by_fold": {f["fold_id"]: f.get("error_diagnostics", {}) for f in folds}}}
        for field in ("primary_score", "gain", "baseline_score"):
            values = [fold.get(field) for fold in folds]
            result[field] = sum(values) / len(values) if all(type(v) in (int, float) for v in values) else None
        result["metrics"] = {result["primary_metric"]: result["primary_score"]}
        return result

    def _request_library(self, turn, state, runtime_seconds):
        validate_library_request(turn.package_name, turn.import_name)
        kitchen.validate_extra_allowed_modules((turn.import_name,))
        if not _import_available(turn.import_name):
            allowed = {_package_name(name) for name in self.budget.approved_installable_packages}
            if not self.budget.allow_library_install:
                raise _LibraryDenied("library_install_disabled")
            if _package_name(turn.package_name) not in allowed:
                raise _LibraryDenied("package_not_approved_for_install")
            try:
                self.library_installer(turn.package_name, timeout_seconds=runtime_seconds)
            finally:
                clear_runtime_inventory_cache()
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
                "failed_attempts": state.get("failed_attempts", 0), "screen_attempts": state.get("screen_attempts", 0),
                "explore_turns": state.get("explore_turns", 0),
                "selection_audit": state.get("selection_audit"),
                "confirmation_attempts": int(state["confirmation"] is not None),
                "extra_allowed_modules": state["extra_allowed_modules"], "output_dir": str(output_dir),
                **({"enrichment": state["enrichment"]} if "enrichment" in state else {})}
