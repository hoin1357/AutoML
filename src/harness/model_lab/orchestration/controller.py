"""Persistent, budgeted candidate design with a single private promotion."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from harness.broker import APITransport, RoleContext
from harness.broker.injection_guard import InjectionBlocked, validate_output
from harness.broker.release import autonomous_model_design_instruction, canonical_json
from harness.broker.transport import (
    TRANSIENT_TRANSPORT_STATUSES, send_attempt, transport_retry_delay,
)
from harness.contracts.common import canonical_sha256

from .. import _kitchen_sandbox as sandbox, components, kitchen, referee
from .._referee_metrics import metric_definition
from ..candidates import CandidateDesignTurn, assemble_candidate, load_bundle, save_bundle, validate_library_request
from ..design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract, execution_contract_to_referee_recipe,
)
from .context import (PROMOTE_REVIEW_FIELDS, build_model_design_context, build_search_data_profile, candidate_memory,
                      clear_runtime_inventory_cache, project_quick_screen_feedback, project_search_feedback,
                      safe_error, safe_error_fields, search_fold_ids, search_leader)
from .journal import DesignJournal, atomic_json
from .policy import DesignBudget, passed_probe, select_final_candidate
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
    try:
        return name in sandbox.installed_runtime_modules((name,))
    except (sandbox.SandboxError, OSError):
        raise _LibraryDenied("worker_library_inventory_unavailable") from None


def _install(package_name, *, timeout_seconds):
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-input", "--", package_name], shell=False, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_seconds)


def _remaining(limit, used):
    return None if limit is None else max(0, limit - used)


def _budget_can_expand(saved, current, expandable):
    return saved.keys() == current.keys() and all(
        current[key] == old or (key in expandable and old is not None
                                and (current[key] is None or current[key] >= old))
        for key, old in saved.items()
    )


def _confirmation_failure(report):
    if report.get("status") == "FINALIZATION_FAILED":
        return {"stage": "finalization", "reason": "finalization_failed"}
    finalization = report.get("finalization_failure_context") or {}
    if finalization.get("reason_code") == "finalization_reproducibility_failed":
        return {"stage": "finalization", "reason": "finalization_reproducibility_failed"}
    confirmation = report.get("confirmation") or {}
    if confirmation.get("status") == "CANDIDATE_EVALUATION_FAILED":
        reason = "candidate_evaluation_failed"
    elif confirmation.get("evaluated") is not True:
        reason = "confirmation_not_evaluated"
    elif confirmation.get("passed") is not True:
        reason = "confirmation_rejected"
    elif not (passed_probe(report.get("reproducibility", {}))
              and passed_probe(report.get("leakage_checks", report.get("leakage_check", {})))):
        reason = "confirmation_guardrail_failed"
    elif report.get("status") != "QUALIFIED" or report.get("deployment_recommendation") != "deploy_ml":
        reason = "candidate_not_qualified"
    else:
        return None
    return {"stage": "confirmation", "reason": reason}


class _LibraryDenied(ValueError):
    """Carries only a host-defined public reason code, never provider output."""


class _RuntimeExhausted(Exception):
    """The design budget expired before an external call could start."""


_STRUCTURAL_FEEDBACK = {
    "response_too_large": "Shorten the candidate design response to at most 1 MiB.",
    "invalid_json_encoding": "Return one valid JSON object matching CandidateDesignTurn.",
    "response_not_object": "Return a JSON object with one action and its payload fields.",
    "output_policy_blocked": "Use only the approved Search context and permitted workspace references.",
    "execution_contract_id_mismatch": "Omit execution_contract_id; the host binds the current contract.",
    "invalid_action_payload_fields_set_unused_to_null": (
        "Supply the required fields for the selected action and set unused fields to null."
    ),
    "invalid_response_shape": "Check the action, required fields, types and allowed values in CandidateDesignTurn.",
}


def _rule_exit_denial(recipe, search_rule, model_score, qualified):
    if qualified:
        return "qualified_search_candidate_available"
    if not search_rule or not search_rule.get("eligible_rule"):
        return "no_valid_search_rule"
    primary = referee._primary_metric(recipe)
    score = search_rule["primary_score"]
    has_model_evidence = model_score is not None
    if not has_model_evidence:
        metric = metric_definition(referee.objective_for(recipe))
        model_score = metric.score_range[0 if metric.lower_is_better else 1]
        if model_score is None:
            return "official_search_evidence_required"
    gain = referee._gain(recipe, {primary: score}, {primary: model_score})
    if gain is None:
        return "no_valid_search_rule"
    if gain > 0 and referee._passes_gain(recipe, {"baseline_gain": gain}):
        return "model_gain_exceeds_rule_margin" if has_model_evidence else "official_search_evidence_required"
    return None


def _enrichment_exit_denial(search_rule, context):
    if context["exploration_status"]["completed_official_count"]:
        return "qualified_search_candidate_available"
    if search_rule and search_rule.get("eligible_rule"):
        return "eligible_search_rule_available"
    leader = context["decision_focus"]["current_leader"]
    if leader is not None:
        search = next(candidate["search"] for candidate in context["previous_candidates"]
                      if candidate["bundle_id"] == leader["bundle_id"]
                      and candidate["evaluation_status"] == "completed")
        # A missing metric or a failed security check is not a measured shortfall.
        if any(not search["gates"][gate] and margin is not None
               for gate, margin in search["gate_shortfalls"].items()):
            return None
    return "official_search_shortfall_required"


class IterativeDesignController:
    """Evaluator injections follow referee.run_development's call signature.

    Runtime limits are admission limits for synchronous transports/evaluators: an
    in-flight call may finish after the deadline, but no subsequent work starts.
    Interrupted evaluation reservations are never replayed (at-most-once). A crash
    after an external effect and before its result commits stops that evaluation.
    """

    def __init__(self, transport: APITransport, *, prompts_dir: Path, budget: DesignBudget | None = None,
                 evaluator=None, screener=None, library_installer=None, sleep=None):
        self.transport = transport
        self.prompts_dir = Path(prompts_dir)
        self.budget = budget or DesignBudget()
        self.evaluator = evaluator or referee.run_development
        self.screener = screener
        self.library_installer = library_installer or _install
        self.sleep = sleep if sleep is not None else time.sleep

    def run(self, design_package, execution_contract, development_path, output_dir, *, resume=False,
            search_eda_dir=None) -> dict:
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
                   "budget": canonical_sha256(self.budget.model_dump(mode="json")),
                   "engine": referee._engine_digest()}
        journal = DesignJournal(output_dir)
        with journal.exclusive():
            from harness.service_ontology.search_eda import load_search_eda

            package_snapshot = output_dir / "design_package.json"
            search_ontology = load_search_eda(output_dir, package, contract, binding["development"],
                                              search_eda_dir=search_eda_dir)
            if search_ontology is not None:
                binding["search_eda"] = search_ontology.digest()
            started = time.monotonic()
            if resume:
                state = journal.restore()
                saved_budget = state.get("budget")
                current_budget = self.budget.model_dump(mode="json")
                expandable = {"max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts",
                              "max_inspect_turns", "max_explore_turns", "max_library_requests", "max_runtime_seconds"}
                budget_matches = state["binding"]["budget"] == binding["budget"]
                if saved_budget is not None:
                    budget_matches = (canonical_sha256(saved_budget) == state["binding"]["budget"]
                                      and _budget_can_expand(saved_budget, current_budget, expandable))
                if (any(state["binding"].get(key) != binding.get(key)
                        for key in ("package", "contract", "development", "instruction", "search_eda", "engine"))
                        or not budget_matches):
                    raise ValueError("Resume inputs, instructions, evaluation engine or budget differ from the saved run.")
                expanded = state["binding"]["budget"] != binding["budget"]
                state.update(binding=binding, budget=current_budget)
                for key in ("failed_attempts", "screen_attempts", "explore_turns", "consecutive_failures",
                            "transport_failures", "consecutive_transport_failures"):
                    state.setdefault(key, 0)
                for key in ("screened_candidates", "inspected_candidates", "workspace_results"):
                    state.setdefault(key, [])
                terminal = state["phase"] in {"DONE", "STOPPED", "FAILED"}
                # Charge unrecorded time only when the previous invocation
                # left an active checkpoint without recording its exit.
                if not terminal and not state.pop("checkpoint_inactive", False):
                    state["elapsed_seconds"] += max(0., time.time() - state["checkpoint_at"])
                # Only budget-stopped Search may reopen. Private evaluation locks
                # and explicit enrichment stops remain terminal even after expansion.
                if (expanded and state["phase"] == "STOPPED" and state["confirmation"] is None
                        and state["status"] in {"no_qualified_candidate", "runtime_exhausted"}):
                    state.update(phase="PREPARE_CONTEXT", status="running")
                    state.pop("stop_reason", None)
                if state["phase"] in {"DONE", "STOPPED", "FAILED"}:
                    if expanded:
                        journal.record(state, "budget_expanded")
                    return self._result(state, output_dir)
                for entry in [*state["candidates"], *state["screened_candidates"]]:
                    if entry["evaluation_status"] == "reserved":
                        entry["evaluation_status"] = "interrupted"
                        state["failed_attempts"] += 1
                        state["consecutive_failures"] += 1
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
                resumed_at = time.monotonic()
                state["elapsed_seconds"] += resumed_at - started
                started = resumed_at
                state["checkpoint_at"] = time.time()
                journal.record(state, "budget_expanded" if expanded else "resumed")
            else:
                if (journal.journal_path.exists() or journal.state_path.exists() or package_snapshot.exists()
                        or (output_dir / "recipe.json").exists()):
                    raise ValueError("Design output already exists; use resume=True.")
                state = {"version": 1, "binding": binding, "phase": "VALIDATE_DESIGN", "status": "running",
                         "turns": 0, "candidate_attempts": 0, "inspect_turns": 0, "library_requests": 0,
                         "failed_attempts": 0, "screen_attempts": 0, "explore_turns": 0, "consecutive_failures": 0,
                         "transport_failures": 0, "consecutive_transport_failures": 0,
                         "workspace_results": [], "budget": self.budget.model_dump(mode="json"),
                         "elapsed_seconds": 0., "checkpoint_at": time.time(),
                         "extra_allowed_modules": [], "inspected_components": [],
                         "screened_candidates": [], "inspected_candidates": [],
                         "feedback": [], "candidates": [], "confirmation": None, "selected_bundle_id": None}
                journal.record(state, "validated")
            if not package_snapshot.exists():
                atomic_json(package_snapshot, package.model_dump(mode="json"))
            recipe = execution_contract_to_referee_recipe(contract)
            parsed_recipe = referee.parse_recipe(recipe)
            previous_elapsed = state["elapsed_seconds"]
            def open_workspace():
                generation = state.get("engine_generation", 0)
                name = f"search_workspace-engine-{generation}" if generation else "search_workspace"
                return SearchWorkspace(output_dir / name, development_path, package, contract,
                                       ontology=search_ontology)

            workspace = open_workspace()
            for entry in state["candidates"]:
                if entry["evaluation_status"] == "completed":
                    workspace.sync_candidate(load_bundle(output_dir / "bundles" / entry["bundle_id"]),
                                             entry["search"], recipe, output_dir / entry["search_run"])
            search_data_profile = build_search_data_profile(development_path, contract)
            recipe_path = output_dir / "recipe.json"
            atomic_json(recipe_path, recipe)

            def score_search_rule():
                try:
                    summary = referee.evaluate_search_rules(recipe, development_path)
                except ValueError:
                    return None
                if summary["development_sha256"] != binding["development"]:
                    raise ValueError("Development changed during the design run.")
                return summary

            search_rule = score_search_rule()

            def elapsed_seconds():
                return previous_elapsed + time.monotonic() - started

            def checkpoint(phase, event=None):
                state["phase"] = phase
                state["elapsed_seconds"] = elapsed_seconds()
                state["checkpoint_at"] = time.time()
                journal.record(state, event or phase)

            def remaining():
                return {"turns": _remaining(self.budget.max_turns, state["turns"]),
                        "candidates": _remaining(self.budget.max_candidates, state["candidate_attempts"]),
                        "failed_attempts": _remaining(self.budget.max_failed_attempts, state["failed_attempts"]),
                        "consecutive_failures": _remaining(self.budget.max_consecutive_failures,
                                                           state["consecutive_failures"]),
                        "screen_attempts": _remaining(self.budget.max_screen_attempts, state["screen_attempts"]),
                        "inspect_turns": _remaining(self.budget.max_inspect_turns, state["inspect_turns"]),
                        "explore_turns": _remaining(self.budget.max_explore_turns, state["explore_turns"]),
                        "library_requests": _remaining(self.budget.max_library_requests, state["library_requests"]),
                        "runtime_seconds": _remaining(self.budget.max_runtime_seconds, elapsed_seconds())}

            def check_runtime():
                if _remaining(self.budget.max_runtime_seconds, elapsed_seconds()) == 0:
                    state["stop_reason"] = "runtime_seconds"
                    raise _RuntimeExhausted

            def feedback(action, status, code, *, charge_failure=False, transport_status=None, **details):
                item = {"action": action, "status": status, "code": code, **details}
                if transport_status is not None:
                    item["transport_status"] = transport_status
                validate_output(item, instruction)
                state["failed_attempts"] += int(charge_failure)
                if transport_status is None:
                    if status in {"completed", "approved"}:
                        state["consecutive_failures"] = 0
                    elif status != "review_requested":
                        state["consecutive_failures"] += 1
                state["feedback"].append(item)
                checkpoint("RETURN_FEEDBACK")

            def reject_structure(action, code, error=None):
                details = safe_error_fields(error) if error is not None else {}
                feedback(action, "rejected", code, charge_failure=True,
                         message=_STRUCTURAL_FEEDBACK[code], **details)

            def recommend_rule():
                state.update(status="deploy_rule", selected_bundle_id=None, rule_recommendation=search_rule)
                checkpoint("DONE", "rule_recommended")

            def saved_bundle(bundle_id):
                # Resolve only host-recorded IDs; never form paths from an unknown request.
                for collection, directory in (("candidates", "bundles"), ("screened_candidates", "screen_bundles")):
                    for entry in state[collection]:
                        if entry["bundle_id"] == bundle_id:
                            return load_bundle(output_dir / directory / entry["bundle_id"])
                raise ValueError("Unknown saved candidate bundle.")

            try:
                stop_limits = ("runtime_seconds", "turns", "candidates", "failed_attempts", "consecutive_failures")
                while state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}:
                    available = remaining()
                    exhausted = next((key for key in stop_limits if available[key] == 0), None)
                    if exhausted:
                        state["stop_reason"] = exhausted
                        break
                    checkpoint("PREPARE_CONTEXT")
                    last_feedback = state["feedback"][-1] if state["feedback"] else {}
                    recent_inspection = (state["inspected_candidates"]
                                         if last_feedback.get("code") == "candidate_source_available" else ())
                    context = build_model_design_context(
                        package, contract, extra_allowed_modules=state["extra_allowed_modules"],
                        inspected_components=state["inspected_components"], candidates=state["candidates"],
                        screened_candidates=state["screened_candidates"],
                        inspected_candidates=recent_inspection,
                        remaining_budget=available, feedback=state["feedback"], system_instruction=instruction,
                        search_data_profile=search_data_profile,
                        workspace_results=state["workspace_results"], workspace_files=workspace.list_files()["files"],
                        search_ontology=search_ontology, search_rule=search_rule,
                    )
                    context["remaining_budget"]["runtime_seconds"] = remaining()["runtime_seconds"]
                    request = RoleContext(messages=(("system", instruction), ("user", json.dumps(context, ensure_ascii=False, allow_nan=False))),
                                          role="model_design", schema_name="CandidateDesignTurn",
                                          schema_json=canonical_json(candidate_design_schema()))
                    state["turns"] += 1
                    checkpoint("WAIT_FOR_DESIGN", "turn_reserved")
                    action = "invalid"
                    try:
                        check_runtime()
                    except _RuntimeExhausted:
                        state["turns"] -= 1
                        break
                    try:
                        response = send_attempt(self.transport, request)
                        state["transport_status"] = response.status
                        if response.status != "completed":
                            state["transport_failures"] += 1
                            state["consecutive_transport_failures"] += 1
                            delay = transport_retry_delay(response.status, state["consecutive_transport_failures"])
                            feedback(action, "rejected", f"transport_{response.status}", transport_status=response.status)
                            retry_budget = remaining()
                            if retry_budget["runtime_seconds"] == 0:
                                state["stop_reason"] = "runtime_seconds"
                                break
                            if delay is None or retry_budget["turns"] == 0:
                                state["status"] = "transport_failed"
                                state["stop_reason"] = (
                                    "turns" if retry_budget["turns"] == 0 and delay is not None else
                                    "transport_retry_exhausted" if response.status in TRANSIENT_TRANSPORT_STATUSES else
                                    "transport_failed"
                                )
                                checkpoint("STOPPED")
                                return self._result(state, output_dir)
                            runtime_left = retry_budget["runtime_seconds"]
                            wait = delay if runtime_left is None else min(delay, runtime_left)
                            if wait:
                                self.sleep(wait)
                            if runtime_left is not None and wait >= runtime_left:
                                state.update(status="runtime_exhausted", stop_reason="runtime_seconds")
                                checkpoint("STOPPED")
                                return self._result(state, output_dir)
                            continue
                        state["consecutive_transport_failures"] = 0
                        if len(response.output.encode("utf-8")) > 1024 * 1024:
                            reject_structure(action, "response_too_large")
                            continue
                        try:
                            raw = json.loads(response.output)
                        except ValueError:
                            reject_structure(action, "invalid_json_encoding")
                            continue
                        if not isinstance(raw, dict):
                            reject_structure(action, "response_not_object")
                            continue
                        proposed_action = raw.get("action")
                        if type(proposed_action) is str and proposed_action in {
                            "inspect_component", "inspect_candidate", "request_library", "submit_candidate",
                            "screen_candidate", "needs_enrichment", "stop_and_promote", "explore_workspace", "deploy_rule",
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
                            if _remaining(limit, state[counter]) == 0:
                                feedback(action, "denied", "action_budget_exhausted")
                                continue
                            state[counter] += 1
                        if action == "screen_candidate" and remaining()["screen_attempts"] == 0:
                            feedback(action, "denied", "action_budget_exhausted")
                            continue
                        checkpoint("VALIDATE_CANDIDATE", "action_reserved")
                        try:
                            raw = decode_candidate_turn(raw, execution_contract_id=contract.contract_id)
                            validate_output(raw, instruction)
                            turn = CandidateDesignTurn.model_validate(raw)
                        except (ValueError, InjectionBlocked) as error:
                            code = safe_error(error)
                            if code not in _STRUCTURAL_FEEDBACK and action != "request_library":
                                code = "invalid_response_shape"
                            if code in _STRUCTURAL_FEEDBACK:
                                reject_structure(action, code, error)
                                continue
                            raise
                        action_budget = remaining()
                        runtime_left = action_budget["runtime_seconds"]
                        if runtime_left == 0 and action != "stop_and_promote":
                            state["stop_reason"] = "runtime_seconds"
                            break
                        if action == "explore_workspace":
                            request = turn.workspace
                            if request.operation == "list_files":
                                result = workspace.list_files()
                            elif request.operation == "read_file":
                                result = workspace.read_file(request.path, request.start_line, request.end_line)
                            else:
                                result = workspace.run_python(request.code, timeout_seconds=(
                                    60.0 if runtime_left is None else min(60.0, runtime_left)))
                            result = workspace.sanitize(result)
                            validate_output(result, instruction)
                            state["workspace_results"] = [*state["workspace_results"], {
                                "operation": request.operation, "result": result}][-8:]
                            if result.get("exit_code", 0) != 0:
                                diagnostics = {
                                    key: result[key] for key in (
                                        "reason_code", "line", "allowed_modules",
                                        "blocked_symbol", "blocked_attribute", "blocked_module"
                                    ) if key in result
                                }
                                feedback(action, "rejected", "workspace_execution_failed", charge_failure=True,
                                         **diagnostics)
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
                            state["inspected_candidates"] = inspected
                            feedback(action, "completed", "candidate_source_available")
                        elif action == "request_library":
                            if referee._engine_digest() != binding["engine"]:
                                raise ValueError("Evaluation engine changed during the design run.")
                            try:
                                self._request_library(turn, state, runtime_left)
                            finally:
                                engine = referee._engine_digest()
                                if engine != binding["engine"]:
                                    binding["engine"] = engine
                                    state["engine_generation"] = state.get("engine_generation", 0) + 1
                                    state.pop("promote_reviewed_best", None)
                                    for stale in (*state["candidates"], *state["screened_candidates"]):
                                        if stale["evaluation_status"] == "completed":
                                            stale["evaluation_status"] = "engine_changed"
                                    state["workspace_results"] = []
                                    checkpoint(state["phase"], "evaluation_engine_changed")
                                    workspace = open_workspace()
                                    search_rule = score_search_rule()
                            feedback(action, "approved", "import_approved",
                                     engine_generation=state.get("engine_generation", 0))
                        elif action == "needs_enrichment":
                            denial = _enrichment_exit_denial(search_rule, context)
                            if denial:
                                feedback(action, "denied", denial, charge_failure=True)
                                continue
                            state["enrichment"] = {"missing_signals": turn.missing_signals, "reason": turn.reason}
                            state["status"] = "needs_enrichment"
                            checkpoint("STOPPED")
                            return self._result(state, output_dir)
                        elif action == "deploy_rule":
                            leader = context["decision_focus"]["current_leader"]
                            denial = _rule_exit_denial(
                                parsed_recipe, search_rule, leader["primary_score"] if leader else None,
                                context["exploration_status"]["completed_official_count"] > 0)
                            if denial is None:
                                recommend_rule()
                                return self._result(state, output_dir)
                            feedback(action, "denied", denial, charge_failure=True)
                        elif action == "stop_and_promote":
                            bundle_id = turn.recommended_bundle_id
                            exploration = context["exploration_status"]
                            challenges = state.get("promote_challenges", 0)
                            if (self.budget.challenge_early_promote
                                    and (action_budget["turns"] is None or action_budget["turns"] >= 2)
                                    and (action_budget["candidates"] is None or action_budget["candidates"] >= 1)
                                    and (runtime_left is None or runtime_left > 30)
                                    and (exploration["completed_official_count"] <= 1
                                         or exploration["stale_rounds_since_best"] == 0)
                                    and ("promote_reviewed_best" not in state
                                         or state["promote_reviewed_best"] != exploration["best_bundle_id"])
                                    and challenges < 2):
                                state["promote_reviewed_best"] = exploration["best_bundle_id"]
                                state["promote_challenges"] = challenges + 1
                                feedback(
                                    action, "review_requested", "confirm_convergence_before_promote",
                                    charge_failure=False, recommended_bundle_id=bundle_id,
                                    exploration_status={name: exploration[name] for name in PROMOTE_REVIEW_FIELDS},
                                    message=("탐색 예산이 남았고 적격 Search 후보가 1개 이하이거나 최고 점수를 방금 갱신했습니다. "
                                             "다른 모델 계열, 피처·전처리, 폴드 내부 튜닝, 여러 계열의 OOF 스태킹·블렌딩이 "
                                             "현재 최고 점수를 넘을 수 있는지 검토하세요. "
                                             "이 후보가 최선이면 같은 번들로 stop_and_promote를 다시 호출해 바로 승격 심사를 진행하세요."),
                                )
                                continue
                            state["llm_recommended_bundle_id"] = bundle_id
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
                            generation = state.get("engine_generation", 0)
                            if any(c.get("engine_generation", 0) == generation
                                   and c["evaluation_status"] != "runtime_exhausted"
                                   and (c["bundle_id"] == bundle.bundle_id or c["source_sha256"] == bundle.source_sha256)
                                   for c in collection):
                                feedback(action, "skipped", "candidate_already_reserved_or_evaluated")
                                continue
                            bundle_dir = output_dir / ("screen_bundles" if screening else "bundles") / bundle.bundle_id
                            save_bundle(bundle, bundle_dir)
                            entry = {**candidate_memory(bundle), "evaluation_status": "reserved",
                                     "evaluation_turn": state["turns"],
                                     "engine_generation": generation}
                            if not screening:
                                prefix = f"search/engine-{generation}" if generation else "search"
                                entry["search_run"] = f"{prefix}/{bundle.bundle_id}"
                            validate_output(entry, instruction)
                            collection.append(entry)
                            checkpoint("SCREEN_EVALUATE" if screening else "SEARCH_EVALUATE",
                                       "screen_reserved" if screening else "search_reserved")
                            try:
                                check_runtime()
                                if screening:
                                    report = self._screen(contract,
                                        bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                                        before_fold=check_runtime,
                                        include_prediction_errors=False, include_blend_inputs=False,
                                        extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                                        candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                                    )
                                    projected = project_quick_screen_feedback(report, recipe)
                                else:
                                    report = self.evaluator(
                                        bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                                        output_dir / entry["search_run"], evaluate_confirmation=False,
                                        extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                                        candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                                    )
                                    projected = project_search_feedback(report, recipe)
                                    workspace.sync_candidate(bundle, projected, recipe, output_dir / entry["search_run"])
                                validate_output(projected, instruction)
                                entry["quick_screen" if screening else "search"] = projected
                                entry["evaluation_status"] = "completed"
                                state["screen_attempts" if screening else "candidate_attempts"] += 1
                            except _RuntimeExhausted:
                                entry["evaluation_status"] = "runtime_exhausted"
                                break
                            except Exception as error:
                                entry["evaluation_status"] = "failed"
                                diagnostics = safe_error_fields(error, bundle.source_code,
                                                                fold_ids=search_fold_ids(recipe))
                                feedback(action, "rejected", safe_error(error), charge_failure=True,
                                         **diagnostics)
                                continue
                            if not screening and not (projected["gates"]["leakage"]
                                                      and projected["gates"]["reproducibility"]):
                                feedback(action, "rejected", "search_safety_check_failed", charge_failure=True)
                            else:
                                feedback(action, "completed",
                                         "screen_feedback_available" if screening else "search_feedback_available")
                    except Exception as error:
                        code = str(error) if isinstance(error, _LibraryDenied) else safe_error(error)
                        feedback(action, "denied" if action == "request_library" else "rejected", code,
                                 charge_failure=True, **safe_error_fields(error))
                checkpoint("SELECT_FINAL")
                selected, state["selection_audit"] = select_final_candidate(
                    state["candidates"], recipe, recommended_bundle_id=state.get("llm_recommended_bundle_id"),
                    near_tie_tolerance_ratio=self.budget.near_tie_tolerance_ratio, return_audit=True)
                # Recompute from the journaled evaluations: the loop can stop
                # immediately after an official candidate was evaluated.
                if selected is None and search_rule and search_rule.get("eligible_rule"):
                    objective = referee.objective_for(parsed_recipe)
                    primary = objective.metric_id
                    leader = search_leader(state["candidates"], primary, referee.lower_is_better(objective))
                    score = leader["search"]["metrics"][primary] if leader else None
                    if _rule_exit_denial(parsed_recipe, search_rule, score, qualified=False) is None:
                        recommend_rule()
                        return self._result(state, output_dir)
                if selected is None or remaining()["runtime_seconds"] == 0:
                    state["status"] = ("runtime_exhausted" if remaining()["runtime_seconds"] == 0
                                       else "no_qualified_candidate")
                    checkpoint("STOPPED")
                    return self._result(state, output_dir)
                if referee._engine_digest() != binding["engine"]:
                    raise ValueError("Evaluation engine changed during the design run.")
                bundle = load_bundle(output_dir / "bundles" / selected["bundle_id"])
                state["selected_bundle_id"] = selected["bundle_id"]
                state["confirmation"] = {"bundle_id": selected["bundle_id"], "status": "reserved"}
                checkpoint("CONFIRM_ONCE", "confirmation_reserved")
                try:
                    check_runtime()
                    report = self.evaluator(
                        output_dir / "bundles" / bundle.bundle_id / "candidate_pipeline.py", recipe_path,
                        development_path, output_dir / "confirmation", evaluate_confirmation=True,
                        search_run_dir=output_dir / selected["search_run"],
                        extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                        candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                    )
                    failure = _confirmation_failure(report)
                except _RuntimeExhausted:
                    state.update(status="runtime_exhausted", confirmation=None, selected_bundle_id=None)
                    checkpoint("STOPPED")
                    return self._result(state, output_dir)
                except Exception as error:
                    failure = {"stage": "confirmation", "reason": safe_error(error)}
                    state["confirmation"]["status"] = "failed"
                else:
                    state["confirmation"]["status"] = "completed"
                # No private metrics are persisted in the design journal or sent back to the LLM.
                if failure is not None:
                    state["confirmation"]["failure"] = failure
                    state["status"] = "confirmation_failed"
                    checkpoint("STOPPED", "confirmation_failed")
                    return self._result(state, output_dir)
                state["status"] = "ready_for_holdout"
                checkpoint("FREEZE")
                self._freeze(output_dir, bundle.bundle_id, contract)
                checkpoint("DONE")
            except Exception as error:
                state["status"] = "failed"
                state["error"] = safe_error(error)
                checkpoint("FAILED")
            except BaseException:
                # Keep the active phase for resume while accounting elapsed runtime.
                state["checkpoint_inactive"] = True
                checkpoint(state["phase"], "interrupted")
                raise
            return self._result(state, output_dir)

    def _screen(self, contract, candidate, recipe, development, *, before_fold=None, **kwargs):
        if self.screener is not None:
            return self.screener(candidate, recipe, development, **kwargs)
        _, _, parsed_recipe = referee._read_recipe(recipe)
        ids = parsed_recipe.search_fold_ids
        if contract.screen_fold_ids:
            requested = contract.screen_fold_ids
        elif not parsed_recipe.chronological and len(ids) >= 3:
            requested = [ids[0], ids[len(ids) // 2], ids[-1]]
        else:
            requested = referee.search_anchor_fold_ids(parsed_recipe)
        return referee.quick_screen_candidate(candidate, recipe, development, fold_ids=requested,
                                              before_fold=before_fold, **kwargs)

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
                timeout = 900.0 if runtime_seconds is None else min(900.0, runtime_seconds)
                self.library_installer(turn.package_name, timeout_seconds=timeout)
            finally:
                clear_runtime_inventory_cache()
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
        confirmation_failure = (state["confirmation"] or {}).get("failure")
        return {"status": state["status"], "phase": state["phase"],
                "selected_bundle_id": state["selected_bundle_id"],
                "turns": state["turns"], "candidate_attempts": state["candidate_attempts"],
                "failed_attempts": state.get("failed_attempts", 0), "screen_attempts": state.get("screen_attempts", 0),
                "explore_turns": state.get("explore_turns", 0),
                "consecutive_failures": state.get("consecutive_failures", 0),
                "transport_failures": state.get("transport_failures", 0),
                **({"transport_status": state["transport_status"]} if "transport_status" in state else {}),
                "selection_audit": state.get("selection_audit"),
                "stop_reason": state.get("stop_reason"),
                "confirmation_attempts": int(state["confirmation"] is not None),
                "extra_allowed_modules": state["extra_allowed_modules"], "output_dir": str(output_dir),
                **({"confirmation_failure": confirmation_failure} if confirmation_failure is not None else {}),
                **({"enrichment": state["enrichment"]} if "enrichment" in state else {}),
                **({"rule_recommendation": state["rule_recommendation"]} if "rule_recommendation" in state else {})}
