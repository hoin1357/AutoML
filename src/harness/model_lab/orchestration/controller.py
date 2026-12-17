"""Persistent, budgeted candidate design with a single private promotion."""

from concurrent.futures import CancelledError
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from harness import _llm_json
from harness._artifact_io import ArtifactIntegrityError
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
from ..candidates.contracts import _PUBLIC_BRANCHES
from ..design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract, execution_contract_to_referee_recipe,
)
from .context import (PROMOTE_REVIEW_FIELDS, build_model_design_context, build_search_data_profile,
                      candidate_memory, clear_runtime_inventory_cache, compact_model_design_context,
                      project_quick_screen_feedback, project_search_feedback, recent_research_memory,
                      repair_excerpt, repair_request, safe_error, safe_error_fields,
                      search_fold_ids, search_leader)
from .journal import DesignJournal, atomic_json
from .policy import (DesignBudget, best_screen, budget_signal, finalization_reserve, passed_probe,
                     qualified_search_candidates, select_final_candidate)
from .research import (PERSPECTIVES, comparison_limit, comparison_plan, opening_proposal, opening_role,
                       research_brief, research_state, reserve_comparisons, resolve_composition)
from .schema import action_repair_hint, batch_candidate, candidate_design_schema, decode_candidate_turn
from .workspace import SearchWorkspace, SummaryTooLarge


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


def _search_error(error):
    """Only a Search failure may enter the designer's repair cycle."""
    if getattr(error, "host_stop", False) is True or isinstance(error, (ArtifactIntegrityError, CancelledError)) or (
        isinstance(error, kitchen.KitchenExecutionError) and error.diagnostic_stage is not None
        and error.diagnostic_stage not in kitchen.DIAGNOSTIC_STAGES
    ):
        raise error
    if isinstance(error, SummaryTooLarge):
        return "workspace_summary_too_large"
    return safe_error(error)


def _validate_design_output(raw, instruction):
    # Never journal a rejected value. A blocked item leaves an invalid slot,
    # so the controller still accounts for it at the original batch index.
    try:
        validate_output(raw, instruction)
    except InjectionBlocked:
        spec = raw.get("experiment")
        items = spec.get("experiments") if isinstance(spec, dict) else None
        if not isinstance(items, list):
            raise
        validate_output({**raw, "experiment": {**spec, "experiments": []}}, instruction)
        for index, item in enumerate(items):
            try:
                validate_output({"experiment": item}, instruction)
            except InjectionBlocked:
                items[index] = None
        validate_output(raw, instruction)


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
    "invalid_action_payload_fields_set_unused_to_null": "Supply only the payload for the selected action.",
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

    Search workers share the remaining deadline. External synchronous calls use
    admission limits and can finish after the deadline.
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
            search_eda_dir=None, skip_remaining_comparisons=False) -> dict:
        if skip_remaining_comparisons and not resume:
            raise ValueError("Skipping remaining comparisons requires an interrupted comparison stage.")
        try:
            package = _load(design_package, ValidatedDesignPackage)
            contract = _load(execution_contract, ExecutionContract)
            alternatives = (package.decision_terms or {}).get("alternative_outcomes") or []
            if not self.budget.search_only and contract.target_col in {ref["column"] for ref in alternatives}:
                raise ValueError("Separate outcomes are authorized only for development research.")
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
        with development_path.open("rb") as data:
            development_digest = hashlib.file_digest(data, "sha256").hexdigest()
        current_budget = self.budget.model_dump(mode="json")
        binding = {"package": canonical_sha256(package.model_dump(mode="json")),
                   "contract": canonical_sha256(contract.model_dump(mode="json")),
                   "development": development_digest,
                   "instruction": hashlib.sha256(instruction.encode()).hexdigest(),
                   "budget": canonical_sha256(current_budget),
                   "engine": referee._engine_digest()}
        journal = DesignJournal(output_dir)
        with journal.exclusive():
            from harness.service_ontology.search_eda import load_search_eda

            package_snapshot = output_dir / "design_package.json"
            search_ontology = load_search_eda(output_dir, package, contract, binding["development"],
                                              search_eda_dir=search_eda_dir, prompts_dir=self.prompts_dir)
            if search_ontology is not None:
                binding["search_eda"] = search_ontology.digest()
            started = time.monotonic()
            if resume:
                state = journal.restore()
                saved_budget = state.get("budget")
                expandable = {"max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts",
                              "max_inspect_turns", "max_explore_turns", "max_library_requests", "max_runtime_seconds",
                              "max_tokens"}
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
                        and state.get("stop_reason") != "stop_and_promote"
                        and state["status"] in {"no_qualified_candidate", "runtime_exhausted", "token_budget_exhausted"}):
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
                if "pending_experiments" in state:
                    rows = state["last_batch"]["results"]
                    if rows and rows[-1]["status"] == "reserved":
                        rows[-1].update(status="interrupted", code="evaluation_interrupted")
                for trial in (*state["research"]["proposals"], *state["research"].get("comparisons", ())):
                    if trial["status"] == "reserved":
                        trial["status"] = "interrupted"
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
                if skip_remaining_comparisons:
                    # Keep every committed score. In-flight trials were marked interrupted
                    # above. Skip only optional trials, before the normal selection and gates.
                    pending_trials = [trial for trial in state["research"].get("comparisons", ())
                                      if trial["status"] == "pending"]
                    if not pending_trials:
                        raise ValueError("No pending comparisons in the saved study.")
                    for trial in pending_trials:
                        trial.update(status="skipped", code="user_requested_final_evaluation")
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
                         "token_usage": {"input_tokens": 0, "output_tokens": 0, "estimated_tokens": 0},
                         "workspace_results": [], "budget": current_budget,
                         "elapsed_seconds": 0., "checkpoint_at": time.time(),
                         "extra_allowed_modules": [], "inspected_components": [],
                         "screened_candidates": [], "inspected_candidates": [],
                         "feedback": [], "candidates": [], "confirmation": None, "selected_bundle_id": None,
                         "research": research_state(self.budget)}
                journal.record(state, "validated")
            research = state["research"]
            active_trial = None
            researcher = None
            if not package_snapshot.exists():
                atomic_json(package_snapshot, package.model_dump(mode="json"))
            recipe = execution_contract_to_referee_recipe(contract)
            parsed_recipe = referee.parse_recipe(recipe)
            previous_elapsed = state["elapsed_seconds"]
            usage = state["token_usage"]

            def open_workspace():
                generation = state.get("engine_generation", 0)
                name = f"search_workspace-engine-{generation}" if generation else "search_workspace"
                workspace = SearchWorkspace(output_dir / name, development_path, package, contract,
                                            ontology=search_ontology, aggregate_only=self.transport.live)
                if search_ontology and search_ontology.observations:
                    workspace.write_observations(search_ontology)
                return workspace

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
                        "tokens": _remaining(self.budget.max_tokens, sum(usage.values())),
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

            def comparison(entry):
                search = entry.get("search", {})
                screen = entry.get("quick_screen", {})
                metrics = (search or screen).get("metrics", {})
                return {"bundle_id": entry["bundle_id"], "evaluation_status": entry["evaluation_status"],
                        "primary_score": screen.get("primary_score", metrics.get(referee._primary_metric(parsed_recipe))),
                        "worst_score": metrics.get(referee._worst_metric(parsed_recipe)),
                        "baseline_gain": screen.get("gain", metrics.get("baseline_gain")),
                        "eligible": search.get("search_qualified", False)}

            def feedback(action, status, code, *, charge_failure=False, transport_status=None, candidate=None,
                         next_phase="RETURN_FEEDBACK", **details):
                item = {"action": action, "status": status, "code": code, **details}
                if candidate:
                    item["bundle_id"] = candidate["bundle_id"]
                if active_trial is not None:
                    active_trial.update(status=status, code=code)
                    if candidate:
                        active_trial.update(comparison(candidate))
                if "pending_experiments" in state:
                    row = state["last_batch"]["results"][-1]
                    row.update(status=status, code=code)
                    if candidate:
                        row.update(comparison(candidate))
                    item["batch_index"] = row["index"]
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
                checkpoint(next_phase)

            def reject_structure(action, code, error=None):
                details = safe_error_fields(error) if error is not None else {}
                message = _STRUCTURAL_FEEDBACK[code]
                if code in {"invalid_action_payload_fields_set_unused_to_null", "invalid_response_shape"}:
                    message += action_repair_hint(action)
                feedback(action, "rejected", code, charge_failure=True, message=message, **details)

            def recommend_rule():
                state.update(status="search_only" if self.budget.search_only else "deploy_rule",
                             selected_bundle_id=None, rule_recommendation=search_rule)
                checkpoint("DONE", "rule_recommended")

            def saved_bundle(bundle_id):
                # Resolve only host-recorded IDs; never form paths from an unknown request.
                for collection, directory in (("candidates", "bundles"), ("screened_candidates", "screen_bundles")):
                    for entry in state[collection]:
                        if entry["bundle_id"] == bundle_id:
                            return load_bundle(output_dir / directory / entry["bundle_id"])
                raise ValueError("Unknown saved candidate bundle.")

            fastest_reply = None
            search_deadline = (None if self.budget.max_runtime_seconds is None else
                               started + self.budget.max_runtime_seconds - previous_elapsed)

            def next_experiment_seconds(action=None):
                # One design turn can contain many experiments. Charge another
                # item in a batch for one fit, not all the prior items together.
                if action == "submit_candidate":
                    costs = [row["search_seconds"] for row in state["candidates"] if "search_seconds" in row]
                elif action == "screen_candidate":
                    costs = [row["quick_screen"]["elapsed_seconds"] for row in state["screened_candidates"]
                             if row.get("quick_screen", {}).get("elapsed_seconds")]
                else:
                    costs = []
                if costs:
                    return sum(costs) / len(costs)
                attempts = len(state["candidates"]) + len(state["screened_candidates"])
                return elapsed_seconds() / max(1, state["turns"], attempts)

            def evaluate_candidate(turn):
                action = turn.action
                spec = turn.experiment if turn.experiment and "members" in turn.experiment else None
                if spec:
                    turn = resolve_composition(spec, state["candidates"], saved_bundle, contract, action)
                parent = None
                if turn.patch:
                    try:
                        parent = saved_bundle(turn.patch.parent_bundle_id)
                    except ValueError:
                        raise ValueError("Unknown patch parent.")
                elif turn.experiment and "parent_bundle_id" in turn.experiment:
                    parent = saved_bundle(turn.experiment["parent_bundle_id"])
                bundle = assemble_candidate(turn, contract, parent_bundle=parent,
                                            extra_allowed_modules=state["extra_allowed_modules"])
                if turn.experiment and "edits" in turn.experiment:
                    validate_output({"source_code": bundle.source_code}, instruction)
                screening = action == "screen_candidate"
                # Only the exact screened program can use its reserved time.
                # A patch of that program is a separate experiment.
                deadline = search_deadline
                if deadline is not None and reserve_seconds:
                    protected_fit = not screening and final_screen and any(
                        row["bundle_id"] == final_screen and row["source_sha256"] == bundle.source_sha256
                        for row in state["screened_candidates"]
                    )
                    if not protected_fit:
                        deadline -= reserve_seconds
                with kitchen.worker_deadline(deadline):
                    run_candidate(bundle, action, spec, screening)

            def run_candidate(bundle, action, spec, screening):
                collection = state["screened_candidates" if screening else "candidates"]
                generation = state.get("engine_generation", 0)
                existing = next((c for c in collection if c.get("engine_generation", 0) == generation
                                 and c["evaluation_status"] != "runtime_exhausted"
                                 and (c["bundle_id"] == bundle.bundle_id
                                      or c["source_sha256"] == bundle.source_sha256)), None)
                if existing:
                    feedback(action, "skipped", "candidate_already_reserved_or_evaluated", candidate=existing,
                             message=canonical_json(comparison(existing)))
                    return
                bundle_dir = output_dir / ("screen_bundles" if screening else "bundles") / bundle.bundle_id
                save_bundle(bundle, bundle_dir)
                entry = {**candidate_memory(bundle), "evaluation_status": "reserved",
                         "evaluation_turn": state["turns"],
                         "engine_generation": generation}
                if researcher:
                    entry["researcher"] = researcher
                if spec:
                    entry["composition"] = spec
                if not screening:
                    prefix = f"search/engine-{generation}" if generation else "search"
                    entry["search_run"] = f"{prefix}/{bundle.bundle_id}"
                validate_output(entry, instruction)
                collection.append(entry)
                if active_trial is not None:
                    active_trial.update(status="reserved", bundle_id=bundle.bundle_id)
                if "pending_experiments" in state:
                    state["last_batch"]["results"][-1]["bundle_id"] = bundle.bundle_id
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
                        search_started = time.monotonic()
                        report = self.evaluator(
                            bundle_dir / "candidate_pipeline.py", recipe_path, development_path,
                            output_dir / entry["search_run"], evaluate_confirmation=False,
                            extra_allowed_modules=tuple(bundle.extra_allowed_modules),
                            candidate_id=bundle.bundle_id, family_id=bundle.family_id,
                        )
                        projected = project_search_feedback(report, recipe)
                        entry["search_seconds"] = round(time.monotonic() - search_started, 3)
                        workspace.sync_candidate(bundle, projected, recipe, output_dir / entry["search_run"])
                    validate_output(projected, instruction)
                    entry["quick_screen" if screening else "search"] = projected
                    entry["evaluation_status"] = "completed"
                    state["screen_attempts" if screening else "candidate_attempts"] += 1
                except _RuntimeExhausted:
                    entry["evaluation_status"] = "runtime_exhausted"
                    if "pending_experiments" in state:
                        state["last_batch"]["results"].pop()
                    return
                except MemoryError:
                    raise
                except Exception as error:
                    entry["evaluation_status"] = "failed"
                    code = _search_error(error)
                    diagnostics = safe_error_fields(error, bundle.source_code,
                                                    fold_ids=search_fold_ids(recipe))
                    if code in {"unknown_component_id", "invalid_request_or_execution_failed"}:
                        code = "candidate_evaluation_failed"
                    feedback(action, "rejected", code, candidate=entry, charge_failure=True,
                             **diagnostics)
                    return
                if not screening and not (projected["gates"]["leakage"]
                                          and projected["gates"]["reproducibility"]):
                    failed = projected["leakage_check"]["failed_checks"]
                    timeout = next((check for check in failed if "reason_code" in check), None)
                    details = {key: timeout[key] for key in ("reason_code", "phase", "fold_id")} if timeout else {}
                    feedback(action, "rejected", "search_safety_check_failed", candidate=entry, charge_failure=True,
                             **details)
                else:
                    feedback(action, "completed", "screen_feedback_available" if screening else "search_feedback_available",
                             candidate=entry)

            schema = canonical_json(candidate_design_schema())
            codex_cli = self.transport.live and self.transport.run_spec().get("provider") == "codex_ephemeral"

            def encode_request(view):
                payload = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                # Keep the conservative byte reservation. Replays may report
                # recorded usage but have no billable request of their own.
                reserve = (sum(len(s.encode("utf-8")) for s in (instruction, payload, schema))
                           if self.transport.live else 0)
                return payload, reserve

            try:
                stop_limits = ("runtime_seconds", "tokens", "turns", "candidates", "failed_attempts", "consecutive_failures")
                reserve_seconds, final_screen = 0., None
                while ("comparisons" not in research
                       and state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}):
                    available = remaining()
                    if self.budget.reserve_finalization or self.budget.search_only:
                        reserve_seconds, final_screen = finalization_reserve(
                            state, parsed_recipe, search_only=self.budget.search_only,
                            remaining_seconds=available["runtime_seconds"],
                        )
                    pending = state.get("pending_experiments")
                    if pending:
                        rows = state["last_batch"]["results"]
                        count = len(pending["experiment"]["experiments"])
                        if len(rows) == count:
                            state.pop("pending_experiments")
                            continue
                        if pending["action"] == "screen_candidate" and available["screen_attempts"] == 0:
                            state.pop("pending_experiments")
                            state["last_batch"].update(not_run=count - len(rows), stop_reason="screen_attempts")
                            checkpoint("RETURN_FEEDBACK", "batch_screen_limit")
                            continue
                    # The model already paid for this turn. Only evaluation limits
                    # apply to the rest of its proposals, including on resume.
                    exhausted = next((key for key in stop_limits if available[key] == 0
                                      and not (pending and key in {"tokens", "turns"})), None)
                    if exhausted:
                        state["stop_reason"] = exhausted
                        break
                    if reserve_seconds and available["runtime_seconds"] is not None:
                        estimate = next_experiment_seconds(pending["action"] if pending else None)
                        if available["runtime_seconds"] <= reserve_seconds + estimate:
                            state["stop_reason"] = "finalization_reserve"
                            break
                    if not pending and reserve_comparisons(
                            research, available, state["candidates"], parsed_recipe,
                            finalization_seconds=reserve_seconds, search_only=self.budget.search_only):
                        state["stop_reason"] = "comparison_reserve"
                        break
                    if pending:
                        index = len(rows)
                        rows.append({"index": index + 1, "status": "reserved"})
                        researcher = state.get("batch_researcher")
                        try:
                            evaluate_candidate(batch_candidate(pending, index))
                        except MemoryError:
                            raise
                        except Exception as error:
                            feedback(pending["action"], "rejected", _search_error(error), charge_failure=True,
                                     **safe_error_fields(error))
                        continue
                    checkpoint("PREPARE_CONTEXT")
                    # The initial team proposals share the ontology, not each other's
                    # sources, notes, scores, workspace paths or evaluation feedback.
                    blind = opening_role(research)
                    history = {} if blind else state
                    last_feedback = history["feedback"][-1] if history.get("feedback") else {}
                    recent_inspection = (state["inspected_candidates"]
                                         if last_feedback.get("code") == "candidate_source_available" else ())
                    context = build_model_design_context(
                        package, contract, extra_allowed_modules=state["extra_allowed_modules"],
                        inspected_components=(state["inspected_components"]
                                              if last_feedback.get("code") == "component_source_available" else ()),
                        candidates=history.get("candidates", ()),
                        screened_candidates=history.get("screened_candidates", ()),
                        inspected_candidates=recent_inspection,
                        remaining_budget=available, feedback=history.get("feedback", ()), system_instruction=instruction,
                        search_data_profile=search_data_profile,
                        workspace_results=history.get("workspace_results", ()),
                        workspace_files=() if blind else workspace.list_files()["files"],
                        search_ontology=search_ontology, search_rule=search_rule,
                    )
                    runtime_left = remaining()["runtime_seconds"]
                    context["remaining_budget"]["runtime_seconds"] = runtime_left
                    if research["mode"] != "legacy":
                        context["research_plan"] = research_brief(research, context, state["turns"])
                        validate_output(context["research_plan"], instruction)
                        researcher = context["research_plan"]["researcher"]
                    view = compact_model_design_context(context)
                    repair = repair_request(context["feedback"], history)
                    if repair:
                        validate_output(repair, instruction)
                        view["repair"] = repair
                    reviewed = history.get("inspected_candidates", ())
                    if last_feedback.get("code") == "screen_feedback_available" and state.get("reviewed_leader_id"):
                        # A later inspection of a challenger must not evict the reviewed leader.
                        reviewed = [row for row in state["candidates"] if row["bundle_id"] == state["reviewed_leader_id"]]
                    memory = recent_research_memory(context, history.get("workspace_results", ()), reviewed)
                    if memory:
                        validate_output(memory, instruction)
                        view["research_memory"] = memory
                    for key in ("research_note", "last_batch"):
                        if key in history:
                            view[key] = history[key]
                    tokens_left = available["tokens"]
                    reserve = encode_request(view)[1] if self.transport.live else 0
                    # Codex CLI has no hard output cap. Hold room for a reply at
                    # admission only, without adding a forecast to actual usage.
                    output_reserve = 0
                    if codex_cli and tokens_left is not None:
                        output_reserve = max(2048, usage["output_tokens"] // max(1, state["turns"]),
                                             state.get("recent_output_tokens", 0))
                    # Drop optional recall before it can displace current evidence or a final decision.
                    if (memory and self.transport.live and tokens_left is not None
                            and tokens_left <= reserve + max(1024, output_reserve) + 512):
                        view.pop("research_memory")
                        reserve = encode_request(view)[1]
                    signal = budget_signal(context["remaining_budget"], turns=state["turns"],
                                           tokens_used=sum(usage.values()), elapsed_seconds=elapsed_seconds(),
                                           prompt_reserve=reserve + output_reserve)
                    if reserve_seconds:
                        if "tokens" in signal["reasons"]:
                            state["stop_reason"] = "tokens"
                            break
                        if runtime_left is not None:
                            runtime_left -= reserve_seconds
                            if runtime_left <= 0:
                                state["stop_reason"] = "finalization_reserve"
                                break
                    if blind and (signal["likely_last_turn"]
                                  or (available["turns"] is not None
                                      and available["turns"] < len(PERSPECTIVES) + 1 - len(research["proposals"]))
                                  or (tokens_left is not None and not research["proposals"]
                                      and tokens_left < 2 * (reserve + output_reserve))):
                        research.update(mode="guided", fallback="opening_budget")
                        continue
                    if output_reserve:
                        signal["output_reserve_tokens"] = output_reserve
                    view["budget_signal"] = signal
                    payload, reserve = encode_request(view)
                    if (self.transport.live and tokens_left is not None
                            and tokens_left <= reserve + max(1024, output_reserve)):
                        # Leave room for a final decision even after a large inspection result.
                        signal.update(likely_last_turn=True, decision_summary_only=True)
                        if "tokens" not in signal["reasons"]:
                            signal["reasons"].append("tokens")
                        summary = {key: view[key] for key in (
                            "decision_focus", "exploration_status", "consultation_agreement", "execution_contract",
                            "research_note", "remaining_budget", "budget_signal", "research_plan") if key in view}
                        best = best_screen(context["screened_candidates"],
                                            context["decision_focus"]["objective"]["lower_is_better"])
                        if best:
                            summary["screened_candidates"] = [{
                                "bundle_id": best["bundle_id"],
                                "quick_screen": {"primary_score": best["quick_screen"]["primary_score"]},
                            }]
                        payload, reserve = encode_request(summary)
                    if tokens_left is not None and tokens_left <= reserve + output_reserve:
                        state["stop_reason"] = "tokens"
                        break
                    # A completed development result can be selected locally. Don't spend
                    # the tail of the budget on a call shorter than any reply in this run.
                    if (self.budget.search_only and self.transport.live and fastest_reply is not None
                            and runtime_left is not None and remaining()["runtime_seconds"] <= fastest_reply
                            and qualified_search_candidates(state["candidates"], parsed_recipe)):
                        state["stop_reason"] = "finalization_reserve"
                        break
                    request = RoleContext(messages=(("system", instruction), ("user", payload)),
                                          role="model_design", schema_name="CandidateDesignTurn", schema_json=schema,
                                          is_recovery=bool(repair and not signal.get("decision_summary_only")),
                                          timeout_seconds=runtime_left,
                                          max_output_tokens=None if tokens_left is None else tokens_left - reserve)
                    usage["estimated_tokens"] += reserve
                    state["turns"] += 1
                    checkpoint("WAIT_FOR_DESIGN", "turn_reserved")
                    action = "invalid"
                    try:
                        check_runtime()
                    except _RuntimeExhausted:
                        usage["estimated_tokens"] -= reserve
                        state["turns"] -= 1
                        break
                    try:
                        try:
                            sent_at = time.monotonic()
                            response = send_attempt(self.transport, request)
                            if response.status == "completed":
                                duration = time.monotonic() - sent_at
                                fastest_reply = duration if fastest_reply is None else min(fastest_reply, duration)
                        except RuntimeError as error:
                            # The host can reject admission before making a billable call.
                            reason = {"token_budget_exhausted": "tokens", "runtime_exhausted": "runtime_seconds"}.get(
                                getattr(error, "budget_status", None))
                            if not (self.budget.reserve_finalization or self.budget.search_only) or not reason:
                                raise
                            usage["estimated_tokens"] -= reserve
                            state["turns"] -= 1
                            state["stop_reason"] = reason
                            break
                        # Charge every attempt before parsing, including retries and invalid replies.
                        if response.input_tokens is not None:
                            usage["estimated_tokens"] -= reserve
                            usage["input_tokens"] += response.input_tokens
                        if response.output_tokens is not None:
                            usage["output_tokens"] += response.output_tokens
                            if codex_cli:
                                state["recent_output_tokens"] = response.output_tokens
                        elif self.transport.live and response.output:
                            usage["estimated_tokens"] += len(response.output.encode("utf-8"))
                        state["transport_status"] = response.status
                        if response.status != "completed":
                            state["transport_failures"] += 1
                            state["consecutive_transport_failures"] += 1
                            delay = transport_retry_delay(response.status, state["consecutive_transport_failures"])
                            retry_budget = remaining()
                            runtime_left = retry_budget["runtime_seconds"]
                            transient = response.status in TRANSIENT_TRANSPORT_STATUSES
                            unknown = self.transport.live and None in (response.input_tokens, response.output_tokens)
                            exhausted = delay is None or retry_budget["turns"] == 0
                            # An ambiguous live charge or a permanent refusal is not a
                            # reason to spend again, nor permission to start Confirmation.
                            if unknown or not transient or exhausted:
                                reason = ("transport_usage_unknown" if unknown else
                                          "transport_failed" if not transient else
                                          "turns" if delay is not None else "transport_retry_exhausted")
                                # Persist the decision with the failure, before any
                                # possible restart. Only already qualified full trials
                                # can close locally; screens never promote themselves.
                                recover = (transient and not unknown
                                           and qualified_search_candidates(state["candidates"], parsed_recipe))
                                state["stop_reason"] = reason
                                if recover:
                                    research["comparison_skipped"] = "transport_exhausted"
                                else:
                                    state["status"] = "transport_failed"
                                feedback(action, "rejected", f"transport_{response.status}",
                                         transport_status=response.status, next_phase="SELECT_FINAL" if recover else "STOPPED")
                                if recover:
                                    break
                                return self._result(state, output_dir)
                            feedback(action, "rejected", f"transport_{response.status}", transport_status=response.status)
                            if retry_budget["runtime_seconds"] == 0:
                                state["stop_reason"] = "runtime_seconds"
                                break
                            if retry_budget["tokens"] == 0:
                                state["stop_reason"] = "tokens"
                                break
                            if (runtime_left is not None and runtime_left <= reserve_seconds + delay
                                    and (reserve_seconds or qualified_search_candidates(state["candidates"], parsed_recipe))):
                                state["stop_reason"] = "finalization_reserve"
                                break
                            wait = delay if runtime_left is None else min(delay, runtime_left)
                            if wait:
                                getattr(self.transport, "wait_before_retry", self.sleep)(wait)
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
                            raw = _llm_json.loads(response.output)
                        except ValueError:
                            reject_structure(action, "invalid_json_encoding")
                            continue
                        if not isinstance(raw, dict):
                            reject_structure(action, "response_not_object")
                            continue
                        proposed_action = raw.get("action")
                        if type(proposed_action) is str and proposed_action in _PUBLIC_BRANCHES:
                            action = proposed_action
                        # Inspection/library requests reserve their own budgets up front.
                        # Candidate/screen budgets count only completed evaluations.
                        counter, limit = {
                            "inspect_component": ("inspect_turns", self.budget.max_inspect_turns),
                            "inspect_candidate": ("inspect_turns", self.budget.max_inspect_turns),
                            "request_library": ("library_requests", self.budget.max_library_requests),
                            "explore_workspace": ("explore_turns", self.budget.max_explore_turns),
                        }.get(action, (None, None))
                        if blind and action != "submit_candidate":
                            feedback(action, "denied", "independent_proposal_required", charge_failure=True)
                            continue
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
                            _validate_design_output(raw, instruction)
                            turn = CandidateDesignTurn.model_validate(raw)
                        except (ValueError, InjectionBlocked) as error:
                            code = safe_error(error)
                            if code not in _STRUCTURAL_FEEDBACK and action != "request_library":
                                code = "invalid_response_shape"
                            if code in _STRUCTURAL_FEEDBACK:
                                reject_structure(action, code, error)
                                continue
                            raise
                        if blind and not opening_proposal(turn):
                            feedback(action, "denied", "independent_proposal_required", charge_failure=True)
                            continue
                        if not blind and turn.research_note is not None:
                            state["research_note"] = turn.research_note
                        if not blind and research["mode"] == "team":
                            research["reviewed"] = True
                        state.pop("last_batch", None)
                        action_budget = remaining()
                        runtime_left = action_budget["runtime_seconds"]
                        if runtime_left == 0 and action != "stop_and_promote":
                            state["stop_reason"] = "runtime_seconds"
                            break
                        if reserve_seconds and runtime_left is not None and action not in {
                            "stop_and_promote", "deploy_rule", "needs_enrichment"
                        }:
                            runtime_left -= reserve_seconds
                            if runtime_left <= next_experiment_seconds(action):
                                state["stop_reason"] = "finalization_reserve"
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
                                if result.get("exit_code") and result.get("aggregate_only") and result.get("hint"):
                                    result.update(repair_excerpt(request.code, result.get("line")))
                            result = workspace.sanitize(result)
                            validate_output(result, instruction)
                            state["workspace_results"] = [*state["workspace_results"], {
                                "operation": request.operation, "result": result}][-8:]
                            if result.get("exit_code", 0) != 0:
                                diagnostics = {
                                    key: result[key] for key in (
                                        "reason_code", "line", "cause", "allowed_modules",
                                        "blocked_symbol", "blocked_attribute", "blocked_module"
                                    ) if key in result
                                }
                                feedback(action, "rejected", "workspace_execution_failed", charge_failure=True,
                                         **diagnostics)
                            else:
                                feedback(action, "completed", "workspace_result_available")
                        elif action == "inspect_component":
                            inspected = []
                            for name in turn.component_ids:
                                component = components.inspect_component(name)
                                inspected.append({"component_id": name, "source_code": component["component_source"],
                                                  "example": f"from mlkit import {name}\n" + component["example"].partition("\n")[2]})
                            state["inspected_components"] = inspected
                            feedback(action, "completed", "component_source_available")
                        elif action == "inspect_candidate":
                            inspected = []
                            for bundle_id in turn.bundle_ids:
                                bundle = saved_bundle(bundle_id)
                                item = {**candidate_memory(bundle), "source_code": bundle.source_code}
                                validate_output(item, instruction)
                                inspected.append(item)
                            state["inspected_candidates"] = inspected
                            leader_id = (context["decision_focus"]["current_leader"] or {}).get("bundle_id")
                            if leader_id in turn.bundle_ids:
                                state["reviewed_leader_id"] = leader_id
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
                                    for proposal in research["proposals"]:
                                        if proposal.get("evaluation_status") == "completed":
                                            proposal.update(evaluation_status="engine_changed", eligible=False,
                                                            primary_score=None, worst_score=None, baseline_gain=None)
                                    state["workspace_results"] = []
                                    state["inspected_candidates"] = []
                                    state.pop("reviewed_leader_id", None)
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
                            state.update(stop_reason=action, stop_rationale=turn.reason)
                            state["status"] = "needs_enrichment"
                            checkpoint("STOPPED")
                            return self._result(state, output_dir)
                        elif action == "deploy_rule":
                            leader = context["decision_focus"]["current_leader"]
                            denial = _rule_exit_denial(
                                parsed_recipe, search_rule, leader["primary_score"] if leader else None,
                                context["exploration_status"]["completed_official_count"] > 0)
                            if denial is None:
                                state.update(stop_reason=action, stop_rationale=turn.reason)
                                recommend_rule()
                                return self._result(state, output_dir)
                            feedback(action, "denied", denial, charge_failure=True)
                        elif action == "stop_and_promote":
                            bundle_id = turn.recommended_bundle_id
                            exploration = context["exploration_status"]
                            if not exploration["completed_official_count"]:
                                leader = context["decision_focus"]["current_leader"]
                                if _rule_exit_denial(parsed_recipe, search_rule,
                                                     leader["primary_score"] if leader else None, False):
                                    feedback(action, "denied", "qualified_full_search_required",
                                             message="Run submit_candidate first. A screen alone cannot qualify a model.")
                                    continue
                            challenges = state.get("promote_challenges", 0)
                            can_compare = (
                                self.budget.challenge_early_promote and not signal["likely_last_turn"]
                                and (action_budget["turns"] is None or action_budget["turns"] >= 2)
                                and action_budget["candidates"] != 0
                                and (runtime_left is None or
                                     runtime_left > reserve_seconds + next_experiment_seconds("submit_candidate"))
                            )
                            reviewed = ("promote_reviewed_best" in state
                                        and state["promote_reviewed_best"] == exploration["best_bundle_id"])
                            if (can_compare and not reviewed and (len(exploration["distinct_families_tried"]) <= 1
                                                                   or exploration["stale_rounds_since_best"] == 0)):
                                state["promote_reviewed_best"] = exploration["best_bundle_id"]
                                state["promote_challenges"] = challenges + 1
                                feedback(
                                    action, "review_requested", "confirm_convergence_before_promote",
                                    charge_failure=False, recommended_bundle_id=bundle_id,
                                    exploration_status={name: exploration[name] for name in PROMOTE_REVIEW_FIELDS},
                                    message=("탐색 예산이 남았고 접근이 한 계열에 집중됐거나 최고 점수를 방금 갱신했습니다. "
                                             "다른 모델 계열, 피처·전처리, 폴드 내부 튜닝, 여러 계열의 OOF 스태킹·블렌딩이 "
                                             "현재 최고 점수를 넘을 수 있는지 검토하세요. "
                                             "개선 여지가 있으면 다른 접근을 검증하세요. 충분하면 비교한 결과와 약점, 추가 이득이 작은 근거를 reason에 담아 승격을 요청하세요."),
                                )
                                continue
                            if reviewed and exploration["best_bundle_id"]:
                                # The researcher owns the stopping decision. Record
                                # measured alternatives, not a repeated request as evidence.
                                research["promotion_review"] = {
                                    "measured_alternatives": exploration["measured_search_count"] - 1,
                                    "trials_since_leader": exploration["stale_rounds_since_best"],
                                }
                            state["llm_recommended_bundle_id"] = bundle_id
                            state.update(stop_reason=action, stop_rationale=turn.reason)
                            break
                        elif action in {"submit_candidate", "screen_candidate"}:
                            if turn.experiment and "experiments" in turn.experiment:
                                state["pending_experiments"] = turn.model_dump(mode="json", exclude_none=True)
                                state["batch_researcher"] = researcher
                                state["last_batch"] = {"action": action, "results": []}
                                checkpoint("VALIDATE_CANDIDATE", "batch_received")
                            else:
                                if blind:
                                    proposal = {"researcher": blind, "hypothesis": (turn.hypothesis or "")[:500]}
                                    research["proposals"].append(proposal)
                                    active_trial = proposal
                                evaluate_candidate(turn)
                    except MemoryError:
                        raise
                    except Exception as error:
                        code = str(error) if isinstance(error, _LibraryDenied) else _search_error(error)
                        feedback(action, "denied" if action == "request_library" else "rejected", code,
                                 charge_failure=True, **safe_error_fields(error))
                    finally:
                        active_trial = None
                # These fixed Search trials need no further LLM calls. Keep the
                # plan durable so recovery never repeats an in-flight trial.
                reserve_fit = self.budget.reserve_finalization or (self.budget.search_only and final_screen is not None)
                closing = reserve_fit and state.get("stop_reason") in {"tokens", "runtime_seconds", "finalization_reserve"}
                if closing and "pending_experiments" in state:
                    pending = state.pop("pending_experiments")
                    batch = state["last_batch"]
                    batch.update(not_run=len(pending["experiment"]["experiments"]) - len(batch["results"]),
                                 stop_reason=state["stop_reason"])
                if closing:
                    research["comparison_skipped"] = "finalization_reserve"
                    available = remaining()
                    if state["stop_reason"] != "runtime_seconds" and final_screen and all(
                        available[limit] != 0 for limit in stop_limits if limit not in {"tokens", "turns"}
                    ):
                        researcher = "finalization"
                        research["final_screen"] = final_screen
                        evaluate_candidate(CandidateDesignTurn(action="submit_candidate",
                                                               experiment={"parent_bundle_id": final_screen}))
                elif research["mode"] != "legacy" and state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}:
                    if "comparisons" not in research:
                        plan = comparison_plan(state["candidates"], parsed_recipe)
                        if plan and "pending_experiments" not in state:
                            anchor = plan[0]["experiment"]["members"][0]
                            research["primary_metric"] = referee._primary_metric(parsed_recipe)
                            research["reference"] = comparison(next(
                                row for row in state["candidates"] if row["bundle_id"] == anchor))
                            research["comparisons"] = plan
                            checkpoint("COMPARE", "comparison_plan")
                        else:
                            research["comparison_skipped"] = "pending_batch" if plan else "no_applicable_trial"
                    researcher = "comparison"
                    for trial in research.get("comparisons", ()):
                        if trial["status"] != "pending":
                            continue
                        spec = trial["experiment"]
                        minimum = finalization_reserve(state, parsed_recipe)[0] if self.budget.reserve_finalization else 0.
                        limit = comparison_limit(remaining(), spec, state["candidates"], minimum,
                                                 search_only=self.budget.search_only)
                        if limit:
                            trial.update(status="skipped", code=limit)
                            continue
                        active_trial = trial
                        try:
                            evaluate_candidate(CandidateDesignTurn(action="submit_candidate", experiment=spec))
                        except MemoryError:
                            raise
                        except Exception as error:
                            feedback("submit_candidate", "rejected", _search_error(error), charge_failure=True,
                                     **safe_error_fields(error))
                        finally:
                            active_trial = None
                check_cancel = getattr(self.transport, "check_cancel", None)
                if check_cancel:
                    check_cancel()
                checkpoint("SELECT_FINAL")
                selected, state["selection_audit"] = select_final_candidate(
                    state["candidates"], parsed_recipe, recommended_bundle_id=state.get("llm_recommended_bundle_id"),
                    near_tie_tolerance_ratio=self.budget.near_tie_tolerance_ratio, return_audit=True)
                # Recompute from the journaled evaluations: the loop can stop
                # immediately after an official candidate was evaluated.
                time_up = remaining()["runtime_seconds"] == 0 or (closing and state["stop_reason"] == "runtime_seconds")
                if selected is None and search_rule and search_rule.get("eligible_rule") and not (
                        time_up and self.budget.reserve_finalization):
                    objective = referee.objective_for(parsed_recipe)
                    primary = objective.metric_id
                    leader = search_leader(state["candidates"], primary, referee.lower_is_better(objective))
                    score = leader["search"]["metrics"][primary] if leader else None
                    if _rule_exit_denial(parsed_recipe, search_rule, score, qualified=False) is None:
                        recommend_rule()
                        return self._result(state, output_dir)
                # A development-only selection uses completed journal entries.
                # At the deadline never launch a new confirmation or evaluation.
                if selected is None or (time_up and not self.budget.search_only):
                    if time_up:
                        state.update(status="runtime_exhausted", stop_reason="runtime_seconds")
                    elif state.get("stop_reason") == "tokens":
                        state["status"] = "token_budget_exhausted"
                    else:
                        state["status"] = "no_qualified_candidate"
                    checkpoint("STOPPED")
                    return self._result(state, output_dir)
                if referee._engine_digest() != binding["engine"]:
                    raise ValueError("Evaluation engine changed during the design run.")
                if self.budget.search_only:
                    state.update(status="search_only", selected_bundle_id=selected["bundle_id"])
                    checkpoint("DONE", "development_comparison")
                    return self._result(state, output_dir)
                bundle = load_bundle(output_dir / "bundles" / selected["bundle_id"])
                if check_cancel:
                    check_cancel()
                state["selected_bundle_id"] = selected["bundle_id"]
                state["confirmation"] = {"bundle_id": selected["bundle_id"], "status": "reserved"}
                checkpoint("CONFIRM_ONCE", "confirmation_reserved")
                try:
                    check_runtime()
                    with kitchen.worker_deadline(search_deadline):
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
            except MemoryError:
                raise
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
        limit = state["budget"]["max_tokens"]
        actual = state["token_usage"]["input_tokens"] + state["token_usage"]["output_tokens"]
        return {"status": state["status"], "phase": state["phase"],
                "research": state["research"],
                "selected_bundle_id": state["selected_bundle_id"],
                "turns": state["turns"], "candidate_attempts": state["candidate_attempts"],
                "failed_attempts": state.get("failed_attempts", 0), "screen_attempts": state.get("screen_attempts", 0),
                "explore_turns": state.get("explore_turns", 0),
                "consecutive_failures": state.get("consecutive_failures", 0),
                "transport_failures": state.get("transport_failures", 0),
                **({"transport_status": state["transport_status"]} if "transport_status" in state else {}),
                "selection_audit": state.get("selection_audit"),
                "stop_reason": state.get("stop_reason"),
                "stop_rationale": state.get("stop_rationale"),
                **({"research_note": state["research_note"]} if "research_note" in state else {}),
                "elapsed_seconds": state["elapsed_seconds"], "token_usage": state["token_usage"],
                "tokens_used": sum(state["token_usage"].values()),
                **({"token_budget_overrun": actual - limit} if limit is not None and actual > limit else {}),
                "confirmation_attempts": int(state["confirmation"] is not None),
                "extra_allowed_modules": state["extra_allowed_modules"], "output_dir": str(output_dir),
                **({"confirmation_failure": confirmation_failure} if confirmation_failure is not None else {}),
                **({"enrichment": state["enrichment"]} if "enrichment" in state else {}),
                **({"rule_recommendation": state["rule_recommendation"]} if "rule_recommendation" in state else {})}
