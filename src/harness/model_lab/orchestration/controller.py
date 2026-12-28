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
    TRANSIENT_TRANSPORT_STATUSES, is_dot_dev_runtime, send_attempt, transport_retry_delay,
)
from harness.contracts.common import canonical_sha256

from .. import _kitchen_sandbox as sandbox, components, kitchen, referee
from ..candidates import CandidateDesignTurn, assemble_candidate, load_bundle, save_bundle, validate_library_request
from ..candidates.contracts import _PUBLIC_BRANCHES
from ..design_package import (
    ExecutionContract, ValidatedDesignPackage, build_execution_contract, execution_contract_to_referee_recipe,
)
from .context import (_baseline_names, build_model_design_context, build_search_data_profile,
                      candidate_memory, clear_runtime_inventory_cache, compact_model_design_context,
                      project_quick_screen_feedback, project_search_feedback, recent_research_memory,
                      repair_excerpt, repair_request, safe_error, safe_error_fields,
                      search_failure_facts, search_fold_ids)
from .journal import DesignJournal, atomic_json
from .policy import (RESEARCH_DECISION_POLICY, DesignBudget, best_screen, budget_signal, finalization_reserve,
                     passed_probe, qualified_search_candidates, research_decision)
from .research import research_brief, research_state, resolve_composition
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


class IterativeDesignController:
    """Evaluator injections follow referee.run_development's call signature.

    Search workers share the remaining deadline. External synchronous calls use
    admission limits and can finish after the deadline.
    Interrupted evaluation reservations are never replayed (at-most-once). A crash
    after an external effect and before its result commits stops that evaluation.
    """

    def __init__(self, transport: APITransport, *, prompts_dir: Path, budget: DesignBudget | None = None,
                 evaluator=None, screener=None, library_installer=None, sleep=None, llm_owned_research=False):
        self.transport = transport
        self.llm_owned_research = llm_owned_research
        self.prompts_dir = Path(prompts_dir)
        self.budget = budget or DesignBudget()
        self.dot_dev = is_dot_dev_runtime(transport)
        self.trusted_declarative_dev = (self.dot_dev and
            transport.run_spec().get("execution_kind") == "trusted_declarative_dev")
        self.evaluator = evaluator or referee.run_development
        self.screener = screener
        self.library_installer = library_installer or _install
        self.sleep = sleep if sleep is not None else time.sleep

    def run(self, design_package, execution_contract, development_path, output_dir, *, resume=False,
            search_eda_dir=None, skip_remaining_comparisons=False) -> dict:
        from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport

        if type(self.transport) is DotAssessmentResearchTransport:
            raise ValueError("Prospective assessment requires a separately authorized Search entrypoint.")
        if self.dot_dev and (resume or not self.llm_owned_research or not self.budget.search_only
                             or self.budget.reserve_finalization or self.budget.allow_library_install
                             or self.budget.max_tokens is not None or self.budget.max_turns is None
                             or self.budget.max_turns > 24 or self.budget.max_runtime_seconds is None
                             or self.budget.max_runtime_seconds > 1800):
            raise ValueError("Dot DEV runtime requires a fresh bounded Search-only design run.")
        if skip_remaining_comparisons:
            raise ValueError("No host-selected comparisons are available in an LLM-owned study.")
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
        if self.trusted_declarative_dev:
            from .declarative_controller import run_trusted_declarative

            return run_trusted_declarative(self, package, contract, development_path, output_dir,
                                           search_eda_dir=search_eda_dir)
        from . import rule_selection
        strict_rule = self.llm_owned_research is True
        rule_policy = (package.decision_terms or {}).get("rule_policy")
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
                   "engine": referee._engine_digest(), "decision_policy": RESEARCH_DECISION_POLICY}
        if strict_rule:
            binding["decision_policy"] += "/named-rule-v2/single-proposal-v1"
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
                        for key in ("package", "contract", "development", "instruction", "search_eda", "engine",
                                    "decision_policy"))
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
                        and state["status"] in {"no_qualified_candidate", "runtime_exhausted", "token_budget_exhausted",
                                                "research_budget_exhausted"}):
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
                         "token_usage": {"input_tokens": 0, "output_tokens": 0, "estimated_tokens": 0},
                         "workspace_results": [], "budget": current_budget,
                         "elapsed_seconds": 0., "checkpoint_at": time.time(),
                         "extra_allowed_modules": [], "inspected_components": [],
                         "screened_candidates": [], "inspected_candidates": [],
                         "feedback": [], "candidates": [], "confirmation": None, "selected_bundle_id": None,
                         "research": research_state(self.budget)}
                if self.dot_dev:
                    state.update(dev_only_unmetered=True, provider_verified=False, unknown_usage_calls=0,
                                 total_provider_tokens=None, provider_cost=None)
                journal.record(state, "validated")
            research = state["research"]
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
                    summary = (rule_selection.measure(recipe, development_path, rule_policy, package.agreement_sha256)
                               if strict_rule else referee.evaluate_search_rules(recipe, development_path))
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

            def record_search_evidence():
                rows = [comparison(entry) for entry in state["candidates"]
                        if entry["evaluation_status"] == "completed"]
                eligible = {entry["bundle_id"] for entry in qualified_search_candidates(state["candidates"], parsed_recipe)}
                for row in rows:
                    row["eligible"] = row["bundle_id"] in eligible
                research["search_evidence"] = {
                    "primary_metric": referee._primary_metric(parsed_recipe),
                    "baseline": (search_rule or {}).get("strongest_baseline_score" if strict_rule else "primary_score"),
                    "measured_candidates": len(rows),
                    "eligible_candidates": len(eligible),
                    "recent_candidates": rows[-12:],
                }

            def feedback(action, status, code, *, charge_failure=False, transport_status=None, candidate=None,
                         next_phase="RETURN_FEEDBACK", **details):
                item = {"action": action, "status": status, "code": code, **details}
                if candidate:
                    item["bundle_id"] = candidate["bundle_id"]
                    if strict_rule and (facts := search_failure_facts(candidate.get("failure"))):
                        item["failure"] = facts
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
                recommended = search_rule
                if strict_rule:
                    exact = state["rule_choice"]
                    recommended = {**search_rule, "comparison_rule_id": exact["comparison_rule_id"],
                                   "eligible_rule": exact["recommended_rule_id"], "primary_score": exact["selected_search_score"],
                                   "metrics": {exact["primary_metric"]: exact["selected_search_score"]}}
                state.update(status="search_only" if self.budget.search_only else "deploy_rule",
                             selected_bundle_id=None, rule_recommendation=recommended)
                checkpoint("DONE", "rule_recommended")

            def saved_attempt(bundle_id):
                # Resolve only host-recorded IDs; never form paths from an unknown request.
                for collection, directory in (("candidates", "bundles"), ("screened_candidates", "screen_bundles")):
                    for entry in reversed(state[collection]):
                        if entry["bundle_id"] == bundle_id:
                            return load_bundle(output_dir / directory / entry["bundle_id"]), entry
                raise ValueError("Unknown saved candidate bundle.")

            def saved_bundle(bundle_id):
                return saved_attempt(bundle_id)[0]

            search_deadline = (None if self.budget.max_runtime_seconds is None else
                               started + self.budget.max_runtime_seconds - previous_elapsed)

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
                with kitchen.worker_deadline(search_deadline):
                    run_candidate(bundle, action, spec, screening)

            def run_candidate(bundle, action, spec, screening):
                collection = state["screened_candidates" if screening else "candidates"]
                generation = state.get("engine_generation", 0)
                existing = next((c for c in collection if c.get("engine_generation", 0) == generation
                                 and c["evaluation_status"] != "runtime_exhausted"
                                 and (c["bundle_id"] == bundle.bundle_id
                                      or c["source_sha256"] == bundle.source_sha256)), None)
                if existing:
                    prior = comparison(existing)
                    # Record the actual prior attempt, not a score for the
                    # new request or approval to substitute the prior ID.
                    identity = {"requested_bundle_id": bundle.bundle_id,
                                "evaluation_status": prior["evaluation_status"]} if strict_rule else {}
                    feedback(action, "skipped", "candidate_already_reserved_or_evaluated", candidate=existing,
                             message=canonical_json(prior), **identity)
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
                            # Studio executes the submitted design, not referee-chosen ablations.
                            **({"shared_features_only": True} if strict_rule else {}),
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
                    if strict_rule:
                        entry["failure"] = search_failure_facts({
                            "code": code, "stage": "quick_screen" if screening else "search", **diagnostics,
                        })
                    feedback(action, "rejected", code, candidate=entry, charge_failure=True,
                             **diagnostics)
                    return
                if not screening and not (projected["gates"]["leakage"]
                                          and projected["gates"]["reproducibility"]):
                    failed = projected["leakage_check"]["failed_checks"]
                    timeout = next((check for check in failed if "reason_code" in check), None)
                    details = {key: timeout[key] for key in ("reason_code", "phase", "fold_id")} if timeout else {}
                    if strict_rule:
                        entry["failure"] = search_failure_facts({
                            "code": "search_safety_check_failed", "stage": "search", **details,
                            "leakage_passed": projected["gates"]["leakage"],
                            "reproducibility_passed": projected["gates"]["reproducibility"],
                        })
                    feedback(action, "rejected", "search_safety_check_failed", candidate=entry, charge_failure=True,
                             **details)
                else:
                    feedback(action, "completed", "screen_feedback_available" if screening else "search_feedback_available",
                             candidate=entry)

            design_schema = candidate_design_schema()
            if strict_rule:
                design_schema["properties"]["recommended_rule_id"] = {"type": ["string", "null"], "description":
                    "For deploy_rule, name exactly one ID listed in fallback_rules.eligible_rules and give a reason. Otherwise null."}
                design_schema["required"].append("recommended_rule_id")
            schema = canonical_json(design_schema)
            codex_cli = self.transport.live and self.transport.run_spec().get("provider") == "codex_ephemeral"

            def encode_request(view):
                if strict_rule:
                    ev = (search_rule or {}).get("choice_evidence") or {}
                    rule_facts = {k: ev[k] for k in (
                        "comparison_rule_id", "comparison_score", "eligible_rules", "primary_metric") if k in ev}
                    validate_output(rule_facts, instruction)
                    view = dict(view, fallback_rules=rule_facts)
                payload = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                # Keep the conservative byte reservation. Replays may report
                # recorded usage but have no billable request of their own.
                reserve = (sum(len(s.encode("utf-8")) for s in (instruction, payload, schema))
                           if self.transport.live else 0)
                return payload, reserve

            try:
                stop_limits = ("runtime_seconds", "tokens", "turns", "failed_attempts", "consecutive_failures")
                while state["phase"] not in {"SELECT_FINAL", "CONFIRM_ONCE", "FREEZE"}:
                    available = remaining()
                    pending = state.get("pending_experiments")
                    if pending:
                        rows = state["last_batch"]["results"]
                        count = len(pending["experiment"]["experiments"])
                        if len(rows) == count:
                            state.pop("pending_experiments")
                            continue
                        limit = "screen_attempts" if pending["action"] == "screen_candidate" else "candidates"
                        if available[limit] == 0:
                            state.pop("pending_experiments")
                            state["last_batch"].update(not_run=count - len(rows), stop_reason=limit)
                            checkpoint("RETURN_FEEDBACK", "batch_" + limit + "_limit")
                            continue
                    # The model already paid for this turn. Only evaluation limits
                    # apply to the rest of its proposals, including on resume.
                    exhausted = next((key for key in stop_limits if available[key] == 0
                                      and not (pending and key in {"tokens", "turns"})), None)
                    if exhausted:
                        state["stop_reason"] = exhausted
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
                    history = state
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
                        workspace_files=workspace.list_files()["files"],
                        search_ontology=search_ontology, search_rule=search_rule,
                    )
                    runtime_left = remaining()["runtime_seconds"]
                    context["remaining_budget"]["runtime_seconds"] = runtime_left
                    if research["mode"] != "legacy":
                        context["research_plan"] = research_brief(research, state["turns"])
                        validate_output(context["research_plan"], instruction)
                        researcher = context["research_plan"]["researcher"]
                    view = compact_model_design_context(context)
                    repair = repair_request(context["feedback"], history, factual_only=strict_rule)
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
                    if self.budget.reserve_finalization and not self.budget.search_only:
                        # A rough local-work estimate helps the LLM time its decision;
                        # it cannot reserve a specific experiment or consume the budget.
                        local_work, _ = finalization_reserve(state, parsed_recipe, remaining_seconds=runtime_left)
                        if local_work and qualified_search_candidates(state["candidates"], parsed_recipe):
                            signal["estimated_confirmation_refit_seconds"] = round(local_work, 3)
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
                        primary = referee._primary_metric(parsed_recipe)
                        qualified = qualified_search_candidates(state["candidates"], parsed_recipe)
                        summary["previous_candidates"] = [
                            {"bundle_id": row["bundle_id"], "family_id": row["family_id"],
                             "search": {"search_qualified": True,
                                        "metrics": {primary: row["search"]["metrics"][primary]}}}
                            for row in qualified[-6:]
                        ]
                        if strict_rule:
                            if repair:
                                summary["repair"] = repair
                            from harness.search_loop_evidence import search_loop_evidence

                            evidence = search_loop_evidence(context, baseline_names=_baseline_names(parsed_recipe),
                                                            worst_metric=referee._worst_metric(parsed_recipe))
                            validate_output(evidence, instruction)
                            summary["search_evidence"] = evidence
                        else:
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
                            response = send_attempt(self.transport, request)
                        except RuntimeError as error:
                            # The host can reject admission before making a billable call.
                            reason = {"token_budget_exhausted": "tokens", "runtime_exhausted": "runtime_seconds"}.get(
                                getattr(error, "budget_status", None))
                            if not reason:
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
                        if self.dot_dev:
                            state["unknown_usage_calls"] += 1
                        if strict_rule and response.status == "completed" and self.transport.live and None in (
                                response.input_tokens, response.output_tokens) and not self.dot_dev:
                            state.update(status="transport_failed", stop_reason="transport_usage_unknown")
                            record_search_evidence()
                            feedback(action, "rejected", "transport_usage_unknown",
                                     transport_status="completed", next_phase="STOPPED")
                            return self._result(state, output_dir)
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
                                state["stop_reason"] = reason
                                state["status"] = "transport_failed"
                                record_search_evidence()
                                feedback(action, "rejected", f"transport_{response.status}",
                                         transport_status=response.status, next_phase="STOPPED")
                                return self._result(state, output_dir)
                            feedback(action, "rejected", f"transport_{response.status}", transport_status=response.status)
                            if retry_budget["runtime_seconds"] == 0:
                                state["stop_reason"] = "runtime_seconds"
                                break
                            if retry_budget["tokens"] == 0:
                                state["stop_reason"] = "tokens"
                                break
                            wait = delay if runtime_left is None else min(delay, runtime_left)
                            if wait:
                                getattr(self.transport, "wait_before_retry", self.sleep)(wait)
                            if runtime_left is not None and wait >= runtime_left:
                                state.update(status="runtime_exhausted", stop_reason="runtime_seconds")
                                record_search_evidence()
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
                        if counter:
                            if _remaining(limit, state[counter]) == 0:
                                feedback(action, "denied", "action_budget_exhausted")
                                continue
                            state[counter] += 1
                        limit = {"screen_candidate": "screen_attempts", "submit_candidate": "candidates"}.get(action)
                        if limit and remaining()[limit] == 0:
                            feedback(action, "denied", "action_budget_exhausted")
                            continue
                        checkpoint("VALIDATE_CANDIDATE", "action_reserved")
                        try:
                            chosen_rule = raw.pop("recommended_rule_id", None) if strict_rule else None
                            if chosen_rule is not None:
                                if action != "deploy_rule":
                                    raise ValueError("recommended_rule_id is only for deploy_rule.")
                                validate_output({"recommended_rule_id": chosen_rule}, instruction)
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
                        if turn.research_note is not None:
                            state["research_note"] = turn.research_note
                        state.pop("last_batch", None)
                        action_budget = remaining()
                        runtime_left = action_budget["runtime_seconds"]
                        if runtime_left == 0:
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
                                bundle, attempt = saved_attempt(bundle_id)
                                item = {**candidate_memory(bundle), "source_code": bundle.source_code}
                                if strict_rule:
                                    item["evaluation_status"] = attempt["evaluation_status"]
                                    if failure := search_failure_facts(attempt.get("failure")):
                                        item["failure"] = failure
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
                                    for stale in (*state["candidates"], *state["screened_candidates"]):
                                        if stale["evaluation_status"] == "completed":
                                            stale["evaluation_status"] = "engine_changed"
                                    state["workspace_results"] = []
                                    state["inspected_candidates"] = []
                                    state.pop("reviewed_leader_id", None)
                                    checkpoint(state["phase"], "evaluation_engine_changed")
                                    workspace = open_workspace()
                                    search_rule = score_search_rule()
                            feedback(action, "approved", "import_approved",
                                     engine_generation=state.get("engine_generation", 0))
                        elif action in {"needs_enrichment", "deploy_rule", "stop_and_promote"}:
                            action_evidence = search_rule
                            if strict_rule and action == "deploy_rule":
                                choice = rule_selection.bind(search_rule, chosen_rule, turn.reason, parsed_recipe.task)
                                if choice is None:
                                    # A rejected choice is evidence for the next LLM turn, not a
                                    # recommendation, an automatic rule, or a new approval request.
                                    feedback(action, "denied",
                                             rule_selection.choice_denial(search_rule, chosen_rule, turn.reason,
                                                                          parsed_recipe.task))
                                    continue
                                action_evidence = {"eligible_rule": choice["recommended_rule_id"]}
                            decision = research_decision(turn, state["candidates"], parsed_recipe, action_evidence)
                            if decision.denial:
                                feedback(action, "denied", decision.denial)
                                continue
                            state.update(stop_reason=decision.action, stop_rationale=turn.reason)
                            record_search_evidence()
                            research["decision"] = {"action": decision.action, "source": "researcher"}
                            if decision.action == "needs_enrichment":
                                state["enrichment"] = {"missing_signals": turn.missing_signals, "reason": turn.reason}
                                state["status"] = "needs_enrichment"
                                checkpoint("STOPPED", "enrichment_requested")
                                return self._result(state, output_dir)
                            if decision.action == "deploy_rule":
                                if strict_rule:
                                    state["rule_choice"] = choice
                                recommend_rule()
                                return self._result(state, output_dir)
                            research["decision"]["bundle_id"] = decision.bundle_id
                            checkpoint("SELECT_FINAL", "researcher_selected_candidate")
                            break
                        elif action in {"submit_candidate", "screen_candidate"}:
                            if turn.experiment and "experiments" in turn.experiment:
                                state["pending_experiments"] = turn.model_dump(mode="json", exclude_none=True)
                                state["batch_researcher"] = researcher
                                state["last_batch"] = {"action": action, "results": []}
                                checkpoint("VALIDATE_CANDIDATE", "batch_received")
                            else:
                                evaluate_candidate(turn)
                    except MemoryError:
                        raise
                    except Exception as error:
                        code = str(error) if isinstance(error, _LibraryDenied) else _search_error(error)
                        feedback(action, "denied" if action == "request_library" else "rejected", code,
                                 charge_failure=True, **safe_error_fields(error))
                check_cancel = getattr(self.transport, "check_cancel", None)
                if check_cancel:
                    check_cancel()
                selection = research.get("decision", {})
                bundle_id = (selection.get("bundle_id") if selection.get("action") == "stop_and_promote"
                             and selection.get("source") == "researcher" else None)
                selected = next((row for row in qualified_search_candidates(state["candidates"], parsed_recipe)
                                 if row["bundle_id"] == bundle_id), None)
                state["selection_audit"] = {
                    "reason": "researcher_selected_eligible_candidate" if selected else "no_researcher_selection",
                    "primary_metric": referee._primary_metric(parsed_recipe),
                    "recommended_bundle_id": bundle_id,
                    "selected_bundle_id": bundle_id if selected else None,
                }
                time_up = remaining()["runtime_seconds"] == 0
                # Hard budgets or failed choices do not authorize a new trial, private
                # evaluation, or deployed rule. Preserve public Search evidence.
                if selected is None or time_up:
                    record_search_evidence()
                    if time_up or state.get("stop_reason") == "runtime_seconds":
                        state.update(status="runtime_exhausted", stop_reason="runtime_seconds")
                    elif state.get("stop_reason") == "tokens":
                        state["status"] = "token_budget_exhausted"
                    elif research["search_evidence"]["eligible_candidates"]:
                        state["status"] = "research_budget_exhausted"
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
                if strict_rule and (remaining()["tokens"] == 0):
                    state.update(status="token_budget_exhausted", stop_reason="tokens")
                    checkpoint("STOPPED")
                    return self._result(state, output_dir)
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
                "tokens_used": None if state.get("dev_only_unmetered") else sum(state["token_usage"].values()),
                **({"dev_only_unmetered": True, "provider_verified": False, "total_provider_tokens": None,
                    "provider_cost": None, "unknown_usage_calls": state["unknown_usage_calls"]}
                   if state.get("dev_only_unmetered") else {}),
                **({"token_budget_overrun": actual - limit} if limit is not None and actual > limit else {}),
                "confirmation_attempts": int(state["confirmation"] is not None),
                "extra_allowed_modules": state["extra_allowed_modules"], "output_dir": str(output_dir),
                **({"confirmation_failure": confirmation_failure} if confirmation_failure is not None else {}),
                **({"enrichment": state["enrichment"]} if "enrichment" in state else {}),
                **({"rule_choice": state["rule_choice"]} if "rule_choice" in state else {}),
                **({"rule_recommendation": state["rule_recommendation"]} if "rule_recommendation" in state else {})}
