"""Explicit, bounded controller for the operator-selected trusted DEV tool.

Uses the existing model-design broker role and application-owned evidence.
No user-authored Python execution, kitchen replacement or final evaluation.
The ordinary orchestration path is untouched; these measurements can never
be promoted as stock candidate bundles.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

from harness import _llm_json
from harness._artifact_io import ArtifactIntegrityError, read_artifact_bytes
from harness.broker import RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import send_attempt
from harness.contracts.common import canonical_sha256

from .. import referee
from ..declarative_dev import (MAX_DATA_BYTES, measure_declarative_baseline, measure_declarative_dev,
                              resolve_declarative_class_order, resolve_declarative_search_layout)
from ..design_package import execution_contract_to_referee_recipe
from . import context as design_context, schema as design_schema
from .journal import DesignJournal, atomic_json
from .research import research_state


EXECUTION_KIND = "trusted_declarative_dev"


@dataclass(frozen=True, repr=False)
class LiveSearchReport:
    """Private, transient handoff from an accepted prospective Search turn.

    Never serialized into the journal or a client response; no assessment,
    evaluator, or restart authority. Bind the live app measurements as well
    as the exact prompt and raw choice, not a mutable status on disk.
    """
    state_sha256: str
    context: RoleContext
    raw_response: str


def _engine_digest():
    directory = Path(__file__).parent
    files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
             for name in ("declarative_controller.py", "controller.py", "context.py", "schema.py")}
    return canonical_sha256({"referee": referee._engine_digest(), "orchestration": files})


def run_prospective_fixture_search(controller, package, compilation, development_path, output_dir, *,
                                   plan_receipt_sha256, host_authority_sha256, search_eda_dir=None,
                                   feature_transform_version=None):
    """Explicit fixture-capability relay only, never promote normal DEV or evaluate."""
    return _run_prospective_search(controller, package, compilation, development_path, output_dir,
        plan_receipt_sha256=plan_receipt_sha256, host_authority_sha256=host_authority_sha256,
        search_eda_dir=search_eda_dir, feature_transform_version=feature_transform_version)


def run_prospective_host_search(controller, package, compilation, development_path, output_dir, *,
                                plan_receipt_sha256, claim, search_eda_dir=None):
    """Actual source host claim, exact admitted development; no official access."""
    from harness.assessment_host import ClaimedAssessmentHost
    if type(claim) is not ClaimedAssessmentHost or claim.authority.final_capable is not True:
        raise ValueError("Require a consumed actual host assessment claim.")
    authority = claim.authority
    source = authority.receipt.source
    if any(v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases)):
        raise ValueError("Actual host route cannot relabel synthetic sources.")
    claim.verify_source()
    spec = controller.transport.run_spec()
    if (any(spec.get(k) != v for k,v in claim.research_settings().items())
            or hashlib.sha256(read_artifact_bytes(development_path, limit=MAX_DATA_BYTES)).hexdigest() != authority.development_sha256):
        raise ValueError("Exact host source, relay and development bindings required.")
    return _run_prospective_search(controller, package, compilation, development_path, output_dir,
        plan_receipt_sha256=plan_receipt_sha256, host_authority_sha256=claim.authority_sha256,
        search_eda_dir=search_eda_dir, feature_transform_version=getattr(authority, "feature_transform_version", None),
        app_binding={
            "fixture_only":False, "assessment_source_kind":"app_owned",
            "source_intake_receipt_sha256":authority.receipt.receipt_sha256,
            "approved_scope_sha256":authority.approved_scope_sha256})


def _run_prospective_search(controller, package, compilation, development_path, output_dir, *,
                            plan_receipt_sha256, host_authority_sha256, search_eda_dir=None, app_binding=None,
                            feature_transform_version=None):
    import re
    from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
    from harness.model_lab.declarative_assessment import _verified_compilation
    from harness.model_lab.design_package import ValidatedDesignPackage, build_execution_contract

    design_schema.assessment_search_schema_name(feature_transform_version)
    plan, contract, document, _, baseline = _verified_compilation(compilation, app_owned=app_binding is not None)
    transport, budget = controller.transport, controller.budget
    package = ValidatedDesignPackage.model_validate(package.model_dump(mode="json"))
    if (type(transport) is not DotAssessmentResearchTransport
            or transport.run_spec().get("feature_transform_version") != feature_transform_version
            or transport.run_spec().get("assessment_authority_sha256") != host_authority_sha256
            or any(type(v) is not str or not re.fullmatch(r"[a-f0-9]{64}", v) for v in (plan_receipt_sha256, host_authority_sha256))
            or build_execution_contract(package, contract.model_dump(mode="json")) != contract
            or not controller.llm_owned_research or budget.search_only is not True or budget.reserve_finalization
            or budget.allow_library_install or budget.max_tokens is not None
            or budget.max_turns is None or not 1 <= budget.max_turns <= 24
            or budget.max_runtime_seconds is None or not 0 < budget.max_runtime_seconds <= 1800):
        raise ValueError("Require an explicit prospective assessment Search capability, not a DEV upgrade.")
    prospective = {"assessment_authority": compilation.authority_sha256,
                   "assessment_host_authority": host_authority_sha256,
                   "assessment_plan": compilation.plan_sha256, "assessment_plan_receipt": plan_receipt_sha256,
                   "comparison_rule_id": baseline["rule_id"] if baseline else None, **(app_binding or {})}
    if feature_transform_version is not None:
        prospective["feature_transform_version"] = feature_transform_version
    return run_trusted_declarative(controller, package, contract, Path(development_path), Path(output_dir),
                                   search_eda_dir=search_eda_dir, _prospective_fixture=prospective)


def _search_role_capability(prospective_binding):
    """Describe the already-admitted Search phase consistently in every role field.

    This builds the request only. It does not admit a host, score, freeze, or
    confer any authorization. Both prospective modes intentionally share the
    same closed schema so the finish-evidence verifier reconstructs its wire.
    """
    if prospective_binding is None:
        return (design_context.trusted_declarative_dev_instruction(),
                canonical_json(design_schema.declarative_dev_schema()), "DeclarativeDevDesignTurn", None)
    phase = {"fixture_only": prospective_binding.get("fixture_only", True),
             "comparison_rule_id": prospective_binding["comparison_rule_id"],
             "finish_action": design_schema.ASSESSMENT_SEARCH_FINISH_ACTION, "official_evaluation": False}
    mode = "fixture" if phase["fixture_only"] else "app-owned"
    version = prospective_binding.get("feature_transform_version")
    return (design_context.trusted_declarative_dev_instruction(assessment_mode=mode, feature_transform_version=version),
            canonical_json(design_schema.declarative_assessment_search_schema(feature_transform_version=version)),
            design_schema.assessment_search_schema_name(version), phase)


def run_trusted_declarative(controller, package, contract, development_path, output_dir, *, search_eda_dir=None,
                            _prospective_fixture=None):
    """Called only by recognized DEV or explicit prospective assessment entrypoints."""
    transport, budget = controller.transport, controller.budget
    prospective = _prospective_fixture is not None
    version = _prospective_fixture.get("feature_transform_version") if prospective else None
    if prospective:
        from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
        if type(transport) is not DotAssessmentResearchTransport or transport.run_spec().get("feature_transform_version") != version:
            raise ValueError("Prospective Search requires an explicitly authorized research relay.")
    instruction, wire, schema_name, assessment_phase = _search_role_capability(_prospective_fixture)
    raw = read_artifact_bytes(development_path, limit=MAX_DATA_BYTES)
    document = execution_contract_to_referee_recipe(contract)
    recipe = referee.parse_recipe(document)
    development_sha = hashlib.sha256(raw).hexdigest()
    if development_sha in recipe.holdout_digests:
        raise ValueError("Identified Holdout cannot be used for declarative DEV.")
    engine = _engine_digest()
    binding = {"package": canonical_sha256(package.model_dump(mode="json")),
               "contract": canonical_sha256(contract.model_dump(mode="json")),
               "development": development_sha, "recipe": canonical_sha256(document),
               "engine": engine, "budget": canonical_sha256(budget.model_dump(mode="json")),
               "instruction": hashlib.sha256(instruction.encode()).hexdigest(),
               "schema": hashlib.sha256(wire.encode()).hexdigest(), "decision_policy": EXECUTION_KIND}
    if version:
        # Bind only ontology-declared feature types, never any fitted values.
        protected = {recipe.target_col, recipe.group_col, recipe.row_id_col, recipe.duplicate_unit_col, *recipe.auxiliary_target_cols}
        transform_column_types = {name: recipe.column_types[name] for name in recipe.feature_cols or ()
                                  if name in recipe.column_types and name not in protected}
        binding["transform_ontology"] = canonical_sha256(transform_column_types)
    if prospective:
        binding.update({k:v for k,v in _prospective_fixture.items() if k not in {"comparison_rule_id", "fixture_only"}},
                       decision_policy="trusted_declarative_assessment")
    from harness.service_ontology.search_eda import load_search_eda

    journal = DesignJournal(output_dir)
    with journal.exclusive():
        if any((output_dir / name).exists() for name in (
                "design_journal.jsonl", "orchestration_state.json", "recipe.json", "design_package.json",
                "ready_for_holdout.json", "confirmation")):
            raise ValueError("Declarative DEV requires a fresh design output.")
        ontology = load_search_eda(output_dir, package, contract, development_sha,
                                   search_eda_dir=search_eda_dir, prompts_dir=controller.prompts_dir)
        if ontology is not None:
            binding["search_eda"] = ontology.digest()
        profile = design_context.build_search_data_profile(raw, contract)
        class_resolution = None
        if recipe.task in {"binary", "multiclass"}:
            try:
                class_resolution = resolve_declarative_class_order(raw, recipe)
            except ValueError:
                # The role can hold when no compatible order is available;
                # never widen the registered split or invent missing labels.
                pass
            if class_resolution is not None:
                binding["class_resolution"] = canonical_sha256(class_resolution)
        try:
            layout = resolve_declarative_search_layout(raw, recipe)
        except ValueError:
            layout = None
        if layout is not None:
            if layout["class_resolution"] != class_resolution:
                raise ArtifactIntegrityError("Declarative Search class resolution changed.")
            binding["search_folds"] = layout["search_folds_sha256"]
        state = {
            "version": 1, "execution_kind": EXECUTION_KIND, "binding": binding,
            "budget": budget.model_dump(mode="json"), "phase": "VALIDATE_DESIGN", "status": "running",
            "turns": 0, "candidate_attempts": 0, "screen_attempts": 0, "failed_attempts": 0,
            "consecutive_failures": 0, "transport_failures": 0, "explore_turns": 0, "inspect_turns": 0,
            "library_requests": 0, "token_usage": {"input_tokens": 0, "output_tokens": 0, "estimated_tokens": 0},
            "candidates": [], "screened_candidates": [], "confirmation": None, "selected_bundle_id": None,
            "extra_allowed_modules": [], "feedback": [], "research": research_state(budget),
            "declarative_measurements": [], "dev_only_unmetered": True, "provider_verified": False,
            "unknown_usage_calls": 0, "total_provider_tokens": None, "provider_cost": None,
            "official_evaluation": False,
            **({"fixture_only": _prospective_fixture.get("fixture_only", True), "prospective_assessment_search": True} if prospective else {}),
            **({"class_resolution": class_resolution} if class_resolution is not None else {}),
            **({"transform_column_types": transform_column_types} if version else {}),
        }
        started = time.monotonic()
        check_cancel = getattr(transport, "check_cancel", None)
        measurements = state["declarative_measurements"]

        def check_engine():
            if _engine_digest() != engine:
                raise ArtifactIntegrityError("Declarative DEV engine changed during its locked run.")

        def elapsed():
            return time.monotonic() - started

        def remaining():
            def left(limit, used):
                return None if limit is None else max(0, limit - used)
            full = sum(item["action"] == "submit_candidate" for item in measurements)
            screen = sum(item["action"] in {"screen_candidate", "measure_baseline"} for item in measurements)
            return {"turns": left(budget.max_turns, state["turns"]), "tokens": None,
                    "runtime_seconds": left(budget.max_runtime_seconds, elapsed()),
                    "candidates": left(budget.max_candidates, full),
                    "screen_attempts": left(budget.max_screen_attempts, screen),
                    "failed_attempts": left(budget.max_failed_attempts, state["failed_attempts"]),
                    "consecutive_failures": left(budget.max_consecutive_failures, state["consecutive_failures"])}

        def checkpoint(phase, event):
            state["phase"] = phase
            state["elapsed_seconds"] = elapsed()
            state["checkpoint_at"] = time.time()
            state["research"]["search_evidence"] = {
                "primary_metric": referee._primary_metric(recipe),
                "measured_candidates": sum(x["evaluation_status"] == "completed" and x["action"] != "measure_baseline"
                                           for x in measurements),
                "measured_baselines": sum(x["evaluation_status"] == "completed" and x["action"] == "measure_baseline"
                                          for x in measurements),
                "eligible_candidates": 0, "execution_kind": EXECUTION_KIND,
            }
            journal.record(state, event)

        def feedback(action, status, code, *, experiment_id=None, charge=False):
            value = {"action": action, "status": status, "code": code}
            if experiment_id:
                value["experiment_id"] = experiment_id
            validate_output(value, instruction)
            state["feedback"].append(value)
            if charge:
                state["failed_attempts"] += 1
                state["consecutive_failures"] += 1
            elif status == "completed":
                state["consecutive_failures"] = 0
            checkpoint("RETURN_FEEDBACK", code)

        def result():
            return {**controller._result(state, output_dir), "execution_kind": EXECUTION_KIND,
                    "official_evaluation": False, "declarative_measurements": measurements}

        checkpoint("VALIDATE_DESIGN", "declarative_dev_validated")
        atomic_json(output_dir / "design_package.json", package.model_dump(mode="json"))
        atomic_json(output_dir / "recipe.json", document)
        try:
            while True:
                if check_cancel:
                    check_cancel()
                check_engine()
                available = remaining()
                exhausted = next((key for key in ("runtime_seconds", "turns", "failed_attempts", "consecutive_failures")
                                  if available[key] == 0), None)
                if exhausted:
                    state.update(status="runtime_exhausted" if exhausted == "runtime_seconds"
                                 else "research_budget_exhausted", stop_reason=exhausted)
                    checkpoint("STOPPED", exhausted)
                    return result()
                # Build the exact app-authored role request with only admitted
                # aggregate observations and previous trusted DEV measurements.
                view = design_context.build_declarative_dev_context(
                    package, contract, declarative_measurements=measurements, remaining_budget=available,
                    feedback=state["feedback"], search_data_profile=profile, search_ontology=ontology,
                    system_instruction=instruction, class_resolution=class_resolution,
                    class_resolution_failed=recipe.task in {"binary", "multiclass"} and class_resolution is None,
                    search_layout_failed=layout is None, feature_transform_version=version,
                )
                if assessment_phase is not None:
                    view["prospective_assessment"] = assessment_phase
                validate_output(view, instruction)
                request = RoleContext(messages=(("system", instruction), ("user", canonical_json(view))),
                                      role="model_design", schema_name=schema_name,
                                      schema_json=wire, timeout_seconds=available["runtime_seconds"])
                state["turns"] += 1
                checkpoint("WAIT_FOR_DESIGN", "declarative_turn_reserved")
                if prospective:
                    from harness.broker.dot_assessment_transport import send_assessment_research_attempt
                    response = send_assessment_research_attempt(transport, request,
                        assessment_authority_sha256=_prospective_fixture["assessment_host_authority"])
                else:
                    response = send_attempt(transport, request)
                state["unknown_usage_calls"] += 1
                state["transport_status"] = response.status
                if response.status != "completed":
                    state["transport_failures"] += 1
                    state.update(status="transport_failed", stop_reason="transport_failed")
                    checkpoint("STOPPED", "transport_failed")
                    return result()
                try:
                    if len(response.output.encode("utf8")) > 1024 * 1024:
                        raise ValueError("Oversized response.")
                    decoded = _llm_json.loads(response.output)
                    validate_output(decoded, instruction)
                    decoder = design_schema.decode_declarative_assessment_search_turn if prospective else design_schema.decode_declarative_dev_turn
                    kwargs = {"feature_transform_version": version, "column_types": transform_column_types} if version else {}
                    turn = decoder(decoded, execution_contract_id=contract.contract_id, **kwargs)
                except Exception:
                    feedback("invalid", "rejected", "invalid_declarative_turn", charge=True)
                    continue
                action = turn["action"]
                if prospective and action == "finish_search_for_assessment":
                    finished = [m for m in measurements if m["evaluation_status"] == "completed"]
                    comparison = _prospective_fixture["comparison_rule_id"]
                    if (not any(m["action"] != "measure_baseline" for m in finished)
                            or (comparison is not None and not any(m["action"] == "measure_baseline"
                                and m["experiment"] == {"rule_id": comparison} for m in finished))):
                        feedback(action, "rejected", "declarative_report_no_measurement", charge=True)
                        continue
                    state["research"]["decision"] = {"action": action, "source": "researcher"}
                    state["search_finish_receipt"] = {"schema_version": "prospective-search-finish.v1",
                        "request_context_sha256": canonical_sha256({"messages": request.messages, "schema": request.schema_json}),
                        "raw_response_sha256": hashlib.sha256(response.output.encode()).hexdigest(),
                        "official_access_authorized": False, "provider_verified": False}
                    state.update(status="search_completed_for_assessment", stop_reason=action, stop_rationale=turn["reason"])
                    checkpoint("DONE", "researcher_finished_prospective_search")
                    return result()
                if action == "report_dev_results":
                    completed = {m["experiment_id"] for m in measurements if m["evaluation_status"] == "completed"}
                    completed_models = {m["experiment_id"] for m in measurements if m["evaluation_status"] == "completed"
                                        and m["action"] != "measure_baseline"}
                    chosen = turn.get("recommended_bundle_id")
                    if not completed:
                        feedback(action, "rejected", "declarative_report_no_measurement", charge=True)
                        continue
                    if chosen is not None and chosen not in completed_models:
                        feedback(action, "rejected", "declarative_report_unknown_experiment", charge=True)
                        continue
                    decision = {"action": action, "source": "researcher"}
                    if chosen:
                        decision["experiment_id"] = chosen
                    state["research"]["decision"] = decision
                    state.update(status="search_only", stop_reason=action, stop_rationale=turn["reason"])
                    checkpoint("DONE", "researcher_reported_dev_results")
                    out = result()
                    if prospective:
                        out["_live_report_stop"] = LiveSearchReport(canonical_sha256(state), request, response.output)
                    return out
                if action == "needs_enrichment":
                    state["enrichment"] = {"missing_signals": turn["missing_signals"], "reason": turn["reason"]}
                    state["research"]["decision"] = {"action": action, "source": "researcher"}
                    state.update(status="needs_enrichment", stop_reason=action, stop_rationale=turn["reason"])
                    checkpoint("STOPPED", "researcher_requested_enrichment")
                    return result()
                if action not in {"screen_candidate", "submit_candidate", "measure_baseline"}:
                    feedback("invalid", "rejected", "invalid_declarative_turn", charge=True)
                    continue
                # A completed tool call is not a stock bundle, and neither
                # action may promote a model. Both measure all registered Search folds.
                experiment = turn["experiment"]
                if layout is None:
                    feedback(action, "rejected", "declarative_search_layout_unavailable", charge=True)
                    continue
                is_baseline = action == "measure_baseline"
                screen = action in {"screen_candidate", "measure_baseline"}
                entry_binding = {"development_sha256": development_sha,
                                 "contract_sha256": binding["contract"], "recipe_sha256": binding["recipe"],
                                 "engine_sha256": engine, "spec_sha256": canonical_sha256(experiment),
                                 "search_folds_sha256": binding["search_folds"],
                                 **({"class_resolution_sha256": binding["class_resolution"]}
                                    if class_resolution is not None else {})}
                experiment_id = "decl-" + canonical_sha256(entry_binding)[:24]
                if any(item["experiment_id"] == experiment_id for item in measurements):
                    feedback(action, "skipped", "declarative_experiment_already_reserved",
                             experiment_id=experiment_id)
                    continue
                if remaining()["screen_attempts" if screen else "candidates"] == 0:
                    feedback(action, "denied", "declarative_experiment_budget_exhausted", charge=True)
                    continue
                if check_cancel:
                    check_cancel()
                if remaining()["runtime_seconds"] == 0:
                    state.update(status="runtime_exhausted", stop_reason="runtime_seconds")
                    checkpoint("STOPPED", "runtime_seconds")
                    return result()
                check_engine()
                entry = {"experiment_id": experiment_id, "action": action, "experiment": experiment,
                         "evaluation_status": "reserved", "binding": entry_binding}
                validate_output(entry, instruction)
                measurements.append(entry)
                checkpoint("SEARCH_EVALUATE", "declarative_experiment_reserved")
                try:
                    # Only the validated, exact experiment is relayed to the
                    # app's trusted literal API. Nothing is compiled or loaded.
                    tool = measure_declarative_baseline if is_baseline else measure_declarative_dev
                    measurement = tool(canonical_json({
                        "action": action, "experiment": experiment,
                    }).encode(), raw, recipe, **({"feature_transform_version": version} if version and not is_baseline else {}))
                    check_engine()
                    if (measurement.get("official_evaluation") is not False
                            or measurement.get("execution_kind") != EXECUTION_KIND
                            or measurement.get("status") != "DEV_SEARCH_MEASURED"
                            or (version is not None and not is_baseline and
                                (measurement.get("feature_transform_version") != version
                                 or measurement.get("preprocessing_sha256") != canonical_sha256(experiment["preprocessing"])))
                            or (is_baseline and (measurement.get("measurement_kind") != "baseline"
                                                or measurement.get("rule_id") != experiment["rule_id"]))
                            or (not is_baseline and (measurement.get("measurement_kind") == "baseline"
                                                    or measurement.get("estimator_id") != experiment["estimator_id"]))
                            or measurement.get("metric_id") != referee._primary_metric(recipe)
                            or measurement.get("search_folds_sha256") != binding["search_folds"]
                            or measurement.get("class_resolution_sha256") != binding.get("class_resolution")
                            or (class_resolution is not None
                                and measurement.get("class_count") != len(class_resolution["classes"]))):
                        raise ArtifactIntegrityError("Unexpected declarative measurement receipt.")
                    validate_output(measurement, instruction)
                    entry.update(evaluation_status="completed", measurement=measurement,
                                 measurement_sha256=canonical_sha256(measurement))
                    state["screen_attempts" if screen else "candidate_attempts"] += 1
                except ArtifactIntegrityError:
                    raise
                except Exception:
                    entry.update(evaluation_status="failed", error_code="declarative_experiment_rejected")
                    feedback(action, "rejected", "declarative_experiment_rejected",
                             experiment_id=experiment_id, charge=True)
                else:
                    feedback(action, "completed", "declarative_measurement_available", experiment_id=experiment_id)
        except BaseException:
            # A crash/cancellation leaves the write-ahead reservation spent.
            # Dot DEV requires a new project; never resume this journal.
            checkpoint(state["phase"], "declarative_dev_interrupted")
            raise
