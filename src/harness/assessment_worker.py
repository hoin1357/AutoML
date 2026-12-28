"""App-owned prospective assessment intake, planning and Search worker.

Consumes only the already claimed development CSV and sealed publisher
metadata. The ordinary Studio consultation/ontology harness and concrete
bounded assessment mailbox are reused. The next evaluator stage is separate:
no final source, evaluator key, arbitrary candidate code, held score or
production authorization enters this worker. Actual and synthetic host
identities use distinct capabilities; old DEV is never promoted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import Field

from ._artifact_io import json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes
from ._llm_json import loads
from ._pipeline_intake import IntakeConclusion, _blocking_conditions, attach_modeling_tables, run_intake
from ._pipeline_partition import ReservedDataset
from .assessment_host import ClaimedAssessmentHost
from .broker.context import RoleContext
from .broker.codex_transport import _prompt_message
from .broker.dot_assessment_transport import DotAssessmentResearchTransport, send_assessment_research_attempt
from .broker.injection_guard import validate_output
from .broker.release import canonical_json
from .broker.transport import observe_attempts, wire_schema_json
from .contracts.common import Contract, canonical_sha256
from .model_lab import referee
from .model_lab.declarative_dev import _SUPPORTED_METRICS, _search_layout, pre_design_capabilities
from .model_lab.declarative_limits import MAX_DATA_BYTES, validate_csv_bounds
from .model_lab.declarative_final_plan import (
    FinalPlanningAuthority, FinalPlanCompilation, FinalSplitPlanProposal, _FINAL_INSTRUCTION,
    compile_final_split_plan, decode_final_split_plan, final_split_plan_schema,
)
from .model_lab.declarative_finish_evidence import verify_prospective_search_finish
from .model_lab.design_package import ValidatedDesignPackage, build_design_package, save_design_package
from .model_lab.orchestration import DesignBudget, IterativeDesignController
from .model_lab.orchestration.declarative_controller import run_prospective_fixture_search, run_prospective_host_search
from .model_lab.orchestration.schema import declarative_assessment_search_schema
from .model_lab.split_designer import _consultation_summary, _decision_terms
from .paths import project_root


@dataclass(frozen=True, repr=False)
class AssessmentSearchResult:
    """Host-private outcome. A completed Search is not an evaluation grant."""

    status: str
    handoff: dict | None = None
    limitations: tuple[str, ...] = ()
    package: ValidatedDesignPackage | None = None
    compilation: FinalPlanCompilation | None = None
    plan_receipt_sha256: str | None = None
    development_csv: bytes | None = None
    search_state: dict | None = None
    search_state_sha256: str | None = None
    finish_evidence: dict | None = None
    assessment_host_authority_sha256: str | None = None

    def ready_for_freeze_choice(self):
        return (self.status == "search_completed_for_assessment" and self.compilation is not None
                and self.search_state is not None and self.finish_evidence is not None)


def _write_once(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def _checked_session(project, claim, session):
    from .studio import assessment_scope_sha256

    if type(claim) is not ClaimedAssessmentHost:
        raise ValueError("Prospective worker needs a private consumed host launch.")
    a = claim.authority
    transport = getattr(session, "transport", None)
    source = a.receipt.source
    flags = [x.startswith("synthetic:") for x in (source.family, source.edition, *source.aliases)]
    fixture_only = all(flags)
    if (a.final_capable is not True or (any(flags) and not fixture_only)
            or project.name != a.project_id or type(transport) is not DotAssessmentResearchTransport
            or getattr(session, "consultation_prefix", None) is not None
            or not all(callable(getattr(session, x, None)) for x in ("answer", "remaining", "check_cancel", "publish", "send"))):
        raise ValueError("Require an explicitly enabled fresh prospective host worker.")
    spec = transport.run_spec()
    host = claim.research_settings()
    if (spec.get("provider") != "dot-assessment-research-mailbox" or spec.get("research_only") is not True
            or spec.get("official_action_authorized") is not False
            or any(spec.get(key) != value for key, value in host.items())):
        raise ValueError("Assessment relay differs from exact bounded host authority.")
    meta = read_artifact_bytes(project / "meta.json", limit=2_000_000)
    meta = loads(meta)
    if (meta.get("id") != a.project_id or meta.get("assessment_mode") is not True
            or assessment_scope_sha256(meta["message"], meta["research_mode"]) != a.approved_scope_sha256
            or getattr(session, "first_message", None) != meta["message"]):
        raise ValueError("Initial app goal and mode differ from the claimed host scope.")
    claim.intake_ledger.verify_receipt(a.receipt)
    return transport, meta, fixture_only


def _reserve_development_admission(raw, output, claim):
    """Full unchanged TRAIN snapshot only; no split mode chosen before planning."""
    a = claim.authority
    receipt = a.receipt
    receipt_sha = claim.intake_ledger.verify_receipt(receipt)
    digest = sha256(raw)
    if (digest != a.development_sha256 or digest != a.upload_sha256
            or receipt_sha != receipt.receipt_sha256
            or digest in {receipt.raw_sha256, receipt.normalized_sha256, *a.holdout_alias_digests}):
        raise ValueError("Exact admitted development snapshot and separate registered source required.")
    # Count CSV records incrementally (quoted line breaks are not new rows).
    # Do not allocate a matrix of Python strings just to count observations.
    row_count = validate_csv_bounds(raw, skip_blank_rows=True)
    split_dir = output / "05_splits"
    split_dir.mkdir(mode=0o700, exist_ok=False)
    path = split_dir / "development.csv"
    with path.open("xb") as stream:
        stream.write(raw)
    metadata = {"schema_version":"prospective-development-admission.v1",
        "strategy":None, "split_mode":None, "descriptor_admission_only":True,
        "registered_development_folds":False, "supplied_holdout":True,
        "time_column":None,"target_on_column":None,"origin_column":None,
        "target_maturity_days":None,"group_column":None,"holdout_start":None,
        "development_rows":row_count,"holdout_rows":None,"crossing_rows_excluded":0,
        "development_sha256":digest,"holdout_sha256":receipt.normalized_sha256,
        "external_holdout_deferred":True,"external_holdout_descriptor_only":True,
        "source_intake_receipt_sha256":receipt_sha}
    return ReservedDataset(path, None, receipt.normalized_sha256, None, None, metadata)


def _binding_for_target(package, primary, frame):
    terms = _decision_terms(package)
    outcome = terms.get("outcome_columns") or []
    if (len(outcome) != 1 or outcome[0].get("table_id") != primary
            or outcome[0].get("column") not in frame.columns
            or package.outcome_columns != [outcome[0]["column"]]):
        raise ValueError("One accepted physical outcome is required by the current static numeric tool.")
    target = outcome[0]["column"]
    if (primary, target) not in package.outcome_bindings[target]:
        raise ValueError("Accepted outcome lineage does not match the primary CSV.")
    # A final-planning role chooses whether to use any signed grain key as
    # grouping/identity. The app exposes counts and allowed identities only.
    grains = []
    for ref in terms.get("grain_columns") or ():
        name = ref.get("column")
        if (ref.get("table_id") == primary and name in frame.columns and name != target
                and name not in package.approved_inputs):
            column = frame[name]
            count = column.nunique(dropna=True)
            grains.append({"column": name, "distinct_count": int(count),
                           "missing_rows": int(column.isna().sum()), "unique": bool(column.is_unique)})
    return target, grains


def _worker_plan_context(package, primary, frame, authority, host):
    """App-authored wire. Role explicitly chooses task and structural keys."""
    terms = _decision_terms(package)
    target, grains = _binding_for_target(package, primary, frame)
    ids = [entry["column"] for entry in grains]
    # The accepted semantic outcome kind is authoritative. Only the split role
    # chooses the exact task; ambiguous numeric codes are never inferred.
    tasks = {"quantity": ("regression",), "category": ("binary", "multiclass")}.get(
        terms.get("prediction_kind"), tuple(_SUPPORTED_METRICS))
    schema = final_split_plan_schema()
    schema["properties"].update(task={"type": "string", "enum": list(tasks)},
                                target_col={"type": "string", "enum": [target]},
                                group_col={"type": ["string", "null"], "enum": [*ids, None]},
                                row_id_col={"type": ["string", "null"], "enum": [*ids, None]})
    schema["required"] = list(schema["properties"])
    instruction = _FINAL_INSTRUCTION + (
        "\nThis app worker also requires explicit task, exact agreed target_col, and nullable group_col/row_id_col "
        "chosen from the signed physical grain keys. The accepted prediction_kind and metric agreement are immutable. "
        "The app does not infer binary versus multiclass from column names or choose the task for you. "
        "Only static numeric predictors and the declared metrics are supported. "
        "For group folds specify the repeated grain key; only unique, nonmissing row IDs are valid. "
        "All approved predictors are available to model-design later, not these identity keys. "
        "The host delegated the research criterion and final-fit decision; this is not a customer numerical threshold. "
        "Preserve any explicit metric/comparison rule; if the current capabilities cannot satisfy it, do not substitute. "
        "No new data collection or evaluation occurs in this role.")
    payload = {"schema_version": "prospective-worker-final-plan.v1",
               "consultation": _consultation_summary(package, terms),
               "accepted_prediction_kind": terms.get("prediction_kind"),
               "accepted_metric": terms.get("objective_spec"),
               "accepted_rule_policy": terms.get("rule_policy"),
               "preserve_class_ratio": terms.get("preserve_class_ratio"),
               "fixed_target_col": target, "approved_predictors": list(package.approved_inputs),
               "aggregate_structure": {"total_rows": len(frame), "grain_keys": grains},
               "task_options": {task: sorted(_SUPPORTED_METRICS[task]) for task in tasks},
               "capabilities": {**pre_design_capabilities(), "fixture_only": authority.app_evaluator_capability is None,
                   "fixture_evaluator_capability": authority.fixture_evaluator_capability,
                   "app_evaluator_capability": authority.app_evaluator_capability,
                   "current_judge_criterion_modes": ["absolute", "named_baseline_gain"],
                   "current_judge_final_fit_scopes": ["development_excluding_confirmation"],
                   "official_evaluation_authorized": False, "evaluation_body_open": False},
               "research_delegation": {"criterion_delegated": authority.allow_research_criterion,
                                       "final_fit_scope_delegated": authority.allow_fit_scope_choice}}
    validate_output(payload, instruction)
    return RoleContext((("system", instruction), ("user", canonical_json(payload))),
                       "split_designer", "FinalSplitPlanProposal", canonical_json(schema)), grains, target, tasks


def _decode_worker_plan(raw, *, package, primary, grains, target, tasks, partition, authority):
    doc = loads(raw)
    fields = {"task", "target_col", "group_col", "row_id_col"}
    if type(doc) is not dict or not fields <= doc.keys():
        raise ValueError("Require explicit task, target and structural key choices.")
    task, selected_target, group, row_id = (doc[k] for k in ("task", "target_col", "group_col", "row_id_col"))
    plan = decode_final_split_plan({key: value for key, value in doc.items() if key not in fields})
    terms = _decision_terms(package)
    options = {item["column"]: item for item in grains}
    if (task not in tasks or selected_target != target
            or any(key is not None and (type(key) is not str or key not in options
                                       or options[key]["missing_rows"]) for key in (group, row_id))
            or (row_id is not None and not options[row_id]["unique"])
            or (group is not None and (plan.split_mode != "group_kfold" or options[group]["unique"]))
            or (plan.split_mode == "group_kfold" and group is None)
            or (group is not None and group == row_id)):
        raise ValueError("Worker final plan differs from accepted target, task or grain identities.")
    # Full original approved development is registered before any fold or
    # feature trial. Holdout is identity metadata, never a research-side path.
    config = {"task": task, "target_col": target, "target_source": {"table_id": primary, "column": target},
              "feature_cols": list(package.approved_inputs), "group_col": group, "row_id_col": row_id,
              "holdout_sha256": partition.holdout_sha256, "release_error_examples": False,
              "release_regression_holdout_rows": False}
    # Confirmed user-selected metric is a lock, not a default. No metric is
    # guessed if none was agreed; the explicit assessment criterion supplies it.
    if terms.get("objective_spec") is not None:
        config["objective_spec"] = terms["objective_spec"]
    compilation = compile_final_split_plan(plan, package, config, authority)
    return compilation, doc


def _relay_evidence(transport, context, raw_output):
    """Authenticate an exact recorded app request/answer, never provider identity."""
    spec = transport.run_spec()
    prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
    wire = wire_schema_json(context, prompt)
    expected = {"role": context.role, "schema_name": context.schema_name,
                "requested_model": spec["model"], "requested_effort": spec["reasoning_effort"],
                "messages": [list(item) for item in context.messages], "schema_json": wire,
                "agent_message": prompt + "\n\n<output_schema>\n" + wire + "\n</output_schema>",
                "relay_scope": "assessment_research_only",
                "assessment_authority_sha256": spec["assessment_authority_sha256"]}
    matches = []
    for path in transport._mailbox.glob("*/request.json"):
        raw_request = read_artifact_bytes(path, limit=2_000_000)
        request = loads(raw_request)
        if type(request) is not dict or any(request.get(key) != value for key, value in expected.items()):
            continue
        body = {key: value for key, value in request.items() if key != "request_sha256"}
        request_hash = request.get("request_sha256")
        if set(body) != {*expected, "request_id"} or request_hash != sha256(json_bytes(body)):
            raise ValueError("Assessment request receipt differs from exact app wire.")
        response = read_artifact_bytes(path.parent / "response.json", limit=6*spec["max_response_bytes"] + 4096)
        diagnostic = read_artifact_bytes(path.parent / "diagnostic.json", limit=16384)
        reply, observed = loads(response), loads(diagnostic)
        if (reply != {"request_id":body["request_id"], "request_sha256":request_hash, "raw_response":raw_output}
                or observed.get("request_sha256") != request_hash
                or observed.get("response_sha256") != sha256(raw_output.encode())
                or observed.get("assessment_authority_sha256") != spec["assessment_authority_sha256"]
                or observed.get("relay_scope") != "assessment_research_only"
                or observed.get("relay_status") != "raw_response_received"
                or observed.get("schema_status") != "schema_valid"
                or observed.get("research_response_eligible") is not True
                or any(observed.get(k) is not False for k in ("provider_verified", "source_access_authorized",
                    "official_action_authorized", "provider_authenticated_authority", "research_action_authorized"))
                or any(observed.get(k) is not None for k in ("input_tokens","output_tokens","actual_model","cost","provider_request_id"))):
            raise ValueError("Assessment role relay evidence differs from the recorded choice.")
        matches.append((raw_request, response, diagnostic))
    if len(matches) != 1:
        raise ValueError("Require one exact settled prospective role request.")
    return matches[0]


def _search_finish_evidence(transport, state):
    spec = transport.run_spec()
    matches = []
    for path in transport._mailbox.glob("*/request.json"):
        req = read_artifact_bytes(path, limit=2_000_000)
        request = loads(req)
        if request.get("schema_name") != "DeclarativeAssessmentSearchTurn":
            continue
        pin = state["search_finish_receipt"]
        messages = tuple(tuple(m) for m in request["messages"])
        if canonical_sha256({"messages":messages, "schema":canonical_json(declarative_assessment_search_schema())}) != pin["request_context_sha256"]:
            continue
        # An earlier rejected finish choice is not the final state receipt.
        reply = read_artifact_bytes(path.parent / "response.json", limit=6*spec["max_response_bytes"] + 4096)
        output = loads(reply)["raw_response"]
        if sha256(output.encode()) != pin["raw_response_sha256"]:
            continue
        diag = read_artifact_bytes(path.parent / "diagnostic.json", limit=16384)
        evidence = {"finish_request_json": req, "finish_response_json": reply, "finish_diagnostic_json": diag,
                    "expected_host_authority_sha256": spec["assessment_authority_sha256"],
                    "expected_model":spec["model"], "expected_effort":spec["reasoning_effort"]}
        digest = verify_prospective_search_finish(state=state, request_json=req, response_json=reply,
                diagnostic_json=diag, expected_host_authority_sha256=spec["assessment_authority_sha256"],
                expected_model=spec["model"], expected_effort=spec["reasoning_effort"])
        matches.append((evidence, digest))
    if len(matches) != 1:
        raise ValueError("Require the exact prospective Search completion relay.")
    return matches[0]


def run_assessment_intake_and_search(project, claim, session, *, root=None):
    """Actual Studio host-callable prospective consultation → ontology → plan → Search.

    Human consultation input/acceptance is provided by Studio's generation-bound
    answer method. App models are called only through the concrete relay and
    its existing role schemas. The returned private result does not run a judge.
    """
    project = Path(project)
    root = Path(root) if root is not None else project_root()
    transport, meta, fixture_only = _checked_session(project, claim, session)
    auth = claim.authority
    raw = read_artifact_bytes(project / "input.csv", limit=MAX_DATA_BYTES)
    if sha256(raw) != auth.development_sha256 or sha256(raw) != auth.upload_sha256:
        raise ValueError("Claimed staged development bytes differ from the current project.")
    output = project / "run"
    output.mkdir(mode=0o700, exist_ok=False)
    stages, attempts = {}, []

    def progress(stage, status, **facts):
        stages[stage] = {"status": status, **facts}
        write_atomic_bytes(output / "assessment_progress.json", json_bytes({
            "fixture_only": fixture_only, "official_evaluation": False, "provider_verified": False,
            "status": status, "stage": stage, "stages": stages, "llm_calls": len(attempts),
            "known_provider_tokens": 0, "total_provider_tokens": None, "provider_cost": None,
            "usage_accounting":"unknown"}))
        session.publish(assessment_status=status, assessment_stage=stage,
                        total_provider_tokens=None, provider_cost=None, usage_missing=True)

    def attempt(context, result, elapsed, sizes):
        # This observer counts app dispatches and preserves unknown usage; no
        # estimates are promoted to provider receipts. The mailbox bounds calls.
        attempts.append({"role":context.role, "schema_name":context.schema_name,
                         "transport_status": getattr(result, "status", None),
                         "provider_verified": False, "input_tokens":None,"output_tokens":None,
                         "seconds": elapsed})
        write_atomic_bytes(output / "assessment_attempts.json", json_bytes(attempts))
        if callable(getattr(session, "sync_usage", None)):
            session.sync_usage()
        else:
            session.publish(llm_calls=len(attempts), total_provider_tokens=None,
                            provider_cost=None, usage_missing=True, unknown_usage_calls=len(attempts))

    def stopped(status, stage, limitations=(), **fields):
        progress(stage, status)
        return AssessmentSearchResult(status=status, limitations=tuple(limitations),
            assessment_host_authority_sha256=claim.authority_sha256, **fields)

    with observe_attempts(attempt):
        session.check_cancel()
        progress("reserve_development", "running")
        # Full admitted TRAIN snapshot, before any development split is chosen.
        part = _reserve_development_admission(raw, output, claim)
        if part.holdout_path is not None or read_artifact_bytes(part.development_path, limit=MAX_DATA_BYTES) != raw:
            raise ValueError("Prospective descriptor reservation cannot transform or reveal source bytes.")
        _write_once(output / "05_splits" / "data_partition.json", part.metadata)
        progress("reserve_development", "completed")

        session.check_cancel()
        progress("consultation_ontology", "running")
        primary = "input"
        intake = run_intake(source_paths={primary:part.development_path}, primary_table=primary, output_dir=output,
            root=root, service_client=session, customer_client=session.answer,
            offline=True, ontology_options={"public_research":False}, reserved_source_paths=(project/"input.csv",),
            has_decision_clock=False, max_consultation_turns=min(32, auth.max_calls), intake_max_attempts=2)
        if isinstance(intake, IntakeConclusion):
            return stopped(intake.status, "consultation_ontology", intake.unresolved, handoff=intake.handoff)
        handoff = intake.agreement["handoff"]
        blockers = _blocking_conditions(intake.ontology, handoff["decision_terms"])
        if blockers:
            return stopped("blocked_needs_data", "consultation_ontology", blockers, handoff=handoff)
        package = build_design_package(ontology=intake.ontology, design_agreement=intake.agreement,
                                       include_verified_public=False)
        package_dir = output / "04_package"
        package_dir.mkdir()
        save_design_package(package, package_dir / "design_package.json", exclusive=True)
        part = attach_modeling_tables(intake, part, output_dir=output, outcome_bindings=package.outcome_bindings,
                                      approved_inputs=package.approved_inputs)
        if part.holdout_path is not None or read_artifact_bytes(part.development_path, limit=MAX_DATA_BYTES) != raw:
            raise ValueError("Worker may not silently transform the admitted development or materialize Holdout.")
        progress("consultation_ontology", "completed")

        session.check_cancel()
        progress("final_split_plan", "running")
        # Host delegated research methodology (standing request) only after the
        # actual accepted consultation scope. Never label this as user-selected
        # numerical threshold, metric or model. Explicit criteria in the accepted
        # agreement remain immutable in compilation.
        authority = FinalPlanningAuthority(agreement_sha256=package.agreement_sha256,
            allow_research_criterion=True, allow_fit_scope_choice=True, confirmed_criterion=None,
            confirmed_fit_scope=None,
            fixture_evaluator_capability="synthetic_named_baseline_v1" if fixture_only else None,
            app_evaluator_capability=None if fixture_only else "app_owned_named_baseline_v1")
        delegation = {"schema_version":"host-research-delegation.v1",
            "host_authority_sha256":claim.authority_sha256, "agreement_sha256":package.agreement_sha256,
            "authority":authority.model_dump(mode="json"), "authority_sha256":canonical_sha256(authority.model_dump(mode="json")),
            "delegates_research_method_and_criterion":True, "customer_personally_chose_threshold":False,
            "official_access_authorized":False}
        _write_once(output/"05_splits"/"research_delegation.json", delegation)
        # Reading the admitted development side for structural counts only.
        frame = pd.read_csv(io.BytesIO(raw))
        development_rows = len(frame)
        try:
            context, grains, target, tasks = _worker_plan_context(package, primary, frame, authority, claim.authority_sha256)
            del frame
        except (ValueError, KeyError, TypeError):
            return stopped("evaluation_criteria_unresolved", "final_split_plan", ("unsupported_accepted_scope",),
                           handoff=handoff, package=package)
        if transport.remaining_calls <= 2 or transport.remaining_seconds <= 0:
            return stopped("research_budget_exhausted", "final_split_plan", handoff=handoff, package=package)
        response = send_assessment_research_attempt(transport, context, assessment_authority_sha256=claim.authority_sha256)
        if response.status != "completed":
            return stopped("transport_failed", "final_split_plan", (response.status,), handoff=handoff, package=package)
        request_raw, reply_raw, diagnostic_raw = _relay_evidence(transport, context, response.output)
        # Role output is recorded even when the current tool cannot compile it.
        try:
            compilation, exact_plan = _decode_worker_plan(response.output, package=package, primary=primary,
                grains=grains, target=target, tasks=tasks, partition=part, authority=authority)
            validate_output(exact_plan, context.messages[0][1])
        except (ValueError, TypeError, KeyError):
            return stopped("evaluation_criteria_unresolved", "final_split_plan", ("invalid_or_unsupported_llm_plan",),
                           handoff=handoff, package=package)
        receipt = {"schema_version":"prospective-worker-final-plan-receipt.v1",
            "host_authority_sha256":claim.authority_sha256, "agreement_sha256":package.agreement_sha256,
            "research_delegation_sha256":canonical_sha256(delegation),
            "request_file_sha256":sha256(request_raw), "response_file_sha256":sha256(reply_raw),
            "diagnostic_file_sha256":sha256(diagnostic_raw), "exact_worker_plan_sha256":canonical_sha256(exact_plan),
            "compiled_plan_sha256":compilation.plan_sha256, "plan_authority_sha256":compilation.authority_sha256,
            "recipe_sha256":canonical_sha256(compilation.recipe) if compilation.recipe is not None else None,
            "provider_verified":False, "official_access_authorized":False}
        receipt_sha = canonical_sha256(receipt)
        _write_once(output/"05_splits"/"worker_plan.json", exact_plan)
        _write_once(output/"05_splits"/"final_plan_receipt.json", receipt)
        if not compilation.prototype_compatible:
            return stopped("evaluation_criteria_unresolved", "final_split_plan", compilation.blocking_reasons,
                handoff=handoff, package=package, compilation=compilation, plan_receipt_sha256=receipt_sha)
        # Validate actual Search layout using the same trusted tool that later
        # measures every model/rule. No alternate split or task is selected.
        recipe = referee.parse_recipe(compilation.recipe)
        try:
            _, search, _, folds, _ = _search_layout(raw, recipe)
            if development_rows - len(search) < 5 or any(len(f.train)<20 or len(f.evaluation)<5 for f in folds):
                raise ValueError("Insufficient registered fold population.")
        except ValueError:
            return stopped("evaluation_criteria_unresolved", "final_split_plan", ("invalid_registered_search_layout",),
                handoff=handoff, package=package, compilation=compilation, plan_receipt_sha256=receipt_sha)
        _write_once(output/"05_splits"/"execution_contract.json", compilation.contract.model_dump(mode="json"))
        _write_once(output/"05_splits"/"recipe.json", compilation.recipe)
        progress("final_split_plan", "completed")

        session.check_cancel()
        # Leave two actual app-role calls for freeze and the conditional final
        # choice. Final/prediction may still be held; no forced promotion.
        remaining = transport.remaining_calls - 2
        seconds = transport.remaining_seconds
        if remaining < 1 or seconds <= 0:
            return stopped("research_budget_exhausted", "search", handoff=handoff, package=package,
                           compilation=compilation, plan_receipt_sha256=receipt_sha)
        progress("search", "running")
        budget = DesignBudget(research_mode=meta["research_mode"], search_only=True, max_turns=remaining,
            max_tokens=None, max_runtime_seconds=seconds, allow_library_install=False)
        controller = IterativeDesignController(transport, prompts_dir=root/"prompts", budget=budget,
                                                llm_owned_research=True)
        search_dir = output / "07_design_run"
        if fixture_only:
            result = run_prospective_fixture_search(controller, package, compilation, part.development_path, search_dir,
                plan_receipt_sha256=receipt_sha, host_authority_sha256=claim.authority_sha256)
        else:
            result = run_prospective_host_search(controller, package, compilation, part.development_path, search_dir,
                plan_receipt_sha256=receipt_sha, claim=claim)
        session.check_cancel()
        state = loads(read_artifact_bytes(search_dir/"orchestration_state.json", limit=16*1024*1024))
        state_sha = canonical_sha256(state)
        if result["status"] != "search_completed_for_assessment":
            return stopped(result["status"], "search", handoff=handoff, package=package, compilation=compilation,
                plan_receipt_sha256=receipt_sha, search_state=state, search_state_sha256=state_sha)
        finish, finish_sha = _search_finish_evidence(transport, state)
        _write_once(output/"05_splits"/"prospective_search_finish.json", {
            "search_finish_sha256":finish_sha,"state_sha256":state_sha,"official_access_authorized":False})
        progress("search", "search_completed_for_assessment", search_finish_sha256=finish_sha)
        return AssessmentSearchResult(status="search_completed_for_assessment", handoff=handoff, package=package,
            compilation=compilation, plan_receipt_sha256=receipt_sha, development_csv=raw,
            search_state=state, search_state_sha256=state_sha, finish_evidence=finish,
            assessment_host_authority_sha256=claim.authority_sha256)
