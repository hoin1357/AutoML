"""App-owned prospective assessment intake, planning and Search worker.

Consumes only the already claimed development CSV and sealed publisher
metadata. The ordinary Studio consultation/ontology harness and concrete
bounded assessment mailbox are reused. The next evaluator stage is separate:
no final source, evaluator key, arbitrary candidate code, held score or
production authorization enters this worker. Actual and synthetic host
identities use distinct capabilities; old DEV is never promoted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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
from .combined_assessment_authority import CombinedAssessmentHostAuthority
from .broker.context import RoleContext
from .broker.codex_transport import _prompt_message
from .broker.dot_assessment_transport import DotAssessmentResearchTransport, send_assessment_research_attempt
from .broker.dot_transport import _schema_status
from .broker.injection_guard import InjectionBlocked, validate_output
from .broker.release import canonical_json
from .broker.transport import observe_attempts, wire_schema_json
from .contracts.common import Contract, canonical_sha256
from .model_lab import referee, static_feature_profile as feature_profile
from .model_lab.declarative_dev import _SUPPORTED_METRICS, _search_layout, pre_design_capabilities
from .model_lab.declarative_combined_scope import (
    COMBINED_SCOPE_CONTEXT_NOTE, CombinedRoleScopeProjection, CombinedScopeRejected,
    validate_combined_accepted_terms, validate_combined_inner_recipe, validate_combined_scope,
)
from .model_lab.declarative_limits import MAX_DATA_BYTES, validate_csv_bounds
from .model_lab.declarative_final_plan import (
    FinalPlanningAuthority, FinalPlanCompilation, FinalSplitPlanProposal, _FINAL_INSTRUCTION,
    compile_final_split_plan, decode_final_split_plan, final_split_plan_schema,
)
from .model_lab.declarative_finish_evidence import verify_prospective_search_finish
from .model_lab.design_package import ValidatedDesignPackage, build_design_package, save_design_package
from .model_lab.orchestration import DesignBudget, IterativeDesignController
from .model_lab.orchestration.declarative_controller import run_prospective_fixture_search, run_prospective_host_search
from .model_lab.orchestration.schema import assessment_search_schema_name, declarative_assessment_search_schema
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

    development_receipt_sha256: str | None = None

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
            or spec.get("feature_transform_version") != getattr(a, "feature_transform_version", None)
            or any(spec.get(key) != value for key, value in host.items())):
        raise ValueError("Assessment relay differs from exact bounded host authority.")
    meta = read_artifact_bytes(project / "meta.json", limit=2_000_000)
    meta = loads(meta)
    if (meta.get("id") != a.project_id or meta.get("assessment_mode") is not True
            or assessment_scope_sha256(meta["message"], meta["research_mode"]) != a.approved_scope_sha256
            or getattr(session, "first_message", None) != meta["message"]):
        raise ValueError("Initial app goal and mode differ from the claimed host scope.")
    claim.verify_source()
    return transport, meta, fixture_only


def _combined_projection(authority):
    if type(authority) is not CombinedAssessmentHostAuthority:
        return None
    projection = CombinedRoleScopeProjection(
        authority.scope_lock.plan, authority.scope_lock.descriptor,
        authority.plan_sha256, authority.planning.descriptor_sha256)
    projection.checked()
    return projection


def _combined_pins(projection):
    return {"expected_plan_sha256":projection.expected_plan_sha256,
            "expected_descriptor_sha256":projection.expected_descriptor_sha256}


def _reserve_development_admission(raw, output, claim):
    """Full unchanged TRAIN snapshot only; no split mode chosen before planning."""
    a = claim.authority
    receipt = a.receipt
    receipt_sha = claim.verify_source()
    digest = sha256(raw)
    if (digest != a.development_sha256 or digest != a.upload_sha256
            or receipt_sha != receipt.receipt_sha256
            or digest in {receipt.raw_sha256, receipt.normalized_sha256, a.holdout_sha256, *a.holdout_alias_digests}):
        raise ValueError("Exact admitted development snapshot and separate registered source required.")
    # Count CSV records incrementally (quoted line breaks are not new rows).
    # Do not allocate a matrix of Python strings just to count observations.
    row_count = validate_csv_bounds(raw, skip_blank_rows=True)
    if type(a) is CombinedAssessmentHostAuthority and (digest != receipt.derivation.development_sha256
            or row_count != receipt.derivation.development_rows):
        raise ValueError("Admitted development differs from the committed combined derivation.")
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
        "development_sha256":digest,"holdout_sha256":a.holdout_sha256,
        "external_holdout_deferred":True,"external_holdout_descriptor_only":True,
        "source_intake_receipt_sha256":receipt_sha}
    if type(a) is CombinedAssessmentHostAuthority:
        metadata.update(schema_version="prospective-combined-development-admission.v2",
                        combined_derivation_sha256=receipt.derivation.derivation_sha256)
    return ReservedDataset(path, None, a.holdout_sha256, None, None, metadata)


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


def _worker_plan_context(package, primary, frame, authority, host, *, combined_scope=None):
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
    if combined_scope is not None:
        projected = combined_scope.role_facts()
        expected_row_id = projected["grain_columns"][0] if projected["grain_columns"] else None
        groups = projected["documented_inner_group_columns"]
        # Preserve exact lexical key values for structural counts. No
        # protected observations or group values appear in the role packet.
        grains = []
        for name in dict.fromkeys([*projected["grain_columns"], *groups]):
            if name not in frame.columns or name in package.approved_inputs or name == target:
                raise ValueError("Locked physical structure is not present in development.")
            column = frame[name]
            missing = column.isna() | column.astype(str).str.strip().eq("")
            grains.append({"column":name, "distinct_count":int(column.loc[~missing].nunique()),
                           "missing_rows":int(missing.sum()), "unique":bool(column.is_unique)})
        tasks = (projected["task"],)
        group_choices = groups if projected["required_group_cols"] else [*groups, None]
        schema["properties"].update(task={"type":"string","enum":list(tasks)},
            group_col={"type":["string","null"],"enum":group_choices},
            row_id_col={"type":["string","null"],"enum":[expected_row_id]})
        if projected["required_group_cols"]:
            schema["properties"]["split_mode"]["enum"] = ["group_kfold"]
        elif not groups:
            schema["properties"]["split_mode"]["enum"] = ["kfold","stratified_kfold"]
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
    if authority.feature_transform_version is not None:
        payload["capabilities"] = feature_profile.with_profile_capabilities(payload["capabilities"],
                                                                           authority.feature_transform_version)
        instruction = instruction.replace("Only static numeric predictors and the declared metrics are supported.",
                                          feature_profile.NOTE.strip())
    if combined_scope is not None:
        payload["combined_outer_scope"] = projected
        instruction += COMBINED_SCOPE_CONTEXT_NOTE + (
            "\nSelect the exact locked task and physical row ID, or null for explicit row grain. "
            "For a locked outer group boundary select the same documented group and group_kfold. "
            "Otherwise choose a compatible registered static inner split; any group choice must "
            "name an advertised documented group, and actual independence remains subject to app checks. "
            "Do not substitute a different target or key."
        )
    validate_output(payload, instruction)
    return RoleContext((("system", instruction), ("user", canonical_json(payload))),
                       "split_designer", "FinalSplitPlanProposal", canonical_json(schema)), grains, target, tasks


def _decode_worker_plan(raw, *, package, primary, grains, target, tasks, partition, authority, combined_scope=None):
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
            or (group is not None and (plan.split_mode != "group_kfold"
                                      or (combined_scope is None and options[group]["unique"])))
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
    if combined_scope is not None and compilation.prototype_compatible:
        validate_combined_inner_recipe(combined_scope.plan, combined_scope.descriptor, package,
            compilation.contract, compilation.recipe, **_combined_pins(combined_scope))
    return compilation, doc


def _relay_evidence(transport, context, raw_output, *, rejected=None):
    """Authenticate exact app wire, not provider identity or validation authority.

    The only rejected response recorded here is a settled split-plan schema
    failure. It never becomes eligible research output or a compiled plan.
    """
    if rejected is not None and ((context.role, context.schema_name) != ("split_designer", "FinalSplitPlanProposal")
            or raw_output is not None or rejected != transport.split_plan_rejection
            or rejected[1] not in ("schema_invalid", "invalid_json")):
        raise ValueError("Require a settled bound split-plan rejection.")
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
        if (set(body) != {*expected, "request_id"} or request_hash != sha256(json_bytes(body))
                or body["request_id"] != path.parent.name
                or (rejected is not None and body["request_id"] != rejected[0])):
            raise ValueError("Assessment request receipt differs from exact app wire.")
        response = read_artifact_bytes(path.parent / "response.json", limit=6*spec["max_response_bytes"] + 4096)
        diagnostic = read_artifact_bytes(path.parent / "diagnostic.json", limit=16384)
        reply, observed = loads(response), loads(diagnostic)
        if type(reply) is not dict or type(observed) is not dict:
            raise ValueError("Invalid assessment relay record.")
        answer = reply.get("raw_response") if rejected is not None else raw_output
        expected_schema_status = rejected[1] if rejected is not None else "schema_valid"
        if (type(answer) is not str or not answer.strip() or len(answer.encode()) > spec["max_response_bytes"]
                or (rejected is not None and _schema_status(answer, wire) != expected_schema_status)
                or reply != {"request_id":body["request_id"], "request_sha256":request_hash, "raw_response":answer}
                or observed.get("request_sha256") != request_hash
                or observed.get("response_sha256") != sha256(answer.encode())
                or observed.get("assessment_authority_sha256") != spec["assessment_authority_sha256"]
                or observed.get("relay_scope") != "assessment_research_only"
                or observed.get("relay_status") != "raw_response_received"
                or observed.get("schema_status") != expected_schema_status
                or observed.get("research_response_eligible") is not (rejected is None)
                or any(observed.get(k) is not False for k in ("provider_verified", "source_access_authorized",
                    "official_action_authorized", "provider_authenticated_authority", "research_action_authorized"))
                or any(observed.get(k) is not None for k in ("input_tokens","output_tokens","actual_model","cost","provider_request_id"))):
            raise ValueError("Assessment role relay evidence differs from the recorded choice.")
        matches.append((raw_request, response, diagnostic))
    if len(matches) != 1:
        raise ValueError("Require one exact settled prospective role request.")
    return matches[0]


_MAX_PLAN_ATTEMPTS = 3
_POST_PLAN_CALL_RESERVE = 3  # at least one Search call, plus freeze and conditional final choice
_PLAN_FAILURE_GUIDANCE = {
    "invalid_plan_wire_schema": "Return exactly one JSON plan matching the advertised wire fields, types and enums.",
    "invalid_or_unsupported_llm_plan": "Check the agreed task, metric, comparison and grain locks, and the fold identifiers against the chosen fold count.",
    "unsupported_registered_plan": "The proposed plan cannot be executed by the current technical capabilities. Reconsider only choices delegated in the accepted agreement.",
    "invalid_registered_search_layout": "The registered split could not construct a valid Search and Confirmation boundary for its proposed configuration. Select a permitted plan only if supported by the agreed scope.",
    "combined_locked_scope_conflict": "The proposed internal split or structure differs from the locked outer scope. Choose only an explicitly compatible registered plan, or stop if unavailable.",
}
# Compiler-emitted app constants only, never exception text or user/model values.
_PLAN_CAPABILITY_BLOCKERS = frozenset({
    "named_baseline_gain_not_supported_by_current_judge", "agreed_comparison_not_supported_by_current_judge",
    "final_fit_scope_not_supported_by_current_judge", "additional_gate_not_supported_by_current_judge",
    "scope_requires_unsupported_static_evaluation", "aggregate_only_evaluation_required",
})


def _plan_attempt_context(base, ordinal, failure=None):
    payload = loads(base.messages[1][1])
    payload["plan_attempt_ordinal"] = ordinal
    payload["max_plan_attempts"] = _MAX_PLAN_ATTEMPTS
    if failure is not None:
        # Feed back only bounded app-provided technical facts. Do not quote
        # rejected responses, exception strings, row memberships or values.
        payload["previous_validation_error"] = {
            **failure, "guidance": _PLAN_FAILURE_GUIDANCE[failure["reason"]],
            "approved_scope_unchanged": True,
        }
    instruction = base.messages[0][1]
    validate_output(payload, instruction)
    return replace(base, messages=(base.messages[0], ("user", canonical_json(payload))),
                   is_recovery=ordinal > 1)


def _record_plan_attempt(split_dir, ordinal, relay, *, failure=None):
    request_raw, reply_raw, diagnostic_raw = relay
    record = {"schema_version": "prospective-worker-plan-attempt.v1", "attempt_ordinal": ordinal,
              "request_file_sha256": sha256(request_raw), "response_file_sha256": sha256(reply_raw),
              "diagnostic_file_sha256": sha256(diagnostic_raw),
              "status": "accepted" if failure is None else "rejected",
              "failure": failure, "provider_verified": False, "official_access_authorized": False}
    _write_once(split_dir / f"final_plan_attempt_{ordinal:02}.json", record)


def _search_finish_evidence(transport, state):
    spec = transport.run_spec()
    version = spec.get("feature_transform_version")
    options = feature_profile.feature_kwargs(version)
    matches = []
    for path in transport._mailbox.glob("*/request.json"):
        req = read_artifact_bytes(path, limit=2_000_000)
        request = loads(req)
        if request.get("schema_name") != assessment_search_schema_name(version):
            continue
        pin = state["search_finish_receipt"]
        messages = tuple(tuple(m) for m in request["messages"])
        if canonical_sha256({"messages":messages, "schema":canonical_json(declarative_assessment_search_schema(**options))}) != pin["request_context_sha256"]:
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
                expected_model=spec["model"], expected_effort=spec["reasoning_effort"], **options)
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
    profile_options = feature_profile.feature_kwargs(getattr(auth, "feature_transform_version", None))
    combined_scope = _combined_projection(auth)
    raw = read_artifact_bytes(project / "input.csv", limit=MAX_DATA_BYTES)
    if sha256(raw) != auth.development_sha256 or sha256(raw) != auth.upload_sha256:
        raise ValueError("Claimed staged development bytes differ from the current project.")
    output = project / "run"
    output.mkdir(mode=0o700, exist_ok=False)
    stages, attempts = {}, []

    def progress(stage, status, *, reason=None, **facts):
        stages[stage] = {"status": status, **facts}
        if reason is not None:
            stages[stage]["reason"] = reason
        write_atomic_bytes(output / "assessment_progress.json", json_bytes({
            "fixture_only": fixture_only, "official_evaluation": False, "provider_verified": False,
            "status": status, "stage": stage, "stages": stages, "llm_calls": len(attempts),
            "known_provider_tokens": 0, "total_provider_tokens": None, "provider_cost": None,
            "usage_accounting":"unknown"}))
        session.publish(assessment_status=status, assessment_stage=stage, assessment_reason=reason,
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

    def stopped(status, stage, limitations=(), *, reason=None, **fields):
        progress(stage, status, reason=reason)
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
        try:
            intake = run_intake(source_paths={primary:part.development_path}, primary_table=primary, output_dir=output,
                root=root, service_client=session, customer_client=session.answer,
                offline=True, ontology_options={"public_research":False}, reserved_source_paths=(project/"input.csv",),
                has_decision_clock=False, max_consultation_turns=min(32, auth.max_calls), intake_max_attempts=2,
                **({"combined_scope":combined_scope,
                    "accepted_scope_check":lambda terms: validate_combined_accepted_terms(combined_scope, terms)}
                   if combined_scope is not None else {}))
        except CombinedScopeRejected as error:
            return stopped("evaluation_criteria_unresolved", "consultation_ontology", (error.code,), reason=error.code)
        if isinstance(intake, IntakeConclusion):
            return stopped(intake.status, "consultation_ontology", intake.unresolved, handoff=intake.handoff)
        handoff = intake.agreement["handoff"]
        blockers = _blocking_conditions(intake.ontology, handoff["decision_terms"])
        if blockers:
            return stopped("blocked_needs_data", "consultation_ontology", blockers, handoff=handoff)
        package = build_design_package(ontology=intake.ontology, design_agreement=intake.agreement,
                                       include_verified_public=False)
        if combined_scope is not None:
            try:
                validate_combined_scope(combined_scope.plan, combined_scope.descriptor, package,
                    **_combined_pins(combined_scope))
            except CombinedScopeRejected as error:
                return stopped("evaluation_criteria_unresolved", "consultation_ontology", (error.code,),
                               reason=error.code, handoff=handoff)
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
            app_evaluator_capability=None if fixture_only else "app_owned_named_baseline_v1", **profile_options)
        delegation = {"schema_version":"host-research-delegation.v1",
            "host_authority_sha256":claim.authority_sha256, "agreement_sha256":package.agreement_sha256,
            "authority":authority.model_dump(mode="json"), "authority_sha256":canonical_sha256(authority.model_dump(mode="json")),
            "delegates_research_method_and_criterion":True, "customer_personally_chose_threshold":False,
            "official_access_authorized":False}
        _write_once(output/"05_splits"/"research_delegation.json", delegation)
        # Reading the admitted development side for structural counts only.
        frame = pd.read_csv(io.BytesIO(raw), **({"dtype":str,"keep_default_na":False}
                                               if combined_scope is not None else {}))
        development_rows = len(frame)
        try:
            base_context, grains, target, tasks = _worker_plan_context(package, primary, frame, authority, claim.authority_sha256,
                **({"combined_scope":combined_scope} if combined_scope is not None else {}))
            del frame
        except (ValueError, KeyError, TypeError):
            return stopped("evaluation_criteria_unresolved", "final_split_plan", ("unsupported_accepted_scope",),
                           reason="unsupported_accepted_scope", handoff=handoff, package=package)
        previous_failure = None
        split_dir = output / "05_splits"
        for ordinal in range(1, _MAX_PLAN_ATTEMPTS + 1):
            session.check_cancel()
            if transport.remaining_calls <= _POST_PLAN_CALL_RESERVE or transport.remaining_seconds <= 0:
                return stopped("research_budget_exhausted", "final_split_plan",
                    (previous_failure["reason"],) if previous_failure else (),
                    reason="research_budget_exhausted", handoff=handoff, package=package)
            context = _plan_attempt_context(base_context, ordinal, previous_failure)
            response = send_assessment_research_attempt(transport, context, assessment_authority_sha256=claim.authority_sha256)
            session.check_cancel()
            if response.status != "completed":
                rejected = transport.split_plan_rejection
                if response.status != "rejected" or rejected is None:
                    return stopped("transport_failed", "final_split_plan", (response.status,),
                        reason="transport_failed", handoff=handoff, package=package)
                # A schema-invalid exact envelope can be corrected by a fresh
                # role call. A corrupted or unverifiable receipt cannot.
                relay = _relay_evidence(transport, context, None, rejected=rejected)
                previous_failure = {"reason": "invalid_plan_wire_schema", "wire_status": rejected[1]}
            else:
                relay = _relay_evidence(transport, context, response.output)
                # Check the boundary before compiling, then catch only
                # technical contract errors. Injection is never retried.
                try:
                    validate_output(loads(response.output), context.messages[0][1])
                    compilation, exact_plan = _decode_worker_plan(response.output, package=package, primary=primary,
                        grains=grains, target=target, tasks=tasks, partition=part, authority=authority,
                        **({"combined_scope":combined_scope} if combined_scope is not None else {}))
                except InjectionBlocked:
                    _record_plan_attempt(split_dir, ordinal, relay, failure={"reason":"plan_injection_blocked"})
                    return stopped("evaluation_criteria_unresolved", "final_split_plan", ("plan_injection_blocked",),
                        reason="plan_injection_blocked", handoff=handoff, package=package)
                except CombinedScopeRejected as error:
                    previous_failure = {"reason":"combined_locked_scope_conflict", "lock_error":error.code}
                except (ValueError, TypeError, KeyError):
                    previous_failure = {"reason": "invalid_or_unsupported_llm_plan"}
                else:
                    if not compilation.prototype_compatible:
                        previous_failure = {"reason":"unsupported_registered_plan", "capability_blockers":[
                            reason for reason in compilation.blocking_reasons if reason in _PLAN_CAPABILITY_BLOCKERS]}
                    else:
                        # Validate the exact role-selected layout before making
                        # a durable plan commitment. No alternate split or task
                        # is picked and no external Holdout source is opened.
                        try:
                            recipe = referee.parse_recipe(compilation.recipe)
                            _, search, _, folds, _ = _search_layout(raw, recipe)
                            if development_rows - len(search) < 5 or any(len(f.train)<20 or len(f.evaluation)<5 for f in folds):
                                raise ValueError("Insufficient registered fold population.")
                        except ValueError:
                            previous_failure = {"reason":"invalid_registered_search_layout"}
                        else:
                            previous_failure = None
            _record_plan_attempt(split_dir, ordinal, relay, failure=previous_failure)
            if previous_failure is None:
                break
        else:
            return stopped("evaluation_criteria_unresolved", "final_split_plan", (previous_failure["reason"],),
                reason="plan_recovery_exhausted", handoff=handoff, package=package)
        session.check_cancel()
        request_raw, reply_raw, diagnostic_raw = relay
        receipt = {"schema_version":"prospective-worker-final-plan-receipt.v1",
            "host_authority_sha256":claim.authority_sha256, "agreement_sha256":package.agreement_sha256,
            "research_delegation_sha256":canonical_sha256(delegation),
            "request_file_sha256":sha256(request_raw), "response_file_sha256":sha256(reply_raw),
            "diagnostic_file_sha256":sha256(diagnostic_raw), "exact_worker_plan_sha256":canonical_sha256(exact_plan),
            "compiled_plan_sha256":compilation.plan_sha256, "plan_authority_sha256":compilation.authority_sha256,
            "recipe_sha256":canonical_sha256(compilation.recipe),
            "provider_verified":False, "official_access_authorized":False}
        receipt_sha = canonical_sha256(receipt)
        _write_once(split_dir/"worker_plan.json", exact_plan)
        _write_once(split_dir/"final_plan_receipt.json", receipt)
        _write_once(split_dir/"execution_contract.json", compilation.contract.model_dump(mode="json"))
        _write_once(split_dir/"recipe.json", compilation.recipe)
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
                plan_receipt_sha256=receipt_sha, host_authority_sha256=claim.authority_sha256, **profile_options)
        else:
            result = run_prospective_host_search(controller, package, compilation, part.development_path, search_dir,
                plan_receipt_sha256=receipt_sha, claim=claim)
        session.check_cancel()
        state = loads(read_artifact_bytes(search_dir/"orchestration_state.json", limit=16*1024*1024))
        state_sha = canonical_sha256(state)
        if result["status"] == "search_only" and result.get("stop_reason") == "report_dev_results":
            # This exact live turn is not a Search-finish or freeze request.
            # Commit aggregate facts only; never pass DEV or a ticket onward.
            from .model_lab.orchestration.declarative_controller import LiveSearchReport
            from .studio_development_publication import write_search_report_receipt
            live = result.get("_live_report_stop")
            if type(live) is not LiveSearchReport or live.state_sha256 != state_sha:
                raise ValueError("No exact live Search report terminal.")
            relay = _relay_evidence(transport, live.context, live.raw_response)
            search = AssessmentSearchResult(status="search_only", compilation=compilation,
                plan_receipt_sha256=receipt_sha, search_state=state, search_state_sha256=state_sha,
                assessment_host_authority_sha256=claim.authority_sha256)
            digest = write_search_report_receipt(output / "08_assessment", claim, search, live, relay)
            progress("search", "development_report_completed")
            return replace(search, development_receipt_sha256=digest)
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
