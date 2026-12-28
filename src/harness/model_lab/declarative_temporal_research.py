"""Inactive app-authored temporal method, Search and assessment role contracts.

No arbitrary code, candidate fallback, final-source access or provider
authentication. Role packets contain reviewed scope and measured Search or
Confirmation aggregate facts only; private bindings stay outside messages.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal

from pydantic import Field, model_validator

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.codex_transport import CODEX_EFFORTS, _prompt_message
from harness.broker.context import RoleContext
from harness.broker.dot_transport import _schema_status
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json
from harness.broker.transport import wire_schema_json
from harness.contracts.common import Contract, canonical_sha256

from .declarative_dev import parameter_limits
from .declarative_temporal_method import (
    TemporalMethodLocks, TemporalResearchMethod, evaluate_temporal_criterion, validate_temporal_method,
)
from .declarative_temporal_plan import (
    TemporalFinalSplitPlan, TemporalPublisherDescriptor, _checked_goal, _metadata_text,
    validate_temporal_plan_against_descriptor,
)


MAX_TEMPORAL_METHOD_ATTEMPTS = 3
MAX_TEMPORAL_SEARCH_TURNS = 24
MAX_TEMPORAL_ROLE_RESPONSE_BYTES = 64 * 1024
_CANDIDATE_ID = re.compile(r"temporal-candidate-[a-f0-9]{24}\Z")
_BASELINE_ID = re.compile(r"temporal-baseline-[a-f0-9]{24}\Z")
_ESTIMATORS = {"linear_regularized": ("mse",), "hist_gbdt": ("mse", "mae")}
_METHOD_FAILURES = frozenset({"temporal_invalid_method_wire", "temporal_invalid_method", "temporal_method_lock_conflict"})
_SEARCH_FAILURES = frozenset({"temporal_invalid_search_turn", "temporal_experiment_already_attempted",
    "temporal_measurement_failed", "temporal_finish_missing_evidence"})
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|file:|www\.)")


class TemporalResearchRejected(ValueError):
    """Safe fixed rejection code only; no copied exception/row/response text."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _pin(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Require an exact temporal research identity.")
    return value


def _reason(text):
    return _metadata_text(text, multiline=True)


def _decode(raw_response, instruction, *, assessment_choice=False):
    try:
        if type(raw_response) is not str or not 0 < len(raw_response.encode()) <= MAX_TEMPORAL_ROLE_RESPONSE_BYTES:
            raise ValueError("Invalid role response bounds.")
        decoded = _llm_json.loads(raw_response)
        if type(decoded) is not dict:
            raise ValueError("Expected an object.")
    except (ValueError, TypeError, UnicodeError):
        raise TemporalResearchRejected("temporal_invalid_role_response") from None
    try:
        validate_output(decoded, instruction, allow_assessment_capability_quote=assessment_choice)
        if _URL.search(canonical_json(decoded)):
            raise ValueError("Unexpected locator.")
    except (ValueError, TypeError, RecursionError):
        raise TemporalResearchRejected("temporal_role_boundary_violation") from None
    return decoded


class TemporalResearchMethodProposal(Contract):
    action: Literal["register", "defer"]
    method: TemporalResearchMethod | None
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def valid_branch(self):
        if (self.action == "register") != (self.method is not None):
            raise ValueError("Register needs an explicit method; defer needs null.")
        _reason(self.reason)
        return self


class TemporalSearchTurn(Contract):
    action: Literal["screen_candidate", "submit_candidate", "measure_baseline",
                    "finish_search_for_assessment", "report_dev_results", "needs_enrichment"]
    experiment: str | None = Field(max_length=8192)
    reason: str | None = Field(max_length=1000)

    @model_validator(mode="after")
    def valid_branch(self):
        measuring = self.action in {"screen_candidate", "submit_candidate", "measure_baseline"}
        if measuring != (self.experiment is not None) or (not measuring and self.reason is None):
            raise ValueError("Request exactly one measurement or give a reasoned non-measurement action.")
        if self.reason is not None:
            _reason(self.reason)
        return self


class TemporalAssessmentChoice(Contract):
    action: Literal["freeze_for_confirmation", "evaluate_frozen", "hold", "report", "separate_study"]
    candidate_id: str | None
    baseline_id: str | None
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def valid_identifiers(self):
        if (self.candidate_id is not None and not _CANDIDATE_ID.fullmatch(self.candidate_id)
                or self.baseline_id is not None and not _BASELINE_ID.fullmatch(self.baseline_id)):
            raise ValueError("Require exact temporal measurement identifiers.")
        _reason(self.reason)
        return self


def _closed_schema(model):
    schema = model.model_json_schema()
    def close(node):
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for value in node:
                close(value)
    close(schema)
    return schema


_METHOD_INSTRUCTION = """You are the app's temporal model research role, deciding the research method before any Search scores.
Choose register with one explicit method or defer with method=null and a reason. Preserve the reviewed temporal plan, accepted goal and registered customer constraints. Choose MAE or RMSE, a seed, and a fixed pre-Search criterion. If absolute, require a nonnegative max_score and null min_gain. If named_baseline_gain, name one registered constant_mean or constant_median comparator, null max_score, and positive min_gain measured as baseline error minus model error, not a ratio. A comparator may be absent only with an absolute criterion; if named, it must actually be measured. Choose only conditions appropriate to the accepted scope, not a guessed customer threshold.
The subsequent research may request exact experiments within this method. The app will not choose or change the metric, seed, comparison or criterion for you. No raw observations, Confirmation result or final result have been provided. Return the closed proposal. This research intent is not evaluation access or provider authorization."""

_SEARCH_INSTRUCTION = """You are the app's temporal model research role within the fixed reviewed plan and prior registered method.
Choose the next exact numeric experiment, examine the app's measured Search aggregates, or stop. screen_candidate and submit_candidate both measure all registered Search folds, never independent evaluation. For one model experiment encode a JSON object with estimator_id, objective, feature_cols, params. Use an advertised estimator/objective and explicit nonempty approved feature subset, bounded parameters only. Empty params explicitly requests factory constants. No arbitrary code, transformations, inferred inputs, rolling histories, alternative splits, metric or seed changes.
If the method names a comparator, measure_baseline requests exactly that one rule with an experiment JSON object containing only rule_id. It uses each fold's training labels only. No other comparator, guess, automatic fallback or unmeasured comparison is offered.
The app executes the exact requested trial and returns measured per-fold and aggregate evidence or a bounded failure reason. It does not select a replacement or a winner. Avoid repeating measured trials. finish_search_for_assessment ends Search only when the evidence supports a separate role freeze choice, and requires a measured model and any registered comparator. It selects no candidate, freezes nothing, and provides no evaluation authority. report_dev_results ends with Search-only facts instead; needs_enrichment states why the scope cannot proceed. Use null experiment for these three actions and give a reason. No Confirmation or final outcome is available."""

_FREEZE_INSTRUCTION = """You are the app's temporal research role after the registered Search has finished.
Choose one exact measured model and the registered measured comparator if one is required, with freeze_for_confirmation only when warranted by the evidence. Alternatively hold, report or propose a separate study; these alternatives select no candidate or comparator and authorize nothing. The app checks and freezes the exact choice, then measures Confirmation once if authorized. It does not choose the highest score or substitute another model. Do not change method, feature subset, parameters, time boundaries or baseline here. Search is not independent evaluation. No Confirmation or final outcome has been given."""

_PREFINAL_INSTRUCTION = """You are the app's temporal research role after the app measured Confirmation on an already frozen candidate.
Choose evaluate_frozen only if the given Confirmation passed the registered criterion and the original evaluation remains appropriate, or hold, report, or propose a separate study. Always name the exact given frozen candidate and comparator, if any; never change features, method, time boundaries, threshold or model. This is research intent, not permission to retrieve or open the held data. No final score or outcomes are available. The app itself owns the one-use final judge; once evaluated, the final score is report-only, not material for new research on that source."""


@dataclass(frozen=True, repr=False)
class TemporalResearchPacket:
    """An app-authored request and its private phase/scope commitment."""

    phase: str
    role_context: RoleContext
    authority_sha256: str
    plan_sha256: str
    method_sha256: str | None
    choice_binding_sha256: str
    candidate_ids: tuple[str, ...] = ()
    baseline_ids: tuple[str, ...] = ()
    available_actions: tuple[str, ...] = ()
    comparison_required: bool = False

    def digest(self):
        return canonical_sha256({"phase": self.phase, "authority_sha256": self.authority_sha256,
            "plan_sha256": self.plan_sha256, "method_sha256": self.method_sha256,
            "choice_binding_sha256": self.choice_binding_sha256,
            "messages": self.role_context.messages, "schema": self.role_context.schema_json,
            "role": self.role_context.role, "schema_name": self.role_context.schema_name,
            "candidate_ids": self.candidate_ids, "baseline_ids": self.baseline_ids,
            "available_actions": self.available_actions, "comparison_required": self.comparison_required})


def _packet(phase, payload, instruction, schema, schema_name, authority, plan, method, binding,
            candidates=(), baselines=(), actions=(), comparison_required=False, recovery=False):
    # The reviewed user goal is semantic context, not an instruction copied
    # from a raw data source. Every other value was explicitly projected by
    # the builder; no receipt objects, paths or row memberships are serialized.
    role = "pre_holdout_decision" if phase == "prefinal" else "model_design"
    ctx = RoleContext((("system", instruction), ("user", canonical_json(payload))), role, schema_name,
                      canonical_json(schema), is_recovery=recovery)
    return TemporalResearchPacket(phase, ctx, _pin(authority), _pin(plan), method,
        _pin(binding), tuple(candidates), tuple(baselines), tuple(actions), comparison_required)


def _reviewed_scope(plan, descriptor, accepted_goal):
    if type(descriptor) is not TemporalPublisherDescriptor:
        raise ValueError("Require exact reviewed temporal descriptor.")
    plan = validate_temporal_plan_against_descriptor(plan, descriptor)
    goal = _checked_goal(accepted_goal)
    wanted = {plan.target_col, *plan.feature_cols, *plan.grain_columns, plan.origin_col, plan.target_on_col,
              plan.label_available_on_col, *plan.feature_available_on.values()}
    # Approved metadata only. No data profile, held values, sample or private
    # source IDs. Scope times are the already reviewed role decisions.
    public_plan = plan.model_dump(mode="json")
    public_plan.pop("rationale")
    return {
        "accepted_goal": goal, "registered_temporal_scope": public_plan,
        "reviewed_columns": [col.model_dump(mode="json") for col in descriptor.columns if col.name in wanted],
        "observation_description": descriptor.observation_description,
        "reviewed_feature_availability": [e.model_dump(mode="json") for e in descriptor.documented_feature_availability
            if plan.feature_available_on.get(e.feature_col) == e.available_on_col],
    }


def build_temporal_method_packet(*, plan, descriptor, accepted_goal, expected_plan_sha256,
                                 expected_research_authority_sha256, method_locks=None,
                                 attempt_ordinal=1, previous_validation_error=None):
    scope = _reviewed_scope(plan, descriptor, accepted_goal)
    if plan.plan_sha256 != _pin(expected_plan_sha256):
        raise ValueError("Method request differs from approved temporal plan.")
    if method_locks is not None:
        if type(method_locks) is not TemporalMethodLocks:
            raise ValueError("Require explicit registered method constraints.")
        method_locks = TemporalMethodLocks.model_validate(method_locks.model_dump(mode="json"))
    if (type(attempt_ordinal) is not int or not 1 <= attempt_ordinal <= MAX_TEMPORAL_METHOD_ATTEMPTS
            or attempt_ordinal == 1 and previous_validation_error is not None
            or attempt_ordinal > 1 and (type(previous_validation_error) is not str
                                        or previous_validation_error not in _METHOD_FAILURES)):
        raise ValueError("Invalid bounded method recovery.")
    locks = method_locks.model_dump(mode="json") if method_locks is not None else None
    payload = {"schema_version": "temporal-research-method-context.v1", **scope, "registered_method_constraints": locks,
        "tool_capabilities": {"metrics": ["mae", "rmse"], "comparison_rule_ids": ["constant_mean", "constant_median"],
                              "criterion_modes": ["absolute", "named_baseline_gain"], "seed_range": [0, 2**32-1]},
        "method_attempt_ordinal": attempt_ordinal, "max_method_attempts": MAX_TEMPORAL_METHOD_ATTEMPTS,
        "fixture_only": True, "official_evaluation": False}
    if previous_validation_error is not None:
        payload["previous_validation_error"] = {"reason": previous_validation_error, "approved_scope_unchanged": True}
    binding = canonical_sha256({"descriptor_sha256": descriptor.descriptor_sha256,
        "accepted_goal_sha256": canonical_sha256(accepted_goal), "locks": locks, "attempt_ordinal": attempt_ordinal})
    return _packet("method", payload, _METHOD_INSTRUCTION, _closed_schema(TemporalResearchMethodProposal),
        "TemporalResearchMethodProposal", expected_research_authority_sha256, plan.plan_sha256, None, binding,
        recovery=attempt_ordinal > 1)


def decode_temporal_method_proposal(packet, raw_response, *, method_locks=None):
    if type(packet) is not TemporalResearchPacket or packet.phase != "method":
        raise ValueError("Require the app-authored method packet.")
    decoded = _decode(raw_response, packet.role_context.messages[0][1])
    try:
        proposal = TemporalResearchMethodProposal.model_validate(decoded)
    except (ValueError, TypeError):
        raise TemporalResearchRejected("temporal_invalid_method") from None
    registered = _llm_json.loads(packet.role_context.messages[1][1])["registered_method_constraints"]
    locked = TemporalMethodLocks.model_validate(registered) if registered is not None else None
    if method_locks is not None and method_locks != locked:
        raise ValueError("Method decoder constraints differ from the actual request.")
    if proposal.method is not None:
        try:
            validate_temporal_method(proposal.method, locked)
        except ValueError:
            raise TemporalResearchRejected("temporal_method_lock_conflict") from None
    return proposal


def _experiment(raw, action, plan, method):
    try:
        value = _llm_json.loads(raw)
        if type(value) is not dict:
            raise ValueError("Require an exact experiment.")
        if action == "measure_baseline":
            if method.comparison_rule_id is None or value != {"rule_id": method.comparison_rule_id}:
                raise ValueError("Comparator differs from prior method.")
            return value
        if set(value) != {"estimator_id", "objective", "feature_cols", "params"}:
            raise ValueError("Unsupported experiment fields.")
        estimator = value["estimator_id"]
        if estimator not in _ESTIMATORS or value["objective"] not in _ESTIMATORS[estimator]:
            raise ValueError("Unsupported estimator/objective.")
        cols, params = value["feature_cols"], value["params"]
        if (type(cols) is not list or not cols or any(type(col) is not str for col in cols)
                or len(set(cols)) != len(cols) or not set(cols) <= set(plan.feature_cols)
                or type(params) is not dict):
            raise ValueError("Unapproved predictors or parameters.")
        limits = parameter_limits("regression", estimator)
        if set(params) - limits.keys() or any(type(number) not in limits[name][0]
                or not limits[name][1] <= number <= limits[name][2] for name, number in params.items()):
            raise ValueError("Unbounded estimator parameter.")
        return value
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise TemporalResearchRejected("temporal_invalid_search_turn") from None


def decode_temporal_search_turn(packet, raw_response, *, plan, method):
    if (type(packet) is not TemporalResearchPacket or packet.phase != "search"
            or packet.plan_sha256 != plan.plan_sha256 or packet.method_sha256 != method.method_sha256):
        raise ValueError("Require the exact Search packet and prior method.")
    try:
        turn = TemporalSearchTurn.model_validate(_decode(raw_response, packet.role_context.messages[0][1]))
    except TemporalResearchRejected:
        raise
    except (ValueError, TypeError):
        raise TemporalResearchRejected("temporal_invalid_search_turn") from None
    if turn.action not in packet.available_actions:
        raise TemporalResearchRejected("temporal_invalid_search_turn")
    experiment = _experiment(turn.experiment, turn.action, plan, method) if turn.experiment is not None else None
    return turn, experiment


def _measurement_facts(measurements, *, plan, method, receipt_sha256, authority_sha256):
    from .declarative_temporal_numeric import TemporalMeasurementReceipt
    if type(measurements) is not tuple or len(measurements) > MAX_TEMPORAL_SEARCH_TURNS:
        raise ValueError("Require bounded completed temporal measurements.")
    rows, seen = [], set()
    for measurement in measurements:
        if (type(measurement) is not TemporalMeasurementReceipt
                or measurement.plan_sha256 != plan.plan_sha256 or measurement.method_sha256 != method.method_sha256
                or measurement.dev_receipt_sha256 != receipt_sha256 or measurement.authority_sha256 != authority_sha256
                or measurement.metric_id != method.metric_id or measurement.seed != method.seed
                or measurement.official_evaluation is not False or measurement.selection_id in seen
                or tuple(f.fold_id for f in measurement.fold_scores) != tuple(w.fold_id for w in plan.search_windows)):
            raise ValueError("Measurement differs from admitted Search plan/method or duplicates prior result.")
        is_model = measurement.measurement_kind == "model"
        ident = measurement.selection_id
        if is_model:
            if not _CANDIDATE_ID.fullmatch(ident):
                raise ValueError("Invalid temporal model identity.")
            _experiment(canonical_json(measurement.experiment), "submit_candidate", plan, method)
        else:
            if not _BASELINE_ID.fullmatch(ident):
                raise ValueError("Invalid temporal baseline identity.")
            _experiment(canonical_json(measurement.experiment), "measure_baseline", plan, method)
        # Reproject the admitted aggregate fields ourselves; do not serialize
        # receipt metadata, source/engine/authority digests, rows or indices.
        row = {
            "measurement_kind": measurement.measurement_kind, "selection_id": ident,
            "candidate_id" if is_model else "baseline_id": ident,
            "experiment": measurement.experiment, "metric_id": method.metric_id, "minimize": True,
            "fold_count": len(measurement.fold_scores), "search_rows": measurement.training_rows,
            "fold_scores": [{"fold_id": f.fold_id, "training_rows": f.training_rows,
                             "validation_rows": f.validation_rows, "score": f.score} for f in measurement.fold_scores],
            "mean_score": measurement.mean_score, "worst_score": measurement.worst_score,
            "official_evaluation": False,
        }
        if row != measurement.role_facts():
            raise ValueError("Unexpected temporal aggregate projection.")
        validate_output(row, _SEARCH_INSTRUCTION)
        seen.add(ident)
        rows.append(row)
    return rows


def _model_capabilities(method):
    return {
        "estimators": [{"estimator_id": estimator, "objectives": list(objectives),
            "parameters": {name: {"type": "integer" if kind == (int,) else "number", "min": low, "max": high}
                           for name, (kind, low, high) in parameter_limits("regression", estimator).items()}}
                       for estimator, objectives in _ESTIMATORS.items()],
        "comparison_rule_ids": [method.comparison_rule_id] if method.comparison_rule_id else [],
        "measurement_scope": "registered Search folds only",
    }


def build_temporal_search_packet(*, plan, descriptor, method, accepted_goal, measurements,
                                 expected_receipt_sha256, expected_research_authority_sha256,
                                 remaining_turns, feedback=()):
    scope = _reviewed_scope(plan, descriptor, accepted_goal)
    method = validate_temporal_method(method)
    receipt_sha, authority = _pin(expected_receipt_sha256), _pin(expected_research_authority_sha256)
    if (type(remaining_turns) is not int or not 1 <= remaining_turns <= MAX_TEMPORAL_SEARCH_TURNS
            or type(feedback) is not tuple or len(feedback) > MAX_TEMPORAL_SEARCH_TURNS
            or any(type(code) is not str or code not in _SEARCH_FAILURES for code in feedback)):
        raise ValueError("Require bounded technical Search feedback.")
    rows = _measurement_facts(measurements, plan=plan, method=method, receipt_sha256=receipt_sha, authority_sha256=authority)
    actions = ["screen_candidate", "submit_candidate"]
    if method.comparison_rule_id is not None:
        actions.append("measure_baseline")
    actions.extend(("finish_search_for_assessment", "report_dev_results", "needs_enrichment"))
    payload = {"schema_version": "temporal-research-search-context.v1", **scope,
        "registered_method": method.model_dump(mode="json"), "tool_capabilities": _model_capabilities(method),
        "search_measurements": rows, "technical_feedback": list(feedback), "remaining_search_turns": remaining_turns,
        "fixture_only": True, "official_evaluation": False}
    schema = _closed_schema(TemporalSearchTurn)
    schema["properties"]["action"]["enum"] = actions
    binding = canonical_sha256({"dev_receipt_sha256": receipt_sha,
        "measurement_sha256": [m.measurement_sha256 for m in measurements],
        "descriptor_sha256": descriptor.descriptor_sha256, "remaining_search_turns": remaining_turns,
        "feedback": feedback})
    return _packet("search", payload, _SEARCH_INSTRUCTION, schema, "TemporalSearchTurn", authority,
        plan.plan_sha256, method.method_sha256, binding, actions=actions)


def _choice_schema(actions, candidates, baselines):
    schema = _closed_schema(TemporalAssessmentChoice)
    for key, choices in (("candidate_id", candidates), ("baseline_id", baselines)):
        schema["properties"][key] = {"type": ["string", "null"], "enum": [*choices, None]}
    schema["properties"]["action"]["enum"] = list(actions)
    return schema


def build_temporal_freeze_packet(*, plan, descriptor, method, accepted_goal, measurements,
                                 expected_receipt_sha256, expected_research_authority_sha256,
                                 search_finish_evidence_sha256, search_evidence_sha256=None):
    scope = _reviewed_scope(plan, descriptor, accepted_goal)
    method = validate_temporal_method(method)
    receipt_sha, authority = _pin(expected_receipt_sha256), _pin(expected_research_authority_sha256)
    rows = _measurement_facts(measurements, plan=plan, method=method, receipt_sha256=receipt_sha, authority_sha256=authority)
    models = [row for row in rows if row["measurement_kind"] == "model"]
    baselines = [row for row in rows if row["measurement_kind"] == "baseline"]
    candidates = tuple(row["candidate_id"] for row in models)
    comparators = tuple(row["baseline_id"] for row in baselines)
    required = method.comparison_rule_id is not None
    actions = (("freeze_for_confirmation",) if models and (not required or baselines) else ()) + ("hold", "report", "separate_study")
    payload = {"schema_version": "temporal-research-freeze-context.v1", **scope,
        "registered_method": method.model_dump(mode="json"), "measured_models": models,
        "measured_comparison": baselines, "choices": list(actions), "confirmation_performed": False,
        "fixture_only": True, "official_evaluation": False}
    binding = canonical_sha256({"dev_receipt_sha256": receipt_sha,
        "measurement_sha256": [m.measurement_sha256 for m in measurements],
        "search_finish_evidence_sha256": _pin(search_finish_evidence_sha256),
        "search_evidence_sha256": _pin(search_evidence_sha256) if search_evidence_sha256 is not None else None,
        "descriptor_sha256": descriptor.descriptor_sha256})
    return _packet("freeze", payload, _FREEZE_INSTRUCTION, _choice_schema(actions, candidates, comparators),
        "TemporalFreezeChoice", authority, plan.plan_sha256, method.method_sha256, binding,
        candidates, comparators, actions, comparison_required=required)


def build_temporal_prefinal_packet(*, plan, method, manifest, confirmation, expected_manifest_sha256,
                                   expected_confirmation_receipt_sha256, expected_research_authority_sha256):
    """Only exact app-verified, already committed Confirmation facts belong here.

    Caller checks ledger custody separately. No held body/value/count is
    accepted by this packet builder, and passing a typed record alone grants
    no permission to score.
    """
    from .declarative_temporal_contracts import TemporalJudgeManifest, TemporalConfirmationReceipt
    method = validate_temporal_method(method)
    if (type(plan) is not TemporalFinalSplitPlan
            or type(manifest) is not TemporalJudgeManifest or type(confirmation) is not TemporalConfirmationReceipt
            or manifest.fixture_only is not True or confirmation.fixture_only is not True
            or confirmation.official_evaluation is not False
            or manifest.digest() != _pin(expected_manifest_sha256)
            or confirmation.receipt_sha256 != _pin(expected_confirmation_receipt_sha256)
            or manifest.authority_sha256 != _pin(expected_research_authority_sha256)
            or manifest.plan_sha256 != plan.plan_sha256 or manifest.method_sha256 != method.method_sha256
            or confirmation.manifest_sha256 != manifest.digest()
            or confirmation.authority_sha256 != manifest.authority_sha256
            or confirmation.method_sha256 != method.method_sha256
            or confirmation.model_sha256 != manifest.model_sha256
            or confirmation.rows != manifest.confirmation_rows or confirmation.metric_id != method.metric_id
            or confirmation.baseline_rule_id != method.comparison_rule_id
            or manifest.baseline_rule_id != method.comparison_rule_id
            or not _CANDIDATE_ID.fullmatch(manifest.candidate_id)
            or (manifest.baseline_id is not None and not _BASELINE_ID.fullmatch(manifest.baseline_id))
            or (manifest.baseline_id is None) != (method.comparison_rule_id is None)):
        raise ValueError("Require the exact temporal manifest, Confirmation and registered method.")
    passed = evaluate_temporal_criterion(method, confirmation.score, confirmation.baseline_score)
    if (confirmation.passed is not passed
            or confirmation.baseline_gain != (
                confirmation.baseline_score - confirmation.score if method.comparison_rule_id else None)):
        raise ValueError("Confirmation differs from independently recomputed registered criterion.")
    actions = (("evaluate_frozen",) if passed else ()) + ("hold", "report", "separate_study")
    candidates = (manifest.candidate_id,)
    baselines = (manifest.baseline_id,) if manifest.baseline_id is not None else ()
    public_plan = plan.model_dump(mode="json")
    public_plan.pop("rationale")
    payload = {"schema_version": "temporal-research-prefinal-context.v1", "registered_temporal_scope": public_plan,
        "registered_method": method.model_dump(mode="json"), "candidate_id": manifest.candidate_id,
        "baseline_id": manifest.baseline_id, "choices": list(actions),
        "confirmation_measurement": {"rows": confirmation.rows, "metric_id": confirmation.metric_id,
            "score": confirmation.score, "baseline_rule_id": confirmation.baseline_rule_id,
            "baseline_score": confirmation.baseline_score, "baseline_gain": confirmation.baseline_gain, "passed": passed},
        "fixture_only": True, "official_evaluation_performed": False}
    binding = canonical_sha256({"manifest_sha256": manifest.digest(),
        "confirmation_receipt_sha256": confirmation.receipt_sha256, "candidate_id": manifest.candidate_id,
        "baseline_id": manifest.baseline_id})
    return _packet("prefinal", payload, _PREFINAL_INSTRUCTION, _choice_schema(actions, candidates, baselines),
        "TemporalFinalChoice", manifest.authority_sha256, plan.plan_sha256, method.method_sha256, binding,
        candidates, baselines, actions, comparison_required=bool(baselines))


def _is_assessment_choice(packet):
    # The exception is a fixed public sentence in the app's own choice
    # instruction, not a general relaxed model-design or response guard.
    ctx = packet.role_context
    return ((packet.phase == "freeze" and (ctx.role, ctx.schema_name) == ("model_design", "TemporalFreezeChoice")
             and ctx.messages[0] == ("system", _FREEZE_INSTRUCTION))
            or (packet.phase == "prefinal" and (ctx.role, ctx.schema_name) == ("pre_holdout_decision", "TemporalFinalChoice")
                and ctx.messages[0] == ("system", _PREFINAL_INSTRUCTION)))


def decode_temporal_choice(packet, raw_response):
    if type(packet) is not TemporalResearchPacket or packet.phase not in {"freeze", "prefinal"}:
        raise ValueError("Require exact temporal assessment choice packet.")
    try:
        choice = TemporalAssessmentChoice.model_validate(_decode(raw_response, packet.role_context.messages[0][1],
            assessment_choice=_is_assessment_choice(packet)))
    except TemporalResearchRejected:
        raise
    except (ValueError, TypeError):
        raise TemporalResearchRejected("temporal_invalid_choice") from None
    if choice.action not in packet.available_actions:
        raise TemporalResearchRejected("temporal_invalid_choice")
    if packet.phase == "freeze":
        if choice.action == "freeze_for_confirmation":
            if (choice.candidate_id not in packet.candidate_ids
                    or packet.comparison_required and choice.baseline_id not in packet.baseline_ids
                    or not packet.comparison_required and choice.baseline_id is not None):
                raise TemporalResearchRejected("temporal_invalid_choice")
        elif choice.candidate_id is not None or choice.baseline_id is not None:
            raise TemporalResearchRejected("temporal_invalid_choice")
    elif (choice.candidate_id != packet.candidate_ids[0]
          or choice.baseline_id != (packet.baseline_ids[0] if packet.baseline_ids else None)):
        raise TemporalResearchRejected("temporal_invalid_choice")
    return {"schema_version": "temporal-assessment-choice.v1", "phase": packet.phase,
        "authority_sha256": packet.authority_sha256, "choice_binding_sha256": packet.choice_binding_sha256,
        "request_sha256": packet.digest(), "raw_response_sha256": sha256(raw_response.encode()),
        "decision": choice.model_dump(mode="json"), "provider_verified": False, "official_access_authorized": False}


@dataclass(frozen=True, repr=False)
class TemporalRelayEvidence:
    request_json: bytes
    response_json: bytes
    diagnostic_json: bytes

    def __post_init__(self):
        for raw, maximum in ((self.request_json, 2_000_000),
                             (self.response_json, 6*MAX_TEMPORAL_ROLE_RESPONSE_BYTES+4096),
                             (self.diagnostic_json, 16_384)):
            if type(raw) is not bytes or not 0 < len(raw) <= maximum:
                raise ValueError("Require exact bounded immutable temporal relay bytes.")

    def digest(self):
        return canonical_sha256({"request_file_sha256": sha256(self.request_json),
            "response_file_sha256": sha256(self.response_json), "diagnostic_file_sha256": sha256(self.diagnostic_json)})


@dataclass(frozen=True, repr=False)
class TemporalRoleEvidence:
    """Exact role response and app/relay commitment, not provider attestation."""
    relay: TemporalRelayEvidence
    _receipt_json: bytes
    _response_json: bytes

    @property
    def receipt(self):
        return _llm_json.loads(self._receipt_json)

    @property
    def response(self):
        return _llm_json.loads(self._response_json)

    @property
    def role_evidence_sha256(self):
        return sha256(self._receipt_json)


@dataclass(frozen=True, repr=False)
class TemporalChoiceEvidence:
    relay: TemporalRelayEvidence
    _choice_json: bytes

    @property
    def choice(self):
        return _llm_json.loads(self._choice_json)

    @property
    def decision(self):
        return self.choice["decision"]

    @property
    def request_sha256(self):
        return self.choice["request_sha256"]

    @property
    def choice_sha256(self):
        return sha256(self._choice_json)

    @property
    def relay_evidence_sha256(self):
        return self.relay.digest()

    @property
    def role_evidence_sha256(self):
        return canonical_sha256({"choice_sha256": self.choice_sha256, "relay_evidence_sha256": self.relay_evidence_sha256})


def _verify_relay(packet, relay, *, expected_model, expected_effort, allow_method_schema_rejection=False):
    """Reconstruct the exact app messages and verify the settled relay files."""
    if type(packet) is not TemporalResearchPacket or type(relay) is not TemporalRelayEvidence:
        raise TemporalResearchRejected("temporal_relay_evidence_invalid")
    try:
        if (type(expected_model) is not str or expected_model.lower().startswith("sk-")
                or expected_model == "codex-default"
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", expected_model)
                or type(expected_effort) is not str or expected_effort not in CODEX_EFFORTS):
            raise ValueError("Invalid exact relay configuration.")
        request, response, diagnostic = map(_llm_json.loads,
            (relay.request_json, relay.response_json, relay.diagnostic_json))
        if any(type(doc) is not dict for doc in (request, response, diagnostic)):
            raise ValueError("Invalid relay envelope.")
        request_id = request.get("request_id")
        if type(request_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", request_id):
            raise ValueError("Invalid request identity.")
        ctx = packet.role_context
        prompt = "\n\n".join(_prompt_message(role, text, ctx.schema_name) for role, text in ctx.messages)
        wire = wire_schema_json(ctx, prompt)
        body = {"request_id": request_id, "role": ctx.role, "schema_name": ctx.schema_name,
            "requested_model": expected_model, "requested_effort": expected_effort,
            "messages": [list(m) for m in ctx.messages], "schema_json": wire,
            "agent_message": prompt+"\n\n<output_schema>\n"+wire+"\n</output_schema>",
            "relay_scope": "temporal_research_only", "temporal_research_authority_sha256": packet.authority_sha256}
        request_hash = sha256(json_bytes(body))
        raw = response.get("raw_response")
        if (json_bytes(request) != json_bytes({**body, "request_sha256": request_hash})
                or type(raw) is not str or not raw.strip() or len(raw.encode()) > MAX_TEMPORAL_ROLE_RESPONSE_BYTES
                or response != {"request_id": request_id, "request_sha256": request_hash, "raw_response": raw}):
            raise ValueError("Temporal research relay differs from exact app packet.")
        status = _schema_status(raw, wire)
        if status not in {"schema_valid", "invalid_json", "schema_invalid"}:
            raise ValueError("Could not verify temporal research schema result.")
        diag = {"request_sha256": request_hash, "response_sha256": sha256(raw.encode()),
            "temporal_research_authority_sha256": packet.authority_sha256, "relay_scope": "temporal_research_only",
            "relay_status": "raw_response_received", "schema_status": status,
            "research_response_eligible": status == "schema_valid", "provider_verified": False,
            "provider_request_id": None, "actual_model": None, "input_tokens": None, "output_tokens": None,
            "cost": None, "official_action_authorized": False, "source_access_authorized": False,
            "provider_authenticated_authority": False, "research_action_authorized": False}
        if json_bytes(diagnostic) != json_bytes(diag):
            raise ValueError("Temporal research diagnostic differs.")
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise TemporalResearchRejected("temporal_relay_evidence_invalid") from None
    try:
        try:
            content = _llm_json.loads(raw)
        except ValueError:
            content = {"rejected_response": raw}
        validate_output(content, packet.role_context.messages[0][1],
                        allow_assessment_capability_quote=_is_assessment_choice(packet))
        if _URL.search(canonical_json(content)):
            raise ValueError("A role cannot provide a source locator.")
    except (ValueError, TypeError, RecursionError):
        raise TemporalResearchRejected("temporal_role_boundary_violation") from None
    if status != "schema_valid" and not (packet.phase == "method" and allow_method_schema_rejection):
        raise TemporalResearchRejected("temporal_invalid_role_response")
    return status, raw


def verify_temporal_choice_evidence(packet, relay, *, expected_model, expected_effort):
    _, raw = _verify_relay(packet, relay, expected_model=expected_model, expected_effort=expected_effort)
    return TemporalChoiceEvidence(relay, json_bytes(decode_temporal_choice(packet, raw)))


def _role_evidence(packet, relay, raw, decoded, *, expected_model, expected_effort):
    method_sha = canonical_sha256(decoded["method"]) if packet.phase == "method" and decoded.get("method") is not None else packet.method_sha256
    return TemporalRoleEvidence(relay, json_bytes({"schema_version": "temporal-research-role-evidence.v1",
        "phase": packet.phase, "authority_sha256": packet.authority_sha256, "plan_sha256": packet.plan_sha256,
        "method_sha256": method_sha, "request_sha256": packet.digest(),
        "raw_response_sha256": sha256(raw.encode()), "response_sha256": canonical_sha256(decoded),
        "relay_evidence_sha256": relay.digest(), "requested_model": expected_model, "requested_effort": expected_effort,
        "provider_verified": False, "official_access_authorized": False, "source_access_authorized": False,
        "input_tokens": None, "output_tokens": None, "cost": None}), json_bytes(decoded))


@dataclass(frozen=True, repr=False)
class TemporalResearchResult:
    """Private fixture-only research outcome; no fitted model or evaluation grant."""

    status: str
    method: TemporalResearchMethod | None
    method_evidence: TemporalRoleEvidence | None
    measurements: tuple
    search_evidence_sha256: str | None
    freeze_choice: TemporalChoiceEvidence | None
    selected_model: object | None
    selected_baseline: object | None
    _attempts_json: tuple[bytes, ...]

    @property
    def attempts(self):
        return tuple(_llm_json.loads(data) for data in self._attempts_json)


def _transport_identity(transport, authority):
    from harness.broker.dot_temporal_research_transport import DotTemporalResearchTransport
    if type(transport) is not DotTemporalResearchTransport:
        raise ValueError("Require the dedicated temporal research relay.")
    spec = transport.run_spec()
    if (spec.get("provider") != "dot-temporal-research-mailbox"
            or spec.get("relay_scope") != "temporal_research_only"
            or spec.get("temporal_research_authority_sha256") != _pin(authority)
            or spec.get("provider_verified") is not False
            or spec.get("source_access_authorized") is not False
            or spec.get("official_action_authorized") is not False):
        raise ValueError("Temporal research relay differs from exact host scope.")
    return spec["model"], spec["reasoning_effort"]


def _settled_relay(transport, packet, response, expected_model, expected_effort, *, allow_method_rejection=False):
    if response.status == "completed":
        raw_output = response.output
    elif (allow_method_rejection and response.status == "rejected"
            and transport.method_rejection in {"schema_invalid", "invalid_json"}):
        raw_output = None
    else:
        raise TemporalResearchRejected("temporal_transport_failed")
    try:
        relay = TemporalRelayEvidence(*transport.relay_evidence(packet.role_context, raw_output))
    except Exception:
        raise TemporalResearchRejected("temporal_relay_evidence_invalid") from None
    status, raw = _verify_relay(packet, relay, expected_model=expected_model, expected_effort=expected_effort,
        allow_method_schema_rejection=allow_method_rejection)
    if ((response.status == "completed") != (status == "schema_valid")
            or (status == "schema_valid" and raw != raw_output)):
        raise TemporalResearchRejected("temporal_relay_evidence_invalid")
    return relay, status, raw


def run_temporal_research(transport, *, plan, descriptor, search_release, accepted_goal, expected_plan_sha256,
                          expected_receipt_sha256, expected_research_authority_sha256,
                          method_locks=None, max_search_turns, fixture_only):
    """Run bounded app-owned Search + explicit freeze *selection*, not fitting
    the frozen model or evaluating Confirmation/final data.

    The trusted host independently verifies fixture custody and the already
    admitted plan/release. This function is inactive without that caller; it
    accepts only the exact dedicated relay and explicitly fixture-only scope.
    """
    from .declarative_temporal_numeric import (
        TemporalSearchRelease, measure_temporal_search, measure_temporal_baseline, validate_temporal_search_release,
    )
    from .declarative_temporal_receipt import TemporalDevReceipt

    if (fixture_only is not True or type(max_search_turns) is not int
            or not 1 <= max_search_turns <= MAX_TEMPORAL_SEARCH_TURNS):
        raise ValueError("Require explicit bounded fixture-only temporal research.")
    authority = _pin(expected_research_authority_sha256)
    requested_model, requested_effort = _transport_identity(transport, authority)
    if (type(plan) is not TemporalFinalSplitPlan or type(descriptor) is not TemporalPublisherDescriptor
            or type(search_release) is not TemporalSearchRelease
            or type(search_release.dev_receipt) is not TemporalDevReceipt
            or plan.plan_sha256 != _pin(expected_plan_sha256)
            or search_release.dev_receipt.receipt_sha256 != _pin(expected_receipt_sha256)
            or search_release.dev_receipt.plan_sha256 != plan.plan_sha256
            or search_release.dev_receipt.descriptor_sha256 != descriptor.descriptor_sha256):
        raise ValueError("Require exact admitted temporal plan and Search-only release.")
    plan = validate_temporal_plan_against_descriptor(plan, descriptor)
    measurements, attempts, failures, attempted = [], [], [], set()
    method = method_evidence = freeze_choice = selected_model = selected_baseline = search_evidence = None

    def result(status):
        return TemporalResearchResult(status, method, method_evidence, tuple(measurements),
            search_evidence, freeze_choice, selected_model, selected_baseline, tuple(json_bytes(x) for x in attempts))

    def available(reserve):
        return transport.remaining_calls > reserve and transport.remaining_seconds > 0

    def log(packet, relay=None, raw=None, *, outcome, error=None, evidence=None, measurement=None):
        record = {"phase": packet.phase, "request_sha256": packet.digest(), "outcome": outcome,
                  "error": error, "relay_evidence_sha256": relay.digest() if relay is not None else None,
                  "raw_response_sha256": sha256(raw.encode()) if raw is not None else None,
                  "role_evidence_sha256": evidence.role_evidence_sha256 if evidence is not None else None,
                  "measurement_sha256": measurement.measurement_sha256 if measurement is not None else None}
        attempts.append(record)

    previous = None
    for ordinal in range(1, MAX_TEMPORAL_METHOD_ATTEMPTS+1):
        if not available(3):
            return result("research_budget_exhausted")
        packet = build_temporal_method_packet(plan=plan, descriptor=descriptor, accepted_goal=accepted_goal,
            expected_plan_sha256=expected_plan_sha256, expected_research_authority_sha256=authority,
            method_locks=method_locks, attempt_ordinal=ordinal, previous_validation_error=previous)
        response = transport.send(packet.role_context)
        try:
            relay, status, raw = _settled_relay(transport, packet, response, requested_model, requested_effort,
                                                allow_method_rejection=True)
        except TemporalResearchRejected as exc:
            log(packet, outcome="stopped", error=exc.code)
            return result("transport_failed")
        if status != "schema_valid":
            previous = "temporal_invalid_method_wire"
            log(packet, relay, raw, outcome="rejected", error=previous)
            continue
        try:
            proposal = decode_temporal_method_proposal(packet, raw, method_locks=method_locks)
        except TemporalResearchRejected as exc:
            if exc.code not in _METHOD_FAILURES:
                log(packet, relay, raw, outcome="stopped", error=exc.code)
                return result("method_invalid")
            previous = exc.code
            log(packet, relay, raw, outcome="rejected", error=previous)
            continue
        method_evidence = _role_evidence(packet, relay, raw, proposal.model_dump(mode="json"),
            expected_model=requested_model, expected_effort=requested_effort)
        log(packet, relay, raw, outcome=proposal.action, evidence=method_evidence)
        if proposal.method is None:
            return result("method_deferred")
        method = proposal.method
        break
    if method is None:
        return result("method_invalid")

    pins = {"expected_dev_receipt_sha256": expected_receipt_sha256, "expected_plan_sha256": expected_plan_sha256,
            "expected_method_sha256": method.method_sha256, "expected_authority_sha256": authority}
    try:
        validate_temporal_search_release(search_release, plan, method, **pins)
    except ValueError:
        return result("search_release_invalid")

    finish = None
    for ordinal in range(max_search_turns):
        if not available(2):
            return result("research_budget_exhausted")
        packet = build_temporal_search_packet(plan=plan, descriptor=descriptor, method=method, accepted_goal=accepted_goal,
            measurements=tuple(measurements), expected_receipt_sha256=expected_receipt_sha256,
            expected_research_authority_sha256=authority, remaining_turns=max_search_turns-ordinal, feedback=tuple(failures))
        response = transport.send(packet.role_context)
        try:
            relay, _, raw = _settled_relay(transport, packet, response, requested_model, requested_effort)
        except TemporalResearchRejected as exc:
            log(packet, outcome="stopped", error=exc.code)
            return result("transport_failed")
        try:
            turn, experiment = decode_temporal_search_turn(packet, raw, plan=plan, method=method)
        except TemporalResearchRejected as exc:
            if exc.code == "temporal_role_boundary_violation":
                log(packet, relay, raw, outcome="stopped", error=exc.code)
                return result("transport_failed")
            failures.append("temporal_invalid_search_turn")
            log(packet, relay, raw, outcome="rejected", error=failures[-1])
            continue
        evidence = _role_evidence(packet, relay, raw, turn.model_dump(mode="json"),
            expected_model=requested_model, expected_effort=requested_effort)
        if experiment is not None:
            experiment_sha = canonical_sha256(experiment)
            if experiment_sha in attempted:
                failures.append("temporal_experiment_already_attempted")
                log(packet, relay, raw, outcome="rejected", error=failures[-1], evidence=evidence)
                continue
            attempted.add(experiment_sha)
            action = {"action": turn.action, "experiment": experiment}
            measure = measure_temporal_baseline if turn.action == "measure_baseline" else measure_temporal_search
            try:
                measured = measure(json_bytes(action), search_release, plan, method, **pins)
                if measured.experiment_sha256 != experiment_sha or measured.action_sha256 != canonical_sha256(action):
                    raise ValueError("Measurement does not bind the requested experiment.")
                _measurement_facts((measured,), plan=plan, method=method, receipt_sha256=expected_receipt_sha256,
                                   authority_sha256=authority)
            except ValueError:
                failures.append("temporal_measurement_failed")
                log(packet, relay, raw, outcome="failed", error=failures[-1], evidence=evidence)
                continue
            measurements.append(measured)
            log(packet, relay, raw, outcome="measured", evidence=evidence, measurement=measured)
        elif turn.action == "finish_search_for_assessment":
            if (not any(m.measurement_kind == "model" for m in measurements)
                    or method.comparison_rule_id is not None
                       and not any(m.measurement_kind == "baseline" for m in measurements)):
                failures.append("temporal_finish_missing_evidence")
                log(packet, relay, raw, outcome="rejected", error=failures[-1], evidence=evidence)
                continue
            finish = evidence
            log(packet, relay, raw, outcome="search_finished", evidence=evidence)
            break
        else:
            log(packet, relay, raw, outcome=turn.action, evidence=evidence)
            return result("search_reported" if turn.action == "report_dev_results" else "needs_enrichment")
    if finish is None:
        return result("research_budget_exhausted")
    search_evidence = canonical_sha256({"schema_version": "temporal-search-evidence.v1",
        "plan_sha256": plan.plan_sha256, "method_sha256": method.method_sha256, "dev_receipt_sha256": expected_receipt_sha256,
        "authority_sha256": authority, "method_evidence_sha256": method_evidence.role_evidence_sha256,
        "finish_evidence_sha256": finish.role_evidence_sha256,
        "attempts": attempts, "measurements": [m.measurement_sha256 for m in measurements]})
    if not available(1):
        return result("research_budget_exhausted")
    packet = build_temporal_freeze_packet(plan=plan, descriptor=descriptor, method=method, accepted_goal=accepted_goal,
        measurements=tuple(measurements), expected_receipt_sha256=expected_receipt_sha256,
        expected_research_authority_sha256=authority, search_finish_evidence_sha256=finish.role_evidence_sha256,
        search_evidence_sha256=search_evidence)
    response = transport.send(packet.role_context)
    try:
        relay, _, raw = _settled_relay(transport, packet, response, requested_model, requested_effort)
        freeze_choice = verify_temporal_choice_evidence(packet, relay, expected_model=requested_model, expected_effort=requested_effort)
    except TemporalResearchRejected as exc:
        log(packet, outcome="stopped", error=exc.code)
        return result("freeze_invalid")
    decision = freeze_choice.decision
    log(packet, relay, raw, outcome=decision["action"], evidence=freeze_choice)
    if decision["action"] != "freeze_for_confirmation":
        return result("freeze_held")
    selected_model = next(m for m in measurements if m.selection_id == decision["candidate_id"])
    selected_baseline = next((m for m in measurements if m.selection_id == decision["baseline_id"]), None)
    return result("freeze_selected")


def run_temporal_prefinal_choice(transport, *, plan, method, manifest, confirmation, expected_manifest_sha256,
                                expected_confirmation_receipt_sha256, expected_research_authority_sha256):
    """One exact LLM choice following committed Confirmation; no evaluation run.

    The evaluator/host checks the Confirmation ledger before supplying the
    typed receipt, and verifies the actual role evidence again before Final.
    """
    requested_model, requested_effort = _transport_identity(transport, expected_research_authority_sha256)
    if transport.remaining_calls < 1 or transport.remaining_seconds <= 0:
        return None
    packet = build_temporal_prefinal_packet(plan=plan, method=method, manifest=manifest, confirmation=confirmation,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_confirmation_receipt_sha256=expected_confirmation_receipt_sha256,
        expected_research_authority_sha256=expected_research_authority_sha256)
    response = transport.send(packet.role_context)
    try:
        relay, _, _ = _settled_relay(transport, packet, response, requested_model, requested_effort)
        return verify_temporal_choice_evidence(packet, relay, expected_model=requested_model, expected_effort=requested_effort)
    except TemporalResearchRejected:
        return None
