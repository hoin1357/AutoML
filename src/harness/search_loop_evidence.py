"""Small, factual handoff from verified Search context to a model-design turn.

Accept the host's projected ModelDesignContext, never the raw run, journal,
model output, confirmation report or holdout. Post-assessment advice has a
separate, receipt-verified input schema and must not enter this packet.
"""

import math
import re

from .broker.transport import TRANSPORT_STATUSES
from .model_lab.components.objectives import METRIC_REGISTRY

_BUNDLE_ID = re.compile(r"candidate-[0-9a-f]{24}")
_FOLD_ID = re.compile(r"fold-[1-9][0-9]{0,5}")
_SEARCH_PHASES = frozenset({
    "anchor_fit", "official_fit", "fold_evaluation", "baseline_scoring",
    "threshold_split", "threshold_calibration", "threshold_selection",
    "batch_mutation", "future_mutation", "repeatability_baseline", "training_boundary_mutation",
})
_FAILURE_CODES = frozenset({
    "action_budget_exhausted", "agreed_comparison_rule_not_measured",
    "agreed_comparison_rule_unavailable_in_assessment", "candidate_execution_failed", "candidate_evaluation_failed",
    "edit_must_match_original_source_exactly_once", "edits_must_not_overlap", "execution_contract_id_mismatch",
    "fallback_reason_required",
    "invalid_action_payload_fields_set_unused_to_null", "invalid_direct_features",
    "invalid_json_encoding", "invalid_python_syntax", "invalid_request_or_execution_failed",
    "invalid_response_shape", "response_not_object", "response_too_large", "output_policy_blocked",
    "no_registered_fallback_matches_selection", "no_registered_rule_evidence",
    "search_safety_check_failed", "security_policy_denied", "unknown_candidate_bundle", "unknown_component_id",
    "unknown_patch_parent_bundle", "use_edits_list_of_old_new_pairs_for_custom_parent", "workspace_execution_failed",
    "workspace_summary_too_large",
})
_REASONS = frozenset({
    "kitchen_timeout", "kitchen_timeout_or_resource_limit", "kitchen_response_too_large",
    "kitchen_worker_failed", "kitchen_sandbox_error",
})
_CAUSES = frozenset({"text_numeric_mismatch", "invalid_metric_type"})
_BUILTIN_BASELINES = frozenset({
    "constant", "mean", "median", "prior", "constant_mean", "constant_median", "class_prior", "constant_prior",
    "group_mean", "group_median", "group_prior", "majority_class", "joint_mean", "joint_median",
})
_BUDGET_KEYS = (
    "turns", "tokens", "candidates", "failed_attempts", "consecutive_failures", "screen_attempts",
    "inspect_turns", "explore_turns", "library_requests", "runtime_seconds",
)
_LIMITS = {"context_candidates": 24, "feedback": 8, "per_score_stage": 2, "failure_count": 3}


def _dict(value):
    return value if type(value) is dict else {}


def _bounded(value):
    return value if type(value) in (int, float) and -1e100 <= value <= 1e100 and math.isfinite(value) else None


def _name(value, approved):
    return value if type(value) is str and 0 < len(value) <= 96 and value in approved else None


def _match(value, pattern):
    return value if type(value) is str and pattern.fullmatch(value) else None


def _tail(value, count):
    return reversed(value[-count:]) if type(value) in (list, tuple) else ()


def _copy_numbers(result, source, mapping):
    for destination, name in mapping:
        if (value := _bounded(source.get(name))) is not None:
            result[destination] = value


def _scores(entries, stage, primary, worst, baselines):
    found = []
    for raw in _tail(entries, _LIMITS["context_candidates"]):
        row = _dict(raw)
        ident = _match(row.get("bundle_id"), _BUNDLE_ID)
        report = _dict(row.get(stage))
        if (not ident or row.get("evaluation_status") != "completed"
                or report.get("stage") != stage or report.get("primary_metric") != primary):
            continue
        metrics = _dict(report.get("metrics"))
        measurement = {"bundle_id": ident, "stage": stage}
        if stage == "search":
            _copy_numbers(measurement, metrics, (("primary_score", primary), ("baseline_gain", "baseline_gain")))
            if worst:
                _copy_numbers(measurement, metrics, (("worst_score", worst),))
            for field in ("leakage", "reproducibility"):
                if type(flag := _dict(report.get("gates")).get(field)) is bool:
                    measurement[field + "_passed"] = flag
            baseline = _name(report.get("strongest_baseline"), baselines)
            if baseline:
                _copy_numbers(measurement, _dict(_dict(report.get("baselines")).get(baseline)),
                              (("comparator_score", primary),))
                if "comparator_score" in measurement:
                    measurement["comparator_id"] = baseline
        else:
            _copy_numbers(measurement, report, (("primary_score", "primary_score"), ("baseline_gain", "gain"),
                                                 ("comparator_score", "baseline_score")))
            baseline = _name(report.get("strongest_baseline"), baselines)
            if baseline and "comparator_score" in measurement:
                measurement["comparator_id"] = baseline
        if "primary_score" in measurement:
            found.append(measurement)
        if len(found) == _LIMITS["per_score_stage"]:
            break
    return list(reversed(found))


def _failures(entries):
    found = []
    for raw in _tail(entries, _LIMITS["feedback"]):
        row = _dict(raw)
        phase = row.get("phase")
        if (row.get("status") not in ("rejected", "denied")
                or (phase is not None and _name(phase, _SEARCH_PHASES) is None)):
            continue
        transport = _name(row.get("transport_status"), TRANSPORT_STATUSES - {"completed"})
        code = _name(row.get("code"), _FAILURE_CODES)
        if not code and not transport:
            continue
        failure = {"code": code or "transport_" + transport}
        for name, value in (
            ("stage", "search_fit" if phase == "official_fit" else phase), ("bundle_id", _match(row.get("bundle_id"), _BUNDLE_ID)),
            ("fold_id", _match(row.get("fold_id"), _FOLD_ID)), ("transport_status", transport),
            ("reason", _name(row.get("reason_code"), _REASONS)),
            ("cause", _name(row.get("cause"), _CAUSES)),
            ("worker_mode", _name(row.get("worker_mode"), ("fit", "predict"))),
        ):
            if value is not None:
                failure[name] = value
        found.append(failure)
        if len(found) == _LIMITS["failure_count"]:
            break
    return list(reversed(found))


def search_loop_evidence(context, *, baseline_names=(), worst_metric=None, token_usage_known=True):
    """Bound the last observed measurements and interruptions, never choose a next action.

    Optional comparator identifiers must be host-registered; nothing is read from
    disk. Stage disagreement and missing/nonfinite observations are not scored.
    A null budget value means the host has no configured limit, not zero.
    """
    if type(context) is not dict or context.get("schema_version") != "model-design-context.v1":
        raise ValueError("Search evidence requires the projected model-design context.")
    focus = _dict(context.get("decision_focus"))
    objective = _dict(focus.get("objective"))
    primary = _name(objective.get("primary_metric"), METRIC_REGISTRY)
    if not primary:
        raise ValueError("Search evidence requires a registered primary metric.")
    legal_worst = {METRIC_REGISTRY[primary].worst_key(primary, legacy=legacy) for legacy in (True, False)}
    worst = _name(worst_metric, legal_worst)
    approved = _BUILTIN_BASELINES.union(baseline_names)
    remaining = _dict(context.get("remaining_budget"))
    available = {}
    for name in _BUDGET_KEYS:
        if name not in remaining or (name == "tokens" and token_usage_known is not True):
            continue
        value = remaining[name]
        if value is None or ((number := _bounded(value)) is not None and 0 <= number <= 2**53 - 1
                             and (name == "runtime_seconds" or type(number) is int)):
            available[name] = value
    facts = {
        "schema_version": "search-turn-evidence.v1", "phase": "search", "primary_metric": primary,
        "search_measurements": _scores(context.get("previous_candidates"), "search", primary, worst, approved),
        "screen_measurements": _scores(context.get("screened_candidates"), "quick_screen", primary, None, approved),
        "recent_failed_attempts": _failures(context.get("feedback")),
        "remaining_budget": available,
        "token_usage_status": "host_tracked" if token_usage_known is True else "unconfirmed",
    }
    if type(direction := objective.get("lower_is_better")) is bool:
        facts["lower_is_better"] = direction
    if worst:
        facts["worst_metric"] = worst
    rule = _dict(focus.get("strongest_simple_rule"))
    for observed, name_field, score_field in (
        ("strongest_comparator", "strongest_baseline", "primary_score"),
        ("rule_meeting_search_checks", "eligible_rule", "eligible_rule_score"),
    ):
        name = _name(rule.get(name_field), approved)
        value = _bounded(rule.get(score_field))
        if name and value is not None:
            facts[observed] = {"rule_id": name, "score": value}
    return facts
