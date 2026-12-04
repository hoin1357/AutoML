"""Explicit metadata projections: no observations or private evaluation reports."""

import math

from harness.broker.injection_guard import validate_output

from .. import components, referee
from ..kitchen import validate_extra_allowed_modules
from .policy import search_gate_results


BASE_ML_LIBRARIES = (
    "numpy", "pandas", "scipy", "sklearn", "lightgbm", "catboost", "xgboost", "statsmodels",
    "optuna", "statsforecast", "shap", "mapie", "category_encoders",
)
_CONTRACT_FIELDS = (
    "contract_id", "package_sha256", "agreement_sha256", "ontology_sha256", "task", "target_col",
    "decision_grain", "decision_time", "feature_cols", "history_feature_cols", "feature_available_on",
    "split_mode", "origin_col", "target_on_col", "available_on_col", "group_col", "row_id_col",
    "n_splits", "holdout_sha256", "rule_baselines", "categorical_rule_baselines",
    "miss_cost", "false_alarm_cost", "capacity", "classes", "seed", "final_fit_scope",
)


def _pick(value, fields):
    return {name: value[name] for name in fields if name in value}


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def safe_error(error: Exception) -> str:
    # Exception messages/tracebacks may contain raw rows, credentials or paths.
    import json
    from pydantic import ValidationError
    from harness.broker.injection_guard import InjectionBlocked

    if isinstance(error, SyntaxError):
        return "invalid_python_syntax"
    if isinstance(error, json.JSONDecodeError):
        return "invalid_json_encoding"
    if isinstance(error, InjectionBlocked):
        return "output_policy_blocked"
    if isinstance(error, KeyError):
        return "unknown_component_id"
    from ..kitchen import KitchenSecurityError, KitchenExecutionError
    if isinstance(error, KitchenSecurityError):
        return "security_policy_denied"
    if isinstance(error, KitchenExecutionError):
        return "candidate_execution_failed"
    if isinstance(error, ValidationError):
        if any("Action must contain exactly its required payload fields" in str(item.get("msg", ""))
               for item in error.errors()):
            return "invalid_action_payload_fields_set_unused_to_null"
        return "invalid_request_or_execution_failed"
    text = str(error)
    if text == "Execution contract mismatch.":
        return "execution_contract_id_mismatch"
    if text == "Unknown patch parent.":
        return "unknown_patch_parent_bundle"
    return "invalid_request_or_execution_failed"


def project_search_feedback(report, recipe):
    """Only scalar Search metrics with names derived from the locked recipe."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    if report.get("stage") != "search":
        raise ValueError("Only Search reports can enter design feedback.")
    primary, worst = referee._primary_metric(recipe), referee._worst_metric(recipe)
    names = {primary, worst, "baseline_gain"}
    names.update(referee.SECONDARY_GATES[recipe.task][gate][0] for gate in recipe.secondary_gates)
    metrics = {name: _number(report.get("metrics", {}).get(name)) for name in sorted(names)}
    gates = search_gate_results(report, recipe)
    lower = referee.lower_is_better(recipe.task)
    limits = {"mean": (primary, recipe.gate["mean_max" if lower else "mean_min"], lower),
              "worst": (worst, recipe.gate["worst_max" if lower else "worst_min"], lower),
              "min_gain": ("baseline_gain", recipe.gate["min_gain"], False)}
    for gate, limit in recipe.secondary_gates.items():
        metric, direction = referee.SECONDARY_GATES[recipe.task][gate]
        limits["secondary:" + gate] = (metric, limit, direction == "max")
    margins = {name: None if metrics[metric] is None else max(
        0., metrics[metric] - limit if is_lower else limit - metrics[metric])
        for name, (metric, limit, is_lower) in limits.items()}
    fold_ids = ({fold.fold_id for fold in recipe.folds} if recipe.chronological
                else {f"fold-{index}" for index in range(1, recipe.n_splits + 1)})
    return {"stage": "search", "primary_metric": primary, "metrics": metrics,
            "worst_fold": report.get("worst_fold") if report.get("worst_fold") in fold_ids else None,
            "gates": gates, "gate_shortfalls": margins, "search_qualified": all(gates.values()),
            "leakage_check": {"passed": gates["leakage"]},
            "reproducibility": {"passed": gates["reproducibility"]}}


def build_model_design_context(design_package, execution_contract, *, extra_allowed_modules=(),
                               inspected_components=(), candidates=(), remaining_budget=None,
                               feedback=(), system_instruction="") -> dict:
    """Build ModelDesignContext by field allowlists, never by copying artifacts."""
    package, contract = design_package, execution_contract
    ontology = package.ontology
    terms = package.agreement.get("decision_terms", package.agreement)
    summary = {"service_id": package.service_id, "service_name": package.service_name,
               "recommended_track": package.recommended_track, "decision_grain": package.decision_grain,
               "decision_time": package.decision_time,
               **{key: value for key, value in _pick(terms, ("action", "capacity", "miss_cost", "false_alarm_cost")).items()
                  if type(value) in (str, int, float, bool)}}
    entities = []
    for entity in ontology["entities"]:
        entry = _pick(entity, ("entity_id", "description", "grain", "status", "key"))
        entry["properties"] = [_pick(prop, ("name", "data_type", "meaning", "availability",
                                           "availability_basis", "role", "transformation"))
                               for prop in entity["properties"]]
        entities.append(entry)
    metadata = {"entities": entities,
                "relationships": [_pick(r, ("relationship_id", "from_entity", "to_entity", "meaning",
                                             "cardinality", "status", "temporal_condition"))
                                  for r in ontology.get("relationships", [])],
                "gaps": [_pick(g, ("gap_id", "description", "affected_entities", "blocks_tasks", "resolution",
                                   "required_columns", "required_timestamp_column", "expected_cadence"))
                         for g in ontology.get("gaps", [])],
                "actions": [_pick(a, ("action_id", "description", "entity_id", "required_properties", "kind",
                                      "blocked_by_gaps", "decision_time", "target_property"))
                            for a in ontology.get("actions", [])]}
    fixed = _pick(contract.model_dump(mode="json"), _CONTRACT_FIELDS)
    fixed["gate"] = _pick(contract.gate, ("mean_max", "worst_max", "mean_min", "worst_min", "min_gain"))
    fixed["secondary_gates"] = _pick(contract.secondary_gates, referee.SECONDARY_GATES[contract.task])
    fixed["folds"] = [_pick(f, ("fold_id", "train_end", "validation_start", "validation_end", "embargo_days"))
                      for f in contract.folds]
    context = {
        "schema_version": "model-design-context.v1", "consultation_agreement": summary,
        "ontology": metadata, "execution_contract": fixed,
        "libraries": {"base": list(BASE_ML_LIBRARIES),
                      "extra_allowed_modules": list(validate_extra_allowed_modules(extra_allowed_modules))},
        "components": [_pick(c, ("component_id", "category", "summary", "supported_tasks", "source_sha256"))
                       for c in components.list_components()],
        "inspected_components": [_pick(c, ("component_id", "source_sha256", "source_code", "example"))
                                 for c in inspected_components],
        "previous_candidates": [],
        "remaining_budget": _pick(remaining_budget or {}, ("turns", "candidates", "inspect_turns",
                                                           "library_requests", "runtime_seconds")),
        "feedback": [_pick(f, ("action", "status", "code")) for f in feedback],
    }
    from ..design_package import execution_contract_to_referee_recipe
    recipe = execution_contract_to_referee_recipe(contract)
    for candidate in candidates:
        entry = _pick(candidate, ("bundle_id", "source_sha256", "evaluation_status"))
        if "search" in candidate:
            entry["search"] = project_search_feedback(candidate["search"], recipe)
        context["previous_candidates"].append(entry)
    validate_output(context, system_instruction)
    return context
