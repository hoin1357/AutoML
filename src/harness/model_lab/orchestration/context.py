"""Explicit Search projections and bounded results from the isolated workspace."""

from functools import lru_cache
import math
import os
import re
import sys

from harness.broker.injection_guard import validate_output

from .. import _kitchen_sandbox as sandbox, components, kitchen, referee
from ..kitchen import validate_extra_allowed_modules
from .policy import search_gate_results


BASE_ML_LIBRARIES = (
    "numpy", "pandas", "scipy", "sklearn", "lightgbm", "catboost", "xgboost", "statsmodels",
    "optuna", "statsforecast", "shap", "mapie", "category_encoders",
)


@lru_cache(maxsize=8)
def _installed_base_libraries(backend_name, interpreter, distribution, probe):
    # Runtime identity is part of the key: switching WSL/Python/backend must not
    # reuse another worker's inventory. Cache immutable successful results only.
    return tuple(probe(BASE_ML_LIBRARIES))


def clear_runtime_inventory_cache():
    """Re-probe after a host package install, including a partially failed one."""
    _installed_base_libraries.cache_clear()


def _runtime_context():
    backend_name = "unavailable"
    installed, status = (), "unavailable"
    try:
        backend_name = sandbox.select_backend()
        interpreter = (sys.executable if backend_name == "windows_guarded" else
                       os.environ.get("HARNESS_KITCHEN_PYTHON", "/usr/bin/python3" if sys.platform == "win32"
                                      else sys.executable))
        installed = _installed_base_libraries(
            backend_name, interpreter, os.environ.get("HARNESS_KITCHEN_WSL_DISTRO"),
            sandbox.installed_runtime_modules,
        )
        status = "verified"
    except (sandbox.SandboxError, OSError):
        # An unavailable worker is not evidence of installed host libraries.
        # Do not cache failures, so the next context can retry after recovery.
        pass
    return {
        "max_source_bytes": kitchen._MAX_SOURCE_BYTES,
        "max_model_bytes": kitchen._MAX_MODEL_BYTES,
        "default_worker_timeout_seconds": kitchen.DEFAULT_WORKER_TIMEOUT_SECONDS,
        "backend_name": backend_name,
    }, list(installed), status


_CONTRACT_FIELDS = (
    "contract_id", "package_sha256", "agreement_sha256", "ontology_sha256", "task", "target_col",
    "decision_grain", "decision_time", "feature_cols", "history_feature_cols", "feature_available_on",
    "split_mode", "origin_col", "target_on_col", "available_on_col", "group_col", "row_id_col",
    "n_splits", "holdout_sha256", "rule_baselines", "categorical_rule_baselines",
    "miss_cost", "false_alarm_cost", "capacity", "classes", "seed", "final_fit_scope",
    "timeout", "history_max_origins", "history_policy", "timestamp_trust", "temporal_rule_baselines",
    "regression_large_shortfall_threshold", "prediction_spec",
)

_ERROR_TYPES = frozenset(('IndexError', 'KeyError', 'ValueError', 'TypeError', 'AttributeError',
                         'ZeroDivisionError', 'RuntimeError', 'ImportError', 'NameError',
                         'FloatingPointError', 'MemoryError', 'LinAlgError', 'NotFittedError',
                         'ValidationError', 'SyntaxError', 'KitchenSecurityError'))

# All scalar metrics emitted by the referee. Restrict names as well as values:
# an arbitrary dictionary key can itself be a raw category or a credential.
_METRIC_NAMES = {
    *referee.PRIMARY_METRIC.values(), *referee.WORST_METRIC.values(),
    *(metric for gates in referee.SECONDARY_GATES.values() for metric, _ in gates.values()),
    *referee.REGRESSION_SHORTFALL_METRICS,
    'baseline_gain', 'rmse', 'threshold', 'pr_auc', 'roc_auc', 'precision', 'recall', 'f1',
    'avg_decision_cost', 'cost_reduction_rate', 'macro_f1', 'accuracy', 'unit_capture',
    'zero_outcome_false_alerts', 'r2',
}
_METRIC_NAMES.update('worst_fold_' + name for name in tuple(_METRIC_NAMES))


def safe_error_fields(error, source=None):
    """Reconstruct frames from submitted code, never from an exception message."""
    from ..kitchen import _candidate_traceback
    from ..candidates.contracts import CandidateDesignTurn, PipelineSpec
    from pydantic import ValidationError
    name = getattr(error, 'candidate_error_type', None) or type(error).__name__
    result = {'error_type': name} if name in _ERROR_TYPES else {}
    if getattr(error, 'worker_mode', None) in ('fit', 'predict'):
        result['worker_mode'] = error.worker_mode
    trace = getattr(error, 'candidate_traceback', None)
    if source and type(trace) is str and name in _ERROR_TYPES:
        frames = [[int(line), function] for line, function in re.findall(
            r'^  File "candidate_pipeline\.py", line ([0-9]{1,6}), in ([A-Za-z_][A-Za-z_0-9]*|<\w+>)$',
            trace, re.MULTILINE)]
        if frames:
            try:
                result['traceback'] = _candidate_traceback(source, name, frames[:16])
            except ValueError:
                pass
    if isinstance(error, ValidationError):
        fields = set(CandidateDesignTurn.model_fields) | set(PipelineSpec.model_fields) | set(_CONTRACT_FIELDS)
        for item in error.errors(include_input=False, include_context=False):
            location = [part for part in item['loc'] if type(part) is str and part in fields]
            if location:
                result['contract_field'] = '.'.join(location[:3])
                break
    return result


def candidate_memory(bundle):
    turn = bundle.design['turn']
    entry = {name: getattr(bundle, name) for name in
             ('bundle_id', 'source_sha256', 'implementation_kind', 'family_id', 'parent_bundle_id')}
    entry.update(_pick(turn, ('hypothesis', 'target_weakness', 'expected_gain_note')))
    entry['source_code'] = bundle.source_code[:16384]
    if bundle.implementation_kind == 'compose':
        entry['design_summary'] = {'pipeline_spec': bundle.design['pipeline_spec']}
    elif bundle.implementation_kind == 'patch':
        entry['design_summary'] = {'patches': turn['patch']['patches']}
    else:
        entry['design_summary'] = {'reason': turn['custom']['reason'],
                                   'source_code': turn['custom']['source_code'][:16384]}
    validate_output(entry, '')
    return entry


def _metrics(value):
    # Metric names are static referee identifiers, never labels or row IDs.
    return {name: number for name, item in value.items()
            if name in _METRIC_NAMES
            and (number := _number(item)) is not None} if type(value) is dict else {}


def _diagnostics(value, fold_ids, classes, depth=0):
    """Explicit aggregate schema, including only registered class identities."""
    if depth > 6 or type(value) is not dict:
        return {}
    scalar_keys = {'mean_residual', 'upper_quartile_large_shortfall_count', 'miss_rate', 'false_alarm_rate',
                   'zero_outcome_origins', 'positive_outcome_origins', 'zero_outcome_false_alerts',
                   'count', 'mae', 'underprediction_rate', 'precision', 'recall', 'support',
                   'expected_calibration_error', 'lower', 'upper', 'mean_probability', 'observed_rate'}
    result = {key: number for key, item in value.items()
              if key in scalar_keys and (number := _number(item)) is not None}
    for key in ('class', 'actual', 'predicted'):
        if value.get(key) in classes:
            result[key] = value[key]
    if value.get('interval') in ('lower_quartile', 'middle_half', 'upper_quartile'):
        result['interval'] = value['interval']
    for key in ('target_quantile_bias', 'bins', 'classes', 'top_confusions'):
        if type(value.get(key)) is list:
            result[key] = [_diagnostics(item, fold_ids, classes, depth + 1) for item in value[key]]
    if type(value.get('calibration')) is dict:
        result['calibration'] = _diagnostics(value['calibration'], fold_ids, classes, depth + 1)
    matrix = value.get('confusion_matrix')
    size = len(classes)
    if (type(matrix) is list and 0 < len(matrix) == size
            and all(type(row) is list and len(row) == size
                    and all(type(x) is int and x >= 0 for x in row) for row in matrix)):
        result['confusion_matrix'] = matrix
    if type(value.get('by_fold')) is dict:
        result['by_fold'] = {key: _diagnostics(item, fold_ids, classes, depth + 1)
                             for key, item in value['by_fold'].items() if key in fold_ids}
    return result


def _pick(value, fields):
    return {name: value[name] for name in fields if name in value}


def _number(value):
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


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
    if text == "Unknown saved candidate bundle.":
        return "unknown_candidate_bundle"
    return "invalid_request_or_execution_failed"


def project_search_feedback(report, recipe):
    """Project Search aggregates only; private stages are rejected outright."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    if report.get("stage") != "search":
        raise ValueError("Only Search reports can enter design feedback.")
    primary, worst = referee._primary_metric(recipe), referee._worst_metric(recipe)
    names = {primary, worst, "baseline_gain"}
    names.update(referee.SECONDARY_GATES[recipe.task][gate][0] for gate in recipe.secondary_gates)
    metrics = {**{name: None for name in sorted(names)}, **_metrics(report.get('metrics', {}))}
    gates = search_gate_results(report, recipe)
    lower = referee.lower_is_better(recipe.task)
    limits = {"mean": (primary, recipe.gate["mean_max" if lower else "mean_min"], lower),
              "worst": (worst, recipe.gate["worst_max" if lower else "worst_min"], lower),
              "min_gain": ("baseline_gain", recipe.gate["min_gain"], False)}
    for gate, limit in recipe.secondary_gates.items():
        metric, direction = referee.SECONDARY_GATES[recipe.task][gate]
        limits["secondary:" + gate] = (metric, limit, direction == "max")
    margins = {name: None if metrics[metric] is None else _number(max(
        0., metrics[metric] - limit if is_lower else limit - metrics[metric]))
        for name, (metric, limit, is_lower) in limits.items()}
    fold_ids = ({fold.fold_id for fold in recipe.folds} if recipe.chronological
                else {f"fold-{index}" for index in range(1, recipe.n_splits + 1)})
    leakage = report.get('leakage_check', {})
    check_names = {'repeatability_baseline', 'future_mutation', 'batch_and_other_row_mutation',
                   'training_boundary_mutation', 'row_order_invariance', 'future_perturbation',
                   'future_addition', 'dataset_future_perturbation', 'batch_split', 'other_row_mutation'}
    subset_names = {'all_features', *(recipe.feature_subsets or {})}
    failures = []
    for check in leakage.get('checks', leakage.get('failed_checks', [])):
        if type(check) is not dict or check.get('passed') is True:
            continue
        safe = {key: check[key] for key, allowed in (('check', check_names), ('fold_id', fold_ids),
                                                    ('feature_subset', subset_names)) if check.get(key) in allowed}
        if type(check.get('model_state_equal')) is bool:
            safe['model_state_equal'] = check['model_state_equal']
        if 'check' in safe:
            failures.append(safe)
    from ..components.contracts import _training_diagnostics
    training = report.get('training_diagnostics', {})
    if type(training) is dict and 'by_fold' in training:
        training = {'by_fold': {key: _training_diagnostics(item) for key, item in training['by_fold'].items()
                                if key in fold_ids}}
    else:
        training = _training_diagnostics(training)
    baseline_names = _baseline_names(recipe)
    return {"stage": "search", "primary_metric": primary, "metrics": metrics,
            "worst_fold": report.get("worst_fold") if report.get("worst_fold") in fold_ids else None,
            "gates": gates, "gate_shortfalls": margins, "search_qualified": all(gates.values()),
            "leakage_check": {"passed": gates["leakage"], 'max_error': _number(leakage.get('max_error')),
                              'failed_checks': failures},
            "reproducibility": {"passed": gates["reproducibility"],
                                'max_error': _number(report.get('reproducibility', {}).get('max_error'))},
            'folds': [{'fold_id': fold['fold_id'], 'metrics': _metrics(fold.get('metrics', {})),
                       'strongest_baseline_metrics': _metrics(fold.get('strongest_baseline_metrics', {}))}
                      for fold in report.get('folds', []) if fold.get('fold_id') in fold_ids],
            'error_diagnostics': _diagnostics(report.get('error_diagnostics', {}), fold_ids, recipe.classes or ()),
            'strongest_baseline': report.get('strongest_baseline') if report.get('strongest_baseline') in baseline_names else None,
            'baselines': {key: _metrics(value) for key, value in report.get('baselines', {}).items() if key in baseline_names},
            'ablations': {key: _metrics(value) for key, value in report.get('ablations', {}).items() if key in subset_names},
            'training_diagnostics': training}


def _baseline_names(recipe):
    baseline_names = set(recipe.rule_baselines) | set(recipe.categorical_rule_baselines) | {
        'constant', 'mean', 'median', 'prior', 'constant_mean', 'constant_median', 'class_prior', 'constant_prior',
        'group_mean', 'group_median', 'group_prior', 'majority_class'}
    baseline_names.update(f'temporal:{name}' for name in recipe.temporal_rule_baselines)
    baseline_names.update(f'feature:{name}' for name in recipe.rule_baselines)
    baseline_names.update(f'category_{stat}:{name}' for name in recipe.categorical_rule_baselines
                          for stat in ('mean', 'median', 'prior'))
    return baseline_names


def project_quick_screen_feedback(report, recipe):
    """Allow only Search screening aggregates, never promotion claims or row arrays."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    if report.get("stage") != "quick_screen":
        raise ValueError("Only Search quick_screen reports can enter screening feedback.")
    fold_ids = ({fold.fold_id for fold in recipe.folds} if recipe.chronological
                else {f"fold-{index}" for index in range(1, recipe.n_splits + 1)})
    return {
        "stage": "quick_screen", "primary_metric": referee._primary_metric(recipe),
        **{name: _number(report.get(name)) for name in
           ("primary_score", "baseline_score", "gain", "elapsed_seconds")},
        "strongest_baseline": (report.get("strongest_baseline")
                               if report.get("strongest_baseline") in _baseline_names(recipe) else None),
        "metrics": _metrics(report.get("metrics", {})),
        "error_diagnostics": _diagnostics(report.get("error_diagnostics", {}), fold_ids, recipe.classes or ()),
        "folds": [{"fold_id": fold["fold_id"],
                   **{name: _number(fold.get(name)) for name in ("primary_score", "gain", "elapsed_seconds")},
                   "metrics": _metrics(fold.get("metrics", {})),
                   "error_diagnostics": _diagnostics(fold.get("error_diagnostics", {}), fold_ids, recipe.classes or ())}
                  for fold in report.get("folds", []) if fold.get("fold_id") in fold_ids],
    }


def build_search_data_profile(development_path, contract):
    """Compute aggregates locally after the referee's locked Search partition.

    Invalid/tiny synthetic inputs yield no data statistics. Never fall back to
    profiling unsplit development data when partitioning or validation fails.
    """
    import numpy as np
    import pandas as pd
    import hashlib
    from dataclasses import replace
    from pathlib import Path
    from ..design_package import execution_contract_to_referee_recipe

    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    try:
        content = Path(development_path).read_bytes()
        if hashlib.sha256(content).hexdigest() == recipe.holdout_sha256:
            return {'status': 'unavailable'}
        # The Search-only reader partitions BEFORE CSV dtype inference and
        # validation, so locked predictor/target values cannot affect this view.
        # Its static reservation is already applied; never partition it twice.
        search = referee._search_development(
            referee.prepare_frame(content, recipe, search_only=True),
            replace(recipe, confirmation_fraction=None),
        )
        if len(search) < 3:
            return {'status': 'unavailable'}
    except (ValueError, KeyError, OSError, TypeError):
        return {'status': 'unavailable'}

    def summary(series, target=False):
        values = pd.to_numeric(series, errors='coerce')
        values = values[np.isfinite(values)]
        if not len(values):
            return {}
        stats = {'mean': float(values.mean()), 'std': float(values.std(ddof=0))}
        percentiles = (10, 25, 50, 75, 90) if target else (10, 50, 90)
        stats.update({f'p{p}': float(values.quantile(p / 100)) for p in percentiles})
        if target:
            stats.update(min=float(values.min()), max=float(values.max()), skew=float(values.skew()))
        return {key: value for key, value in stats.items() if math.isfinite(value)}

    profile = {'search_rows': len(search), 'fold_row_counts': [], 'features': {}}
    try:
        profile['fold_row_counts'] = [{'fold_id': fold.fold_id, 'train_rows': len(fold.train),
                                       'val_rows': len(fold.evaluation)} for fold in referee.make_folds(search, recipe)]
    except ValueError:
        pass  # Useful aggregate profile can exist even when a tiny fold cannot.
    target = search[contract.target_col]
    if contract.task == 'regression':
        profile['target_summary'] = summary(target, target=True)
    elif contract.task in ('binary', 'multiclass'):
        if contract.classes:
            profile['target_summary'] = {'class_proportions': {
                str(label): float(target.eq(label).mean()) for label in contract.classes}}
        else:
            profile['target_summary'] = {'class_counts': sorted(int(count) for count in target.value_counts())}
    for feature in contract.feature_cols:
        values = search[feature]
        kind = ('boolean' if pd.api.types.is_bool_dtype(values) else
                'numeric' if pd.api.types.is_numeric_dtype(values) else 'categorical')
        profile['features'][feature] = {'kind': kind, 'missing_rate': float(values.isna().mean()),
                                        'n_unique': int(values.nunique(dropna=True))}
        if kind == 'numeric':
            profile['features'][feature].update(summary(values))
    if recipe.chronological:
        origins = search[recipe.origin_col]
        profile.update(search_origin_span_days=float((origins.max() - origins.min()).total_seconds() / 86400),
                       distinct_origins=int(origins.nunique()))
    return profile


def build_model_design_context(design_package, execution_contract, *, extra_allowed_modules=(),
                               inspected_components=(), candidates=(), remaining_budget=None,
                               feedback=(), system_instruction="", search_data_profile=None,
                               screened_candidates=(), inspected_candidates=(),
                               workspace_results=(), workspace_files=()) -> dict:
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
    metadata = {"scope": ontology["scope"], "entities": entities,
                "observations": [_pick(o, ("observation_id", "topic", "summary", "evidence", "kind",
                                           "related_properties"))
                                 for o in ontology.get("observations", [])],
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
    runtime_limits, installed, installed_status = _runtime_context()
    context = {
        "schema_version": "model-design-context.v1", "consultation_agreement": summary,
        "ontology": metadata, "execution_contract": fixed,
        "runtime_limits": runtime_limits,
        "libraries": {"base": list(BASE_ML_LIBRARIES),
                      "installed": installed, "installed_status": installed_status,
                      "extra_allowed_modules": list(validate_extra_allowed_modules(extra_allowed_modules))},
        "components": [_pick(c, ("component_id", "category", "summary", "supported_tasks", "source_sha256",
                                 "parameter_schema", "required_libraries"))
                       for c in components.list_components()],
        "inspected_components": [_pick(c, ("component_id", "source_sha256", "source_code", "example"))
                                 for c in inspected_components],
        "previous_candidates": [],
        "screened_candidates": [],
        "inspected_candidates": [_pick(c, ("bundle_id", "source_sha256", "implementation_kind", "family_id",
                                          "parent_bundle_id", "hypothesis", "target_weakness", "expected_gain_note",
                                          "design_summary", "source_code")) for c in inspected_candidates],
        "remaining_budget": _pick(remaining_budget or {}, ("turns", "candidates", "inspect_turns",
                                                           "failed_attempts", "screen_attempts", "explore_turns",
                                                           "library_requests", "runtime_seconds")),
        "feedback": [_pick(f, ("action", "status", "code", "error_type", "worker_mode", "traceback", "contract_field")) for f in feedback],
        "workspace_results": list(workspace_results)[-8:],
        "workspace_files": list(workspace_files)[:200],
    }
    from ..design_package import execution_contract_to_referee_recipe
    recipe = execution_contract_to_referee_recipe(contract)
    for index, candidate in enumerate(candidates):
        entry = _pick(candidate, ("bundle_id", "source_sha256", "evaluation_status", 'implementation_kind',
                                  'family_id', 'parent_bundle_id', 'hypothesis', 'target_weakness',
                                  'expected_gain_note', 'design_summary'))
        if index >= len(candidates) - 2 and type(candidate.get('source_code')) is str:
            entry['source_code'] = candidate['source_code'][:16384]
        if "search" in candidate:
            entry["search"] = project_search_feedback(candidate["search"], recipe)
        context["previous_candidates"].append(entry)
    for candidate in screened_candidates:
        entry = _pick(candidate, ("bundle_id", "source_sha256", "evaluation_status", "implementation_kind",
                                  "family_id", "parent_bundle_id", "hypothesis", "target_weakness",
                                  "expected_gain_note", "design_summary"))
        if "quick_screen" in candidate:
            entry["quick_screen"] = project_quick_screen_feedback(candidate["quick_screen"], recipe)
        context["screened_candidates"].append(entry)
    if search_data_profile is not None:
        context['search_data_profile'] = search_data_profile
    validate_output(context, system_instruction)
    return context
