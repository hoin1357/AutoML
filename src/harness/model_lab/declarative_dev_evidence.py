"""Read-only display projection for the explicit DEV estimator capability.

Only completed, finite measured results are rendered. This is not a frozen
candidate, qualification, deployment, or authority to evaluate Holdout.
"""
from math import isclose, isfinite
import re

from harness.contracts.common import canonical_sha256
from .components.objectives import METRIC_REGISTRY
from .declarative_limits import MAX_FEATURES, MAX_ROWS


def measured_dev_rows(state: dict, *, include_transform_spec=False) -> list[dict]:
    if state.get("execution_kind") != "trusted_declarative_dev":
        return []
    rows = []
    seen = set()
    entries = state.get("declarative_measurements", [])
    run_binding = state.get("binding")
    if not isinstance(entries, list) or not isinstance(run_binding, dict):
        return []
    version = run_binding.get("feature_transform_version")
    if version is not None:
        from .orchestration.schema import STATIC_FEATURE_TRANSFORM
        types = state.get("transform_column_types")
        if (version != STATIC_FEATURE_TRANSFORM or type(types) is not dict
                or any(type(k) is not str or type(v) is not str for k, v in types.items())
                or canonical_sha256(types) != run_binding.get("transform_ontology")):
            return []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("evaluation_status") != "completed":
            continue
        ident, value, binding = entry.get("experiment_id"), entry.get("measurement"), entry.get("binding")
        if (not isinstance(ident, str) or not re.fullmatch(r"decl-[a-f0-9]{24}", ident) or ident in seen
                or not isinstance(value, dict) or not isinstance(binding, dict)
                or any(not isinstance(binding.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", binding[key])
                       for key in ("development_sha256", "contract_sha256", "recipe_sha256", "engine_sha256", "spec_sha256"))):
            continue
        if (value.get("status") != "DEV_SEARCH_MEASURED" or value.get("official_evaluation") is not False
                or value.get("execution_kind") != "trusted_declarative_dev"
                or not isinstance(value.get("metric_id"), str) or value["metric_id"] not in METRIC_REGISTRY
                or type(value.get("minimize")) is not bool
                or type(value.get("fold_count")) is not int or not 2 <= value["fold_count"] <= 5
                or type(value.get("search_rows")) is not int or not 1 <= value["search_rows"] <= MAX_ROWS):
            continue
        scores = value.get("fold_scores")
        if (not isinstance(scores, list) or len(scores) != value["fold_count"]
                or any(type(x) not in (float, int) or not isfinite(x) for x in [*scores, value.get("mean_score"), value.get("worst_score")])):
            continue
        if (not isclose(value["mean_score"], sum(scores)/len(scores), rel_tol=1e-10, abs_tol=1e-12)
                or not isclose(value["worst_score"], (max if value["minimize"] else min)(scores), rel_tol=1e-10, abs_tol=1e-12)):
            continue
        experiment = entry.get("experiment")
        if (not isinstance(experiment, dict)
                or any(binding[f"{key}_sha256"] != run_binding.get(key)
                       for key in ("development", "contract", "recipe", "engine"))):
            continue
        kind = value.get("measurement_kind", "model")
        if kind == "baseline":
            rid = value.get("rule_id")
            if (entry.get("action") != "measure_baseline" or rid not in {"majority_class", "class_prior", "constant_mean", "constant_median"}
                    or experiment != {"rule_id": rid} or value.get("estimator_id") is not None):
                continue
            descriptor = {"measurement_kind": "baseline", "rule_id": rid, "feature_count": 0, "parameters": {}}
        elif kind == "model":
            if (value.get("estimator_id") not in ("linear_regularized", "hist_gbdt")
                    or experiment.get("estimator_id") != value["estimator_id"]
                    or not isinstance(experiment.get("feature_cols"), list) or not 1 <= len(experiment["feature_cols"]) <= MAX_FEATURES
                    or not isinstance(experiment.get("params"), dict)
                    or any(not isinstance(k, str) or type(v) not in (int, float) or not isfinite(v)
                           for k, v in experiment["params"].items())):
                continue
            descriptor = {"measurement_kind": "model", "estimator_id": value["estimator_id"],
                          "feature_count": len(experiment["feature_cols"]), "parameters": experiment["params"]}
            # Both the same estimator and the same parameter map can represent
            # two different fits. Only show the actual requested, measured
            # loss; never reconstruct it from the evaluation metric. Preserve
            # old objective-less display rows without offering them to freeze.
            if value["metric_id"] in ("mae", "rmse"):
                if include_transform_spec or "objective" in experiment or "training_objective" in value:
                    from .declarative_dev import training_objectives
                    loss = experiment.get("objective")
                    if (loss not in training_objectives("regression", value["estimator_id"])
                            or value.get("training_objective") != loss):
                        continue
                    descriptor["training_objective"] = loss
            elif (experiment.get("objective") in ("mse", "mae")
                  or value.get("training_objective") in ("mse", "mae")):
                continue
            elif (not include_transform_spec and experiment.get("objective") == "logloss"
                  and value.get("training_objective") == "logloss"):
                # The singleton classification loss remains unambiguous in
                # freeze choices; expose its verified identity in DEV views.
                descriptor["training_objective"] = "logloss"
            if version is not None:
                from .orchestration.schema import decode_declarative_assessment_search_turn
                try:
                    verified = decode_declarative_assessment_search_turn(
                        {"action": entry.get("action"), "experiment": experiment, "reason": None,
                         "recommended_bundle_id": None, "missing_signals": None},
                        feature_transform_version=version, column_types=types)
                except (ValueError, TypeError):
                    continue
                if (entry.get("action") not in {"submit_candidate", "screen_candidate"}
                        or value.get("feature_transform_version") != version
                        or value.get("preprocessing_sha256") != canonical_sha256(experiment["preprocessing"])
                        or verified["experiment"] != experiment):
                    continue
                if include_transform_spec:
                    descriptor["experiment"] = experiment
            elif "preprocessing" in experiment:
                continue
        else:
            continue
        # These optional receipts were introduced on later engine versions. A
        # legacy model measurement is still displayable; new rows must match
        # the same class ordering and exact Search fold membership.
        if any(binding.get(key + "_sha256") != run_binding.get(key)
               or value.get(key + "_sha256") != run_binding.get(key)
               for key in ("class_resolution", "search_folds")):
            continue
        if kind == "baseline" and not isinstance(run_binding.get("search_folds"), str):
            continue
        try:
            if (entry.get("measurement_sha256") != canonical_sha256(value)
                    or binding["spec_sha256"] != canonical_sha256(experiment)
                    or ident != "decl-" + canonical_sha256(binding)[:24]):
                continue
            if run_binding.get("class_resolution") is not None and (
                canonical_sha256(state.get("class_resolution")) != run_binding["class_resolution"]
                or value.get("class_count") != len((state.get("class_resolution") or {}).get("classes", []))):
                continue
        except (TypeError, ValueError):
            continue
        seen.add(ident)
        rows.append({"experiment_id": ident, **descriptor, **{key: value[key] for key in ("metric_id", "minimize", "fold_count", "search_rows", "mean_score", "worst_score")}})
    return rows
