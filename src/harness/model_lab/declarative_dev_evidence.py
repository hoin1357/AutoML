"""Read-only display projection for the explicit DEV estimator capability.

Only completed, finite measured results are rendered. This is not a frozen
candidate, qualification, deployment, or authority to evaluate Holdout.
"""
from math import isclose, isfinite
import re

from harness.contracts.common import canonical_sha256
from .components.objectives import METRIC_REGISTRY


def measured_dev_rows(state: dict) -> list[dict]:
    if state.get("execution_kind") != "trusted_declarative_dev":
        return []
    rows = []
    seen = set()
    entries = state.get("declarative_measurements", [])
    run_binding = state.get("binding")
    if not isinstance(entries, list) or not isinstance(run_binding, dict):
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
                or value.get("estimator_id") not in ("linear_regularized", "hist_gbdt")
                or not isinstance(value.get("metric_id"), str) or value["metric_id"] not in METRIC_REGISTRY
                or type(value.get("minimize")) is not bool
                or type(value.get("fold_count")) is not int or not 2 <= value["fold_count"] <= 5
                or type(value.get("search_rows")) is not int or not 1 <= value["search_rows"] <= 20000):
            continue
        scores = value.get("fold_scores")
        if (not isinstance(scores, list) or len(scores) != value["fold_count"]
                or any(type(x) not in (float, int) or not isfinite(x) for x in [*scores, value.get("mean_score"), value.get("worst_score")])):
            continue
        if (not isclose(value["mean_score"], sum(scores)/len(scores), rel_tol=1e-10, abs_tol=1e-12)
                or not isclose(value["worst_score"], (max if value["minimize"] else min)(scores), rel_tol=1e-10, abs_tol=1e-12)):
            continue
        experiment = entry.get("experiment")
        if (not isinstance(experiment, dict) or experiment.get("estimator_id") != value["estimator_id"]
                or not isinstance(experiment.get("feature_cols"), list) or not isinstance(experiment.get("params"), dict)
                or any(not isinstance(k, str) or type(v) not in (int, float) or not isfinite(v)
                       for k, v in experiment["params"].items())
                or any(binding[f"{key}_sha256"] != run_binding.get(key)
                       for key in ("development", "contract", "recipe", "engine"))):
            continue
        try:
            if (entry.get("measurement_sha256") != canonical_sha256(value)
                    or binding["spec_sha256"] != canonical_sha256(experiment)
                    or ident != "decl-" + canonical_sha256(binding)[:24]):
                continue
        except (TypeError, ValueError):
            continue
        seen.add(ident)
        rows.append({"experiment_id": ident, "feature_count": len(experiment["feature_cols"]), "parameters": experiment["params"], **{key: value[key] for key in ("estimator_id", "metric_id", "minimize", "fold_count", "search_rows", "mean_score", "worst_score")}})
    return rows
