"""Fixed design budgets and fail-closed Search promotion rules."""

import math

from pydantic import BaseModel, ConfigDict, Field

from .. import referee


class DesignBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    max_turns: int = Field(default=40, ge=0)
    max_candidates: int = Field(default=20, ge=0)  # Completed unique full Search evaluations only.
    max_failed_attempts: int = Field(default=30, ge=0)
    max_screen_attempts: int = Field(default=30, ge=0)
    max_inspect_turns: int = Field(default=20, ge=0)
    max_library_requests: int = Field(default=10, ge=0)
    max_runtime_seconds: float = Field(default=14400.0, gt=0)
    allow_library_install: bool = False
    approved_installable_packages: tuple[str, ...] = (
        "torch", "imbalanced-learn", "skrub", "prophet", "tabpfn", "neuralforecast", "mlforecast",
        "pygam", "ngboost", "scikit-optimize", "boruta", "tsfresh", "pyod",
        "optuna", "statsforecast", "shap", "mapie", "category-encoders",
    )


def search_gate_results(report: dict, recipe) -> dict[str, bool]:
    """Recompute gates from the fixed recipe; never trust an LLM's pass claim."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    metrics = report.get("metrics", {})
    primary, worst = referee._primary_metric(recipe), referee._worst_metric(recipe)

    def compare(name, limit, lower):
        value = metrics.get(name)
        return (type(value) in (int, float) and math.isfinite(value)
                and (value <= limit if lower else value >= limit))

    lower = referee.lower_is_better(recipe.task)
    results = {
        "leakage": report.get("leakage_check", {}).get("passed") is True,
        "reproducibility": report.get("reproducibility", {}).get("passed") is True,
        "mean": compare(primary, recipe.gate["mean_max" if lower else "mean_min"], lower),
        "worst": compare(worst, recipe.gate["worst_max" if lower else "worst_min"], lower),
        "min_gain": compare("baseline_gain", recipe.gate["min_gain"], False),
    }
    for gate, limit in recipe.secondary_gates.items():
        metric, direction = referee.SECONDARY_GATES[recipe.task][gate]
        results["secondary:" + gate] = compare(metric, limit, direction == "max")
    results["search"] = report.get("search_qualified") is True and report.get("stage") == "search"
    return results


def preserves_secondary_gates(previous: dict, proposed: dict, recipe) -> bool:
    before, after = search_gate_results(previous, recipe), search_gate_results(proposed, recipe)
    return all(after.get(name) is True for name, passed in before.items()
               if name.startswith("secondary:") and passed)


def select_final_candidate(candidates: list[dict], recipe) -> dict | None:
    """Return one eligible candidate; stable ties retain the earlier candidate."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    eligible = [candidate for candidate in candidates
                if candidate.get("evaluation_status") == "completed"
                and all(search_gate_results(candidate.get("search", {}), recipe).values())]
    return min(eligible, key=lambda c: referee._direction(
        recipe.task, c["search"]["metrics"][referee._primary_metric(recipe)]), default=None)
