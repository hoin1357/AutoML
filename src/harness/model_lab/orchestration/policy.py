"""Optional design budgets and fail-closed Search promotion rules."""

from dataclasses import dataclass
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from .. import referee
from .._referee_metrics import directed_score, objective_for

ResearchMode = Literal["guided", "team", "legacy"]
RESEARCH_DECISION_POLICY = "llm_owned_v1"


class DesignBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    research_mode: ResearchMode = "guided"
    max_turns: int | None = Field(default=None, ge=0)
    max_candidates: int | None = Field(default=None, ge=0)  # Completed full Search evaluations only.
    max_failed_attempts: int | None = Field(default=None, ge=0)
    max_screen_attempts: int | None = Field(default=None, ge=0)
    max_inspect_turns: int | None = Field(default=None, ge=0)
    max_explore_turns: int | None = Field(default=None, ge=0)
    max_consecutive_failures: int = Field(default=8, gt=0)
    # Decode older configurations; neither field grants the controller authority to select.
    near_tie_tolerance_ratio: float = Field(default=0.015, ge=0.0, le=0.2)
    max_library_requests: int = Field(default=10, ge=0)
    max_runtime_seconds: float | None = Field(default=86_400, gt=0)
    max_tokens: int | None = Field(default=1_000_000, ge=0)
    reserve_finalization: bool = False  # Studio budgets also cover the work after model design.
    challenge_early_promote: bool = False
    search_only: bool = False
    allow_library_install: bool = True
    approved_installable_packages: tuple[str, ...] = (
        "torch", "imbalanced-learn", "skrub", "prophet", "tabpfn", "neuralforecast", "mlforecast",
        "pygam", "ngboost", "scikit-optimize", "boruta", "tsfresh", "pyod",
        "optuna", "statsforecast", "shap", "mapie", "category-encoders",
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Existing CLI runs retain their original budget and resume digest.
        value = handler(self)
        if not self.reserve_finalization:
            value.pop("reserve_finalization", None)
        if not self.search_only:
            value.pop("search_only", None)
        return value


def best_screen(entries, lower):
    scored = (entry for entry in entries if entry.get("evaluation_status") == "completed"
              and entry.get("quick_screen", {}).get("primary_score") is not None)
    return min(scored, key=lambda entry: (1 if lower else -1) * entry["quick_screen"]["primary_score"], default=None)


def finalization_reserve(state, recipe, *, search_only=False, remaining_seconds=None):
    """Estimate remaining local work using only public Search timings and scores."""
    candidates = state["candidates"]
    eligible = qualified_search_candidates(candidates, recipe)
    # Leave room for the one private confirmation, refit, holdout and report.
    if eligible:
        if search_only:
            return 0., None
        return max(5., 2 * max(entry.get("search_seconds", 0.) for entry in eligible)), None
    # Reserve a full trial for an untried source. A fast screen cannot
    # qualify by itself and its time covers only a subset of the folds.
    attempted = {entry["source_sha256"] for entry in candidates}
    available = [entry for entry in state["screened_candidates"]
                 if entry["source_sha256"] not in attempted and entry["evaluation_status"] == "completed"
                 and entry.get("quick_screen", {}).get("primary_score") is not None]
    if not available:
        return 0., None

    def cost(entry):
        trial = entry["quick_screen"]
        coverage = len(recipe.search_fold_ids) / max(1, len(trial.get("folds") or ()))
        estimate = max(5., max(3., coverage) * (trial.get("elapsed_seconds") or 0.))
        return estimate if search_only else 3 * estimate

    feasible = [entry for entry in available if remaining_seconds is None or cost(entry) <= remaining_seconds]
    if feasible:
        screen = best_screen(feasible, referee.lower_is_better(objective_for(recipe)))
    else:
        # The estimate is not a hard minimum. Give the cheapest remaining
        # candidate one bounded attempt instead of leaving the window idle.
        screen = min(available, key=cost)
    return cost(screen), screen["bundle_id"]


def budget_signal(remaining, *, turns, tokens_used, elapsed_seconds, prompt_reserve):
    """Estimate whether another comparable turn will fit. This never ends research."""
    reasons = []
    if remaining["turns"] == 1:
        reasons.append("turns")
    seconds = elapsed_seconds / max(1, turns)
    if remaining["runtime_seconds"] is not None and remaining["runtime_seconds"] <= max(30, 2 * seconds):
        reasons.append("runtime_seconds")
    tokens = math.ceil(tokens_used / max(1, turns))
    if remaining["tokens"] is not None and remaining["tokens"] <= max(tokens, prompt_reserve) + tokens:
        reasons.append("tokens")
    return {"likely_last_turn": bool(reasons), "reasons": reasons,
            "mean_turn_seconds": round(seconds, 1), "mean_turn_tokens": tokens}


def passed_probe(result: dict) -> bool:
    error = result.get("max_error")
    return result.get("passed") is True and (
        error is None or (type(error) in (int, float) and 0 <= error <= referee.TOLERANCE)
    )


def search_gate_results(report: dict, recipe) -> dict[str, bool]:
    """Recompute gates from the fixed recipe; never trust an LLM's pass claim."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    metrics = report.get("metrics", {})
    primary = metrics.get(referee._primary_metric(recipe))
    worst = metrics.get(referee._worst_metric(recipe))
    results = {
        "leakage": passed_probe(report.get("leakage_check", {})),
        "reproducibility": passed_probe(report.get("reproducibility", {})),
        "min_gain": referee._passes_gain(recipe, metrics),
    }
    for gate, (metric, direction, limit) in referee._quality_gate_specs(recipe).items():
        value = metrics.get(metric)
        results[gate] = (type(value) in (int, float) and math.isfinite(value)
                         and (value <= limit if direction == "max" else value >= limit))
    results["search"] = (report.get("search_qualified") is True and report.get("stage") == "search"
                         and all(type(value) in (int, float) and math.isfinite(value) for value in (primary, worst)))
    return results


def preserves_secondary_gates(previous: dict, proposed: dict, recipe) -> bool:
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    before, after = search_gate_results(previous, recipe), search_gate_results(proposed, recipe)
    return all(not before[name] or after[name] for name in recipe.secondary_gates)


def qualified_search_candidates(candidates, recipe):
    return [candidate for candidate in candidates
            if candidate.get("evaluation_status") == "completed"
            and all(search_gate_results(candidate.get("search", {}), recipe).values())]


@dataclass(frozen=True)
class ResearchDecision:
    """Terminal request from the researcher, or a validation issue to return to it."""

    action: Literal["stop_and_promote", "deploy_rule", "needs_enrichment"]
    bundle_id: str | None = None
    denial: str | None = None


def research_decision(turn, candidates, recipe, search_rule):
    """Enforce admissibility, never comparative preference or stopping advice."""
    if turn.action == "stop_and_promote":
        bundle_id = turn.recommended_bundle_id
        eligible = qualified_search_candidates(candidates, recipe)
        if not any(row.get("bundle_id") == bundle_id for row in eligible):
            return ResearchDecision(turn.action, denial="promotion_requires_eligible_full_search_candidate")
        return ResearchDecision(turn.action, bundle_id)
    if turn.action == "deploy_rule":
        return ResearchDecision(turn.action, denial=None if search_rule and search_rule.get("eligible_rule")
                                else "no_valid_search_rule")
    if turn.action == "needs_enrichment":
        return ResearchDecision(turn.action)
    raise ValueError("Expected a terminal research action.")


def select_final_candidate(candidates: list[dict], recipe, *, recommended_bundle_id=None,
                           near_tie_tolerance_ratio=0.0, return_audit=False):
    """Return one eligible candidate; stable ties retain the earlier candidate."""
    if isinstance(recipe, dict):
        recipe = referee.parse_recipe(recipe)
    eligible = qualified_search_candidates(candidates, recipe)
    if not math.isfinite(near_tie_tolerance_ratio) or not 0 <= near_tie_tolerance_ratio <= .2:
        raise ValueError("Invalid near tie tolerance.")
    primary = referee._primary_metric(recipe)
    objective = objective_for(recipe)

    def direction(candidate):
        return directed_score(objective, candidate["search"]["metrics"][primary])

    best = min(eligible, key=direction, default=None)
    # The recommendation preceded the automatic comparisons. Require strict
    # improvement to replace a model with a costlier automatic variant.
    if best and best.get("researcher") == "comparison":
        near_tie_tolerance_ratio = 0.
        recommended_bundle_id = None
    else:
        eligible = [c for c in eligible if c.get("researcher") != "comparison"]
    best_score = best["search"]["metrics"][primary] if best else None
    margin = abs(best_score) * near_tie_tolerance_ratio if best else 0.0
    near_ties = [c for c in eligible if direction(c) - direction(best) <= margin or (
        margin > 0 and math.isclose(direction(c) - direction(best), margin, rel_tol=1e-12, abs_tol=0.))]
    selected, reason = best, "best_primary_metric" if best else "no_eligible_candidate"
    recommended = next((c for c in near_ties if recommended_bundle_id is not None
                        and c.get("bundle_id") == recommended_bundle_id), None)
    if recommended is not None:
        selected, reason = recommended, "recommended_within_near_tie_band"
    elif len(near_ties) > 1 and near_tie_tolerance_ratio > 0:
        def stability(candidate):
            metrics = candidate["search"]["metrics"]
            bias = metrics.get("max_prediction_bin_abs_bias")
            if type(bias) not in (int, float) or not math.isfinite(bias):
                bias = math.inf
            return (directed_score(objective, metrics[referee._worst_metric(recipe)]),
                    bias, direction(candidate))
        selected, reason = min(near_ties, key=stability), "stability_preferred_within_near_tie_band"
    audit = {"reason": reason, "primary_metric": primary, "best_score": best_score,
             "near_tie_tolerance_ratio": near_tie_tolerance_ratio, "margin": margin,
             "near_tie_bundle_ids": [c.get("bundle_id") for c in near_ties],
             "recommended_bundle_id": recommended_bundle_id,
             "selected_bundle_id": selected.get("bundle_id") if selected else None}
    return (selected, audit) if return_audit else selected
