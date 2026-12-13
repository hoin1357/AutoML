"""Blind opening proposals, shared review and bounded, training-only follow-up trials."""

from .policy import qualified_search_candidates
from .._referee_metrics import directed_score, metric_definition, objective_for


PERSPECTIVES = ("domain", "statistics", "machine_learning")


def research_state(budget):
    mode = budget.research_mode
    result = {"requested_mode": mode, "mode": mode, "proposals": []}
    if mode == "team":
        # Three independent full proposals and at least one joint decision.
        if any(limit is not None and limit <= len(PERSPECTIVES) for limit in (budget.max_turns, budget.max_candidates)):
            result.update(mode="guided", fallback="opening_budget")
    return result


def opening_role(research):
    if research["mode"] == "team" and len(research["proposals"]) < len(PERSPECTIVES):
        return PERSPECTIVES[len(research["proposals"])]
    return None


def opening_proposal(turn):
    spec = turn.experiment or {}
    return (turn.action == "submit_candidate" and not turn.patch
            and not {"experiments", "parent_bundle_id", "members"}.intersection(spec))


def research_brief(research, context, turn):
    """Return only the role's remit and allowlisted Search summaries."""
    role = opening_role(research)
    if role:
        return {"phase": "independent", "researcher": role, "required": "submit_candidate"}
    status = context["exploration_status"]
    proposals = research["proposals"]
    reviewing = research["mode"] == "team"
    brief = {"phase": "review" if reviewing else "guided",
             "researcher": PERSPECTIVES[turn % len(PERSPECTIVES)] if reviewing else "generalist"}
    if proposals:
        brief["peer_proposals"] = proposals
    if status["completed_official_count"] >= 2 and len(status["distinct_families_tried"]) < 2:
        brief["priority"] = "alternative_hypothesis"
    elif status["completed_official_count"]:
        brief["priority"] = "counterexamples_and_complementary_errors"
    else:
        brief["priority"] = "domain_hypothesis_and_control"
    return brief


def eligible_members(candidates):
    # A weaker standalone prediction can still complement another, but failed
    # safety checks, stale engines, screens and recursive blends never qualify.
    return {c["bundle_id"]: c for c in candidates if c["evaluation_status"] == "completed"
            and not c.get("composition") and c["search"]["gates"]["leakage"]
            and c["search"]["gates"]["reproducibility"]}


def resolve_composition(spec, candidates, load, contract, action):
    from ..candidates.composite import composite_turn

    index = eligible_members(candidates)
    members = []
    for name in spec["members"]:
        if name not in index:
            raise ValueError("Unknown or unsafe Search member.")
        bundle = load(name)
        if bundle.bundle_id != name or bundle.source_sha256 != index[name]["source_sha256"]:
            raise ValueError("Search member changed after evaluation.")
        members.append(bundle)
    return composite_turn(members, contract, calibration=spec.get("calibration", "none"),
                          weighting=spec.get("weighting", "equal"), action=action)


def comparison_plan(candidates, recipe):
    """Only use Search fold aggregates to propose trials. All are re-fit by the judge."""
    if recipe.task not in ("binary", "regression"):
        return []
    objective = objective_for(recipe)
    primary = objective.metric_id
    available = eligible_members(candidates)
    qualified = qualified_search_candidates(available.values(), recipe)

    def score(candidate):
        return directed_score(objective, candidate["search"]["metrics"][primary])

    if not qualified:
        return []
    leader = min(qualified, key=score)
    definition = metric_definition(objective)
    optimum = definition.score_range[0 if definition.lower_is_better else 1]
    if leader["search"]["metrics"][primary] == optimum:
        return []

    def fold_scores(candidate):
        return {fold["fold_id"]: directed_score(objective, fold["metrics"][primary])
                for fold in candidate["search"].get("folds", [])
                if fold["metrics"].get(primary) is not None}

    reference = fold_scores(leader)
    if len(reference) < 2:
        return []
    # Prefer challengers that win where the leader loses most. Only compare
    # aligned outer folds, and prefer a distinct family when gains are equal.
    worst = max(reference, key=reference.get)
    alternatives = []
    for candidate in available.values():
        if candidate["source_sha256"] == leader["source_sha256"]:
            continue
        scores = fold_scores(candidate)
        if scores.keys() != reference.keys() or candidate["search"]["metrics"].get(primary) is None:
            continue
        gain = sum(max(0, reference[f] - scores[f]) for f in reference)
        if not gain and candidate["family_id"] == leader["family_id"]:
            continue
        alternatives.append(((scores[worst] >= reference[worst], score(candidate) - gain / len(reference),
                              candidate["family_id"] == leader["family_id"]), candidate))
    anchor = [leader["bundle_id"]]
    calibration = "sigmoid" if recipe.task == "binary" else "residual_median"
    # The extra cohort clock stays private to the judge. Inner training
    # cannot reconstruct that boundary, so only a fixed blend is possible.
    trials = [] if recipe.cohort_on_col else [{"members": anchor, "calibration": calibration}]
    if alternatives:
        partner = min(alternatives, key=lambda pair: pair[0])[1]
        pair = [*anchor, partner["bundle_id"]]
        trials.insert(0, {"members": pair})
        if not recipe.cohort_on_col:
            trials.append({"members": pair, "calibration": calibration})
    return [{"experiment": spec, "status": "pending"} for spec in trials]


def _estimated_seconds(spec, durations):
    # Calibrators refit the base models on up to three inner folds.
    return sum(durations.get(m, 0.) for m in spec["members"]) * (4 if spec.get("calibration") else 2)


def _comparison_reserve(durations, finalization_seconds, search_only):
    # Development-only runs never enter confirmation or refit.
    return 0. if search_only else max(finalization_seconds, max(durations.values(), default=0.))


def reserve_comparisons(research, remaining, candidates, recipe, *, finalization_seconds=0., search_only=False):
    """Hold back only slots that have a specific trial and a plausible runtime."""
    if research["mode"] == "legacy" or opening_role(research):
        return False
    if research["mode"] == "team" and not research.get("reviewed"):
        return False
    slots, seconds = remaining["candidates"], remaining["runtime_seconds"]
    if not candidates or (seconds is None and slots is None):
        return False
    plan = comparison_plan(candidates, recipe)
    if not plan:
        return False
    durations = {c["bundle_id"]: c.get("search_seconds", 0.) for c in candidates}
    longest = max(durations.values())
    count, estimate = 0, _comparison_reserve(durations, finalization_seconds, search_only)
    for trial in plan:
        cost = _estimated_seconds(trial["experiment"], durations)
        if seconds is None or estimate + cost <= seconds:
            count += 1
            estimate += cost
    if not count:
        return False
    return (slots is not None and slots <= count) or (seconds is not None and seconds <= estimate + longest)


def comparison_limit(remaining, spec, candidates, finalization_seconds=0., *, search_only=False):
    for key in ("candidates", "failed_attempts", "consecutive_failures", "runtime_seconds"):
        if remaining[key] == 0:
            return key
    left = remaining["runtime_seconds"]
    if left is not None:
        # Leave time for the single private confirmation, including final fit.
        durations = {c["bundle_id"]: c.get("search_seconds", 0.) for c in candidates}
        reserve = _comparison_reserve(durations, finalization_seconds, search_only)
        if left < _estimated_seconds(spec, durations) + reserve:
            return "runtime_seconds" if search_only else "confirmation_reserve"
    return None
