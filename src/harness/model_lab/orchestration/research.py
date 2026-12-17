"""Research perspectives and admissibility for explicit Search comparisons."""

PERSPECTIVES = ("domain", "statistics", "machine_learning")


def research_state(budget):
    return {"requested_mode": budget.research_mode, "mode": budget.research_mode, "proposals": []}


def research_brief(research, turn):
    """Team mode offers rotating perspectives, not an obligatory sequence of fits."""
    team = research["mode"] == "team"
    return {"phase": "review" if team else "guided",
            "researcher": PERSPECTIVES[turn % len(PERSPECTIVES)] if team else "generalist"}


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
