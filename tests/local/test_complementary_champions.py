import pytest

from test_production_orchestrator import (
    RecordingTransport, _repair, _run, _wildcard, controlled_referee, registered_case,
)
from harness.model_lab import kitchen, production_orchestrator as production
from harness.model_lab import referee
from harness.model_lab._referee_data import parse_recipe


def test_second_champion_complements_leader_on_the_actual_anchor_rows(
    registered_case, controlled_referee, monkeypatch,
):
    _, outcomes, anchor_calls, _, _ = controlled_referee
    # Full Search ranks the diversity slot first. Partner slots still follow the anchors.
    outcomes["linear_regularized"] = (0.9, True)
    original_screen = referee.quick_screen_candidate

    def signed_screen(*args, **kwargs):
        screen = original_screen(*args, **kwargs)
        score = screen["primary_score"]
        sign = -1 if kwargs["family_id"] == "catboost" else 1
        screen["prediction_errors"] = [sign * score, -sign * score]
        return screen

    monkeypatch.setattr(referee, "quick_screen_candidate", signed_screen)
    result = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)

    pair_scores = result["anchor_screen"]["leader_blend_scores"]
    assert pair_scores["xgboost"] == pytest.approx(1.1)
    assert pair_scores["catboost"] == pytest.approx(0.4)
    assert result["diversity_champions"]["selected"] == ["lightgbm", "catboost", "linear_regularized"]
    assert result["convex_blend"]["component_ids"] == ["lightgbm", "catboost"]
    assert len(anchor_calls) == 12
    stage_times = result["stage_elapsed_seconds"]
    assert set(stage_times) == {
        "anchor_screen", "diversity_champions", "error_driven_repair",
        "convex_blend", "confirmation_promotion", "search_ablations",
    }
    assert all(elapsed >= 0 for elapsed in stage_times.values())


def test_blend_records_unavailable_validation_split_and_continues_with_single(
    registered_case, controlled_referee, monkeypatch,
):
    evaluate = referee.run_development

    def unavailable_split(*args, **kwargs):
        if kwargs["family_id"] == "convex_blend":
            with referee._timed_phase("official_fit", "early"):
                raise kitchen.KitchenExecutionError(
                    "Candidate fit failed inside the kitchen (BlendValidationSplitUnavailable).",
                    candidate_error_type="BlendValidationSplitUnavailable", worker_mode="fit",
                )
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(referee, "run_development", unavailable_split)
    summary = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)
    blend = summary["convex_blend"]
    assert blend["status"] == blend["result"]["status"] == "skipped"
    assert blend["reason"] == blend["result"]["reason"] == "independent_validation_split_unavailable"
    failure = blend["result"]["failure_context"]
    assert (failure["phase"], failure["fold_id"], failure["worker_mode"]) == ("official_fit", "early", "fit")
    assert 0 <= failure["elapsed_seconds"] <= summary["stage_elapsed_seconds"]["convex_blend"]
    assert summary["confirmation_promotion"]["winner_id"] == "lightgbm"


@pytest.mark.parametrize(("excluded", "failure", "expected_members"), [
    ("lightgbm", {"missing_probe": "training_boundary_mutation"}, ["xgboost", "linear_regularized"]),
    ("xgboost", {"parity": 2e-12}, ["lightgbm", "linear_regularized"]),
])
def test_blend_uses_third_active_slot_when_a_component_fails_safety(
    registered_case, controlled_referee, excluded, failure, expected_members,
):
    _, outcomes, _, _, _ = controlled_referee
    outcomes["overrides"] = {excluded: failure}
    result = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)
    assert result["diversity_champions"]["selected"] == ["lightgbm", "xgboost", "linear_regularized"]
    assert result["convex_blend"]["component_ids"] == expected_members


def test_blend_uses_third_active_slot_for_distinct_source(registered_case, controlled_referee, monkeypatch):
    build = production.build_standard_family_source

    def duplicate_second(family, *args, **kwargs):
        return build("lightgbm" if family == "xgboost" else family, *args, **kwargs)

    monkeypatch.setattr(production, "build_standard_family_source", duplicate_second)
    result = _run(registered_case, RecordingTransport([_wildcard()]), rounds=0)
    assert result["diversity_champions"]["selected"] == ["lightgbm", "xgboost", "linear_regularized"]
    assert result["convex_blend"]["component_ids"] == ["lightgbm", "linear_regularized"]


def test_cost_blend_fits_threshold_on_training_predictions_only():
    recipe = parse_recipe({
        "task": "binary", "target_col": "y", "split_mode": "stratified_kfold", "classes": [0, 1],
        "holdout_sha256": "a" * 64, "gate": {"mean_max": 1, "worst_max": 1, "min_gain": 0},
        "gate_metric": "avg_decision_cost", "threshold_policy": "empirical_calibration",
        "miss_cost": 2, "false_alarm_cost": 1,
    })
    fold = {
        "targets": [0, 1], "origins": None, "row_ids": None, "calibration_targets": [0, 1],
        "estimates": [0.28125, 0.34375],
    }
    left = dict(fold, calibration_estimates=[0.25, 0.5])
    right = dict(fold, calibration_estimates=[0.125, 0.25])

    # Training chooses 0.375, missing one positive. Either Bayes (1/3) or
    # fitting on the evaluation labels would report a misleading zero cost.
    assert production._blended_primary(recipe, [left], [right]) == pytest.approx(1.0)


def test_ranking_blend_honors_query_capacity_and_registered_tie_ids():
    recipe = parse_recipe({
        "task": "ranking", "target_col": "y", "split_mode": "group_kfold", "group_col": "query",
        "row_id_col": "item", "capacity": 1, "holdout_sha256": "a" * 64,
        "gate": {"mean_min": 0, "worst_min": 0, "min_gain": 0},
    })
    fold = {
        "targets": [1, 2, 3, 0], "origins": ["q1", "q1", "q2", "q2"], "row_ids": ["z", "a", "b", "c"],
        "calibration_targets": None, "calibration_estimates": None,
    }
    left = dict(fold, estimates=[0.0, 2.0, 10.0, 12.0])
    right = dict(fold, estimates=[2.0, 0.0, 14.0, 8.0])
    # In q1 the mixture ties and resolves to item "a"; in q2 it picks "b".
    assert production._blended_primary(recipe, [left], [right]) == pytest.approx(1.0)

    rows = [
        {"status": "screened", "candidate_id": name, "kind": kind}
        for name, kind in (("leader", "tree"), ("solo_second", "tree"), ("first", "non_tree"), ("second", "tree"))
    ]
    scores = {"solo_second": 0.8, "first": 1.0, "second": 1.0}
    champions = production._select_champions(rows, scores, lower_is_better=False)
    assert [row["candidate_id"] for row in champions] == ["leader", "first"]


@pytest.mark.parametrize("missing_probe", [False, True], ids=["qualified", "unsafe"])
def test_first_fully_qualified_repair_can_release_without_replacing_its_parent(
    registered_case, controlled_referee, missing_probe,
):
    scores, outcomes, _, _, confirmations = controlled_referee
    outcomes.update(square_signal=(1.1, True), convex_blend=(8.0, False))
    outcomes["overrides"] = {family: {"rmse": 9.0} for family in scores}
    if missing_probe:
        outcomes["overrides"]["square_signal"] = {"missing_probe": "future_mutation"}

    result = _run(registered_case, RecordingTransport([_wildcard(), _repair("square_signal", 2)]), rounds=1)
    repair, = result["error_driven_repair"]["rounds"]
    repair_id = repair["result"]["candidate_id"]
    assert repair["result"]["search_qualified"]
    assert repair["repair_primary_score"] > repair["parent_primary_score"]
    assert repair["parent_id"] in result["convex_blend"]["component_ids"]
    assert repair_id not in result["convex_blend"]["component_ids"]
    if missing_probe:
        assert repair["reason"] == "guardrail_failed"
        assert confirmations == []
    else:
        assert (repair["decision"], repair["reason"]) == ("preserve", "first_fully_qualified")
        assert [candidate for candidate, _ in confirmations] == [repair_id]
