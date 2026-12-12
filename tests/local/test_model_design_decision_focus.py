"""Check the decision-first view over permitted Search evidence."""

import json

import pytest

from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import context
from harness.service_ontology.catalog import ServiceOntology
from test_design_package import agreement, config, ontology


pytestmark = pytest.mark.local_contract


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(context, "_runtime_context", lambda: ({}, [], "verified"))
    agreed = {
        **agreement(), "action": "Set opening staffing", "error_importance": "Queues grow when short-staffed",
        "error_asymmetry": "Under-prediction costs more", "critical_slices": ["High-volume days"],
    }
    catalog = ontology().model_dump(mode="json")
    catalog["observations"] = [dict(observation_id="obs-1", topic="Demand", summary="Peak load varies",
                                    evidence="Search aggregates", kind="observed", related_properties=["x"])]
    package = build_design_package(ontology=ServiceOntology.model_validate(catalog), design_agreement=agreed)
    settings = {**config(), "gate": {}, "slice_specs": [
        {"slice_id": "high_volume", "column": "x", "op": "gt", "value": 10},
    ]}
    return package, build_execution_contract(package, settings)


def test_mlkit_quick_reference_offers_direct_library_imports(inputs):
    quick = context.build_model_design_context(*inputs)["mlkit_quick_reference"]
    note = quick["open_modeling_note"]
    assert "mlkit is optional" in note
    assert "directly import" in note
    for choice in ("sklearn", "linear_model", "svm", "neural_network", "scipy", "statsmodels",
                   "custom models", "multi-family OOF stacks or blends", "request_library"):
        assert choice in note
    assert "fold_safe_target_encode(categories, y" in quick["call_patterns"]["fold_safe_target_encode"]
    assert "n_inner_folds=3" in quick["call_patterns"]["inner_splits"]
    assert "'n_inner_folds': 3" in quick["call_patterns"]["ConvexBlendEnsemble"]


def _slice(slice_id, fold, model_score, rule_score, status="scored"):
    return {"slice_id": slice_id, "fold_id": fold, "row_count": 15, "fold_row_count": 40,
            "model_score": model_score, "rule_score": rule_score,
            "improvement": rule_score - model_score if status == "scored" else None,
            "strongest_rule": "group_mean", "status": status, "raw_rows": "secret"}


def test_decision_focus_compares_registered_search_evidence(inputs):
    report = {
        "stage": "search", "search_qualified": True,
        "metrics": {"mae": .5, "worst_fold_mae": .7, "baseline_gain": .3},
        "leakage_check": {"passed": True}, "reproducibility": {"passed": True},
        "strongest_baseline": "group_mean", "baselines": {"group_mean": {"mae": .8}},
        "worst_fold": "fold-2", "error_diagnostics": {"by_fold": {"fold-2": {
            "mean_residual": 2.5, "target_quantile_bias": [{"interval": "upper_quartile", "mae": 3.0}],
        }}},
        "slices": [_slice("high_volume", "fold-1", .7, 1), _slice("high_volume", "fold-2", 2, 1),
                   _slice("high_volume", "fold-3", None, None, "empty"),
                   _slice("unregistered", "fold-2", 10, 1)],
    }
    leader = {"bundle_id": "model-1", "evaluation_status": "completed", "search": report}
    failed = {**leader, "bundle_id": "bad", "search": {
        **report, "metrics": {**report["metrics"], "mae": .1}, "leakage_check": {"passed": False},
    }}
    result = context.build_model_design_context(*inputs, candidates=[failed, leader])
    assert next(iter(result)) == "decision_focus"
    focus = result["decision_focus"]
    assert focus["customer_decision"]["action"] == "Set opening staffing"
    assert focus["customer_decision"]["error_importance"] == "Queues grow when short-staffed"
    assert focus["customer_decision"]["error_asymmetry"] == "Under-prediction costs more"
    assert focus["customer_decision"]["critical_slices"] == ["High-volume days"]
    assert focus["registered_slice_ids"] == ["high_volume"]
    assert focus["current_leader"]["bundle_id"] == "model-1"
    assert focus["current_leader"]["primary_score"] == .5
    assert result["exploration_status"]["best_bundle_id"] == "model-1"
    assert focus["strongest_simple_rule"] == {"strongest_baseline": "group_mean", "primary_score": .8}
    assert [item["fold_id"] for item in focus["weakest_slices"]] == ["fold-2", "fold-1"]
    assert focus["unscored_slices"][0]["status"] == "empty"
    assert focus["residual_diagnostics"]["worst_fold"]["mean_residual"] == 2.5
    assert focus["ontology_observations"][0]["evidence"] == "Search aggregates"
    assert "FoldSafeTargetEncoder" in focus["mlkit_tool_summary"]["exports_by_module"]["preprocessing"]
    assert "secret" not in str(result)


def test_rule_available_before_candidates_and_source_available_only_on_inspection(inputs):
    saved = {
        "bundle_id": "model-1", "implementation_kind": "custom", "source_code": "full saved source",
        "design_summary": {"reason": "Probe an asymmetric loss", "source_code": "duplicated raw source"},
    }
    rule = {"strongest_baseline": "group_mean", "primary_metric": "mae", "strongest_baseline_score": .75,
            "eligible_rule": "constant_mean", "primary_score": .85}
    result = context.build_model_design_context(*inputs, candidates=[saved], screened_candidates=[saved],
                                                inspected_candidates=[saved], search_rule=rule)
    assert result["decision_focus"]["current_leader"] is None
    status = result["exploration_status"]
    assert status["completed_official_count"] == status["completed_screen_count"] == 0
    assert status["stale_rounds_since_best"] is status["best_official_score"] is None
    assert status["recent_official_scores"] == status["distinct_families_tried"] == []
    assert result["decision_focus"]["strongest_simple_rule"] == {
        "strongest_baseline": "group_mean", "primary_score": .75,
        "eligible_rule": "constant_mean", "eligible_rule_score": .85,
    }
    for key in ("previous_candidates", "screened_candidates"):
        assert result[key][0]["design_summary"] == {"reason": "Probe an asymmetric loss"}
        assert "source_code" not in result[key][0]
    assert result["inspected_candidates"][0]["source_code"] == "full saved source"
    assert "duplicated raw source" not in str(result)


def _evaluation(bundle_id, family_id, turn, metric=None, score=None, worst=None):
    candidate = {"bundle_id": bundle_id, "family_id": family_id, "evaluation_status": "completed"}
    if turn is not None:
        candidate["evaluation_turn"] = turn
    if metric is None:
        candidate["quick_screen"] = {"stage": "quick_screen"}
    else:
        candidate["search"] = {
            "stage": "search", "search_qualified": True,
            "metrics": {metric: score, f"worst_fold_{metric}": worst, "baseline_gain": .1},
            "leakage_check": {"passed": True}, "reproducibility": {"passed": True},
        }
    return candidate


@pytest.mark.parametrize("task,metric,direction,first,best,worse,worst,gain,gap", [
    ("regression", "rmse", "lower_is_better", 2.0, 1.3, 1.6, 1.8, .7, .5),
    ("binary", "pr_auc", "higher_is_better", .4, .75, .6, .5, .35, .25),
])
def test_exploration_status_tracks_only_qualified_official_search_rounds(
    inputs, task, metric, direction, first, best, worse, worst, gain, gap,
):
    package, _ = inputs
    contract = build_execution_contract(package, {**config(task), "gate": {},
                                                   "objective_spec": {"metric_id": metric}})
    initial = _evaluation("first", "linear", 2, metric, first, worst)
    record = _evaluation("best", "tree", 4, metric, best, worst)
    early_screen = _evaluation("screen-early", "neural", 1)
    result = context.build_model_design_context(package, contract, candidates=[initial, record],
                                                screened_candidates=[early_screen])
    assert result["exploration_status"]["stale_rounds_since_best"] == 0

    official = [record, initial, _evaluation("tie", "linear", 6, metric, best, worst),
                _evaluation("worse", "spline", 7, metric, worse, worst),
                _evaluation("unscored", "forest", 8, metric, None, worst),
                {**_evaluation("old", "obsolete", 10, metric, best, worst),
                 "evaluation_status": "engine_changed"}]
    screens = [early_screen, _evaluation("screen-tree", "tree", 3), _evaluation("screen-blend", "blend", 5),
               {**_evaluation("screen-failed", "failed", 9), "evaluation_status": "failed"},
               _evaluation("screen-neural", "neural", 11)]
    result = context.build_model_design_context(package, contract, candidates=iter(official),
                                                screened_candidates=iter(screens))
    assert result["exploration_status"] == {
        "primary_metric": metric, "direction": direction, "completed_official_count": 4,
        "completed_screen_count": 4, "distinct_families_tried": ["linear", "tree", "spline"],
        "first_official_score": first, "best_official_score": best, "best_bundle_id": "best",
        "gain_since_first_official": pytest.approx(gain), "best_worst_fold_gap": pytest.approx(gap),
        "recent_official_scores": [
            {"bundle_id": "first", "family_id": "linear", "score": first},
            {"bundle_id": "best", "family_id": "tree", "score": best},
            {"bundle_id": "tie", "family_id": "linear", "score": best},
            {"bundle_id": "worse", "family_id": "spline", "score": worse},
        ],
        "stale_rounds_since_best": 2,
    }


def test_exploration_status_preserves_legacy_order_and_bounds_feedback(inputs):
    candidates = [_evaluation(f"model-{index}", "linear", None, "mae", index, index + 1)
                  for index in range(1, 8)]
    screens = [_evaluation("screen", "tree", None)]
    result = context.build_model_design_context(*inputs, candidates=candidates, screened_candidates=screens)
    status = result["exploration_status"]
    assert status["distinct_families_tried"] == ["linear"]
    assert status["stale_rounds_since_best"] == 6
    assert [item["bundle_id"] for item in status["recent_official_scores"]] == [f"model-{i}" for i in range(3, 8)]

    message = "More Search evaluation is available."
    result = context.build_model_design_context(*inputs, feedback=[{
        "message": message, "exploration_status": {**status, "private_report": "private payload"},
    }])
    assert result["feedback"] == [{"message": message, "exploration_status": {
        "completed_official_count": 7, "distinct_families_tried": ["linear"],
        "stale_rounds_since_best": 6, "best_official_score": 1,
    }}]


def test_turn_44_context_keeps_latest_leaders_and_inspection_without_replaying_history(inputs):
    official, screens = [], []
    calibration = {"calibration": {"bins": [
        {"count": 100, "lower": index / 80, "upper": (index + 1) / 80, "mean_probability": index / 80}
        for index in range(80)
    ]}}
    for index in range(22):
        candidate = _evaluation(f"model-{index}", "tree", index * 2 + 1, "mae", index + 1, index + 2)
        candidate.update(hypothesis=f"Tree probe {index}", source_code=f"# background source {index}\n" * 512)
        candidate["search"].update(folds=[{"fold_id": "fold-1", "metrics": {"mae": index + 1}}],
                                   error_diagnostics=calibration)
        official.append(candidate)
        screen = _evaluation(f"screen-{index}", "linear", index * 2 + 2)
        screen["quick_screen"].update(primary_score=index + 1, error_diagnostics=calibration)
        screens.append(screen)

    inspect = official[3]
    workspace = [
        {"operation": "run_python", "result": {"exit_code": 0, "stdout": "prior output " * 1200}},
        {"operation": "read_file", "result": {"path": "notes/summary.txt", "content": "Latest result"}},
    ]
    baseline = context.build_model_design_context(*inputs)
    result = context.build_model_design_context(*inputs, candidates=official, screened_candidates=screens,
                                                inspected_candidates=[inspect], workspace_results=workspace)
    project_size = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    baseline_size = len(json.dumps(baseline, ensure_ascii=False).encode("utf-8"))
    assert project_size - baseline_size < 80_000
    assert result["exploration_status"]["completed_official_count"] == 22
    assert result["decision_focus"]["current_leader"]["bundle_id"] == "model-0"
    assert [entry["bundle_id"] for entry in result["previous_candidates"]
            if "error_diagnostics" in entry["search"]] == ["model-0", "model-3", "model-20", "model-21"]
    assert [entry["bundle_id"] for entry in result["screened_candidates"]
            if "error_diagnostics" in entry["quick_screen"]] == ["screen-0", "screen-20", "screen-21"]
    older = result["previous_candidates"][6]
    assert older["hypothesis"] == "Tree probe 6"
    assert older["search"]["metrics"]["mae"] == 7
    assert all("source_code" not in entry for entry in result["previous_candidates"])
    assert result["inspected_candidates"][0]["source_code"] == inspect["source_code"]
    assert result["workspace_results"] == [
        {"operation": "run_python", "result": {"exit_code": 0}}, workspace[-1],
    ]


def test_default_ranking_gap_uses_worst_ndcg_fold(inputs):
    package, _ = inputs
    contract = build_execution_contract(package, config("ranking"))
    candidate = _evaluation("ranker", "tree", 1, "ndcg", .8, None)
    report = candidate["search"]
    report["metrics"]["worst_origin_capture"] = .3
    report["folds"] = [
        {"fold_id": "fold-1", "metrics": {"ndcg": .9}},
        {"fold_id": "fold-2", "metrics": {"ndcg": .7}},
        {"fold_id": "fold-3", "metrics": {"ndcg": 0.}},
    ]
    report["error_diagnostics"] = {"by_fold": {"fold-3": {"positive_outcome_origins": 0}}}
    status = context.build_model_design_context(package, contract, candidates=[candidate])["exploration_status"]
    assert status["completed_official_count"] == 1
    assert status["best_worst_fold_gap"] == pytest.approx(.1)
    report.pop("folds")
    status = context.build_model_design_context(package, contract, candidates=[candidate])["exploration_status"]
    assert status["best_worst_fold_gap"] is None


def test_optional_gate_projection_keeps_strict_rule_improvement():
    recipe = {**config(), "gate": {}}
    report = {"stage": "search", "search_qualified": True,
              "metrics": {"mae": .5, "worst_fold_mae": .7, "baseline_gain": 0.0},
              "leakage_check": {"passed": True}, "reproducibility": {"passed": True}}
    projected = context.project_search_feedback(report, recipe)
    assert projected["gates"]["min_gain"] is False
    assert projected["search_qualified"] is False
    assert set(projected["gate_shortfalls"]) == {"min_gain"}
    assert context.project_search_feedback(projected, recipe) == projected
