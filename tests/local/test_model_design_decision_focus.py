"""Check the decision-first view over permitted Search evidence."""

import hashlib
import json

import pytest

from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import context
from harness.model_lab.orchestration.workspace import SearchWorkspace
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
        "primary_metric": metric, "direction": direction, "completed_official_count": 4, "measured_search_count": 4,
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
    view = context.compact_model_design_context(result)
    assert [c["bundle_id"] for c in view["previous_candidates"]] == ["model-0", "model-3", "model-20", "model-21"]
    assert [c["bundle_id"] for c in view["screened_candidates"]] == ["screen-0", "screen-20", "screen-21"]
    assert "model-6" in view["earlier_bundle_ids"]
    assert "Tree probe 6" not in str(view)
    assert [c["bundle_id"] for c in view["previous_candidates"] if "folds" in c["search"]] == ["model-3"]
    assert "error_diagnostics" in view["previous_candidates"][1]["search"]
    assert view["inspected_candidates"] == result["inspected_candidates"]
    assert "error_diagnostics" in result["previous_candidates"][0]["search"]


def test_compact_request_preserves_evidence_and_limits_large_results_to_the_requested_turn(inputs):
    candidate = _evaluation("leader", "tree", 1, "mae", .4, .6)
    candidate.update(hypothesis="Test bias", target_weakness="Queues at peaks", source_code="saved source")
    candidate["search"]["error_diagnostics"] = {"calibration": {"bins": [
        {"count": 11, "lower": i / 200, "upper": (i + 1) / 200} for i in range(200)
    ]}}
    feedback = {"action": "submit_candidate", "bundle_id": "leader", "batch_index": 1, "raw_rows": "private"}
    workspace = [{"operation": "run_python", "result": {"exit_code": 0, "stdout": "old result " * 1000}}]
    full = context.build_model_design_context(*inputs, candidates=[candidate], workspace_results=workspace,
                                              feedback=[feedback], remaining_budget={"tokens": 1000})
    result = context.compact_model_design_context(full)
    assert len(json.dumps(result)) < len(json.dumps(full)) / 2
    assert result["decision_focus"]["customer_decision"] == full["decision_focus"]["customer_decision"]
    assert result["decision_focus"]["current_leader"]["hypothesis"] == "Test bias"
    assert result["previous_candidates"][0]["target_weakness"] == "Queues at peaks"
    assert result["previous_candidates"][0]["search"]["metrics"]["mae"] == .4
    assert result["ontology"] == full["ontology"]
    assert json.dumps(result).count("Search aggregates") == 1
    assert "call_patterns" not in result["mlkit_quick_reference"]
    assert "fit_estimator" in result["components"]
    assert result["remaining_budget"] == {"tokens": 1000}
    for key in ("fit_visible_columns", "predict_visible_columns", "search_only_columns", "gate", "slice_specs"):
        assert result["execution_contract"][key] == full["execution_contract"][key]
    assert result["feedback"] == [{"action": "submit_candidate", "bundle_id": "leader", "batch_index": 1}]
    assert result["workspace_results"] == []
    assert "saved source" not in str(result)
    assert "holdout" not in result["execution_contract"]
    assert "holdout_sha256" not in result["execution_contract"]
    assert "confirmation" not in result["execution_contract"]
    full["feedback"] = [{"action": "explore_workspace"}]
    assert context.compact_model_design_context(full)["workspace_results"] == workspace


def test_ontology_details_available_on_request_in_aggregate_only_workspace(inputs, tmp_path):
    workspace = SearchWorkspace(tmp_path, aggregate_only=True)
    workspace.write_ontology(ServiceOntology.model_validate(inputs[0].ontology))
    full = context.build_model_design_context(*inputs, workspace_files=workspace.list_files()["files"])
    view = context.compact_model_design_context(full)
    catalog = view["ontology"]
    assert catalog["observations"] == [
        {"kind": "observed", "summary": "Peak load varies", "evidence": "Search aggregates"}
    ]
    assert catalog["entities"][0]["entity_id"] == "rows"
    assert "excluded" not in view["execution_contract"]["fit_visible_columns"]
    assert "obs-1" not in str(view)
    request = catalog["full_catalog"]
    assert request["action"] == "explore_workspace" and request["workspace"]["operation"] == "read_file"
    read = workspace.read_file(request["workspace"]["path"])
    assert "obs-1" in read["content"]
    full["workspace_results"] = [{"operation": "read_file", "result": read}]
    full["feedback"] = [{"action": "explore_workspace", "code": "workspace_result_available"}]
    assert context.compact_model_design_context(full)["workspace_results"][0]["result"] == read
    full["feedback"] = [{"action": "stop_and_promote"}]
    assert context.compact_model_design_context(full)["workspace_results"] == []


def test_observation_index_keeps_warnings_and_recovers_one_full_observation(inputs, tmp_path):
    catalog = ServiceOntology.model_validate(inputs[0].ontology)
    first = catalog.observations[0]
    evidence = "Search data\n" + "measured group means " * 300
    catalog = catalog.model_copy(update={"observations": [
        first.model_copy(update={"evidence": evidence}),
        first.model_copy(update={"observation_id": "note-2", "kind": "caveat",
                                 "summary": "Publication time unverified", "evidence": "other evidence"}),
    ]})
    workspace = SearchWorkspace(tmp_path, aggregate_only=True)
    workspace.write_ontology(catalog)
    workspace.write_observations(catalog)
    options = dict(search_ontology=catalog, workspace_files=workspace.list_files()["files"])
    original = context.build_model_design_context(*inputs, **options)
    initial = context.compact_model_design_context(original)
    assert initial["ontology"]["observations"][0]["evidence"] == evidence
    full = context.build_model_design_context(*inputs, **options, screened_candidates=[_evaluation("a", "tree", 1)])
    view = context.compact_model_design_context(full)
    index = view["ontology"]["observations"]
    assert index[0] == {"kind": "observed", "topic": "Demand", "line": 1}
    assert index[1]["kind"] == "caveat" and index[1]["summary"] == "Publication time unverified"
    assert "measured group means" not in str(view)
    assert full["ontology"]["observations"][0]["evidence"] == evidence
    line = index[0]["line"]
    read = workspace.read_file(view["ontology"]["evidence_file"], line, line)
    assert json.loads(read["content"])["evidence"] == evidence and read["total_lines"] == 2
    assert "other evidence" not in read["content"]
    assert len(json.dumps(view)) < len(json.dumps(initial))


def test_request_compares_same_folds_and_marks_identical_promoted_code(inputs):
    model = _evaluation("model", "tree", 2, "mae", .4, .6)
    model.update(hypothesis="Distinct explanation", source_sha256="same")
    model["search"]["folds"] = [
        {"fold_id": "fold-1", "metrics": {"mae": .4}, "strongest_baseline_metrics": {"mae": .7}},
        {"fold_id": "hidden", "metrics": {"mae": 99999}},
    ]
    screen = dict(_evaluation("screen", "tree", 1), source_sha256="same")
    feedback = [{"action": "submit_candidate", "code": "search_feedback_available", "bundle_id": "model"}]
    full = context.build_model_design_context(*inputs, candidates=[model], screened_candidates=[screen],
                                              feedback=feedback)
    view = context.compact_model_design_context(full)
    assert view["previous_candidates"][0]["search"]["fold_scores"] == [
        {"fold_id": "fold-1", "model": .4, "rule": .7}]
    assert view["screened_candidates"][0]["full_search_id"] == "model"
    assert '"fold_id": "hidden"' not in json.dumps(view)
    assert view["previous_candidates"][0]["hypothesis"] == "Distinct explanation"
    full["feedback"] = [{"action": "explore_workspace", "code": "workspace_result_available"}]
    later = context.compact_model_design_context(full)
    assert "fold_scores" not in str(later) and str(later).count("Distinct explanation") == 1


def test_recall_requires_a_complete_matching_publication_and_recent_read(inputs, tmp_path):
    workspace = SearchWorkspace(tmp_path, aggregate_only=True)
    workspace.write_observations(ServiceOntology.model_validate(inputs[0].ontology))
    read = workspace.read_file("observations.jsonl", 1, 1)
    event = {"code": "workspace_result_available"}
    inspect = {"code": "candidate_source_available"}
    full = context.build_model_design_context(*inputs, feedback=[event, inspect])

    def recall(result):
        return context.recent_research_memory(full, [{"operation": "read_file", "result": result}], [])

    assert recall(read)["observation"]["evidence"] == "Search aggregates"
    assert not recall(dict(read, path="notes/example"))
    assert not recall(dict(read, content=read["content"][:-8]))
    assert not recall(dict(read, end_line=2))
    assert not recall(dict(read, content=read["content"].replace("Search aggregates", "private text")))
    assert not recall(dict(read, content=" " * 2048 + read["content"]))
    full["feedback"] = context.build_model_design_context(*inputs, feedback=[event] + [inspect] * 8)["feedback"]
    assert not recall(read)


def test_recall_only_carries_a_verified_recent_incumbent_after_comparison():
    source = "print(1)"
    leader = {"bundle_id": "best", "evaluation_status": "completed",
              "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    feedback = [{"code": "candidate_source_available"}, {"code": "screen_feedback_available"},
                {"code": "search_feedback_available", "bundle_id": "challenger"}]
    full = {"decision_focus": {"current_leader": leader}, "feedback": feedback,
            "previous_candidates": [leader], "screened_candidates": []}
    inspected = {"bundle_id": "best", "source_code": source, "extra": "hidden"}

    def recall():
        return context.recent_research_memory(full, [], [inspected])

    assert recall() == {"candidate": {"bundle_id": "best", "source_code": source}}
    leader["evaluation_status"] = "engine_changed"
    assert not recall()
    leader["evaluation_status"] = "completed"
    feedback[-1]["bundle_id"] = "best"
    assert not recall()
    feedback[-1]["bundle_id"] = "other"
    inspected["source_code"] = "altered"
    assert not recall()
    inspected["source_code"] = "한" * 3000
    leader["source_sha256"] = hashlib.sha256(inspected["source_code"].encode()).hexdigest()
    assert not recall()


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
