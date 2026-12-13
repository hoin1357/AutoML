"""Controller contracts for blind proposals and the fixed comparison stage."""

import json

import pytest

from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate
from harness.model_lab.candidates.composite import composite_turn
from harness.model_lab.orchestration import DesignBudget, DesignJournal, IterativeDesignController
from test_design_controller import Evaluator, PROMPTS, Transport, inputs, run, turn


pytestmark = pytest.mark.local_contract


class FoldEvaluator(Evaluator):
    """Like the real judge, return comparable per-fold Search evidence."""

    def __call__(self, *args, **kwargs):
        result = super().__call__(*args, **kwargs)
        if not kwargs["evaluate_confirmation"]:
            result["folds"] = [{"fold_id": f"fold-{i}", "metrics": result["metrics"]} for i in range(1, 4)]
        return result


def proposals(contract):
    return [turn(contract, experiment={"estimator_id": family},
                 hypothesis=f"private proposal {i}", research_note=f"note {i}")
            for i, family in enumerate(("linear_regularized", "hist_gbdt", "catboost"))]


def test_independent_openings_hide_all_other_ideas_until_review(inputs):
    contract = inputs[1]
    replies = [*proposals(contract), turn(contract, "stop_and_promote")]
    result, transport, judge = run(inputs, replies, budget=DesignBudget(research_mode="team"))
    assert [c["research_plan"]["researcher"] for c in transport.contexts[:3]] == [
        "domain", "statistics", "machine_learning"]
    for c in transport.contexts[:3]:
        assert not c["workspace_files"] and not c["previous_candidates"] and not c["feedback"]
        assert "full_catalog" not in c["ontology"]
        assert "private proposal" not in json.dumps(c)
        assert "research_note" not in c and c["decision_focus"]["current_leader"] is None
    joint = transport.contexts[3]["research_plan"]
    assert joint["phase"] == "review"
    assert [p["hypothesis"] for p in joint["peer_proposals"]] == [r["hypothesis"] for r in replies[:3]]
    assert sum(call["evaluate_confirmation"] for call in judge.calls) == 1
    assert result["confirmation_attempts"] == 1


def test_team_budget_is_shared_and_too_small_falls_back(inputs):
    c = inputs[1]
    result, t, _ = run(inputs, [turn(c), turn(c, "stop_and_promote")],
                       budget=DesignBudget(research_mode="team", max_turns=2))
    assert result["research"]["fallback"] == "opening_budget"
    assert t.contexts[0]["research_plan"]["phase"] == "guided"
    assert result["turns"] == 2


def test_domain_finding_remains_linked_when_large_evidence_is_indexed():
    from harness.model_lab.orchestration.context import _compact_ontology

    ontology = {"scope": "synthetic", "entities": [], "relationships": [], "gaps": [], "observations": [
        {"observation_id": "H1", "kind": "hypothesis", "topic": "repeat visits", "summary": "test"},
        {"observation_id": "test1", "kind": "hypothesis", "topic": "repeat visits",
         "evidence": "Search EDA (tool-1). hypothesis_id=H1 finding=contradicted. Full numeric evidence"},
    ]}
    result = _compact_ontology(ontology, indexed=True, after_trial=True)["observations"]
    assert result[1]["hypothesis_id"] == result[0]["observation_id"]
    assert result[1]["finding"] == "contradicted" and "evidence" not in result[1]


def test_first_round_rejects_cross_researcher_bundle_references(inputs):
    c = inputs[1]
    first, second, third = proposals(c)
    replies = [first, turn(c, experiment={"parent_bundle_id": "unknown"}),
               turn(c, "inspect_candidate", bundle_ids=["unknown"]), second, third, turn(c, "stop_and_promote")]
    result, t, _ = run(inputs, replies, budget=DesignBudget(research_mode="team"))
    assert result["candidate_attempts"] == 3 and result["failed_attempts"] == 2
    assert all(v["research_plan"]["researcher"] == "statistics" for v in t.contexts[1:4])
    assert not t.contexts[3]["feedback"]


def test_fixed_comparison_must_outscore_single_and_uses_no_more_llm_calls(inputs):
    c = inputs[1]
    models = proposals(c)[:2]
    judge = FoldEvaluator(search_scores=[.5, .6, .51, .5, .499])
    result, t, _ = run(inputs, [*models, turn(c, "stop_and_promote")], judge)
    trials = result["research"]["comparisons"]
    assert result["research"]["reference"]["primary_score"] == .5
    assert result["research"]["primary_metric"] == "mae"
    assert len(t.contexts) == 3
    assert [t["primary_score"] for t in trials] == [.51, .5, .499]
    assert result["selected_bundle_id"] == trials[-1]["bundle_id"]
    assert result["confirmation_attempts"] == 1
    assert "hidden_secret" not in json.dumps(result)


def test_unaffordable_comparison_does_not_end_exploration(monkeypatch):
    from harness.model_lab.orchestration import research

    spec = {"members": ["base"], "calibration": "sigmoid"}
    monkeypatch.setattr(research, "comparison_plan", lambda *_: [{"experiment": spec}])
    candidates = [{"bundle_id": "base", "search_seconds": 10.}]
    remaining = dict(candidates=3, runtime_seconds=16., failed_attempts=3, consecutive_failures=2)
    assert not research.reserve_comparisons({"mode": "guided"}, remaining, candidates, None)
    team = {"mode": "team", "reviewed": True, "proposals": list(research.PERSPECTIVES)}
    assert not research.reserve_comparisons(team, remaining, candidates, None)


def test_comparison_reserves_only_time_needed_for_the_requested_work(monkeypatch):
    from harness.model_lab.orchestration import research

    spec = {"members": ["base"], "calibration": "sigmoid"}
    monkeypatch.setattr(research, "comparison_plan", lambda *_: [{"experiment": spec}])
    candidates = [{"bundle_id": "base", "search_seconds": 10.}]
    remaining = dict(candidates=1, runtime_seconds=42., failed_attempts=3, consecutive_failures=2)
    assert not research.reserve_comparisons({"mode": "guided"}, remaining, candidates, None)
    assert research.comparison_limit(remaining, spec, candidates) == "confirmation_reserve"
    assert research.reserve_comparisons({"mode": "guided"}, remaining, candidates, None, search_only=True)
    assert research.comparison_limit(remaining, spec, candidates, search_only=True) is None
    remaining["runtime_seconds"] = 52.
    assert not research.reserve_comparisons({"mode": "guided"}, remaining, candidates, None, finalization_seconds=20.)
    assert research.comparison_limit(remaining, spec, candidates, 20.) == "confirmation_reserve"
    remaining["runtime_seconds"] = 39.
    assert research.comparison_limit(remaining, spec, candidates, search_only=True) == "runtime_seconds"


def test_comparison_honors_candidate_cap_and_keeps_original_on_tie(inputs):
    c = inputs[1]
    result, transport, _ = run(inputs, proposals(c), FoldEvaluator(search_scores=[.5, .6, .5]),
                               DesignBudget(max_candidates=3))
    assert len(transport.contexts) == 2 and result["stop_reason"] == "comparison_reserve"
    assert result["candidate_attempts"] == 3
    assert [row["status"] for row in result["research"]["comparisons"]] == ["completed", "skipped", "skipped"]
    assert result["selected_bundle_id"] == DesignJournal(inputs[3]).restore()["candidates"][0]["bundle_id"]


def test_optimal_leader_skips_all_comparisons(inputs):
    c = inputs[1]
    result, _, _ = run(inputs, [turn(c), turn(c, "stop_and_promote")], FoldEvaluator(search_scores=[0.]))
    assert result["candidate_attempts"] == result["confirmation_attempts"] == 1
    assert "comparisons" not in result["research"]


def test_calibration_prompt_keeps_worst_fold_aggregate_without_sparse_bins():
    from harness.model_lab.orchestration.context import _decision_residuals

    bins = [{"count": 5, "mean_probability": .9, "observed_rate": 0.},
            {"count": 42, "mean_probability": .7, "observed_rate": .53}]
    diag = {"calibration": {"expected_calibration_error": .2, "bins": bins}}
    result = _decision_residuals({"worst_fold": "a", "error_diagnostics": {"by_fold": {"a": diag}}})
    assert result["worst_fold"] == {"fold_id": "a", "expected_calibration_error": .2,
                                    "largest_calibration_gap": bins[1]}


def test_comparison_resume_does_not_replay_or_request_more_tokens(inputs):
    c = inputs[1]
    judge = FoldEvaluator(errors=[None, None, KeyboardInterrupt()])
    transport = Transport([*proposals(c)[:2], turn(c, "stop_and_promote")])
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=judge)
    with pytest.raises(KeyboardInterrupt):
        controller.run(*inputs)
    result = controller.run(*inputs, resume=True)
    assert [trial["status"] for trial in result["research"]["comparisons"]] == [
        "interrupted", "completed", "completed"]
    assert len(transport.contexts) == 3 and len(judge.calls) == 6
    assert result["confirmation_attempts"] == 1


def test_resume_finishes_with_only_completed_comparisons_and_one_confirmation(inputs):
    c = inputs[1]
    judge = FoldEvaluator(search_scores=[.5, .6, .45], errors=[None, None, None, KeyboardInterrupt()])
    transport = Transport([*proposals(c)[:2], turn(c, "stop_and_promote")])
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=judge)
    with pytest.raises(ValueError, match="interrupted comparison"):
        controller.run(*inputs, skip_remaining_comparisons=True)
    with pytest.raises(KeyboardInterrupt):
        controller.run(*inputs)
    original = DesignJournal(inputs[3]).restore()["research"]["comparisons"][0]
    result = controller.run(*inputs, resume=True, skip_remaining_comparisons=True)
    trials = result["research"]["comparisons"]
    assert [t["status"] for t in trials] == ["completed", "interrupted", "skipped"]
    assert trials[0] == original and trials[2]["code"] == "user_requested_final_evaluation"
    assert result["selected_bundle_id"] == original["bundle_id"]
    assert len(transport.contexts) == 3 and len(judge.calls) == 5
    assert judge.calls[-1]["evaluate_confirmation"] and result["confirmation_attempts"] == 1
    assert controller.run(*inputs, resume=True) == result and len(judge.calls) == 5


def test_researcher_can_combine_saved_candidates_but_cannot_reuse_a_blend(inputs):
    c = inputs[1]
    models = proposals(c)[:2]
    saved = [assemble_candidate(CandidateDesignTurn.model_validate(model), c) for model in models]
    ids = [model.bundle_id for model in saved]
    spec = {"members": ids, "weighting": "learned", "calibration": "residual_mean"}
    first = turn(c, experiment=json.dumps(spec))
    blend = assemble_candidate(composite_turn(saved, c, weighting="learned", calibration="residual_mean"), c)
    second = turn(c, experiment={"members": [ids[0], blend.bundle_id]})
    result, _, _ = run(inputs, [*models, first, second, turn(c, "stop_and_promote")])
    assert result["candidate_attempts"] == 3 and result["failed_attempts"] == 1
    entry = DesignJournal(inputs[3]).restore()["candidates"][2]
    assert entry["bundle_id"] == blend.bundle_id and entry["composition"] == spec


def test_legacy_disables_host_comparisons_and_mode_is_bound_on_resume(inputs):
    c = inputs[1]
    result, t, _ = run(inputs, [*proposals(c)[:2], turn(c, "stop_and_promote")],
                       FoldEvaluator(), DesignBudget(research_mode="legacy"))
    assert result["candidate_attempts"] == 2
    assert all("research_plan" not in view for view in t.contexts)
    with pytest.raises(ValueError, match="differ"):
        IterativeDesignController(t, prompts_dir=PROMPTS).run(*inputs, resume=True)


@pytest.mark.parametrize("spec", [
    {"members": ["a", "a"]}, {"members": []}, {"members": ["a"], "estimator_id": "catboost"},
    {"members": ["a"], "weighting": "anything"}, {"members": ["b"], "calibration": "path"},
])
def test_invalid_member_specs_rejected(spec):
    with pytest.raises(ValueError):
        CandidateDesignTurn(action="submit_candidate", experiment=spec)
