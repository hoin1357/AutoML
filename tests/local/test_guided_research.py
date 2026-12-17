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


def test_team_offers_perspectives_without_requiring_candidate_first(inputs):
    c = inputs[1]
    replies = [turn(c, "explore_workspace", workspace={"operation": "list_files"}),
               proposals(c)[0], turn(c, "stop_and_promote")]
    result, transport, evaluator = run(inputs, replies, budget=DesignBudget(research_mode="team", max_turns=3))
    assert [row["research_plan"]["researcher"] for row in transport.contexts] == [
        "domain", "statistics", "machine_learning"]
    assert transport.contexts[1]["feedback"][-1]["status"] == "completed"
    assert transport.contexts[-1]["previous_candidates"]
    assert result["confirmation_attempts"] == 1 and len(evaluator.calls) == 2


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
