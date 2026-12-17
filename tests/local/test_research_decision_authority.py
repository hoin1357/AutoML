"""The researcher requests Search work; only the referee clears promotion."""

import pytest

from harness.broker.transport import TransportResult
from harness.model_lab import referee
from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate
from harness.model_lab.orchestration import DesignBudget, DesignJournal
from test_design_controller import Evaluator, inputs, run, turn


pytestmark = pytest.mark.local_contract


def candidate(contract, family):
    request = turn(contract, experiment={"estimator_id": family})
    return request, assemble_candidate(CandidateDesignTurn.model_validate(request), contract).bundle_id


def test_app_obeys_exact_eligible_choice_instead_of_replacing_it_with_best_metric(inputs):
    contract = inputs[1]
    first, first_id = candidate(contract, "linear_regularized")
    second, second_id = candidate(contract, "hist_gbdt")
    judge = Evaluator(search_scores=(.4, .7))
    result, transport, _ = run(
        inputs, [first, second, turn(contract, "stop_and_promote", recommended_bundle_id=second_id)],
        evaluator=judge, budget=DesignBudget(max_candidates=2, challenge_early_promote=True),
    )
    assert transport.contexts[-1]["exploration_status"]["best_bundle_id"] == first_id
    assert transport.contexts[-1]["remaining_budget"]["candidates"] == 0
    assert result["selection_audit"]["reason"] == "researcher_selected_eligible_candidate"
    assert result["research"]["decision"]["source"] == "researcher"
    assert result["selected_bundle_id"] == second_id
    assert [call["candidate_id"] for call in judge.calls] == [first_id, second_id, second_id]
    assert [call["evaluate_confirmation"] for call in judge.calls] == [False, False, True]
    assert "comparisons" not in result["research"]


def test_illegal_candidate_returns_evidence_and_lets_llm_correct_choice(inputs):
    contract = inputs[1]
    proposal, bundle_id = candidate(contract, "hist_gbdt")
    result, transport, judge = run(inputs, [
        proposal, turn(contract, "stop_and_promote", recommended_bundle_id="not-in-this-study"),
        turn(contract, "stop_and_promote", recommended_bundle_id=bundle_id),
    ])
    assert transport.contexts[-1]["feedback"][-1]["code"] == "promotion_requires_eligible_full_search_candidate"
    assert result["selected_bundle_id"] == bundle_id
    assert len(judge.calls) == 2 and result["confirmation_attempts"] == 1


@pytest.mark.parametrize("failure", ["turns", "transport"])
def test_exhaustion_retains_search_but_does_not_grant_private_evaluation(inputs, failure):
    proposal, bundle_id = candidate(inputs[1], "hist_gbdt")
    replies = [proposal]
    if failure == "transport":
        replies.extend(TransportResult("timeout", input_tokens=1, output_tokens=0) for _ in range(4))
    result, _, judge = run(
        inputs, replies, budget=DesignBudget(max_turns=1 if failure == "turns" else 5),
        sleep=lambda _: None,
    )
    expected = "research_budget_exhausted" if failure == "turns" else "transport_failed"
    assert result["status"] == expected
    assert result["selected_bundle_id"] is None
    assert result["confirmation_attempts"] == 0
    assert len(judge.calls) == 1 and not judge.calls[0]["evaluate_confirmation"]
    assert result["research"]["search_evidence"]["recent_candidates"][0]["bundle_id"] == bundle_id
    assert result["research"]["search_evidence"]["eligible_candidates"] == 1
    assert not (inputs[3] / "ready_for_holdout.json").exists()


def test_weak_attempt_is_evidence_not_approval_and_llm_can_ask_for_more_data(inputs):
    contract = inputs[1]
    good, _ = candidate(contract, "hist_gbdt")
    weak, weak_id = candidate(contract, "linear_regularized")

    def judge(candidate_path, *args, **kwargs):
        outcome = Evaluator()(candidate_path, *args, **kwargs)
        assert not kwargs["evaluate_confirmation"]
        if kwargs["candidate_id"] == weak_id:
            outcome["metrics"]["baseline_gain"] = -0.01
            outcome["search_qualified"] = False
        return outcome

    result, transport, _ = run(inputs, [
        good, weak, turn(contract, "needs_enrichment", reason="Current evidence does not cover operations",
                         missing_signals=["Known-at-decision measurements"]),
    ], evaluator=judge)
    context = transport.contexts[-1]
    assert context["exploration_status"]["measured_search_count"] == 2
    assert context["exploration_status"]["completed_official_count"] == 1
    assert context["previous_candidates"][-1]["search"]["search_qualified"] is False
    assert result["status"] == "needs_enrichment" and not result["confirmation_attempts"]
    assert result["enrichment"]["missing_signals"] == ["Known-at-decision measurements"]


@pytest.mark.parametrize("explicit", [False, True])
def test_valid_rule_requires_an_explicit_researcher_request(inputs, monkeypatch, explicit):
    import hashlib

    summary = {"eligible_rule": "constant_median", "primary_score": .9,
               "development_sha256": hashlib.sha256(inputs[2].read_bytes()).hexdigest()}
    monkeypatch.setattr(referee, "evaluate_search_rules", lambda *args: summary)
    proposal, _ = candidate(inputs[1], "hist_gbdt")
    replies = [proposal]
    if explicit:
        replies.append(turn(inputs[1], "deploy_rule", reason="Keep the approved simple rule"))
    result, _, judge = run(inputs, replies, budget=DesignBudget(max_turns=len(replies)))
    assert result["status"] == ("deploy_rule" if explicit else "research_budget_exhausted")
    assert (result.get("rule_recommendation") == summary) is explicit
    assert DesignJournal(inputs[3]).restore()["confirmation"] is None
    assert len(judge.calls) == 1
