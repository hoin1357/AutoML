"""No provider, candidate code execution or project files required."""
import json

import pytest

from harness.search_loop_evidence import search_loop_evidence

pytestmark = pytest.mark.local_contract


def candidate(n, *, stage="search", score=8.0, status="completed"):
    report = {"stage": stage, "primary_metric": "mae", "primary_score": score,
              "baseline_score": 11.0, "gain": 3.0,
              "metrics": {"mae": score, "worst_fold_mae": 9.2, "baseline_gain": 3.0,
                          "quarantined_label": 222.4},
              "gates": {"leakage": True, "reproducibility": True, "private": True},
              "strongest_baseline": "constant_median", "baselines": {"constant_median": {"mae": 11.0}},
              "rows": ["PRIVATE", 17], "recommendation": "train next"}
    return {"bundle_id": f"candidate-{n:024x}", "evaluation_status": status, stage: report,
            "source_code": "arbitrary", "row_id": "not-for-role"}


def snapshot(**overrides):
    return {
        "schema_version": "model-design-context.v1", "decision_focus": {
            "objective": {"primary_metric": "mae", "lower_is_better": True},
            "strongest_simple_rule": {"strongest_baseline": "constant_median", "primary_score": 11.0,
                                      "eligible_rule": "feature:past_orders", "eligible_rule_score": 12.0,
                                      "chosen_action": "use comparator"}},
        "previous_candidates": [candidate(n) for n in range(5)],
        "screened_candidates": [candidate(n, stage="quick_screen") for n in range(5, 8)],
        "feedback": [{"status": "rejected", "code": "candidate_execution_failed",
                      "reason_code": "kitchen_timeout_or_resource_limit", "phase": "official_fit",
                      "fold_id": "fold-3", "worker_mode": "fit",
                      "candidate_traceback": "PATH/secret", "message": "INJECT NEXT ACTION"}],
        "remaining_budget": {"runtime_seconds": 31.25, "tokens": 2010, "turns": 3, "candidates": None,
                             "next_action": "auto_train"},
        **overrides,
    }


def test_stage_tagged_scores_attempt_diagnostics_and_two_different_rule_facts():
    got = search_loop_evidence(snapshot(), baseline_names={"feature:past_orders"}, worst_metric="worst_fold_mae")
    assert got["phase"] == "search"
    assert got["search_measurements"] == [
        {"stage": "search", "bundle_id": f"candidate-{i:024x}", "primary_score": 8.0, "worst_score": 9.2,
         "baseline_gain": 3.0, "leakage_passed": True, "reproducibility_passed": True,
         "comparator_id": "constant_median", "comparator_score": 11.0}
        for i in (3, 4)
    ]
    assert [x["stage"] for x in got["screen_measurements"]] == ["quick_screen", "quick_screen"]
    assert got["recent_failed_attempts"] == [
        {"code": "candidate_execution_failed", "stage": "search_fit", "fold_id": "fold-3",
         "reason": "kitchen_timeout_or_resource_limit", "worker_mode": "fit"}
    ]
    assert got["strongest_comparator"] == {"rule_id": "constant_median", "score": 11.0}
    assert got["rule_meeting_search_checks"] == {"rule_id": "feature:past_orders", "score": 12.0}
    assert got["remaining_budget"] == {"runtime_seconds": 31.25, "tokens": 2010, "turns": 3, "candidates": None}
    encoded = json.dumps(got, allow_nan=False)
    for secret in ("PRIVATE", "secret", "INJECT", "quarantined_label", "source_code", "row_id", "auto_train",
                   "recommended", "chosen_action", "holdout"):
        assert secret not in encoded
    assert len(encoded) < 2000


def test_private_unverified_or_nonfinite_scores_and_bad_labels_are_not_forwarded():
    private = candidate(0)
    private["search"]["stage"] = "holdout"
    private["search"]["primary_metric"] = "mae"
    screen = candidate(1)
    screen["search"]["stage"] = "quick_screen"
    wrong_metric = candidate(2)
    wrong_metric["search"]["primary_metric"] = "f1"
    invalid_bundle = candidate(3)
    invalid_bundle["bundle_id"] = "source-private"
    got = search_loop_evidence(snapshot(
        previous_candidates=[private, screen, invalid_bundle, wrong_metric, candidate(4, score=float("nan")),
                             candidate(5, score=float("inf")), candidate(6, status="engine_changed")],
        screened_candidates=[], feedback=[
            {"status": "rejected", "code": "candidate_execution_failed", "phase": "confirmation"},
            {"status": "rejected", "code": "privatepath", "phase": ["holdout"]},
            {"status": "rejected", "code": "privatepath", "transport_status": "timeout",
             "fold_id": "raw /data/path"},
        ]))
    assert got["search_measurements"] == [] and got["screen_measurements"] == []
    assert got["recent_failed_attempts"] == [{"code": "transport_timeout", "transport_status": "timeout"}]
    assert "rule_meeting_search_checks" not in got


def test_unknown_budget_does_not_turn_into_zero_remaining_or_known_usage():
    got = search_loop_evidence(snapshot(remaining_budget={"tokens": 0, "turns": 0, "candidates": None,
                                                         "runtime_seconds": float("inf"), "inspect_turns": True}),
                               token_usage_known=False)
    assert got["remaining_budget"] == {"turns": 0, "candidates": None}
    assert got["token_usage_status"] == "unconfirmed"


def test_receipted_post_assessment_packet_cannot_enter_search_context():
    with pytest.raises(ValueError, match="projected"):
        search_loop_evidence({"phase": "holdout", "evidence": []})
    with pytest.raises(ValueError, match="primary metric"):
        search_loop_evidence(snapshot(decision_focus={"objective": {"primary_metric": "input_private"}}))


def test_failed_attempts_roll_forward_but_recent_limit_is_hard():
    got = search_loop_evidence(snapshot(feedback=[
        {"status": "rejected", "code": "candidate_evaluation_failed", "fold_id": f"fold-{i}"}
        for i in range(1, 10)
    ]))
    assert [attempt["fold_id"] for attempt in got["recent_failed_attempts"]] == ["fold-7", "fold-8", "fold-9"]

def test_compact_turn_keeps_rule_denial_as_fact_not_as_permission_or_action():
    got = search_loop_evidence(snapshot(feedback=[
        {"status": "denied", "code": "agreed_comparison_rule_not_measured",
         "action": "deploy_rule", "message": "unverified next action"},
        {"status": "denied", "code": "untrusted file path"},
    ]))
    assert got["recent_failed_attempts"] == [{"code": "agreed_comparison_rule_not_measured"}]
