"""Optional named rule restrictions come from the already accepted Studio consultation."""
from copy import deepcopy

import pytest

from harness.contracts.common import canonical_sha256
from harness.contracts.consultation import DecisionTerms, RulePolicy, render_consultation_offer
from harness.studio_rule_consent import bind_studio_customer_decision
from test_studio_semantic_consultation import OPEN, scenario

pytestmark = pytest.mark.local_contract


def bind(agreement):
    return bind_studio_customer_decision(None, consultation_receipt=agreement["consultation_receipt"],
                                         transcript=agreement["transcript"])


@pytest.mark.parametrize(("comparator", "fallback"), [
    ("constant_median", ["constant_median"]),
    ("constant_median", []),
    ("constant_median", None),
    (None, ["constant_mean"]),
    (None, []),
    ("constant_median", ["constant_mean", "constant_median"]),
])
def test_studio_handoff_binds_visible_comparison_and_separate_fallback(tmp_path, comparator, fallback):
    run, draft, _ = scenario(tmp_path)
    policy = {"comparison_rule_id": comparator, "allowed_fallback_rule_ids": fallback}
    draft["payload"]["decision_terms"]["rule_policy"] = policy
    agreement = run("rule_policy", [OPEN, "수락합니다."], [draft])
    decision = bind(agreement)
    assert decision.terms["rule_policy"] == policy
    assert decision.handoff["decision_terms"]["comparison"] == "최빈값"  # prose is independent
    text = agreement["transcript"][1]["text"]
    comparison_line = next(line for line in text.splitlines() if line.startswith("비교용 규칙"))
    fallback_line = next((line for line in text.splitlines() if line.startswith("모델 대신 사용할 수 있는 규칙")), None)
    assert (comparator or "지정 안 함") in comparison_line
    if fallback is None:
        assert fallback_line is None
    elif fallback:
        positions = [fallback_line.index(f'"{item}"') for item in fallback]
        assert positions == sorted(positions)
    else:
        assert fallback_line.endswith("없음")


@pytest.mark.parametrize("bad", [
    {"comparison_rule_id": " constant_mean", "allowed_fallback_rule_ids": []},
    {"comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": ["constant_mean", "constant_mean"]},
    {"comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": [f"rule_{i}" for i in range(33)]},
    {"comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": [True]},
    {"comparison_rule_id": "x\n승인", "allowed_fallback_rule_ids": []},
    {"comparison_rule_id": "x\u202e", "allowed_fallback_rule_ids": []},
    {"comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": [], "autodeploy": True},
])
def test_rule_policy_cannot_be_implicit_ambiguous_or_malformed(bad):
    with pytest.raises(ValueError):
        RulePolicy.model_validate(bad)


def test_no_named_policy_is_serialized_or_inferred_from_freeform_existing_comparator(tmp_path):
    run, draft, _ = scenario(tmp_path)
    original = draft["payload"]["decision_terms"]
    parsed = DecisionTerms.model_validate(original)
    assert parsed.rule_policy is None
    name = "rule_policy"
    assert name not in parsed.model_dump(mode="json")
    assert render_consultation_offer(draft["payload"]) == render_consultation_offer({
        **draft["payload"], "decision_terms": {**original, name: None}})
    assert name not in bind(run("legacy", [OPEN, "수락합니다."], [draft])).terms


@pytest.mark.parametrize("change", ["display", "handoff"])
def test_exact_confirmed_rule_policy_cannot_be_hidden_or_swapped(tmp_path, change):
    run, draft, _ = scenario(tmp_path)
    draft["payload"]["decision_terms"]["rule_policy"] = {
        "comparison_rule_id": "constant_median",
        "allowed_fallback_rule_ids": ["constant_median"],
    }
    agreement = deepcopy(run("accepted", [OPEN, "수락합니다."], [draft]))
    receipt = agreement["consultation_receipt"]
    if change == "display":
        offer = agreement["transcript"][1]
        offer["text"] = "\n".join(line for line in offer["text"].splitlines()
                                   if not line.startswith("모델 대신 사용할 수 있는 규칙"))
        receipt["transcript_prefix_sha256"] = canonical_sha256(agreement["transcript"])
    elif change == "handoff":
        call = receipt["calls"][-1]
        call["envelope"]["payload"]["decision_terms"]["rule_policy"]["allowed_fallback_rule_ids"] = ["constant_mean"]
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    with pytest.raises(ValueError):
        bind(agreement)


def test_comparator_only_does_not_create_a_fallback_restriction_or_another_prompt(tmp_path):
    run, draft, _ = scenario(tmp_path)
    draft["payload"]["decision_terms"]["rule_policy"] = {"comparison_rule_id": "constant_median"}
    agreement = run("comparison_only", [OPEN, "수락합니다."], [draft])
    assert bind(agreement).terms["rule_policy"] == {
        "comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": None,
    }
    assert len(agreement["transcript"]) == 3
    assert "모델 대신 사용할 수 있는 규칙" not in agreement["transcript"][1]["text"]
