"""Named Studio rule decisions use Search facts, never labels from a future assessment."""
from types import SimpleNamespace
import pytest

from harness._artifact_io import read_json
from harness.model_lab import referee
from harness.model_lab.orchestration import rule_selection as rules

pytestmark = pytest.mark.local_contract


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    data = tmp_path / "development.csv"
    data.write_text("id,setting,outcome\n" + "".join(
        f"R{i},{(i*3)%7},{100 if i%10==0 else 0}\n" for i in range(160)), encoding="utf8")
    recipe = {"task": "regression", "target_col": "outcome", "feature_cols": ["setting"],
              "row_id_col": "id", "split_mode": "kfold", "confirmation_fraction": .2, "n_splits": 3,
              "holdout_sha256": "f" * 64, "rule_baselines": []}
    policy = {"comparison_rule_id": "constant_median",
              "allowed_fallback_rule_ids": ["constant_median", "constant_mean"]}
    pkg = SimpleNamespace(decision_terms={"rule_policy": policy}, agreement_sha256="a"*64)
    return recipe, data, policy, pkg


def test_role_can_pick_authorized_nonleading_rule_and_freeze_it_exactly(example, tmp_path):
    recipe, data, policy, pkg = example
    facts = rules.measure(recipe, data, policy, pkg.agreement_sha256)
    assert facts["strongest_baseline"] == "constant_median"
    assert set(facts["choice_evidence"]["eligible_rules"]) == {"constant_median", "constant_mean"}
    chosen = rules.bind(facts, "constant_mean", "Use the specifically authorized smoothed fallback.", "regression")
    assert chosen["comparison_rule_id"] == "constant_median"
    assert chosen["selected_search_score"] > chosen["comparison_search_score"]
    result = rules.freeze(recipe, data, tmp_path / "frozen", pkg, chosen)
    assert result["deployed_rule"] == "constant_mean"
    assert result["comparison_rule_id"] == result["strongest_baseline"] == "constant_median"
    assert read_json(tmp_path / "frozen/rule_recommendation.json")["eligible_rule"] == "constant_mean"
    assert not (tmp_path / "ledger/holdouts").exists()
    assert not (tmp_path / "ledger/confirmations").exists()


@pytest.mark.parametrize("selection,reason", [(None, "choose automatically"), ("constant_mean", "  "),
                                               ("constant_MEDIAN", "nearly matches"), ("unknown", "guess")])
def test_missing_ambiguous_or_unknown_id_never_implies_best_rule(example, selection, reason):
    recipe, data, policy, pkg = example
    facts = rules.measure(recipe, data, policy, pkg.agreement_sha256)
    assert rules.bind(facts, selection, reason, "regression") is None


@pytest.mark.parametrize("policy", [{"comparison_rule_id": "unknown", "allowed_fallback_rule_ids":["constant_mean"]},
                                   {"allowed_fallback_rule_ids":["constant_median"]},
                                   {"comparison_rule_id":"constant_median", "allowed_fallback_rule_ids":[]}])
def test_explicit_constraints_prevent_disallowed_freeze(example, policy):
    recipe, data, _, pkg = example
    facts = rules.measure(recipe, data, policy, pkg.agreement_sha256)
    assert rules.bind(facts, "constant_mean", "choose the mean", "regression") is None


@pytest.mark.parametrize("policy", [None, {}, {"allowed_fallback_rule_ids": None},
                                     {"allowed_fallback_rule_ids": ["constant_mean"]}])
def test_in_scope_exact_choice_does_not_require_new_customer_approval(example, tmp_path, policy):
    recipe, data, _, pkg = example
    pkg.decision_terms = {"rule_policy": policy} if policy is not None else {}
    facts = rules.measure(recipe, data, policy, pkg.agreement_sha256)
    assert "eligible_rule" not in facts
    assert facts["strongest_baseline"] == "constant_median"
    chosen = rules.bind(facts, "constant_mean", "Test the smoothed rule on the locked data.", "regression")
    assert chosen["comparison_rule_id"] is None
    assert chosen["comparison_search_score"] is None
    result = rules.freeze(recipe, data, tmp_path / "frozen", pkg, chosen)
    assert result["deployed_rule"] == "constant_mean"
    assert result["strongest_baseline"] == "constant_median"
    assert not (tmp_path / "ledger" / "holdouts").exists()


def test_changed_selection_agreement_or_receipt_rejected_before_freeze(example,tmp_path):
    recipe, data, policy, pkg = example
    measured = rules.measure(recipe, data, policy, pkg.agreement_sha256)
    selected = rules.bind(measured, "constant_mean", "choose approved mean", "regression")
    for key, value in (("selected_search_score", -999), ("agreement_sha256", "0"*64),
                       ("recommended_rule_id", "constant_median"), ("policy_sha256", "1"*64)):
        with pytest.raises(ValueError, match="not bound"):
            rules.freeze(recipe, data, tmp_path/"frozen", pkg, {**selected, key:value})
        assert not (tmp_path/"frozen").exists()
    assert not (tmp_path/"ledger"/"holdouts").exists()

@pytest.mark.parametrize("policy", [None, {}, {"comparison_rule_id": None, "allowed_fallback_rule_ids": None}])
def test_unrestricted_legacy_rule_path_is_unchanged(policy):
    rules.require_legacy_fallback_unrestricted(policy)


@pytest.mark.parametrize("policy", [
    {"comparison_rule_id": "constant_mean"}, {"allowed_fallback_rule_ids": []},
    {"allowed_fallback_rule_ids": ["constant_mean"]},
])
def test_legacy_cannot_ignore_explicit_constraints(policy):
    with pytest.raises(ValueError, match="Studio named-rule"):
        rules.require_legacy_fallback_unrestricted(policy)


def test_incompatible_explicit_comparator_is_feedback_not_inferred(example):
    recipe, data, policy, pkg = example
    facts = rules.measure(recipe, data, {**policy, "comparison_rule_id": "not_registered"}, pkg.agreement_sha256)
    assert rules.choice_denial(facts, "constant_mean", "test this rule", "regression") == "agreed_comparison_rule_not_measured"
    assert rules.bind(facts, "constant_mean", "test this rule", "regression") is None
