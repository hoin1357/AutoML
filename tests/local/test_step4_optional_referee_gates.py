from hashlib import sha256

import pytest

from harness.model_lab import referee
from harness.model_lab.champion_challenger import _gate_failures
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
)

from test_design_package import agreement, config, ontology
from test_v33_referee_core import _chronological_recipe


def test_contract_and_referee_recipe_accept_missing_and_partial_gates():
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = config()
    settings.pop("gate")
    contract = build_execution_contract(package, settings)
    assert contract == build_execution_contract(package, {**settings, "gate": {}})
    assert contract.gate == execution_contract_to_referee_recipe(contract)["gate"] == {}

    raw = _chronological_recipe()
    raw.pop("gate")
    assert referee.parse_recipe(raw).gate == {}
    assert referee.parse_recipe({**raw, "gate": {"worst_max": 4}}).gate == {"worst_max": 4}
    for invalid in (None, {"mean_min": 0}, {"mean_max": True}, {"min_gain": -1}):
        with pytest.raises(ValueError):
            referee.parse_recipe({**raw, "gate": invalid})


@pytest.mark.parametrize(
    "gate,secondary,gain,expected",
    [
        ({}, {}, 0, False),
        ({}, {}, 1e-15, True),
        ({"min_gain": 0}, {}, 0, False),
        ({"min_gain": .25}, {}, .25, True),
        ({"min_gain": .25}, {}, .249, False),
        ({"min_gain": 0}, {"rmse_max": 1}, 0, True),
        ({"mean_max": 1, "worst_max": 2, "min_gain": 0}, {}, 0, True),
        ({}, {}, None, False),
    ],
)
def test_default_gain_is_strict_and_registered_gain_is_inclusive(gate, secondary, gain, expected):
    recipe = referee.parse_recipe(_chronological_recipe(gate=gate, secondary_gates=secondary))
    metrics = {"mae": 1, referee._worst_metric(recipe): 2, "rmse": 1, "baseline_gain": gain}
    assert referee._passes_gain(recipe, metrics) is expected
    assert ("min_gain" not in _gate_failures(recipe, metrics)) is expected


def test_supplied_primary_and_secondary_gates_are_both_enforced():
    recipe = referee.parse_recipe(_chronological_recipe(gate={"mean_max": 1}, secondary_gates={"rmse_max": 2}))
    assert referee._passes(recipe, {"mae": 1, "rmse": 2})
    assert not referee._passes(recipe, {"mae": 1.01, "rmse": 2})
    assert not referee._passes(recipe, {"mae": 1, "rmse": 2.01})
    assert not referee._passes(recipe, {"mae": 1})


def _search_input():
    return (
        b"origin,target_on,released,code,x,x_release,outcome\n"
        b"2025-01-01,2025-01-01,2025-01-01,A,10,2025-01-01,0\n"
        b"2025-01-02,2025-01-02,2025-01-02,A,20,2025-01-02,0\n"
        b"2025-01-03,2025-01-03,2025-01-03,A,30,2025-01-03,1\n"
        b"2025-01-04,2025-01-04,2025-01-04,A,40,2025-01-04,1\n"
        b"2025-01-05,2025-01-05,2025-01-05,locked,hidden,2025-01-05,hidden\n"
    )


def test_rule_search_without_candidate_ignores_locked_rows_and_refuses_sealed_content(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    content = _search_input()
    path = tmp_path / "development.csv"
    path.write_bytes(content)
    document = _chronological_recipe(gate={})
    result = referee.evaluate_search_rules(document, path)
    assert result["eligible_rule"] == result["strongest_baseline"]
    assert result["primary_score"] == result["strongest_baseline_score"] == 1.0
    assert result["development_sha256"] == sha256(content).hexdigest()
    assert not ledger.exists()

    gated = referee.evaluate_search_rules({**document, "holdout_sha256": "e" * 64, "gate": {"mean_max": 0}}, path)
    assert gated["eligible_rule"] is None
    assert gated["strongest_baseline_score"] == 1.0
    with pytest.raises(ValueError, match="sealed holdout SHA-256"):
        referee.evaluate_search_rules({**document, "holdout_sha256": result["development_sha256"]}, path)


@pytest.mark.parametrize(
    "gain,leakage,parity,qualified,status",
    [
        (0.0, True, 0.0, False, "QUALIFIED"),
        (0.1, True, 1e-5, True, "QUALIFIED"),
        (0.1, True, 1.01e-5, False, "DISQUALIFIED_REPRODUCIBILITY"),
        (0.1, False, 0.0, False, "DISQUALIFIED_LEAKAGE"),
    ],
)
def test_no_numeric_gate_still_requires_gain_leakage_and_reproducibility(
    monkeypatch, gain, leakage, parity, qualified, status,
):
    recipe = referee.parse_recipe(_chronological_recipe(gate={}))
    search = referee.prepare_frame(_search_input(), recipe, search_only=True)
    subsets = referee.all_feature_subsets(search, recipe)

    def measured(*args):
        return {
            "metrics": {"mae": 1.0 - gain, "baseline_gain": gain},
            "folds": [], "worst_fold": "fold-1", "error_diagnostics": {},
            "leakage_check": {"passed": leakage, "max_error": 0, "checks": []},
            "reproducibility": {"passed": parity <= referee.TOLERANCE, "max_error": parity},
        }

    monkeypatch.setattr(referee, "_evaluate_subset", measured)
    report, search_qualified, rule = referee._full_search("", search, recipe, subsets)
    assert search_qualified is qualified
    assert report["status"] == status
    assert referee._allows_rule_fallback(recipe, report, rule) is (gain == 0 and leakage and parity <= referee.TOLERANCE)
    folds = referee.make_folds(search, recipe)
    confirmation = referee._confirm_candidate("", search, recipe, folds, subsets["all_features"], subsets["all_features"])
    assert confirmation["passed"] is qualified
