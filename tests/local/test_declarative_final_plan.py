"""Planning-only contracts, no data bytes, scoring, or live model requests."""
import json

import pytest
from jsonschema import Draft202012Validator
from harness.contracts.common import canonical_sha256

from harness.model_lab.declarative_final_plan import (
    AssessmentCriterion, FinalPlanningAuthority, build_final_split_role_context,
    compile_final_split_plan, decode_final_split_plan, final_split_plan_schema,
)
from harness.model_lab.design_package import build_design_package
from harness.model_lab.split_designer import split_plan_wire_schema
from harness.model_lab.orchestration.schema import declarative_dev_schema

from test_design_package import agreement, config, ontology


def case(**updates):
    agreed = agreement()
    if updates:
        agreed = {**agreed, "accepted_terms": [], "decision_terms": updates}
    package = build_design_package(ontology=ontology(), design_agreement=agreed)
    base = {**config(), "group_col": None, "split_mode": "kfold", "feature_cols": ["x"],
            "gate": {}, "objective_spec": {"metric_id": "mae"}}
    authority = FinalPlanningAuthority(agreement_sha256=package.agreement_sha256,
        allow_research_criterion=True, allow_fit_scope_choice=True,
        confirmed_criterion=None, confirmed_fit_scope=None)
    return package, base, authority


def absolute(**updates):
    return {"mode": "absolute", "metric_id": "mae", "operator": "at_most", "threshold": 3.5,
            "comparison_rule_id": None, "min_gain": None, **updates}


def relative(**updates):
    return {"mode": "named_baseline_gain", "metric_id": "mae", "operator": "strict_improvement",
            "threshold": None, "comparison_rule_id": "constant_median", "min_gain": .1, **updates}


def proposal(**updates):
    return {"schema_version": "trusted-static-final-plan.v1", "split_mode": "kfold",
            "n_splits": 3, "confirmation_fraction": .2, "screen_fold_ids": ["fold-1", "fold-2"],
            "final_fit_scope": "development_excluding_confirmation", "assessment_criterion": absolute(),
            "rationale": "Use a delegated, pre-search absolute error criterion.", **updates}


def test_new_wire_closed_and_legacy_schemas_unchanged():
    native, dev = split_plan_wire_schema(), declarative_dev_schema()
    schema = final_split_plan_schema()
    validator = Draft202012Validator(schema)
    assert validator.is_valid(proposal())
    assert validator.is_valid(proposal(assessment_criterion=relative()))
    assert not validator.is_valid({k:v for k,v in proposal().items() if k != "final_fit_scope"})
    assert not validator.is_valid(proposal(source_code="untrusted"))
    for criterion in (absolute(), relative()):
        raw = proposal(assessment_criterion=criterion)
        assert decode_final_split_plan(json.dumps(raw)).model_dump(mode="json") == raw
    assert native == split_plan_wire_schema() and dev == declarative_dev_schema()
    assert "assessment_criterion" not in native["properties"]
    assert "assessment_criterion" not in dev["properties"]


@pytest.mark.parametrize("update", [
    {"final_fit_scope": "full_development_before_holdout"},
    {"confirmation_fraction": True}, {"confirmation_fraction": .9},
    {"n_splits": 6}, {"screen_fold_ids": ["fold-5"]},
    {"assessment_criterion": absolute(threshold=1.0, operator="at_least")},
    {"assessment_criterion": absolute(threshold=True)}, {"assessment_criterion": absolute(threshold=float("nan"))},
    {"assessment_criterion": absolute(threshold=-1)}, {"assessment_criterion": absolute(threshold=2.0, metric_id="accuracy", operator="at_least")},
    {"assessment_criterion": relative(comparison_rule_id="strongest")},
    {"assessment_criterion": relative(min_gain=-1)},
    {"assessment_criterion": relative(threshold=4)},
    {"assessment_criterion": {**absolute(), "extra": 1}},
])
def test_invalid_criteria_cannot_be_normalized(update):
    with pytest.raises(ValueError):
        decode_final_split_plan(proposal(**update))


def test_literal_duplicate_key_rejected():
    text = json.dumps(proposal()).replace('"final_fit_scope":', '"final_fit_scope":"search_only","final_fit_scope":')
    with pytest.raises(ValueError):
        decode_final_split_plan(text)


def test_compatible_plan_compiles_exact_fields_without_source_data():
    package, base, authority = case()
    result = compile_final_split_plan(proposal(), package, base, authority)
    assert result.prototype_compatible and result.blocking_reasons == ()
    assert result.contract.final_fit_scope == "development_excluding_confirmation"
    assert result.recipe["gate"] == {"mean_max": 3.5}
    assert result.recipe["objective_spec"] == {"metric_id": "mae", "params": {}}
    assert result.recipe["release_error_examples"] is False and result.recipe["release_regression_holdout_rows"] is False
    assert base["gate"] == {} and "final_fit_scope" not in base
    assert result.plan == proposal()


def test_higher_metric_threshold_direction_compiles():
    package, base, authority = case()
    base.update(task="multiclass", objective_spec={"metric_id": "accuracy"}, classes=["a", "b", "c"])
    plan = proposal(assessment_criterion=absolute(metric_id="accuracy", operator="at_least", threshold=.75))
    result = compile_final_split_plan(plan, package, base, authority)
    assert result.prototype_compatible and result.recipe["gate"] == {"mean_min": .75}


@pytest.mark.parametrize("base_changes, authority_changes, plan_changes", [
    ({"gate": {"mean_max": 2.5}}, {}, {}),
    ({"gate": {"mean_max": 3.5, "worst_max": 4}}, {}, {}),
    ({"final_fit_scope": "full_development_before_holdout"}, {}, {}),
    ({"objective_spec": {"metric_id": "rmse"}}, {}, {}),
    ({}, {"allow_research_criterion": False}, {}),
    ({}, {"allow_fit_scope_choice": False}, {}),
    ({}, {"agreement_sha256": "b"*64}, {}),
    ({}, {"confirmed_criterion": AssessmentCriterion.model_validate(absolute(threshold=2.5))}, {}),
    ({}, {"confirmed_fit_scope": "search_only"}, {}),
    ({"n_splits": 4}, {}, {}),
])
def test_no_weakening_or_implicit_choice(base_changes, authority_changes, plan_changes):
    package, base, authority = case()
    with pytest.raises(ValueError):
        compile_final_split_plan(proposal(**plan_changes), package, {**base, **base_changes},
                                 authority.model_copy(update=authority_changes))


def test_preserve_a_locked_worst_gate_and_exact_confirmed_criterion():
    package, base, authority = case()
    base["gate"] = {"worst_max": 3.5}
    authority = authority.model_copy(update={"allow_research_criterion": False,
                    "allow_fit_scope_choice": False, "confirmed_fit_scope": "development_excluding_confirmation",
                    "confirmed_criterion": AssessmentCriterion.model_validate(absolute())})
    result = compile_final_split_plan(proposal(), package, base, authority)
    assert result.prototype_compatible and result.recipe["gate"] == {"worst_max": 3.5}


def test_future_baseline_and_scope_are_typed_but_not_substituted():
    package, base, authority = case()
    for plan, reason in ((proposal(assessment_criterion=relative()), "named_baseline_gain_not_supported_by_current_judge"),
                        (proposal(final_fit_scope="search_only"), "final_fit_scope_not_supported_by_current_judge")):
        result = compile_final_split_plan(plan, package, base, authority)
        assert not result.prototype_compatible and reason in result.blocking_reasons
        assert result.contract is None and result.recipe is None
        assert result.plan == plan


def test_approved_comparator_not_silently_dropped():
    package, base, authority = case(rule_policy={"comparison_rule_id": "constant_median",
                                                "allowed_fallback_rule_ids": []})
    result = compile_final_split_plan(proposal(), package, base, authority)
    assert "agreed_comparison_not_supported_by_current_judge" in result.blocking_reasons
    with pytest.raises(ValueError):
        compile_final_split_plan(proposal(assessment_criterion=relative(comparison_rule_id="constant_mean")),
                                 package, base, authority)
    result = compile_final_split_plan(proposal(assessment_criterion=relative()), package, base, authority)
    assert not result.prototype_compatible and result.recipe is None


@pytest.mark.parametrize("extra,reason", [
    ({"secondary_gates": {"rmse_max": 3}}, "additional_gate_not_supported_by_current_judge"),
    ({"release_error_examples": True}, "aggregate_only_evaluation_required"),
    ({"rule_baselines": ["x"]}, "scope_requires_unsupported_static_evaluation"),
])
def test_unsupported_additional_requirements_are_blockers(extra, reason):
    package, base, authority = case()
    result = compile_final_split_plan(proposal(), package, {**base, **extra}, authority)
    assert reason in result.blocking_reasons and result.contract is None and result.recipe is None


def test_app_role_packet_has_only_allowed_metadata_no_authority_paths_or_protected_rows():
    package, base, authority = case()
    base["holdout_sha256"] = "c" * 64
    base["path"] = "/synthetic-secret"
    req = build_final_split_role_context(package=package, base_config=base, authority=authority,
                    metadata={"total_rows": 120, "n_groups": 6, "raw": ["SECRET_OBSERVATIONS"],
                              "target_summary": {"mean": 918273645}, "path": "/synthetic-secret"})
    assert req.role == "split_designer" and req.schema_name == "FinalSplitPlanProposal"
    assert json.loads(req.schema_json) == final_split_plan_schema()
    body = req.messages[1][1]
    assert all(value not in body for value in ("SECRET_OBSERVATIONS", "synthetic-secret", "918273645", "c" * 64,
                                               authority.agreement_sha256))
    payload = json.loads(body)
    assert payload["aggregate_structure"] == {"total_rows": 120, "n_groups": 6}
    assert payload["fixed_metric"]["metric_id"] == "mae"
    assert payload["research_criterion_delegated"] is True
    assert payload["capabilities"]["current_judge_final_fit_scopes"] == ["development_excluding_confirmation"]
    assert payload["capabilities"]["current_judge_has_execution_authority"] is False


def test_literal_fixture_capability_only_and_original_authority_bytes_preserved():
    package, base, authority = case()
    assert "fixture_evaluator_capability" not in authority.model_dump(mode="json")
    prior = compile_final_split_plan(proposal(assessment_criterion=relative()), package, base, authority)
    assert prior.contract is prior.recipe is prior.baseline_decision is prior.baseline_decision_sha256 is None
    assert not prior.prototype_compatible
    with pytest.raises(ValueError):
        compile_final_split_plan(proposal(assessment_criterion=relative()), package, base,
            authority.model_copy(update={"fixture_evaluator_capability": "production"}))
    with pytest.raises(ValueError):
        decode_final_split_plan(proposal(fixture_evaluator_capability="synthetic_named_baseline_v1"))


@pytest.mark.parametrize("margin", [0., .1, 10.])
def test_explicit_fixture_plan_compiles_exact_named_rule_and_margin(margin):
    package, base, authority = case(rule_policy={"comparison_rule_id": "constant_median",
                                                "allowed_fallback_rule_ids": []})
    authority = authority.model_copy(update={"fixture_evaluator_capability": "synthetic_named_baseline_v1"})
    plan = proposal(assessment_criterion=relative(min_gain=margin))
    result = compile_final_split_plan(plan, package, base, authority)
    assert result.prototype_compatible and not result.blocking_reasons
    assert result.recipe["gate"] == {"min_gain": margin}
    assert result.baseline_decision == {
        "schema_version": "trusted-static-fixture-baseline-plan.v1",
        "fixture_evaluator_capability": "synthetic_named_baseline_v1",
        "plan_sha256": canonical_sha256(result.plan),
        "authority_sha256": canonical_sha256(authority.model_dump(mode="json")),
        "agreement_sha256": package.agreement_sha256,
        "execution_contract_sha256": canonical_sha256(result.contract.model_dump(mode="json")),
        "recipe_sha256": canonical_sha256(result.recipe),
        "rule_id": "constant_median", "metric_id": "mae", "operator": "strict_improvement", "min_gain": margin,
    }
    assert result.baseline_decision_sha256 == canonical_sha256(result.baseline_decision)
    # This recipe cannot pass on equality at zero margin: the judge uses the
    # stock relative-only strict gain gate with no absolute threshold present.
    from harness.model_lab import referee
    recipe = referee.parse_recipe(result.recipe)
    assert not referee._passes_gain(recipe, {"baseline_gain": 0.0})
    assert referee._passes_gain(recipe, {"baseline_gain": margin or 0.01})
    with pytest.raises(ValueError):
        compile_final_split_plan(proposal(assessment_criterion=relative(comparison_rule_id="constant_mean")),
                                 package, base, authority)


def test_fixture_gain_requires_bound_pre_search_choice_and_exact_locked_margin():
    package, base, authority = case()
    authority = authority.model_copy(update={"fixture_evaluator_capability": "synthetic_named_baseline_v1",
                        "allow_research_criterion": False, "allow_fit_scope_choice": False,
                        "confirmed_fit_scope": "development_excluding_confirmation"})
    base["gate"] = {"min_gain": .1}
    plan = proposal(assessment_criterion=relative())
    # A user-configured gain value by itself does not delegate which rule.
    with pytest.raises(ValueError, match="comparator choice"):
        compile_final_split_plan(plan, package, base, authority)
    authority = authority.model_copy(update={"confirmed_criterion": AssessmentCriterion.model_validate(relative())})
    result = compile_final_split_plan(plan, package, base, authority)
    assert result.prototype_compatible
    for alternative in (relative(min_gain=.05), relative(comparison_rule_id="constant_mean"), absolute()):
        with pytest.raises(ValueError):
            compile_final_split_plan(proposal(assessment_criterion=alternative), package, base, authority)
    with pytest.raises(ValueError, match="existing gate"):
        compile_final_split_plan(plan, package, {**base, "gate": {"min_gain": .2}}, authority)


def test_fixture_comparison_identity_changes_decision_digest_and_no_automatic_rule():
    package, base, authority = case()
    authority = authority.model_copy(update={"fixture_evaluator_capability": "synthetic_named_baseline_v1"})
    left = compile_final_split_plan(proposal(assessment_criterion=relative(comparison_rule_id="constant_mean")),
                                    package, base, authority)
    right = compile_final_split_plan(proposal(assessment_criterion=relative()), package, base, authority)
    assert left.recipe["gate"] == right.recipe["gate"]
    assert left.baseline_decision_sha256 != right.baseline_decision_sha256
    assert left.baseline_decision["rule_id"] != right.baseline_decision["rule_id"]
    absolute_result = compile_final_split_plan(proposal(), package, base, authority)
    assert absolute_result.prototype_compatible and absolute_result.baseline_decision is None
    absolute_with_agreed_ref, _, _ = case(rule_policy={"comparison_rule_id": "constant_median"})
    with_ref_auth = authority.model_copy(update={"agreement_sha256": absolute_with_agreed_ref.agreement_sha256})
    blocked = compile_final_split_plan(proposal(), absolute_with_agreed_ref, base, with_ref_auth)
    assert not blocked.prototype_compatible and blocked.recipe is None and blocked.baseline_decision is None


def test_fixture_capability_context_only_from_trusted_authority():
    package, base, authority = case()
    for name in (None, "synthetic_named_baseline_v1"):
        selected = authority.model_copy(update={"fixture_evaluator_capability": name})
        wire = build_final_split_role_context(package=package, base_config=base, authority=selected,
                    metadata={"total_rows": 200, "fixture_evaluator_capability": "untrusted override"})
        caps = json.loads(wire.messages[1][1])["capabilities"]
        assert caps["fixture_only"] and caps["fixture_evaluator_capability"] == name
        assert ("named_baseline_gain" in caps["current_judge_criterion_modes"]) == bool(name)
        assert caps["current_judge_has_execution_authority"] is False and caps["official_evaluation"] is False
        assert "fixture_evaluator_capability" not in json.loads(wire.schema_json)["properties"]


def test_actual_app_plan_capability_distinct_never_implied_from_fixture():
    from harness.model_lab.declarative_assessment import _verified_compilation
    package, base, authority = case()
    authority = authority.model_copy(update={"app_evaluator_capability":"app_owned_named_baseline_v1"})
    result = compile_final_split_plan(proposal(assessment_criterion=relative()),package,base,authority)
    assert result.prototype_compatible and result.fixture_evaluator_capability is None
    assert result.app_evaluator_capability=="app_owned_named_baseline_v1"
    assert result.baseline_decision["schema_version"]=="trusted-static-app-baseline-plan.v1"
    assert result.baseline_decision["app_evaluator_capability"]=="app_owned_named_baseline_v1"
    assert _verified_compilation(result, app_owned=True)[4] == result.baseline_decision
    with pytest.raises(ValueError):
        _verified_compilation(result)
    both=authority.model_copy(update={"fixture_evaluator_capability":"synthetic_named_baseline_v1"})
    with pytest.raises(ValueError):
        compile_final_split_plan(proposal(assessment_criterion=relative()),package,base,both)


def test_actual_plan_cannot_use_synthetic_source_claim(tmp_path):
    from test_assessment_worker import _launch, ROOT
    from harness.model_lab.orchestration import DesignBudget, IterativeDesignController
    from harness.model_lab.orchestration.declarative_controller import run_prospective_host_search
    project,claim,session,_,_=_launch(tmp_path)
    package,base,authority=case()
    authority=authority.model_copy(update={"app_evaluator_capability":"app_owned_named_baseline_v1"})
    result=compile_final_split_plan(proposal(assessment_criterion=relative()),package,base,authority)
    controller=IterativeDesignController(session.transport,prompts_dir=ROOT/"prompts",
        budget=DesignBudget(search_only=True,max_turns=4,max_tokens=None,max_runtime_seconds=60,allow_library_install=False),
        llm_owned_research=True)
    with pytest.raises(ValueError,match="cannot relabel synthetic"):
        run_prospective_host_search(controller,package,result,project/"input.csv",project/"run",
              plan_receipt_sha256="a"*64,claim=claim)
    assert not (project/"run").exists()
