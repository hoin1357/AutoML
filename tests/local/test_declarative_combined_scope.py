"""Synthetic structural compatibility checks; no source data, stores or scores."""
import copy

import pytest

from harness.model_lab.declarative_combined_plan import CombinedOuterSplitPlan, CombinedPublisherDescriptor
from harness.model_lab.declarative_combined_scope import (
    CombinedScopeReason as Reason, CombinedScopeRejected, validate_combined_outer_lock,
    validate_combined_scope, validate_combined_inner_recipe,
)
from harness.model_lab.design_package import build_design_package, build_execution_contract, execution_contract_to_referee_recipe
from harness.service_ontology.catalog import ServiceOntology


_ROLES = {"obs_id": "key", "alt_id": "key", "site_code": "group", "batch_code": "group",
          "measure": "input", "result": "outcome", "other_result": "outcome", "event_day": "clock"}


def _descriptor():
    return CombinedPublisherDescriptor.model_validate(dict(
        schema_version="combined-publisher-descriptor.v2", table_id="input",
        columns=[dict(name=name, role=role, data_type="date" if role == "clock" else "number", unit=None)
                 for name, role in _ROLES.items()],
        documented_grain_keys=[["obs_id"], ["alt_id"], ["obs_id", "alt_id"], ["site_code"]],
        documented_group_keys=[["site_code"], ["batch_code"], ["site_code", "batch_code"]],
        observation_description="Invented physical observation dictionary.",
        documented_independence_basis={"kind": "separate_observations_documented",
                                       "description": "Invented independently sampled physical observations."}))


def _plan(**updates):
    return CombinedOuterSplitPlan.model_validate(dict(
        schema_version="combined-outer-split-plan.v1", task="regression", target_col="result",
        grain_columns=["obs_id"], row_grain_table=None, strategy="position_hash", group_cols=[],
        fraction_numerator=1, fraction_denominator=5, seed=17,
        decision_time="At observation before result.", prediction_horizon="Same observation.",
        rationale="An invented documented static split.") | updates)


def _package(plan, *, terms_updates=None, entity_grain=None, hidden_alias=False):
    grain = list(plan.grain_columns) if entity_grain is None else entity_grain
    terms = dict(original_option="Invented observation prediction", keep_original=True,
                 action="Predict one observation", decision_time="같은 관측의 사전 측정 시점",
                 comparison="Compare a baseline", grain_columns=[{"table_id":"input","column":name} for name in plan.grain_columns],
                 row_grain_table=plan.row_grain_table,
                 signal_columns=[{"table_id":"input","column":"measure"}],
                 outcome_columns=[{"table_id":"input","column":plan.target_col}],
                 accepted_external_tables=[], rejected_external_tables=[],
                 prediction_kind="quantity" if plan.task == "regression" else "category",
                 prediction_horizon="같은 관측 결과를 예측")
    terms.update(terms_updates or {})
    prop_roles = {name: ("key" if name in grain else "outcome" if name == plan.target_col else
                         "input" if name == "measure" else "metadata") for name in _ROLES}
    properties = [dict(name=name, data_type="date" if role == "clock" else "number",
                       meaning="Invented field", role=prop_roles[name],
                       availability="after_outcome" if name == plan.target_col else "static",
                       sources=[{"table_id":"input","column":name}]) for name, role in _ROLES.items()]
    agreement = dict(recommended_track="predictive_modeling", decision_grain="one invented observation",
                     decision_time=terms["decision_time"], accepted_terms=[], decision_terms=terms)
    if hidden_alias:
        alias = dict(name="hidden_measure", data_type="number", meaning="Invented alias",
                     role="input", availability="static")
        if hidden_alias == "derived":
            alias.update(derived_from=[{"entity_id":"observations","property":"site_code"}], transformation="copy")
        else:
            alias["sources"] = [{"table_id":"input","column":"site_code"}]
        properties.append(alias)
        # The legacy-style package can carry pinned approved properties
        # separately from the consultation's signals. This foundation must
        # independently reject the physical protected lineage.
        agreement["approved_inputs"] = ["measure", "hidden_measure"]
    ontology = ServiceOntology.model_validate(dict(
        service_id="synthetic-scope", service_name="Invented scope", scope="Synthetic metadata only",
        inventory=[dict(table_id="input", source_url="urn:invented", asset="invented.csv", table="input",
                        status="profiled", grain="observation", rows=100, sha256="a"*64,
                        columns=[dict(name=name, data_type="date" if role=="clock" else "number",
                                      meaning="Invented field") for name, role in _ROLES.items()])],
        entities=[dict(entity_id="observations", description="Invented observations", grain="one observation",
                       status="materialized" if grain else "defined", key=grain, properties=properties)]))
    return build_design_package(ontology=ontology, design_agreement=agreement)


def _inner(package, plan, **updates):
    metric = {"regression":"mae", "binary":"brier", "multiclass":"accuracy"}[plan.task]
    settings = dict(task=plan.task, target_col=plan.target_col, target_source={"table_id":"input","column":plan.target_col},
                    feature_cols=["measure"], row_id_col=plan.grain_columns[0] if plan.grain_columns else None,
                    group_col=plan.group_cols[0] if plan.group_cols else None,
                    split_mode="group_kfold" if plan.group_cols else "kfold", n_splits=3,
                    confirmation_fraction=.2, screen_fold_ids=["fold-1"], holdout_sha256="b"*64,
                    objective_spec={"metric_id":metric}, seed=123)
    return build_execution_contract(package, settings | updates)


def _pins(plan, descriptor):
    return dict(expected_plan_sha256=plan.plan_sha256, expected_descriptor_sha256=descriptor.descriptor_sha256)


def _scope(plan, descriptor, package, **updates):
    return validate_combined_scope(plan, descriptor, package, **(_pins(plan, descriptor) | updates))


def _checked(plan, descriptor, package, contract, recipe=None, **updates):
    if recipe is None:
        recipe = execution_contract_to_referee_recipe(contract)
    return validate_combined_inner_recipe(plan, descriptor, package, contract, recipe,
                                          **(_pins(plan, descriptor) | updates))


def _fails(reason, function, *args, **kwargs):
    with pytest.raises(CombinedScopeRejected) as caught:
        function(*args, **kwargs)
    assert caught.value.reason is reason
    assert str(caught.value) == caught.value.code == reason.value


def test_exact_structural_lock_allows_same_scope_prose_paraphrase_and_preserves_recipe():
    descriptor, plan = _descriptor(), _plan()
    package = _package(plan)
    contract = _inner(package, plan)
    before = copy.deepcopy(execution_contract_to_referee_recipe(contract))
    validate_combined_outer_lock(plan, descriptor, **_pins(plan, descriptor))
    assert _scope(plan, descriptor, package) is None
    assert _checked(plan, descriptor, package, contract, before) is None
    assert execution_contract_to_referee_recipe(contract) == before
    assert plan.decision_time != package.decision_time  # structural check only; no prose inference


def test_independent_position_outer_allows_any_compatible_inner_static_method():
    descriptor, plan = _descriptor(), _plan(task="multiclass")
    package = _package(plan)
    for settings in ({"split_mode":"kfold"}, {"split_mode":"stratified_kfold"},
                     {"split_mode":"group_kfold","group_col":"site_code"}):
        assert _checked(plan, descriptor, package, _inner(package, plan, **settings)) is None
    _fails(Reason.GROUP_UNDOCUMENTED, _checked, plan, descriptor, package,
           _inner(package, plan, split_mode="group_kfold", group_col="alt_id"))
    _fails(Reason.GROUP_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, split_mode="kfold", group_col="site_code"))


def test_group_outer_keeps_same_documented_group_no_unrelated_stratification():
    descriptor = _descriptor()
    plan = _plan(task="multiclass", strategy="group_hash", group_cols=["site_code"])
    package = _package(plan)
    assert _checked(plan, descriptor, package, _inner(package, plan)) is None
    _fails(Reason.GROUP_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, split_mode="group_kfold", group_col="batch_code"))
    _fails(Reason.GROUP_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, split_mode="stratified_kfold", group_col=None))
    explicit_ratio = _package(plan, terms_updates={"preserve_class_ratio": True})
    _fails(Reason.GROUP_STRATIFICATION_UNSUPPORTED, _scope, plan, descriptor, explicit_ratio)


def test_row_grain_stays_keyless_without_manufacturing_observation_id():
    descriptor = _descriptor()
    plan = _plan(grain_columns=[], row_grain_table="input")
    package = _package(plan)
    assert _checked(plan, descriptor, package, _inner(package, plan)) is None
    _fails(Reason.INNER_IDENTITY_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, row_id_col="obs_id"))
    _fails(Reason.GRAIN_MISMATCH, _scope, plan, descriptor, _package(_plan()))
    # The documented group key can differ from observation grain.
    grouped = _plan(grain_columns=[], row_grain_table="input", strategy="group_hash", group_cols=["site_code"])
    grouped_package = _package(grouped)
    assert _checked(grouped, descriptor, grouped_package, _inner(grouped_package, grouped)) is None


def test_changed_target_task_or_grain_in_consultation_is_rejected():
    descriptor, plan = _descriptor(), _plan()
    _fails(Reason.TARGET_MISMATCH, _scope, plan, descriptor, _package(_plan(target_col="other_result")))
    _fails(Reason.TASK_MISMATCH, _scope, plan, descriptor, _package(_plan(task="binary")))
    _fails(Reason.GRAIN_MISMATCH, _scope, plan, descriptor, _package(_plan(grain_columns=["alt_id"])))
    # Even when accepted physical terms remain unchanged, an invented
    # different ontology entity key is incompatible.
    _fails(Reason.GRAIN_MISMATCH, _scope, plan, descriptor, _package(plan, entity_grain=["alt_id"]))
    package = _package(plan)
    _fails(Reason.INNER_IDENTITY_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, row_id_col=None))
    _fails(Reason.INNER_IDENTITY_MISMATCH, _checked, plan, descriptor, package,
           _inner(package, plan, row_id_col="alt_id"))


def test_concrete_recipe_and_compiler_binding_cannot_be_substituted():
    descriptor, plan = _descriptor(), _plan(task="binary")
    package = _package(plan)
    contract = _inner(package, plan)
    recipe = execution_contract_to_referee_recipe(contract)
    _fails(Reason.RECIPE_MISMATCH, _checked, plan, descriptor, package, contract,
           {**recipe, "target_col": "other_result"})
    _fails(Reason.RECIPE_MISMATCH, _checked, plan, descriptor, package, contract,
           {**recipe, "seed": True})
    # Exact binary vs multiclass is selected by outer role; accepted category
    # alone does not authorize a different concrete task.
    other_task = _inner(package, _plan(task="multiclass"))
    _fails(Reason.TASK_MISMATCH, _checked, plan, descriptor, package, other_task)
    contract_doc = contract.model_dump(mode="json")
    contract_doc["package_sha256"] = "0" * 64
    changed = type(contract).model_validate(contract_doc)
    _fails(Reason.CONTRACT_BINDING_MISMATCH, _checked, plan, descriptor, package, changed)


def test_temporal_scope_and_actual_recipe_rejected_without_static_fallback():
    descriptor, plan = _descriptor(), _plan()
    package = _package(plan, terms_updates={"origin_col":"event_day"})
    _fails(Reason.TEMPORAL_UNSUPPORTED, _scope, plan, descriptor, package)
    package = _package(plan)
    temporal = _inner(package, plan, split_mode="chronological", origin_col="event_day",
                      target_maturity_days=0, confirmation_fraction=None, holdout_start="2025-01-01",
                      folds=[{"fold_id":"fold-1","train_end":"2021-12-31","validation_start":"2022-01-01",
                              "validation_end":"2022-12-31"}],
                      confirmation_folds=[{"fold_id":"confirmation-1","train_end":"2022-12-31",
                                           "validation_start":"2023-01-01","validation_end":"2023-12-31"}])
    _fails(Reason.TEMPORAL_UNSUPPORTED, _checked, plan, descriptor, package, temporal)


def test_protected_signals_and_group_alias_are_ineligible_not_silently_dropped():
    descriptor, plan = _descriptor(), _plan()
    for name in ("alt_id", "site_code", "other_result", "event_day"):
        package = _package(plan, terms_updates={"signal_columns":[{"table_id":"input","column":"measure"},
                                                                  {"table_id":"input","column":name}]})
        _fails(Reason.PROTECTED_FEATURE, _scope, plan, descriptor, package)
    for alias in (True, "derived"):
        package = _package(plan, hidden_alias=alias)
        assert "hidden_measure" in package.approved_inputs
        _fails(Reason.PROTECTED_FEATURE, _scope, plan, descriptor, package)
    package = _package(plan)
    # A forged, otherwise parseable execution contract cannot add a source
    # outcome or grouping/identity feature to the validated package.
    contract = _inner(package, plan)
    doc = contract.model_dump(mode="json")
    doc["feature_cols"] = ["measure", "site_code"]
    forged = type(contract).model_validate(doc)
    _fails(Reason.PROTECTED_FEATURE, _checked, plan, descriptor, package, forged)


def test_composite_or_conflicting_structural_keys_block_before_source_and_pins_are_exact():
    descriptor = _descriptor()
    cases = [
        (_plan(grain_columns=["obs_id","alt_id"]), Reason.COMPOSITE_GRAIN_UNSUPPORTED),
        (_plan(strategy="group_hash", group_cols=["site_code","batch_code"]), Reason.COMPOSITE_GROUP_UNSUPPORTED),
        (_plan(grain_columns=["site_code"], strategy="group_hash", group_cols=["site_code"]),
         Reason.GROUP_IDENTITY_CONFLICT),
        (_plan(grain_columns=["measure"]), Reason.PLAN_DESCRIPTOR_MISMATCH),
    ]
    for plan, reason in cases:
        _fails(reason, validate_combined_outer_lock, plan, descriptor, **_pins(plan, descriptor))
    plan = _plan()
    _fails(Reason.INVALID_LOCK, validate_combined_outer_lock, plan, descriptor,
           **(_pins(plan, descriptor) | {"expected_plan_sha256":"0"*64}))
    _fails(Reason.INVALID_LOCK, validate_combined_outer_lock, plan, descriptor,
           **(_pins(plan, descriptor) | {"expected_descriptor_sha256":"0"*64}))
    # Revalidate nested mutable plan contents, never trust an earlier DTO.
    pins = _pins(plan, descriptor)
    plan.grain_columns.append("result")
    _fails(Reason.INVALID_LOCK, validate_combined_outer_lock, plan, descriptor, **pins)
