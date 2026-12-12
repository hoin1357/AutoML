"""Step 4 locks agreed choices and retries with aggregate fold sizes."""

import json

import pytest

from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab.design_package import build_design_package
from harness.model_lab.split_designer import design_splits_with_llm, validate_split_plan
from test_design_package import agreement, ontology
from test_split_designer import (
    PROMPTS, RecordingTransport, chronological_config, chronological_plan, frame, package, window, wire,
)

pytestmark = pytest.mark.local_contract


def _run_split(tmp_path, frame, package, settings, responses):
    transport = RecordingTransport(responses)
    data = tmp_path / "split-data.csv"
    frame.to_csv(data, index=False)
    result = design_splits_with_llm(transport, package=package, data_path=data,
                                    base_config=settings, prompts_dir=PROMPTS)
    return result, [json.loads(context.messages[-1][1]) for context in transport.contexts]


def test_agreed_objective_and_rule_baselines_control_the_locked_plan(tmp_path, package, frame):
    settings = {**chronological_config(),
                "objective_spec": {"metric_id": "rmse"},
                "temporal_rule_baselines": {"weekly": {"operation": "lag", "periods": 7}},
                "rule_baselines": [], "categorical_rule_baselines": ["x"]}
    proposed = wire(chronological_plan())
    proposed["objective_spec"] = json.dumps({"metric_id": "mae"})
    proposed["categorical_rule_baselines"] = []

    result, calls = _run_split(tmp_path, frame, package, settings, [proposed])

    effective = {**settings, "objective_spec": {"metric_id": "rmse", "params": {}}}
    for name in ("objective_spec", "temporal_rule_baselines", "rule_baselines", "categorical_rule_baselines"):
        assert calls[0]["base_config"][name] == effective[name]
        assert result["plan"][name] == result["recipe"][name] == effective[name]
    assert settings["objective_spec"] == {"metric_id": "rmse"}
    assert result["contract"].prediction_spec.primary_metric == "rmse"
    assert result["contract"].gate == settings["gate"]
    assert result["contract"].secondary_gates == settings["secondary_gates"]


def test_missing_objective_can_use_projected_consultation_terms(tmp_path, frame):
    terms = {"error_importance": "Too few units can leave demand unmet.",
             "error_asymmetry": "Under-prediction is more costly than over-prediction.",
             "critical_slices": ["Busy weekends"]}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "handoff": {
        "decision_terms": {**terms, "objective_spec": {}, "internal_note": "private-annotation"},
    }})
    proposed = wire(chronological_plan())
    proposed["objective_spec"] = json.dumps({"metric_id": "pinball", "params": {"quantile": .8}})
    frame["x"] = (frame["origin"].dt.dayofweek >= 5).astype(int)
    proposed["slice_specs"] = [{"slice_id": "Busy weekends", "column": "x", "op": "eq", "value": 1}]

    result, calls = _run_split(tmp_path, frame, package, {**chronological_config(), "objective_spec": {}}, [proposed])

    assert calls[0]["consultation"]["decision_terms"] == terms
    assert result["recipe"]["slice_specs"] == proposed["slice_specs"]
    assert "private-annotation" not in json.dumps(calls)
    assert "objective_spec" not in calls[0]["base_config"]
    assert calls[0]["objective_options"]["pinball"] == {"params": ["alpha"], "lower_is_better": True}
    assert "brier" not in calls[0]["objective_options"]
    assert calls[0]["metadata"]["ontology"]["entities"][0]["entity_id"] == "rows"
    objective = {"metric_id": "pinball", "params": {"alpha": .8}}
    assert result["plan"]["objective_spec"] == result["recipe"]["objective_spec"] == objective
    assert result["contract"].prediction_spec.primary_metric == "pinball"


def test_receipt_terms_lock_objective_when_base_config_is_empty(frame):
    objective = {"metric_id": "asymmetric_cost", "params": {"under_cost": 3, "over_cost": 1}}
    package = build_design_package(ontology=ontology(), design_agreement={**agreement(), "handoff": {
        "decision_terms": {"objective_spec": objective},
    }})
    plan = chronological_plan()
    plan.objective_spec = ObjectiveSpec(metric_id="rmse")
    contract = validate_split_plan(plan, frame, package, {**chronological_config(), "objective_spec": {}})
    assert contract.objective_spec.model_dump(mode="json") == objective


@pytest.mark.parametrize("objective", [
    ObjectiveSpec(metric_id="unregistered"),
    ObjectiveSpec(metric_id="log_loss"),
    ObjectiveSpec(metric_id="pinball", params={"alpha": 1}),
    ObjectiveSpec(metric_id="rmse", params={"alpha": .8}),
])
def test_new_objective_must_pass_metric_registry_validation(package, frame, objective):
    plan = chronological_plan()
    plan.objective_spec = objective
    with pytest.raises(ValueError, match="contract_validation_failed"):
        validate_split_plan(plan, frame, package, chronological_config())


def test_new_objective_cannot_change_agreed_gate_metric(package, frame):
    plan = chronological_plan()
    plan.objective_spec = ObjectiveSpec(metric_id="pinball", params={"alpha": .8})
    with pytest.raises(ValueError, match="contract_validation_failed"):
        validate_split_plan(plan, frame, package, {**chronological_config(), "gate_metric": "mae"})


def test_retry_reports_zero_validation_rows_and_clears_stale_counts(tmp_path, package, frame):
    sparse = chronological_plan()
    sparse.folds[0] = window("spring", "2022-12-01", "2022-12-02", "2022-12-31")
    invalid = chronological_plan()
    invalid.folds[0].train_end = "not-a-date"
    result, calls = _run_split(tmp_path, frame, package, chronological_config(),
                               [wire(sparse), wire(invalid), wire(chronological_plan())])

    assert result["attempts"] == 3
    assert calls[1]["validation_error"] == "insufficient_fold_rows"
    assert calls[1]["fold_row_counts"] == [{"fold_id": "spring", "train_rows": 0, "val_rows": 0,
                                           "min_train_rows": 20, "min_val_rows": 5}]
    assert "918273645" not in json.dumps(calls) and "private-group" not in json.dumps(calls)
    assert calls[2]["validation_error"] == "invalid_fold_order"
    assert "fold_row_counts" not in calls[2]
