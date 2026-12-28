"""Synthetic Search mailbox and freeze display; no provider or real data."""
import json

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_final_choice import build_freeze_choice
from harness.model_lab.design_package import build_execution_contract
from harness.model_lab.orchestration import DesignJournal
from harness.model_lab.orchestration.schema import decode_declarative_assessment_search_turn
from test_declarative_controller import _case, _run_relay
from test_declarative_dev_context import action
from test_declarative_final_choice import fixtures
from test_declarative_transformed_role import POLICY, TYPES, V
from test_design_package import config


def test_mailbox_role_compares_explicit_losses_with_fixed_rmse_then_defers(tmp_path):
    controller, (package, _, development, output) = _case(tmp_path, turns=4)
    contract = build_execution_contract(package, {**config(), "split_mode": "kfold", "group_col": None,
        "feature_cols": ["x"], "objective_spec": {"metric_id": "rmse"}})
    treatments = [("linear_regularized", "mae", {"alpha": .03}),
                  ("linear_regularized", "mse", {"alpha": .03}),
                  ("hist_gbdt", "mae", {"max_iter": 4})]

    def synthetic_role(index, view):
        assert view["registered_metric"] == {"metric_id": "rmse", "minimize": True}
        caps = view["tool_capabilities"]
        assert caps["training_objectives"] == ["mse", "mae"]
        params = {e["estimator_id"]: e["parameters_by_objective"] for e in caps["estimators"]}
        assert set(params["linear_regularized"]["mae"]) == {"alpha"}
        assert set(params["linear_regularized"]["mse"]) == {"alpha", "tol", "max_iter"}
        assert params["hist_gbdt"]["mae"] == params["hist_gbdt"]["mse"]
        prior = view["declarative_measurements"]
        assert len(prior) == index - 1
        for row, (est, loss, settings) in zip(prior, treatments):
            assert row["evaluation_status"] == "completed"
            spec, observed = row["experiment"], row["measurement"]
            assert spec == {"estimator_id": est, "objective": loss, "feature_cols": ["x"], "params": settings}
            assert observed["training_objective"] == loss and observed["metric_id"] == "rmse"
        if index <= len(treatments):
            est, loss, settings = treatments[index - 1]
            return action(est, objective=loss, params=settings)
        return {"action": "needs_enrichment", "reason": "A separate experiment is needed.",
                "missing_signals": ["A second approved predictor."], "experiment": None, "recommended_bundle_id": None}

    result, _ = _run_relay(controller, (package, contract, development, output), synthetic_role)
    assert result["status"] == "needs_enrichment" and result["selected_bundle_id"] is None
    state = DesignJournal(output).restore()
    assert result["official_evaluation"] is False and state["confirmation"] is None
    assert len({m["experiment_id"] for m in state["declarative_measurements"]}) == 3
    # A default read-only DEV display must not lose the identity that the
    # same app measured. No freeze, further fit or final evaluation is needed.
    from harness import studio
    from harness.reporting.customer_report import (build_report_from_run,
        render_customer_report_html, render_customer_report_markdown)
    report = build_report_from_run(output)
    assert [(row.estimator_id, row.training_objective, row.metric_id)
            for row in report.declarative_dev_measurements] == [
        (est, loss, "rmse") for est, loss, _ in treatments]
    for body in (render_customer_report_html(report), render_customer_report_markdown(report)):
        assert "학습 손실 절대오차 (mae)" in body and "학습 손실 제곱오차 (mse)" in body
    projected_run = tmp_path / "studio-projection"
    projected_run.mkdir(mode=0o700)
    output.rename(projected_run / "07_design_run")
    trials = studio._experiments(projected_run, {"stages": {"design_run": {}}})
    assert [(t["family"], t["training_objective"], t["metric"]) for t in trials] == [
        (est, loss, "rmse") for est, loss, _ in treatments]
    assert all(not t["selected"] and not t["qualified"] for t in trials)


@pytest.mark.parametrize("loss", ["mse", "mae"])
def test_transformed_wire_preserves_the_chosen_loss_and_preprocessing(loss):
    raw = action("hist_gbdt", task="regression", objective=loss, params={"max_iter": 9},
                 feature_cols=list(TYPES), preprocessing=POLICY)
    decoded = decode_declarative_assessment_search_turn(raw, feature_transform_version=V, column_types=TYPES)
    assert decoded["experiment"] == json.loads(raw["experiment"])


def test_raw_freeze_role_sees_loss_only_when_measured_identity_agrees():
    state = fixtures()
    for row, loss in zip(state["declarative_measurements"], ["mae", "mse"]):
        spec, receipt, binding = row["experiment"], row["measurement"], row["binding"]
        spec.update(estimator_id="linear_regularized", objective=loss)
        receipt.update(estimator_id=spec["estimator_id"], metric_id="rmse", minimize=True, training_objective=loss)
        binding["spec_sha256"] = canonical_sha256(spec)
        row.update(experiment_id="decl-" + canonical_sha256(binding)[:24], measurement_sha256=canonical_sha256(receipt))
    def models():
        freeze = build_freeze_choice(state, authority_sha256="a"*64, recipe_sha256="b"*64, comparison_rule_id=None)
        return json.loads(freeze.role_context.messages[1][1])["models"]
    assert [(m["estimator_id"], m["training_objective"], m["metric_id"]) for m in models()] == [
        ("linear_regularized", loss, "rmse") for loss in ("mae", "mse")]
    bad = state["declarative_measurements"][0]
    bad["measurement"]["training_objective"] = "mse"
    bad["measurement_sha256"] = canonical_sha256(bad["measurement"])
    assert [m["experiment_id"] for m in models()] == [state["declarative_measurements"][1]["experiment_id"]]
