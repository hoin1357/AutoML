"""Narrow, opt-in model-role contract and factual Search projection (invented inputs only)."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from harness.model_lab import declarative_dev, referee
from harness.model_lab.design_package import build_design_package, build_execution_contract, execution_contract_to_referee_recipe
from harness.model_lab.orchestration.context import (
    build_declarative_dev_context, build_model_design_context, build_search_data_profile, trusted_declarative_dev_instruction,
)
from harness.model_lab.orchestration.schema import candidate_design_schema, declarative_dev_schema, decode_declarative_dev_turn
from test_design_package import agreement, config, ontology


def case(task="regression"):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    settings = config(task)
    settings["objective_spec"] = {"metric_id": "mae" if task == "regression" else "log_loss"}
    contract = build_execution_contract(package, settings)
    return package, contract


def action(estimator="linear_regularized", **changes):
    experiment = {"estimator_id": estimator, "objective": "mse", "feature_cols": ["x"], "params": {"alpha": 2}}
    return {"action": "submit_candidate", "experiment": json.dumps({**experiment, **changes}),
            "reason": None, "recommended_bundle_id": None, "missing_signals": None}


def test_wire_mode_is_explicit_and_native_schema_unchanged():
    ordinary = candidate_design_schema()
    schema = declarative_dev_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["action"]["enum"]) == {
        "screen_candidate", "submit_candidate", "measure_baseline", "report_dev_results", "needs_enrichment"}
    assert not {"source_code", "workspace", "compose", "patch"} & set(schema["properties"])
    assert "report_dev_results" not in ordinary["properties"]["action"]["enum"]
    assert "measure_baseline" not in ordinary["properties"]["action"]["enum"]
    assert "source_code" in ordinary["properties"]
    validator = Draft202012Validator(schema)
    raw = action()
    assert validator.is_valid(raw)
    decoded = decode_declarative_dev_turn(raw)
    assert decoded["experiment"] == json.loads(raw["experiment"])
    report = dict(action="report_dev_results", experiment=None, reason="Only development comparison",
                  missing_signals=None, recommended_bundle_id="decl-" + "a"*24)
    assert validator.is_valid(report)
    assert decode_declarative_dev_turn(report) == report
    hold = dict(action="needs_enrichment", reason="No eligible input", missing_signals=["More pre-decision data"],
                recommended_bundle_id=None, experiment=None)
    assert validator.is_valid(hold)
    assert decode_declarative_dev_turn(hold) == hold
    baseline = {**raw, "action": "measure_baseline", "experiment": '{"rule_id":"majority_class"}'}
    assert validator.is_valid(baseline)
    assert decode_declarative_dev_turn(baseline)["experiment"] == {"rule_id": "majority_class"}


@pytest.mark.parametrize("raw", [
    {**action(), "action": "deploy_rule"},
    {**action(), "action": "stop_and_promote"},
    {**action(), "action": "measure_baseline", "experiment": '{"rule_id":"strongest"}'},
    {**action(), "action": "measure_baseline", "experiment": '{"rule_id":"majority_class","params":{}}'},
    {**action(), "source_code": "untrusted"},
    {**action(), "experiment": None},
    action("catboost"), action(objective=None), action(objective="mae", task="binary"),
    action(objective="mae", task="multiclass"), action(objective="quantile"), action(objective="huber"),
    action(feature_cols=[]), action(params={"alpha": True}),
    action(params={"alpha": "/private/secret"}), action(feature_transform="untrusted"),
    action(members=["candidate-unknown"]), action(param_grid=[{"alpha": 2}]),
    {**action(), "recommended_bundle_id": "decl-" + "a"*24},
    dict(action="report_dev_results", recommended_bundle_id="candidate-" + "b"*24, reason="No authority"),
    dict(action="report_dev_results"), dict(action="needs_enrichment", reason="Missing data"),
])
def test_unsupported_wire_actions_are_not_normalized_to_different_experiments(raw):
    with pytest.raises((ValueError, TypeError)):
        decode_declarative_dev_turn(raw)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_tool_vocabulary_and_bounds_match_actual_validation(task):
    package, contract = case(task)
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    ctx = build_declarative_dev_context(package, contract)
    capabilities = ctx["tool_capabilities"]
    assert capabilities["available_for_contract"] is True and capabilities["official_evaluation"] is False
    expected = ["mse", "mae"] if task == "regression" else ["logloss"]
    assert capabilities["training_objectives"] == expected
    assert ctx["registered_metric"]["metric_id"] == ("mae" if task == "regression" else "log_loss")
    for estimator in capabilities["estimators"]:
        identity = estimator["estimator_id"]
        for train_objective in expected:
            exposed = (estimator["parameters_by_objective"][train_objective] if task == "regression"
                       else estimator["parameters"])
            assert set(exposed) == set(declarative_dev.parameter_limits(task, identity, train_objective))
            for name, limits in exposed.items():
                converter = int if limits["type"] == "integer" else float
                low, high = map(converter, (limits["min"], limits["max"]))
                for accepted in (low, high):
                    request = action(identity, objective=train_objective, feature_cols=list(recipe.feature_cols),
                                     params={name: accepted})
                    decoded = decode_declarative_dev_turn(request)
                    raw = json.dumps({"action": decoded["action"], "experiment": decoded["experiment"]}).encode()
                    assert declarative_dev._spec(raw, recipe).params == {name: accepted}
                request = action(identity, objective=train_objective, feature_cols=list(recipe.feature_cols),
                                 params={name: high + 1})
                decoded = decode_declarative_dev_turn(request)
                with pytest.raises(ValueError):
                    declarative_dev._spec(json.dumps({
                        "action": decoded["action"], "experiment": decoded["experiment"]}).encode(), recipe)


def test_context_projects_only_aggregate_dev_measurements_and_observed_limits(monkeypatch):
    package, contract = case()
    package.agreement.update(raw_rows=["DO_NOT_LEAK"], confirmation={"metric": "SECRET_TEST"})
    estimator = json.loads(action()["experiment"])
    measurement = {"status": "DEV_SEARCH_MEASURED", "execution_kind": "trusted_declarative_dev",
                   "official_evaluation": False, "metric_id": "mae", "estimator_id": "linear_regularized",
                   "training_objective": "mse", "minimize": True, "search_rows": 20, "fold_count": 3,
                   "fold_scores": [1.1, 1.2, 1.3], "mean_score": 1.2, "worst_score": 1.3,
                   "raw_rows": ["DO_NOT_LEAK"], "model_bytes": "SECRET_MODEL"}
    entry = {"experiment_id": "decl-" + "a"*24, "action": "submit_candidate", "experiment": estimator,
             "evaluation_status": "completed", "measurement": measurement}
    failure = {**entry, "evaluation_status": "failed", "experiment_id": "decl-" + "b"*24,
               "error_code": "declarative_experiment_rejected", "raw_error": "SECRET_ERROR"}
    monkeypatch.setattr("harness.model_lab.orchestration.context._runtime_context",
                        lambda: pytest.fail("DEV context cannot discover the ordinary worker"))
    result = build_declarative_dev_context(package, contract, system_instruction=trusted_declarative_dev_instruction(),
        declarative_measurements=[entry, failure],
        search_data_profile={"search_rows": 20, "features": {"x": {"kind": "numeric", "mean": 1,
                                                                  "raw_samples": ["DO_NOT_LEAK"]}},
                             "raw_rows": ["DO_NOT_LEAK"], "target_summary": {"mean": 4},
                             "fold_row_counts": [{"fold_id": "not-a-search-fold", "train_rows": 1234}]},
        remaining_budget={"turns": 5, "runtime_seconds": 120, "candidates": 3, "screen_attempts": 2,
                          "failed_attempts": 1, "consecutive_failures": 0, "tokens_billed": 4444},
        feedback=[{"code": "declarative_experiment_rejected", "message": "SECRET_ERROR"}])
    encoded = json.dumps(result)
    for secret in ("DO_NOT_LEAK", "SECRET_", "holdout_sha256", "source_code", "mlkit_quick_reference", "tokens_billed"):
        assert secret not in encoded
    assert result["declarative_measurements"][0]["measurement"]["mean_score"] == 1.2
    assert result["declarative_measurements"][1]["error_code"] == "declarative_experiment_rejected"
    assert "measurement" not in result["declarative_measurements"][1]
    assert result["provider_usage"] == "unconfirmed"
    assert result["remaining_budget"] == {"turns": 5, "runtime_seconds": 120, "candidates": 3,
                                         "screen_attempts": 2, "failed_attempts": 1, "consecutive_failures": 0}
    assert result["search_data_profile"]["features"]["x"] == {"kind": "numeric", "mean": 1}
    assert result["search_data_profile"]["fold_row_counts"] == []
    with pytest.raises(ValueError, match="receipt"):
        build_declarative_dev_context(package, contract, declarative_measurements=[
            {**entry, "measurement": {**measurement, "official_evaluation": True}}])


def test_profile_of_immutable_bytes_matches_file_and_does_not_reopen(tmp_path):
    _, contract = case()
    content = ("x,outcome,group\n" + "".join(f"{i},{i*2},unit-{i//4}\n" for i in range(80))).encode()
    source = tmp_path / "development.csv"
    source.write_bytes(content)
    profile = build_search_data_profile(source, contract)
    assert "search_rows" in profile
    assert build_search_data_profile(content, contract) == profile
    source.write_bytes(b"unrelated")
    assert build_search_data_profile(content, contract) == profile


def test_agreed_comparison_stays_unmeasured_until_exact_selected_rule():
    package, contract = case()
    package = package.model_copy(update={"decision_terms": {"rule_policy": {
        "comparison_rule_id": "constant_median", "allowed_fallback_rule_ids": []}}})
    initial = build_declarative_dev_context(package, contract)
    assert initial["comparison_reference"]["comparison_rule_id"] == "constant_median"
    assert initial["comparison_reference"]["comparison_rule_measured"] is False
    assert initial["comparison_reference"]["comparison_rule_supported"] is True
    # A fallback prohibition is not permission to select any replacement and
    # does not forbid measuring a reference under the existing DEV scope.
    assert "constant_mean" in initial["tool_capabilities"]["comparison_rule_ids"]
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    raw = ("x,outcome,group\n" + "".join(f"{i},{i*2},unit-{i//4}\n" for i in range(80))).encode()
    entries = []
    for idx, rule_id in enumerate(("constant_mean", "constant_median")):
        spec = {"rule_id": rule_id}
        measurement = declarative_dev.measure_declarative_baseline(json.dumps({"action": "measure_baseline",
                    "experiment": spec}).encode(), raw, recipe)
        entries.append({"experiment_id": "decl-" + str(idx)*24, "action": "measure_baseline",
                        "experiment": spec, "evaluation_status": "completed", "measurement": measurement})
        context = build_declarative_dev_context(package, contract, declarative_measurements=entries)
        assert context["comparison_reference"]["comparison_rule_measured"] is (idx == 1)
        assert context["comparison_reference"]["deployment_rule_selection_available"] is False


@pytest.mark.parametrize("kind", ["kitchen", "trusted_declarative_dev"])
def test_pre_design_capabilities_visible_only_in_explicit_concrete_mode(tmp_path, monkeypatch, kind):
    from harness.broker import AutoMessageBroker, PromptRelease, RoleScope, TransportResult
    from harness.broker.dot_transport import DotDevMailboxTransport
    from harness.broker.release import digest
    from harness.broker.transport import DotDevRuntimeSession, TransportFailure
    from harness import studio_overview
    from harness.model_lab import split_designer
    from test_broker import consultation_inputs

    provider = DotDevMailboxTransport(tmp_path / "mailbox", model="fixture-model", reasoning_effort="medium",
                                     dev_only=True, max_calls=4, max_seconds=60, max_response_bytes=100000,
                                     execution_kind=kind)
    prompts = Path(__file__).resolve().parents[2] / "prompts"
    expected = kind == "trusted_declarative_dev"

    def check(context):
        packet = json.loads(context.messages[1][1])
        assert ("app_tool_capabilities" in packet) is expected
        if expected:
            assert packet["app_tool_capabilities"] == declarative_dev.pre_design_capabilities()
            assert declarative_dev.PRE_DESIGN_CAPABILITY_NOTE.strip() in context.messages[0][1]

    release = PromptRelease.load(prompts, model_config=provider.run_spec())
    broker = AutoMessageBroker(release, provider, authorize_attempt=lambda _: None,
                               record_attempt_result=lambda *_: None)
    scope, state, transcript = consultation_inputs()
    request = broker.prepare(scope, dict(state, awaiting_offer=True), (transcript,), artifact_scope="service")
    check(request.context)
    assert request.rendered_context_hash == digest([request.context.messages, request.context.schema_json])

    class PreviewSession(DotDevRuntimeSession):
        transport = provider
        meta = {"profile": {"filename": "synthetic.csv"}}
        first_message = "Describe an invented task"

        def run_spec(self):
            return self.transport.run_spec()

    def inspect(_, context):
        check(context)
        return TransportResult("unsupported")

    monkeypatch.setattr(studio_overview, "send_attempt", inspect)
    with pytest.raises(TransportFailure):
        studio_overview.review_tables(PreviewSession(), [{"columns": ["x", "outcome"]}])
    monkeypatch.setattr(split_designer, "send_attempt", inspect)
    package, contract = case()
    source = tmp_path / "development.csv"
    source.write_bytes(("x,outcome,group\n" + "".join(f"{i},{2*i},unit-{i//4}\n" for i in range(80))).encode())
    with pytest.raises(TransportFailure):
        split_designer.design_splits_with_llm(provider, package=package, data_path=source,
                                              base_config=config(), prompts_dir=prompts, max_attempts=1)
    assert provider.remaining_calls == 4
