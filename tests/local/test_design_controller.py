"""Iterative design contracts: no network, package installs or real data training."""

import json
from pathlib import Path

import pytest

from harness.broker import TransportResult, PromptRelease
from harness.broker.release import autonomous_model_design_instruction
from harness.cli import main
from harness.model_lab import components, referee
from harness.model_lab.candidates import assemble_candidate, CandidateDesignTurn
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import DesignBudget, DesignJournal, IterativeDesignController
from harness.model_lab.orchestration.context import build_model_design_context
from harness.model_lab.orchestration.context import build_search_data_profile, project_search_feedback, safe_error_fields
from harness.model_lab.orchestration.policy import preserves_secondary_gates, select_final_candidate
from test_design_package import ontology, agreement, config


pytestmark = pytest.mark.local_contract
PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


@pytest.fixture
def inputs(tmp_path):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    contract = build_execution_contract(package, config())
    development = tmp_path / "development.csv"
    development.write_text("x,outcome,group\n123456789,987654321,raw_row_secret\n", encoding="utf-8")
    return package, contract, development, tmp_path / "run"


def turn(contract, action="submit_candidate", **kwargs):
    result = dict(execution_contract_id=contract.contract_id, hypothesis="Reduce bias",
                  target_weakness="Search error", expected_gain_note="Improve MAE", action=action)
    if action == "submit_candidate" and not kwargs:
        kwargs = dict(implementation_kind="compose", compose={"estimator_id": "linear_regularized"})
    if action == "stop_and_promote":
        kwargs = {"reason": "Search complete", "recommended_bundle_id": "host-selects", **kwargs}
    return {**result, **kwargs}


class Transport:
    live = False

    def __init__(self, replies):
        self.replies = iter(replies)
        self.contexts = []

    def run_spec(self):
        return {"provider": "test"}

    def send(self, context):
        self.contexts.append(json.loads(context.messages[1][1]))
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        return TransportResult("completed", json.dumps(reply))


def search_report(score=.5):
    return {"stage": "search", "search_qualified": True,
            "metrics": {"mae": score, "worst_fold_mae": score + .2, "baseline_gain": .2},
            "worst_fold": "fold-1", "leakage_check": {"passed": True}, "reproducibility": {"passed": True}}


class Evaluator:
    def __init__(self, *, confirmation_passed=True, errors=()):
        self.calls = []
        self.confirmation_passed = confirmation_passed
        self.errors = iter(errors)

    def __call__(self, candidate, recipe, development, output, **kwargs):
        self.calls.append({"candidate": candidate, "output": output, **kwargs})
        error = next(self.errors, None)
        if error:
            raise error
        if kwargs["evaluate_confirmation"]:
            return {"confirmation": {"evaluated": True, "passed": self.confirmation_passed,
                                     "metrics": {"hidden_secret": 987654321}},
                    "status": "QUALIFIED", "deployment_recommendation": "deploy_ml",
                    "leakage_checks": {"passed": True}, "reproducibility": {"passed": True}}
        return search_report(.6 - .1 * len(self.calls))


def run(inputs, replies, evaluator=None, budget=None, **kwargs):
    transport = Transport(replies)
    evaluator = evaluator or Evaluator()
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=evaluator, budget=budget, **kwargs)
    result = controller.run(*inputs)
    return result, transport, evaluator


def test_inspect_passes_actual_source_next_turn(inputs):
    contract = inputs[1]
    result, transport, evaluator = run(inputs, [
        turn(contract, "inspect_component", component_ids=["make_standard_estimator"]),
        turn(contract, "stop_and_promote"),
    ])
    actual = components.inspect_component("make_standard_estimator")
    assert transport.contexts[1]["inspected_components"][0]["source_code"] == actual["source_code"]
    assert "def make_standard_estimator" in actual["source_code"]
    assert result["turns"] == 2 and not evaluator.calls


def test_request_library_approval_and_dangerous_feedback(inputs):
    contract = inputs[1]
    def request(package):
        return turn(contract, "request_library", package_name=package, import_name=package,
                    reason="Model support", expected_gain="Improved fit")
    result, transport, evaluator = run(inputs, [request("numpy"), request("os"), request("subprocess"),
                                               turn(contract), turn(contract, "stop_and_promote")],
                                       budget=DesignBudget(max_library_requests=3))
    assert result["status"] == "ready_for_holdout"
    assert result["extra_allowed_modules"] == ["numpy"]
    assert transport.contexts[1]["libraries"]["extra_allowed_modules"] == ["numpy"]
    assert transport.contexts[3]["feedback"][-1]["status"] == "denied"
    assert transport.contexts[2]["feedback"][-1]["status"] == "denied"
    assert all(call["extra_allowed_modules"] == ("numpy",) for call in evaluator.calls)


def test_compose_patch_promote_once_and_resume_terminal(inputs):
    contract = inputs[1]
    first = turn(contract)
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    patched = turn(contract, implementation_kind="patch", patch={
        "parent_bundle_id": bundle.bundle_id, "parent_source_sha256": bundle.source_sha256,
        "patches": [{"slot": "postprocessor", "source_code":
                     "def postprocessor(prediction, postprocess_state, context):\n    return prediction + 0.1\n"}],
    })
    result, transport, evaluator = run(inputs, [first, patched, turn(contract, "stop_and_promote")])
    assert result["status"] == "ready_for_holdout"
    assert [c["evaluate_confirmation"] for c in evaluator.calls] == [False, False, True]
    memory = transport.contexts[-1]['previous_candidates'][1]
    assert memory['parent_bundle_id'] == bundle.bundle_id
    assert memory['design_summary']['patches'] == patched['patch']['patches']
    assert evaluator.calls[-1]["search_run_dir"].name == result["selected_bundle_id"]
    resumed = IterativeDesignController(Transport([]), prompts_dir=PROMPTS, evaluator=evaluator).run(*inputs, resume=True)
    assert resumed == result and len(evaluator.calls) == 3
    events = [json.loads(line)["state"]["phase"]
              for line in (inputs[3] / "design_journal.jsonl").read_text().splitlines()]
    for phase in ("VALIDATE_DESIGN", "PREPARE_CONTEXT", "WAIT_FOR_DESIGN", "VALIDATE_CANDIDATE",
                  "SEARCH_EVALUATE", "RETURN_FEEDBACK", "SELECT_FINAL", "CONFIRM_ONCE", "FREEZE", "DONE"):
        assert phase in events


TWO_STAGE = '''import numpy as np
from sklearn.linear_model import LinearRegression

def fit(train_df, target_col, context):
    X = train_df[["x"]].to_numpy()
    y = train_df[target_col].to_numpy()
    first = LinearRegression().fit(X, y)
    second = LinearRegression().fit(X, y - first.predict(X))
    return {"first_coef": first.coef_, "first_bias": first.intercept_,
            "second_coef": second.coef_, "second_bias": second.intercept_}

def predict(eval_df, model_state, context):
    X = eval_df[["x"]].to_numpy()
    return (X @ model_state["first_coef"] + model_state["first_bias"]
            + X @ model_state["second_coef"] + model_state["second_bias"])
'''


def test_first_candidate_custom_two_stage(inputs):
    contract = inputs[1]
    result, _, evaluator = run(inputs, [turn(contract, implementation_kind="custom", custom={
        "reason": "Two-stage residual model", "source_code": TWO_STAGE}), turn(contract, "stop_and_promote")])
    assert result["status"] == "ready_for_holdout"
    assert len(evaluator.calls) == 2
    assert "second_coef" in evaluator.calls[0]["candidate"].read_text()


def test_enrichment_stops_without_confirmation(inputs):
    result, _, evaluator = run(inputs, [turn(inputs[1], "needs_enrichment", missing_signals=["stock"], reason="Missing stock")])
    assert result["status"] == "needs_enrichment" and result["confirmation_attempts"] == 0
    assert result["enrichment"]["missing_signals"] == ["stock"] and not evaluator.calls


def test_confirmation_failure_never_promotes_runner_up(inputs):
    contract = inputs[1]
    result, _, evaluator = run(inputs, [turn(contract), turn(contract, implementation_kind="compose",
                                            compose={"estimator_id": "hist_gbdt"}), turn(contract, "stop_and_promote")],
                               Evaluator(confirmation_passed=False))
    assert result["status"] == "confirmation_failed" and result["confirmation_attempts"] == 1
    IterativeDesignController(Transport([]), prompts_dir=PROMPTS, evaluator=evaluator).run(*inputs, resume=True)
    assert len(evaluator.calls) == 3


def test_resume_deduplicates_bundle_and_source_hash(inputs):
    first = turn(inputs[1])
    evaluator = Evaluator()
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [first, KeyboardInterrupt()], evaluator)
    same_source = {**first, "hypothesis": "Different explanation, same source"}
    controller = IterativeDesignController(Transport([first, same_source, turn(inputs[1], "stop_and_promote")]),
                                           prompts_dir=PROMPTS, evaluator=evaluator)
    result = controller.run(*inputs, resume=True)
    assert result["status"] == "ready_for_holdout" and len(evaluator.calls) == 2
    assert result["candidate_attempts"] == 3


@pytest.mark.parametrize("interrupt_at", [0, 1])
def test_interrupted_evaluation_reservations_never_replayed(inputs, interrupt_at):
    evaluator = Evaluator(errors=[None] * interrupt_at + [KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [turn(inputs[1]), turn(inputs[1], "stop_and_promote")], evaluator)
    controller = IterativeDesignController(Transport([turn(inputs[1]), turn(inputs[1], "stop_and_promote")]),
                                           prompts_dir=PROMPTS, evaluator=evaluator)
    result = controller.run(*inputs, resume=True)
    assert len(evaluator.calls) == interrupt_at + 1
    assert result["status"] in {"confirmation_interrupted", "no_qualified_candidate"}


def test_static_and_runtime_failures_charge_budget_and_redact_errors(inputs):
    contract = inputs[1]
    bad = turn(contract, implementation_kind="custom", custom={"reason": "test", "source_code": "import os"})
    evaluator = Evaluator(errors=[ValueError("raw_row_secret 987654321 C:/private/secret")])
    result, transport, evaluator = run(inputs, [bad, turn(contract), turn(contract, "stop_and_promote")], evaluator)
    assert result["candidate_attempts"] == 2 and result["turns"] == 3
    assert len(evaluator.calls) == 1
    assert "raw_row_secret" not in json.dumps(transport.contexts)
    assert "987654321" not in json.dumps(transport.contexts)
    assert len(transport.contexts[-1]["feedback"]) == 2


def test_context_whitelist_excludes_private_results_and_rows(inputs):
    package, contract, _, _ = inputs
    package.agreement.update(raw_rows=["raw_row_secret"], confirmation={"metric": "hidden_secret"},
                             holdout={"answers": "sealed_secret"})
    report = search_report()
    report.update(confirmation={"metrics": "hidden_secret"}, holdout={"answers": "sealed_secret"},
                  raw_rows=["raw_row_secret"])
    report["metrics"]["private_rows"] = [987654321]
    context = build_model_design_context(package, contract, candidates=[{
        "bundle_id": "candidate-test", "source_sha256": "b" * 64,
        "evaluation_status": "completed", "search": report}], system_instruction="")
    encoded = json.dumps(context)
    for secret in ("hidden_secret", "sealed_secret", "raw_row_secret", "987654321", '"confirmation"', "holdout_start"):
        assert secret not in encoded
    assert context["execution_contract"]["holdout_sha256"] == contract.holdout_sha256
    assert set(k for k in context["execution_contract"] if "holdout" in k) == {"holdout_sha256"}


def test_context_injection_guard_blocks_path_metadata(inputs):
    package, contract, _, _ = inputs
    package.ontology["entities"][0]["description"] = "C:/private/secret.csv"
    with pytest.raises(ValueError):
        build_model_design_context(package, contract)


def test_candidate_memory_and_catalog_contract_visibility(inputs):
    first = turn(inputs[1])
    _, transport, _ = run(inputs, [first, turn(inputs[1], 'stop_and_promote')])
    context = transport.contexts[-1]
    memory = context['previous_candidates'][0]
    for key in ('hypothesis', 'target_weakness', 'expected_gain_note', 'implementation_kind'):
        assert memory[key] == first[key]
    assert memory['family_id'] == 'linear_regularized' and memory['parent_bundle_id'] is None
    assert memory['design_summary']['pipeline_spec']['estimator_id'] == 'linear_regularized'
    assert memory['search']['metrics']['mae'] == .5
    catalog = {item['component_id']: item for item in context['components']}
    assert 'task' in catalog['fit_estimator']['parameter_schema']['required']
    assert 'scikit-learn' in catalog['fit_estimator']['required_libraries']
    assert set(('timeout', 'history_max_origins', 'history_policy', 'timestamp_trust',
                'temporal_rule_baselines', 'prediction_spec', 'regression_large_shortfall_threshold')) <= set(context['execution_contract'])
    assert context['search_data_profile'] == {'status': 'unavailable'}


def test_rich_search_projection_is_safe_and_idempotent():
    report = search_report()
    report['metrics'].update(rmse=.7, infinite=float('inf'), raw_rows=[123])
    report.update(folds=[{'fold_id': 'fold-1', 'metrics': {'mae': .5, 'rmse': .7},
                          'strongest_baseline_metrics': {'mae': .8}, 'row_ids': ['secret']}],
                  error_diagnostics={'by_fold': {'fold-1': {'mean_residual': -.2,
                      'target_quantile_bias': [{'interval': 'upper_quartile', 'count': 4, 'mae': .9,
                                                'raw_rows': ['secret']}],
                      'upper_quartile_large_shortfall_count': 2, 'row_ids': [123]}},
                      'confirmation': {'mean_residual': 999}},
                  strongest_baseline='group_mean', baselines={'group_mean': {'mae': .8}},
                  ablations={'all_features': {'mae': .5}},
                  training_diagnostics={'by_fold': {'fold-1': {'best_params': {'alpha': 1.}, 'feature_count': 2},
                                                    'confirmation-1': {'feature_count': 999}}})
    report['leakage_check'].update(max_error=.25, checks=[{'passed': False, 'check': 'training_boundary_mutation',
        'fold_id': 'fold-1', 'feature_subset': 'all_features', 'model_state_equal': False,
        'failure_context': {'error': 'secret C:/private/file'}}])
    projected = project_search_feedback(report, config())
    assert projected['metrics']['rmse'] == .7
    assert projected['folds'][0]['strongest_baseline_metrics'] == {'mae': .8}
    assert projected['error_diagnostics']['by_fold']['fold-1']['mean_residual'] == -.2
    assert projected['strongest_baseline'] == 'group_mean'
    assert projected['baselines']['group_mean']['mae'] == .8
    assert projected['leakage_check']['failed_checks'][0]['model_state_equal'] is False
    assert projected['training_diagnostics']['by_fold']['fold-1']['feature_count'] == 2
    assert project_search_feedback(projected, config()) == projected
    encoded = json.dumps(projected, allow_nan=False)
    for forbidden in ('secret', 'raw_rows', 'row_ids', 'confirmation', '999', 'private', 'infinite'):
        assert forbidden not in encoded
    for stage in ('confirmation', 'holdout', None):
        with pytest.raises(ValueError, match='Only Search'):
            project_search_feedback({**report, 'stage': stage}, config())


def test_search_profile_excludes_confirmation_and_categories(inputs):
    import numpy as np
    import pandas as pd
    from harness.model_lab.design_package import execution_contract_to_referee_recipe
    package, contract, path, _ = inputs
    frame = pd.DataFrame({'x': np.arange(60, dtype=float), 'outcome': np.arange(60, dtype=float),
                          'group': np.arange(60) // 3})
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    search_indices, hidden_indices = referee.static_confirmation_indices(frame, recipe)
    frame.loc[hidden_indices, ['x', 'outcome']] = 123456789.
    frame.to_csv(path, index=False)
    profile = build_search_data_profile(path, contract)
    assert profile['search_rows'] == len(search_indices)
    assert profile['target_summary']['max'] < 60
    assert len(profile['fold_row_counts']) == contract.n_splits
    assert profile['features']['x']['mean'] == pytest.approx(frame.iloc[search_indices].x.mean())
    frame = frame.astype({'x': object, 'outcome': object})
    frame.loc[hidden_indices, ['x', 'outcome']] = 'sealed_private_value'
    frame.to_csv(path, index=False)
    assert build_search_data_profile(path, contract) == profile
    frame['x'] = 'private_category_value'
    frame.to_csv(path, index=False)
    profile = build_search_data_profile(path, contract)
    assert profile['features']['x'] == {'kind': 'categorical', 'missing_rate': 0., 'n_unique': 1}
    assert 'private_category_value' not in json.dumps(profile)


def test_search_profile_rejects_registered_holdout_bytes(inputs):
    import hashlib
    package, _, path, _ = inputs
    contract = build_execution_contract(package, {**config(),
        'holdout_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    assert build_search_data_profile(path, contract) == {'status': 'unavailable'}


def test_safe_error_fields_never_trust_traceback_source():
    from harness.model_lab.kitchen import KitchenExecutionError
    error = KitchenExecutionError('raw secret C:/private/file', candidate_error_type='ValueError', worker_mode='fit',
        candidate_traceback='Traceback (most recent call last):\n  File "candidate_pipeline.py", line 2, in fit\n    secret')
    fields = safe_error_fields(error, 'def fit(train_df, target_col, context):\n    raise ValueError("secret")\n')
    assert fields['worker_mode'] == 'fit' and fields['error_type'] == 'ValueError'
    assert 'line 2' in fields['traceback']
    assert 'secret' not in json.dumps(fields) and 'private' not in json.dumps(fields)


def test_schema_error_contract_field_excludes_input():
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as caught:
        CandidateDesignTurn.model_validate({'hypothesis': {'raw': 'secret'}})
    fields = safe_error_fields(caught.value)
    assert fields['error_type'] == 'ValidationError'
    assert fields['contract_field'] in CandidateDesignTurn.model_fields
    assert 'secret' not in json.dumps(fields)


def test_search_training_diagnostics_reach_report_and_feedback(monkeypatch):
    import numpy as np
    import pandas as pd
    from harness.model_lab import kitchen
    frame = pd.DataFrame({'x': np.arange(60, dtype=float), 'outcome': np.arange(60, dtype=float),
                          'group': np.arange(60) // 3})
    recipe = referee.parse_recipe({**config(), 'feature_cols': ['x']})
    search = referee._search_development(referee.prepare_frame(frame, recipe), recipe)
    def predict(source, model, batches, target_col, **kwargs):
        return [data['x'].to_numpy() for data, _ in batches]
    def fit(source, train, batches, target_col, context, **kwargs):
        return kitchen.KitchenBatchResult(predict(source, b'model', batches, target_col), b'model', 0.,
            training_diagnostics={'best_params': {'alpha': 1.}, 'feature_count': 1, 'diagnostics': {'loss': .2}})
    monkeypatch.setattr(kitchen, 'run_candidate_batches', fit)
    monkeypatch.setattr(kitchen, 'predict_frozen_batches', predict)
    report, qualified, _ = referee._full_search('source', search, recipe, {'all_features': ('x',)})
    report.update(stage='search', search_qualified=qualified)
    projected = project_search_feedback(report, recipe)
    assert len(projected['training_diagnostics']['by_fold']) == 3
    assert projected['training_diagnostics']['by_fold']['fold-1']['diagnostics']['loss'] == .2
    assert projected['baselines']['group_mean']['mae'] >= 0


def test_chronological_profile_excludes_private_origins(inputs):
    import pandas as pd
    package, _, path, _ = inputs
    settings = config()
    settings.pop('confirmation_fraction')
    settings.update(split_mode='chronological', origin_col='origin', target_on_col='target_on',
                    holdout_start='2025-01-10',
                    folds=[dict(fold_id='search', train_end='2025-01-02', validation_start='2025-01-03', validation_end='2025-01-04')],
                    confirmation_folds=[dict(fold_id='confirm', train_end='2025-01-05', validation_start='2025-01-06', validation_end='2025-01-07')])
    contract = build_execution_contract(package, settings)
    dates = pd.date_range('2025-01-01', periods=9)
    pd.DataFrame({'origin': dates, 'target_on': dates, 'group': [1] * 9,
                  'x': [1.] * 5 + [999.] * 4, 'outcome': [2.] * 5 + [999.] * 4}).to_csv(path, index=False)
    profile = build_search_data_profile(path, contract)
    assert profile['search_rows'] == 5
    assert profile['distinct_origins'] == 5 and profile['search_origin_span_days'] == 4.
    assert profile['target_summary']['max'] == 2.
    assert '2025' not in json.dumps(profile) and '999' not in json.dumps(profile)


def test_classification_profile_and_diagnostics_use_contract_classes(inputs):
    import pandas as pd
    package, _, path, _ = inputs
    contract = build_execution_contract(package, config('binary'))
    pd.DataFrame({'x': [True, False] * 30, 'outcome': ['no', 'yes'] * 30}).to_csv(path, index=False)
    profile = build_search_data_profile(path, contract)
    assert profile['target_summary']['class_proportions'] == {'no': .5, 'yes': .5}
    assert profile['features']['x']['kind'] == 'boolean'
    report = {'stage': 'search', 'metrics': {'brier': .1}, 'error_diagnostics': {
        'confusion_matrix': [[10, 2], [1, 9]],
        'calibration': {'expected_calibration_error': .1, 'bins': [{'lower': 0., 'upper': .1, 'count': 12,
            'mean_probability': .05, 'observed_rate': .08, 'raw_values': [123]}]},
        'classes': [{'class': 'private_category', 'support': 3}, {'class': 'yes', 'support': 10}]}}
    result = project_search_feedback(report, config('binary'))
    assert result['error_diagnostics']['confusion_matrix'] == [[10, 2], [1, 9]]
    assert result['error_diagnostics']['calibration']['bins'][0]['count'] == 12
    assert 'private_category' not in json.dumps(result) and 'raw_values' not in json.dumps(result)


def test_custom_memory_bounded_and_injection_guarded(inputs):
    from harness.model_lab.orchestration.context import candidate_memory
    source = TWO_STAGE + '\n# harmless padding\n' * 1100
    proposal = CandidateDesignTurn.model_validate(turn(inputs[1], implementation_kind='custom',
        custom={'reason': 'Two stage residuals', 'source_code': source}))
    bundle = assemble_candidate(proposal, inputs[1])
    memory = candidate_memory(bundle)
    assert memory['design_summary']['reason'] == 'Two stage residuals'
    assert len(memory['design_summary']['source_code']) == 16384
    bundle.design['turn']['hypothesis'] = 'C:/private/secret.csv'
    with pytest.raises(ValueError):
        candidate_memory(bundle)


def test_cli_help_and_separate_prompt_release(capsys):
    before = PromptRelease.load(PROMPTS)
    assert "request_library" in autonomous_model_design_instruction(PROMPTS)
    assert PromptRelease.load(PROMPTS).release_id == before.release_id
    with pytest.raises(SystemExit) as exc:
        main(["model-lab", "design-run", "--help"])
    assert exc.value.code == 0
    assert "--allow-library-install" in capsys.readouterr().out


def test_install_requires_approval_and_verified_import(inputs, monkeypatch):
    import harness.model_lab.orchestration.controller as module
    installed = set()
    monkeypatch.setattr(module, "_import_available", lambda name: name in installed)
    installs = []
    def installer(package, *, timeout_seconds):
        assert timeout_seconds > 0
        installs.append(package)
        installed.add("imblearn")
    request = turn(inputs[1], "request_library", package_name="imbalanced-learn", import_name="imblearn",
                   reason="Class imbalance", expected_gain="Recall")
    result, _, _ = run(inputs, [request, turn(inputs[1], "stop_and_promote")],
                       budget=DesignBudget(allow_library_install=True), library_installer=installer)
    assert installs == ["imbalanced-learn"] and result["extra_allowed_modules"] == ["imblearn"]


def test_secondary_gate_regression_cannot_replace_passing_candidate(inputs):
    recipe = config()
    recipe["secondary_gates"] = {"rmse_max": 1.}
    before, after = search_report(.5), search_report(.2)
    before["metrics"]["rmse"] = .8
    after["metrics"]["rmse"] = 1.1
    assert not preserves_secondary_gates(before, after, recipe)
    candidates = [{"bundle_id": name, "evaluation_status": "completed", "search": report}
                  for name, report in (("before", before), ("after", after))]
    assert select_final_candidate(candidates, recipe)["bundle_id"] == "before"


def test_journal_recovers_committed_event_with_stale_state(tmp_path):
    journal = DesignJournal(tmp_path)
    journal.record({"value": 1}, "one")
    journal.record({"value": 2}, "two")
    journal.state_path.write_text('{"value": 1}')
    assert journal.restore() == {"value": 2}
    assert json.loads(journal.state_path.read_text()) == {"value": 2}


def test_resume_rejects_changed_contract_or_development(inputs):
    run(inputs, [turn(inputs[1], "stop_and_promote")])
    inputs[2].write_text("changed")
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS).run(*inputs, resume=True)


def test_provider_wire_schema_is_closed_and_decodes_parameter_maps(inputs):
    from harness.model_lab.orchestration.schema import candidate_design_schema, decode_candidate_turn
    schema = candidate_design_schema()
    def check(node):
        if isinstance(node, dict):
            assert "oneOf" not in node and "default" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for child in node.values():
                check(child)
        elif isinstance(node, list):
            for child in node:
                check(child)
    check(schema)
    wire = turn(inputs[1], implementation_kind="compose", compose={
        "estimator_id": "linear_regularized", "params": '{"alpha": 0.5}',
        "param_grid": ['{"alpha": 0.5}', '{"alpha": 1.0}'],
    })
    decoded = CandidateDesignTurn.model_validate(decode_candidate_turn(wire))
    assert decoded.compose.params == {"alpha": .5}
    assert decoded.compose.param_grid == [{"alpha": .5}, {"alpha": 1.}]
    result, _, _ = run(inputs, [wire, turn(inputs[1], "stop_and_promote")])
    assert result["status"] == "ready_for_holdout"


@pytest.mark.parametrize("allow,package,reason", [
    (False, "torch", "library_install_disabled"),
    (True, "unapproved", "package_not_approved_for_install"),
    (True, "--torch", "security_policy_denied"),
])
def test_denied_install_never_calls_installer(inputs, monkeypatch, allow, package, reason):
    import harness.model_lab.orchestration.controller as module
    monkeypatch.setattr(module, "_import_available", lambda name: False)
    def denied(*args, **kwargs):
        pytest.fail("Installer must not run")
    result, transport, _ = run(inputs, [turn(inputs[1], "request_library", package_name=package,
        import_name="torch", reason="Need model", expected_gain="Better fit"), turn(inputs[1], "stop_and_promote")],
        budget=DesignBudget(allow_library_install=allow), library_installer=denied)
    assert result["extra_allowed_modules"] == []
    # Pydantic wraps request validation errors; no untrusted message is exposed.
    assert transport.contexts[-1]["feedback"][-1]["code"] in {reason, "invalid_request_or_execution_failed"}


def test_turn_candidate_and_inspect_budgets(inputs):
    contract = inputs[1]
    replies = [turn(contract, "inspect_component", component_ids=["make_standard_estimator"]),
               turn(contract, "inspect_component", component_ids=["make_standard_estimator"]), turn(contract)]
    result, transport, evaluator = run(inputs, replies, budget=DesignBudget(max_turns=2, max_inspect_turns=1))
    assert result["turns"] == 2 and len(transport.contexts) == 2 and not evaluator.calls
    state = DesignJournal(inputs[3]).restore()
    assert state["inspect_turns"] == 1 and state["feedback"][-1]["code"] == "action_budget_exhausted"


def test_candidate_budget_includes_static_failure(inputs):
    bad = turn(inputs[1], implementation_kind="custom", custom={"reason": "test", "source_code": "import os"})
    result, transport, evaluator = run(inputs, [bad, turn(inputs[1])], budget=DesignBudget(max_candidates=1))
    assert result["candidate_attempts"] == 1 and len(transport.contexts) == 1 and not evaluator.calls


def test_runtime_budget_stops_before_next_external_effect(inputs, monkeypatch):
    import harness.model_lab.orchestration.controller as module
    clock = [0.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    class SlowEvaluator(Evaluator):
        def __call__(self, *args, **kwargs):
            result = super().__call__(*args, **kwargs)
            clock[0] += 10.
            return result
    evaluator = SlowEvaluator()
    result, transport, _ = run(inputs, [turn(inputs[1]), turn(inputs[1], "stop_and_promote")], evaluator,
                               budget=DesignBudget(max_runtime_seconds=5.))
    assert result["status"] == "runtime_exhausted" and result["confirmation_attempts"] == 0
    assert len(transport.contexts) == 1 and len(evaluator.calls) == 1


def test_freeze_resume_finishes_without_repeating_confirmation(inputs, monkeypatch):
    original = IterativeDesignController._freeze
    def interrupt(*args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(IterativeDesignController, "_freeze", staticmethod(interrupt))
    evaluator = Evaluator()
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [turn(inputs[1]), turn(inputs[1], "stop_and_promote")], evaluator)
    monkeypatch.setattr(IterativeDesignController, "_freeze", staticmethod(original))
    result = IterativeDesignController(Transport([]), prompts_dir=PROMPTS, evaluator=evaluator).run(*inputs, resume=True)
    assert result["status"] == "ready_for_holdout" and result["phase"] == "DONE"
    assert len(evaluator.calls) == 2 and (inputs[3] / "ready_for_holdout.json").exists()


def test_private_report_is_not_accepted_as_search_feedback(inputs):
    from harness.model_lab.orchestration.context import project_search_feedback
    with pytest.raises(ValueError, match="Only Search"):
        project_search_feedback({**search_report(), "stage": "confirmation"}, config())


def test_referee_module_approval_flows_through_probes_manifest_and_holdout(tmp_path, monkeypatch):
    import hashlib
    import numpy as np
    import pandas as pd
    from harness.model_lab import kitchen
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    frame = pd.DataFrame({"x": np.arange(48, dtype=float), "y": np.arange(48, dtype=float) * 2,
                          "group": np.arange(48) // 4})
    held = pd.DataFrame({"x": [50., 51., 52., 53.], "y": [100., 102., 104., 106.], "group": [100] * 4})
    development, holdout = tmp_path / "dev.csv", tmp_path / "held.csv"
    frame.to_csv(development, index=False)
    held.to_csv(holdout, index=False)
    source = tmp_path / "candidate.py"
    source.write_text("import torch\ndef fit(train_df, target_col, context):\n    return 2.0\n"
                      "def predict(eval_df, model_state, context):\n    return eval_df['x'] * model_state\n")
    calls = []
    def predict(source, model, batches, target_col, *, timeout, extra_allowed_modules):
        calls.append(("predict", extra_allowed_modules))
        return [data["x"].to_numpy() * 2 for data, _ in batches]
    def fit(source, train, batches, target_col, context, *, timeout, extra_allowed_modules, verify_parity=True):
        calls.append(("fit", extra_allowed_modules))
        predictions = predict(source, b"model", batches, target_col, timeout=timeout,
                              extra_allowed_modules=extra_allowed_modules)
        return kitchen.KitchenBatchResult(predictions, b"model", 0.)
    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    recipe = {"task": "regression", "target_col": "y", "feature_cols": ["x"],
              "split_mode": "group_kfold", "group_col": "group", "n_splits": 3, "confirmation_fraction": .25,
              "holdout_sha256": hashlib.sha256(holdout.read_bytes()).hexdigest(),
              "gate": {"mean_max": 1., "worst_max": 2., "min_gain": 0.}}
    referee.quick_screen_candidate(source, recipe, development, extra_allowed_modules=(name for name in ["torch"]))
    search = tmp_path / "search"
    report = referee.run_development(source, recipe, development, search, evaluate_confirmation=False,
                                     extra_allowed_modules=("torch",))
    assert report["search_qualified"]
    assert json.loads((search / "manifest.json").read_text())["extra_allowed_modules"] == ["torch"]
    assert referee._EXTRA_MODULES.get() == ()
    confirmed = tmp_path / "confirmed"
    report = referee.run_development(source, recipe, development, confirmed,
                                     search_run_dir=search, extra_allowed_modules=("torch",))
    assert report["confirmation"]["passed"]
    with pytest.raises(ValueError, match="Import approvals"):
        referee.freeze_and_evaluate_holdout(confirmed, holdout, extra_allowed_modules=("skrub",))
    official = referee.freeze_and_evaluate_holdout(confirmed, holdout)
    assert official["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert calls and all(modules == ("torch",) for _, modules in calls)
    assert referee._EXTRA_MODULES.get() == ()
