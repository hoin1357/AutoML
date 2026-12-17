"""Iterative design contracts: no network, package installs or real data training."""

import json
from pathlib import Path

import pytest

from harness.broker import TransportResult, PromptRelease
from harness.broker.release import autonomous_model_design_instruction
from harness.cli import main
from harness.model_lab import components, referee
from harness.model_lab.candidates import assemble_candidate, CandidateDesignTurn
from harness.model_lab.design_package import (
    build_design_package, build_execution_contract, execution_contract_to_referee_recipe,
)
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


def test_context_reports_worker_inventory_and_detached_limits(inputs, monkeypatch):
    from harness.model_lab.orchestration import context
    calls = []
    def probe(modules):
        calls.append(tuple(modules))
        return ('numpy', 'sklearn')
    monkeypatch.setattr(context.sandbox, 'select_backend', lambda: 'linux_bwrap')
    monkeypatch.setattr(context.sandbox, 'installed_runtime_modules', probe)
    monkeypatch.setenv('HARNESS_KITCHEN_PYTHON', '/test/python')
    monkeypatch.setenv('HARNESS_WORKER_THREADS', '1')
    context._installed_base_libraries.cache_clear()
    first = build_model_design_context(*inputs[:2])
    assert first['runtime_limits'] == {
        'max_source_bytes': 128 * 1024, 'max_model_bytes': 256 * 1024**2,
        'default_worker_timeout_seconds': 120., 'worker_timeout_seconds': 120.,
        'backend_name': 'linux_bwrap', 'worker_threads': 1,
    }
    assert first['libraries']['installed'] == ['numpy', 'sklearn']
    assert first['libraries']['installed_status'] == 'verified'
    assert first['execution_contract']['timeout'] == inputs[1].timeout
    first['runtime_limits']['max_model_bytes'] = 1
    first['libraries']['installed'].append('missing')
    second = build_model_design_context(*inputs[:2])
    assert second['runtime_limits']['max_model_bytes'] == 256 * 1024**2
    assert second['libraries']['installed'] == ['numpy', 'sklearn']
    custom_contract = build_execution_contract(inputs[0], dict(config(), timeout=17.5))
    custom = build_model_design_context(inputs[0], custom_contract)
    assert custom['runtime_limits']['worker_timeout_seconds'] == custom['execution_contract']['timeout'] == 17.5
    assert custom['runtime_limits']['default_worker_timeout_seconds'] == 120.
    assert calls == [context.BASE_ML_LIBRARIES]
    monkeypatch.setenv('HARNESS_KITCHEN_PYTHON', '/other/python')
    build_model_design_context(*inputs[:2])
    assert len(calls) == 2
    monkeypatch.setenv('HARNESS_KITCHEN_WSL_DISTRO', 'Other')
    build_model_design_context(*inputs[:2])
    assert len(calls) == 3
    monkeypatch.setattr(context.sandbox, 'select_backend', lambda: 'windows_guarded')
    build_model_design_context(*inputs[:2])
    assert len(calls) == 4
    context._installed_base_libraries.cache_clear()


def test_context_does_not_claim_host_libraries_when_worker_unavailable(inputs, monkeypatch):
    from harness.model_lab.orchestration import context
    calls = []
    def probe(modules):
        calls.append(tuple(modules))
        if len(calls) == 1:
            raise context.sandbox.SandboxError('private path must not enter context')
        return ('numpy',)
    monkeypatch.setattr(context.sandbox, 'select_backend', lambda: 'linux_bwrap')
    monkeypatch.setattr(context.sandbox, 'installed_runtime_modules', probe)
    context._installed_base_libraries.cache_clear()
    unavailable = build_model_design_context(*inputs[:2])
    assert unavailable['libraries']['installed'] == []
    assert unavailable['libraries']['installed_status'] == 'unavailable'
    assert 'private path' not in json.dumps(unavailable)
    recovered = build_model_design_context(*inputs[:2])
    assert recovered['libraries']['installed'] == ['numpy']
    assert recovered['libraries']['installed_status'] == 'verified'
    context._installed_base_libraries.cache_clear()


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass", "ranking"])
def test_mlkit_quick_reference_matches_task_and_factory(inputs, task):
    import mlkit
    from harness.model_lab.components.estimators import _FACTORY_CONTROLLED_PARAMS
    from harness.model_lab.components.objectives import OBJECTIVES

    package = inputs[0]
    contract = build_execution_contract(package, config(task))
    quick = build_model_design_context(package, contract)["mlkit_quick_reference"]
    assert quick["import_path"] == "mlkit"
    assert set(quick["estimator_ids"]) == set(OBJECTIVES[task])
    assert {"lightgbm", "catboost", "xgboost"} <= set(quick["estimator_ids"])
    assert ("hist_gbdt" in quick["estimator_ids"]) == (task != "ranking")
    assert set(quick["forbidden_params"]) == _FACTORY_CONTROLLED_PARAMS
    for parameter in ("early_stopping", "random_state", "n_jobs"):
        assert parameter in quick["forbidden_params"]
        with pytest.raises(ValueError, match="Factory-controlled parameters"):
            mlkit.make_standard_estimator(quick["estimator_ids"][0], task=task, params={parameter: False})
    calls = quick["call_patterns"]
    assert set(calls) == {
        "make_standard_estimator", "fit_estimator", "predict_estimator", "tune_with_optuna",
        "fold_safe_target_encode", "FoldSafeTargetEncoder", "inner_splits", "ConvexBlendEnsemble", "validate_state",
    }
    import inspect
    assert "n_trials=" in calls["tune_with_optuna"]
    assert inspect.signature(mlkit.tune_with_optuna).parameters["n_trials"].default is inspect.Parameter.empty
    for name, pattern in calls.items():
        assert name in mlkit.__all__ and name in pattern and "\n" not in pattern
        compile(pattern, "<mlkit example>", "exec")


def test_mlkit_quick_reference_describes_enabled_history(inputs):
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(
        split_mode="chronological", origin_col="origin", target_on_col="target_on",
        history_policy="rolling_observed", history_feature_cols=["x"], holdout_start="2025-01-10",
        folds=[dict(fold_id="search", train_end="2025-01-02",
                    validation_start="2025-01-03", validation_end="2025-01-04")],
        confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-05",
                                 validation_start="2025-01-06", validation_end="2025-01-07")],
    )
    package = inputs[0]
    contract = build_execution_contract(package, settings)
    quick = build_model_design_context(package, contract)["mlkit_quick_reference"]
    assert quick["call_patterns"]["history_df"] == 'history = context.get("history_df")'


@pytest.mark.parametrize('failed', [False, True])
def test_install_invalidates_worker_inventory_even_on_failure(inputs, monkeypatch, failed):
    from harness.model_lab.orchestration import context, controller
    inventory = ['numpy']
    monkeypatch.setattr(context.sandbox, 'select_backend', lambda: 'windows_guarded')
    monkeypatch.setattr(context.sandbox, 'installed_runtime_modules', lambda modules: tuple(inventory))
    monkeypatch.setattr(controller, '_import_available', lambda name: 'optuna' in inventory)
    context.clear_runtime_inventory_cache()
    assert build_model_design_context(*inputs[:2])['libraries']['installed'] == ['numpy']
    def install(package, *, timeout_seconds):
        inventory.append('optuna')
        if failed:
            raise RuntimeError('partial install')
    instance = IterativeDesignController(
        Transport([]), prompts_dir=PROMPTS, library_installer=install,
        budget=DesignBudget(allow_library_install=True, approved_installable_packages=('optuna',)),
    )
    request = CandidateDesignTurn.model_validate(turn(
        inputs[1], 'request_library', package_name='optuna', import_name='optuna',
        reason='Tune model', expected_gain='Lower error',
    ))
    if failed:
        with pytest.raises(RuntimeError, match='partial install'):
            instance._request_library(request, {'extra_allowed_modules': []}, 10)
    else:
        instance._request_library(request, {'extra_allowed_modules': []}, 10)
    assert build_model_design_context(*inputs[:2])['libraries']['installed'] == ['numpy', 'optuna']
    context.clear_runtime_inventory_cache()


def turn(contract, action="submit_candidate", **kwargs):
    result = dict(execution_contract_id=contract.contract_id, hypothesis="Reduce bias",
                  target_weakness="Search error", expected_gain_note="Improve MAE", action=action)
    if action in {"submit_candidate", "screen_candidate"} and not kwargs:
        kwargs = dict(implementation_kind="compose", compose={"estimator_id": "linear_regularized"})
    if action == "stop_and_promote":
        kwargs = {"reason": "Search complete", "recommended_bundle_id": "host-selects", **kwargs}
    return {**result, **kwargs}


def stop_and_confirm(contract, **kwargs):
    stop = turn(contract, "stop_and_promote", **kwargs)
    # In tests with no qualifying model the host denies promotion until the
    # consecutive-failure limit. Qualified candidates still use a single call.
    return [stop] * DesignBudget().max_consecutive_failures


class Transport:
    live = False

    def __init__(self, replies):
        self.replies = iter(replies)
        self.contexts = []

    def run_spec(self):
        return {"provider": "test"}

    def send(self, context):
        self.contexts.append(json.loads(context.messages[1][1]))
        try:
            reply = next(self.replies)
        except StopIteration:
            pytest.fail("Controller requested an unexpected design turn")
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, TransportResult):
            return reply
        return TransportResult("completed", json.dumps(reply))


def search_report(score=.5):
    return {"stage": "search", "search_qualified": True,
            "metrics": {"mae": score, "worst_fold_mae": score + .2, "baseline_gain": .2},
            "worst_fold": "fold-1", "leakage_check": {"passed": True}, "reproducibility": {"passed": True}}


class Evaluator:
    def __init__(self, *, confirmation_passed=True, errors=(), search_scores=()):
        self.calls = []
        self.confirmation_passed = confirmation_passed
        self.errors = iter(errors)
        self.search_scores = iter(search_scores)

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
        return search_report(next(self.search_scores, .6 - .1 * len(self.calls)))


def run(inputs, replies, evaluator=None, budget=None, **kwargs):
    transport = Transport(replies)
    evaluator = evaluator or Evaluator()
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=evaluator, budget=budget, **kwargs)
    result = controller.run(*inputs)
    return result, transport, evaluator


def test_researcher_can_stop_early_without_a_second_request(inputs):
    contract = inputs[1]
    result, transport, evaluator = run(inputs, [turn(contract), turn(contract, "stop_and_promote")])
    assert len(transport.contexts) == 2
    assert result["stop_reason"] == "stop_and_promote" and result["stop_rationale"] == "Search complete"
    assert result["status"] == "ready_for_holdout"
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


def test_repeated_derived_inputs_receive_one_specific_repair_and_can_recover(inputs):
    contract = inputs[1]
    batch = turn(contract, "screen_candidate", experiment={
        "shared": {"estimator_id": "linear_regularized", "feature_transform":
                   "def feature_transform(frame, context):\n    return {'derived': frame['x'] ** 2}\n"},
        "experiments": [{"feature_cols": ["derived"]}, {"feature_cols": ["x", "derived"]}],
    })
    corrected = turn(contract, experiment={**batch["experiment"]["shared"], "feature_cols": ["x"]})
    result, transport, evaluator = run(inputs, [batch, corrected, turn(contract, "stop_and_promote")])
    repair = transport.contexts[1]["repair"]
    assert repair["stage"] == "assembly" and "feature_cols" in repair["hint"] and "feature_transform" in repair["hint"]
    assert result["failed_attempts"] == 2 and result["status"] == "ready_for_holdout"
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


def test_batch_compares_only_search_results_and_isolates_failures(inputs):
    contract = inputs[1]
    batch = turn(contract, research_note="Try depth, then check errors.", experiment=json.dumps({
        "shared": {"feature_cols": ["x"]},
        "experiments": [
            {"estimator_id": "hist_gbdt"},
            {"estimator_id": "hist_gbdt", "feature_cols": ["outcome"]},
            {"estimator_id": "hist_gbdt"},
            {"estimator_id": "linear_regularized"},
            {"experiments": [{}]},
            {"estimator_id": "hist_gbdt", "params": {"max_iter": 5}},
        ],
    }))
    evaluator = Evaluator(errors=[None, ValueError("private secret"), None], search_scores=[.7, .4])
    result, transport, _ = run(inputs, [batch, turn(contract, "stop_and_promote")], evaluator)
    assert result["status"] == "ready_for_holdout"
    assert result["candidate_attempts"] == 2 and result["failed_attempts"] == 3 and result["turns"] == 2
    assert [c["evaluate_confirmation"] for c in evaluator.calls] == [False, False, False, True]
    context = transport.contexts[1]
    rows = context["last_batch"]["results"]
    assert context["research_note"] == result["research_note"] == batch["research_note"]
    assert [r["index"] for r in rows] == list(range(1, 7))
    assert [r["status"] for r in rows] == ["completed", "rejected", "skipped", "rejected", "rejected", "completed"]
    assert rows[2]["bundle_id"] == rows[0]["bundle_id"]
    assert rows[2]["primary_score"] == rows[0]["primary_score"] == .7
    assert rows[5]["eligible"] and rows[5]["worst_score"] == pytest.approx(.6)
    assert rows[5]["baseline_gain"] == .2 and rows[5]["bundle_id"] == result["selected_bundle_id"]
    assert "private secret" not in json.dumps(context)
    assert "hidden_secret" not in json.dumps(DesignJournal(inputs[3]).restore())


def test_batch_screen_has_separate_cap_and_exact_source_can_advance(inputs):
    contract = inputs[1]
    first = turn(contract, "screen_candidate", experiment={"estimator_id": "hist_gbdt"})
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    screen = turn(contract, "screen_candidate", research_note="First note.", experiment={
        "experiments": [first["experiment"], {"estimator_id": "linear_regularized"}]})
    full = turn(contract, research_note="Revised.", experiment={"experiments": [
        {"parent_bundle_id": bundle.bundle_id}, {"estimator_id": "hist_gbdt"}]})
    result, transport, evaluator = run(inputs, [screen, full, turn(contract, "stop_and_promote")],
        screener=lambda *args, **kwargs: screen_report(), budget=DesignBudget(max_screen_attempts=1))
    recent = transport.contexts[1]["last_batch"]
    assert recent["not_run"] == 1 and len(recent["results"]) == 1
    assert recent["results"][0]["primary_score"] == .3 and not recent["results"][0]["eligible"]
    assert result["screen_attempts"] == result["candidate_attempts"] == 1
    assert result["status"] == "ready_for_holdout" and result["research_note"] == "Revised."
    assert len(evaluator.calls) == 2 and evaluator.calls[0]["candidate"].read_bytes() == bundle.source_code.encode()
    assert transport.contexts[2]["last_batch"]["results"][1]["status"] == "skipped"
    assert "987654321" not in json.dumps(transport.contexts)


def test_researcher_can_compare_multiple_screened_models_in_one_full_search_turn(inputs):
    contract = inputs[1]
    options = [{"estimator_id": "hist_gbdt", "params": {"max_iter": n}} for n in (10, 20, 30)]
    saved = [assemble_candidate(CandidateDesignTurn.model_validate(
        turn(contract, "screen_candidate", experiment=spec)), contract) for spec in options]
    screen = turn(contract, "screen_candidate", experiment={"experiments": options})
    promote = turn(contract, experiment={"experiments": [
        {"parent_bundle_id": item.bundle_id} for item in saved[1:]]})
    result, transport, evaluator = run(
        inputs, [screen, promote, turn(contract, "stop_and_promote")],
        screener=lambda *args, **kwargs: screen_report(),
    )
    assert result["screen_attempts"] == 3 and result["candidate_attempts"] == 2
    assert result["turns"] == 3 and result["failed_attempts"] == 0
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, False, True]
    assert [call["candidate"].read_bytes() for call in evaluator.calls[:2]] == [
        item.source_code.encode() for item in saved[1:]]
    context = transport.contexts[2]
    assert {entry["full_search_id"] for entry in context["screened_candidates"] if "full_search_id" in entry} == {
        row["bundle_id"] for row in context["last_batch"]["results"]}


def test_partial_screen_batch_does_not_spend_failure_streak(inputs):
    contract = inputs[1]
    screen = turn(contract, "screen_candidate", experiment={"experiments": [
        {"estimator_id": "hist_gbdt"}, {"estimator_id": "linear_regularized"}]})
    result, transport, _ = run(inputs, [screen, turn(contract), turn(contract, "stop_and_promote")],
        screener=lambda *args, **kwargs: screen_report(),
        budget=DesignBudget(max_screen_attempts=1, max_consecutive_failures=1))
    assert result["stop_reason"] == "stop_and_promote" and result["status"] == "ready_for_holdout"
    assert transport.contexts[1]["last_batch"]["not_run"] == 1
    assert transport.contexts[1]["remaining_budget"]["consecutive_failures"] == 1
    assert result["failed_attempts"] == result["consecutive_failures"] == 0


def test_batch_resume_skips_interrupted_evaluation_without_another_llm_turn(inputs):
    evaluator = Evaluator(errors=[None, KeyboardInterrupt(), None], search_scores=[.6, .3])
    batch = turn(inputs[1], experiment={"shared": {"estimator_id": "hist_gbdt"},
                 "experiments": [{"params": {"max_iter": i}} for i in (4, 5, 6)]})
    budget = DesignBudget(max_turns=1)
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [batch], evaluator, budget)
    result = IterativeDesignController(Transport([]), prompts_dir=PROMPTS, budget=budget,
                                       evaluator=evaluator).run(*inputs, resume=True)
    assert result["turns"] == 1 and result["candidate_attempts"] == 2 and result["failed_attempts"] == 1
    assert result["confirmation_attempts"] == 1 and len(evaluator.calls) == 4
    rows = DesignJournal(inputs[3]).restore()["last_batch"]["results"]
    assert [r["status"] for r in rows] == ["completed", "interrupted", "completed"]
    assert len({r["bundle_id"] for r in rows}) == 3
    assert result["selected_bundle_id"] == rows[2]["bundle_id"]


def test_batch_blocks_sensitive_items_and_research_notes_before_journaling(inputs):
    private_path = "/tmp/private.csv"
    invalid = turn(inputs[1], research_note=private_path, experiment={"estimator_id": "hist_gbdt"})
    batch = turn(inputs[1], research_note="Safe note.", experiment={"experiments": [
        {"estimator_id": "linear_regularized", "feature_transform": private_path},
        {"estimator_id": "hist_gbdt"}]})
    result, transport, evaluator = run(inputs, [invalid, batch, turn(inputs[1], "stop_and_promote")])
    rows = transport.contexts[2]["last_batch"]["results"]
    assert [row["status"] for row in rows] == ["rejected", "completed"]
    assert result["failed_attempts"] == 2 and result["research_note"] == "Safe note."
    assert private_path not in DesignJournal(inputs[3]).journal_path.read_text(encoding="utf8")
    assert private_path not in json.dumps(transport.contexts)
    assert result["status"] == "ready_for_holdout" and len(evaluator.calls) == 2


def test_batch_never_promotes_a_failed_safety_check(inputs):
    class UnsafeFirst(Evaluator):
        def __call__(self, *args, **kwargs):
            report = super().__call__(*args, **kwargs)
            if len(self.calls) == 1:
                report["leakage_check"]["passed"] = False
            return report

    batch = turn(inputs[1], experiment={"experiments": [
        {"estimator_id": "hist_gbdt"}, {"estimator_id": "linear_regularized"}]})
    result, transport, _ = run(inputs, [batch, turn(inputs[1], "stop_and_promote")],
                               evaluator=UnsafeFirst(search_scores=[.1, .5]))
    unsafe, safe = transport.contexts[1]["last_batch"]["results"]
    assert unsafe["code"] == "search_safety_check_failed" and not unsafe["eligible"]
    assert result["selected_bundle_id"] == safe["bundle_id"] and result["confirmation_attempts"] == 1


@pytest.mark.parametrize("limit,expected", [("max_candidates", 1), ("max_failed_attempts", 0)])
def test_batch_stops_at_each_evaluation_budget(inputs, limit, expected):
    batch = turn(inputs[1], experiment={"experiments": [
        {"estimator_id": "invalid"}, {"estimator_id": "hist_gbdt"}, {"estimator_id": "linear_regularized"}]})
    result, _, evaluator = run(inputs, [batch], budget=DesignBudget(**{limit: 1}))
    assert result["stop_reason"] == limit.removeprefix("max_")
    assert result["candidate_attempts"] == expected and result["failed_attempts"] == 1
    assert sum(not call["evaluate_confirmation"] for call in evaluator.calls) == expected


def test_search_only_never_requests_confirmation_on_promotion(inputs):
    result, _, evaluator = run(inputs, [turn(inputs[1]), turn(inputs[1], "stop_and_promote")],
                               budget=DesignBudget(search_only=True))
    assert result["status"] == "search_only" and result["confirmation_attempts"] == 0
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False]


def test_budget_signal_allows_last_decision_without_convergence_challenge(inputs):
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=9, output_tokens=1)
    result, transport, _ = run(inputs, [first, turn(inputs[1], "stop_and_promote")],
                                budget=DesignBudget(max_tokens=25, challenge_early_promote=True))
    signal = transport.contexts[1]["budget_signal"]
    assert signal["likely_last_turn"] and signal["reasons"] == ["tokens"]
    assert signal["mean_turn_tokens"] == 10
    assert result["stop_reason"] == "stop_and_promote" and result["confirmation_attempts"] == 1


def test_studio_time_only_continues_after_large_usage_and_confirms(inputs):
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=1_000_000, output_tokens=100)
    result, transport, evaluator = run(inputs, [first, turn(inputs[1], "stop_and_promote")],
                                       budget=DesignBudget(max_tokens=None, reserve_finalization=True))
    assert len(transport.contexts) == 2 and transport.contexts[1]["remaining_budget"]["tokens"] is None
    assert "tokens" not in transport.contexts[1]["budget_signal"]["reasons"]
    assert result["status"] == "ready_for_holdout" and result["stop_reason"] == "stop_and_promote"
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


def test_studio_finishes_before_another_token_heavy_request(inputs):
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=9, output_tokens=1)
    result, transport, evaluator = run(inputs, [first], budget=DesignBudget(max_tokens=25, reserve_finalization=True))
    assert result["status"] == "ready_for_holdout" and result["stop_reason"] == "tokens"
    assert result["tokens_used"] == 10 and len(transport.contexts) == 1
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


@pytest.mark.parametrize("passed", [True, False])
def test_studio_spends_last_local_fit_on_screen_without_granting_eligibility(inputs, passed):
    class Search(Evaluator):
        def __call__(self, *args, **kwargs):
            report = super().__call__(*args, **kwargs)
            if not kwargs["evaluate_confirmation"]:
                report["reproducibility"]["passed"] = passed
            return report

    first = TransportResult("completed", json.dumps(turn(inputs[1], "screen_candidate")),
                            input_tokens=9, output_tokens=1)
    result, transport, evaluator = run(inputs, [first], evaluator=Search(), screener=lambda *a, **k: screen_report(),
                                       budget=DesignBudget(max_tokens=10, reserve_finalization=True))
    state = DesignJournal(inputs[3]).restore()
    assert len(transport.contexts) == result["screen_attempts"] == result["candidate_attempts"] == 1
    assert state["candidates"][0]["source_sha256"] == state["screened_candidates"][0]["source_sha256"]
    assert state["candidates"][0]["parent_bundle_id"] == state["screened_candidates"][0]["bundle_id"]
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == ([False, True] if passed else [False])
    assert result["status"] == ("ready_for_holdout" if passed else "token_budget_exhausted")
    assert (inputs[3] / "ready_for_holdout.json").exists() == passed


@pytest.mark.parametrize(("seconds", "completed"), [(35, 1), (55, 3)])
def test_studio_reserves_confirmation_time_per_experiment_in_batch(inputs, monkeypatch, seconds, completed):
    from harness.model_lab.orchestration import controller
    clock = [0.]
    monkeypatch.setattr(controller.time, "monotonic", lambda: clock[0])

    class Timed(Evaluator):
        def __call__(self, *args, **kwargs):
            clock[0] += 10.
            return super().__call__(*args, **kwargs)

    batch = turn(inputs[1], experiment={"experiments": [
        {"estimator_id": "hist_gbdt"}, {"estimator_id": "linear_regularized"}, {"estimator_id": "lightgbm"}]})
    result, transport, evaluator = run(inputs, [batch], evaluator=Timed(),
                                       budget=DesignBudget(max_runtime_seconds=seconds, reserve_finalization=True))
    state = DesignJournal(inputs[3]).restore()
    assert state["last_batch"].get("not_run", 0) == 3 - completed and "pending_experiments" not in state
    assert result["status"] == "ready_for_holdout" and result["stop_reason"] == "finalization_reserve"
    assert result["elapsed_seconds"] == (completed + 1) * 10 and len(transport.contexts) == 1
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False] * completed + [True]


@pytest.mark.parametrize("reason", ["token_budget_exhausted", "runtime_exhausted"])
def test_studio_host_admission_denial_is_not_charged_or_retried(inputs, reason):
    rejected = RuntimeError("host exhausted")
    rejected.budget_status = reason
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=10, output_tokens=2)
    result, transport, evaluator = run(inputs, [first, rejected], budget=DesignBudget(reserve_finalization=True))
    assert result["turns"] == 1 and result["tokens_used"] == 12 and result["failed_attempts"] == 0
    assert len(transport.contexts) == 2
    if reason == "token_budget_exhausted":
        assert result["status"] == "ready_for_holdout" and len(evaluator.calls) == 2
    else:
        assert result["status"] == "runtime_exhausted" and len(evaluator.calls) == 1


def test_development_keeps_time_for_full_validation_of_the_best_screen(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller

    clock = [0.]
    monkeypatch.setattr(controller.time, "monotonic", lambda: clock[0])

    def screen(*args, **kwargs):
        clock[0] += 10
        return {**screen_report(), "elapsed_seconds": 10.}

    result, transport, evaluator = run(
        inputs, [turn(inputs[1], "screen_candidate")], screener=screen,
        budget=DesignBudget(search_only=True, max_runtime_seconds=45),
    )
    state = DesignJournal(inputs[3]).restore()
    assert result["status"] == "search_only" and result["stop_reason"] == "finalization_reserve"
    assert result["candidate_attempts"] == result["screen_attempts"] == len(transport.contexts) == 1
    assert state["candidates"][0]["source_sha256"] == state["screened_candidates"][0]["source_sha256"]
    assert not evaluator.calls[0]["evaluate_confirmation"] and result["confirmation_attempts"] == 0


@pytest.mark.parametrize(("remaining", "choice"), [(500, "best"), (80, "fast"), (5, "fast")])
def test_last_validation_favors_a_candidate_that_can_finish(inputs, remaining, choice):
    from harness.model_lab.orchestration.policy import finalization_reserve

    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(inputs[1]))
    screens = [
        dict(bundle_id=name, source_sha256=name, evaluation_status="completed",
             quick_screen=dict(primary_score=score, elapsed_seconds=duration))
        for name, score, duration in [("best", .15, 100), ("fast", .2, 10), ("failed", .12, 2)]
    ]
    state = dict(candidates=[dict(source_sha256="failed", evaluation_status="failed")],
                 screened_candidates=screens)
    cost, selected = finalization_reserve(state, recipe, remaining_seconds=remaining, search_only=True)
    assert selected == choice and cost > 0


def test_unrelated_fit_cannot_spend_the_last_full_validation_window(inputs, monkeypatch):
    from harness.model_lab import kitchen

    clock = [0.]
    monkeypatch.setattr(kitchen.time, "monotonic", lambda: clock[0])
    limits = []

    def screen(*args, **kwargs):
        clock[0] += 10.
        return {**screen_report(), "elapsed_seconds": 10.}

    class SlowChallenger(Evaluator):
        def __call__(self, *args, **kwargs):
            limits.append(kitchen._worker_timeout(120))
            if len(limits) == 1:
                clock[0] += limits[0]
                raise RuntimeError("worker timeout")
            return super().__call__(*args, **kwargs)

    result, _, evaluator = run(
        inputs, [turn(inputs[1], "screen_candidate"),
                 turn(inputs[1], implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})],
        evaluator=SlowChallenger(), screener=screen,
        budget=DesignBudget(search_only=True, max_runtime_seconds=100),
    )
    state = DesignJournal(inputs[3]).restore()
    assert result["status"] == "search_only" and result["failed_attempts"] == 1
    assert sum(limits) == 90 and min(limits) > 0
    assert state["candidates"][-1]["source_sha256"] == state["screened_candidates"][0]["source_sha256"]
    assert len(evaluator.calls) == 1 and not evaluator.calls[0]["evaluate_confirmation"]


@pytest.mark.parametrize(("limit", "calls"), [(4.8, 1), (10., 2)])
def test_live_development_reserves_completed_candidate_near_deadline(inputs, monkeypatch, limit, calls):
    from harness.model_lab.orchestration import controller

    clock = [0.]
    monkeypatch.setattr(controller.time, "monotonic", lambda: clock[0])

    class Timed(Transport):
        live = True

        def send(self, context):
            clock[0] += 4.
            return super().send(context)

    transport = Timed([turn(inputs[1]), turn(inputs[1], "stop_and_promote")])
    evaluator = Evaluator()
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=evaluator,
        budget=DesignBudget(max_runtime_seconds=limit, search_only=True)).run(*inputs)
    assert len(transport.contexts) == calls and clock[0] < limit
    assert result["status"] == "search_only" and result["selected_bundle_id"]
    assert result["confirmation_attempts"] == 0 and len(evaluator.calls) == 1


@pytest.mark.parametrize("reserve", [False, True])
def test_development_deadline_preserves_completed_selection_without_new_work(inputs, reserve):
    rejected = RuntimeError("host exhausted")
    rejected.budget_status = "runtime_exhausted"
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=10, output_tokens=2)
    result, transport, evaluator = run(
        inputs, [first, rejected], budget=DesignBudget(search_only=True, reserve_finalization=reserve),
    )
    assert result["status"] == "search_only" and result["stop_reason"] == "runtime_seconds"
    assert result["selected_bundle_id"] and result["confirmation_attempts"] == 0
    assert len(transport.contexts) == 2 and result["tokens_used"] == 12
    assert len(evaluator.calls) == 1 and not evaluator.calls[0]["evaluate_confirmation"]


def test_batch_checks_runtime_before_every_candidate(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller
    clock = [0.]
    monkeypatch.setattr(controller.time, "monotonic", lambda: clock[0])

    def slow_screen(*args, **kwargs):
        clock[0] += 6.
        return screen_report()

    batch = turn(inputs[1], "screen_candidate", experiment={"experiments": [
        {"estimator_id": "hist_gbdt"}, {"estimator_id": "linear_regularized"}]})
    result, transport, _ = run(inputs, [batch], screener=slow_screen, budget=DesignBudget(max_runtime_seconds=5))
    assert transport.contexts[0]["budget_signal"]["reasons"] == ["runtime_seconds"]
    assert result["stop_reason"] == "runtime_seconds" and result["screen_attempts"] == 1
    assert len(DesignJournal(inputs[3]).restore()["screened_candidates"]) == 1


def test_near_limit_sends_decision_summary_instead_of_losing_final_turn(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller
    build = controller.compact_model_design_context

    def large_view(context):
        view = build(context)
        if view["previous_candidates"]:
            view["optional_details"] = "x" * 120_000
        return view

    monkeypatch.setattr(controller, "compact_model_design_context", large_view)
    transport = Transport([TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=1500, output_tokens=300),
                           turn(inputs[1], "stop_and_promote")])
    transport.live = True
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_tokens=100_000, challenge_early_promote=True)).run(*inputs)
    assert len(transport.contexts) == 2 and result["status"] == "ready_for_holdout"
    last = transport.contexts[1]
    assert last["budget_signal"]["decision_summary_only"] and last["budget_signal"]["likely_last_turn"]
    assert last["exploration_status"]["best_bundle_id"] == result["selected_bundle_id"]
    assert "optional_details" not in last and result["tokens_used"] <= 100_000


def test_optional_recall_yields_to_current_results_near_token_limit(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller

    monkeypatch.setattr(controller, "recent_research_memory", lambda *args: {"candidate": {
        "bundle_id": "too-large", "source_code": "x" * 100_000}})
    transport = Transport([TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=1500,
                                           output_tokens=300), turn(inputs[1], "stop_and_promote")])
    transport.live = True
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_tokens=100_000, challenge_early_promote=False)).run(*inputs)
    last = transport.contexts[-1]
    assert result["status"] == "ready_for_holdout" and last["previous_candidates"][0]["search"]
    assert "research_memory" not in last and not last["budget_signal"].get("decision_summary_only")


def test_final_decision_keeps_best_screen_for_full_search(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller
    build = controller.compact_model_design_context

    def large_view(context):
        view = build(context)
        if view["screened_candidates"]:
            view["optional_details"] = "x" * 120_000
        return view

    monkeypatch.setattr(controller, "compact_model_design_context", large_view)
    contract = inputs[1]
    first = turn(contract, "screen_candidate", experiment={"estimator_id": "hist_gbdt"})
    best = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    batch = turn(contract, "screen_candidate", experiment={"experiments": [
        first["experiment"], {"estimator_id": "linear_regularized"}]})
    transport = Transport([TransportResult("completed", json.dumps(batch), input_tokens=1500, output_tokens=300),
                           turn(contract, experiment={"parent_bundle_id": best.bundle_id})])
    transport.live = True
    scores = iter([.2, .6])
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        screener=lambda *a, **kw: {**screen_report(), "primary_score": next(scores)},
        budget=DesignBudget(max_tokens=100_000, max_turns=2)).run(*inputs)
    assert result["status"] == "ready_for_holdout" and result["candidate_attempts"] == 1
    last = transport.contexts[1]
    assert last["budget_signal"]["decision_summary_only"]
    assert last["screened_candidates"] == [{"bundle_id": best.bundle_id, "quick_screen": {"primary_score": .2}}]


@pytest.mark.parametrize("output_tokens,overrun", [(45_000, 0), (90_000, 15_000)])
def test_codex_output_reserve_blocks_unaffordable_retry_and_reports_actual_overrun(inputs, output_tokens, overrun):
    transport = Transport([TransportResult("completed", json.dumps(turn(inputs[1])),
                                           input_tokens=25_000, output_tokens=output_tokens)])
    transport.live = True
    transport.run_spec = lambda: {"provider": "codex_ephemeral"}
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_tokens=100_000)).run(*inputs)
    assert len(transport.contexts) == 1 and result["stop_reason"] == "tokens"
    assert transport.contexts[0]["budget_signal"]["output_reserve_tokens"] == 2048
    assert result["tokens_used"] == 25_000 + output_tokens
    assert result["token_usage"]["estimated_tokens"] == 0
    assert result.get("token_budget_overrun", 0) == overrun
    assert result["status"] == "ready_for_holdout"


def test_promotion_without_evidence_cannot_end_research(inputs):
    contract = inputs[1]
    result, transport, evaluator = run(inputs, [
        turn(contract, "stop_and_promote", recommended_bundle_id="absent"),
        turn(contract), turn(contract, "stop_and_promote"),
    ])
    assert transport.contexts[1]["feedback"][-1]["code"] == "qualified_full_search_required"
    assert result["status"] == "ready_for_holdout" and result["candidate_attempts"] == 1
    assert len(evaluator.calls) == 2


def test_unsubstantiated_promotion_never_claims_a_validation(inputs):
    result, transport, evaluator = run(inputs, stop_and_confirm(inputs[1]))
    assert result["stop_reason"] == "consecutive_failures"
    assert result["status"] == "no_qualified_candidate" and not evaluator.calls
    assert len(transport.contexts) == DesignBudget().max_consecutive_failures


def test_token_budget_counts_bad_replies_and_retries_across_resume(inputs):
    result, transport, _ = run(inputs, [
        TransportResult("completed", "bad json", input_tokens=6, output_tokens=2),
        TransportResult("timeout", input_tokens=2),
    ], budget=DesignBudget(max_tokens=10))
    assert [item["remaining_budget"]["tokens"] for item in transport.contexts] == [10, 2]
    assert result["tokens_used"] == 10 and result["stop_reason"] == "tokens"
    assert result["token_usage"] == {"input_tokens": 8, "output_tokens": 2, "estimated_tokens": 0}
    replay = Transport([TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=3, output_tokens=1)])
    result = IterativeDesignController(replay, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_tokens=14)).run(*inputs, resume=True)
    assert replay.contexts[0]["remaining_budget"]["tokens"] == 4
    assert result["tokens_used"] == 14 and result["stop_reason"] == "tokens"
    assert result["status"] == "ready_for_holdout" and result["confirmation_attempts"] == 1


def test_no_live_call_when_prompt_would_exceed_budget(inputs):
    transport = Transport([])
    transport.live = True
    result = IterativeDesignController(transport, prompts_dir=PROMPTS,
        budget=DesignBudget(max_tokens=10)).run(*inputs)
    assert result["stop_reason"] == "tokens" and result["turns"] == result["tokens_used"] == 0
    assert not transport.contexts


def test_live_request_is_limited_and_prompt_estimate_is_replaced_by_usage(inputs):
    from types import SimpleNamespace
    from harness.broker.transport import OpenAIResponsesTransport

    calls = []

    def create(**options):
        calls.append(options)
        part = SimpleNamespace(type="output_text", text=json.dumps(turn(inputs[1])))
        message = SimpleNamespace(type="message", status="completed", content=[part])
        return SimpleNamespace(status="completed", output=[message],
                               usage=SimpleNamespace(input_tokens=2712, output_tokens=146))

    transport = OpenAIResponsesTransport(
        "test", max_output_tokens=1_000_000, timeout_seconds=900,
        client_factory=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=create)),
    )
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_turns=1, max_runtime_seconds=120, max_tokens=500_000)).run(*inputs)
    assert len(calls) == 1 and 0 < calls[0]["timeout"] <= 120
    assert 0 < calls[0]["max_output_tokens"] < 500_000
    assert result["tokens_used"] == 2858 and result["token_usage"]["estimated_tokens"] == 0


def test_early_stop_requests_review_and_accepts_same_bundle_next_turn(inputs):
    contract = inputs[1]
    candidate = turn(contract)
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(candidate), contract)
    budget = DesignBudget(max_turns=4, max_candidates=2, max_failed_attempts=1, max_consecutive_failures=1,
                          challenge_early_promote=True)
    assert budget.challenge_early_promote is True
    result, transport, evaluator = run(
        inputs, [candidate, *stop_and_confirm(contract, recommended_bundle_id=bundle.bundle_id)], budget=budget)

    review = transport.contexts[2]["feedback"][-1]
    assert review["action"] == "stop_and_promote"
    assert review["status"] == "review_requested"
    assert review["code"] == "confirm_convergence_before_promote"
    assert review["recommended_bundle_id"] == bundle.bundle_id
    assert review["message"]
    assert review["exploration_status"] == {
        "completed_official_count": 1,
        "distinct_families_tried": [bundle.family_id],
        "stale_rounds_since_best": 0,
        "best_official_score": .5,
    }
    assert transport.contexts[2]["remaining_budget"]["failed_attempts"] == 1
    assert transport.contexts[2]["remaining_budget"]["consecutive_failures"] == 1
    assert result["status"] == "ready_for_holdout" and result["selected_bundle_id"] == bundle.bundle_id
    assert result["turns"] == 3 and result["candidate_attempts"] == 1
    assert result["research"]["promotion_review"] == {"measured_alternatives": 0, "trials_since_leader": 0}
    assert result["failed_attempts"] == result["consecutive_failures"] == 0
    assert result["confirmation_attempts"] == 1
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


def test_promotion_counts_a_measured_alternative_without_requiring_a_second_winner(inputs):
    class WeakerChallenger(Evaluator):
        def __call__(self, *a, **kw):
            report = super().__call__(*a, **kw)
            if len(self.calls) == 2:
                report["metrics"]["baseline_gain"] = -.2
                report["search_qualified"] = False
            return report

    contract = inputs[1]
    stop = turn(contract, "stop_and_promote")
    challenger = turn(contract, implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})
    result, transport, evaluator = run(
        inputs, [turn(contract), stop, challenger, stop], evaluator=WeakerChallenger(search_scores=(.5, .9)),
        budget=DesignBudget(challenge_early_promote=True))
    assert result["research"]["promotion_review"] == {"measured_alternatives": 1, "trials_since_leader": 1}
    status = transport.contexts[3]["exploration_status"]
    assert status["measured_search_count"] == len(status["distinct_families_tried"]) == 2
    assert status["completed_official_count"] == 1 and status["stale_rounds_since_best"] == 1
    assert result["status"] == "ready_for_holdout" and result["selected_bundle_id"] == status["best_bundle_id"]
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, False, True]


def test_early_stop_review_runs_more_search_before_promoting_best(inputs):
    contract = inputs[1]
    first = turn(contract)
    better = turn(contract, implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})
    stale = turn(contract, implementation_kind="compose",
                 compose={"estimator_id": "linear_regularized", "params": {"alpha": .5}})
    first_id = assemble_candidate(CandidateDesignTurn.model_validate(first), contract).bundle_id
    better_id = assemble_candidate(CandidateDesignTurn.model_validate(better), contract).bundle_id
    result, transport, evaluator = run(inputs, [
        first,
        turn(contract, "stop_and_promote", recommended_bundle_id=first_id),
        turn(contract, "explore_workspace", workspace={"operation": "list_files"}),
        better,
        stale,
        turn(contract, "stop_and_promote", recommended_bundle_id=better_id),
    ], evaluator=Evaluator(search_scores=(.5, .3, .4)), budget=DesignBudget(challenge_early_promote=True))

    assert transport.contexts[2]["feedback"][-1]["code"] == "confirm_convergence_before_promote"
    state = DesignJournal(inputs[3]).restore()
    assert state["promote_challenges"] == 1
    assert result["status"] == "ready_for_holdout" and result["selected_bundle_id"] == better_id
    assert result["explore_turns"] == 1 and result["turns"] == 6
    assert result["candidate_attempts"] == 3 and result["failed_attempts"] == 0
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, False, False, True]


def test_screen_after_an_official_improvement_cannot_skip_convergence_review(inputs):
    contract = inputs[1]
    stop = turn(contract, "stop_and_promote")
    result, transport, _ = run(inputs, [
        turn(contract), stop,
        turn(contract, implementation_kind="compose", compose={"estimator_id": "hist_gbdt"}),
        turn(contract, "screen_candidate"), stop, stop,
    ], evaluator=Evaluator(search_scores=(.5, .3)), screener=lambda *a, **kw: screen_report(),
        budget=DesignBudget(challenge_early_promote=True))

    status = transport.contexts[4]["exploration_status"]
    assert status["completed_official_count"] == 2 and status["completed_screen_count"] == 1
    assert status["stale_rounds_since_best"] == 0
    assert transport.contexts[5]["feedback"][-1]["code"] == "confirm_convergence_before_promote"
    assert result["status"] == "ready_for_holdout"


def test_convergence_review_follows_each_new_leader_only_once(inputs):
    contract = inputs[1]
    candidates = [
        turn(contract),
        turn(contract, implementation_kind="compose", compose={"estimator_id": "hist_gbdt"}),
        turn(contract, implementation_kind="compose", compose={"estimator_id": "catboost"}),
    ]
    bundles = [assemble_candidate(CandidateDesignTurn.model_validate(candidate), contract) for candidate in candidates]
    replies = []
    for candidate, bundle in zip(candidates, bundles):
        replies.extend([candidate, turn(contract, "stop_and_promote", recommended_bundle_id=bundle.bundle_id)])
    replies.append(replies[-1])  # Same leader after its review may now proceed.
    result, transport, _ = run(inputs, replies, evaluator=Evaluator(search_scores=(.5, .4, .3)),
                               budget=DesignBudget(challenge_early_promote=True))

    assert result["status"] == "ready_for_holdout" and result["selected_bundle_id"] == bundles[-1].bundle_id
    assert result["turns"] == 7 and result["failed_attempts"] == 0
    second_review = transport.contexts[4]["feedback"][-1]
    assert second_review["status"] == "review_requested"
    assert second_review["exploration_status"] == {
        "completed_official_count": 2,
        "distinct_families_tried": [bundle.family_id for bundle in bundles[:2]],
        "stale_rounds_since_best": 0,
        "best_official_score": .4,
    }
    assert DesignJournal(inputs[3]).restore()["promote_challenges"] == 3


@pytest.mark.parametrize("options", [
    {"max_turns": 3}, {"max_runtime_seconds": 30}, {"challenge_early_promote": False},
])
def test_early_stop_promotes_without_review_when_disabled_or_budget_is_tight(inputs, monkeypatch, options):
    import harness.model_lab.orchestration.controller as module

    monkeypatch.setattr(module.time, "monotonic", lambda: 0.)
    contract = inputs[1]
    result, _, evaluator = run(inputs, [turn(contract), turn(contract, "stop_and_promote")],
                               budget=DesignBudget(**options))

    assert result["status"] == "ready_for_holdout"
    assert result["turns"] == 2 and result["confirmation_attempts"] == 1
    assert result["failed_attempts"] == 0
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == [False, True]


def test_inspect_passes_actual_source_next_turn(inputs):
    contract = inputs[1]
    result, transport, evaluator = run(inputs, [
        turn(contract, "inspect_component", component_ids=["make_standard_estimator"]),
        turn(contract, "stop_and_promote"),
        turn(contract, "stop_and_promote"),
    ], budget=DesignBudget(max_turns=3))
    actual = components.inspect_component("make_standard_estimator")
    assert transport.contexts[1]["inspected_components"][0]["source_code"] == actual["component_source"]
    assert transport.contexts[1]["inspected_components"][0]["example"].startswith("from mlkit import ")
    assert "def make_standard_estimator" in actual["source_code"]
    assert not transport.contexts[2]["inspected_components"]
    assert result["turns"] == 3 and not evaluator.calls


def test_workspace_exploration_has_separate_budget(inputs):
    contract = inputs[1]
    result, transport, evaluator = run(inputs, [
        turn(contract, "explore_workspace", workspace={"operation": "list_files"}),
        turn(contract, "explore_workspace", workspace={"operation": "read_file", "path": "search_data.csv"}),
        turn(contract, "explore_workspace", workspace={"operation": "run_python", "code": "print(42)"}),
        *stop_and_confirm(contract),
    ])
    assert result["explore_turns"] == 3 and result["candidate_attempts"] == 0
    assert result["failed_attempts"] == 0 and not evaluator.calls
    assert transport.contexts[-1]["workspace_results"][-1]["result"]["stdout"].strip() == "42"
    assert transport.contexts[-1]["remaining_budget"]["explore_turns"] is None
    assert any(
        f["path"] == "search_data.csv" for f in transport.contexts[-1]["workspace_files"])


def test_workspace_failures_and_limit_never_charge_candidates(inputs):
    contract = inputs[1]
    result, transport, _ = run(inputs, [
        turn(contract, "explore_workspace", workspace={"operation": "read_file", "path": "../development.csv"}),
        turn(contract, "explore_workspace", workspace={"operation": "run_python", "code": "raise ValueError('bad')"}),
        turn(contract, "explore_workspace", workspace={"operation": "list_files"}),
        turn(contract, "stop_and_promote"),
    ], budget=DesignBudget(max_explore_turns=2, max_turns=4))
    assert result["candidate_attempts"] == 0 and result["explore_turns"] == 2
    assert result["failed_attempts"] == 2
    assert transport.contexts[-1]["feedback"][-1]["code"] == "action_budget_exhausted"


@pytest.mark.parametrize(("code", "reason_code", "diagnostics"), [
    ("import os.path", "disallowed_import", {"blocked_module": "os.path"}),
    ("x.__class__", "unsafe_attribute_access", {"blocked_attribute": "__class__"}),
    ("getattr(1, 'local_value')", "unsafe_call", {"blocked_symbol": "getattr"}),
])
def test_workspace_static_denial_surfaces_in_next_turn(inputs, code, reason_code, diagnostics):
    from harness.model_lab.orchestration._workspace_worker import ALLOWED

    contract = inputs[1]
    result, transport, _ = run(inputs, [
        turn(contract, "explore_workspace", workspace={"operation": "run_python",
                                                      "code": f"print('private_marker')\n{code}"}),
        turn(contract, "stop_and_promote"),
    ], budget=DesignBudget(max_turns=2))
    expected = {"reason_code": reason_code, "line": 2, "allowed_modules": sorted(ALLOWED), **diagnostics}
    context = transport.contexts[-1]
    for item in (context["workspace_results"][-1]["result"], context["feedback"][-1]):
        assert {name: item[name] for name in expected} == expected
        assert "private_marker" not in json.dumps(item)
        assert "local_value" not in json.dumps(item)
    assert result["failed_attempts"] == 1 and result["candidate_attempts"] == 0


def test_workspace_results_bounded_and_explore_budget_can_expand(inputs):
    contract = inputs[1]
    request = turn(contract, "explore_workspace", workspace={"operation": "list_files"})
    result, _, _ = run(inputs, [request] * 9, budget=DesignBudget(max_turns=9, max_explore_turns=9))
    assert result["explore_turns"] == 9 and result["candidate_attempts"] == 0
    assert len(DesignJournal(inputs[3]).restore()["workspace_results"]) == 8
    transport = Transport([request, turn(contract, "stop_and_promote")])
    resumed = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
        budget=DesignBudget(max_turns=11, max_explore_turns=10)).run(*inputs, resume=True)
    assert resumed["explore_turns"] == 10 and resumed["candidate_attempts"] == 0
    assert len(transport.contexts[-1]["workspace_results"]) == 8


def test_default_screen_respects_registered_ids(inputs, monkeypatch):
    package, _, data, output = inputs
    contract = build_execution_contract(package, {**config(), "screen_fold_ids": ["fold-2", "fold-3"]})
    calls = []

    def screen(*args, fold_ids, **kwargs):
        calls.append(tuple(fold_ids))
        return {"stage": "quick_screen", "primary_metric": "mae",
                "primary_score": 1.5, "gain": .15, "elapsed_seconds": .1,
                "metrics": {"mae": 1.5}, "folds": [{"fold_id": name} for name in fold_ids]}

    monkeypatch.setattr(referee, "quick_screen_candidate", screen)
    result, transport, _ = run((package, contract, data, output), [
        turn(contract, "screen_candidate"), *stop_and_confirm(contract)])
    assert calls == [("fold-2", "fold-3")]
    report = transport.contexts[-1]["screened_candidates"][0]["quick_screen"]
    assert report["primary_score"] == 1.5 and report["gain"] == pytest.approx(.15)
    assert [f["fold_id"] for f in report["folds"]] == ["fold-2", "fold-3"]
    assert result["candidate_attempts"] == 0 and result["screen_attempts"] == 1


def test_default_screen_uses_first_middle_and_last_static_fold(inputs, monkeypatch):
    package, _, data, _ = inputs
    settings = config()
    settings.update(split_mode="kfold", group_col=None, n_splits=5)
    contract = build_execution_contract(package, settings)
    recipe = execution_contract_to_referee_recipe(contract)

    def screen(*args, fold_ids, **kwargs):
        return {"folds": [{"fold_id": name} for name in fold_ids]}

    monkeypatch.setattr(referee, "quick_screen_candidate", screen)
    controller = IterativeDesignController(Transport([]), prompts_dir=PROMPTS)
    report = controller._screen(contract, None, recipe, data)
    assert [fold["fold_id"] for fold in report["folds"]] == ["fold-1", "fold-3", "fold-5"]


@pytest.mark.parametrize(("screen_fold_ids", "expected_folds"), [
    (None, ["first", "last"]),
    (["fold-2"], ["fold-2"]),
])
def test_screen_uses_parsed_chronological_fold_ids(inputs, monkeypatch, screen_fold_ids, expected_folds):
    package, _, data, output = inputs
    settings = config()
    settings.pop("confirmation_fraction")
    settings.update(split_mode="chronological", origin_col="origin", target_on_col="target_on",
        screen_fold_ids=screen_fold_ids,
        holdout_start="2025-02-01", folds=[
            dict(fold_id="first", train_end="2025-01-02", validation_start="2025-01-03", validation_end="2025-01-04"),
            dict(train_end="2025-01-05", validation_start="2025-01-06", validation_end="2025-01-07"),
            dict(fold_id="last", train_end="2025-01-08", validation_start="2025-01-09", validation_end="2025-01-10")],
        confirmation_folds=[dict(fold_id="confirm", train_end="2025-01-15", validation_start="2025-01-16", validation_end="2025-01-17")])
    contract = build_execution_contract(package, settings)
    calls = []
    def screen(*args, fold_ids, **kwargs):
        calls.append(list(fold_ids))
        return {"stage": "quick_screen", "primary_metric": "mae", "primary_score": .5,
                "gain": .2, "metrics": {"mae": .5}, "folds": [{"fold_id": name} for name in fold_ids]}
    monkeypatch.setattr(referee, "quick_screen_candidate", screen)
    result, transport, _ = run((package, contract, data, output), [
        turn(contract, "screen_candidate"), *stop_and_confirm(contract)])
    assert calls == [expected_folds] and result["screen_attempts"] == 1
    report = transport.contexts[-1]["screened_candidates"][0]["quick_screen"]
    assert [f["fold_id"] for f in report["folds"]] == expected_folds


@pytest.mark.parametrize("recommended,expected,reason", [
    ("stable", "stable", "recommended_within_near_tie_band"),
    ("outside", "stable", "stability_preferred_within_near_tie_band"),
    ("failed", "stable", "stability_preferred_within_near_tie_band"),
    (None, "stable", "stability_preferred_within_near_tie_band"),
])
def test_option_b_near_ties(recommended, expected, reason):
    candidates = []
    for name, score, worst in (("best", .5, 1.0), ("stable", .507, .8), ("outside", .52, .6), ("failed", .501, .6)):
        report = search_report(score)
        report["metrics"]["worst_fold_mae"] = worst
        if name == "failed":
            report["leakage_check"]["passed"] = False
        candidates.append({"bundle_id": name, "evaluation_status": "completed", "search": report})
    selected, audit = select_final_candidate(candidates, config(), recommended_bundle_id=recommended,
                                            near_tie_tolerance_ratio=.015, return_audit=True)
    assert selected["bundle_id"] == expected and audit["reason"] == reason
    assert audit["near_tie_bundle_ids"] == ["best", "stable"]
    assert select_final_candidate(candidates, config())["bundle_id"] == "best"


def test_option_b_zero_and_stable_ties():
    candidates = [{"bundle_id": name, "evaluation_status": "completed", "search": search_report(score)}
                  for name, score in (("first", 0.), ("second", 0.), ("other", .001))]
    chosen, audit = select_final_candidate(candidates, config(), recommended_bundle_id="other",
                                         near_tie_tolerance_ratio=.015, return_audit=True)
    assert chosen is candidates[0] and audit["margin"] == 0.
    chosen = select_final_candidate(candidates, config(), recommended_bundle_id="second", near_tie_tolerance_ratio=.015)
    assert chosen is candidates[1]


def test_option_b_inclusive_boundary_and_bias_tiebreak():
    candidates = [{"bundle_id": name, "evaluation_status": "completed", "search": search_report(score)}
                  for name, score in (("best", .5), ("boundary", .5075))]
    assert select_final_candidate(candidates, config(), recommended_bundle_id="boundary",
                                  near_tie_tolerance_ratio=.015) is candidates[1]
    for candidate, bias in zip(candidates, (.2, .1)):
        candidate["search"]["metrics"].update(worst_fold_mae=.8, max_prediction_bin_abs_bias=bias)
    assert select_final_candidate(candidates, config(), near_tie_tolerance_ratio=.015) is candidates[1]


def test_option_b_higher_is_better_direction():
    recipe = referee.parse_recipe(config("ranking"))
    primary, worst = referee._primary_metric(recipe), referee._worst_metric(recipe)
    candidates = []
    for name, score, stability in (("best", .8, .5), ("stable", .79, .7), ("outside", .78, .75)):
        report = search_report()
        report["metrics"] = {primary: score, worst: stability, "baseline_gain": .2}
        candidates.append({"bundle_id": name, "evaluation_status": "completed", "search": report})
    assert select_final_candidate(candidates, recipe) is candidates[0]
    assert select_final_candidate(candidates, recipe, recommended_bundle_id="outside",
                                  near_tie_tolerance_ratio=.015) is candidates[1]


def test_controller_honors_near_tie_recommendation_and_syncs(inputs):
    first = turn(inputs[1])
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    second = turn(inputs[1], implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})
    evaluator = Evaluator()
    def evaluate(*args, **kwargs):
        report = evaluator(*args, **kwargs)
        if not kwargs["evaluate_confirmation"]:
            return search_report(.507 if len(evaluator.calls) == 1 else .5)
        return report
    result, _, _ = run(inputs, [first, second, *stop_and_confirm(inputs[1], recommended_bundle_id=bundle.bundle_id)],
                       evaluator=evaluate)
    assert result["selected_bundle_id"] == bundle.bundle_id
    assert result["selection_audit"]["reason"] == "recommended_within_near_tie_band"
    directory = inputs[3] / "search_workspace" / "candidates" / bundle.bundle_id
    assert (directory / "candidate_pipeline.py").is_file()
    assert json.loads((directory / "search_report.json").read_text())["stage"] == "search"


def test_request_library_approval_and_dangerous_feedback(inputs):
    contract = inputs[1]
    def request(package):
        return turn(contract, "request_library", package_name=package, import_name=package,
                    reason="Model support", expected_gain="Improved fit")
    result, transport, evaluator = run(inputs, [request("numpy"), request("os"), request("subprocess"),
                                               turn(contract), *stop_and_confirm(contract)],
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
    result, transport, evaluator = run(inputs, [first, patched, *stop_and_confirm(contract)])
    assert result["status"] == "ready_for_holdout"
    assert [c["evaluate_confirmation"] for c in evaluator.calls] == [False, False, True]
    memory = transport.contexts[-1]['previous_candidates'][1]
    assert memory['parent_bundle_id'] == bundle.bundle_id
    assert memory['design_summary']['patches'] == [{"slot": "postprocessor"}]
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
        "reason": "Two-stage residual model", "source_code": TWO_STAGE}), *stop_and_confirm(contract)])
    assert result["status"] == "ready_for_holdout"
    assert len(evaluator.calls) == 2
    assert "second_coef" in evaluator.calls[0]["candidate"].read_text()


def test_enrichment_requires_a_measured_official_search_shortfall(inputs):
    request = turn(inputs[1], "needs_enrichment", missing_signals=["stock"], reason="Missing stock")
    result, transport, evaluator = run(
        inputs, [request, turn(inputs[1]), request], evaluator=Evaluator(search_scores=(2.5,)))
    assert transport.contexts[1]["feedback"][-1]["code"] == "official_search_shortfall_required"
    assert result["status"] == "needs_enrichment" and result["confirmation_attempts"] == 0
    assert result["enrichment"]["missing_signals"] == ["stock"]
    assert len(evaluator.calls) == 1 and not evaluator.calls[0]["evaluate_confirmation"]


def test_enrichment_uses_current_engine_report_when_bundle_id_is_reused(inputs):
    from harness.model_lab.orchestration.controller import _enrichment_exit_denial

    saved = {"bundle_id": "same-bundle", "family_id": "linear"}
    previous = [
        {**saved, "evaluation_status": "engine_changed", "search": search_report(.4)},
        {**saved, "evaluation_status": "completed", "search": search_report(2.5)},
    ]
    context = build_model_design_context(*inputs[:2], candidates=previous)
    assert _enrichment_exit_denial(None, context) is None


def _eligible_rule_at(score, path):
    return {"strongest_baseline": "group_mean", "eligible_rule": "group_mean",
            "primary_metric": "mae", "strongest_baseline_score": score, "primary_score": score,
            "development_sha256": referee._digest(path.read_bytes())}


@pytest.mark.parametrize("action", ["needs_enrichment", "deploy_rule"])
def test_terminal_action_cannot_discard_a_qualified_search_model(inputs, monkeypatch, action):
    contract = inputs[1]
    monkeypatch.setattr(referee, "evaluate_search_rules", lambda recipe, path: _eligible_rule_at(.8, path))
    request = (turn(contract, action, missing_signals=["stock"], reason="Missing stock")
               if action == "needs_enrichment" else turn(contract, action))
    result, transport, _ = run(inputs, [request, turn(contract), request, *stop_and_confirm(contract)])
    code = "eligible_search_rule_available" if action == "needs_enrichment" else "official_search_evidence_required"
    assert transport.contexts[1]["feedback"][-1]["code"] == code
    assert transport.contexts[3]["feedback"][-1]["code"] == "qualified_search_candidate_available"
    assert result["status"] == "ready_for_holdout" and result["confirmation_attempts"] == 1


def test_rule_can_win_after_safe_official_search_with_insufficient_gain(inputs, monkeypatch):
    package, _, development, output = inputs
    contract = build_execution_contract(package, {**config(), "gate": {"min_gain": .1}})
    monkeypatch.setattr(referee, "evaluate_search_rules", lambda recipe, path: _eligible_rule_at(.8, path))

    def evaluate(*args, **kwargs):
        report = search_report(.76)
        report["metrics"]["baseline_gain"] = .04
        return report

    result, _, _ = run((package, contract, development, output),
                       [turn(contract), turn(contract, "deploy_rule")], evaluator=evaluate)
    assert result["status"] == "deploy_rule" and result["confirmation_attempts"] == 0


def test_confirmation_failure_never_promotes_runner_up(inputs):
    contract = inputs[1]
    result, _, evaluator = run(inputs, [turn(contract), turn(contract, implementation_kind="compose",
                                            compose={"estimator_id": "hist_gbdt"}), *stop_and_confirm(contract)],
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
    controller = IterativeDesignController(Transport([first, same_source, *stop_and_confirm(inputs[1])]),
                                           prompts_dir=PROMPTS, evaluator=evaluator)
    result = controller.run(*inputs, resume=True)
    assert result["status"] == "ready_for_holdout" and len(evaluator.calls) == 2
    assert result["candidate_attempts"] == 1
    assert result["failed_attempts"] == 0


@pytest.mark.parametrize("interrupt_at", [0, 1])
def test_interrupted_evaluation_reservations_never_replayed(inputs, interrupt_at):
    evaluator = Evaluator(errors=[None] * interrupt_at + [KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [turn(inputs[1]), *stop_and_confirm(inputs[1])], evaluator)
    controller = IterativeDesignController(Transport([turn(inputs[1]), *stop_and_confirm(inputs[1])]),
                                           prompts_dir=PROMPTS, evaluator=evaluator)
    result = controller.run(*inputs, resume=True)
    assert len(evaluator.calls) == interrupt_at + 1
    assert result["status"] in {"confirmation_interrupted", "no_qualified_candidate"}


def test_static_and_runtime_failures_charge_budget_and_redact_errors(inputs):
    contract = inputs[1]
    bad = turn(contract, implementation_kind="custom", custom={"reason": "test", "source_code": "import os"})
    evaluator = Evaluator(errors=[ValueError("raw_row_secret 987654321 C:/private/secret")])
    result, transport, evaluator = run(inputs, [bad, turn(contract), turn(contract, "stop_and_promote")],
                                       evaluator, budget=DesignBudget(max_turns=3))
    assert result["candidate_attempts"] == 0 and result["turns"] == 3
    assert result["failed_attempts"] == 2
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


def test_context_passes_scope_and_allowlisted_observations_through_design_package():
    from harness.service_ontology.catalog import OntologyObservation, ServiceOntology
    observation = OntologyObservation(
        observation_id="quirk", topic="Tiny edge case after a gap",
        summary="Repeated values", evidence="Grouped exploration found repeated values",
        kind="quirk", related_properties=["rows.x"],
    )
    source = ServiceOntology.model_validate({**ontology().model_dump(), "observations": [observation]})
    package = build_design_package(ontology=source, design_agreement=agreement())
    contract = build_execution_contract(package, config())
    package.ontology["observations"][0]["private_path"] = "C:/private/secret.csv"
    context = build_model_design_context(package, contract)
    assert context["ontology"]["scope"] == source.scope
    assert context["ontology"]["observations"] == [observation.model_dump()]
    assert "private_path" not in json.dumps(context)


def test_context_accepts_legacy_ontology_without_observations(inputs):
    package, contract = inputs[:2]
    assert "observations" not in package.ontology
    context = build_model_design_context(package, contract)
    assert context["ontology"]["scope"] == package.ontology["scope"]
    assert context["ontology"]["observations"] == []


@pytest.mark.parametrize("field", ["observation_id", "topic", "summary", "evidence", "kind", "related_properties", "scope"])
@pytest.mark.parametrize("path", ["C:/private/secret.csv", "/home/private/secret.csv"])
def test_context_injection_guard_blocks_paths_in_observations_and_scope(inputs, field, path):
    from harness.broker.injection_guard import InjectionBlocked
    package, contract = inputs[:2]
    observation = dict(observation_id="note", topic="Minor pattern", summary="Repeated values",
                       evidence="Grouped counts", kind="observed", related_properties=["rows.x"])
    package.ontology["observations"] = [observation]
    if field == "scope":
        package.ontology["scope"] = path
    else:
        observation[field] = [path] if field == "related_properties" else path
    with pytest.raises(InjectionBlocked):
        build_model_design_context(package, contract)


def test_candidate_memory_and_catalog_contract_visibility(inputs):
    first = turn(inputs[1])
    _, transport, _ = run(inputs, [first, *stop_and_confirm(inputs[1])])
    context = transport.contexts[-1]
    memory = context['previous_candidates'][0]
    for key in ('hypothesis', 'target_weakness', 'expected_gain_note', 'implementation_kind'):
        assert memory[key] == first[key]
    assert memory['family_id'] == 'linear_regularized' and memory['parent_bundle_id'] is None
    assert memory['design_summary']['pipeline_spec']['estimator_id'] == 'linear_regularized'
    assert memory['search']['metrics']['mae'] == .5
    assert 'fit_estimator' in context['components']
    assert len(json.dumps(context['components'])) < 1500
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
    error.failure_context = {'phase': 'official_fit', 'fold_id': 'search-fold', 'error': 'raw secret'}
    fields = safe_error_fields(
        error, 'def fit(train_df, target_col, context):\n    raise ValueError("secret")\n', fold_ids={'search-fold'},
    )
    assert fields['phase'] == 'official_fit' and fields['fold_id'] == 'search-fold'
    assert fields['worker_mode'] == 'fit' and fields['error_type'] == fields['candidate_error_type'] == 'ValueError'
    assert fields['traceback'] == fields['candidate_traceback'] and 'line 2' in fields['candidate_traceback']
    assert 'secret' not in json.dumps(fields) and 'private' not in json.dumps(fields)
    error.failure_context.update(phase='raw secret', fold_id='unregistered-fold')
    fields = safe_error_fields(error, fold_ids={'search-fold'})
    assert 'phase' not in fields and 'fold_id' not in fields


def test_structural_message_requires_an_in_range_candidate_frame():
    from harness.model_lab.kitchen import KitchenExecutionError

    error = KitchenExecutionError(candidate_error_type='ValueError', diagnostic_stage='search',
        candidate_error_message='Found array with 0 sample(s)',
        candidate_traceback='  File "candidate_pipeline.py", line 999, in fit')
    fields = safe_error_fields(error, 'def fit(train_df, target_col, context):\n    return {}\n')
    assert 'candidate_error_message' not in fields and 'candidate_traceback' not in fields


@pytest.mark.parametrize(("action", "phase", "stage"), [
    ("screen_candidate", "anchor_fit", "quick_screen"), ("submit_candidate", "official_fit", "search"),
])
def test_candidate_failure_diagnostics_reach_next_turn(inputs, action, phase, stage):
    from harness.model_lab.kitchen import KitchenExecutionError

    source = 'def fit(train_df, target_col, context):\n    raise ValueError()\n\ndef predict(eval_df, model_state, context):\n    return []\n'

    def fail(*args, **kwargs):
        with referee._timed_phase(phase, "fold-1"):
            raise KitchenExecutionError(
                "raw_row_secret C:/private/file", candidate_error_type="ValueError", worker_mode="fit",
                candidate_traceback='  File "candidate_pipeline.py", line 2, in fit\n    raw_row_secret',
                candidate_error_message='Found array with 0 sample(s) /private/rows.csv', diagnostic_stage=stage,
            )

    request = turn(inputs[1], action, implementation_kind="custom", custom={"reason": "test", "source_code": source})
    _, transport, _ = run(inputs, [request, *stop_and_confirm(inputs[1])], evaluator=fail, screener=fail)
    feedback = transport.contexts[1]["feedback"][-1]
    assert feedback["action"] == action and feedback["code"] == "candidate_execution_failed"
    assert feedback["phase"] == phase and feedback["fold_id"] == "fold-1"
    assert feedback["worker_mode"] == "fit" and feedback["candidate_error_type"] == "ValueError"
    assert 'line 2, in fit' in feedback["candidate_traceback"]
    assert feedback["candidate_error_message"] == 'Found array with 0 sample(s)'
    assert feedback["candidate_traceback"].endswith('ValueError: Found array with 0 sample(s)')
    assert "raw_row_secret" not in json.dumps(feedback) and "private" not in json.dumps(feedback)


def test_designer_can_edit_failed_code_without_a_separate_inspection(inputs):
    from harness.model_lab.kitchen import KitchenExecutionError

    source = """def fit(train_df, target_col, context):
    values = train_df['feature']
    return values.mean()

def predict(eval_df, model_state, context):
    return [model_state] * len(eval_df)
"""
    failure = KitchenExecutionError(
        "raw_row_secret C:/private/file", candidate_error_type="KeyError", worker_mode="fit",
        diagnostic_stage="search", candidate_traceback='  File "candidate_pipeline.py", line 2, in fit',
    )
    evaluator = Evaluator(errors=[failure])

    class Designer(Transport):
        def send(self, request):
            view = json.loads(request.messages[1][1])
            self.contexts.append(view)
            if len(self.contexts) == 1:
                assert not request.is_recovery
                reply = turn(inputs[1], source_code=source)
            elif len(self.contexts) == 2:
                assert request.is_recovery
                repair = view["repair"]
                assert repair["stage"] == "search" and repair["error_type"] == "KeyError"
                assert "visible columns" in repair["hint"]
                assert "values = train_df" in repair["redacted_code"] and "'feature'" not in repair["redacted_code"]
                assert "private" not in json.dumps(repair) and "raw_row_secret" not in json.dumps(view)
                reply = turn(inputs[1], experiment={"parent_bundle_id": repair["bundle_id"],
                                                    "edits": [["train_df['feature']", "train_df['x']"]]})
            else:
                assert not request.is_recovery and "repair" not in view
                assert len(self.contexts) == 3
                reply = turn(inputs[1], "stop_and_promote")
            return TransportResult("completed", json.dumps(reply))

    designer = Designer([])
    controller = IterativeDesignController(designer, prompts_dir=PROMPTS, evaluator=evaluator,
                                           budget=DesignBudget(max_turns=3, research_mode="legacy"))
    result = controller.run(*inputs)
    assert result["status"] == "ready_for_holdout"
    assert result["failed_attempts"] == 1 and result["candidate_attempts"] == 1
    assert [item["evaluate_confirmation"] for item in evaluator.calls] == [False, False, True]
    assert "train_df['x']" in evaluator.calls[1]["candidate"].read_text(encoding="utf-8")


@pytest.mark.parametrize("reason", ["kitchen_timeout", "kitchen_timeout_or_resource_limit"])
def test_safety_probe_timeout_stays_ineligible_and_reports_safe_repair(inputs, reason):
    from harness.model_lab.runtime.common import SANDBOX_ERROR_MESSAGES

    diagnostic = ({"error": SANDBOX_ERROR_MESSAGES[reason]} if reason == "kitchen_timeout"
                  else {"reason_code": reason, "error": "private_error"})
    report = search_report()
    report["leakage_check"].update(passed=False, checks=[{
        "passed": False, "check": "batch_and_other_row_mutation", "fold_id": "fold-1",
        "failure_context": {"phase": "batch_mutation", "fold_id": "fold-1", **diagnostic,
                            "worker_mode": "private_worker", "traceback": "private_trace"},
    }])
    projected = project_search_feedback(report, config())
    assert not projected["search_qualified"]
    assert project_search_feedback(projected, config()) == projected
    result, transport, _ = run(inputs, [turn(inputs[1]), *stop_and_confirm(inputs[1])],
                               evaluator=lambda *a, **kw: report)
    context = transport.contexts[1]
    feedback = context["feedback"][-1]
    assert feedback["code"] == "search_safety_check_failed" and feedback["reason_code"] == reason
    assert feedback["phase"] == "batch_mutation" and feedback["fold_id"] == "fold-1"
    assert "inconclusive" in context["repair"]["hint"] and "private_" not in json.dumps(context)
    assert result["confirmation_attempts"] == 0


def test_unexpected_evaluation_failure_and_duplicate_request_prompt_a_new_approach(inputs):
    class PrivateCategoryError(Exception):
        pass

    first = turn(inputs[1])
    different = turn(inputs[1], experiment={"estimator_id": "hist_gbdt"})
    result, transport, evaluator = run(
        inputs, [first, first, different, *stop_and_confirm(inputs[1])],
        Evaluator(errors=[PrivateCategoryError("raw_row_secret 987654321")]),
    )
    assert result["status"] == "ready_for_holdout" and result["failed_attempts"] == 1
    assert "PrivateCategoryError" not in json.dumps(transport.contexts)
    assert "raw_row_secret" not in json.dumps(transport.contexts)
    assert transport.contexts[1]["repair"]["stage"] == "search"
    assert "different estimator" in transport.contexts[2]["repair"]["hint"]
    assert len(evaluator.calls) == 3


@pytest.mark.parametrize("cancelled", [False, True])
def test_integrity_failure_never_requests_designer_repair(inputs, cancelled):
    from harness._artifact_io import ArtifactIntegrityError
    class HostStop(RuntimeError):
        host_stop = True
    failure = HostStop("cancelled") if cancelled else ArtifactIntegrityError("private path")
    result, transport, evaluator = run(inputs, [turn(inputs[1])], Evaluator(errors=[failure]))
    assert result["status"] == "failed" and len(transport.contexts) == len(evaluator.calls) == 1
    assert "private path" not in json.dumps(DesignJournal(inputs[3]).restore())


def test_workspace_repair_includes_only_redacted_valid_source(inputs, monkeypatch):
    from harness.model_lab.orchestration.context import repair_excerpt
    from harness.model_lab.orchestration.workspace import SearchWorkspace
    assert not repair_excerpt("name = 'raw_row_secret", 1)

    def tool(self, code, timeout_seconds):
        return dict(aggregate_only=True, exit_code=1, reason_code="TypeError", line=2,
                    hint="Check operand types.", stdout="", stderr="")
    monkeypatch.setattr(SearchWorkspace, "run_python", tool)
    request = turn(inputs[1], "explore_workspace", workspace={
        "operation": "run_python", "code": "value = 'raw_row_secret'\nprint(value + 987654321)"})
    result, transport, _ = run(inputs, [request, turn(inputs[1]), *stop_and_confirm(inputs[1])])
    view = transport.contexts[1]
    assert view["repair"]["stage"] == "workspace"
    assert "print(value" in view["workspace_results"][-1]["result"]["redacted_code"]
    assert "raw_row_secret" not in json.dumps(view) and "987654321" not in json.dumps(view)
    assert result["status"] == "ready_for_holdout"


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
    result, _, _ = run(inputs, [request, *stop_and_confirm(inputs[1])],
                       budget=DesignBudget(allow_library_install=True), library_installer=installer)
    assert installs == ["imbalanced-learn"] and result["extra_allowed_modules"] == ["imblearn"]


def test_library_request_checks_the_worker_again_after_host_install(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller as module

    probes, installs = [], []

    def worker_inventory(modules):
        probes.append(modules)
        return ()

    monkeypatch.setattr(module.sandbox, "installed_runtime_modules", worker_inventory)
    request = CandidateDesignTurn.model_validate(turn(
        inputs[1], "request_library", package_name="optuna", import_name="optuna",
        reason="Tune model", expected_gain="Lower error",
    ))
    controller = IterativeDesignController(Transport([]), prompts_dir=PROMPTS,
        library_installer=lambda package, **kwargs: installs.append(package))
    state = {"extra_allowed_modules": []}
    with pytest.raises(ValueError, match="installed_package_missing_requested_import"):
        controller._request_library(request, state, 10)
    assert probes == [("optuna",), ("optuna",)] and installs == ["optuna"]
    assert state["extra_allowed_modules"] == []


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
    run(inputs, stop_and_confirm(inputs[1]))
    inputs[2].write_text("changed")
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS,
                                  budget=DesignBudget(max_turns=100)).run(*inputs, resume=True)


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
    action = schema["properties"]["action"]
    for branch in CandidateDesignTurn.model_json_schema()["oneOf"]:
        name = branch["properties"]["action"]["const"]
        signature = next(line for line in action["description"].splitlines() if line.startswith(f"{name}("))
        assert all(field in signature for field in branch["required"] if field != "action")
        assert all(field not in signature for field, rule in branch["properties"].items()
                   if rule.get("type") == "null" and name not in {"submit_candidate", "screen_candidate"})
    wire = turn(inputs[1], implementation_kind="compose", compose={
        "estimator_id": "linear_regularized", "params": '{"alpha": 0.5}',
        "param_grid": ['{"alpha": 0.5}', '{"alpha": 1.0}'],
    })
    decoded = CandidateDesignTurn.model_validate(decode_candidate_turn(wire))
    assert decoded.compose.params == {"alpha": .5}
    assert decoded.compose.param_grid == [{"alpha": .5}, {"alpha": 1.}]
    result, _, _ = run(inputs, [wire, *stop_and_confirm(inputs[1])])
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
        import_name="torch", reason="Need model", expected_gain="Better fit"), *stop_and_confirm(inputs[1])],
        budget=DesignBudget(allow_library_install=allow), library_installer=denied)
    assert result["extra_allowed_modules"] == []
    # Pydantic wraps request validation errors; no untrusted message is exposed.
    assert transport.contexts[1]["feedback"][-1]["code"] in {reason, "invalid_request_or_execution_failed"}


def test_turn_candidate_and_inspect_budgets(inputs):
    contract = inputs[1]
    replies = [turn(contract, "inspect_component", component_ids=["make_standard_estimator"]),
               turn(contract, "inspect_component", component_ids=["make_standard_estimator"]), turn(contract)]
    result, transport, evaluator = run(inputs, replies, budget=DesignBudget(max_turns=2, max_inspect_turns=1))
    assert result["turns"] == 2 and len(transport.contexts) == 2 and not evaluator.calls
    state = DesignJournal(inputs[3]).restore()
    assert state["inspect_turns"] == 1 and state["feedback"][-1]["code"] == "action_budget_exhausted"


def test_candidate_budget_excludes_static_failure(inputs):
    bad = turn(inputs[1], implementation_kind="custom", custom={"reason": "test", "source_code": "import os"})
    result, transport, evaluator = run(inputs, [bad, turn(inputs[1])], budget=DesignBudget(max_candidates=1))
    assert result["candidate_attempts"] == 1 and len(transport.contexts) == 2
    assert result["failed_attempts"] == 1 and len(evaluator.calls) == 2


def screen_report():
    return {"stage": "quick_screen", "primary_metric": "mae", "primary_score": .3,
            "strongest_baseline": "group_mean", "baseline_score": .8, "gain": .625,
            "elapsed_seconds": .01, "metrics": {"mae": .3, "rmse": .4, "raw_category": 7,
                                                "brier": float("nan")},
            "error_diagnostics": {"mean_residual": -.1, "raw_rows": ["row_secret"],
                                  "target_quantile_bias": [{"interval": "upper_quartile", "count": 10, "mae": .5}]},
            "prediction_errors": [987654321], "_blend_inputs": {"targets": [987654321]},
            "confirmation": {"metrics": {"mae": 987654321}}, "holdout": {"mae": 987654321},
            "search_qualified": True, "leakage_check": {"passed": True}, "reproducibility": {"passed": True}}


def test_screen_safe_feedback_separate_budget_and_no_promotion(inputs):
    calls = []
    def screener(*args, **kwargs):
        calls.append((args, kwargs))
        return screen_report()
    first = turn(inputs[1], "screen_candidate")
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    result, transport, evaluator = run(inputs, [first, *stop_and_confirm(inputs[1],
        recommended_bundle_id=bundle.bundle_id)], screener=screener, budget=DesignBudget(max_turns=3))
    assert result["screen_attempts"] == 1 and result["candidate_attempts"] == result["failed_attempts"] == 0
    assert result["confirmation_attempts"] == 0 and not evaluator.calls
    assert result["selected_bundle_id"] is None
    assert len(calls) == 1
    assert calls[0][1]["include_prediction_errors"] is calls[0][1]["include_blend_inputs"] is False
    assert calls[0][0][0].parent.parent.name == "screen_bundles"
    state = DesignJournal(inputs[3]).restore()
    assert state["candidates"] == [] and "llm_recommended_bundle_id" not in state
    assert state["feedback"][-1]["code"] == "qualified_full_search_required"
    projected = transport.contexts[-1]["screened_candidates"][0]["quick_screen"]
    assert projected["metrics"] == {"mae": .3, "rmse": .4}
    assert projected["error_diagnostics"]["mean_residual"] == -.1
    assert projected["strongest_baseline"] == "group_mean"
    assert transport.contexts[-1]["remaining_budget"]["screen_attempts"] is None
    encoded = json.dumps([transport.contexts, state["screened_candidates"]], allow_nan=False)
    for forbidden in ("prediction_errors", "_blend_inputs", "987654321", "row_secret", "raw_category", '"confirmation"', '"holdout"'):
        assert forbidden not in encoded


@pytest.mark.parametrize("stage", ["search", "confirmation", "holdout", None])
def test_screen_projection_rejects_other_stages(stage):
    from harness.model_lab.orchestration.context import project_quick_screen_feedback
    with pytest.raises(ValueError, match="Only Search quick_screen"):
        project_quick_screen_feedback({**screen_report(), "stage": stage}, config())


def test_screen_projection_idempotent_and_strips_unregistered_labels():
    from harness.model_lab.orchestration.context import project_quick_screen_feedback
    report = screen_report()
    report.update(primary_metric="C:/private/file", strongest_baseline="raw_category",
                  primary_score=float("inf"), elapsed_seconds="sk-proj-abcdefghijklmnop")
    report["error_diagnostics"]["by_fold"] = {"confirmation-1": {"mae": 123456789}}
    safe = project_quick_screen_feedback(report, config())
    assert safe["primary_metric"] == "mae" and safe["strongest_baseline"] is None
    assert safe["primary_score"] is safe["elapsed_seconds"] is None
    assert project_quick_screen_feedback(safe, config()) == safe
    assert "123456789" not in json.dumps(safe)


def test_failed_screen_charges_failure_budget_only(inputs):
    def screener(*args, **kwargs):
        raise ValueError("raw_category C:/private/file 987654321")
    result, _, evaluator = run(inputs, [turn(inputs[1], "screen_candidate")],
                               screener=screener, budget=DesignBudget(max_failed_attempts=1))
    assert result["failed_attempts"] == 1 and result["candidate_attempts"] == result["screen_attempts"] == 0
    assert not evaluator.calls
    state = DesignJournal(inputs[3]).restore()
    assert state["screened_candidates"][0]["evaluation_status"] == "failed"
    assert "987654321" not in json.dumps(state)


def test_screen_duplicate_and_cap_do_not_block_full_search(inputs):
    calls = []
    def screener(*args, **kwargs):
        calls.append(args)
        return screen_report()
    first = turn(inputs[1], "screen_candidate")
    result, transport, evaluator = run(inputs, [first, first, turn(inputs[1]), *stop_and_confirm(inputs[1])],
                                       screener=screener, budget=DesignBudget(max_screen_attempts=1))
    assert len(calls) == 1 and len(evaluator.calls) == 2
    assert result["screen_attempts"] == result["candidate_attempts"] == 1
    assert result["failed_attempts"] == 0
    assert transport.contexts[2]["feedback"][-1]["code"] == "action_budget_exhausted"


@pytest.mark.parametrize("action", ["submit_candidate", "screen_candidate"])
def test_inspect_candidate_returns_full_source_from_saved_bundle(inputs, action):
    source = TWO_STAGE + "\n# harmless padding\n" * 1100
    first = turn(inputs[1], action, implementation_kind="custom",
                 custom={"reason": "Two stages", "source_code": source})
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    result, transport, _ = run(inputs, [first,
        turn(inputs[1], "inspect_candidate", bundle_ids=[bundle.bundle_id]), *stop_and_confirm(inputs[1])],
        screener=lambda *args, **kwargs: screen_report())
    inspected = transport.contexts[2]["inspected_candidates"][0]
    assert inspected["source_code"] == bundle.source_code and len(inspected["source_code"]) > 16384
    assert inspected["hypothesis"] == first["hypothesis"] and inspected["implementation_kind"] == "custom"
    state = DesignJournal(inputs[3]).restore()
    assert state["inspect_turns"] == 1 and result["failed_attempts"] == 0


def test_researcher_keeps_evidence_and_source_across_lookups(inputs, monkeypatch):
    from harness.service_ontology import search_eda

    contract = inputs[1]
    catalog = ontology()
    entry = dict(topic="Demand", summary="Peak load varies", evidence="Search aggregates",
                 kind="observed", related_properties=["x"])
    data = catalog.model_dump(mode="json")
    data["observations"] = [dict(entry, observation_id="obs-1"),
                            dict(entry, observation_id="obs-2", evidence="Unread evidence")]
    published = type(catalog).model_validate(data)
    monkeypatch.setattr(search_eda, "load_search_eda", lambda *args, **kwargs: published)
    first = turn(contract, implementation_kind="custom", custom={"reason": "Two stages", "source_code": TWO_STAGE})
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    read = turn(contract, "explore_workspace", workspace={
        "operation": "read_file", "path": "observations.jsonl", "start_line": 1, "end_line": 1})
    inspect = turn(contract, "inspect_candidate", bundle_ids=[bundle.bundle_id])
    result, transport, _ = run(inputs, [first, read, inspect, read, inspect, *stop_and_confirm(contract)])
    views = transport.contexts
    assert "research_memory" not in views[2]
    assert views[2]["workspace_results"][-1]["result"]["truncated"]  # Another line follows.
    assert views[3]["research_memory"] == {"observation": {
        "line": 1, "kind": "observed", "summary": "Peak load varies", "evidence": "Search aggregates"}}
    assert views[3]["inspected_candidates"][0]["source_code"] == bundle.source_code
    assert views[4]["research_memory"] == {"candidate": {
        "bundle_id": bundle.bundle_id, "source_code": bundle.source_code}}
    assert views[4]["inspected_candidates"] == [] and str(views[4]).count("Search aggregates") == 1
    assert "Unread evidence" not in str(views[2:]) and "raw_row_secret" not in str(views)
    assert views[5]["research_memory"] == views[3]["research_memory"]
    assert result["explore_turns"] == DesignJournal(inputs[3]).restore()["inspect_turns"] == 2
    assert result["failed_attempts"] == 0


def test_screen_recalls_editable_leader_and_batch_changes_only_requested_code(inputs):
    contract = inputs[1]
    first = turn(contract, source_code=TWO_STAGE, family_id="two-stage")
    leader = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    batch = turn(contract, "screen_candidate", experiment=json.dumps({
        "shared": {"parent_bundle_id": leader.bundle_id},
        "experiments": [
            {"edits": [["does_not_exist", "bad"]]},
            {"edits": [["y - first.predict(X)", "y - 0.5 * first.predict(X)"]]},
            {"edits": [["y - first.predict(X)", "y - 0.8 * first.predict(X)"]]},
        ],
    }))
    inspect = turn(contract, "inspect_candidate", bundle_ids=[leader.bundle_id])
    result, transport, _ = run(inputs, [first, inspect, batch, *stop_and_confirm(contract)],
                               screener=lambda *args, **kwargs: screen_report())
    assert result["status"] == "ready_for_holdout" and result["screen_attempts"] == 2
    last = transport.contexts[3]
    assert last["research_memory"] == {"candidate": {"bundle_id": leader.bundle_id,
                                                       "source_code": TWO_STAGE.rstrip()}}
    assert not last["inspected_candidates"] and "_checked_context" not in str(last)
    assert [i["code"] for i in last["feedback"]] == [
        "candidate_source_available", "edit_must_match_original_source_exactly_once", "screen_feedback_available"]
    assert [row["status"] for row in last["last_batch"]["results"]] == ["rejected", "completed", "completed"]
    state = DesignJournal(inputs[3]).restore()
    assert state["inspect_turns"] == 1 and len(state["screened_candidates"]) == 2
    for row, factor in zip(state["screened_candidates"], (0.5, 0.8)):
        assert row["parent_bundle_id"] == leader.bundle_id
        assert row["source_code"] == leader.source_code.replace("y - first.predict(X)", f"y - {factor} * first.predict(X)")


def test_screen_preserves_reviewed_leader_across_other_inspections_until_replaced(inputs):
    contract = inputs[1]
    first = turn(contract, source_code=TWO_STAGE)
    leader = assemble_candidate(CandidateDesignTurn.model_validate(first), contract)
    other = turn(contract, "screen_candidate")
    screen = assemble_candidate(CandidateDesignTurn.model_validate(other), contract)
    result, transport, _ = run(inputs, [
        first, other, turn(contract, "inspect_candidate", bundle_ids=[leader.bundle_id]),
        turn(contract, "inspect_candidate", bundle_ids=[screen.bundle_id]),
        turn(contract, "screen_candidate", experiment={"estimator_id": "hist_gbdt"}),
        turn(contract), turn(contract, "screen_candidate", experiment={"estimator_id": "catboost"}),
        *stop_and_confirm(contract),
    ], screener=lambda *args, **kwargs: screen_report(), evaluator=Evaluator(search_scores=[.6, .4]))
    assert result["failed_attempts"] == 0
    assert "research_memory" not in transport.contexts[2]  # No inspection yet.
    assert transport.contexts[4]["inspected_candidates"][0]["bundle_id"] == screen.bundle_id
    assert transport.contexts[5]["research_memory"]["candidate"]["bundle_id"] == leader.bundle_id
    assert "research_memory" not in transport.contexts[7]  # The new leader hasn't been inspected.


def test_unknown_inspect_id_fails_safely_and_charges_shared_inspection_budget(inputs):
    result, transport, _ = run(inputs, [turn(inputs[1], "inspect_candidate", bundle_ids=["unknown"]),
        turn(inputs[1], "inspect_component", component_ids=["make_standard_estimator"]),
        turn(inputs[1], "stop_and_promote")], budget=DesignBudget(max_inspect_turns=1, max_turns=3))
    assert result["candidate_attempts"] == 0 and result["failed_attempts"] == 1
    assert transport.contexts[1]["feedback"][-1]["code"] == "unknown_candidate_bundle"
    assert transport.contexts[-1]["feedback"][-1]["code"] == "action_budget_exhausted"
    assert transport.contexts[-1]["inspected_candidates"] == []


def test_screen_bundle_can_be_full_search_patch_parent(inputs):
    first = turn(inputs[1], "screen_candidate")
    parent = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    patched = turn(inputs[1], implementation_kind="patch", patch={"parent_bundle_id": parent.bundle_id,
        "parent_source_sha256": parent.source_sha256, "patches": [{"slot": "postprocessor",
        "source_code": "def postprocessor(prediction, postprocess_state, context):\n    return prediction + 0.1\n"}]})
    result, transport, evaluator = run(inputs, [first, patched, *stop_and_confirm(inputs[1])],
                                       screener=lambda *args, **kwargs: screen_report())
    assert result["status"] == "ready_for_holdout" and len(evaluator.calls) == 2
    assert transport.contexts[-1]["previous_candidates"][0]["parent_bundle_id"] == parent.bundle_id


@pytest.mark.parametrize("bad", [None, {"action": "submit_candidate"}, {"action": ["untrusted"]}])
def test_invalid_actions_bounded_by_failure_budget(inputs, bad):
    result, transport, evaluator = run(inputs, [bad] * 5,
        budget=DesignBudget(max_failed_attempts=2, max_turns=10, max_candidates=1))
    assert result["failed_attempts"] == 2 and result["candidate_attempts"] == 0
    assert len(transport.contexts) == 2 and not evaluator.calls


def test_invalid_json_charges_failure_budget(inputs):
    class InvalidTransport(Transport):
        def send(self, context):
            return TransportResult("completed", "{invalid json")
    result = IterativeDesignController(InvalidTransport([]), prompts_dir=PROMPTS,
        budget=DesignBudget(max_failed_attempts=1)).run(*inputs)
    assert result["failed_attempts"] == 1 and result["candidate_attempts"] == 0
    assert DesignJournal(inputs[3]).restore()["feedback"][-1]["code"] == "invalid_json_encoding"


def test_transient_transport_retry_has_separate_limit_and_safe_feedback(inputs):
    sleeps = []
    responses = [
        TransportResult(status, output="provider_secret", provider_request_id="private_request")
        for status in ("rate_limited", "unavailable", "rate_limited", "unavailable")
    ]
    result, transport, evaluator = run(
        inputs, responses, budget=DesignBudget(max_failed_attempts=1, max_consecutive_failures=1),
        sleep=sleeps.append,
    )
    assert sleeps == [15, 30, 60]
    assert result["status"] == "transport_failed"
    assert result["stop_reason"] == "transport_retry_exhausted"
    assert result["transport_status"] == "unavailable"
    assert result["transport_failures"] == 4
    assert result["failed_attempts"] == result["consecutive_failures"] == 0
    assert not evaluator.calls
    state = DesignJournal(inputs[3]).restore()
    assert [item["transport_status"] for item in state["feedback"]] == [item.status for item in responses]
    assert [item["code"] for item in state["feedback"]] == [f"transport_{item.status}" for item in responses]
    assert [context["feedback"][-1]["transport_status"] for context in transport.contexts[1:]] == [
        item.status for item in responses[:-1]
    ]
    assert "provider_secret" not in json.dumps(state)
    assert "private_request" not in json.dumps(transport.contexts)


@pytest.mark.parametrize('development', [True, False])
@pytest.mark.parametrize('limited', [True, False])
def test_known_transient_exhaustion_reuses_only_passed_full_search(inputs, development, limited):
    budget = DesignBudget(search_only=development, max_turns=2 if limited else None)
    first = TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=100, output_tokens=7)
    errors = [TransportResult("unavailable", input_tokens=17, output_tokens=1)] * (1 if limited else 4)
    transport = Transport([first, *errors])
    transport.live = True
    waits = []
    transport.wait_before_retry = waits.append
    evaluator = Evaluator()
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, budget=budget, evaluator=evaluator)
    result = controller.run(*inputs)
    assert result["status"] == ("search_only" if development else "ready_for_holdout")
    assert result["transport_status"] == "unavailable" and result["transport_failures"] == len(errors)
    assert result["stop_reason"] == ("turns" if limited else "transport_retry_exhausted")
    assert result["tokens_used"] == 107 + 18 * len(errors)
    assert result["research"]["comparison_skipped"] == "transport_exhausted"
    assert result["selection_audit"]["selected_bundle_id"] == result["selected_bundle_id"]
    assert result["selected_bundle_id"] and controller.run(*inputs, resume=True) == result
    assert waits == ([] if limited else [15, 30, 60])
    assert [call["evaluate_confirmation"] for call in evaluator.calls] == ([False] if development else [False, True])


@pytest.mark.parametrize('status,usage', [('timeout', None), ('unavailable', None), ('refusal', 1), ('quota_exceeded', 0)])
def test_unresolved_usage_and_permanent_failures_cannot_release_a_candidate(inputs, status, usage):
    transport = Transport([
        TransportResult("completed", json.dumps(turn(inputs[1])), input_tokens=50, output_tokens=30),
        TransportResult(status, input_tokens=usage, output_tokens=usage),
    ])
    transport.live = True
    evaluator = Evaluator()
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=evaluator,
                                       sleep=lambda _: pytest.fail("unexpected retry")).run(*inputs)
    assert result["status"] == "transport_failed" and not result["selected_bundle_id"]
    assert result["stop_reason"] == ("transport_usage_unknown" if usage is None else "transport_failed")
    assert result["confirmation_attempts"] == 0 and len(evaluator.calls) == 1


def test_transport_exhaustion_does_not_override_a_guard_or_promote_a_screen(inputs):
    class Unsafe(Evaluator):
        def __call__(self, *args, **kwargs):
            return {**super().__call__(*args, **kwargs), "leakage_check": {"passed": False}}

    result, _, evaluator = run(
        inputs, [turn(inputs[1]), turn(inputs[1], "screen_candidate"), TransportResult("timeout")],
        evaluator=Unsafe(), screener=lambda *a, **k: screen_report(), budget=DesignBudget(max_turns=3),
    )
    assert result["status"] == "transport_failed" and result["confirmation_attempts"] == 0
    assert result["screen_attempts"] == 1 and len(evaluator.calls) == 1


def test_cancellation_during_retry_never_starts_confirmation(inputs):
    from concurrent.futures import CancelledError

    def cancel(_):
        raise CancelledError()

    transport = Transport([turn(inputs[1]), TransportResult("rate_limited")])
    transport.wait_before_retry = cancel
    evaluator = Evaluator()
    result = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=evaluator).run(*inputs)
    assert result["status"] == "failed" and result["confirmation_attempts"] == 0
    assert result["selected_bundle_id"] is None and len(evaluator.calls) == 1


def test_transport_retry_sleep_is_clamped_to_runtime_budget(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller

    now = [0.]
    waits = []
    monkeypatch.setattr(controller.time, "monotonic", lambda: now[0])

    def wait(seconds):
        waits.append(seconds)
        now[0] += seconds

    result, transport, evaluator = run(
        inputs, [TransportResult("rate_limited")], budget=DesignBudget(max_runtime_seconds=5),
        sleep=wait,
    )
    assert waits == [5]
    assert len(transport.contexts) == 1 and not evaluator.calls
    assert result["status"] == "runtime_exhausted"
    assert result["stop_reason"] == "runtime_seconds"
    assert result["transport_status"] == "rate_limited"


@pytest.mark.parametrize(("reply", "code"), [
    ({"action": "inspect_component", "component_ids": "private_value"}, "invalid_response_shape"),
    ({"action": "inspect_component", "reason": "private_value"},
     "invalid_action_payload_fields_set_unused_to_null"),
    ({"action": "inspect_candidate", "component_ids": ["private_value"]},
     "invalid_action_payload_fields_set_unused_to_null"),
    ({"action": "explore_workspace", "workspace": {"operation": "run_python", "path": "private_value"}},
     "invalid_response_shape"),
    ({"action": "request_library", "package_name": "private_value"},
     "invalid_action_payload_fields_set_unused_to_null"),
    ({"action": "submit_candidate", "reason": "private_value"},
     "invalid_action_payload_fields_set_unused_to_null"),
    ({"action": "deploy_rule", "execution_contract_id": "private_value"}, "execution_contract_id_mismatch"),
])
def test_design_structural_retry_uses_host_reason_without_provider_values(inputs, reply, code):
    result, transport, _ = run(inputs, [reply, TransportResult("refusal")])
    feedback = transport.contexts[1]["feedback"][-1]
    assert feedback["code"] == code
    assert feedback["message"]
    if code != "execution_contract_id_mismatch":
        expected = {
            "inspect_component": ["component_ids"],
            "inspect_candidate": ["bundle_ids"],
            "explore_workspace": ["workspace", "run_python(code)"],
            "request_library": ["package_name", "import_name", "expected_gain", "reason"],
            "submit_candidate": ["source_code", "OR", "experiment", "optional"],
        }
        assert all(field in feedback["message"] for field in [*expected[reply["action"]], "null"])
    assert "private_value" not in json.dumps(feedback)
    assert result["transport_status"] == "refusal"
    assert result["failed_attempts"] == result["consecutive_failures"] == 1


def test_expanded_budget_resumes_stopped_search(inputs):
    original = DesignBudget(max_turns=1, max_candidates=1, max_failed_attempts=1, max_screen_attempts=1,
                            max_inspect_turns=1, max_library_requests=1, max_runtime_seconds=60)
    run(inputs, [{"action": "submit_candidate"}], budget=original)
    expanded = original.model_copy(update={key: getattr(original, key) + 1 for key in (
        "max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts", "max_inspect_turns",
        "max_library_requests", "max_runtime_seconds")})
    evaluator = Evaluator()
    result = IterativeDesignController(Transport([turn(inputs[1])]), prompts_dir=PROMPTS,
        evaluator=evaluator, budget=expanded).run(*inputs, resume=True)
    assert result["status"] == "ready_for_holdout" and result["candidate_attempts"] == 1
    assert DesignJournal(inputs[3]).restore()["budget"] == expanded.model_dump(mode="json")


@pytest.mark.parametrize("change", ["max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts",
                                    "max_inspect_turns", "max_library_requests", "max_runtime_seconds",
                                    "allow_library_install", "approved_installable_packages"])
def test_resume_rejects_budget_shrink_or_changed_install_policy(inputs, change):
    budget = DesignBudget(max_turns=40, max_candidates=20, max_failed_attempts=30, max_screen_attempts=30,
                          max_inspect_turns=20, max_library_requests=10, max_runtime_seconds=14400)
    run(inputs, stop_and_confirm(inputs[1]), budget=budget)
    value = (False if change == "allow_library_install" else ("torch",) if change == "approved_installable_packages"
             else getattr(budget, change) - 1)
    updated = budget.model_copy(update={change: value})
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS, budget=updated).run(*inputs, resume=True)


def test_expanded_resume_still_rejects_changed_contract(inputs):
    run(inputs, stop_and_confirm(inputs[1]))
    contract = build_execution_contract(inputs[0], {**config(), "seed": inputs[1].seed + 1})
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS, budget=DesignBudget(max_turns=100)).run(
            inputs[0], contract, inputs[2], inputs[3], resume=True)


@pytest.mark.parametrize("rebuild_contract", [False, True])
def test_expanded_resume_rejects_changed_package(inputs, rebuild_contract):
    run(inputs, stop_and_confirm(inputs[1]))
    changed_ontology = ontology().model_copy(update={"service_name": "Changed service"})
    package = build_design_package(ontology=changed_ontology, design_agreement=agreement())
    contract = build_execution_contract(package, config()) if rebuild_contract else inputs[1]
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS, budget=DesignBudget(max_turns=100)).run(
            package, contract, inputs[2], inputs[3], resume=True)


def test_recommendation_is_audit_only_and_parent_history_does_not_veto(inputs):
    first = turn(inputs[1])
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    second = turn(inputs[1], implementation_kind="compose", compose={"estimator_id": "hist_gbdt"})
    result, _, _ = run(inputs, [first, second, *stop_and_confirm(inputs[1], recommended_bundle_id=bundle.bundle_id)])
    assert result["selected_bundle_id"] != bundle.bundle_id
    assert DesignJournal(inputs[3]).restore()["llm_recommended_bundle_id"] == bundle.bundle_id
    candidates = [{"evaluation_status": "completed", "preserves_secondary_gates": False, "search": search_report()}]
    assert select_final_candidate(candidates, config()) is candidates[0]


@pytest.mark.parametrize("failed_gate", ["leakage_check", "reproducibility"])
def test_selection_still_requires_every_security_gate(failed_gate):
    report = search_report()
    report[failed_gate]["passed"] = False
    assert select_final_candidate([{"evaluation_status": "completed", "search": report}], config()) is None


def test_cli_design_budget_defaults_and_explicit_options():
    from harness.cli import create_parser
    parser = create_parser()
    arguments = ["model-lab", "design-run", "--model", "test", "--design-package", "package.json",
                 "--contract", "contract.json", "--development", "development.csv", "--output-dir", "run"]
    parsed = parser.parse_args(arguments)
    for key in ("max_turns", "max_candidates", "max_failed_attempts", "max_screen_attempts", "max_runtime_seconds"):
        assert getattr(parsed, key) == getattr(DesignBudget(), key)
    parsed = parser.parse_args(arguments + ["--max-turns", "60", "--max-candidates", "25",
        "--max-failed-attempts", "40", "--max-screen-attempts", "35", "--max-runtime-seconds", "20000"])
    assert (parsed.max_turns, parsed.max_candidates, parsed.max_failed_attempts,
            parsed.max_screen_attempts, parsed.max_runtime_seconds) == (60, 25, 40, 35, 20000.)


@pytest.mark.parametrize(("screen_fold_ids", "expected_folds"), [
    (None, ["fold-1", "fold-2", "fold-3"]),
    (["fold-2"], ["fold-2"]),
])
def test_default_screener_only_fits_search_folds(inputs, monkeypatch, screen_fold_ids, expected_folds):
    import numpy as np
    import pandas as pd
    from harness.model_lab import kitchen

    package, _, development, output = inputs
    contract = build_execution_contract(package, {**config(), "screen_fold_ids": screen_fold_ids})
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(inputs[3].parent / "test-ledger"))
    frame = pd.DataFrame({"x": np.arange(60, dtype=float), "outcome": np.arange(60, dtype=float),
                          "group": np.arange(60) // 3})
    recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
    _, hidden_indices = referee.static_confirmation_indices(frame, recipe)
    frame.loc[hidden_indices, ["x", "outcome"]] = 987654321.
    frame.to_csv(development, index=False)
    calls = []
    def fit(source, train, batches, target_col, context, **kwargs):
        calls.append((train, batches))
        assert train["x"].max() < 60 and train[target_col].max() < 60
        assert all(batch["x"].max() < 60 for batch, _ in batches)
        return kitchen.KitchenBatchResult([batch["x"].to_numpy() for batch, _ in batches], b"model", 0.)
    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    result, transport, evaluator = run(
        (package, contract, development, output), [turn(contract, "screen_candidate"), *stop_and_confirm(contract)]
    )
    assert len(calls) == len(expected_folds) and not evaluator.calls
    folds = transport.contexts[1]["screened_candidates"][0]["quick_screen"]["folds"]
    assert [fold["fold_id"] for fold in folds] == expected_folds
    assert result["screen_attempts"] == 1 and result["confirmation_attempts"] == 0
    assert "987654321" not in json.dumps(transport.contexts)


def test_screen_ranks_one_rule_across_folds_and_ignores_empty_ranking_queries_for_gain(inputs, monkeypatch):
    import pandas as pd
    from harness.model_lab import kitchen

    package, _, development, output = inputs
    contract = build_execution_contract(package, {
        **config("ranking"), "rule_baselines": ["x"], "capacity": 1,
        "objective_spec": {"metric_id": "ndcg", "params": {"k": 1}},
    })
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(output.parent / "test-ledger"))
    document = execution_contract_to_referee_recipe(contract)
    recipe = referee.parse_recipe(document)
    frame = pd.DataFrame([
        {"x": position, "outcome": 0, "group": f"query-{number}"}
        for number in range(4)
        for position in range(3)
    ])
    search = referee.prepare_frame(frame, recipe, search_only=True)
    folds = referee.make_folds(search, recipe)
    # The feature rule wins fold 1, the constant rule wins fold 2, and fold 3 has no positive outcomes.
    for fold, outcomes in zip(folds, ([0, 4, 4], [4, 4, 2], [0, 0, 0]), strict=True):
        groups = fold.evaluation["group"]
        frame.loc[frame["group"].isin(groups), "outcome"] = outcomes
    frame.to_csv(development, index=False)
    candidate = output.parent / "candidate.py"
    candidate.write_text(
        "def fit(train_df, target_col, context):\n    return 1\n"
        "def predict(eval_df, model_state, context):\n    return -(eval_df['x'] - model_state)**2\n",
        encoding="utf-8",
    )

    def fit(source, train, batches, target_col, context, **kwargs):
        predictions = [-(batch["x"].to_numpy() - 1)**2 for batch, _ in batches]
        return kitchen.KitchenBatchResult(predictions, b"model", 0.)

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    controller = IterativeDesignController(Transport([]), prompts_dir=PROMPTS)
    report = controller._screen(contract, candidate, document, development)
    assert report["strongest_baseline"] == "feature:x"
    assert report["baseline_score"] == pytest.approx(.75)
    assert report["primary_score"] == pytest.approx(1.)
    assert report["gain"] == pytest.approx(.25)
    assert report["metrics"]["zero_outcome_false_alerts"] == 1
    assert [fold["strongest_baseline"] for fold in report["folds"]] == ["feature:x"] * 3
    assert [fold["baseline_score"] for fold in report["folds"]] == [1., .5, 0.]
    assert [fold["gain"] for fold in report["folds"]] == [0., .5, 0.]


@pytest.mark.parametrize(("configured_timeout", "expected_timeout"), [(None, 120.), (17.5, 17.5)])
def test_screen_submit_and_finalization_use_registered_timeouts(inputs, monkeypatch, configured_timeout, expected_timeout):
    import numpy as np
    import pandas as pd
    from harness.model_lab import kitchen

    package, _, development, output = inputs
    contract = build_execution_contract(package, dict(config(), timeout=configured_timeout))
    frame = pd.DataFrame({"x": np.arange(60, dtype=float), "outcome": np.arange(60, dtype=float),
                          "group": np.arange(60) // 3})
    frame.to_csv(development, index=False)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(output.parent / "test-ledger"))
    fit_calls, predict_timeouts = [], []

    def fit(source, train, batches, target_col, context, *, timeout, execution_profile="official_reproducible",
            **kwargs):
        fit_calls.append((execution_profile, timeout))
        return kitchen.KitchenBatchResult([batch["x"].to_numpy() for batch, _ in batches], b"model", 0.)

    def predict(source, model, batches, target_col, *, timeout, **kwargs):
        predict_timeouts.append(timeout)
        return [batch["x"].to_numpy() for batch, _ in batches]

    monkeypatch.setattr(kitchen, "run_candidate_batches", fit)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", predict)
    transport = Transport([turn(contract, "screen_candidate"), turn(contract)])
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, budget=DesignBudget(max_turns=2))
    result = controller.run(package, contract, development, output)

    assert result["screen_attempts"] == result["candidate_attempts"] == 1
    assert result["failed_attempts"] == 0
    assert set(fit_calls[:-1]) == {("screen_fast", expected_timeout), ("official_reproducible", expected_timeout)}
    assert fit_calls[-1] == ("official_reproducible", 2.5 * expected_timeout)
    assert set(predict_timeouts) == {expected_timeout}
    assert [context["runtime_limits"]["worker_timeout_seconds"] for context in transport.contexts] == [
        expected_timeout, expected_timeout,
    ]


@pytest.mark.parametrize("confirmation_passed", [True, False])
def test_budget_expansion_never_reopens_confirmation(inputs, confirmation_passed):
    evaluator = Evaluator(confirmation_passed=confirmation_passed)
    result, _, _ = run(inputs, [turn(inputs[1]), *stop_and_confirm(inputs[1])], evaluator=evaluator,
                       budget=DesignBudget(max_turns=40, max_candidates=20))
    expanded = DesignBudget(max_turns=100, max_candidates=50)
    resumed = IterativeDesignController(Transport([]), prompts_dir=PROMPTS, budget=expanded,
                                       evaluator=evaluator).run(*inputs, resume=True)
    assert resumed == result and len(evaluator.calls) == 2
    assert DesignJournal(inputs[3]).restore()["budget"] == expanded.model_dump(mode="json")


def test_expanded_resume_rejects_changed_instruction(inputs, tmp_path):
    import shutil
    prompts = tmp_path / "prompts"
    shutil.copytree(PROMPTS, prompts)
    IterativeDesignController(Transport(stop_and_confirm(inputs[1])), prompts_dir=prompts).run(*inputs)
    path = prompts / "autonomous_model_design.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nChanged instruction.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Resume inputs"):
        IterativeDesignController(Transport([]), prompts_dir=prompts,
                                  budget=DesignBudget(max_turns=100)).run(*inputs, resume=True)


def test_unknown_patch_parent_charges_only_failure_budget(inputs):
    bad = turn(inputs[1], implementation_kind="patch", patch={"parent_bundle_id": "unknown",
        "parent_source_sha256": "a" * 64, "patches": [{"slot": "postprocessor",
        "source_code": "def postprocessor(prediction, postprocess_state, context):\n    return prediction\n"}]})
    result, transport, evaluator = run(inputs, [bad, turn(inputs[1]), *stop_and_confirm(inputs[1])])
    assert result["failed_attempts"] == 1 and result["candidate_attempts"] == 1
    assert len(evaluator.calls) == 2
    assert transport.contexts[1]["feedback"][-1]["code"] == "unknown_patch_parent_bundle"


def test_interrupted_screen_is_not_replayed_on_expanded_resume(inputs):
    calls = []
    def screener(*args, **kwargs):
        calls.append(args)
        raise KeyboardInterrupt()
    first = turn(inputs[1], "screen_candidate")
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [first], screener=screener, budget=DesignBudget(max_turns=40))
    controller = IterativeDesignController(Transport([first, *stop_and_confirm(inputs[1])]),
        prompts_dir=PROMPTS, screener=screener, budget=DesignBudget(max_turns=50))
    result = controller.run(*inputs, resume=True)
    assert len(calls) == 1 and result["failed_attempts"] == 1
    assert result["screen_attempts"] == result["candidate_attempts"] == result["confirmation_attempts"] == 0
    assert DesignJournal(inputs[3]).restore()["screened_candidates"][0]["evaluation_status"] == "interrupted"


def test_selection_rejects_screened_entries_even_if_called_directly():
    assert select_final_candidate([{"evaluation_status": "completed", "quick_screen": screen_report()}], config()) is None
    assert select_final_candidate([{"evaluation_status": "completed", "search": screen_report()}], config()) is None


def test_inspection_validates_full_source_before_storing(inputs, monkeypatch):
    import harness.model_lab.orchestration.controller as module
    first = turn(inputs[1])
    bundle = assemble_candidate(CandidateDesignTurn.model_validate(first), inputs[1])
    original = module.load_bundle
    def contaminated(path):
        saved = original(path)
        # Simulate a contaminated host artifact beyond the ordinary memory preview.
        saved.source_code += "\n# harmless padding\n" * 1100 + "\n# C:/private/secret.csv\n"
        return saved
    monkeypatch.setattr(module, "load_bundle", contaminated)
    result, transport, _ = run(inputs, [first,
        turn(inputs[1], "inspect_candidate", bundle_ids=[bundle.bundle_id]),
        turn(inputs[1], "stop_and_promote")], budget=DesignBudget(max_turns=3))
    assert result["failed_attempts"] == 1
    assert transport.contexts[-1]["feedback"][-1]["code"] == "output_policy_blocked"
    assert transport.contexts[-1]["inspected_candidates"] == []
    assert "C:/private" not in json.dumps(transport.contexts)


def test_confirmation_workers_share_the_remaining_search_deadline(inputs, monkeypatch):
    from harness.model_lab import kitchen

    clock = [1.]
    monkeypatch.setattr(kitchen.time, "monotonic", lambda: clock[0])
    limits = []

    class TimedEvaluator(Evaluator):
        def __call__(self, *args, **kwargs):
            limits.append(kitchen._worker_timeout(120))
            clock[0] += 3.
            return super().__call__(*args, **kwargs)

    result, _, _ = run(inputs, [turn(inputs[1]), *stop_and_confirm(inputs[1])], TimedEvaluator(),
                       budget=DesignBudget(max_runtime_seconds=20.))
    assert result["confirmation_attempts"] == 1
    assert limits == [20., 17.]
    assert kitchen._worker_timeout(120) == 120.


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


def test_runtime_budget_checks_again_after_context_build(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller as module

    clock = [0.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    build = module.build_model_design_context

    def slow_context(*args, **kwargs):
        result = build(*args, **kwargs)
        clock[0] += 6.
        return result

    monkeypatch.setattr(module, "build_model_design_context", slow_context)
    result, transport, evaluator = run(inputs, [], budget=DesignBudget(max_runtime_seconds=5.))
    assert result["status"] == "runtime_exhausted" and result["stop_reason"] == "runtime_seconds"
    assert result["turns"] == 0 and not transport.contexts and not evaluator.calls


def test_runtime_budget_checks_between_screen_folds(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller as module

    _, contract, development, output = inputs
    development.write_text("x,outcome,group\n" + "\n".join(f"{i},{i},g{i // 3}" for i in range(60)), encoding="utf-8")
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(output.parent / "ledger"))
    clock, folds = [0.], []
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def screen(source, search, fold, *args, **kwargs):
        folds.append(fold.fold_id)
        clock[0] += 6.
        return {}, {}

    monkeypatch.setattr(referee, "_quick_screen_fold", screen)
    result, transport, evaluator = run(inputs, [turn(contract, "screen_candidate")],
                                      budget=DesignBudget(max_runtime_seconds=5.))
    assert folds == ["fold-1"] and len(transport.contexts) == 1 and not evaluator.calls
    assert result["status"] == "runtime_exhausted"
    assert result["screen_attempts"] == result["failed_attempts"] == 0


@pytest.mark.parametrize("exit_kind", ["clean", "recorded_interrupt", "unrecorded_interrupt"])
def test_resume_only_charges_an_unrecorded_runtime_gap(inputs, monkeypatch, exit_kind):
    from harness.model_lab.orchestration import controller as module

    clock = [100.]
    monkeypatch.setattr(module.time, "monotonic", lambda: 0.)
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    initial, _, _ = run(inputs, [], budget=DesignBudget(max_turns=0, max_runtime_seconds=5.))
    assert initial["phase"] == "STOPPED"
    if exit_kind != "clean":
        journal = DesignJournal(inputs[3])
        state = journal.restore()
        state.update(phase="WAIT_FOR_DESIGN", status="running")
        if exit_kind == "recorded_interrupt":
            state["checkpoint_inactive"] = True
        journal.record(state, "turn_reserved")
    abnormal = exit_kind == "unrecorded_interrupt"
    clock[0] += 120.
    transport = Transport([turn(inputs[1], "stop_and_promote")])
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, evaluator=Evaluator(),
                                           budget=DesignBudget(max_turns=1, max_runtime_seconds=10.))
    result = controller.run(*inputs, resume=True)
    assert result["status"] == ("runtime_exhausted" if abnormal else "no_qualified_candidate")
    assert len(transport.contexts) == int(not abnormal)
    assert DesignJournal(inputs[3]).restore()["elapsed_seconds"] == (120. if abnormal else 0.)


def test_freeze_resume_finishes_without_repeating_confirmation(inputs, monkeypatch):
    original = IterativeDesignController._freeze
    def interrupt(*args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(IterativeDesignController, "_freeze", staticmethod(interrupt))
    evaluator = Evaluator()
    with pytest.raises(KeyboardInterrupt):
        run(inputs, [turn(inputs[1]), *stop_and_confirm(inputs[1])], evaluator)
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
    def fit(source, train, batches, target_col, context, *, timeout, extra_allowed_modules, verify_parity=True,
            execution_profile="official_reproducible"):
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


@pytest.mark.parametrize("action", ["deploy_rule", "stop_and_promote"])
def test_v33_recommends_search_rule_without_any_ml_candidate(inputs, action):
    package, _, development, output = inputs
    settings = config()
    del settings["gate"]
    contract = build_execution_contract(package, settings)
    rows = [f"{i},10,{i // 3}" for i in range(60)]
    development.write_text("x,outcome,group\n" + "\n".join(rows), encoding="utf-8")

    reply = {"action": action}
    if action == "stop_and_promote":
        reply.update(reason="No improvement", recommended_bundle_id="host-selects")
    replies = [reply, reply] if action == "stop_and_promote" else [reply]
    result, transport, evaluator = run((package, contract, development, output), replies,
                                       budget=DesignBudget(challenge_early_promote=True))

    assert result["status"] == "deploy_rule" and result["phase"] == "DONE"
    assert result["turns"] == len(replies)
    assert result["failed_attempts"] == result["confirmation_attempts"] == 0
    if action == "stop_and_promote":
        assert transport.contexts[1]["feedback"][-1]["exploration_status"] == {
            "completed_official_count": 0,
            "distinct_families_tried": [],
            "stale_rounds_since_best": None,
            "best_official_score": None,
        }
    assert not evaluator.calls
    recommendation = result["rule_recommendation"]
    assert recommendation["eligible_rule"] == recommendation["strongest_baseline"]
    assert recommendation["primary_metric"] == "mae" and recommendation["primary_score"] == 0
    assert next(iter(transport.contexts[0])) == "decision_focus"
    assert not (output / "ready_for_holdout.json").exists()


def test_v33_free_python_and_unlimited_budget_reset_failure_streak(inputs):
    source = """import mlkit
from mlkit import ModularPipeline

def fit(train_df, target_col, context):
    return 1.0

def predict(eval_df, model_state, context):
    return [model_state] * len(eval_df)
"""
    settings = config()
    del settings["gate"]
    package, _, development, output = inputs
    contract = build_execution_contract(package, settings)
    replies = [None, {"action": "submit_candidate", "source_code": source}, None, *stop_and_confirm(contract)]
    result, transport, evaluator = run((package, contract, development, output), replies,
                                       budget=DesignBudget(max_consecutive_failures=2, challenge_early_promote=True,
                                                           max_runtime_seconds=None, max_tokens=None))

    assert result["status"] == "ready_for_holdout"
    assert result["failed_attempts"] == 2 and result["candidate_attempts"] == 1
    assert result["consecutive_failures"] == 1 and len(evaluator.calls) == 2
    assert transport.contexts[1]["remaining_budget"]["consecutive_failures"] == 1
    assert transport.contexts[2]["remaining_budget"]["consecutive_failures"] == 2
    assert transport.contexts[4]["remaining_budget"]["consecutive_failures"] == 1
    for key in ("turns", "candidates", "screen_attempts", "explore_turns", "inspect_turns", "runtime_seconds"):
        assert transport.contexts[0]["remaining_budget"][key] is None


def test_v33_unlimited_budget_stops_after_default_consecutive_failures(inputs):
    result, transport, evaluator = run(inputs, [None] * 12)
    assert result["stop_reason"] == "consecutive_failures"
    assert result["consecutive_failures"] == result["failed_attempts"] == len(transport.contexts) == 8
    assert not evaluator.calls


def test_v33_resume_rejects_a_changed_referee_engine(inputs, monkeypatch):
    monkeypatch.setattr(referee, "_engine_digest", lambda: "engine-before")
    run(inputs, stop_and_confirm(inputs[1]))
    monkeypatch.setattr(referee, "_engine_digest", lambda: "engine-after")

    with pytest.raises(ValueError, match="Resume inputs.*evaluation engine"):
        IterativeDesignController(Transport([]), prompts_dir=PROMPTS).run(*inputs, resume=True)


def test_v33_dependency_change_requires_new_search_before_confirmation(inputs, monkeypatch):
    from harness.model_lab.orchestration import controller as module

    installed = set()
    monkeypatch.setattr(referee, "_engine_digest", lambda: "engine-after" if installed else "engine-before")
    monkeypatch.setattr(module, "_import_available", lambda name: name in installed)

    def install(package, *, timeout_seconds):
        assert package == "torch" and timeout_seconds > 0
        installed.add("torch")

    candidate = turn(inputs[1])
    request = {"action": "request_library", "package_name": "torch", "import_name": "torch",
               "reason": "Try a neural model", "expected_gain": "Better prediction"}
    result, transport, evaluator = run(
        inputs, [candidate, request, candidate, *stop_and_confirm(inputs[1])], library_installer=install)
    assert DesignBudget().allow_library_install is True
    assert result["status"] == "ready_for_holdout" and result["extra_allowed_modules"] == ["torch"]
    assert [entry["evaluation_status"] for entry in transport.contexts[-1]["previous_candidates"]] == [
        "engine_changed", "completed"]
    assert "search" not in transport.contexts[-1]["previous_candidates"][0]
    stale_id = transport.contexts[-1]["previous_candidates"][0]["bundle_id"]
    assert not any(stale_id in file["path"] for file in transport.contexts[-1]["workspace_files"])
    assert evaluator.calls[-1]["search_run_dir"] == evaluator.calls[1]["output"]
    assert evaluator.calls[-1]["search_run_dir"] != evaluator.calls[0]["output"]
    assert DesignJournal(inputs[3]).restore()["binding"]["engine"] == "engine-after"


@pytest.mark.parametrize(("errors", "reason", "confirmation_status"), [
    ((), "confirmation_rejected", "completed"),
    ((None, ValueError("hidden_secret")), "invalid_request_or_execution_failed", "failed"),
])
def test_selected_confirmation_failure_preserves_candidate_even_with_eligible_rule(
    inputs, errors, reason, confirmation_status,
):
    package, _, development, output = inputs
    settings = config()
    settings.pop("gate")
    contract = build_execution_contract(package, settings)
    rows = [f"{i},10,{i // 3}" for i in range(60)]
    development.write_text("x,outcome,group\n" + "\n".join(rows), encoding="utf-8")
    evaluator = Evaluator(confirmation_passed=False, errors=errors)

    result, transport, _ = run((package, contract, development, output),
                               [turn(contract), *stop_and_confirm(contract)], evaluator)

    state = DesignJournal(output).restore()
    assert transport.contexts[-1]["decision_focus"]["strongest_simple_rule"]["eligible_rule"]
    assert result["status"] == "confirmation_failed" and result["phase"] == "STOPPED"
    assert result["selected_bundle_id"] == state["candidates"][0]["bundle_id"]
    assert result["confirmation_attempts"] == 1
    assert result["confirmation_failure"] == {"stage": "confirmation", "reason": reason}
    assert state["confirmation"]["status"] == confirmation_status
    assert state["confirmation"]["failure"] == result["confirmation_failure"]
    assert "rule_recommendation" not in result and "rule_recommendation" not in state
    assert not (output / "ready_for_holdout.json").exists()
    assert "hidden_secret" not in json.dumps([result, transport.contexts, state])
    resumed = IterativeDesignController(Transport([]), prompts_dir=PROMPTS, evaluator=evaluator)
    assert resumed.run(package, contract, development, output, resume=True) == result
    assert len(evaluator.calls) == 2
