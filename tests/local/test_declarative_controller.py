"""Synthetic mailbox relays exercise real trusted app measurements, never a live provider."""
from hashlib import sha256
import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.broker.dot_transport import DotDevMailboxTransport
from harness.contracts.common import canonical_sha256
from harness.model_lab import kitchen, referee
from harness.model_lab.design_package import build_design_package, build_execution_contract
from harness.model_lab.orchestration import DesignBudget, DesignJournal, IterativeDesignController
from test_design_package import agreement, config, ontology

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"


def _case(tmp_path, *, turns=6, mode="trusted_declarative_dev", **budget_changes):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    contract = build_execution_contract(package, {
        **config(), "split_mode": "kfold", "group_col": None,
        "feature_cols": ["x"], "objective_spec": {"metric_id": "mae"},
    })
    development = tmp_path / "development.csv"
    development.write_text("x,outcome,excluded\n" + "".join(
        f"{i},{2*i+3},never-release-private-row-{i}\n" for i in range(120)), encoding="utf8")
    transport = DotDevMailboxTransport(tmp_path / "mailbox", model="gpt-6.2-astra",
                                       reasoning_effort="ultra", dev_only=True, max_calls=turns,
                                       max_seconds=60, max_response_bytes=100_000,
                                       execution_kind=mode)
    budget = DesignBudget(**{"search_only": True, "max_turns": turns, "max_tokens": None,
                             "max_runtime_seconds": 60, "allow_library_install": False, **budget_changes})
    controller = IterativeDesignController(transport, prompts_dir=PROMPTS, budget=budget,
                                           llm_owned_research=True, evaluator=_no_stock, screener=_no_stock)
    return controller, (package, contract, development, tmp_path / "run")


def _no_stock(*_args, **_kwargs):
    pytest.fail("Declarative DEV must not invoke stock candidate workers or write a qualified bundle")


def _measure(estimator="linear_regularized", **params):
    spec = {"estimator_id": estimator, "objective": "mse", "feature_cols": ["x"], "params": params}
    return {"action": "submit_candidate", "experiment": json.dumps(spec), "reason": None,
            "recommended_bundle_id": None, "missing_signals": None}


def _report(ident=None):
    return {"action": "report_dev_results", "reason": "I choose to record the measured development comparison.",
            "experiment": None, "recommended_bundle_id": ident, "missing_signals": None}


def _run_relay(controller, args, reply):
    outcome, errors, requests = [], [], []
    mailbox = args[-1].parent / "mailbox"

    def run():
        try:
            outcome.append(controller.run(*args))
        except BaseException as exc:
            errors.append(exc)

    worker = Thread(target=run, daemon=True)
    worker.start()
    handled = set()
    deadline = monotonic() + 30
    while worker.is_alive() and monotonic() < deadline:
        for path in mailbox.glob("*/request.json"):
            if path in handled:
                continue
            request = json.loads(path.read_bytes())
            handled.add(path)
            view = json.loads(request["messages"][1][1])
            requests.append(view)
            assert request["role"] == "model_design"
            assert request["requested_model"] == "gpt-6.2-astra"
            assert request["requested_effort"] == "ultra"
            assert request["schema_name"] == "DeclarativeDevDesignTurn"
            assert "never-release-private-row-" not in request["agent_message"]
            assert str(args[2]) not in request["agent_message"]
            write_atomic_bytes(path.parent / "response.json", json_bytes({
                "request_id": request["request_id"], "request_sha256": request["request_sha256"],
                "raw_response": json.dumps(reply(len(requests), view)),
            }))
        sleep(.01)
    worker.join(.2)
    assert not worker.is_alive()
    if errors:
        raise errors[0]
    return outcome[0], requests


def test_same_role_receives_real_measurements_and_decides_report(tmp_path, monkeypatch):
    controller, args = _case(tmp_path, turns=4)
    monkeypatch.setattr(kitchen, "_request", _no_stock)
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", _no_stock)

    def answer(index, view):
        prior = view["declarative_measurements"]
        if index == 1:
            assert not prior
            return _measure(alpha=1)
        if index == 2:
            assert len(prior) == 1 and prior[0]["evaluation_status"] == "completed"
            assert prior[0]["measurement"]["mean_score"] < 1
            return _measure("hist_gbdt", max_iter=30)
        if index == 3:
            assert len(prior) == 2
            return _measure(alpha=1)  # exact repeat: no second measurement
        assert index == 4 and len(prior) == 2
        return _report(prior[1]["experiment_id"])  # not a host-ranked leader

    result, requests = _run_relay(controller, args, answer)
    assert result["status"] == "search_only"
    assert result["selected_bundle_id"] is None and result["confirmation_attempts"] == 0
    assert result["candidate_attempts"] == 2 and result["turns"] == 4
    assert result["official_evaluation"] is result["provider_verified"] is False
    assert result["tokens_used"] is None and result["unknown_usage_calls"] == 4
    entries = result["declarative_measurements"]
    assert all(e["measurement_sha256"] == canonical_sha256(e["measurement"]) for e in entries)
    assert all(e["binding"]["development_sha256"] == sha256(args[2].read_bytes()).hexdigest() for e in entries)
    assert result["research"]["decision"]["experiment_id"] == entries[1]["experiment_id"]
    state = DesignJournal(args[-1]).restore()
    assert state["candidates"] == state["screened_candidates"] == [] and state["confirmation"] is None
    assert not (args[-1] / "ready_for_holdout.json").exists()
    assert not (args[-1] / "bundles").exists()
    assert not (args[-1] / "confirmation").exists()
    assert any(item["code"] == "declarative_experiment_already_reserved" for item in state["feedback"])


def test_budget_exhaustion_keeps_measurement_but_no_report_or_promotion(tmp_path):
    controller, args = _case(tmp_path, turns=1)
    result, _ = _run_relay(controller, args, lambda *_: _measure(alpha=1))
    assert result["status"] == "research_budget_exhausted"
    assert len(result["declarative_measurements"]) == 1
    assert result["declarative_measurements"][0]["evaluation_status"] == "completed"
    assert "decision" not in result["research"]
    assert result["selected_bundle_id"] is None


def test_unknown_recommendation_is_rejected_until_role_reports_again(tmp_path):
    controller, args = _case(tmp_path, turns=3)

    def answer(index, view):
        if index == 1:
            return _measure(alpha=1)
        return _report("decl-" + "a" * 24 if index == 2 else None)

    result, _ = _run_relay(controller, args, answer)
    assert result["status"] == "search_only"
    assert "experiment_id" not in result["research"]["decision"]
    state = DesignJournal(args[-1]).restore()
    assert any(item["code"] == "declarative_report_unknown_experiment" for item in state["feedback"])


def test_disallow_resume_and_non_search_budget_and_keep_ordinary_mode(tmp_path):
    controller, args = _case(tmp_path)
    with pytest.raises(ValueError, match="fresh bounded Search-only"):
        controller.run(*args, resume=True)
    controller.budget = controller.budget.model_copy(update={"search_only": False})
    with pytest.raises(ValueError, match="fresh bounded Search-only"):
        controller.run(*args)
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    standard, _ = _case(other, mode="kitchen")
    assert not standard.trusted_declarative_dev


def test_model_sees_search_class_order_resolution_without_private_class_names(tmp_path):
    controller, (package, _, development, output) = _case(tmp_path, turns=2)
    raw = ("x,outcome,excluded\n" + "".join(
        f"{i%3},synthetic-private-label-{i%3},never-release-private-row-{i}\n" for i in range(120)
    )).encode()
    development.write_bytes(raw)
    contract = build_execution_contract(package, {
        **config("multiclass"), "classes": None, "feature_cols": ["x"], "gate": {},
        "objective_spec": {"metric_id": "balanced_accuracy"},
    })
    assert contract.classes is None
    args = package, contract, development, output
    def answer(index, view):
        assert view["tool_capabilities"]["available_for_contract"]
        assert view["class_order_resolution"] == {"source": "search_only", "class_count": 3}
        assert view["execution_contract"].get("classes") is None
        assert "synthetic-private-label-" not in json.dumps(view)
        if index == 1:
            return {"action": "submit_candidate", "experiment": json.dumps({
                "estimator_id": "linear_regularized", "feature_cols": ["x"], "objective": "logloss", "params": {"C": 10},
            }), "reason": None, "recommended_bundle_id": None, "missing_signals": None}
        assert len(view["declarative_measurements"]) == 1
        return _report(view["declarative_measurements"][0]["experiment_id"])
    result, _ = _run_relay(controller, args, answer)
    assert result["status"] == "search_only" and len(result["declarative_measurements"]) == 1
    entry, = result["declarative_measurements"]
    state = DesignJournal(output).restore()
    order = state["class_resolution"]
    assert order["classes"] == ["synthetic-private-label-0", "synthetic-private-label-1", "synthetic-private-label-2"]
    assert order["development_sha256"] == entry["binding"]["development_sha256"] == sha256(raw).hexdigest()
    assert entry["binding"]["class_resolution_sha256"] == state["binding"]["class_resolution"] == canonical_sha256(order)
    assert entry["measurement"]["class_resolution_sha256"] == canonical_sha256(order)
    assert entry["measurement"]["class_count"] == 3
    assert "synthetic-private-label-" not in json.dumps(result)


def test_baseline_is_role_selected_same_fold_evidence_and_spends_screen_budget(tmp_path, monkeypatch):
    controller, args = _case(tmp_path, turns=6, max_screen_attempts=1)
    monkeypatch.setattr(referee, "evaluate_search_rules", _no_stock)
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", _no_stock)
    monkeypatch.setattr(kitchen, "_request", _no_stock)

    def rule(rule_id):
        return {"action": "measure_baseline", "experiment": json.dumps({"rule_id": rule_id}),
                "reason": None, "recommended_bundle_id": None, "missing_signals": None}

    def answer(index, view):
        prior = view["declarative_measurements"]
        assert set(view["tool_capabilities"]["comparison_rule_ids"]) == {"constant_mean", "constant_median"}
        if index == 1:
            assert not prior and view["comparison_reference"]["measured_rule_ids"] == []
            return _measure(alpha=1)
        if index == 2:
            assert len(prior) == 1 and prior[0]["action"] == "submit_candidate"
            return rule("constant_median")
        if index == 3:
            assert len(prior) == 2
            assert prior[1]["measurement"]["measurement_kind"] == "baseline"
            assert prior[1]["measurement"]["rule_id"] == "constant_median"
            assert view["comparison_reference"]["measured_rule_ids"] == ["constant_median"]
            assert view["remaining_budget"]["screen_attempts"] == 0
            return rule("constant_median")  # cannot repeat an already used ID
        if index == 4:
            return rule("constant_mean")  # no remaining screen attempts
        if index == 5:
            return _report(prior[1]["experiment_id"])  # not a candidate
        return _report(prior[0]["experiment_id"])

    result, _ = _run_relay(controller, args, answer)
    assert result["status"] == "search_only" and not result["official_evaluation"]
    assert result["candidate_attempts"] == result["screen_attempts"] == 1
    assert result["confirmation_attempts"] == 0 and result["selected_bundle_id"] is None
    model, baseline = result["declarative_measurements"]
    assert baseline["binding"]["search_folds_sha256"] == model["binding"]["search_folds_sha256"]
    for entry in (baseline, model):
        assert entry["measurement"]["search_folds_sha256"] == entry["binding"]["search_folds_sha256"]
        assert entry["measurement_sha256"] == canonical_sha256(entry["measurement"])
    state = DesignJournal(args[-1]).restore()
    assert state["research"]["search_evidence"]["measured_candidates"] == 1
    assert state["research"]["search_evidence"]["measured_baselines"] == 1
    assert state["research"]["decision"]["experiment_id"] == model["experiment_id"]
    assert {f["code"] for f in state["feedback"]} >= {"declarative_experiment_already_reserved",
        "declarative_experiment_budget_exhausted", "declarative_report_unknown_experiment"}
