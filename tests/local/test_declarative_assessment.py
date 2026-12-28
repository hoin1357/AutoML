"""Scripted prospective fixture API and actual trusted numeric measurements."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.model_lab import declarative_assessment as assessment, declarative_judge as judge, referee
from harness.model_lab.declarative_dev import (measure_declarative_baseline, measure_declarative_dev,
                                                  resolve_declarative_search_layout)
from harness.model_lab.declarative_final_plan import compile_final_split_plan
from harness.model_lab.orchestration.declarative_controller import _engine_digest
from test_declarative_final_plan import case, proposal, relative, absolute


def _make(tmp_path, monkeypatch, *, comparative=True, bad_final=False, bad_confirmation=False):
    package, config, authority = case()
    source = pd.DataFrame({"x": np.arange(150), "outcome": 2 * np.arange(150) + 3})
    holdout = pd.DataFrame({"x": np.arange(150, 170), "outcome": 2 * np.arange(150, 170) + 3})
    if bad_final:
        holdout["outcome"] += 10000
    held = holdout.to_csv(index=False).encode()
    config["holdout_sha256"] = sha256(held)
    if comparative:
        authority = authority.model_copy(update={"fixture_evaluator_capability": "synthetic_named_baseline_v1"})
    plan = proposal(assessment_criterion=relative(min_gain=0.1) if comparative else absolute(threshold=0.5))
    compilation = compile_final_split_plan(plan, package, config, authority)
    assert compilation.prototype_compatible
    recipe = referee.parse_recipe(compilation.recipe)
    if bad_confirmation:
        from harness.model_lab._referee_data import static_confirmation_indices
        _, ids = static_confirmation_indices(source, recipe)
        source.loc[ids, "outcome"] += 10000
    raw = source.to_csv(index=False).encode()
    plan_receipt_sha = sha256(b"synthetic exact app plan-response receipt")
    layout = resolve_declarative_search_layout(raw, recipe)
    binding = {"assessment_authority": compilation.authority_sha256, "assessment_plan": compilation.plan_sha256,
               "assessment_plan_receipt": plan_receipt_sha, "decision_policy": "trusted_declarative_assessment",
               "development": sha256(raw), "recipe": canonical_sha256(compilation.recipe),
               "contract": canonical_sha256(compilation.contract.model_dump(mode="json")),
               "package": compilation.contract.package_sha256, "engine": _engine_digest(),
               "search_folds": layout["search_folds_sha256"]}
    state = {"fixture_only": True, "execution_kind": "trusted_declarative_dev", "official_evaluation": False,
             "status": "search_completed_for_assessment", "binding": binding, "confirmation": None,
             "selected_bundle_id": None, "declarative_measurements": []}
    if layout["class_resolution"] is not None:
        state["class_resolution"] = layout["class_resolution"]
        binding["class_resolution"] = canonical_sha256(layout["class_resolution"])
    model = {"estimator_id": "linear_regularized", "objective": "mse", "feature_cols": ["x"],
             "params": {"alpha": 0, "tol": 1e-8}}
    other = {"estimator_id": "linear_regularized", "objective": "mse", "feature_cols": ["x"],
             "params": {"alpha": 100}}
    trials = [("submit_candidate", model), ("screen_candidate", other)]
    if comparative:
        trials += [("measure_baseline", {"rule_id": "constant_mean"}), ("measure_baseline", {"rule_id": "constant_median"})]
    for action, exp in trials:
        payload = json.dumps({"action": action, "experiment": exp}).encode()
        measured = (measure_declarative_baseline if action == "measure_baseline" else measure_declarative_dev)(payload, raw, recipe)
        entry_binding = {key + "_sha256": binding[key] for key in ("development", "recipe", "contract", "engine", "search_folds")}
        entry_binding["spec_sha256"] = canonical_sha256(exp)
        state["declarative_measurements"].append({"action": action, "experiment": exp, "evaluation_status": "completed",
            "binding": entry_binding, "experiment_id": "decl-" + canonical_sha256(entry_binding)[:24],
            "measurement": measured, "measurement_sha256": canonical_sha256(measured)})
    final_ledger = CustodyLedger.initialize(tmp_path / "final.sqlite")
    confirmation_ledger = CustodyLedger.initialize(tmp_path / "confirmation.sqlite")
    custody = CustodyContext(final_ledger, "synthetic:fixture-family", "synthetic:edition-1", ("synthetic:other-alias",))
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final_ledger.store_id)
    held_path = tmp_path / "sealed.csv"
    held_path.write_bytes(held)
    args = dict(compilation=compilation, plan_receipt_sha256=plan_receipt_sha, search_state=state,
                search_state_sha256=canonical_sha256(state), development_csv=raw, custody=custody,
                confirmation_ledger=confirmation_ledger, holdout_path=held_path, output_dir=tmp_path / "assessment")
    ids = [entry["experiment_id"] for entry in state["declarative_measurements"]]
    return args, ids


def _choice(action, candidate=None, baseline=None):
    return json.dumps({"action": action, "candidate_id": candidate, "baseline_id": baseline, "reason": "Use the exact fixture evidence."})


def _freeze(coordinator, ids, comparative=True, select=0):
    packet = coordinator.freeze_packet()
    return coordinator.freeze(_choice("freeze_for_confirmation", ids[select], ids[3] if comparative else None),
                              request_sha256=packet.digest())


def _no(*a, **kw):
    pytest.fail("Unrequested fit, protected read or score")


def test_fixture_prospectively_selects_exact_model_and_baseline_and_scores_once(tmp_path, monkeypatch):
    args, ids = _make(tmp_path, monkeypatch)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    original = judge._read_body
    accesses = []
    def observe(path, limit):
        if Path(path) == args["holdout_path"]:
            manifest = instance._manifest
            state = args["custody"].ledger.state(manifest._frozen("holdout", manifest.digest()))
            assert state.status == "reserved"
            accesses.append(path)
        return original(path, limit)
    monkeypatch.setattr(judge, "_read_body", observe)
    offered = instance.freeze_packet()
    assert offered.candidate_ids == tuple(ids[:2]) and offered.baseline_ids == (ids[3],)
    frozen = _freeze(instance, ids, select=1)  # choose the other measured model, not auto best
    assert frozen["candidate_id"] == ids[1] and frozen["baseline_id"] == ids[3]
    assert not accesses and not frozen["official_evaluation"]
    assert instance._manifest.binding.experiment_sha256 == args["search_state"]["declarative_measurements"][1]["binding"]["spec_sha256"]
    assert instance._manifest.baseline_rule_id == "constant_median"
    confirmation = instance.confirm()
    assert confirmation["confirmation_passed"] is True and not accesses
    packet = instance.final_packet()
    content = json.loads(packet.role_context.messages[1][1])
    assert content["confirmation_measurement"]["score"] == confirmation["score"]
    assert content["confirmation_measurement"]["baseline_gain"] == confirmation["baseline_gain"]
    assert "sealed.csv" not in packet.role_context.messages[1][1]
    final = instance.final(_choice("evaluate_frozen", ids[1], ids[3]), request_sha256=packet.digest())
    assert final["synthetic"] and not final["official_evaluation"] and final["final_gate_passed"]
    assert len(accesses) == 1
    with pytest.raises(ValueError):
        instance.final(_choice("evaluate_frozen", ids[1], ids[3]), request_sha256=packet.digest())
    monkeypatch.setattr(assessment, "fit_frozen", _no)
    assert instance.predict(b"x\n180\n").shape == (1,) and len(accesses) == 1
    receipt = json.loads((args["output_dir"] / "freeze_binding.json").read_bytes())
    assert instance._manifest.binding.decision_sha256 == canonical_sha256(receipt["model_decision"])
    assert instance._manifest.baseline_decision_sha256 == canonical_sha256(receipt["baseline_selection"])
    with pytest.raises(ValueError):
        instance.predict(b"x,outcome\n180,3\n")
    args["holdout_path"].unlink()
    assert instance.predict(b"x\n180\n").shape == (1,) and len(accesses) == 1


@pytest.mark.parametrize("action", ["hold", "report", "separate_study"])
def test_freeze_role_can_hold_without_any_fit_or_assessment(tmp_path, monkeypatch, action):
    args, _ = _make(tmp_path, monkeypatch)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    monkeypatch.setattr(assessment, "fit_frozen", _no)
    monkeypatch.setattr(judge, "_read_body", _no)
    packet = instance.freeze_packet()
    result = instance.freeze(_choice(action), request_sha256=packet.digest())
    assert result["status"] == action and instance.phase == "stopped"
    with pytest.raises(ValueError):
        instance.confirm()


@pytest.mark.parametrize("mutation", ["old_dev", "wrong_plan_receipt", "wrong_recipe", "wrong_engine", "wrong_search_folds", "changed_state"])
def test_no_prior_dev_or_changed_binding_can_admit(tmp_path, monkeypatch, mutation):
    args, _ = _make(tmp_path, monkeypatch)
    state = deepcopy(args["search_state"])
    if mutation == "old_dev":
        state.update(status="search_only", fixture_only=False)
    elif mutation == "changed_state":
        state["declarative_measurements"][0]["experiment"]["params"]["alpha"] = 5
    else:
        key = {"wrong_plan_receipt":"assessment_plan_receipt", "wrong_recipe":"recipe",
               "wrong_engine":"engine", "wrong_search_folds":"search_folds"}[mutation]
        state["binding"][key] = "b"*64
    args["search_state"] = state
    if mutation != "changed_state":
        args["search_state_sha256"] = canonical_sha256(state)
    monkeypatch.setattr(assessment, "fit_frozen", _no)
    with pytest.raises(ValueError):
        assessment.FixtureAssessmentCoordinator(**args)
    assert not args["output_dir"].exists()


def test_no_unmeasured_or_alternate_baseline_or_wrong_request(tmp_path, monkeypatch):
    args, ids = _make(tmp_path, monkeypatch)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    monkeypatch.setattr(assessment, "fit_frozen", _no)
    packet = instance.freeze_packet()
    for raw, pin in ((_choice("freeze_for_confirmation", ids[0], ids[2]), packet.digest()),
                     (_choice("freeze_for_confirmation", ids[0], None), packet.digest()),
                     (_choice("freeze_for_confirmation", ids[0], ids[3]), "c"*64)):
        with pytest.raises(ValueError):
            instance.freeze(raw, request_sha256=pin)
    assert not (args["output_dir"] / "model.json").exists()


@pytest.mark.parametrize("bad_confirmation,bad_final", [(True,False), (False,True), (False,False)])
def test_absolute_fixture_gate_failure_and_success_are_honest(tmp_path, monkeypatch, bad_confirmation, bad_final):
    args, ids = _make(tmp_path, monkeypatch, comparative=False, bad_confirmation=bad_confirmation, bad_final=bad_final)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    _freeze(instance, ids, comparative=False)
    evaluated = instance.confirm()
    packet = instance.final_packet()
    if bad_confirmation:
        assert evaluated["confirmation_passed"] is False
        monkeypatch.setattr(judge, "evaluate_synthetic_holdout", _no)
        with pytest.raises(ValueError):
            instance.final(_choice("evaluate_frozen", ids[0]), request_sha256=packet.digest())
        result = instance.final(_choice("report", ids[0]), request_sha256=packet.digest())
        assert result["status"] == "report"
    else:
        result = instance.final(_choice("evaluate_frozen", ids[0]), request_sha256=packet.digest())
        assert not result["official_evaluation"]
    if bad_confirmation or bad_final:
        with pytest.raises(ValueError):
            instance.predict(b"x\n190\n")
    else:
        assert instance.predict(b"x\n190\n")[0] == pytest.approx(383, abs=1e-4)


def test_tampered_committed_confirmation_cannot_authorize_final(tmp_path, monkeypatch):
    args, ids = _make(tmp_path, monkeypatch)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    _freeze(instance, ids)
    instance.confirm()
    (args["output_dir"] / "confirmation_result.json").write_text("{}")
    monkeypatch.setattr(judge, "evaluate_synthetic_holdout", _no)
    with pytest.raises(ValueError, match="committed aggregate"):
        instance.final_packet()


def test_sealed_fixture_alias_is_not_read_as_confirmation(tmp_path, monkeypatch):
    import os
    args, ids = _make(tmp_path, monkeypatch)
    instance = assessment.FixtureAssessmentCoordinator(**args)
    _freeze(instance, ids)
    path = args["output_dir"] / "confirmation.csv"
    path.unlink()
    os.link(args["holdout_path"], path)
    monkeypatch.setattr(judge, "evaluate_synthetic_confirmation", _no)
    with pytest.raises(ValueError, match="aliases"):
        instance.confirm()


def test_nonsynthetic_custody_denied_before_development_interpretation(tmp_path, monkeypatch):
    args, _ = _make(tmp_path, monkeypatch)
    args["custody"] = CustodyContext(args["custody"].ledger, "real:unapproved", "real:unapproved", ())
    monkeypatch.setattr(assessment, "resolve_declarative_search_layout", _no)
    with pytest.raises(ValueError, match="synthetic fixture"):
        assessment.FixtureAssessmentCoordinator(**args)


def test_actual_prospective_fixture_mailbox_finish_is_required_and_bound_to_freeze(tmp_path, monkeypatch):
    """Real app Search engine + scripted fixture relay; no live provider or scoring."""
    from threading import Thread
    from time import monotonic, sleep
    from harness._artifact_io import json_bytes, write_atomic_bytes
    from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
    from harness.model_lab.declarative_finish_evidence import verify_prospective_search_finish
    from harness.model_lab.declarative_final_choice import build_freeze_choice
    from harness.model_lab.orchestration import DesignBudget, IterativeDesignController
    from harness.model_lab.orchestration.declarative_controller import run_prospective_fixture_search

    args, _ = _make(tmp_path, monkeypatch)
    package, _, _ = case()
    source = tmp_path / "development.csv"
    source.write_bytes(args["development_csv"])
    mailbox = tmp_path / "finish-mailbox"
    host = sha256(b"synthetic admitted host authority")
    transport = DotAssessmentResearchTransport(mailbox, model="gpt-6.2-astra", reasoning_effort="ultra",
        assessment_authority_sha256=host, max_calls=3, max_seconds=60, max_response_bytes=100_000)
    budget = DesignBudget(search_only=True, max_turns=3, max_tokens=None, max_runtime_seconds=60,
                          allow_library_install=False)
    controller = IterativeDesignController(transport, prompts_dir=Path(__file__).resolve().parents[2] / "prompts",
                                            budget=budget, llm_owned_research=True)
    output = tmp_path / "prospective-search"
    outcomes, errors = [], []
    def run():
        try:
            outcomes.append(run_prospective_fixture_search(controller, package, args["compilation"], source, output,
                plan_receipt_sha256=args["plan_receipt_sha256"], host_authority_sha256=host))
        except BaseException as exc:
            errors.append(exc)
    worker = Thread(target=run, daemon=True)
    worker.start()
    requested = set()
    replies = [
        {"action":"submit_candidate", "experiment":json.dumps({"estimator_id":"linear_regularized",
            "objective":"mse","feature_cols":["x"],"params":{"alpha":1}}), "reason":None,
            "recommended_bundle_id":None, "missing_signals":None},
        {"action":"measure_baseline","experiment":json.dumps({"rule_id":"constant_median"}),"reason":None,
            "recommended_bundle_id":None,"missing_signals":None},
        {"action":"finish_search_for_assessment","experiment":None,"reason":"Measured fixture has exact comparator; request a separate freeze.",
            "recommended_bundle_id":None,"missing_signals":None},
    ]
    deadline = monotonic() + 30
    finish_folder = None
    while worker.is_alive() and monotonic() < deadline:
        for path in mailbox.glob("*/request.json"):
            if path in requested:
                continue
            request = json.loads(path.read_bytes())
            index = len(requested)
            requested.add(path)
            if index == 2:
                finish_folder = path.parent
            write_atomic_bytes(path.parent / "response.json", json_bytes({"request_id":request["request_id"],
                "request_sha256":request["request_sha256"],"raw_response":json.dumps(replies[index])}))
        sleep(.01)
    worker.join(.1)
    assert not worker.is_alive()
    if errors:
        raise errors[0]
    assert outcomes[0]["status"] == "search_completed_for_assessment"
    state = json.loads((output / "orchestration_state.json").read_bytes())
    args.update(search_state=state, search_state_sha256=canonical_sha256(state))
    evidence = {"finish_request_json": (finish_folder / "request.json").read_bytes(),
                "finish_response_json": (finish_folder / "response.json").read_bytes(),
                "finish_diagnostic_json": (finish_folder / "diagnostic.json").read_bytes(),
                "expected_host_authority_sha256": host, "expected_model":"gpt-6.2-astra", "expected_effort":"ultra"}
    verified = verify_prospective_search_finish(state=state, request_json=evidence["finish_request_json"],
        response_json=evidence["finish_response_json"], diagnostic_json=evidence["finish_diagnostic_json"],
        expected_host_authority_sha256=host, expected_model="gpt-6.2-astra", expected_effort="ultra")
    monkeypatch.setattr(judge, "evaluate_synthetic_confirmation", _no)
    monkeypatch.setattr(judge, "evaluate_synthetic_holdout", _no)
    with pytest.raises(ValueError, match="finish relay records"):
        assessment.FixtureAssessmentCoordinator(**args)
    for changes in ({"expected_host_authority_sha256":"d"*64}, {"expected_model":"another-model"},
                    {"expected_effort":"high"}, {"finish_response_json":b"{}"}, {"finish_diagnostic_json":b"{}"},
                    {"finish_request_json":b"{}"}):
        with pytest.raises(ValueError):
            assessment.FixtureAssessmentCoordinator(**args, **(evidence | changes))
    downgraded = deepcopy(state)
    downgraded.pop("prospective_assessment_search")
    with pytest.raises(ValueError, match="downgraded"):
        assessment.FixtureAssessmentCoordinator(**(args | {"search_state":downgraded,
                                                        "search_state_sha256":canonical_sha256(downgraded)}))
    assert not args["output_dir"].exists()
    instance = assessment.FixtureAssessmentCoordinator(**args, **evidence)
    admission = json.loads((args["output_dir"] / "admission.json").read_bytes())
    assert admission["prospective_search_finish_sha256"] == verified
    assert admission["assessment_host_authority_sha256"] == host
    packet = instance.freeze_packet()
    original = build_freeze_choice(state, authority_sha256=args["compilation"].authority_sha256,
        recipe_sha256=canonical_sha256(args["compilation"].recipe), comparison_rule_id="constant_median")
    assert packet.digest() != original.digest()
    raw = _choice("freeze_for_confirmation", packet.candidate_ids[0], packet.baseline_ids[0])
    with pytest.raises(ValueError, match="exact app-authored"):
        instance.freeze(raw, request_sha256=original.digest())
    result = instance.freeze(raw, request_sha256=packet.digest())
    assert result["status"] == "frozen"
    binding = json.loads((args["output_dir"] / "freeze_binding.json").read_bytes())
    assert binding["model_decision"]["prospective_search_finish_sha256"] == verified
    assert binding["baseline_selection"]["prospective_search_finish_sha256"] == verified
