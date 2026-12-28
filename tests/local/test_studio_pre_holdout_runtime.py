"""Studio's pre-assessment ledger and report-only recovery, with no private data."""
import json
from types import SimpleNamespace

import pytest

from harness import pipeline, report_recovery
from harness._artifact_io import read_json
from harness.broker.transport import TransportResult
from harness.model_lab import referee
from harness.model_lab.orchestration.journal import atomic_json

pytestmark = pytest.mark.local_contract
ID = "candidate-" + "a" * 24
BOUND, SOURCE, HOLDOUT = ("a" * 64, "b" * 64, "c" * 64)
SKIP = {"status": "skipped", "reason": "pre_holdout_decision_deferred"}


def choice(action, ident=ID):
    return {"action": action, "candidate_id": ident, "reason": "Use only the existing frozen candidate."}


class Session:
    live = True

    def __init__(self, raw, *, settled=True, exhausted=False):
        self.raw = raw
        self.settled = settled
        self.exhausted = exhausted
        self.calls = []

    def send(self, context):
        self.calls.append(context)
        if self.raw is None:
            return TransportResult("timeout", input_tokens=32, output_tokens=0)
        return TransportResult("completed", json.dumps(self.raw),
                               input_tokens=32, output_tokens=32 if self.settled else None)

    def remaining(self):
        if self.exhausted:
            error = RuntimeError()
            error.host_stop = True
            error.budget_status = "token_budget_exhausted"
            raise error

    def check_cancel(self):
        return None


def summary(output):
    return {"schema_version": "pipeline-summary.v1", "output_dir": str(output), "status": "running",
            "llm_usage": {"total": pipeline._empty_usage(), "by_schema": {}}, "stages": {}}


@pytest.mark.parametrize("raw,settled,exhausted,allowed,status", [
    (choice("evaluate_frozen"), True, False, True, "completed"),
    (choice("hold"), True, False, False, "completed"),
    (choice("report"), True, False, False, "completed"),
    (choice("separate_study"), True, False, False, "completed"),
    (choice("evaluate_frozen", "candidate-" + "8" * 24), True, False, False, "invalid_decision"),
    (choice("evaluate_frozen"), False, False, False, "usage_unconfirmed"),
    (choice("evaluate_frozen"), True, True, False, "token_budget_exhausted"),
])
def test_only_verified_exact_next_action_may_unlock_the_scorer(tmp_path, raw, settled, exhausted, allowed, status):
    record = summary(tmp_path)
    session = Session(raw, settled=settled, exhausted=exhausted)
    assert pipeline._pre_holdout_choice(tmp_path, record, session, ID, BOUND) is allowed
    assert [call.role for call in session.calls] == ["pre_holdout_decision"]
    assert record["llm_usage"]["total"]["calls"] == 1
    assert record["stages"]["holdout"]["status"] == "pending"
    receipt = read_json(tmp_path / "pipeline_summary.json")["pre_holdout_decision"]
    assert receipt["status"] == status and receipt["binding_sha256"] == BOUND
    assert ("decision" in receipt) == (status == "completed")
    assert not (tmp_path / "holdout.json").exists()


def test_bound_candidate_uses_confirmation_manifest_not_holdout(tmp_path, monkeypatch):
    ready = {"contract_id": "fixed-contract", "holdout_sha256": HOLDOUT, "bundle_id": ID,
             "source_sha256": SOURCE}
    atomic_json(tmp_path / "ready_for_holdout.json", ready)
    report = {"stage": "confirmation", "status": "QUALIFIED", "deployment_recommendation": "deploy_ml",
              "confirmation": {"passed": True, "evaluated": True}}
    files = {"candidate_pipeline.py": SOURCE}
    manifest_sha256 = "3" * 64
    opened = []

    def open_run(folder, *, check_engine=False):
        opened.append(folder.name)
        assert check_engine is True
        return files, manifest_sha256

    def snapshot(folder, observed, name):
        assert folder.name == "confirmation" and observed is files
        if name == "recipe.json":
            return json.dumps(ready)
        assert name == "report.json"
        return json.dumps(report)

    monkeypatch.setattr(referee, "_open_run", open_run)
    monkeypatch.setattr(referee, "_snapshot", snapshot)
    original = pipeline._bound_holdout_candidate(tmp_path, ID, "fixed-contract", HOLDOUT, verify_confirmation=True)
    assert original != manifest_sha256 and opened == ["confirmation"]
    manifest_sha256 = "4" * 64
    assert pipeline._bound_holdout_candidate(tmp_path, ID, "fixed-contract", HOLDOUT, verify_confirmation=True) != original
    report["confirmation"]["passed"] = False
    with pytest.raises(ValueError, match="verified Confirmation"):
        pipeline._bound_holdout_candidate(tmp_path, ID, "fixed-contract", HOLDOUT, verify_confirmation=True)
    with pytest.raises(ValueError, match="locked pipeline"):
        pipeline._bound_holdout_candidate(tmp_path, ID, "wrong-contract", HOLDOUT, verify_confirmation=True)


@pytest.mark.parametrize("status,choice_action,unsettled", [
    ("pending", None, True), ("completed", "hold", False),
    ("completed", "evaluate_frozen", False), ("usage_unconfirmed", None, True),
])
def test_recovery_before_scorer_never_recalls_role_refits_or_scores(tmp_path, monkeypatch, status, choice_action, unsettled):
    def fail(*args, **kwargs):
        pytest.fail("Report-only recovery may not request or claim an assessment.")

    def frozen_binding(run, candidate, contract, holdout, *, verify_confirmation):
        assert candidate == ID and holdout == HOLDOUT and verify_confirmation
        return BOUND

    out = tmp_path / "run"
    (out / "07_design_run").mkdir(parents=True)
    (out / "05_splits").mkdir()
    atomic_json(out / "05_splits/execution_contract.json", {"contract_id": "fixed-contract", "holdout_sha256": HOLDOUT})
    atomic_json(out / "07_design_run/design_result.json", {"status": "ready_for_holdout", "selected_bundle_id": ID})
    record = summary(out)
    record["stages"] = {
        "design_run": {"status": "completed", "outcome": "ready_for_holdout", "report_inputs": "verified"},
        "holdout": {"status": "pending"}, "pre_holdout_decision": {"status": "running"},
    }
    record["pre_holdout_decision"] = {"schema_version": "studio-pre-holdout-receipt.v1", "status": status,
                                      "candidate_id": ID, "binding_sha256": BOUND}
    if choice_action is not None:
        pipeline._pre_holdout_choice(out, record, Session(choice(choice_action)), ID, BOUND)
    else:
        atomic_json(out / "pipeline_summary.json", record)
    monkeypatch.setattr(pipeline, "_bound_holdout_candidate", frozen_binding)
    monkeypatch.setattr(pipeline, "_finish_pipeline", lambda _, summary, status, *a, **k: (summary, status))
    monkeypatch.setattr(report_recovery, "report_inputs", lambda *args: "verified")
    monkeypatch.setattr(referee, "recover_holdout_receipt", fail)
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", fail)
    tokens = record["llm_usage"]["total"]["known_tokens"]
    recovered, outcome = report_recovery.recover_report(out, tokens, unsettled_advice=unsettled)
    assert outcome == "holdout_deferred" and recovered["holdout"] == SKIP
    assert recovered["deployment_recommendation"] is None
    assert not (out / "07_design_run/confirmation/holdout.json").exists()


@pytest.mark.parametrize("transport_flag", [None, False, True])
@pytest.mark.parametrize("raw,count", [
    (choice("hold"), 0),
    (None, 0),
    (choice("evaluate_frozen"), 1),
])
def test_app_policy_controls_real_scorer_dispatch_not_transport(tmp_path, monkeypatch, transport_flag, raw, count):
    calls = []

    def opened(run, candidate, contract, holdout, *, verify_confirmation):
        assert (run, candidate, contract, holdout) == (tmp_path, ID, "fixed-contract", HOLDOUT)
        assert verify_confirmation is True
        return BOUND

    def score(folder, _path):
        assert folder == tmp_path / "confirmation"
        calls.append(folder)
        return {"status": "OFFICIAL_HOLDOUT_SCORED", "deployment_recommendation": "deploy_ml"}

    monkeypatch.setattr(pipeline, "_bound_holdout_candidate", opened)
    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", score)
    session = Session(raw)
    if transport_flag is not None:
        session.requires_pre_holdout_decision = transport_flag
    record = summary(tmp_path)
    design = {"status": "ready_for_holdout", "selected_bundle_id": ID}
    contract = SimpleNamespace(contract_id="fixed-contract")
    partition = SimpleNamespace(holdout_sha256=HOLDOUT, holdout_path=tmp_path / "never-open.csv", metadata={})
    status, chose = pipeline._run_holdout(
        tmp_path, record, session, tmp_path, design, contract, partition, evaluate_holdout=True,
        llm_owned_research=True, recipe_path=None, development_path=None, package=None,
    )
    assert chose is True
    assert len(session.calls) == 1 and len(calls) == count
    assert status == ("deploy_ml" if count else "holdout_deferred")
    assert record["holdout"]["status"] == ("OFFICIAL_HOLDOUT_SCORED" if count else "skipped")


@pytest.mark.parametrize("status", ["ready_for_holdout", "deploy_rule"])
def test_live_non_studio_path_cannot_take_frozen_or_named_rule_final_score(tmp_path, monkeypatch, status):
    def fail(*args, **kwargs):
        pytest.fail("An unsupported live execution path cannot dispatch an official scorer.")

    monkeypatch.setattr(referee, "freeze_and_evaluate_holdout", fail)
    record = summary(tmp_path)
    session = Session(choice("evaluate_frozen"))
    session.requires_pre_holdout_decision = session.requires_explicit_rule_choice = True
    args = (tmp_path, record, session, tmp_path, {"status": status}, None, None)
    with pytest.raises(ValueError, match="Studio.*--skip-holdout"):
        pipeline._run_holdout(*args, evaluate_holdout=True, llm_owned_research=False,
                              recipe_path=None, development_path=None, package=None)
    _, required = pipeline._run_holdout(*args, evaluate_holdout=False, llm_owned_research=False,
                                        recipe_path=None, development_path=None, package=None)
    assert not session.calls and required is False
    assert record["holdout"] == {"status": "skipped", "reason": "disabled"}


def test_bounded_dot_dev_pipeline_rejects_any_official_external_or_resumed_study_before_intake(tmp_path):
    from harness.broker.dot_transport import DotDevMailboxTransport
    from harness.model_lab.orchestration import DesignBudget

    transport = DotDevMailboxTransport(
        tmp_path / "mailbox", model="fixture-agent", reasoning_effort="medium", dev_only=True,
        max_calls=24, max_seconds=120, max_response_bytes=100_000,
    )
    options = dict(
        data=tmp_path / "never-read-development.csv", output_dir=tmp_path / "run",
        service_client=transport, customer_client=lambda _: "unused",
        evaluate_holdout=False, llm_owned_research=True, no_public_data=True,
        design_budget=DesignBudget(search_only=True),
    )
    for change in (
        {"evaluate_holdout": True}, {"holdout": tmp_path / "never-read-holdout.csv"},
        {"holdout_sha256": "a" * 64}, {"config": {"holdout_sha256": "a" * 64}},
        {"llm_owned_research": False}, {"no_public_data": False},
        {"design_budget": DesignBudget(search_only=False)}, {"design_budget": None},
        {"ontology_options": {"approved_local_tables": [{"path": "never-read.csv"}]}},
        {"agreement": {}}, {"sources": {"other": "never-read.csv"}},
    ):
        with pytest.raises(ValueError, match="Dot DEV"):
            pipeline.run_pipeline(**{**options, **change})
    assert transport.remaining_calls == 24 and not list((tmp_path / "mailbox").iterdir())
    assert not (tmp_path / "run").exists()
    transport.consultation_prefix = {}
    with pytest.raises(ValueError, match="fresh"):
        pipeline.run_pipeline(**options)
    record = summary(tmp_path)
    with pytest.raises(ValueError, match="Dot DEV"):
        pipeline._run_holdout(tmp_path, record, transport, tmp_path, {"status": "ready_for_holdout"},
                              None, None, evaluate_holdout=True, llm_owned_research=True,
                              recipe_path=None, development_path=None, package=None)
