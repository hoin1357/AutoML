"""Billing boundaries use scripted transport data, never credentials or a live provider."""

import json
from hashlib import sha256
from pathlib import Path
import subprocess

import pytest

from harness import pipeline, studio_worker as worker
from harness._artifact_io import read_json
from harness._llm_usage import settled_usage
from harness.broker import RoleContext, TransportResult
from harness.broker.codex_transport import CodexEphemeralTransport
from harness.broker.transport import observe_attempts, send_attempt
from scripts import research_checks as checks
from test_step5_run_pipeline import design_context
from test_studio_worker import _project, _research_service


pytestmark = pytest.mark.local_contract
CONTEXT = RoleContext((("user", "do-not-persist"),), "consultation", "ConsultationStep", "{}")


def _session(path, send, *, seconds=30):
    class Live:
        live = True

    adapter = Live()
    adapter.send = send
    return worker._Session(path, dict(message="", max_tokens=None, max_seconds=seconds),
                           adapter, {"tokens": 0, "status": "running"})


def test_early_cancellation_neither_sends_nor_records_a_phantom_call(tmp_path):
    (tmp_path / "cancel").touch()
    session = _session(tmp_path, lambda _: pytest.fail("request must not be sent"))
    observed = []
    with observe_attempts(lambda *a: observed.append(a)), pytest.raises(worker._Stopped):
        send_attempt(session, CONTEXT)
    assert not observed and session.state["tokens"] == 0 and "llm_calls" not in session.state


def test_late_cancellation_settles_exactly_once_before_stop(tmp_path):
    def cancel(_):
        state = read_json(tmp_path / "state.json")
        assert state["llm_in_flight"] and state["llm_receipt"]["transport_status"] == "pending"
        assert state["tokens"] == 0 and state["llm_calls"] == 1
        (tmp_path / "cancel").touch()
        return TransportResult("completed", "sensitive-reply", provider_request_id="thread123",
                               input_tokens=85, output_tokens=16, cached_input_tokens=70, reasoning_output_tokens=9)

    session = _session(tmp_path, cancel)
    summary = dict(stages={}, llm_usage=dict(total=pipeline._empty_usage(), by_schema={}))
    with pytest.raises(worker._Stopped, match="중단"), pipeline._stage(summary, "intake", tmp_path / "02"):
        send_attempt(session, CONTEXT)
    state = read_json(tmp_path / "state.json")
    row, = map(json.loads, (tmp_path / "llm_attempts.jsonl").read_bytes().splitlines())
    assert settled_usage(state, [row])
    assert row["transport_status"] == "completed" and row["provider_request_sha256"] == sha256(b"thread123").hexdigest()
    assert state["tokens"] == summary["llm_usage"]["total"]["tokens"] == 101
    assert not state["llm_in_flight"] and not state.get("usage_missing")
    for field in ("sensitive-reply", "do-not-persist", "thread123"):
        assert field not in json.dumps([row, state])


@pytest.mark.parametrize("failure", [
    TransportResult("timeout", input_tokens=15),
    TransportResult("unavailable", input_tokens=True, output_tokens=44),
    TransportResult("completed", "x", input_tokens=-1, output_tokens=33),
    TimeoutError(), OSError(),
])
def test_uncertain_attempt_never_authorizes_another_dispatch(tmp_path, failure):
    calls = []

    def send(_):
        calls.append(1)
        if isinstance(failure, BaseException):
            raise failure
        return failure

    session = _session(tmp_path, send)
    received = []
    with observe_attempts(lambda *a: received.append(a)):
        if isinstance(failure, TransportResult) and failure.status == "completed":
            send_attempt(session, CONTEXT)
        else:
            with pytest.raises(worker._Stopped, match="사용량"):
                send_attempt(session, CONTEXT)
        with pytest.raises(worker._Stopped, match="사용량"):
            send_attempt(session, CONTEXT)
    assert len(calls) == len(received) == 1
    result = received[0][1]
    assert result is not None and None in (result.input_tokens, result.output_tokens)
    state = read_json(tmp_path / "state.json")
    assert state["tokens"] == (result.input_tokens or 0) + (result.output_tokens or 0)
    assert state["usage_missing"] and not state["llm_in_flight"]
    details = {}
    checks.record_failure(tmp_path / "run", details)
    assert details["usage_missing"] and details["last_llm_call"]["transport_status"] == result.status


def test_native_dispatch_binds_role_to_project_without_sending_project_identity(tmp_path, monkeypatch):
    project = tmp_path / ("a" * 32)
    project.mkdir()
    (project / "run").mkdir()

    def invoke(command, **options):
        assert project.name not in options["input"]
        assert 'model_reasoning_effort="low"' in command
        Path(command[command.index("--output-last-message") + 1]).write_text("{}", encoding="utf8")
        events = [dict(type="thread.started", thread_id="native-test-id"),
                  dict(type="turn.completed", usage=dict(input_tokens=9, output_tokens=2))]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    session = worker._Session(project, dict(id=project.name, message="", max_tokens=None, max_seconds=30),
                              CodexEphemeralTransport("test-model", reasoning_effort="high"), {"tokens": 0})
    summary = dict(stages={}, llm_usage=dict(total=pipeline._empty_usage(), by_schema={}))
    with pipeline._stage(summary, "intake", project / "run/02"):
        send_attempt(session, CONTEXT)
    row, = map(json.loads, (project / "run/llm_attempts.jsonl").read_bytes().splitlines())
    checks._check_dispatch([row], project.name, "test-model")
    assert row["role"] == "consultation" and row["dispatch"]["requested_effort"] == "low"
    assert row["provider_request_sha256"] == sha256(b"native-test-id").hexdigest()
    for invalid in (dict(row, dispatch=None), dict(row, provider_request_sha256=None)):
        with pytest.raises(ValueError, match="dispatch receipt"):
            checks._check_dispatch([invalid], project.name, "test-model")
    with pytest.raises(ValueError, match="dispatch receipt"):
        checks._check_dispatch([row], "b" * 32, "test-model")


def test_killed_during_send_stays_reserved_for_manual_and_automatic_resume(tmp_path):
    def kill(_):
        raise SystemExit

    session = _session(tmp_path, kill)
    with pytest.raises(SystemExit):
        send_attempt(session, CONTEXT)
    state = read_json(tmp_path / "state.json")
    assert state["llm_in_flight"] and not settled_usage(state, [])
    with pytest.raises(worker._Stopped, match="사용량"):
        session.send(CONTEXT)


def test_retry_wait_honors_time_and_cancellation(tmp_path, monkeypatch):
    session = _session(tmp_path, None, seconds=8)
    waits = []

    def cancel(t):
        waits.append(t)
        (tmp_path / "cancel").touch()

    monkeypatch.setattr(worker, "sleep", cancel)
    with pytest.raises(worker._BudgetExhausted):
        session.wait_before_retry(15)
    assert not waits
    with pytest.raises(worker._Stopped, match="중단"):
        session.wait_before_retry(3)
    assert waits == [0.2]


@pytest.mark.parametrize("partial", [True, False])
def test_cli_timeout_recovers_only_already_reported_usage(monkeypatch, partial):
    def invoke(command, **options):
        events = [dict(type="thread.started", thread_id="safe-id")]
        if partial:
            events.append(dict(type="turn.completed", usage=dict(input_tokens=17, output_tokens=8)))
        data = "\n".join(map(json.dumps, events)) + '\n{"type":'
        raise subprocess.TimeoutExpired(command, 1, output=data.encode("utf8"))

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    monkeypatch.setattr("harness.broker.codex_transport.subprocess.run", invoke)
    result = CodexEphemeralTransport("test-model").send(CONTEXT)
    assert result.status == "timeout" and result.provider_request_id == "safe-id" and result.output is None
    assert (result.input_tokens, result.output_tokens) == ((17, 8) if partial else (None, None))


def test_usage_validator_rejects_mismatch_duplicate_and_unknown_even_with_same_total(tmp_path):
    row = dict(call=1, schema="step", stage="intake", transport_status="completed",
               input_tokens=1, output_tokens=1, provider_request_sha256="a"*64)
    state = dict(tokens=2, llm_calls=1)
    assert settled_usage(state, [row])
    assert not settled_usage(dict(state, llm_in_flight=True), [row])
    assert not settled_usage(dict(state, tokens=4, llm_calls=2), [row, dict(row, call=2)])
    assert not settled_usage(state, [dict(row, call=2)])
    assert not settled_usage(state, [dict(row, input_tokens=None, output_tokens=2)])
    (tmp_path / "llm_attempts.jsonl").write_text(json.dumps(row), encoding="utf8")
    item = dict(calls=1, tokens=2, errors=[], unknown_usage=0)
    checks._check_usage(tmp_path, dict(state, tokens=3), item)
    assert item["errors"] == ["Incomplete LLM usage evidence."]


def test_validator_tracks_only_a_verified_team_budget_fallback():
    research = dict(requested_mode="team", mode="guided", fallback="opening_budget")
    state = dict(budget=dict(research_mode="team"), research=research)
    item = dict(mode="team")
    checks._research_mode(state, dict(research=research), item)
    assert item["effective_mode"] == "guided" and item["mode_fallback"] == "opening_budget"
    for key, value in (("fallback", None), ("requested_mode", "legacy"), ("mode", "legacy")):
        changed = {**research, key: value}
        with pytest.raises(ValueError, match="research mode"):
            checks._research_mode(dict(state, research=changed), dict(research=changed), item)


@pytest.mark.parametrize("search_only", [False, True])
def test_validator_accepts_an_evidenced_rule_and_rejects_substitution(tmp_path, monkeypatch, search_only):
    from scripts.validate_research import Case

    meta = dict(_project(tmp_path), provider="codex-cli", model="fake-model", research_mode="guided",
                search_only=search_only, public_research=False, max_tokens=100000)
    worker.atomic_json(tmp_path / "meta.json", meta)
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    service = _research_service()
    monkeypatch.setattr(worker, "_transport", lambda settings: service)
    replies = iter(["아침 7시에 최대 3건을 점검합니다.", "수락"])

    def answer(_):
        index = read_json(tmp_path / "state.json")["turn"]
        worker.atomic_json(tmp_path / f"reply-{index}.json", {"text": next(replies)})

    monkeypatch.setattr(worker, "sleep", answer)
    assert worker.run(tmp_path, {}) == 0
    run = tmp_path / "run"
    case = Case(id="rule", run=str(run), expect=dict(status="search_only" if search_only else "deploy_rule"))
    item = dict(errors=[])
    checks.check_study(run, case, item, tmp_path)
    assert not item["errors"] and item["selected_rule"] and item["confirmations"] == 0
    result_path = run / "07_design_run/design_result.json"
    design = read_json(result_path)
    design["rule_recommendation"]["eligible_rule"] = "tampered"
    worker.atomic_json(result_path, design)
    with pytest.raises(ValueError, match="qualified rule"):
        checks.check_study(run, case, dict(errors=[]), tmp_path)


def test_rule_audit_preserves_legacy_identical_receipts_and_rejects_drift(tmp_path):
    legacy = {"eligible_rule": "constant_median", "primary_metric": "mae", "primary_score": 1.5,
              "metrics": {"mae": 1.5}, "development_sha256": "d" * 64}
    args = (tmp_path, None, {}, {}, {}, legacy)
    assert checks._committed_rule_matches(*args, dict(legacy))
    for changed in ({"eligible_rule": "constant_mean"}, {"development_sha256": "c" * 64}):
        assert not checks._committed_rule_matches(*args, {**legacy, **changed})


def test_named_rule_audit_checks_both_role_choice_and_frozen_measurements_without_a_score(tmp_path, monkeypatch):
    from types import SimpleNamespace

    policy = {"comparison_rule_id": "constant_mean", "allowed_fallback_rule_ids": ["constant_median"]}
    agreement_sha256 = "a" * 64
    development_sha256 = "d" * 64
    monkeypatch.setattr(checks, "load_design_package", lambda _: SimpleNamespace(
        decision_terms={"rule_policy": policy}, agreement_sha256=agreement_sha256,
    ))
    accepted = {"version": "studio-explicit-rule.v2", "comparison_rule_id": "constant_mean",
                "recommended_rule_id": "constant_median", "strongest_baseline": "constant_mean",
                "agreement_sha256": agreement_sha256, "policy_sha256": checks.canonical_sha256(policy),
                "development_sha256": development_sha256, "primary_metric": "mae",
                "comparison_search_score": 1.25, "selected_search_score": 1.5, "reason": "Verified Search."}
    measurements = {
        "eligible_rule": "constant_median", "comparison_rule_id": "constant_mean", "primary_metric": "mae",
        "primary_score": 1.5, "strongest_baseline": "constant_mean", "strongest_baseline_score": 1.25,
        "strongest_baseline_metrics": {"mae": 1.25}, "development_sha256": development_sha256,
    }
    proposed = {**measurements, "metrics": {"mae": 1.5}, "choice_evidence": {
        "version": "studio-explicit-rule.v2", "agreement_sha256": agreement_sha256,
        "policy_sha256": checks.canonical_sha256(policy), "comparison_rule_id": "constant_mean",
        "comparison_score": 1.25, "eligible_rules": {"constant_median": 1.5}, "primary_metric": "mae",
    }}
    frozen = {**measurements, "rule_choice": accepted, "metrics": {"mae": 1.5, "rmse": 2.0}}
    state = {"rule_choice": accepted, "research": {"decision": {"action": "deploy_rule", "source": "researcher"}}}
    result = {"rule_choice": accepted, "stop_rationale": accepted["reason"]}
    summary = {"rule_choice": accepted}
    args = (tmp_path, SimpleNamespace(task="regression"), summary, state, result, proposed)
    assert checks._committed_rule_matches(*args, frozen)
    assert checks._committed_rule_matches(tmp_path, args[1], {}, state, result, proposed, frozen)
    assert not checks._committed_rule_matches(
        tmp_path, args[1], {"rule_choice": None}, state, result, proposed, frozen,
    )
    for changed in (
        {"rule_choice": {**accepted, "recommended_rule_id": "unapproved"}},
        {"rule_choice": {**accepted, "agreement_sha256": "b" * 64}},
        {"rule_choice": {**accepted, "comparison_search_score": 2.5}},
        {"development_sha256": "c" * 64},
        {"strongest_baseline": "constant_median"},
        {"metrics": {"rmse": 2.0}},
        {"metrics": {"mae": 4.0}},
    ):
        assert not checks._committed_rule_matches(*args, {**frozen, **changed})
    # Agreement binding is not established merely by repeating the same fake hash
    # in every published choice field and its Search envelope.
    altered = {**accepted, "agreement_sha256": "b" * 64}
    stale = {**proposed, "choice_evidence": {**proposed["choice_evidence"], "agreement_sha256": "b" * 64}}
    assert not checks._committed_rule_matches(
        tmp_path, args[1], {"rule_choice": altered}, {**state, "rule_choice": altered},
        {**result, "rule_choice": altered}, stale, {**frozen, "rule_choice": altered},
    )
