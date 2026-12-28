"""Synthetic exchange only: no actual LLM call, source intake, fit or evaluation."""
from dataclasses import replace
import json
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker import RoleContext, TransportResult
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.broker.transport import is_dot_dev_runtime, send_attempt

_AUTH = "a" * 64
_SCHEMA = '{"type":"object","properties":{"action":{"type":"string","enum":["hold"]}},"required":["action"],"additionalProperties":false}'


def provider(path, **updates):
    options = dict(model="gpt-6.2-astra", reasoning_effort="ultra", assessment_authority_sha256=_AUTH,
        max_calls=3,max_seconds=5,max_response_bytes=1024)
    options.update(updates)
    return DotAssessmentResearchTransport(path, **options)


def context(role="model_design", schema="DeclarativeFreezeChoice"):
    return RoleContext((("system", "invented app request"), ("user", "invented research scope")), role, schema, _SCHEMA)


def _request(root, seen=()):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        paths = [p for p in root.glob("*/request.json") if p.parent.name not in seen]
        if len(paths) == 1:
            return paths[0], json.loads(paths[0].read_bytes())
        sleep(.01)
    raise AssertionError("No fresh relay request")


def _exchange(transport, mailbox, role, seen=(), *, mutate=None, sender=None, raw='{"action":"hold"}'):
    results = []
    thread = Thread(target=lambda: results.append((sender or transport.send)(role)))
    thread.start()
    try:
        path, req = _request(mailbox, seen)
        response = {"request_id":req["request_id"],"request_sha256":req["request_sha256"],"raw_response":raw}
        if mutate:
            mutate(response)
        write_atomic_bytes(path.parent / "response.json", json_bytes(response))
    finally:
        thread.join(6)
    assert not thread.is_alive()
    return path, req, results[0], json.loads((path.parent / "diagnostic.json").read_bytes())


@pytest.mark.parametrize("role,schema", [("ontology_preview","OntologyOverview"), ("consultation","ConsultationStep"),
    ("ontology","OntologyProposal"), ("split_designer","FinalSplitPlanProposal"), ("ontology_search_eda","SearchEDATurn"),
    ("model_design","DeclarativeDevDesignTurn"), ("model_design","DeclarativeAssessmentSearchTurn"), ("model_design","DeclarativeFreezeChoice"),
    ("pre_holdout_decision","DeclarativeFinalChoice"), ("customer_report","ReportNarrative")])
def test_exact_research_protocol_pair_and_raw_intent_unknown_usage(tmp_path, role, schema):
    mailbox = tmp_path / "assessment-mailbox"; transport = provider(mailbox)
    ctx = context(role, schema)
    _, req, result, diag = _exchange(transport, mailbox, ctx)
    digest = req.pop("request_sha256")
    assert digest == sha256(json_bytes(req))
    assert req["assessment_authority_sha256"] == _AUTH and req["relay_scope"] == "assessment_research_only"
    assert req["messages"] == [list(m) for m in ctx.messages]
    assert _AUTH not in req["agent_message"] and req["requested_model"] == "gpt-6.2-astra" and req["requested_effort"] == "ultra"
    assert result == TransportResult("completed",'{"action":"hold"}')
    assert diag["research_response_eligible"] is True and "dev_response_eligible" not in diag
    assert all(diag[key] is False for key in ("provider_verified","official_action_authorized","source_access_authorized", "provider_authenticated_authority","research_action_authorized"))
    assert all(diag[key] is None for key in ("actual_model","provider_request_id","input_tokens","output_tokens","cost"))
    assert transport.remaining_calls == 2 and not is_dot_dev_runtime(transport)
    spec = transport.run_spec()
    assert spec["usage_accounting"] == "unknown" and spec["research_only"] is True and spec["cost"] is None
    assert spec["execution_kind"] == "trusted_declarative_assessment"


@pytest.mark.parametrize("role,schema", [("split_designer","SplitPlanProposal"),("model_design","CandidateDesignTurn"),
    ("model_design","ModelDesignProposal"),("pre_holdout_decision","PreHoldoutDecision"),("evaluator","EvaluationProposal"),
    ("ontology_prediction","PredictionReview"),("customer_simulator","CustomerTurn"),("consultation","DeclarativeFinalChoice"),
    ("customer_report","EvaluationProposal"),("pre_holdout_decision","DeclarativeFreezeChoice")])
def test_role_and_schema_mismatch_rejected_before_request(tmp_path, role, schema):
    transport = provider(tmp_path / "mailbox")
    assert transport.send(context(role,schema)).status == "unsupported"
    assert transport.remaining_calls == 3 and not list((tmp_path / "mailbox").iterdir())


@pytest.mark.parametrize("damage", ["wrong_digest","forged_provider","forged_source","oversize","invalid_json","wrong_schema"])
def test_invalid_or_unknown_response_never_replayed(tmp_path, damage):
    mailbox = tmp_path/"mailbox"; transport = provider(mailbox)
    raw = '{"action":"hold"}'
    def mutate(response):
        if damage == "wrong_digest": response["request_sha256"] = "b" * 64
        elif damage == "forged_provider": response["input_tokens"] = 0
        elif damage == "forged_source": response["official_access_authorized"] = True
    if damage == "oversize": raw = json.dumps({"action":"x"*2048})
    elif damage == "invalid_json": raw = '{"action":"hold","action":"hold"}'
    elif damage == "wrong_schema": raw = '{"action":"evaluate_frozen"}'
    _, _, result, diag = _exchange(transport, mailbox, context(), mutate=mutate, raw=raw)
    assert result.status == "rejected" and result.output is None and diag["research_response_eligible"] is False
    assert not diag["official_action_authorized"] and not diag["source_access_authorized"]
    assert transport.remaining_calls == 0 and transport.send(context()).status == "unsupported"
    assert len(list(mailbox.glob("*/request.json"))) == 1


def test_stock_model_design_usage_guard_remains_unchanged(tmp_path):
    mailbox = tmp_path/"mailbox"; transport = provider(mailbox)
    _, _, result, diag = _exchange(transport, mailbox, context(), sender=lambda ctx: send_attempt(transport,ctx))
    # The future dedicated authorized assessment host must have its own narrow
    # research-only admission path; no implicit permission from this class.
    assert diag["research_response_eligible"] is True
    assert not is_dot_dev_runtime(transport) and result.status == "usage_unconfirmed" and result.output is None


def test_finite_call_deadline_cancel_and_fresh_directory(tmp_path):
    mailbox = tmp_path/"mailbox"; transport = provider(mailbox, max_calls=2)
    path, *_ = _exchange(transport,mailbox,context())
    _exchange(transport,mailbox,context("pre_holdout_decision","DeclarativeFinalChoice"),[path.parent.name])
    assert transport.remaining_calls == 0 and transport.send(context()).status == "unsupported"
    with pytest.raises(FileExistsError): provider(mailbox)
    short = provider(tmp_path/"short",max_seconds=.05)
    assert short.send(context()).status == "timeout" and short.remaining_calls == 0
    cancel = Event(); interrupted = provider(tmp_path/"cancel",cancelled=cancel.is_set)
    results=[]; thread=Thread(target=lambda: results.append(interrupted.send(context())))
    thread.start()
    try: _request(tmp_path/"cancel"); cancel.set()
    finally: thread.join(6)
    assert results[0].status == "unavailable" and interrupted.remaining_calls == 0


@pytest.mark.parametrize("change", [{"model":"codex-default"},{"model":"sk-example"},{"reasoning_effort":"invalid"},
    {"assessment_authority_sha256":"bad"},{"max_calls":25},{"max_calls":True},{"max_seconds":1801},
    {"max_seconds":float("inf")},{"max_response_bytes":1023},{"max_response_bytes":True}])
def test_constructor_explicit_bounded_settings(tmp_path, change):
    with pytest.raises(ValueError): provider(tmp_path/"mailbox",**change)
    assert not (tmp_path/"mailbox").exists()


def test_reject_nontext_and_oversize_request_before_debit(tmp_path):
    transport = provider(tmp_path/"mailbox")
    for bad in (replace(context(), messages=(("tool", "arbitrary"),)), replace(context(), messages=(([], "invalid"),)),
                replace(context(), messages=(("user", "x"*2_000_001),)), replace(context(), timeout_seconds=float("nan")),
                replace(context(), schema_json="")):
        assert transport.send(bad).status == "unsupported"
    assert transport.remaining_calls == 3 and not list((tmp_path/"mailbox").iterdir())
