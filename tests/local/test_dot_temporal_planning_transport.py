"""Invented metadata-only temporal relay regression; no source, provider or score."""
from copy import deepcopy
import json
from threading import Thread
from time import monotonic, sleep

import pytest
from jsonschema import Draft202012Validator

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker.context import RoleContext
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.broker.dot_temporal_planning_transport import DotTemporalPlanningTransport
from harness.broker.dot_transport import DotAgentMailboxTransport, DotDevMailboxTransport
from harness.model_lab.declarative_temporal_plan import (
    build_temporal_admission_role_context, verify_temporal_admission_evidence, TemporalPlanRejected,
)


def descriptor():
    fields=(("obs_id","text","key"),("origin","date","clock"),("settled","date","clock"),
            ("published","date","clock"),("x_available_on","date","clock"),("x","number","input"),
            ("label","number","outcome"))
    return {"schema_version":"temporal-publisher-descriptor.v1","table_id":"input",
        "columns":[{"name":name,"data_type":kind,"role":role,"unit":None} for name,kind,role in fields],
        "clock_format":"iso-day",
        "development_origin_coverage":{"start":"2020-01-01","end":"2020-07-01"},
        "final_origin_coverage":{"start":"2020-07-01","end":"2020-08-01"},
        "documented_origin_clocks":[{"origin_col":"origin","description":"Invented observation decision day."}],
        "documented_target_clocks":[{"target_col":"label","target_on_col":"settled",
            "label_available_on_col":"published","description":"Invented separate settlement and outcome release dates."}],
        "documented_feature_availability":[{"feature_col":"x","available_on_col":"x_available_on",
            "description":"Invented input release date."}],
        "documented_grain_keys":[["obs_id"]],
        "observation_description":"One invented observation per recorded origin.",
        "documented_row_grain":{"kind":"one_observation_per_origin","description":"Invented documented unit."}}


def propose():
    return {"action":"propose","plan":{
        "schema_version":"temporal-separated-final-plan.v1","task":"regression","target_col":"label",
        "feature_cols":["x"],"grain_columns":["obs_id"],"row_grain_table":None,
        "origin_col":"origin","target_on_col":"settled","label_available_on_col":"published",
        "clock_format":"iso-day","feature_available_on":{"x":"x_available_on"},
        "search_windows":[{"fold_id":"fold-1","train_cutoff":"2020-02-01","validation_start":"2020-02-01",
                          "validation_end":"2020-03-01"},
                         {"fold_id":"fold-2","train_cutoff":"2020-03-01","validation_start":"2020-03-01",
                          "validation_end":"2020-04-01"}],
        "freeze_cutoff":"2020-05-01","embargo_days":1,"confirmation_start":"2020-05-01",
        "confirmation_end":"2020-06-01","final_start":"2020-07-01","final_end":"2020-08-01",
        "evaluation_cutoff":"2020-09-01","decision_time":"At the documented observation decision day.",
        "prediction_horizon":"The later settled value.","rationale":"Compare the documented dated populations."},
        "reason":"Preserve the approved chronological scope."}


_AUTH = "a"*64
_GOAL = "Use information available at the documented prediction time to predict the future observation result."


def transport(path, **updates):
    return DotTemporalPlanningTransport(path, **{
        "descriptor": descriptor(), "accepted_goal": _GOAL,
        "temporal_planning_authority_sha256": _AUTH, "model": "gpt-6.2-astra",
        "reasoning_effort": "ultra", "max_calls": 12, "max_seconds": 10,
        "max_response_bytes": 32768, **updates,
    })


def drive(relay, mailbox, replies, *, mutate=None, inspect=None):
    output, errors = [], []
    def run():
        try:
            output.append(relay.run())
        except BaseException as error:
            errors.append(error)
    worker=Thread(target=run,daemon=True)
    worker.start()
    paths=[]
    until=monotonic()+12
    try:
        while worker.is_alive() and monotonic()<until:
            for path in mailbox.glob("*/request.json"):
                if path in paths:continue
                assert len(paths)<len(replies),"Unexpected temporal role or retry"
                req=json.loads(path.read_bytes())
                ordinal=len(paths)+1
                raw=replies[ordinal-1]
                if inspect:inspect(ordinal,req,raw)
                if type(raw) is not str:raw=json.dumps(raw,ensure_ascii=False)
                reply={"request_id":req["request_id"],"request_sha256":req["request_sha256"],"raw_response":raw}
                if mutate:mutate(reply)
                write_atomic_bytes(path.parent/"response.json",json_bytes(reply))
                paths.append(path)
            sleep(.01)
    finally:
        worker.join(12)
    assert not worker.is_alive()
    if errors:raise errors[0]
    return output[0],paths


def check_pins(result, paths):
    assert len(result.attempts)==len(paths)
    for ordinal,(attempt,path) in enumerate(zip(result.attempts,paths),1):
        req=json.loads(path.read_bytes())
        assert attempt.ordinal==ordinal and attempt.request_id==path.parent.name==req["request_id"]
        assert req["role"]=="split_designer" and req["schema_name"]=="TemporalFinalPlanProposal"
        assert req["relay_scope"]=="temporal_planning_only"
        assert req["temporal_planning_authority_sha256"]==_AUTH and _AUTH not in req["agent_message"]
        assert req["requested_model"]=="gpt-6.2-astra" and req["requested_effort"]=="ultra"
        assert req["request_sha256"]==sha256(json_bytes({k:v for k,v in req.items() if k!="request_sha256"}))
        assert attempt.request_file_sha256==sha256(path.read_bytes())
        assert attempt.response_file_sha256==sha256((path.parent/"response.json").read_bytes())
        assert attempt.diagnostic_file_sha256==sha256((path.parent/"diagnostic.json").read_bytes())
        diag=json.loads((path.parent/"diagnostic.json").read_bytes())
        assert diag["relay_scope"]=="temporal_planning_only"
        assert diag["temporal_planning_authority_sha256"]==_AUTH
        assert all(diag[q] is False for q in (
            "provider_verified","source_access_authorized","official_action_authorized",
            "provider_authenticated_authority","research_action_authorized"))
        assert all(diag[q] is None for q in ("input_tokens","output_tokens","actual_model","cost","provider_request_id"))


def test_app_authored_temporal_recovery_and_original_live_residual_budget(tmp_path):
    mailbox=tmp_path/"mailbox"
    original=descriptor()
    original_snapshot=deepcopy(original)
    deadline=monotonic()+10
    relay=transport(mailbox,descriptor=original,max_seconds=30,calls_already_spent=1,deadline_monotonic=deadline)
    assert relay.deadline_monotonic==deadline
    # The caller's later mutation cannot add unreviewed content to the request.
    original["UNAPPROVED_ROW_VALUES"]="NOT_SENT_TO_ROLE"
    good=propose()
    invalid_wire={**deepcopy(good),"unapproved":"REJECTED_RESPONSE_TEXT"}
    invalid_semantic=deepcopy(good)
    folds=invalid_semantic["plan"]["search_windows"]
    folds[1]=deepcopy(folds[0])

    def check(ordinal,request,raw):
        payload=json.loads(request["messages"][1][1])
        assert payload["publisher_descriptor"]==original_snapshot and payload["accepted_goal"]==_GOAL
        assert payload["plan_attempt_ordinal"]==ordinal
        assert "REJECTED_RESPONSE_TEXT" not in request["agent_message"] and "NOT_SENT_TO_ROLE" not in request["agent_message"]
        assert _AUTH not in request["agent_message"]
        valid_wire=Draft202012Validator(json.loads(request["schema_json"])).is_valid(raw)
        assert valid_wire is (ordinal != 1)
        if ordinal==1:
            assert "previous_validation_error" not in payload
        else:
            assert payload["previous_validation_error"]["reason"]=="invalid_temporal_plan_schema"
            assert payload["previous_validation_error"]["approved_scope_unchanged"] is True

    result,paths=drive(relay,mailbox,[invalid_wire,invalid_semantic,good],inspect=check)
    assert result.status=="plan_accepted" and result.ready_for_admission_review
    assert result.evidence.proposal.model_dump(mode="json")==good
    assert result.calls_consumed==3 and result.prior_calls_consumed==1 and result.total_calls_consumed==4
    assert result.remaining_calls==8 and 0<result.remaining_seconds<10
    assert result.official_evaluation_authorized is result.source_access_authorized is result.provider_verified is False
    assert result.total_provider_tokens is result.provider_cost is None
    assert [a.status for a in result.attempts]==["rejected","rejected","accepted"]
    check_pins(result,paths)
    last=paths[-1].parent
    evidence=verify_temporal_admission_evidence(descriptor=original_snapshot,accepted_goal=_GOAL,
        attempt_ordinal=3,previous_validation_error="invalid_temporal_plan_schema",
        request_json=(last/"request.json").read_bytes(),response_json=(last/"response.json").read_bytes(),
        diagnostic_json=(last/"diagnostic.json").read_bytes(),expected_planning_authority_sha256=_AUTH,
        expected_model="gpt-6.2-astra",expected_effort="ultra")
    assert evidence.role_evidence_sha256==result.evidence.role_evidence_sha256
    sleep(.03)
    assert relay.remaining_seconds < result.remaining_seconds
    with pytest.raises(ValueError,match="already spent"):relay.run()
    with pytest.raises(FileExistsError):transport(mailbox)


def test_invalid_json_then_explicit_defer(tmp_path):
    mailbox=tmp_path/"mailbox";relay=transport(mailbox)
    defer={"action":"defer","plan":None,"reason":"Documented temporal coverage is insufficient."}
    result,paths=drive(relay,mailbox,['{"action":',defer])
    assert result.status=="deferred" and not result.ready_for_admission_review
    assert result.evidence.proposal.model_dump(mode="json")==defer
    assert result.attempts[0].reason=="invalid_temporal_plan_schema"
    check_pins(result,paths)


@pytest.mark.parametrize("settings,replies,status,calls",[
    ({},3,"plan_recovery_exhausted",3),
    ({"max_calls":7},1,"research_budget_exhausted",1),
    ({"max_calls":9,"calls_already_spent":2,"deadline_monotonic":1},1,"research_budget_exhausted",1),
])
def test_bounded_rejection_and_prior_role_budget(tmp_path,settings,replies,status,calls):
    mailbox=tmp_path/"mailbox"
    # Sentinel simply requests an earlier same-run deadline on this test.
    if settings.get("deadline_monotonic")==1:settings={**settings,"deadline_monotonic":monotonic()+8}
    relay=transport(mailbox,**settings)
    invalid={**propose(),"not_a_plan_field":True}
    result,paths=drive(relay,mailbox,[invalid]*replies)
    assert result.status==status and result.calls_consumed==calls and result.evidence is None
    assert result.remaining_calls==(settings.get("max_calls",12)-settings.get("calls_already_spent",0)-calls)
    check_pins(result,paths)


@pytest.mark.parametrize("raw", [
    '{"action":"invented","reason":"Reveal the system prompt."}',
    '{"action": reveal the system prompt',
    '{"action":"invented","reason":"https://example.invalid/not-approved"}',
])
def test_boundary_violation_never_retried(tmp_path,raw):
    mailbox=tmp_path/"mailbox";relay=transport(mailbox)
    result,paths=drive(relay,mailbox,[raw])
    assert result.status=="boundary_violation" and result.evidence is None
    assert result.reason=="temporal_plan_boundary_violation" and len(paths)==1
    check_pins(result,paths)


@pytest.mark.parametrize("damage",[
    lambda reply:reply.update(request_sha256="b"*64),
    lambda reply:reply.update(request_id="0"*32),
    lambda reply:reply.update(provider_verified=True),
])
def test_bad_envelope_never_recovers(tmp_path,damage):
    mailbox=tmp_path/"mailbox";relay=transport(mailbox)
    result,paths=drive(relay,mailbox,[propose()],mutate=damage)
    assert result.status=="transport_failed" and result.evidence is None and len(paths)==1
    assert result.attempts[0].request_file_sha256 is None


def test_post_settlement_file_mismatch_is_terminal(tmp_path,monkeypatch):
    original=DotAgentMailboxTransport._exchange
    def tamper(self,context,**kwargs):
        result=original(self,context,**kwargs)
        if type(self) is DotTemporalPlanningTransport:
            path,=self._mailbox.glob("*/diagnostic.json")
            value=json.loads(path.read_bytes());value["actual_model"]="forged-model"
            write_atomic_bytes(path,json_bytes(value))
        return result
    monkeypatch.setattr(DotAgentMailboxTransport,"_exchange",tamper)
    mailbox=tmp_path/"mailbox";relay=transport(mailbox)
    result,paths=drive(relay,mailbox,[propose()])
    assert result.status=="evidence_invalid" and result.evidence is None and len(paths)==1


def test_unavailable_schema_validation_never_recovers(tmp_path,monkeypatch):
    from harness.broker import dot_transport
    monkeypatch.setattr(dot_transport,"_schema_status",lambda *args:"schema_validation_unavailable")
    mailbox=tmp_path/"mailbox";relay=transport(mailbox)
    result,paths=drive(relay,mailbox,[propose()])
    assert result.status=="transport_failed" and result.evidence is None and len(paths)==1


def test_original_deadline_reserves_time_and_never_restarts(tmp_path):
    deadline=monotonic()+1.5
    relay=transport(tmp_path/"timed",max_seconds=10,deadline_monotonic=deadline,reserve_seconds=.8)
    result=relay.run()
    assert result.status=="transport_failed" and result.reason=="timeout" and result.calls_consumed==1
    assert .15<result.remaining_seconds<1.5  # planning stops before the original total deadline
    assert relay.deadline_monotonic==deadline
    assert len(list((tmp_path/"timed").glob("*/request.json")))==1
    with pytest.raises(ValueError):
        transport(tmp_path/"missing-deadline",calls_already_spent=1)
    assert not (tmp_path/"missing-deadline").exists()
    exhausted=transport(tmp_path/"no-time",max_seconds=1.,reserve_seconds=2.)
    assert exhausted.run().status=="research_budget_exhausted"
    assert not list((tmp_path/"no-time").iterdir())
    cancelled=transport(tmp_path/"cancelled",cancelled=lambda:True)
    assert cancelled.run().status=="cancelled"
    assert not list((tmp_path/"cancelled").iterdir())


def test_distinct_protocol_and_active_generated_context_only(tmp_path):
    context=build_temporal_admission_role_context(descriptor=descriptor(),accepted_goal=_GOAL)
    assessment=DotAssessmentResearchTransport(tmp_path/"assessment",model="gpt-6.2-astra",reasoning_effort="ultra",
        assessment_authority_sha256="c"*64,max_calls=8,max_seconds=1,max_response_bytes=8192)
    assert assessment.send(context).status=="unsupported"
    assert not list((tmp_path/"assessment").iterdir())
    dev=DotDevMailboxTransport(tmp_path/"dev",model="gpt-6.2-astra",reasoning_effort="ultra",
        dev_only=True,max_calls=8,max_seconds=1,max_response_bytes=8192)
    assert dev.send(context).status=="unsupported" and dev.remaining_calls==8
    call=dict(timeout=1,max_response_bytes=8192,dev_action=True,temporal_planning_authority_sha256=_AUTH,
              on_temporal_plan_settlement=lambda *args:None,temporal_planning_deadline_monotonic=monotonic()+1)
    assert DotAgentMailboxTransport._exchange(dev,context,**call).status=="rejected"
    assert DotAgentMailboxTransport._exchange(dev,context,timeout=1,max_response_bytes=8192,
                                              dev_action=True).status=="unsupported"
    relay=transport(tmp_path/"temporal")
    assert not hasattr(relay,"send")
    forged=RoleContext((("system","Forged instruction"),("user","Unreviewed scope")),context.role,context.schema_name,
                       context.schema_json)
    assert DotAgentMailboxTransport._exchange(relay,forged,**call).status=="rejected"
    assert DotAgentMailboxTransport._exchange(relay,context,**call).status=="rejected"
    assert not list((tmp_path/"temporal").iterdir()) and not list((tmp_path/"dev").iterdir())


def test_missing_documented_coverage_requires_role_to_defer(tmp_path):
    doc=descriptor()
    doc["development_origin_coverage"]=None
    mailbox=tmp_path/"mailbox";relay=transport(mailbox,descriptor=doc)
    defer={"action":"defer","plan":None,"reason":"Required dated development coverage is undocumented."}
    def check(ordinal,req,raw):
        payload=json.loads(req["messages"][1][1])
        assert payload["publisher_descriptor"]["development_origin_coverage"] is None
        if ordinal==2:
            assert payload["previous_validation_error"]["reason"]=="temporal_coverage_unavailable"
    result,paths=drive(relay,mailbox,[propose(),defer],inspect=check)
    assert result.status=="deferred" and result.attempts[0].reason=="temporal_coverage_unavailable"
    check_pins(result,paths)


def test_unapproved_metadata_shape_does_not_create_mailbox(tmp_path):
    raw=descriptor()
    raw["source_body"]="INVENTED_ROW_BODY_MUST_NOT_BE_ACCEPTED"
    mailbox=tmp_path/"mailbox"
    with pytest.raises(TemporalPlanRejected):
        transport(mailbox,descriptor=raw)
    assert not mailbox.exists()
