"""Synthetic exact archive mailbox, no source acquisition or official scoring."""
from copy import deepcopy
import json
from threading import Thread
from time import monotonic,sleep

import pytest
from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.broker.context import RoleContext
from harness.broker.dot_archive_planning_transport import DotArchivePlanningTransport
from harness.broker.dot_archive_research_transport import DotArchiveResearchTransport
from harness.broker.dot_transport import DotAgentMailboxTransport,DotDevMailboxTransport
from harness.model_lab.declarative_archive_plan import build_archive_admission_role_context,verify_archive_admission_evidence
from test_studio_archive_fixture_e2e import _descriptor_doc,_plan_doc,_GOAL

_PIN="a"*64

def planning(path,**updates):
    return DotArchivePlanningTransport(path,**{"descriptor":_descriptor_doc(),"accepted_goal":_GOAL,
        "archive_planning_authority_sha256":_PIN,"model":"gpt-6.2-astra","reasoning_effort":"ultra",
        "max_calls":12,"max_seconds":10,"max_response_bytes":32768,**updates})

def reply(relay,mailbox,answers,*,wire_mutate=None):
    result=[];seen=set();requests=[]
    worker=Thread(target=lambda:result.append(relay.run()),daemon=True);worker.start()
    until=monotonic()+12
    while worker.is_alive() and monotonic()<until:
        for path in mailbox.glob("*/request.json"):
            if path in seen:continue
            assert len(seen)<len(answers),"Unexpected role replay"
            req=json.loads(path.read_bytes());raw=answers[len(seen)]
            raw=raw if type(raw) is str else json.dumps(raw)
            envelope={"request_id":req["request_id"],"request_sha256":req["request_sha256"],"raw_response":raw}
            if wire_mutate:wire_mutate(envelope)
            seen.add(path);requests.append(path)
            write_atomic_bytes(path.parent/"response.json",json_bytes(envelope))
        sleep(.01)
    worker.join(12)
    assert not worker.is_alive() and len(result)==1
    return result[0],requests

def test_archive_planning_recovery_exact_evidence_and_original_deadline(tmp_path):
    mailbox=tmp_path/"mail";deadline=monotonic()+10
    relay=planning(mailbox,deadline_monotonic=deadline,calls_already_spent=1)
    original={"action":"propose","plan":_plan_doc(),"reason":"Use documented retrospective date cohorts."}
    bad=deepcopy(original);bad["plan"]["search_windows"][0]["train_cutoff"]="2020-01-01"
    result,paths=reply(relay,mailbox,["{",bad,original])
    assert result.status=="plan_accepted" and result.calls_consumed==3 and result.remaining_calls==8
    assert relay.deadline_monotonic==deadline
    assert [a.reason for a in result.attempts[:2]]==["invalid_archive_plan_schema","archive_window_outside_coverage"]
    assert result.evidence.proposal.plan.model_dump(mode="json")==original["plan"]
    for path,attempt in zip(paths,result.attempts):
        req=json.loads(path.read_bytes());payload=json.loads(req["messages"][1][1])
        assert req["relay_scope"]=="archive_planning_only"
        assert payload["plan_attempt_ordinal"]==attempt.ordinal
        assert _PIN not in req["agent_message"]
        assert attempt.request_file_sha256==sha256(path.read_bytes())
        assert attempt.response_file_sha256==sha256((path.parent/"response.json").read_bytes())
        assert attempt.diagnostic_file_sha256==sha256((path.parent/"diagnostic.json").read_bytes())
        diag=json.loads((path.parent/"diagnostic.json").read_bytes())
        assert diag["provider_verified"] is False and diag["source_access_authorized"] is False
        assert diag["actual_model"] is None and diag["cost"] is None
    with pytest.raises(ValueError):relay.run()

@pytest.mark.parametrize("answer,mutate",[
    ("{}",lambda envelope:envelope.update(request_sha256="0"*64)),
    ({"action":"defer","plan":None,"reason":"Read https://example.invalid/source."},None),
])
def test_archive_planning_boundary_or_unbound_reply_stops(tmp_path,answer,mutate):
    result,paths=reply(planning(tmp_path/"mail"),tmp_path/"mail",[answer],wire_mutate=mutate)
    assert result.status in {"boundary_violation","transport_failed"} and len(paths)==1

def test_archive_reserves_downstream_calls_and_other_relays_cannot_dispatch(tmp_path):
    relay=planning(tmp_path/"mail",max_calls=6)
    assert relay.run().status=="research_budget_exhausted" and not list((tmp_path/"mail").iterdir())
    role=build_archive_admission_role_context(descriptor=_descriptor_doc(),accepted_goal=_GOAL)
    generic=DotAgentMailboxTransport(tmp_path/"generic",model="gpt-6.2-astra",reasoning_effort="ultra",dev_only=True)
    assert generic.send(role).status=="unsupported"
    dev=DotDevMailboxTransport(tmp_path/"dev",model="gpt-6.2-astra",reasoning_effort="ultra",dev_only=True,
        max_calls=3,max_seconds=3,max_response_bytes=4096)
    assert dev.send(role).status=="unsupported" and not list((tmp_path/"dev").iterdir())

def test_archive_research_order_and_exact_wire_bound_to_role(tmp_path):
    def role(name,schema):
        return RoleContext((("system","Only return the documented confirmation."),("user",'{"locked":true}')),name,schema,
            '{"type":"object","properties":{"action":{"const":"confirm"}},"required":["action"],"additionalProperties":false}')
    def research(path):
        return DotArchiveResearchTransport(path,archive_research_authority_sha256=_PIN,model="gpt-6.2-astra",
            reasoning_effort="ultra",max_calls=6,max_seconds=10,max_response_bytes=4096,deadline_monotonic=monotonic()+9)
    # A direct Search or prefinal cannot bypass consultation and ontology.
    forbidden=research(tmp_path/"forbidden")
    assert forbidden.send(role("model_design","ArchiveSearchTurn")).status=="unsupported"
    assert not list((tmp_path/"forbidden").iterdir())
    relay=research(tmp_path/"research")
    packet=role("consultation","ArchiveConsultationChoice")
    result=[];worker=Thread(target=lambda:result.append(relay.send(packet)),daemon=True);worker.start()
    until=monotonic()+3
    while not list((tmp_path/"research").glob("*/request.json")) and monotonic()<until:sleep(.01)
    path=next((tmp_path/"research").glob("*/request.json"));req=json.loads(path.read_bytes())
    assert req["relay_scope"]=="archive_research_only" and req["archive_research_authority_sha256"]==_PIN
    raw='{"action":"confirm"}'
    write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":req["request_id"],
        "request_sha256":req["request_sha256"],"raw_response":raw}))
    worker.join(3);assert result[0].status=="completed"
    assert relay.relay_evidence(packet,raw)==tuple((path.parent/key).read_bytes() for key in ("request.json","response.json","diagnostic.json"))
    # A repeated consultation cannot consume another call or replace the record.
    assert relay.send(packet).status=="unsupported"
    assert relay.calls_consumed==1

def test_archive_bound_scope_json_rejection_retries_only_fresh_same_phase(tmp_path):
    relay=DotArchiveResearchTransport(tmp_path/"research",archive_research_authority_sha256=_PIN,model="gpt-6.2-astra",
        reasoning_effort="ultra",max_calls=8,max_seconds=10,max_response_bytes=4096,deadline_monotonic=monotonic()+9)
    seen=set()
    def packet(ordinal):
        return RoleContext((("system","Only return locked scope confirmation."),
            ("user",json.dumps({"scope_lock_attempt_ordinal":ordinal}))),"consultation","ArchiveConsultationChoice",
            '{"type":"object","properties":{"action":{"const":"confirm"}},"required":["action"],"additionalProperties":false}')
    def settle(ctx,answer):
        result=[];worker=Thread(target=lambda:result.append(relay.send(ctx)),daemon=True);worker.start()
        until=monotonic()+3;path=None
        while path is None and monotonic()<until:
            path=next((p for p in (tmp_path/"research").glob("*/request.json") if p not in seen),None)
            if path is None:sleep(.01)
        assert path is not None
        seen.add(path);req=json.loads(path.read_bytes())
        write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":req["request_id"],
            "request_sha256":req["request_sha256"],"raw_response":answer}))
        worker.join(3);assert not worker.is_alive()
        return result[0],path
    invalid=packet(1);res,path=settle(invalid,"{")
    assert res.status=="rejected" and relay.lock_rejection=="invalid_json"
    assert relay.relay_evidence(invalid,None)[1]==(path.parent/"response.json").read_bytes()
    recovered=packet(2);res,path=settle(recovered,'{"action":"confirm"}')
    assert res.status=="completed" and relay.lock_rejection is None and relay.calls_consumed==2
    assert relay.relay_evidence(recovered,res.output)[1]==(path.parent/"response.json").read_bytes()
    assert relay.send(packet(3)).status=="unsupported"
    assert relay.calls_consumed==2 and len(seen)==2


def _one_day_capacity_fixture(*,fmt='iso-day',documented_one=True,single_day_key=False):
    """Invented documentary facts and explicit plan; no observed data."""
    doc=_descriptor_doc();p=_plan_doc(clock_format=fmt)
    doc['clock_format']=fmt
    if fmt=='local-timestamp-calendar-day':doc['columns'][0]['data_type']='timestamp'
    if documented_one:
        doc['observation_description']='One invented observation is documented for each represented calendar day.'
        doc['documented_row_grain']={'kind':'one_observation_per_date','description':'Invented one-observation-per-day evidence.'}
    if single_day_key:
        doc['documented_grain_keys']=[['observed_date']]
        p['grain_columns']=['observed_date']
    bad=deepcopy(p)
    bad['search_windows'][0].update(train_cutoff='2031-01-02',validation_start='2031-01-02',validation_end='2031-01-03')
    return doc,p,bad


@pytest.mark.parametrize('fmt,documented_one,single_day_key,impossible', [
    ('iso-day',True,False,True),('dmy-slash-day',True,False,True),
    ('local-timestamp-calendar-day',True,True,True),
    ('iso-day',False,True,True),('dmy-slash-day',False,True,True),
    ('local-timestamp-calendar-day',False,True,False),
    ('iso-day',False,False,False),
])
def test_only_proven_day_capacity_limits_are_applied(fmt,documented_one,single_day_key,impossible):
    from harness.model_lab.declarative_archive_plan import (
        ArchivePublisherDescriptor,ArchiveChronologyPlan,ArchivePlanRejected,validate_archive_plan_against_descriptor,
    )
    doc,valid,bad=_one_day_capacity_fixture(fmt=fmt,documented_one=documented_one,single_day_key=single_day_key)
    reviewed=ArchivePublisherDescriptor.model_validate(doc)
    assert validate_archive_plan_against_descriptor(ArchiveChronologyPlan.model_validate(valid),reviewed).clock_format==fmt
    candidate=ArchiveChronologyPlan.model_validate(bad) # chronological and schema-valid
    if impossible:
        with pytest.raises(ArchivePlanRejected,match='archive_window_capacity_impossible'):
            validate_archive_plan_against_descriptor(candidate,reviewed)
    else:
        # Multiple observations per printed day are possible, including full
        # timestamp grain keys. Never infer one row per day or reject merely
        # because the date field is used to group partition membership.
        assert validate_archive_plan_against_descriptor(candidate,reviewed)==candidate


@pytest.mark.parametrize('which', ['train','validation','confirmation','final'])
def test_each_one_day_bound_uses_unchanged_kernel_minimum(which):
    from datetime import date,timedelta
    from harness.model_lab.declarative_archive_plan import (
        ArchivePublisherDescriptor,ArchiveChronologyPlan,ArchivePlanRejected,validate_archive_plan_against_descriptor,
    )
    from harness.model_lab.declarative_temporal_partition import MIN_TRAINING_ROWS,MIN_VALIDATION_ROWS,MIN_CONFIRMATION_ROWS
    doc,p,_=_one_day_capacity_fixture()
    reviewed=ArchivePublisherDescriptor.model_validate(doc)
    boundary=date.fromisoformat(doc['observation_coverage']['start'])
    p['search_windows'][0]['train_cutoff']=(boundary+timedelta(days=MIN_TRAINING_ROWS)).isoformat()
    vstart=date.fromisoformat(p['search_windows'][0]['validation_start'])
    p['search_windows'][0]['validation_end']=(vstart+timedelta(days=MIN_VALIDATION_ROWS)).isoformat()
    cstart=date.fromisoformat(p['confirmation_start']);p['confirmation_end']=(cstart+timedelta(days=MIN_CONFIRMATION_ROWS)).isoformat()
    fend=date.fromisoformat(p['final_end']);p['final_start']=(fend-timedelta(days=MIN_VALIDATION_ROWS)).isoformat()
    # The upper bound exactly equals the minimum; accept without claiming
    # density or a guaranteed actual row count in any interval.
    assert validate_archive_plan_against_descriptor(ArchiveChronologyPlan.model_validate(p),reviewed)
    bad=deepcopy(p)
    if which=='train':bad['search_windows'][0]['train_cutoff']=(boundary+timedelta(days=MIN_TRAINING_ROWS-1)).isoformat()
    elif which=='validation':bad['search_windows'][0]['validation_end']=(vstart+timedelta(days=MIN_VALIDATION_ROWS-1)).isoformat()
    elif which=='confirmation':bad['confirmation_end']=(cstart+timedelta(days=MIN_CONFIRMATION_ROWS-1)).isoformat()
    else:bad['final_start']=(fend-timedelta(days=MIN_VALIDATION_ROWS-1)).isoformat()
    with pytest.raises(ArchivePlanRejected,match='archive_window_capacity_impossible'):
        validate_archive_plan_against_descriptor(ArchiveChronologyPlan.model_validate(bad),reviewed)


def test_prebody_exact_capacity_recovery_uses_role_correction(tmp_path):
    from jsonschema import Draft202012Validator
    doc,valid,bad=_one_day_capacity_fixture()
    bad['rationale']='Invented distinct rejected rationale not carried to retry.'
    rejected={'action':'propose','plan':bad,'reason':'Invented first explicit plan.'}
    corrected={'action':'propose','plan':valid,'reason':'Invented corrected chronological window choice.'}
    path=tmp_path/'capacity';relay=planning(path,descriptor=doc);deadline=relay.deadline_monotonic
    result,paths=reply(relay,path,[rejected,corrected])
    assert result.status=='plan_accepted' and result.calls_consumed==2 and result.remaining_calls==10
    assert relay.deadline_monotonic==deadline
    assert [a.status for a in result.attempts]==['rejected','accepted']
    assert result.attempts[0].reason=='archive_window_capacity_impossible'
    first,second=map(lambda p:json.loads(p.read_bytes()),paths)
    assert Draft202012Validator(json.loads(first['schema_json'])).is_valid(rejected)
    assert first['schema_json']==second['schema_json']
    payload=json.loads(second['messages'][1][1])
    assert payload['publisher_descriptor']==doc and payload['accepted_goal']==_GOAL
    assert payload['previous_validation_error']['reason']=='archive_window_capacity_impossible'
    assert payload['previous_validation_error']['approved_scope_unchanged'] is True
    assert 'only an upper bound, not a row count' in payload['previous_validation_error']['guidance']
    assert bad['rationale'] not in second['agent_message']
    assert result.evidence.proposal.model_dump(mode='json')==corrected
    assert result.evidence.receipt['previous_validation_error']=='archive_window_capacity_impossible'
    assert result.source_access_authorized is False and result.official_evaluation_authorized is False


@pytest.mark.parametrize('named,max_calls,expected', [(True,7,'research_budget_exhausted'),(True,8,'plan_accepted'),(False,7,'plan_accepted')])
def test_exact_named_comparator_postplan_budget_gate(tmp_path,named,max_calls,expected):
    p=_plan_doc()
    if not named:p['method'].update(comparison_rule_id=None,criterion_mode='absolute',max_score=5.0,min_gain=None)
    chosen={'action':'propose','plan':p,'reason':'Invented explicitly registered method.'}
    path=tmp_path/'budget';relay=planning(path,max_calls=max_calls)
    result,paths=reply(relay,path,[chosen])
    assert result.status==expected and len(paths)==1 and result.remaining_calls==max_calls-1
    assert result.source_access_authorized is False
    if expected=='research_budget_exhausted':
        assert result.evidence is None and not result.ready_for_admission_review
        assert result.attempts[0].reason=='research_budget_exhausted'
    else:
        assert result.ready_for_admission_review and result.evidence.proposal.model_dump(mode='json')==chosen
