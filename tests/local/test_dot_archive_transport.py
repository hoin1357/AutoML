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
