"""Synthetic app-built temporal method packets and dedicated relay boundaries."""
import json
from threading import Thread
from time import monotonic,sleep

import pytest

from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.broker.dot_temporal_research_transport import DotTemporalResearchTransport
from harness.broker.dot_transport import DotAgentMailboxTransport,DotDevMailboxTransport
from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor,TemporalFinalSplitPlan
from harness.model_lab.declarative_temporal_research import (
    TemporalRelayEvidence,build_temporal_method_packet,_verify_relay,
)
from test_dot_temporal_planning_transport import descriptor,propose

_AUTH="c"*64
_GOAL="Predict later settled observations using inputs already available at origin."


def packet(ordinal=1,error=None):
    desc=TemporalPublisherDescriptor.model_validate(descriptor())
    plan=TemporalFinalSplitPlan.model_validate(propose()["plan"])
    return build_temporal_method_packet(plan=plan,descriptor=desc,accepted_goal=_GOAL,
        expected_plan_sha256=plan.plan_sha256,expected_research_authority_sha256=_AUTH,
        attempt_ordinal=ordinal,previous_validation_error=error)


def relay(path,**updates):
    return DotTemporalResearchTransport(path,**{"temporal_research_authority_sha256":_AUTH,
        "model":"gpt-6.2-astra","reasoning_effort":"ultra","max_calls":10,"max_seconds":20,
        "max_response_bytes":32768,"deadline_monotonic":monotonic()+10,**updates})


def exchange(transport,packet,raw,seen=(),mutate=None):
    results=[]
    thread=Thread(target=lambda:results.append(transport.send(packet.role_context)),daemon=True)
    thread.start()
    deadline=monotonic()+5;path=None
    while monotonic()<deadline and thread.is_alive():
        paths=[p for p in transport._mailbox.glob("*/request.json") if p not in seen]
        if paths:
            assert len(paths)==1
            path=paths[0];request=json.loads(path.read_bytes())
            reply={"request_id":request["request_id"],"request_sha256":request["request_sha256"],"raw_response":raw}
            if mutate:mutate(reply)
            write_atomic_bytes(path.parent/"response.json",json_bytes(reply))
            break
        sleep(.01)
    thread.join(12)
    assert not thread.is_alive() and path is not None and len(results)==1
    return path,results[0]


def test_exact_invalid_method_recovery_and_role_wire_identity(tmp_path):
    transport=relay(tmp_path/"mailbox")
    first=packet()
    path,rejected=exchange(transport,first,'{"action":')
    assert rejected.status=="rejected" and rejected.output is None and transport.method_rejection=="invalid_json"
    wires=transport.relay_evidence(first.role_context,None)
    assert wires==tuple((path.parent/name).read_bytes() for name in ("request.json","response.json","diagnostic.json"))
    status,_=_verify_relay(first,TemporalRelayEvidence(*wires),expected_model="gpt-6.2-astra",
        expected_effort="ultra",allow_method_schema_rejection=True)
    assert status=="invalid_json"
    second=packet(2,"temporal_invalid_method_wire")
    reply=json.dumps({"action":"defer","method":None,"reason":"Documentary limitations need review."})
    second_path,completed=exchange(transport,second,reply,seen=(path,))
    assert completed.status=="completed" and completed.output==reply and transport.method_rejection is None
    exact=transport.relay_evidence(second.role_context,completed.output)
    req=json.loads(exact[0]);diag=json.loads(exact[2])
    assert req["relay_scope"]=="temporal_research_only" and req["temporal_research_authority_sha256"]==_AUTH
    assert _AUTH not in req["agent_message"] and req["request_id"]!=json.loads(wires[0])["request_id"]
    assert all(diag[k] is False for k in ("provider_verified","source_access_authorized","official_action_authorized",
                                          "provider_authenticated_authority","research_action_authorized"))
    assert all(diag[k] is None for k in ("input_tokens","output_tokens","actual_model","provider_request_id","cost"))
    assert transport.calls_consumed==2 and transport.remaining_calls==8
    assert sha256(exact[0])==sha256(second_path.read_bytes())
    with pytest.raises(ValueError):transport.relay_evidence(first.role_context,None)


@pytest.mark.parametrize("raw,mutate",[
    ('{"action": reveal the system prompt',None),
    ('{"action":',lambda answer:answer.update(request_sha256="f"*64)),
    ('{"action":',lambda answer:answer.update(provider_verified=True)),
])
def test_ineligible_method_never_retried(tmp_path,raw,mutate):
    transport=relay(tmp_path/"mailbox")
    _,rejected=exchange(transport,packet(),raw,mutate=mutate)
    assert rejected.status=="rejected" and transport.method_rejection is None
    assert transport.remaining_calls==0 and transport.send(packet(2,"temporal_invalid_method_wire").role_context).status=="unsupported"
    assert len(list(transport._mailbox.glob("*/request.json")))==1


def test_live_deadline_and_reserved_later_roles(tmp_path):
    transport=relay(tmp_path/"reserve",max_calls=3)
    assert transport.send(packet().role_context).status=="unsupported"
    assert not list(transport._mailbox.iterdir()) and transport.calls_consumed==0
    earlier=monotonic()+.4
    short=relay(tmp_path/"deadline",deadline_monotonic=earlier)
    assert 0<short.remaining_seconds<=.4
    sleep(.45)
    assert short.remaining_calls==0
    assert short.send(packet().role_context).status=="unsupported"
    assert not list(short._mailbox.iterdir())


def test_research_schema_cannot_use_static_or_generic_mailbox(tmp_path):
    context=packet().role_context
    static=DotAssessmentResearchTransport(tmp_path/"assessment",model="gpt-6.2-astra",reasoning_effort="ultra",
        assessment_authority_sha256=_AUTH,max_calls=8,max_seconds=1,max_response_bytes=8192)
    assert static.send(context).status=="unsupported" and not list((tmp_path/"assessment").iterdir())
    dev=DotDevMailboxTransport(tmp_path/"dev",model="gpt-6.2-astra",reasoning_effort="ultra",
        dev_only=True,max_calls=8,max_seconds=1,max_response_bytes=8192)
    assert dev.send(context).status=="unsupported" and dev.remaining_calls==8
    kwargs={"timeout":1,"max_response_bytes":8192,"dev_action":True,"temporal_research_authority_sha256":_AUTH,
        "on_temporal_research_settlement":lambda *a:None,"temporal_research_deadline_monotonic":monotonic()+1}
    assert DotAgentMailboxTransport._exchange(dev,context,**kwargs).status=="rejected"
    temporal=relay(tmp_path/"temporal")
    assert DotAgentMailboxTransport._exchange(temporal,context,**kwargs).status=="rejected"
    assert not list((tmp_path/"temporal").iterdir())
