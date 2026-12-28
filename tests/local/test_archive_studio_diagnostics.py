"""Synthetic fixed diagnostics, no source or evaluation permission."""
import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.archive_progress import archive_freeze_failure_reason,public_archive_freeze_stop
from harness.broker.context import RoleContext
from harness.broker.dot_archive_research_transport import DotArchiveResearchTransport

_META={"assessment_mode":True,"archive_assessment":True,
       "execution_kind":"trusted_archive_assessment","provider":"dot-archive-research-mailbox"}
_PIN="a"*64
_PRIVATE="INVENTED_PRIVATE_ROW_43523"
_SCHEMA='{"type":"object","properties":{"action":{"const":"confirm"},"reason":{"type":"string"}},"required":["action","reason"],"additionalProperties":false}'


def _context(role,schema,ordinal):
    # Deliberately simple invented context for a wire-only transport test.
    return RoleContext((("system","Return only a JSON object matching the finite response schema."),
        ("user",json.dumps({"ordinal":ordinal}))),role,schema,_SCHEMA)


def _run(relay,mailbox,context,raw,seen,*,invalid_envelope=False):
    results=[]
    worker=Thread(target=lambda:results.append(relay.send(context)),daemon=True)
    worker.start()
    path=None;deadline=monotonic()+3
    while path is None and monotonic()<deadline:
        path=next((p for p in mailbox.glob("*/request.json") if p not in seen),None)
        if path is None:sleep(.01)
    assert path is not None
    seen.add(path)
    request=json.loads(path.read_bytes())
    write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":request["request_id"],
        "request_sha256":"0"*64 if invalid_envelope else request["request_sha256"],"raw_response":raw}))
    worker.join(5)
    assert not worker.is_alive() and len(results)==1
    return results[0]


@pytest.mark.parametrize("raw,bad_envelope,reason",[
    ('{',False,"archive_freeze_wire_invalid"),
    ('{"action":"unknown","reason":"INVENTED_PRIVATE_ROW_43523"}',False,"archive_freeze_wire_invalid"),
    ('{"action":"confirm","reason":"https://example.invalid/INVENTED_PRIVATE_ROW_43523"}',False,"archive_freeze_boundary_rejected"),
    ('{"action":"confirm","reason":"Invented safe fixture reply."}',True,"archive_freeze_transport_unsettled"),
])
def test_exact_freeze_mailbox_failure_is_projected_as_bounded_diagnostic(tmp_path,raw,bad_envelope,reason):
    mailbox=tmp_path/"mailbox"
    relay=DotArchiveResearchTransport(mailbox,archive_research_authority_sha256=_PIN,
        model="gpt-6.2-astra",reasoning_effort="ultra",max_calls=8,max_seconds=10,
        max_response_bytes=4096,deadline_monotonic=monotonic()+9)
    seen=set();valid='{"action":"confirm","reason":"Invented safe fixture reply."}'
    for n,(role,schema) in enumerate((("consultation","ArchiveConsultationChoice"),
            ("ontology","ArchiveOntologyChoice"),("model_design","ArchiveSearchTurn")),1):
        assert _run(relay,mailbox,_context(role,schema,n),valid,seen).status=="completed"
        assert relay.freeze_failure_reason is None
    freeze=_context("model_design","ArchiveFreezeChoice",4)
    output=_run(relay,mailbox,freeze,raw,seen,invalid_envelope=bad_envelope)
    assert output.status=="rejected" and output.output is None
    assert relay.freeze_failure_reason==reason
    assert relay.remaining_calls==0 and relay.calls_consumed==4
    # No new candidate, second freeze, or final decision follows a rejection.
    assert relay.send(freeze).status=="unsupported"
    assert relay.send(_context("pre_holdout_decision","ArchiveFinalChoice",5)).status=="unsupported"
    assert len(list(mailbox.glob("*/request.json")))==4
    research=SimpleNamespace(status="freeze_invalid",attempts=({"phase":"freeze","outcome":"stopped",
        "error":"archive_transport_failed","raw":raw},))
    code=archive_freeze_failure_reason(research,relay)
    assert code==reason
    view=studio._assessment_details(_META,{"status":"failed","assessment_stage":"freeze",
        "assessment_status":"freeze_invalid","assessment_reason":code,"raw_response":raw})
    assert (view["assessment_stage"],view["assessment_status"],view["assessment_reason"])==("freeze","freeze_invalid",reason)
    assert not view["assessment_verified"] and not view["report"] and not view["can_predict"] and not view["can_resume"]
    assert not view["official_evaluation"] and not view["official_evaluation_authorized"]
    assert _PRIVATE not in json.dumps(view) and "example.invalid" not in json.dumps(view)


@pytest.mark.parametrize("error,expected",[
    ("archive_invalid_choice","archive_freeze_choice_invalid"),
    ("archive_relay_evidence_invalid","archive_freeze_evidence_invalid"),
    ("archive_role_boundary_violation","archive_freeze_boundary_rejected"),
    (_PRIVATE,"archive_freeze_unverified"),
])
def test_controller_choice_errors_are_allowlisted_and_static_projection_unchanged(error,expected):
    research=SimpleNamespace(status="freeze_invalid",attempts=({"phase":"freeze","outcome":"stopped","error":error},))
    reason=archive_freeze_failure_reason(research,SimpleNamespace(freeze_failure_reason=None))
    assert reason==expected
    state={"status":"failed","assessment_stage":"freeze","assessment_status":"freeze_invalid",
           "assessment_reason":reason}
    view=studio._assessment_details(_META,state)
    assert view["assessment_reason"]==expected and _PRIVATE not in json.dumps(view)
    other=studio._assessment_details({"assessment_mode":True},state)
    assert other["assessment_reason"] is None
    # A fabricated diagnostic cannot create an authorization, rating or report.
    state["assessment_reason"]=_PRIVATE
    stop=public_archive_freeze_stop(state)
    assert stop["reason"]=="archive_freeze_unverified" and _PRIVATE not in json.dumps(stop)
    state["status"]="running"
    assert public_archive_freeze_stop(state) is None
