"""Actual original Studio with invented typed connector replies only."""
from dataclasses import asdict,replace
import json
from time import monotonic,sleep
from uuid import uuid4

import pytest

from harness._artifact_io import sha256,json_bytes,write_atomic_bytes
from harness.recovery_host_runtime import build_recovery_studio_host,PendingCheckpoint,RecoveryHostCheckpointPort
from harness.recovery_host_relay import HostRequest
from harness.recovery_connector_adapter import PrivateCheckpointScopeEvidence,checkpoint_pin_sha256,native_metadata_sha256
from test_recovery_host_runtime import _setup,_client,_start
import test_studio_recovery_checkpoint_e2e as fixture
import test_studio_equivalence_native_e2e as single

_AUTH=sha256(b"invented fixture checkpoint authorization, not real ACL")
_SCOPE=sha256(b"invented separate private scope review")


def _prepare(tmp_path):
    reg,card,cfg,fake,kwargs=_setup(tmp_path)
    host=build_recovery_studio_host(**kwargs)
    staging=tmp_path/"invented-operator-stage";staging.mkdir(mode=0o700)
    port=RecoveryHostCheckpointPort(host,pin=fake.pin(),creation_result=fake.creation,
                                   staging_directory=staging,expected_authorization_sha256=_AUTH)
    return host,reg,card,cfg,fake,kwargs,staging,port


def _pending(port):
    deadline=monotonic()+15
    while monotonic()<deadline:
        pending=port.pending()
        if pending is not None:return pending
        sleep(.02)
    raise AssertionError("No original pending gate")


def _scope(fake,metadata):
    pin=fake.pin()
    return PrivateCheckpointScopeEvidence(review_id=uuid4().hex,pin_sha256=checkpoint_pin_sha256(pin),
             content_file_id=f"synthetic-{pin.version}",native_metadata_sha256=native_metadata_sha256(metadata),
             authorization_sha256=_AUTH,current_scope_sha256=_SCOPE,evidence_kind="invented_fixture",
             scope="owner_private_checkpoint_only")


def _begin(port,pending,fake,**extra):
    pin=fake.pin();metadata=fake.metadata
    args=dict(prior_current_read=fake.native_read(pin.read_args()),native_metadata=metadata,
              scope_evidence=_scope(fake,metadata))
    return HostRequest.read(port.begin(pending,**(args|extra)))


def _dispatch(port,pending,fake,staging):
    assert PendingCheckpoint.read(asdict(pending))==pending
    replace_request=_begin(port,pending,fake)
    assert replace_request.step=="replace" and replace_request.expected_current_version==pending.expected_version
    from pathlib import Path
    path=Path(replace_request.file)
    assert path.parent.parent==staging and path.name==fake.basename
    raw=fake.native_replace(replace_request.args)
    read_request=HostRequest.read(port.accept_result(replace_request.result_bytes(raw)))
    assert read_request.step=="read" and read_request.nonce==replace_request.nonce
    accepted=port.accept_result(read_request.result_bytes(fake.native_read(read_request.args)))
    assert accepted==port.pin==fake.pin() and port.state=="idle"
    assert fake.calls==list(range(accepted.version))
    return accepted,read_request


@pytest.mark.parametrize("prebody",[True,False])
def test_only_original_live_gate_drives_source_intake_and_closed(tmp_path,prebody):
    host,reg,card,cfg,fake,kwargs,staging,port=_prepare(tmp_path)
    assert port.pending() is None and fake.version==0
    with _client(host,kwargs["token"]) as c:
        pid,_,_=_start(c)
        pending=_pending(port)
        assert pending.project_id==pid and pending.phase=="source" and pending.source_binding_sha256==card.base.source.binding_sha256
        _dispatch(port,pending,fake,staging)
        root=host.runtime.private_root/pid
        seen=set();terminal_sent=False;intake_done=False
        deadline=monotonic()+25
        while monotonic()<deadline:
            for f in (root/"mailbox").glob("*/request.json"):
                if f in seen:continue
                req=json.loads(f.read_bytes());phase=req["native_phase"]
                if prebody:
                    assert phase=="outer"
                    answer=dict(action="defer",plan=None,reason="Invented explicit metadata-only defer.")
                    terminal_sent=True
                elif phase=="consultation":
                    assert intake_done
                    answer=dict(action="defer",scope=None,reason="Invented explicit consultation defer.")
                    terminal_sent=True
                else:
                    assert phase in ("outer","inner")
                    answer=single._answer(req,card.base)
                write_atomic_bytes(f.with_name("response.json"),json_bytes(dict(request_id=req["request_id"],
                                   request_sha256=req["request_sha256"],raw_response=json.dumps(answer))))
                seen.add(f)
            if terminal_sent:break
            next_pending=port.pending()
            if next_pending is not None:
                assert not prebody and next_pending.phase=="intake_committed" and not intake_done
                _dispatch(port,next_pending,fake,staging)
                intake_done=True
            sleep(.02)
        assert terminal_sent
        close=_pending(port);assert close.phase=="closed"
        done,last_request=_dispatch(port,close,fake,staging)
        phases=["source","closed"] if prebody else ["source","intake_committed","closed"]
        assert [e.phase for e in fake.journal.events]==phases
        observed=() if prebody else fake.journal.events[1].observed_content_sha256
        assert fake.journal.events[-1].observed_content_sha256==observed and done.version==len(phases)
        assert fixture._counts(reg)==([0,0,0] if prebody else [1,0,0])
        # The old complete native-result frame never becomes a new operation.
        with pytest.raises(ValueError):port.accept_result(last_request.result_bytes(fake.native_read(last_request.args)))
        assert port.state=="blocked" and fake.version==len(phases)


@pytest.mark.parametrize("mutation",["wrong_phase","wrong_project","wrong_source","wrong_version","wrong_acl","wrong_metadata","wrong_read"])
def test_mismatched_original_gate_or_external_review_never_dispatches(tmp_path,mutation):
    host,reg,card,cfg,fake,kwargs,staging,port=_prepare(tmp_path)
    with _client(host,kwargs["token"]) as c:
        pid,_,_=_start(c)
        pending=_pending(port)
        args={}
        if mutation=="wrong_phase":pending=replace(pending,phase="closed")
        elif mutation=="wrong_project":pending=replace(pending,project_id="f"*32)
        elif mutation=="wrong_source":pending=replace(pending,source_binding_sha256="f"*64)
        elif mutation=="wrong_version":pending=replace(pending,expected_version=pending.expected_version+1)
        elif mutation=="wrong_acl":args["scope_evidence"]=replace(_scope(fake,fake.metadata),authorization_sha256="f"*64)
        elif mutation=="wrong_metadata":args["native_metadata"]=fake.metadata|{"file_id":"synthetic-unrelated"}
        elif mutation=="wrong_read":
            read=fake.native_read(fake.pin().read_args())
            read["structuredContent"]["results"][0]["warnings"]=["clipped"]
            args["prior_current_read"]=read
        with pytest.raises(ValueError):_begin(port,pending,fake,**args)
        assert port.state=="blocked" and not fake.calls and fixture._counts(reg)==[0,0,0]
        assert not list((host.runtime.private_root/pid/"checkpoint").glob("*.claim"))
        assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success


@pytest.mark.parametrize("fault",["ambiguous_native_result","cancel_after_replace"])
def test_uncertain_external_write_never_acknowledges_or_retries(tmp_path,fault):
    host,reg,card,cfg,fake,kwargs,staging,port=_prepare(tmp_path)
    with _client(host,kwargs["token"]) as c:
        pid,_,_=_start(c)
        pending=_pending(port);original=port.pin
        req=_begin(port,pending,fake)
        native=fake.native_replace(req.args)  # synthetic external CAS succeeds once
        if fault=="ambiguous_native_result":native["structuredContent"]["status"]="unknown"
        else:assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success
        with pytest.raises(ValueError):port.accept_result(req.result_bytes(native))
        assert port.state=="blocked" and port.pin==original and fake.calls==[0]
        assert not list((host.runtime.private_root/pid/"checkpoint").glob("*.response.json"))
        with pytest.raises(ValueError):_begin(port,pending,fake)
        assert fixture._counts(reg)==[0,0,0]
        if fault=="ambiguous_native_result":assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success


def test_port_rejects_staging_overlap_or_unpinned_initial_head(tmp_path):
    host,reg,card,cfg,fake,kwargs,staging,port=_prepare(tmp_path)
    for override in (dict(staging_directory=host.runtime.private_root),dict(pin=replace(fake.pin(),version=1)),
                     dict(expected_authorization_sha256="unverified")):
        with pytest.raises(ValueError):RecoveryHostCheckpointPort(host,**(dict(pin=fake.pin(),creation_result=fake.creation,
                        staging_directory=staging,expected_authorization_sha256=_AUTH)|override))
    assert fixture._counts(reg)==[0,0,0] and fake.calls==[]


def test_fixture_scope_cannot_be_used_for_actual_shaped_card_at_either_child_boundary(tmp_path,monkeypatch):
    host,reg,card,cfg,fake,kwargs,staging,port=_prepare(tmp_path)
    # Documentary invented metadata shaped as a live card, no publisher
    # bytes and never admitted or launched. Test the child denial directly,
    # independently of any parent adapter/supervisor fixture-only checks.
    document_root=tmp_path/"documentary-only";document_root.mkdir()
    _,actual_card,_,_,_=_setup(document_root,live=True)
    assert actual_card.base.fixture_only is False and actual_card.base.fixture_bytes is None
    original_cards=host.runtime._cards
    try:
        host.runtime._cards={"a"*64:actual_card}
        with pytest.raises(ValueError):RecoveryHostCheckpointPort(host,pin=fake.pin(),creation_result=fake.creation,
                               staging_directory=staging,expected_authorization_sha256=_AUTH)
    finally:host.runtime._cards=original_cards
    with _client(host,kwargs["token"]) as c:
        pid,_,_=_start(c)
        pending=_pending(port)
        # Even if the selected card somehow changes *after* trusted
        # construction and pending discovery, the begin boundary denies it.
        selected=port._select()
        assert selected[0]==pending
        monkeypatch.setattr(port,"_select",lambda:(selected[0],selected[1],actual_card,selected[3]))
        with pytest.raises(ValueError):_begin(port,pending,fake)
        assert port.state=="blocked" and fake.calls==[] and fixture._counts(reg)==[0,0,0]
        assert not list((host.runtime.private_root/pid/"checkpoint").glob("*.claim"))
        assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success
