"""Invented metadata and synthetic connector callbacks, never a remote API."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Event,Thread
import time

import pytest

from harness._artifact_io import json_bytes,sha256
from harness.recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
from harness.recovery_connector_adapter import (
    NativeCheckpointConnectorAdapter,PrivateCheckpointScopeEvidence,
    checkpoint_metadata_args,checkpoint_pin_sha256,native_metadata_sha256,
)
from harness.recovery_epoch_guard import HistoricalExclusion,RecoveryEpochBinding,RecoveryEpochManifest
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_host_relay import HostRequest,LibraryHostRelay
from harness.recovery_host_runtime import PendingCheckpoint
from harness.recovery_library_operator import (
    PrivateLibraryPin,ReviewedTransition,LibraryReadback,checked_current_read,prepare_library_checkpoint,
)
from harness.recovery_serving_process import TrustedServingSupervisor
from harness.source_intake_reservation import ApprovedSource

M=RecoveryEpochManifest("2"*32,("1"*32,),1,(HistoricalExclusion("old","completed_report",(),(),"invented"),))
B=RecoveryEpochBinding(M.epoch_id,M.sha256,"3"*32,"4"*32,"5"*32,"6"*32,"a"*64,"b"*64)
J=RecoveryCheckpointJournal(M.epoch_id,M.sha256,B.sha256)
A=ApprovedSource("synthetic:invented","synthetic:edition",(),"https://fixture.invalid/meta","c"*64,"d"*64)
P=PrivateLibraryPin("lib-invented","invented-checkpoint.json","personal-root:v1",0,J.sha256)
PROJECT="7"*32
AUTH=sha256(b"invented owner authorization")
CREATE={"structuredContent":dict(operation="create_library_file",status="succeeded",
    library_file_id=P.library_file_id,file_name=P.basename,directory_id=P.directory_id,
    current_version_number=0,external_connectors_accessed=False)}


class FakeNative:
    def __init__(self,fault,stop):
        self.fault,self.stop=fault,stop
        self.v,self.raw,self.file_id=0,J.bytes,"file-0"
        self.reads,self.metas,self.writes,self.reviews=0,0,0,0
        self.returned=[]
        self.previous_scope=None

    @property
    def pin(self):
        return PrivateLibraryPin(P.library_file_id,P.basename,P.directory_id,self.v,sha256(self.raw))

    def read(self,args):
        assert args==P.read_args()
        self.reads+=1
        item=dict(library_file_id=P.library_file_id,name=P.basename,file_id=self.file_id,
            warnings=[],has_more=False,start_line=1,end_line=1,total_lines=1,
            content=[self.raw.decode()],version_id=str(self.v),size_bytes=len(self.raw))
        if self.fault=="prior-clipped" and self.reads==1:item["has_more"]=True
        if self.fault=="prior-truncated" and self.reads==1:item["truncated"]=True
        if self.fault=="dispatch-head" and self.reads==2:item["file_id"]="changed-head"
        if self.fault=="readback-old" and self.reads==3:
            item["content"],item["size_bytes"]=[J.bytes.decode()],len(J.bytes)
        if self.fault=="readback-id" and self.reads==3:item["file_id"]="different"
        if self.fault=="readback-truncated" and self.reads==3:item["truncated"]=True
        result={"content":[{"type":"text","text":"untouched native read result"}],
                "structuredContent":{"results":[item]}}
        self.returned.append(("read",deepcopy(result)))
        return result

    def metadata(self,args):
        assert args==checkpoint_metadata_args(self.pin,LibraryReadback(self.v,self.raw,self.file_id))
        self.metas+=1
        item=dict(kind="file",surface="library",model_generated=True,mime_type="application/json",
            name=P.basename,path="/"+P.basename,library_file_id=P.library_file_id,file_id=self.file_id,
            version_id=str(self.v),size_bytes=len(self.raw),is_shared=False)
        if self.fault=="meta-stale" and self.metas==1:item["version_id"]="9"
        if self.fault=="meta-shared" and self.metas==1:item["is_shared"]=True
        if self.fault=="dispatch-shared" and self.metas==2:item["is_shared"]=True
        if self.fault=="readback-shared" and self.metas==3:item["is_shared"]=True
        rows=[item]
        if self.fault=="meta-ambiguous" and self.metas==1:rows.append(dict(item))
        return {"structuredContent":{"results":rows,"warnings":[]}}

    def review(self,pin,prior,metadata):
        self.reviews+=1
        if self.fault=="boolean-scope":return True
        if self.fault=="reuse-scope" and self.reviews==2:return self.previous_scope
        proof=PrivateCheckpointScopeEvidence(f"{self.reviews:032x}",checkpoint_pin_sha256(pin),
            prior.content_file_id,native_metadata_sha256(metadata),
            sha256(b"wrong approval") if self.fault=="wrong-authorization" else AUTH,
            sha256(f"invented scope observation {self.reviews}".encode()),"invented_fixture")
        self.previous_scope=proof
        if self.fault=="cancel-before-dispatch" and self.reviews==2:self.stop.set()
        return proof

    def replace(self,args):
        self.writes+=1
        assert args["library_file_id"]==P.library_file_id and args["expected_current_version"]==self.v==0
        path=Path(args["file"]);assert path.name==P.basename
        self.raw=path.read_bytes();self.v+=1;self.file_id=f"file-{self.v}"
        if self.fault=="uncertain":raise OSError("invented ambiguous response after commit")
        result={"content":[{"type":"text","text":"untouched native replacement receipt"}],
                "structuredContent":dict(operation="replace_library_file",status="succeeded",
                    library_file_id=P.library_file_id,file_name=P.basename,directory_id=P.directory_id,
                    file_id=self.file_id,current_version_number=self.v,file_size_bytes=len(self.raw),
                    external_connectors_accessed=False,
                    xattrs=[{"name":"user.library-file-version","value":str(self.v)}])}
        if self.fault=="replace-old-version":result["structuredContent"]["current_version_number"]=0
        if self.fault=="replace-old-id":result["structuredContent"]["file_id"]="file-0"
        if self.fault=="cancel-after-dispatch":self.stop.set()
        self.returned.append(("replace",deepcopy(result)))
        return result


@pytest.fixture
def setup(tmp_path,monkeypatch):
    d,staging=tmp_path/"checkpoint",tmp_path/"staging"
    staging.mkdir(mode=0o700)
    gate_stop=Event();got=[];errors=[]
    gate=RecoveryCheckpointMailbox(d,binding=B,expected_binding_sha256=B.sha256,manifest=M,
        expected_store_identity_sha256=B.sha256,initial_version=0,initial_journal_bytes=J.bytes,
        expected_initial_checkpoint_sha256=J.sha256,timeout_seconds=10,poll_seconds=.005,
        cancelled=gate_stop.is_set)
    def run():
        try:got.append(gate.checkpoint(source=A,phase="source",evidence_sha256="1"*64))
        except (RuntimeError,TimeoutError,ValueError) as exc:errors.append(exc)
    worker=Thread(target=run);worker.start()
    until=time.monotonic()+2
    while not list(d.glob("*.request.json")) and time.monotonic()<until:time.sleep(.005)
    request,=d.glob("*.request.json")

    def fixture(fault=None):
        stop=Event();lib=FakeNative(fault,stop);seen=[]
        # Exact supervisor type, but isolate the parent adapter from OS spawn
        # and transport in this narrow synthetic test. The actual prepared
        # LibraryHostRelay/claim/ack path remains real with invented metadata.
        supervisor=object.__new__(TrustedServingSupervisor)
        state={"pin":P,"relay":None,"aborts":0}
        monkeypatch.setattr(TrustedServingSupervisor,"checkpoint_pin",property(lambda self:state["pin"]),raising=False)
        monkeypatch.setattr(TrustedServingSupervisor,"checkpoint_authorization_sha256",property(lambda self:AUTH),raising=False)
        monkeypatch.setattr(TrustedServingSupervisor,"checkpoint_staging_directory",property(lambda self:staging),raising=False)
        expected=PendingCheckpoint(PROJECT,"source",0,J.sha256,A.binding_sha256)
        def pending(self):
            return replace(expected,phase="closed") if fault=="wrong-pending" else expected
        def prepare(self,observed,*,prior_current_read,native_metadata,scope_evidence):
            assert observed==expected
            seen.append(("prior",deepcopy(prior_current_read)))
            prior=checked_current_read(prior_current_read,state["pin"])
            def scope_check(pin,file_id):
                return file_id==prior.content_file_id and scope_evidence.verify(pin,prior,native_metadata,
                    expected_authorization_sha256=AUTH)
            op=prepare_library_checkpoint(request,staging_directory=staging,pin=P,
                 prior_current_read=prior_current_read,binding=B,expected_binding_sha256=B.sha256,manifest=M,
                 reviewed_transition=ReviewedTransition(A.binding_sha256,"source","1"*64),
                 creation_result=CREATE,native_metadata=native_metadata,current_private_scope=scope_check,fixture_source=A)
            relay=state["relay"]=LibraryHostRelay(op)
            frame=HostRequest.read(relay.begin())
            if fault=="bad-path":
                frame=replace(frame,file=str(tmp_path/"wrong.json"))
            return frame
        def accept(self,frame,result):
            seen.append((frame.step,deepcopy(result)))
            value=state["relay"].accept_result(frame.result_bytes(result))
            if type(value) is bytes:return HostRequest.read(value)
            _,state["pin"]=value
            return state["pin"]
        def abort(self):
            state["aborts"]+=1
            if state["relay"] is not None:state["relay"].abort()
        for name,fn in (("pending_checkpoint",pending),("begin_checkpoint",prepare),
                        ("accept_checkpoint_result",accept),("abort_checkpoint",abort)):
            monkeypatch.setattr(TrustedServingSupervisor,name,fn,raising=False)
        kwargs=dict(pin=P,creation_result=CREATE,staging_directory=staging,
                    expected_authorization_sha256=AUTH,fixture_source=A,read=lib.read,replace=lib.replace,
                    read_current_metadata=lib.metadata,review_scope=lib.review,cancelled=stop.is_set)
        return NativeCheckpointConnectorAdapter(supervisor,**kwargs),lib,state,seen,supervisor,kwargs
    try:
        yield fixture,d,got,worker
    finally:
        gate_stop.set();worker.join(2)
        assert not worker.is_alive()


def test_exact_native_results_forwarded_one_cas_and_fresh_scope_checks(setup):
    fixture,d,got,worker=setup
    adapter,lib,state,seen,_,_=fixture()
    next_pin=adapter.service(PROJECT,"source",A.binding_sha256)
    worker.join(2)
    assert next_pin==adapter.pin==lib.pin==state["pin"] and not adapter.blocked
    assert lib.writes==1 and lib.reads==3 and lib.metas==lib.reviews==3
    assert state["aborts"]==0 and got[0].checkpoint_sha256==next_pin.checkpoint_sha256
    assert seen==[("prior",lib.returned[0][1]),("replace",lib.returned[2][1]),("read",lib.returned[3][1])]
    assert len(list(d.glob("*.response.json")))==1


@pytest.mark.parametrize("fault,writes",[
    ("wrong-pending",0),("prior-clipped",0),("prior-truncated",0),("dispatch-head",0),
    ("meta-stale",0),("meta-shared",0),("meta-ambiguous",0),
    ("boolean-scope",0),("wrong-authorization",0),("reuse-scope",0),("dispatch-shared",0),
    ("bad-path",0),("cancel-before-dispatch",0),
    ("uncertain",1),("replace-old-version",1),("replace-old-id",1),("readback-old",1),
    ("readback-id",1),("readback-truncated",1),("readback-shared",1),("cancel-after-dispatch",1),
])
def test_mismatch_or_uncertainty_blocks_no_ack_or_retry(setup,fault,writes):
    fixture,d,got,_=setup
    adapter,lib,state,_,_,_=fixture(fault)
    with pytest.raises(ValueError,match="blocked"):adapter.service(PROJECT,"source",A.binding_sha256)
    assert adapter.blocked and adapter.pin==P and lib.writes==writes and state["aborts"]==1
    assert not got and not list(d.glob("*.response.json"))
    before=(lib.writes,lib.reads,lib.reviews,lib.metas)
    with pytest.raises(ValueError):adapter.service(PROJECT,"source",A.binding_sha256)
    assert (lib.writes,lib.reads,lib.reviews,lib.metas)==before


def test_explicit_fixture_evidence_and_actual_source_denied_before_connector(setup):
    fixture,d,got,_=setup
    _,lib,_,_,supervisor,kwargs=fixture()
    actual=ApprovedSource("invented-actual","edition",(),"https://publisher.example.test/meta","c"*64,"d"*64)
    with pytest.raises(ValueError):NativeCheckpointConnectorAdapter(supervisor,**(kwargs|{"fixture_source":actual}))
    assert lib.reads==lib.writes==lib.metas==0 and not got
    with pytest.raises(ValueError):
        PrivateCheckpointScopeEvidence("1"*32,checkpoint_pin_sha256(P),"file-0","e"*64,AUTH,"f"*64,"actual")
