"""Actual disposable POSIX probe process and invented native connector results.

The probe substitutes the app's authoritative parked gate only. It uses the
original operator's synthetic-only preparation and LibraryHostRelay, exact
production private IPC command handler and parent supervisor bridge. Actual
co-located Studio host integration is tested separately. No connector/source.
"""
from dataclasses import dataclass,replace
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import os,time
import pytest

from harness import recovery_serving_process as serving
from harness.recovery_connector_adapter import (PrivateCheckpointScopeEvidence,checkpoint_pin_sha256,native_metadata_sha256)
from harness.recovery_library_operator import ReviewedTransition,prepare_library_checkpoint,checked_current_read
from harness.recovery_checkpoint_mailbox import _canonical,_pins,_proposal,_path,_publish
from harness.recovery_host_runtime import PendingCheckpoint
from harness.recovery_host_relay import HostRequest,LibraryHostRelay
from harness.recovery_epoch_journal import _hash
from test_recovery_library_operator import A,B,J,M,CREATE,META,P,Library

AUTH='9'*64
PROJECT='f'*32


@dataclass(frozen=True)
class ProbeLaunch:
    fault:str=''
    def validate(self):return (('invented-metadata-store',),)


class ProbePort:
    def __init__(self,bootstrap,fault):
        self.pin=bootstrap.pin;self.bootstrap=bootstrap;self.fault=fault;self.relay=None;self.blocked=False
        self.current=PendingCheckpoint(project_id=PROJECT,phase='source',expected_version=self.pin.version,
                      prior_checkpoint_sha256=self.pin.checkpoint_sha256,source_binding_sha256=A.binding_sha256)
        d=bootstrap.staging_directory.parent/'invented-mailbox';d.mkdir(mode=0o700)
        nxt,req=_proposal(pins=_pins(B,B.sha256,M,B.sha256),expected_version=P.version,current=J,manifest=M,
                          source=A,phase='source',evidence_sha256='1'*64,observed_content_sha256=(),request_id='3'*32)
        self.path=_path(d,B.epoch_id,P.version);_publish(self.path,_canonical(req))

    def pending(self):
        if self.blocked:raise ValueError('port blocked')
        return self.current

    def begin(self,pending,*,prior_current_read,native_metadata,scope_evidence):
        assert self.relay is None and pending==self.current and not self.blocked
        prior=checked_current_read(prior_current_read,self.pin)
        op=prepare_library_checkpoint(self.path,staging_directory=self.bootstrap.staging_directory,pin=self.pin,
               prior_current_read=prior_current_read,binding=B,expected_binding_sha256=B.sha256,manifest=M,
               reviewed_transition=ReviewedTransition(A.binding_sha256,'source','1'*64),fixture_source=A,
               creation_result=self.bootstrap.creation_result,native_metadata=native_metadata,
               current_private_scope=lambda p,f:scope_evidence.verify(p,prior,native_metadata,expected_authorization_sha256=AUTH))
        self.relay=LibraryHostRelay(op,timeout_seconds=.05 if self.fault=='late' else 20)
        raw=self.relay.begin()
        if self.fault=='wrong_path':
            req=HostRequest.read(raw)
            # Point to an unrelated imaginary path; parent must refuse before
            # its connector is ever called.
            raw=replace(req,file=str(self.path)).bytes
        elif self.fault=='wrong_version':raw=replace(HostRequest.read(raw),expected_current_version=P.version+1).bytes
        return raw

    def accept_result(self,raw):
        assert self.relay is not None and not self.blocked
        answer=self.relay.accept_result(raw)
        if type(answer) is bytes:
            if self.fault=='wrong_nonce':answer=replace(HostRequest.read(answer),nonce='0'*32).bytes
            return answer
        _,pin=answer;self.pin=pin;self.current=None
        return pin

    def abort(self):
        self.blocked=True
        if self.relay is not None:self.relay.abort()


def checkpoint_probe_child(pipe,listener,launch,mode,project_id,token,bootstrap):
    """No Studio, real registry or sources: only invented checkpoint metadata."""
    port=ProbePort(bootstrap,launch.fault);address=listener.getsockname()[1]
    serving._send(pipe,kind='ready',pid=os.getpid(),mode=mode,port=address,
                  store_sha256=_hash(_canonical(launch.validate())),build=list(serving.runtime_build_pins()),
                  checkpoint_bridge_sha256=bootstrap.sha256)
    try:
        while True:
            req=serving._receive(pipe);kind=req['kind'];value=req['value']
            if kind=='probe':result=dict(pid=os.getpid(),mode=mode,port=address)
            else:result=serving._checkpoint_child_command(port,kind,value)
            serving._send(pipe,kind=kind,nonce=req['nonce'],value=result)
    finally:port.abort();listener.close();pipe.close()


def scope():
    return PrivateCheckpointScopeEvidence(review_id='4'*32,pin_sha256=checkpoint_pin_sha256(P),content_file_id='file-0',
             native_metadata_sha256=native_metadata_sha256(META),authorization_sha256=AUTH,
             current_scope_sha256='7'*64,evidence_kind='invented_fixture')


def supervisor(tmp_path,fault=''):
    stage=tmp_path/'stage';stage.mkdir(mode=0o700)
    arena=tmp_path/'arena';arena.mkdir(mode=0o700)
    storage=tmp_path/'storage';storage.mkdir(mode=0o700)
    # No real app launch: parent and child probe own only invented metadata.
    s=object.__new__(serving.TrustedServingSupervisor)
    s._lock=Lock();s._spent=False;s._child=None;s._old=None;s._evidence=None
    s._checkpoint_bootstrap=None;s._checkpoint_bootstrap_sha256=None;s._checkpoint_pin=None;s._checkpoint_blocked=False
    s._checkpoint_pending=None;s._checkpoint_request=None;s._checkpoint_next=None;s._checkpoint_scope_reviews=set()
    s._launch=SimpleNamespace(private_root=arena,storage=storage,sources=(SimpleNamespace(base=SimpleNamespace(source=A,fixture_only=True)),),
        recovery=SimpleNamespace(initial_version=P.version,expected_initial_checkpoint_sha256=P.checkpoint_sha256))
    assert s.configure_checkpoint_bridge(pin=P,creation_result=CREATE,staging_directory=stage,expected_authorization_sha256=AUTH)
    s._old=s._child=serving._OwnedChild(target=checkpoint_probe_child,launch=ProbeLaunch(fault),mode='original',project_id=None,
                                     checkpoint_bootstrap=s._checkpoint_bootstrap)
    return s


def begin(s,lib,*,scope_value=None):
    p=s.pending_checkpoint()
    assert p.source_binding_sha256==A.binding_sha256 and p.phase=='source'
    assert s.pending_checkpoint() is p
    return s.begin_checkpoint(p,prior_current_read=lib.read(P.read_args()),native_metadata=META,
                              scope_evidence=scope_value or scope())


def test_real_private_ipc_one_native_write_and_exact_current_readback(tmp_path):
    s=supervisor(tmp_path);lib=Library()
    try:
        req=begin(s,lib)
        assert req.step=='replace' and lib.writes==0
        following=s.accept_checkpoint_result(req,lib.replace(req.args))
        assert following.step=='read' and following.nonce==req.nonce and following.args==P.read_args() and lib.writes==1
        pin=s.accept_checkpoint_result(following,lib.read(following.args))
        assert pin==s.checkpoint_pin and pin.version==1 and pin.checkpoint_sha256==_hash(lib.raw)
        assert list((tmp_path/'invented-mailbox').glob('*.response.json')) and s.pending_checkpoint() is None
        with pytest.raises(ValueError):s.accept_checkpoint_result(following,lib.read(following.args))
        assert lib.writes==1
    finally:s._old.abort()


@pytest.mark.parametrize('fault',['wrong_path','wrong_version','scope','wrong_pending','repeated_begin','unknown'])
def test_no_connector_dispatch_if_prepare_or_ipc_mismatches(tmp_path,fault):
    s=supervisor(tmp_path,fault if fault in ('wrong_path','wrong_version') else '');lib=Library()
    try:
        if fault=='unknown':
            assert s._old.exchange('checkpoint_unknown',None)=={'kind':'blocked'}
            with pytest.raises(ValueError):s.pending_checkpoint()
        elif fault=='wrong_pending':
            p=replace(s.pending_checkpoint(),project_id='8'*32)
            with pytest.raises(ValueError):s.begin_checkpoint(p,prior_current_read=lib.read(P.read_args()),native_metadata=META,scope_evidence=scope())
        elif fault=='repeated_begin':
            p=s.pending_checkpoint();s.begin_checkpoint(p,prior_current_read=lib.read(P.read_args()),native_metadata=META,scope_evidence=scope())
            with pytest.raises(ValueError):s.begin_checkpoint(p,prior_current_read=lib.read(P.read_args()),native_metadata=META,scope_evidence=scope())
        else:
            v=replace(scope(),authorization_sha256='0'*64) if fault=='scope' else scope()
            with pytest.raises(ValueError):begin(s,lib,scope_value=v)
        assert lib.writes==0 and s.checkpoint_pin==P and not list((tmp_path/'invented-mailbox').glob('*.response.json'))
        with pytest.raises(ValueError):s.pending_checkpoint()
    finally:s._old.abort()


@pytest.mark.parametrize('fault',['late','wrong_nonce','copied_request','wrong_readback','connector_error'])
def test_uncertain_result_burns_bridge_no_ack_or_retry(tmp_path,fault):
    s=supervisor(tmp_path,fault if fault in ('late','wrong_nonce') else '');lib=Library()
    try:
        req=begin(s,lib)
        receipt=lib.replace(req.args)  # only invented in-memory write
        if fault=='late':time.sleep(.1)
        if fault=='wrong_readback':
            following=s.accept_checkpoint_result(req,receipt)
            readback=lib.read(following.args)
            readback['structuredContent']['results'][0]['file_id']='wrong'
            with pytest.raises(ValueError):s.accept_checkpoint_result(following,readback)
        else:
            if fault=='connector_error':receipt={'isError':True,'structuredContent':{'error_code':'invented conflict'}}
            if fault=='copied_request':req=HostRequest.read(req.bytes)
            with pytest.raises(ValueError):s.accept_checkpoint_result(req,receipt)
        assert lib.writes==1 and s.checkpoint_pin==P and not list((tmp_path/'invented-mailbox').glob('*.response.json'))
        with pytest.raises(ValueError):s.accept_checkpoint_result(req,receipt)
        with pytest.raises(ValueError):s.pending_checkpoint()
    finally:s._old.abort()


@pytest.mark.parametrize('fault',['actual_flag','changed_source','pending_recheck'])
def test_direct_begin_cannot_use_invented_acl_for_changed_actual_source(tmp_path,fault):
    s=supervisor(tmp_path);lib=Library()
    try:
        p=s.pending_checkpoint()
        # Simulate a changed trusted launch card at the Python boundary, after
        # the original pending metadata was observed. No actual source use.
        src=replace(A,family='reviewed:example',edition='reviewed:edition',locator='https://example.test/no-body') if fault=='changed_source' else A
        s._launch.sources=(SimpleNamespace(base=SimpleNamespace(source=src,fixture_only=False)),)
        if fault=='pending_recheck':
            with pytest.raises(ValueError):s.pending_checkpoint()
        else:
            with pytest.raises(ValueError):s.begin_checkpoint(p,prior_current_read=lib.read(P.read_args()),native_metadata=META,scope_evidence=scope())
        assert lib.writes==0 and s.checkpoint_pin==P and not list((tmp_path/'invented-mailbox').glob('*.response.json'))
    finally:s._old.abort()


def test_actual_style_card_refused_before_any_original_server_start(monkeypatch):
    s=object.__new__(serving.TrustedServingSupervisor)
    s._lock=Lock();s._spent=False;s._child=None;s._old=None;s._checkpoint_bootstrap=None
    src=replace(A,family='reviewed:example',edition='reviewed:edition',locator='https://example.test/no-body')
    s._launch=SimpleNamespace(sources=(SimpleNamespace(base=SimpleNamespace(source=src,fixture_only=False)),))
    monkeypatch.setattr(serving,'_OwnedChild',lambda **kw:pytest.fail('Actual source cannot be launched with invented ACL'))
    with pytest.raises(ValueError,match='authoritative current ACL'):s.start()
    assert s._child is None and s._old is None and not s._spent
