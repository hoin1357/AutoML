"""Real owned *invented* probe subprocesses, never a real Studio/registry/data.

These tests exercise Linux process identity+listener+private channel mechanics;
no probe process can produce a supervisor-held native publication witness.
Separate Studio synthetic HTTP tests cover the actual app factory surface.
"""
from dataclasses import dataclass,replace
from threading import Lock
from types import SimpleNamespace
import os
import time
import pytest

from harness import recovery_serving_process as serving
from harness.recovery_epoch_journal import _hash,_canonical


@dataclass(frozen=True)
class ProbeLaunch:
    fault:str=''
    def validate(self):return (('invented-store-metadata-only',),)


def probe_child(pipe,listener,launch,mode,project_id,token):
    """Owned disposable process with real localhost listener + private channel.

    It is intentionally not the production spawn target and never imports a
    Studio factory, opens a registry, model, connector or source.
    """
    port=listener.getsockname()[1]
    payload=dict(kind='ready',pid=os.getpid(),mode=mode,port=port,
                 store_sha256=_hash(_canonical(launch.validate())),build=list(serving.runtime_build_pins()))
    if launch.fault=='pid':payload['pid']+=1
    elif launch.fault=='mode':payload['mode']='different'
    elif launch.fault=='store':payload['store_sha256']='0'*64
    elif launch.fault=='build':payload['build']=['0'*64,'1'*64]
    elif launch.fault=='listener':listener.close()
    serving._send(pipe,**payload)
    try:
        while True:
            req=serving._receive(pipe)
            kind=req['kind'];nonce=req['nonce']
            if launch.fault=='nonce':nonce='0'*32
            answer=dict(pid=os.getpid(),mode=mode,port=port) if kind=='probe' else {'invented':True}
            serving._send(pipe,kind=kind,nonce=nonce,value=answer)
            if kind=='stop':
                if launch.fault=='no_exit':time.sleep(60)
                return
    finally:
        listener.close();pipe.close()


def owned(*,mode='original',fault=''):
    return serving._OwnedChild(target=probe_child,launch=ProbeLaunch(fault),mode=mode,project_id=None)


def test_actual_owned_process_exit_before_distinct_new_owned_process():
    old=owned();new=None
    try:
        identity=old.probe()
        assert identity.pid==old.process.pid and identity.pid!=os.getpid() and not old.exited()
        assert identity.start_ticks>0 and identity.born_ns>0 and len(identity.boot_id)==32
        assert old.stop({'invented':True})=={'invented':True} and old.exited()
        new=owned(mode='publication_only')
        assert old.exited() and new.probe()!=identity and new.identity.boot_id!=identity.boot_id
        assert new.stop({'invented':True})=={'invented':True} and new.exited()
    finally:
        if new is not None:new.abort()
        old.abort()


@pytest.mark.parametrize('fault',['pid','mode','store','build','nonce','listener'])
def test_private_ready_challenge_and_listener_must_match_owned_handle(fault):
    with pytest.raises((ValueError,OSError,EOFError)):owned(fault=fault)


def test_same_pid_wrong_birth_cannot_probe():
    child=owned()
    try:
        child.identity=replace(child.identity,born_ns=child.identity.born_ns+1)
        with pytest.raises(ValueError):child.probe()
    finally:child.abort()


def test_stop_reply_without_actual_exit_is_never_exit_proof(monkeypatch):
    child=owned(fault='no_exit')
    try:
        monkeypatch.setattr(serving,'_TIMEOUT',.1)
        with pytest.raises(ValueError,match='did not exit'):child.stop({'invented':True})
        assert not child.exited()
    finally:child.abort()


def test_supervisor_does_not_accept_constructed_dataclass_or_unknown_client():
    # No child launched. A copied process descriptor/UUID is not proof.
    supervisor=object.__new__(serving.TrustedServingSupervisor)
    supervisor._lock=Lock();supervisor._evidence=None;supervisor._child=None
    p=serving.ServingProcessIdentity(123,1,2,'1'*64,'2'*64,'3'*64,'original')
    q=replace(p,pid=124,command_mode='publication_only')
    evidence=serving.ServingRestartEvidence('a'*32,'b'*64,'c'*64,'d'*64,6,'e'*32,'f'*64,'1'*64,'2'*64,p,q,'3'*64,True)
    assert not supervisor.verify_restart(evidence,project_id=evidence.project_id,source_binding_sha256=evidence.source_binding_sha256,
          epoch_binding_sha256=evidence.epoch_binding_sha256,checkpoint_sha256=evidence.checkpoint_sha256,
          checkpoint_version=evidence.checkpoint_version,registry_id=evidence.registry_id,old_boot_id=evidence.old_boot_id,
          new_boot_id=evidence.new_boot_id,engine_sha256=evidence.engine_sha256,dependency_sha256=evidence.dependency_sha256,
          before_sha256=evidence.before_sha256)
    assert not supervisor.verify_client(object())


def test_one_shot_prediction_arm_is_burned_even_after_failed_snapshot(monkeypatch):
    # Fault injection at the independent snapshot boundary only; no POST.
    s=object.__new__(serving.TrustedServingSupervisor)
    s._lock=Lock();s._armed=None;s._before=None
    client=SimpleNamespace(is_closed=False,base_url='http://127.0.0.1:45678/')
    s._old=s._child=SimpleNamespace(client=client,origin='http://127.0.0.1:45678')
    monkeypatch.setattr(s,'_scope',lambda **kw:kw)
    def fail(*_):raise ValueError('invented uncertain snapshot')
    monkeypatch.setattr(s,'_inventory',fail)
    with pytest.raises(ValueError):s.arm_prediction_observation(client=client,input_sha256='0'*64,input_kind='flat_feature_csv')
    assert s._armed==()
    with pytest.raises(ValueError):s.arm_prediction_observation(client=client,input_sha256='0'*64,input_kind='flat_feature_csv')


@pytest.mark.parametrize('fault',['none','extra','missing_old','old_selected','wrong_digest','wrong_rows','wrong_input','wrong_kind'])
def test_arm_and_record_require_exact_one_new_independently_read_prediction(monkeypatch,fault):
    from harness.recovery_publication_backup import PreRestartObservation
    old=('1'*32,);new='2'*32;boot='3'*32
    before=PreRestartObservation(project_id='4'*32,source_binding_sha256='a'*64,final_receipt_sha256='b'*64,
            frozen_sha256='c'*64,report_sha256='d'*64,prediction_id=new,prediction_sha256='e'*64,
            prediction_input_sha256='f'*64,input_origin_sha256='1'*64,input_template_sha256='2'*64,
            boot_id=boot,synthetic=True,prediction_record_sha256='3'*64,prediction_input_kind='flat_feature_csv',
            prediction_ids_before=old,prediction_rows=2,checkpoint_version=6)
    s=object.__new__(serving.TrustedServingSupervisor)
    s._lock=Lock();s._armed=None;s._before=None;s._record_attempted=False
    client=SimpleNamespace(is_closed=False,base_url='http://127.0.0.1:45678/')
    s._old=s._child=SimpleNamespace(client=client,origin='http://127.0.0.1:45678',identity=SimpleNamespace(boot_id=boot))
    scope=dict(current_version=6);pins={'current_journal':object()}
    snap=dict(project_id=before.project_id,source_binding_sha256=before.source_binding_sha256,
              final_receipt_sha256=before.final_receipt_sha256,frozen_sha256=before.frozen_sha256,synthetic=True)
    monkeypatch.setattr(s,'_scope',lambda **kw:scope)
    observed=(old[0],new);record=dict(id=new,digest=before.prediction_record_sha256,input_sha256=before.prediction_input_sha256,
                                      input_kind=before.prediction_input_kind,rows=2)
    if fault=='extra':observed=(*observed,'5'*32)
    elif fault=='missing_old':observed=(new,)
    elif fault=='old_selected':before=replace(before,prediction_id=old[0],prediction_ids_before=());record['id']=old[0]
    elif fault=='wrong_digest':record['digest']='0'*64
    elif fault=='wrong_rows':record['rows']=3
    elif fault=='wrong_input':before=replace(before,prediction_input_sha256='0'*64)
    elif fault=='wrong_kind':before=replace(before,prediction_input_kind='bundle_fact_csv')
    def inventory(child,args,*,prediction_id=None,**kw):
        assert child is s._old and args==scope
        return (snap,old,None) if prediction_id is None else (snap,observed,record)
    monkeypatch.setattr(s,'_inventory',inventory)
    assert s.arm_prediction_observation(client=client,input_sha256='f'*64,input_kind='flat_feature_csv',**pins) is True
    with pytest.raises(ValueError):s.arm_prediction_observation(client=client,input_sha256='f'*64,input_kind='flat_feature_csv',**pins)
    if fault=='none':
        assert s.record_observation(before,client=client,**pins) is True and s._before is before
    else:
        with pytest.raises(ValueError):s.record_observation(before,client=client,**pins)
        assert s._before is None and s._record_attempted is True
    with pytest.raises(ValueError):s.record_observation(before,client=client,**pins)
