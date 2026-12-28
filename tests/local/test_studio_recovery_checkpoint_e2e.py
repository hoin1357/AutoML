"""Recovery-marked Studio HTTP, exclusively invented source bodies and a fake CAS receiver.

No actual publisher, user PC, provider or independent production storage. The fake
store lives outside the runtime and consumes exact mailbox requests once.
"""
from dataclasses import asdict,replace
import json
from pathlib import Path
import threading
from time import monotonic,sleep
from uuid import uuid4

import pytest

from harness import studio
from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.evaluator_reservation import CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_epoch_guard import RecoveryEpochBinding,RecoveryEpochManifest,HistoricalExclusion,install_new_epoch_exclusions
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_runtime_gate import (
    NativeLoopRecoveryConfig,install_new_registry_marker,reviewed_card_sha256,runtime_build_pins)
from harness.recovery_checkpoint_mailbox import service_checkpoint_request
from test_studio_combined_fixture_e2e import ORIGIN,ROOT,_rows
from test_studio_native_loop_e2e import _host,_client,_start
import test_studio_bundle_native_e2e as multi
import test_studio_equivalence_native_e2e as single

pytestmark=pytest.mark.local_contract


class FakeIndependentCAS:
    def __init__(self,path,journal):
        self.path=path
        self._lock=threading.Lock()
        self.version=0
        self.path.write_bytes(journal.bytes)
        self.fault=None
        self.calls=[]
    def read(self):
        with self._lock:
            return self.version,self.path.read_bytes()
    def compare_and_swap(self,expected_version,data):
        with self._lock:
            self.calls.append(expected_version)
            if expected_version!=self.version or self.fault=='reject':
                raise ValueError('invented-checkpoint-refusal')
            self.path.write_bytes(data)
            self.version+=1
            if self.fault=='uncertain':
                raise OSError('invented-write-outcome-unknown')
            return self.version
    @property
    def journal(self):
        return RecoveryCheckpointJournal.read(self.read()[1])


def _recovery_host(tmp_path,bundle=False,*,timeout=10,live=False):
    # Build documentary synthetic card separately; do not mark the old v1 fixture registry.
    fixture=tmp_path/'fixture';fixture.mkdir()
    _,_,card,_=_host(fixture,bundle)
    if live:
        # Actual-enabled documentary card; the site is reserved and no role or
        # external ACK is serviced. The path can never reach a publisher call.
        assert not bundle
        base=card.base
        old=base.source
        src=replace(old,family='invented:documentary:live',edition='invented:edition:live',
                    aliases=('invented:live:alias',),locator='https://fixture.example.test/never.csv')
        desc=base.descriptor.model_copy(update={'source_binding_sha256':src.binding_sha256})
        plan=replace(base.planning,source_binding_sha256=src.binding_sha256,descriptor_sha256=desc.descriptor_sha256)
        base=replace(base,source=src,descriptor=desc,planning=plan,expected_planning_sha256=plan.planning_sha256,
                     fixture_bytes=None,approved_publisher_host='fixture.example.test')
        loop_scope=type(card.planning)(**asdict(plan))
        card=replace(card,base=base,planning=loop_scope,expected_planning_sha256=loop_scope.planning_sha256)
    private=tmp_path/'new-host';private.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'intake.sqlite')
    conf=CustodyLedger.initialize(private/'conf.sqlite')
    final=CustodyLedger.initialize(private/'final.sqlite')
    reg=AssessmentHostRegistry.initialize(private/'reg.sqlite',intake_ledger=intake,confirmation_ledger=conf,final_ledger=final)
    arena=private/'native';arena.mkdir(mode=0o700)
    m=RecoveryEpochManifest(uuid4().hex,(uuid4().hex,),1,
       (HistoricalExclusion('synthetic:previous:unrelated','completed_report',(),(),'invented unrelated history'),))
    b=RecoveryEpochBinding(m.epoch_id,m.sha256,reg.store_id,intake.store_id,conf.store_id,final.store_id,*runtime_build_pins())
    for ledger in (intake,conf,final):
        install_new_epoch_exclusions(ledger,m,expected_manifest_sha256=m.sha256,binding=b,expected_binding_sha256=b.sha256)
    install_new_registry_marker(reg,binding=b,expected_binding_sha256=b.sha256,manifest=m,expected_manifest_sha256=m.sha256)
    j=RecoveryCheckpointJournal(m.epoch_id,m.sha256,b.sha256)
    fake_path=tmp_path/'invented-external-store.json'
    fake=FakeIndependentCAS(fake_path,j)
    cfg=NativeLoopRecoveryConfig(binding=b,manifest=m,expected_binding_sha256=b.sha256,expected_manifest_sha256=m.sha256,
           expected_store_identity_sha256=b.sha256,initial_version=0,initial_journal_bytes=j.bytes,
           expected_initial_checkpoint_sha256=j.sha256,reviewed_cards=(reviewed_card_sha256(card),),timeout_seconds=timeout)
    with pytest.raises(ValueError):
        NativeLoopAdmissionRuntime(arena,reg,sources=(card,),initialize=True,enable_live_sources=live)
    rt=NativeLoopAdmissionRuntime(arena,reg,sources=(card,),initialize=True,recovery=cfg,enable_live_sources=live)
    def app(runtime):
        return studio.create_app(tmp_path/'projects',ORIGIN,'start',root=ROOT,assessment_registry=reg,native_loop_admission=runtime)
    return rt,reg,card,app,cfg,fake


def _counts(reg):
    return [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]


def _restore(rt,reg,cfg,fake):
    v,raw=fake.read()
    fresh=replace(cfg,initial_version=v,initial_journal_bytes=raw,expected_initial_checkpoint_sha256=sha256(raw),reviewed_cards=())
    return NativeLoopAdmissionRuntime(rt.private_root,reg,recovery=fresh)


def _service(reqfile,cfg,fake):
    return service_checkpoint_request(reqfile,store=fake,binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,
              manifest=cfg.manifest,expected_store_identity_sha256=cfg.expected_store_identity_sha256)


def _await_checkpoint(c,rt,pid,phase):
    directory=rt.private_root/pid/'checkpoint'
    path='/api/native-loop-admissions/'+pid
    deadline=monotonic()+20
    while monotonic()<deadline:
        status=c.get(path)
        assert status.is_success,status.text
        row=status.json()
        matches=[f for f in directory.glob('*.request.json') if json.loads(f.read_bytes())['phase']==phase]
        if matches:
            assert len(matches)==1
            # Status and directory enumeration are separate observations. A
            # newly published request may appear immediately after our GET.
            fresh=c.get(path)
            assert fresh.is_success,fresh.text
            return matches[0],fresh.json()
        assert row['stage'] not in ('failed','completed','cancelled','deferred','reported'),row
        sleep(.025)
    raise AssertionError('No expected checkpoint request.')


@pytest.mark.parametrize('fault',['wait_cancel','reject','uncertain','timeout'])
def test_no_raw_source_or_role_before_independent_source_confirmation(tmp_path,fault):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,timeout=6)
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        f,state=_await_checkpoint(c,rt,pid,'source')
        assert state['recovery_guarded'] is True
        assert state['checkpoint_phase'] is None
        if state['stage']=='failed' and fault=='timeout':
            assert state['checkpoint_blocked']
        else:
            assert state['checkpoint_waiting_phase']=='source'

        assert _counts(reg)==[0,0,0]
        assert not list((rt.private_root/pid/'mailbox').glob('*/request.json'))
        assert c.get('/api/projects/'+pid+'/files/report').status_code==404
        if fault=='wait_cancel':
            assert c.post('/api/native-loop-admissions/'+pid+'/cancel').is_success
        elif fault!='timeout':
            fake.fault=fault
            with pytest.raises((ValueError,OSError)):
                _service(f,cfg,fake)
        for _ in range(260):
            state=c.get('/api/native-loop-admissions/'+pid).json()
            if state['stage'] in ('failed','cancelled'):break
            sleep(.04)
        assert state['stage']==('cancelled' if fault=='wait_cancel' else 'failed'),state
        assert state['checkpoint_blocked'] is True
        assert _counts(reg)==[0,0,0]
        assert not list((rt.private_root/pid/'mailbox').glob('*/request.json'))
        assert c.post(route,json=body).status_code==409
    assert len(fake.journal.events)==int(fault=='uncertain')
    assert fake.calls==([0] if fault in ('reject','uncertain') else [])
    # A copied local ACK cannot provide authority, even for a new read-only HTTP process.
    with _client(app(NativeLoopAdmissionRuntime(rt.private_root,reg))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get('/api/projects/'+pid+'/files/report').status_code==404
        assert c.get('/api/native-loop-sources').json()['sources']==[]
    assert _counts(reg)==[0,0,0]


def _drive(c,rt,reg,card,pid,cfg,fake,*,bundle,terminal,failure=None):
    path='/api/native-loop-admissions/'+pid
    p='/api/projects/'+pid
    box=rt.private_root/pid/'mailbox'
    checkpoint=rt.private_root/pid/'checkpoint'
    called=[];phases=[];seen=set();seen_checkpoint=set();initial=None;chosen=None
    expected={'source':[0,0,0],'intake_committed':[1,0,0],'confirmation':[1,0,0],
        'confirmation_committed':[1,1,0],'final':[1,1,0],'final_committed':[1,1,1],
        'closed':[1,0 if terminal=='report' else 1,0]}
    deadline=monotonic()+150
    while monotonic()<deadline:
        for f in sorted(checkpoint.glob('*.request.json')):
            if f in seen_checkpoint:continue
            doc=json.loads(f.read_bytes());phase=doc['phase']
            assert phase not in called and phase in expected
            assert _counts(reg)==expected[phase]
            assert c.get(p+'/files/report').status_code==404
            status=c.get(path).json()
            assert status['checkpoint_waiting_phase']==phase and status['recovery_guarded']
            # No planning body before durable source intent, no Search role before
            # intake receipt, and no prefinal decision before committed C ack.
            if phase=='source': assert not phases
            if phase=='intake_committed':assert 'consultation' not in phases
            if phase=='confirmation_committed':assert 'prefinal' not in phases
            if failure is not None and phase==failure[0]:
                fake.fault=failure[1]
                with pytest.raises((OSError,ValueError)):
                    _service(f,cfg,fake)
                seen_checkpoint.add(f)
                continue
            _service(f,cfg,fake);called.append(phase);seen_checkpoint.add(f)
        for f in sorted(box.glob('*/request.json')):
            if f in seen:continue
            req=json.loads(f.read_bytes());phase=req['native_phase']
            ctx=json.loads(req['messages'][1][1]);phases.append(phase)
            assert called and called[0]=='source'
            if phase.startswith('decision_'):
                assert 'intake_committed' in called
                history=ctx['history']
                assert _counts(reg)==[1,0,0]
                if phase=='decision_1':
                    answer={'action':'measure','seed':initial['seed']+1,'experiment':initial['experiment']}
                else:
                    assert phase=='decision_2' and len(history)==2 and all(h['status']=='measured' for h in history)
                    if terminal=='report':answer={'action':'report'}
                    else:
                        chosen=history[0]['candidate_id'];answer={'action':'freeze','candidate_id':chosen}
            elif phase=='prefinal':
                assert 'confirmation_committed' in called and ctx['candidate_id']==chosen
                answer={'action':'evaluate_final' if terminal=='final' else 'report','candidate_id':chosen if terminal=='final' else None}
            else:
                answer=multi._answer(req,True) if bundle else single._answer(req,card.base)
                if phase=='search':initial=answer
            seen.add(f)
            write_atomic_bytes(f.with_name('response.json'),json_bytes(dict(request_id=req['request_id'],
                            request_sha256=req['request_sha256'],raw_response=json.dumps(answer))))
        status=c.get(path)
        assert status.is_success,status.text
        value=status.json()
        if value['stage'] in ('completed','reported','failed','deferred','cancelled'):break
        sleep(.04)
    if failure is not None:
        assert value['stage']=='failed' and value['checkpoint_blocked'],(value,called,phases)
        assert _counts(reg)==expected[failure[0]]
        assert [e.phase for e in fake.journal.events]==(called+[failure[0]] if failure[1]=='uncertain' else called)
        assert fake.calls==list(range(len(called)+1))
        assert c.get(p+'/files/report').status_code==404
        return chosen,called
    assert value['stage']==('completed' if terminal=='final' else 'reported'),(value,called,phases)
    assert called==(['source','intake_committed','confirmation','confirmation_committed','final','final_committed']
        if terminal=='final' else ['source','intake_committed','closed'] if terminal=='report' else
        ['source','intake_committed','confirmation','confirmation_committed','closed'])
    assert [e.phase for e in fake.journal.events]==called and fake.calls==list(range(len(called)))
    return chosen,called


@pytest.mark.parametrize('bundle,terminal',[(False,'final'),(True,'final'),(False,'report'),(True,'postreport')])
def test_checkpoint_guarded_http_success_and_restart(tmp_path,bundle,terminal):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=30)
    expected=[1,0 if terminal=='report' else 1,int(terminal=='final')]
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        cid,called=_drive(c,rt,reg,card,pid,cfg,fake,bundle=bundle,terminal=terminal)
        p='/api/projects/'+pid
        report=p+'/files/'+('report' if terminal=='final' else 'development_report')
        result=c.get(report)
        assert result.is_success and _counts(reg)==expected
        v=c.get(p).json()
        assert v['recovery_guarded'] and v['counts_toward_100'] is False
        assert [r['role_selected'] for r in v['native_experiments']]==[cid is not None,False]
        assert [r['status'] for r in v['native_experiments']]==['measured','measured']
        assert len(v['predictions'])==0 and not v['official_evaluation']
        assert c.post(route,json=body).status_code==409
        def predict(client):
            raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else
                 (','.join(single.HEADER[:2])+'\n81,4\n82,5\n').encode())
            endpoint=p+('/predict-bundle-fact' if bundle else '/predict')
            res=client.post(endpoint,files={'file':('new.csv',raw)})
            assert res.is_success,res.text
            data=client.get(p+'/files/'+res.json()['id'])
            assert data.is_success and data.text.startswith('prediction\n')
            forbidden=(multi.csv_bytes([multi.HEADER+['result'],['z','01',40,1]]) if bundle else
                       b'height,width,result\n81,4,1\n')
            assert client.post(endpoint,files={'file':('labeled.csv',forbidden)}).status_code==409
            return data.content
        if terminal=='final':
            pred_before=predict(c)
    # A recovery-marked registry may not treat local files or even a local status
    # as a durable externally checked publication.
    with _client(app(NativeLoopAdmissionRuntime(rt.private_root,reg))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(report).status_code==404 and c.get(p).json()['report'] is False
    with _client(app(_restore(rt,reg,cfg,fake))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(report).content==result.content
        assert c.get(p).json()['checkpoint_phase']==called[-1]
        if terminal=='final':
            assert predict(c)==pred_before
            assert len(c.get(p).json()['predictions'])==2
            assert c.get(p).json()['counts_toward_100'] is False
        else:
            assert c.get(p+'/files/report').status_code==404
            assert c.post(p+'/predict',files={'file':('dummy.csv',b'x\n1\n')}).status_code==409
        assert _counts(reg)==expected
    # This HTTP flow never emits a completed-100 checkpoint.
    assert 'completed' not in [e.phase for e in fake.journal.events]
    # Exact independently supplied receipt identity must match the *same*
    # locally verified measurement, not merely have the right phase name.
    phases=[e.phase for e in fake.journal.events]
    target='final_committed' if terminal=='final' else 'confirmation_committed' if terminal=='postreport' else 'intake_committed'
    at=phases.index(target)
    prefix=fake.journal.events[:at+1]
    wrong_pin='f'*64 if prefix[-1].evidence_sha256!='f'*64 else 'e'*64
    wrong=replace(fake.journal,events=prefix[:-1]+(replace(prefix[-1],evidence_sha256=wrong_pin),))
    wrong_cfg=replace(cfg,initial_version=len(prefix),initial_journal_bytes=wrong.bytes,
                      expected_initial_checkpoint_sha256=wrong.sha256,reviewed_cards=())
    with _client(app(NativeLoopAdmissionRuntime(rt.private_root,reg,recovery=wrong_cfg))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(report).status_code==404 and not c.get(p).json()['report']
    assert _counts(reg)==expected


def test_legacy_launcher_cannot_attach_to_recovery_marked_registry(tmp_path):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path)
    # Even a plausible host-provided legacy callback cannot launch on a mark.
    with pytest.raises(ValueError,match='Recovery-marked'):
        studio.create_app(tmp_path/'legacy',ORIGIN,'start',root=ROOT,assessment_registry=reg,assessment_launcher=lambda **kw:None)
    with _client(app(rt)) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        for kind in ('combined','archive','temporal','bundle','equivalence'):
            route='/api/'+kind+'-sources'
            assert c.get(route).json()['enabled'] is False
            assert c.post(route+'/abc/start',json={'name':'old','message':'old','research_mode':'team','consent':True}).status_code==409
    assert _counts(reg)==[0,0,0]


@pytest.mark.parametrize('failure',[
    ('intake_committed','reject'),
    ('confirmation','reject'),
    ('confirmation_committed','reject'),
    ('final','uncertain'),
    ('final_committed','reject'),
])
def test_later_checkpoint_failure_never_advances_or_publishes_unverified_final(tmp_path,failure):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,timeout=4)
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        _,called=_drive(c,rt,reg,card,pid,cfg,fake,bundle=False,terminal='final',failure=failure)
        p='/api/projects/'+pid
        status=c.get('/api/native-loop-admissions/'+pid).json()
        assert status['stage']=='failed' and status['checkpoint_phase']==called[-1]
        assert status['checkpoint_blocked'] and not c.get(p).json()['report']
        assert c.post(p+'/predict',files={'file':('new.csv',b'height,width\n81,4\n')}).status_code==409
        assert c.post(route,json=body).status_code==409
        counts=_counts(reg)
    with _client(app(_restore(rt,reg,cfg,fake))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(p+'/files/report').status_code==404
        assert c.get(p).json()['counts_toward_100'] is False
        assert c.post(p+'/predict',files={'file':('new.csv',b'height,width\n81,4\n')}).status_code==409
    assert _counts(reg)==counts


def test_live_enabled_recovery_card_without_checkpoint_ack_never_calls_source(tmp_path):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,timeout=5,live=True)
    with _client(app(rt)) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        entry,=c.get('/api/native-loop-sources').json()['sources']
        assert entry['fixture_only'] is False and entry['recovery_guarded'] is True and entry['available']
        route='/api/native-loop-sources/'+entry['handle']+'/start'
        body={k:entry[k] for k in ('name','message','research_mode')}|{'consent':True}
        res=c.post(route,json=body)
        assert res.is_success,res.text
        pid=res.json()['id']
        _await_checkpoint(c,rt,pid,'source')
        for _ in range(300):
            status=c.get('/api/native-loop-admissions/'+pid).json()
            if status['stage']=='failed':break
            sleep(.04)
        assert status['stage']=='failed' and status['checkpoint_blocked'] is True
        assert not list((rt.private_root/pid/'mailbox').glob('*/request.json'))
        assert _counts(reg)==[0,0,0] and not fake.journal.events and fake.calls==[]
        assert not (rt.private_root/pid/'evaluator').exists()
        assert c.post(route,json=body).status_code==409
    assert not card.base.fixture_only
