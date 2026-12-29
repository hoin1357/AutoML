"""Actual owned original Studio subprocess, narrow relay, invented connector only.

No real source, provider, Library, network publisher, epoch or official count.
The parent supplies independently retained synthetic connector pins and returns
whole fake native tool results; only the trusted child derives each checkpoint
from its original parked app, role/evaluator evidence and current journal.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic,sleep
from uuid import uuid4

import pytest

from harness._artifact_io import sha256
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_serving_process import ServingLaunchConfig,TrustedServingSupervisor
from harness.model_lab.app_evaluator_process import _registry_config
from harness.studio_native_loop_publication import NativeLoopPublication
from harness.recovery_publication_backup import observe_new_prediction
from test_studio_recovery_checkpoint_e2e import _recovery_host,_counts,_restore,_client
from test_recovery_host_relay_integration import PHASES,BEFORE,_respond_roles
import test_studio_bundle_native_e2e as multi

pytestmark=pytest.mark.local_contract


class _NativeFixtureConnector:
    """Actual-shaped native results and one independent CAS write per callback."""
    authorization='a'*64  # invented fixture authorization, no actual ACL claim

    def __init__(self,fake,registry,*,fault=None):
        self.fake,self.registry=fake,registry
        self.fault=fault
        self.calls=[]
        self.read_versions=[]
        self.scope_versions=[]
        self.meta_versions=[]
        self.prior_read=None

    def read(self,args):
        # Current-head read only: never select a historical version.
        assert args==self.fake.pin().read_args()
        v=self.fake.version
        self.read_versions.append(v)
        actual=self.fake.native_read(args)
        if self.fault and self.calls and self.calls[-1][1]==self.fault[0] and self.fault[1]=='stale_current_read':
            # CAS happened exactly once. The connector returns an otherwise
            # valid-shaped OLD native result, not current-head proof.
            assert self.prior_read is not None and v==self.calls[-1][0]+1
            return self.prior_read
        self.prior_read=actual
        return actual

    def metadata(self,args):
        from harness.recovery_connector_adapter import checkpoint_metadata_args
        from harness.recovery_library_operator import LibraryReadback
        v,raw=self.fake.read()
        assert args==checkpoint_metadata_args(self.fake.pin(),LibraryReadback(v,raw,f'synthetic-{v}'))
        self.meta_versions.append(self.fake.version)
        return {'structuredContent':{'results':[self.fake.metadata]}}

    def scope(self,pin,prior,metadata):
        from harness.recovery_connector_adapter import PrivateCheckpointScopeEvidence,checkpoint_pin_sha256,native_metadata_sha256
        assert pin==self.fake.pin() and metadata==self.fake.metadata
        assert prior.content_file_id==f'synthetic-{pin.version}'
        self.scope_versions.append(pin.version)
        return PrivateCheckpointScopeEvidence(review_id=uuid4().hex,pin_sha256=checkpoint_pin_sha256(pin),
                 content_file_id=prior.content_file_id,native_metadata_sha256=native_metadata_sha256(metadata),
                 authorization_sha256=self.authorization,current_scope_sha256='b'*64,
                 evidence_kind='invented_fixture',scope='owner_private_checkpoint_only')

    def replace(self,args):
        version=self.fake.version
        assert args['expected_current_version']==version and args['library_file_id']==self.fake.library_id
        path=Path(args['file'])
        assert path.name==self.fake.basename and path.is_absolute()
        j=RecoveryCheckpointJournal.read(path.read_bytes())
        old=self.fake.journal
        assert j.events[:-1]==old.events and len(j.events)==len(old.events)+1
        phase=j.events[-1].phase
        assert phase==PHASES[version] and _counts(self.registry)==BEFORE[phase]
        self.calls.append((version,phase))
        result=self.fake.native_replace(args)
        assert self.fake.version==version+1
        if self.fault==(phase,'withheld_replacement'):
            raise OSError('Invented native replacement result withheld after CAS.')
        return result


def _make_adapter(supervisor,card,connector,stage):
    from harness.recovery_connector_adapter import NativeCheckpointConnectorAdapter
    return NativeCheckpointConnectorAdapter(supervisor,pin=connector.fake.pin(),
            creation_result=connector.fake.creation,staging_directory=stage,
            expected_authorization_sha256=connector.authorization,fixture_source=card.base.source,
            read=connector.read,replace=connector.replace,read_current_metadata=connector.metadata,
            review_scope=connector.scope,timeout_seconds=60)


def _service(adapter,pending):
    # Identity fields come only from the live typed child-owned pending probe.
    # The adapter checks that the same exact child remains parked; no caller
    # evidence hash, checkpoint path or ReviewedTransition is accepted.
    return adapter.service(project_id=pending.project_id,phase=pending.phase,
                           source_binding_sha256=pending.source_binding_sha256)


def _start_supervised(tmp_path,bundle,*,fault=None):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=45 if fault is None else 12)
    storage=tmp_path/'projects';storage.mkdir(mode=0o700)
    launch=ServingLaunchConfig(_registry_config(reg),cfg,rt.private_root,storage,(card,))
    sup=TrustedServingSupervisor(launch)
    stage=tmp_path/'invented-private-connector-stage';stage.mkdir(mode=0o700)
    connector=_NativeFixtureConnector(fake,reg,fault=fault)
    sup.configure_checkpoint_bridge(pin=fake.pin(),creation_result=fake.creation,staging_directory=stage,
                                     expected_authorization_sha256=connector.authorization)
    try:
        client=sup.start()
        entry,=client.get('/api/native-loop-sources').json()['sources']
        assert entry['fixture_only'] and entry['available']
        route='/api/native-loop-sources/'+entry['handle']+'/start'
        body={k:entry[k] for k in ('name','message','research_mode')}|{'consent':True}
        r=client.post(route,json=body);assert r.is_success,r.text
        return rt,reg,card,app,cfg,fake,sup,client,r.json()['id'],route,body,connector,stage
    except BaseException:
        sup.close()
        raise


def _drive_child(supervisor,client,rt,reg,card,pid,connector,adapter,*,bundle):
    admission='/api/native-loop-admissions/'+pid
    project='/api/projects/'+pid
    directory=rt.private_root/pid/'checkpoint'
    seen_requests=set();seen_roles=set();role_history=[];choice={};phases=[]
    until=monotonic()+180
    while monotonic()<until:
        state=client.get(admission).json()
        # Check only that the actual child is parked on its live request. The
        # parent adapter chooses the exact current stage and reconstructs its
        # independent evidence; never pass the request file, phase, or digest.
        pending=[p for p in directory.glob('*.request.json') if p not in seen_requests]
        if pending:
            request,=pending
            state=client.get(admission).json()
            phase=state['checkpoint_waiting_phase']
            assert phase==PHASES[len(phases)] and _counts(reg)==BEFORE[phase]
            assert client.get(project+'/files/report').status_code==404
            pending=supervisor.pending_checkpoint()
            assert pending is not None and pending.project_id==pid and pending.phase==phase
            assert pending.expected_version==len(phases) and pending.prior_checkpoint_sha256==connector.fake.pin().checkpoint_sha256
            assert pending.source_binding_sha256==card.base.source.binding_sha256
            before=tuple(connector.calls)
            if connector.fault and phase==connector.fault[0]:
                with pytest.raises((ValueError,OSError,RuntimeError,TimeoutError,EOFError)):
                    _service(adapter,pending)
                assert tuple(connector.calls)==before+((len(phases),phase),)
                assert connector.fake.version==len(phases)+1 and connector.fake.journal.events[-1].phase==phase
                assert not request.with_name(request.name.replace('.request.json','.response.json')).exists()
                assert _counts(reg)==BEFORE[phase]
                return tuple(phases),tuple(role_history),(request,pending)
            _service(adapter,pending)
            assert tuple(connector.calls)==before+((len(phases),phase),)
            assert connector.fake.version==len(phases)+1 and connector.fake.version in connector.read_versions
            assert connector.fake.journal.events[-1].phase==phase
            phases.append(phase);seen_requests.add(request)
        mailbox=rt.private_root/pid/'mailbox'
        if 'source' not in phases:
            assert not list(mailbox.glob('*/request.json'))
        elif 'intake_committed' not in phases:
            assert all(json.loads(f.read_bytes())['native_phase'] in ('join','outer','inner')
                       for f in mailbox.glob('*/request.json'))
        elif 'confirmation_committed' not in phases:
            assert all(json.loads(f.read_bytes())['native_phase']!='prefinal' for f in mailbox.glob('*/request.json'))
        _respond_roles(rt,pid,card,reg,seen_roles,role_history,choice,bundle)
        state=client.get(admission).json()
        if state['stage'] in ('completed','reported','deferred','cancelled','failed'):break
        sleep(.03)
    else:raise AssertionError('Invented original Studio subprocess did not settle.')
    assert state['stage']=='completed' and tuple(phases)==PHASES
    return tuple(phases),tuple(role_history),None


@pytest.mark.parametrize('bundle',[False,True])
def test_owned_original_child_uses_typed_connector_for_every_checkpoint_and_real_restart(tmp_path,bundle):
    rt,reg,card,app,cfg,fake,sup,client,pid,route,body,connector,stage=_start_supervised(tmp_path,bundle)
    try:
        adapter=_make_adapter(sup,card,connector,stage)
        phases,roles,failed=_drive_child(sup,client,rt,reg,card,pid,connector,adapter,bundle=bundle)
        assert failed is None and phases==PHASES and roles[-1]=='prefinal'
        assert tuple(p for _,p in connector.calls)==PHASES and fake.calls==list(range(6))
        assert connector.read_versions==[v for i in range(6) for v in (i,i,i+1)]
        assert connector.scope_versions==connector.meta_versions==[v for i in range(6) for v in (i,i,i+1)]
        assert adapter.pin==sup.checkpoint_pin==fake.pin() and not adapter.blocked
        assert _counts(reg)==[1,1,1] and fake.journal.events[-1].phase=='final_committed'
        project='/api/projects/'+pid
        view=client.get(project).json()
        assert view['assessment_verified'] and view['counts_toward_100'] is False and not view['official_evaluation']
        report=client.get(project+'/files/markdown').content
        template=client.get(project+'/files/template').content
        mirror=NativeLoopPublication(_restore(rt,reg,cfg,fake))
        raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else b'height,width\n81,4\n82,5\n')
        j=fake.journal
        fresh=lambda source,h,o:source==card.base.source and h==sha256(raw) and o=='c'*64
        args=dict(project_id=pid,source=card.base.source,binding=cfg.binding,journal=j,expected_checkpoint_sha256=j.sha256,
               new_input=raw,expected_input_sha256=sha256(raw),input_origin_sha256='c'*64,
               boot_id=sup.current_boot_id(),verify_fresh_input=fresh,supervisor=sup,current_version=fake.version)
        # Actually submit one target-free prediction to the original owned app
        # then positively verify the same persisted result in the restarted app.
        before=observe_new_prediction(mirror,client,**args)
        with pytest.raises(ValueError):observe_new_prediction(mirror,client,**args)
        prediction=client.get(project+'/files/'+before.prediction_id).content
        evidence=sup.restart_publication(before=before,current_journal=j,current_version=fake.version)
        assert evidence.synthetic and evidence.new_boot_id!=evidence.old_boot_id
        after=sup.client
        assert after.get(project+'/files/markdown').content==report
        assert after.get(project+'/files/template').content==template
        assert after.get(project+'/files/'+before.prediction_id).content==prediction
        assert after.get(project).json()['counts_toward_100'] is False
        assert after.post(project+'/predict',files={'file':('new.csv',raw)}).status_code==403
        assert fake.calls==list(range(6)) and _counts(reg)==[1,1,1]
        assert tuple(e.phase for e in fake.journal.events)==PHASES
    finally:sup.close()


def test_owned_child_cannot_dispatch_arbitrary_requested_phase(tmp_path):
    # The original fixture app is parked on source, with no role/source body.
    # Requesting a different caller phase must burn the handoff, not create
    # an arbitrary future transition or expose a CAS callback.
    rt,reg,card,app,cfg,fake,sup,client,pid,route,body,connector,stage=_start_supervised(tmp_path,False,fault=('source','wrong_phase'))
    try:
        adapter=_make_adapter(sup,card,connector,stage)
        pending=None;until=monotonic()+10
        while pending is None and monotonic()<until:
            pending=sup.pending_checkpoint()
            if pending is None:sleep(.035)
        assert pending is not None and pending.project_id==pid and pending.phase=='source'
        with pytest.raises(ValueError):adapter.service(project_id=pid,phase='confirmation',source_binding_sha256=pending.source_binding_sha256)
        assert adapter.blocked and not connector.calls and not connector.read_versions and not connector.scope_versions
        with pytest.raises(ValueError):_service(adapter,pending)
        assert not connector.calls and not connector.read_versions and _counts(reg)==[0,0,0]
        assert not list((rt.private_root/pid/'mailbox').glob('*/request.json'))
        assert not (rt.private_root/pid/'evaluator').exists()
        assert client.post('/api/native-loop-admissions/'+pid+'/cancel').is_success
    finally:sup.close()
    assert _counts(reg)==[0,0,0] and not fake.calls and not fake.journal.events


@pytest.mark.parametrize('bundle,fault',[(False,('confirmation','withheld_replacement')),
                                        (True,('final','stale_current_read'))])
def test_owned_child_uncertain_native_result_never_local_score_or_repeat_dispatch(tmp_path,bundle,fault):
    rt,reg,card,app,cfg,fake,sup,client,pid,route,body,connector,stage=_start_supervised(tmp_path,bundle,fault=fault)
    try:
        adapter=_make_adapter(sup,card,connector,stage)
        phases,roles,failed=_drive_child(sup,client,rt,reg,card,pid,connector,adapter,bundle=bundle)
        stop=PHASES.index(fault[0]);assert failed is not None and phases==PHASES[:stop]
        failed,failed_pending=failed
        assert fake.calls==list(range(stop+1)) and _counts(reg)==BEFORE[fault[0]]
        assert adapter.blocked and adapter.pin.version==sup.checkpoint_pin.version==stop
        assert tuple(e.phase for e in fake.journal.events)==PHASES[:stop+1]
        calls,reads=tuple(connector.calls),tuple(connector.read_versions)
        # Lost or stale native result burns this live dispatch; never call a
        # connector again or reconstruct the same operation from current head.
        with pytest.raises((ValueError,OSError,RuntimeError,TimeoutError,EOFError)):_service(adapter,failed_pending)
        assert tuple(connector.calls)==calls and tuple(connector.read_versions)==reads
        # Observe the original child's terminal wait failure, or its owned
        # supervised exit if the private relay was lost. Never manufacture an
        # ACK or stop an otherwise scoring app to make this test pass.
        import httpx
        until=monotonic()+cfg.timeout_seconds+8
        while monotonic()<until:
            if client.is_closed:break
            try:status=client.get('/api/native-loop-admissions/'+pid).json()
            except httpx.HTTPError:break
            assert status['stage'] not in ('completed','reported')
            assert _counts(reg)==BEFORE[fault[0]]
            if status['stage'] in ('failed','cancelled'):break
            sleep(.03)
        else:raise AssertionError('Uncertain native result did not terminate the original child wait.')
    finally:sup.close()
    assert _counts(reg)==BEFORE[fault[0]] and not failed.with_name(failed.name.replace('.request.json','.response.json')).exists()
    # Same reviewed card remains unavailable even with the independently
    # observed external last head (which contains the uncertain spent phase).
    v,raw=fake.read()
    prior=replace(cfg,initial_version=v,initial_journal_bytes=raw,expected_initial_checkpoint_sha256=sha256(raw))
    reopened=NativeLoopAdmissionRuntime(rt.private_root,reg,sources=(card,),recovery=prior)
    with _client(app(reopened)) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        project='/api/projects/'+pid
        view=c.get(project).json()
        assert not view['report'] and not view['official_evaluation'] and view['counts_toward_100'] is False
        assert c.get(project+'/files/report').status_code==404
        entry,=c.get('/api/native-loop-sources').json()['sources']
        assert not entry['available'] and c.post('/api/native-loop-sources/'+entry['handle']+'/start',json=body).status_code==409
    assert _counts(reg)==BEFORE[fault[0]] and fake.read()==(v,raw) and fake.calls==list(range(stop+1))
