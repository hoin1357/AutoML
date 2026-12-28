"""Terminal native evidence over the actual Studio HTTP fixture flow.

Everything here is invented. The actual-shaped documentary no-ACK test uses
only a reserved .test locator; it never permits a role call or source fetch.
The close tests use the original synthetic app role responses and typed host
review, not caller-declared evidence or a hand-constructed journal transition.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic,sleep

import pytest

from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_checkpoint_mailbox import claim_checkpoint_request
from harness.recovery_host_relay import LibraryHostRelay,HostRequest
from harness.recovery_library_operator import prepare_library_checkpoint
from test_studio_recovery_checkpoint_e2e import _recovery_host,_counts,_client,_start,_await_checkpoint
from test_recovery_host_relay_integration import _InventedNativeToolProbe,_HostRig,BEFORE
import test_recovery_host_relay_integration as host_e2e
import test_studio_bundle_native_e2e as multi
import test_studio_equivalence_native_e2e as single

pytestmark=pytest.mark.local_contract


class _TerminalProbe(_InventedNativeToolProbe):
    """Same native-shaped mock connector, including its only CAS write point."""
    def __init__(self,fake,registry,client,pid,*,expected,counts):
        super().__init__(fake,registry,client,pid)
        self.expected,self.closed_counts=expected,counts

    def replace(self,args):
        expected_version=self.fake.version
        assert args['expected_current_version']==expected_version
        assert args['library_file_id']==self.fake.library_id
        payload=Path(args['file'])
        assert payload.is_absolute() and payload.name==self.fake.basename
        j=RecoveryCheckpointJournal.read(payload.read_bytes())
        assert j.events[:-1]==self.fake.journal.events
        phase=j.events[-1].phase
        assert len(j.events)==expected_version+1 and phase==self.expected[expected_version]
        assert _counts(self.registry)==(self.closed_counts if phase=='closed' else BEFORE[phase])
        self.calls.append((expected_version,phase))
        return self.fake.native_replace(args)


class _TerminalHostRig(_HostRig):
    """Extend the trusted test host only for its original parked app's close.

    Do not accept a phase, evidence value or arbitrary ReviewedTransition from
    the test driver. The current live app stage determines the typed reviewer.
    """
    def service_pending(self):
        rt,pid,card,cfg,probe=self.runtime,self.pid,self.card,self.cfg,self.probe
        if rt.status(pid)['checkpoint_waiting_phase']!='closed':
            return super().service_pending()
        if self.blocked:raise ValueError('Invented host blocked; no retry.')
        from harness.recovery_host_closed_review import NativeHostClosedReviewContext
        root=rt.private_root/pid
        request=root/'checkpoint'/f'checkpoint-{cfg.binding.epoch_id}-v{self.pin.version}.request.json'
        relay=None
        try:
            op=prepare_library_checkpoint(request,staging_directory=self.staging,pin=self.pin,
                    prior_current_read=probe.read(self.pin.read_args()),binding=cfg.binding,
                    expected_binding_sha256=cfg.expected_binding_sha256,manifest=cfg.manifest,
                    reviewed_transition=None,creation_result=probe.fake.creation,
                    native_metadata=probe.metadata(),current_private_scope=probe.owner_private,
                    native_host_review=NativeHostClosedReviewContext(rt,pid,card))
            relay=LibraryHostRelay(op,timeout_seconds=cfg.timeout_seconds,
                                 cancelled=lambda:rt.status(pid)['cancel_requested'])
            self.relays.append(relay)
            raw=relay.begin()
            for step,callback in (('replace',probe.replace),('read',probe.read)):
                frame=HostRequest.read(raw)
                assert frame.step==step
                self.steps.append((self.pin.version,frame.step))
                raw=relay.accept_result(frame.result_bytes(callback(frame.args)))
            path,pin=raw
            assert path.is_file() and relay.state=='done' and pin.version==self.pin.version+1
            self.pin=pin
            return path,pin
        except BaseException:
            if relay is not None:relay.abort()
            self.blocked=True
            raise


def _respond_terminal_roles(rt,pid,card,seen,stages,choice,*,bundle,terminal):
    for path in sorted((rt.private_root/pid/'mailbox').glob('*/request.json')):
        if path in seen:continue
        doc=json.loads(path.read_bytes());stage=doc['native_phase']
        context=json.loads(doc['messages'][1][1]);stages.append(stage)
        if terminal=='defer':
            assert stage==('join' if bundle else 'outer') and len(stages)==1
            answer={'action':'defer','plan':None,'reason':'Invented role explicitly defers before source acquisition.'}
        elif stage=='decision_1':
            initial=choice['initial']
            answer={'action':'measure','seed':initial['seed']+1,'experiment':initial['experiment']}
        elif stage=='decision_2':
            history=context['history']
            assert len(history)==2 and all(h['status']=='measured' for h in history)
            if terminal=='report':
                answer={'action':'report'}
            else:
                assert terminal=='postreport'
                choice['candidate']=history[0]['candidate_id']
                answer={'action':'freeze','candidate_id':choice['candidate']}
        elif stage=='prefinal':
            assert terminal=='postreport' and context['candidate_id']==choice['candidate']
            answer={'action':'report','candidate_id':None}
        else:
            answer=multi._answer(doc,True) if bundle else single._answer(doc,card.base)
            if stage=='search':choice['initial']=answer
        seen.add(path)
        write_atomic_bytes(path.with_name('response.json'),json_bytes(dict(request_id=doc['request_id'],
                       request_sha256=doc['request_sha256'],raw_response=json.dumps(answer))))


@pytest.mark.parametrize('bundle,terminal',[(False,'defer'),(True,'report'),(False,'postreport')])
def test_explicit_original_app_terminal_close_via_typed_host_and_native_relay(tmp_path,bundle,terminal):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=30)
    expected={'defer':('source','closed'),
              'report':('source','intake_committed','closed'),
              'postreport':('source','intake_committed','confirmation','confirmation_committed','closed')}[terminal]
    counts={'defer':[0,0,0],'report':[1,0,0],'postreport':[1,1,0]}[terminal]
    stage=tmp_path/'invented-terminal-operator';stage.mkdir(mode=0o700)
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        probe=_TerminalProbe(fake,reg,c,pid,expected=expected,counts=counts)
        rig=_TerminalHostRig(rt,pid,card,cfg,probe,stage)
        admission='/api/native-loop-admissions/'+pid;project='/api/projects/'+pid
        directory=rt.private_root/pid/'checkpoint'
        seen_requests=set();seen_roles=set();phases=[];roles=[];choice={}
        until=monotonic()+120
        while monotonic()<until:
            state=c.get(admission).json()
            pending=[p for p in directory.glob('*.request.json') if p not in seen_requests]
            if pending:
                req,=pending
                state=c.get(admission).json()
                phase=state['checkpoint_waiting_phase']
                assert phase==expected[len(phases)]
                assert c.get(project+'/files/report').status_code==404
                prior=tuple(probe.calls)
                # Strict typed app review and exact native two-call relay.
                rig.service_pending()
                assert tuple(probe.calls)==prior+((len(phases),phase),)
                phases.append(phase);seen_requests.add(req)
            _respond_terminal_roles(rt,pid,card,seen_roles,roles,choice,bundle=bundle,terminal=terminal)
            state=c.get(admission).json()
            if state['stage'] in ('deferred','reported','failed','cancelled','completed'):break
            sleep(.03)
        else:raise AssertionError('Invented terminal run never settled.')
        assert state['stage']==('deferred' if terminal=='defer' else 'reported'),(state,phases,roles)
        assert tuple(phases)==expected and tuple(e.phase for e in fake.journal.events)==expected
        assert all(r.state=='done' for r in rig.relays)
        assert rig.steps==[(i,step) for i in range(len(expected)) for step in ('replace','read')]
        assert fake.calls==list(range(len(expected))) and _counts(reg)==counts
        assert c.post(route,json=body).status_code==409
        assert c.get(project+'/files/report').status_code==404
        view=c.get(project).json()
        assert view['counts_toward_100'] is False and not view['official_evaluation'] and not view['can_predict']
        if terminal=='defer':
            assert not (rt.private_root/pid/'evaluator').exists()
            assert len(roles)==1 and not view['report']
            dev=None
        else:
            assert roles[-1]==('decision_2' if terminal=='report' else 'prefinal')
            dev_res=c.get(project+'/files/development_report');assert dev_res.is_success
            dev=dev_res.content
    v,raw=fake.read()
    reopened=NativeLoopAdmissionRuntime(rt.private_root,reg,sources=(card,),recovery=replace(cfg,
                    initial_version=v,initial_journal_bytes=raw,expected_initial_checkpoint_sha256=sha256(raw)))
    with _client(app(reopened)) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        view=c.get(project).json()
        assert view['checkpoint_phase']=='closed' and not view['official_evaluation'] and not view['can_predict']
        assert view['counts_toward_100'] is False and c.get(project+'/files/report').status_code==404
        if dev is None:assert not view['report']
        else:assert c.get(project+'/files/development_report').content==dev
        entry,=c.get('/api/native-loop-sources').json()['sources']
        assert entry['available'] is False and _counts(reg)==counts
    assert fake.calls==list(range(len(expected)))


def test_typed_close_refuses_changed_original_terminal_role_before_cas(tmp_path):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,timeout=8)
    staging=tmp_path/'invented-terminal-operator';staging.mkdir(mode=0o700)
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        probe=_TerminalProbe(fake,reg,c,pid,expected=('source','closed'),counts=[0,0,0])
        rig=_TerminalHostRig(rt,pid,card,cfg,probe,staging)
        _await_checkpoint(c,rt,pid,'source');rig.service_pending()
        seen=set();roles=[];choice={}
        until=monotonic()+20
        while not seen and monotonic()<until:
            _respond_terminal_roles(rt,pid,card,seen,roles,choice,bundle=False,terminal='defer')
            sleep(.03)
        role_request,=seen
        request,state=_await_checkpoint(c,rt,pid,'closed')
        assert state['checkpoint_waiting_phase']=='closed' and _counts(reg)==[0,0,0]
        response=role_request.with_name('response.json');doc=json.loads(response.read_bytes())
        # The original app has already proposed a close. A different explicit
        # reason is still a valid terminal answer but is not that exact original
        # settled role evidence. The typed reviewer must reconstruct and refuse.
        alternate=json.loads(doc['raw_response']);alternate['reason']='Invented substituted terminal reason.'
        write_atomic_bytes(response,json_bytes(doc|{'raw_response':json.dumps(alternate)}))
        with pytest.raises((ValueError,OSError)):
            rig.service_pending()
        assert rig.blocked and probe.calls==[(0,'source')] and fake.calls==[0]
        assert not request.with_name(request.name.replace('.request.json','.response.json')).exists()
        assert _counts(reg)==[0,0,0]
        admission='/api/native-loop-admissions/'+pid
        until=monotonic()+20
        while monotonic()<until:
            status=c.get(admission).json()
            if status['stage']=='failed':break
            sleep(.03)
        assert status['stage']=='failed' and status['checkpoint_blocked']
        assert c.post(route,json=body).status_code==409
        project='/api/projects/'+pid
        assert not c.get(project).json()['report'] and c.get(project+'/files/report').status_code==404
    assert _counts(reg)==[0,0,0] and tuple(x.phase for x in fake.journal.events)==('source',)


def test_documentary_actual_style_new_wire_refuses_downgrade_without_any_source_or_role(tmp_path):
    rt,reg,card,app,cfg,fake=_recovery_host(tmp_path,timeout=15,live=True)
    assert not card.base.fixture_only
    with _client(app(rt)) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        entry,=c.get('/api/native-loop-sources').json()['sources']
        assert entry['available'] and not entry['fixture_only']
        body={k:entry[k] for k in ('name','message','research_mode')}|{'consent':True}
        res=c.post('/api/native-loop-sources/'+entry['handle']+'/start',json=body);assert res.is_success
        pid=res.json()['id']
        request,state=_await_checkpoint(c,rt,pid,'source')
        doc=json.loads(request.read_bytes())
        assert state['checkpoint_waiting_phase']=='source' and doc['schema_version']=='recovery-native-checkpoint-request.v3'
        # Downgrade a disposable local request. It is otherwise canonical and
        # internally consistent, exactly the shape the old native v1 operator
        # would have treated as a generic transition. No actual source permit.
        write_atomic_bytes(request,json_bytes(doc|{'schema_version':'recovery-checkpoint-request.v1'}))
        pin=fake.pin()
        v,raw=fake.read()
        assert v==0 and pin.version==0
        with pytest.raises(ValueError):
            claim_checkpoint_request(request,binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,
                    manifest=cfg.manifest,expected_store_identity_sha256=cfg.expected_store_identity_sha256,
                    current_version=v,current_journal_bytes=raw)
        assert not list(request.parent.glob('*.claim')) and not fake.calls and _counts(reg)==[0,0,0]
        admission='/api/native-loop-admissions/'+pid
        assert c.post(admission+'/cancel').is_success
        until=monotonic()+10
        while monotonic()<until:
            status=c.get(admission).json()
            if status['stage']=='cancelled':break
            sleep(.03)
        assert status['stage']=='cancelled' and status['checkpoint_blocked']
        assert not (rt.private_root/pid/'evaluator').exists()
        assert not list((rt.private_root/pid/'mailbox').glob('*/request.json'))
        assert not list(request.parent.glob('*.response.json')) and _counts(reg)==[0,0,0] and not fake.calls
    assert not fake.journal.events


@pytest.mark.parametrize('bundle',[False,True])
def test_normal_http_final_committed_is_not_durable_completed(tmp_path,bundle):
    # Reuse the full app/strict native relay/prediction/restart fixture from
    # Stage20, including its assertions that the exact journal ends with
    # final_committed, no completed event exists, and official/count flags
    # stay false. Stage21 typed completion is a separate evidence operation.
    host_e2e.test_native_host_relay_app_owns_every_phase_and_reread(tmp_path,bundle)
