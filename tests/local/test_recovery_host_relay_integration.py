"""Host relay over actual Studio HTTP, with exclusively invented data and tool results.

The test caller supplies a reviewed synthetic card and project identity obtained
from HTTP admission. It never supplies a checkpoint evidence hash, a claimed
journal transition, source contents to the connector, or a score selection to
an operator. Only the fixture role mailbox receives the invented role replies.
"""
from dataclasses import replace
import json
from pathlib import Path
from time import monotonic,sleep

import pytest

from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from test_studio_recovery_checkpoint_e2e import _recovery_host,_counts,_client,_start
import test_studio_bundle_native_e2e as multi
import test_studio_equivalence_native_e2e as single

pytestmark=pytest.mark.local_contract
PHASES=('source','intake_committed','confirmation','confirmation_committed','final','final_committed')
BEFORE=dict(source=[0,0,0],intake_committed=[1,0,0],confirmation=[1,0,0],
            confirmation_committed=[1,1,0],final=[1,1,0],final_committed=[1,1,1])


class _InventedNativeToolProbe:
    """Actual-shaped native results around the fake independent CAS, never a live connector."""
    def __init__(self,fake,registry,client,pid,*,fault=None):
        self.fake,self.registry,self.client,self.pid=fake,registry,client,pid
        self.fault=fault
        self.calls=[]
        self.read_versions=[]
        self.meta_reads=[]
        self.scope_reads=[]

    def read(self,args):
        assert args==self.fake.pin().read_args()
        self.read_versions.append(self.fake.version)
        return self.fake.native_read(args)

    def metadata(self,*args,**kwargs):
        self.meta_reads.append((args,kwargs))
        return self.fake.metadata

    def owner_private(self,pin,file_id):
        self.scope_reads.append(pin.version)
        return pin==self.fake.pin() and file_id==f'synthetic-{pin.version}'

    def replace(self,args):
        # The native callback is the ONLY way the host implementation may
        # update this store. Observe, do not compute, the proposed transition.
        expected=self.fake.version
        assert args['expected_current_version']==expected
        assert args['library_file_id']==self.fake.library_id
        payload=Path(args['file'])
        assert payload.is_absolute() and payload.name==self.fake.basename
        proposed=RecoveryCheckpointJournal.read(payload.read_bytes())
        old=self.fake.journal
        assert proposed.events[:-1]==old.events and len(proposed.events)==len(old.events)+1
        event=proposed.events[-1]
        assert event.phase==PHASES[expected] and _counts(self.registry)==BEFORE[event.phase]
        self.calls.append((expected,event.phase))
        result=self.fake.native_replace(args)
        assert self.fake.version==expected+1
        if self.fault==(event.phase,'withhold_replacement_result'):
            # Committed, but the caller learns nothing about the outcome.
            # No retry or local score permit may follow.
            raise OSError('invented native replacement response withheld')
        if self.fault==(event.phase,'late_after_cancel'):
            # Real native-result shape, returned too late for this app run.
            admission='/api/native-loop-admissions/'+self.pid
            assert self.client.post(admission+'/cancel').is_success
            until=monotonic()+15
            while monotonic()<until:
                status=self.client.get(admission).json()
                if status['stage']=='cancelled':break
                sleep(.025)
            assert status['stage']=='cancelled' and status['checkpoint_blocked']
            # The independent spend remains committed in the fake store,
            # but it cannot reserve a new local score after cancellation.
            assert _counts(self.registry)==BEFORE[event.phase]
        return result


class _HostRig:
    """Test-only trusted host setup around the real two-call relay.

    Keep the returned verified pin locally across phases; never advance it
    from the fake store alone after a lost native result. The actual operator
    independently reconstructs each requested transition before native CAS.
    """
    def __init__(self,runtime,pid,card,cfg,probe,staging):
        self.runtime,self.pid,self.card,self.cfg=runtime,pid,card,cfg
        self.probe,self.staging=probe,staging
        self.pin=probe.fake.pin()  # only the independently known initial pin
        self.blocked=False
        self.relays=[]
        self.steps=[]

    def service_pending(self):
        from harness.recovery_library_operator import prepare_library_checkpoint,ScoreReviewContext
        from harness.recovery_host_review import NativeHostReviewContext
        from harness.recovery_host_relay import LibraryHostRelay,HostRequest
        if self.blocked:raise ValueError('Invented host already blocked; no retry.')
        rt,pid,card,cfg,probe=self.runtime,self.pid,self.card,self.cfg,self.probe
        # This is the trusted live host's current pending stage, not an
        # arbitrary phase/digest supplied by the caller or copied from request.
        status=rt.status(pid)
        phase=status['checkpoint_waiting_phase']
        p=rt.private_root/pid
        if phase not in PHASES:raise ValueError('No supported pending app checkpoint.')
        request=p/'checkpoint'/f'checkpoint-{cfg.binding.epoch_id}-v{self.pin.version}.request.json'
        context=(dict(score_review=ScoreReviewContext(project_dir=p,registry=rt.registry,
                      project_id=pid,bundle=status['source_kind']=='bundle',source=card.base.source,phase=phase))
                 if phase in ('confirmation','final') else
                 dict(native_host_review=NativeHostReviewContext(rt,pid,card,phase)))
        relay=None
        try:
            op=prepare_library_checkpoint(request,staging_directory=self.staging,pin=self.pin,
                    prior_current_read=probe.read(self.pin.read_args()),binding=cfg.binding,
                    expected_binding_sha256=cfg.expected_binding_sha256,manifest=cfg.manifest,
                    reviewed_transition=None,creation_result=probe.fake.creation,
                    native_metadata=probe.metadata(),current_private_scope=probe.owner_private,**context)
            relay=LibraryHostRelay(op,timeout_seconds=cfg.timeout_seconds,
                                 cancelled=lambda:rt.status(pid)['cancel_requested'])
            self.relays.append(relay)
            raw=relay.begin()
            for step,callback in (('replace',probe.replace),('read',probe.read)):
                frame=HostRequest.read(raw)
                assert frame.step==step
                self.steps.append((self.pin.version,frame.step))
                # Exact outbound call, entire unmodified native-shaped result.
                raw=relay.accept_result(frame.result_bytes(callback(frame.args)))
            path,pin=raw
            assert path.is_file() and relay.state=='done' and pin.version==self.pin.version+1
            self.pin=pin
            return path,pin
        except BaseException:
            if relay is not None:relay.abort()
            self.blocked=True
            raise


def _make_relay(runtime,pid,card,cfg,probe,staging):
    return _HostRig(runtime,pid,card,cfg,probe,staging)


def _service(relay):
    return relay.service_pending()


def _respond_roles(runtime,pid,card,registry,seen,role_history,choice,bundle):
    for path in sorted((runtime.private_root/pid/'mailbox').glob('*/request.json')):
        if path in seen:continue
        doc=json.loads(path.read_bytes());stage=doc['native_phase']
        context=json.loads(doc['messages'][1][1])
        role_history.append(stage)
        if stage=='decision_1':
            assert _counts(registry)==BEFORE['confirmation']
            initial=choice['initial']
            answer={'action':'measure','seed':initial['seed']+1,'experiment':initial['experiment']}
        elif stage=='decision_2':
            assert _counts(registry)==BEFORE['confirmation']
            history=context['history']
            assert len(history)==2 and all(h['status']=='measured' for h in history)
            choice['candidate']=history[0]['candidate_id']
            answer={'action':'freeze','candidate_id':choice['candidate']}
        elif stage=='prefinal':
            assert _counts(registry)==BEFORE['final'] and context['candidate_id']==choice['candidate']
            answer={'action':'evaluate_final','candidate_id':choice['candidate']}
        else:
            answer=multi._answer(doc,True) if bundle else single._answer(doc,card.base)
            if stage=='search':choice['initial']=answer
        seen.add(path)
        write_atomic_bytes(path.with_name('response.json'),json_bytes(dict(request_id=doc['request_id'],
                           request_sha256=doc['request_sha256'],raw_response=json.dumps(answer))))


def _exercise(c,runtime,registry,card,pid,cfg,probe,relay,*,bundle):
    admission='/api/native-loop-admissions/'+pid
    project='/api/projects/'+pid
    directory=runtime.private_root/pid/'checkpoint'
    serviced=[];seen_requests=set();seen_roles=set();role_history=[];choice={}
    until=monotonic()+180
    while monotonic()<until:
        # The driver only checks readiness of the host's live app. Do not pass
        # the new event's digest/phase/path into the service function. The
        # expected phase/list is a test assertion, not authority to transition.
        state=c.get(admission).json()
        pending=[p for p in directory.glob('*.request.json') if p not in seen_requests]
        if pending:
            request,=pending
            phase=state['checkpoint_waiting_phase']
            if phase is None:
                phase=c.get(admission).json()['checkpoint_waiting_phase']
            assert phase==PHASES[len(serviced)] and _counts(registry)==BEFORE[phase]
            assert c.get(project+'/files/report').status_code==404
            if probe.fault and phase==probe.fault[0]:
                before=tuple(probe.calls)
                with pytest.raises((OSError,ValueError,RuntimeError,TimeoutError)):
                    _service(relay)
                assert tuple(probe.calls)==before+((len(serviced),phase),)
                assert probe.fake.journal.events[-1].phase==phase
                assert _counts(registry)==BEFORE[phase]
                assert not request.with_name(request.name.replace('.request.json','.response.json')).exists()
                seen_requests.add(request)
            else:
                before=tuple(probe.calls)
                _service(relay)
                assert tuple(probe.calls)==before+((len(serviced),phase),)
                assert probe.fake.journal.events[-1].phase==phase
                assert probe.fake.version in probe.read_versions  # actual-shaped independent reread
                serviced.append(phase);seen_requests.add(request)
        _respond_roles(runtime,pid,card,registry,seen_roles,role_history,choice,bundle)
        state=c.get(admission).json()
        if state['stage'] in ('failed','cancelled','deferred','reported','completed'):break
        sleep(.035)
    else:
        raise AssertionError('Invented application did not settle the host-relayed run.')
    return state,tuple(serviced),tuple(role_history)


def _blocked_view(c,pid,bundle):
    project='/api/projects/'+pid
    view=c.get(project).json()
    assert view['recovery_guarded'] and not view['report'] and not view['official_evaluation']
    assert view['counts_toward_100'] is False and view['status'] in ('failed','cancelled')
    assert not view['can_predict']
    assert c.get(project+'/files/report').status_code==404
    endpoint=project+('/predict-bundle-fact' if bundle else '/predict')
    raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else b'height,width\n81,4\n')
    assert c.post(endpoint,files={'file':('new.csv',raw)}).status_code==409


def _reopen(rt,registry,card,cfg,fake):
    version,prior=fake.read()
    fresh=replace(cfg,initial_version=version,initial_journal_bytes=prior,
                  expected_initial_checkpoint_sha256=sha256(prior))
    return NativeLoopAdmissionRuntime(rt.private_root,registry,sources=(card,),recovery=fresh)


@pytest.mark.parametrize('bundle',[False,True])
def test_native_host_relay_app_owns_every_phase_and_reread(tmp_path,bundle):
    runtime,registry,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=30)
    staging=tmp_path/'invented-private-operator';staging.mkdir(mode=0o700)
    with _client(app(runtime)) as c:
        pid,route,body=_start(c,card)
        probe=_InventedNativeToolProbe(fake,registry,c,pid)
        relay=_make_relay(runtime,pid,card,cfg,probe,staging)
        state,phases,roles=_exercise(c,runtime,registry,card,pid,cfg,probe,relay,bundle=bundle)
        assert state['stage']=='completed' and phases==PHASES
        assert roles[-1]=='prefinal' and tuple(p for _,p in probe.calls)==PHASES
        assert fake.calls==list(range(len(PHASES))) and _counts(registry)==[1,1,1]
        assert relay.steps==[(i,step) for i in range(len(PHASES)) for step in ('replace','read')]
        assert all(x.state=='done' for x in relay.relays)
        assert 'completed' not in tuple(e.phase for e in fake.journal.events)
        project='/api/projects/'+pid
        report=c.get(project+'/files/report')
        assert report.is_success
        view=c.get(project).json()
        assert view['counts_toward_100'] is False and not view['official_evaluation']
        raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else b'height,width\n81,4\n')
        endpoint=project+('/predict-bundle-fact' if bundle else '/predict')
        res=c.post(endpoint,files={'file':('new.csv',raw)})
        assert res.is_success
        data=c.get(project+'/files/'+res.json()['id']).content
        assert data.startswith(b'prediction\n')
        assert c.post(route,json=body).status_code==409
    with _client(app(_reopen(runtime,registry,card,cfg,fake))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(project+'/files/report').content==report.content
        res=c.post(endpoint,files={'file':('new.csv',raw)})
        assert res.is_success and c.get(project+'/files/'+res.json()['id']).content==data
        assert c.get(project).json()['counts_toward_100'] is False
    assert fake.calls==list(range(len(PHASES))) and _counts(registry)==[1,1,1]


@pytest.mark.parametrize('bundle,fault',[(False,('confirmation','withhold_replacement_result')),
                                        (True,('final','late_after_cancel'))])
def test_native_host_relay_uncertain_or_late_native_result_no_local_score_or_replay(tmp_path,bundle,fault):
    runtime,registry,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=8)
    staging=tmp_path/'invented-private-operator';staging.mkdir(mode=0o700)
    with _client(app(runtime)) as c:
        pid,route,body=_start(c,card)
        probe=_InventedNativeToolProbe(fake,registry,c,pid,fault=fault)
        relay=_make_relay(runtime,pid,card,cfg,probe,staging)
        state,phases,roles=_exercise(c,runtime,registry,card,pid,cfg,probe,relay,bundle=bundle)
        stop_at=PHASES.index(fault[0])
        assert phases==PHASES[:stop_at]
        assert tuple(p for _,p in probe.calls)==PHASES[:stop_at+1]
        assert tuple(e.phase for e in fake.journal.events)==PHASES[:stop_at+1]
        assert state['stage']==('cancelled' if fault[1]=='late_after_cancel' else 'failed')
        assert _counts(registry)==BEFORE[fault[0]] and state['checkpoint_blocked']
        assert relay.blocked and relay.relays[-1].state=='blocked'
        assert relay.pin.version==stop_at  # never reconstruct a new pin from an uncertain result
        assert relay.steps==([(i,step) for i in range(stop_at) for step in ('replace','read')]+[(stop_at,'replace')])
        _blocked_view(c,pid,bundle)
        assert c.post(route,json=body).status_code==409
        # The failed live host may not retry or manufacture another receipt.
        before=tuple(probe.calls)
        try:_service(relay)
        except (ValueError,OSError,RuntimeError,TimeoutError):pass
        assert tuple(probe.calls)==before
    with _client(app(_reopen(runtime,registry,card,cfg,fake))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        _blocked_view(c,pid,bundle)
        entry,=c.get('/api/native-loop-sources').json()['sources']
        assert not entry['available']
        assert c.post('/api/native-loop-sources/'+entry['handle']+'/start',json=body).status_code==409
    assert fake.calls==list(range(stop_at+1)) and _counts(registry)==BEFORE[fault[0]]
