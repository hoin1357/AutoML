"""Studio v2 only: invented rows/replies, fresh temporary global ledgers; no real provider or data."""
from dataclasses import asdict, replace
import json
import time

import pytest
from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.broker.dot_native_loop_transport import BundleLoopPlanningScope,EquivalenceLoopPlanningScope
from harness.native_loop_admission_runtime import (
    BundleLoopApprovedSource,EquivalenceLoopApprovedSource,NativeLoopAdmissionRuntime,VERSION)
from test_studio_combined_fixture_e2e import ORIGIN,ROOT,_rows
import test_studio_equivalence_native_e2e as single
import test_studio_bundle_native_e2e as multi

pytestmark=pytest.mark.local_contract


def _host(tmp_path,bundle):
    _,old,reg,card,*_=(multi._host if bundle else single._host)(tmp_path)
    scope=(BundleLoopPlanningScope if bundle else EquivalenceLoopPlanningScope)(**asdict(card.planning))
    wrapped=(BundleLoopApprovedSource if bundle else EquivalenceLoopApprovedSource)(card,scope,scope.planning_sha256)
    arena=old.private_root.parent/'loop';arena.mkdir(mode=0o700)
    runtime=NativeLoopAdmissionRuntime(arena,reg,sources=(wrapped,),initialize=True)
    def app(rt):
        return studio.create_app(tmp_path/'studio',ORIGIN,'start',root=ROOT,assessment_registry=reg,native_loop_admission=rt,
                                 **({'bundle_admission':old} if bundle else {'equivalence_admission':old}))
    return runtime,reg,wrapped,app


def _client(app):
    return TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'})


def _start(client,card):
    assert client.post('/api/session',headers={'X-Launch':'start'}).is_success
    entry,=client.get('/api/native-loop-sources').json()['sources']
    assert entry['schema_version']==VERSION and entry['fixture_only'] and entry['available']
    assert card.base.source.locator not in str(entry) and card.expected_planning_sha256 not in str(entry)
    route='/api/native-loop-sources/'+entry['handle']+'/start'
    body={k:entry[k] for k in ('name','message','research_mode')}|{'consent':True}
    assert client.post(route,json={**body,'experiment':'bogus'}).status_code==422
    assert client.post(route,json={**body,'consent':False}).status_code==409
    res=client.post(route,json=body)
    assert res.is_success,res.text
    return res.json()['id'],route,body


def _settle(client,rt,reg,card,ident,*,bundle,terminal):
    z=card.base
    counts=lambda:[_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]
    ap='/api/native-loop-admissions/'+ident
    project='/api/projects/'+ident
    directory=rt.private_root/ident/'mailbox'
    assert counts()==[0,0,0]
    seen=set();phases=[];chosen=None;initial=None
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        for reqpath in sorted(directory.glob('*/request.json')):
            if reqpath in seen: continue
            req=json.loads(reqpath.read_bytes());phase=req['native_phase']
            ctx=json.loads(req['messages'][1][1]);phases.append(phase)
            if phase.startswith('decision_'):
                history=ctx['history']
                assert len(history)==int(phase.split('_')[1])
                assert counts()==[1,0,0] and client.get(project+'/files/report').status_code==404
                if phase=='decision_1':
                    answer={'action':'measure','seed':initial['seed'],'experiment':initial['experiment']}
                elif phase=='decision_2':
                    assert history[1]['reused_from']==1
                    experiment=initial['experiment']
                    if bundle:
                        experiment={**experiment,'feature_cols':['measured'],'preprocessing':{
                          **experiment['preprocessing'],'features':{'measured':experiment['preprocessing']['features']['measured']}}}
                    answer={'action':'measure','seed':initial['seed']+1,'experiment':experiment}
                else:
                    assert phase=='decision_3'
                    assert [r['status'] for r in history]==['measured','measured','measured']
                    chosen=history[0]['candidate_id'] if terminal!='report' else None
                    answer={'action':'freeze','candidate_id':chosen} if chosen else {'action':'report'}
            elif phase=='prefinal':
                assert ctx['candidate_id']==chosen and counts()==[1,1,0]
                answer={'action':'evaluate_final' if terminal=='final' else 'report',
                        'candidate_id':chosen if terminal=='final' else None}
            else:
                answer=multi._answer(req,True) if bundle else single._answer(req,z)
                if phase=='search':
                    initial=answer
            seen.add(reqpath)
            write_atomic_bytes(reqpath.with_name('response.json'),json_bytes(dict(request_id=req['request_id'],
                                 request_sha256=req['request_sha256'],raw_response=json.dumps(answer))))
        status=client.get(ap)
        assert status.is_success,status.text
        state=status.json()['stage']
        if state in ('completed','reported','deferred','failed','cancelled'): break
        time.sleep(.04)
    assert state==('completed' if terminal=='final' else 'reported'),(state,phases)
    return seen,chosen


@pytest.mark.parametrize('bundle,terminal',[(False,'final'),(True,'final'),(False,'report'),(True,'postreport')])
def test_loop_studio_terminal_readback_in_submission_order(tmp_path,bundle,terminal):
    rt,reg,card,app=_host(tmp_path,bundle)
    counts=lambda:[_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]
    expected=[1,0 if terminal=='report' else 1,int(terminal=='final')]
    with _client(app(rt)) as c:
        ident,route,body=_start(c,card)
        paths,cid=_settle(c,rt,reg,card,ident,bundle=bundle,terminal=terminal)
        assert c.post(route,json=body).status_code==409
        p='/api/projects/'+ident
        report_route=p+'/files/'+('report' if terminal=='final' else 'development_report')
        html=c.get(report_route)
        assert html.is_success and '역할이 제출한 순서' in html.text
        assert counts()==expected
        def predict(client):
            raw=(multi.csv_bytes([multi.HEADER,['z','01',40]]) if bundle else
                 (','.join(single.HEADER[:2])+'\n81,4\n82,5\n').encode())
            route=p+('/predict-bundle-fact' if bundle else '/predict')
            res=client.post(route,files={'file':('new.csv',raw)})
            assert res.is_success,res.text
            result=client.get(p+'/files/'+res.json()['id'])
            assert result.is_success and result.text.startswith('prediction\n')
            if bundle:
                assert float(result.text.splitlines()[1])==pytest.approx(multi._y(40,0,True),abs=1e-6)
                with_target=multi.csv_bytes([multi.HEADER+['result'],['z','01',40,1]])
            else:
                with_target=b'height,width,result\n81,4,1\n'
            assert client.post(route,files={'file':('label.csv',with_target)}).status_code==409
            return result.content
        if terminal=='final': pred_before=predict(c)
    with _client(app(NativeLoopAdmissionRuntime(rt.private_root,reg))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get('/api/native-loop-sources').json()['sources']==[]
        v=c.get(p).json()
        assert v['native_loop_version']==VERSION and v['counts_toward_100'] is False
        assert all(not v[k] for k in ('official_evaluation','can_predict','provider_verified'))
        rows=v['native_experiments']
        assert [r['status'] for r in rows]==['measured','duplicate','measured']
        assert rows[0]['candidate_id']==rows[1]['candidate_id']!=rows[2]['candidate_id']
        assert [r['role_selected'] for r in rows]==[cid is not None,False,False]
        assert rows[1]['model_score'] is None and rows[1]['baseline_score'] is None
        assert [r['number'] for r in rows]==[1,2,3]
        if bundle:
            fact=dict(feature='measured',source='fact',member=multi.FACT,column='measured')
            lookup=dict(feature='site_height',source='lookup',member=multi.LOOKUP,column='elevation')
            assert [r['feature_origins'] for r in rows]==[[lookup,fact],[lookup,fact],[fact]]
            assert '후보 입력 출처 (모델 순서)' in html.text
            assert 'site_height ← 참조표 '+multi.LOOKUP+' / elevation' in html.text
            assert 'measured ← 사실표 '+multi.FACT+' / measured' in html.text
        assert c.get(report_route).content==html.content
        if terminal=='final':
            assert v['fixture_prediction_available'] and v['assessment_result']['passed'] is None
            assert c.get(p+'/files/development_report').status_code==404
            assert predict(c)==pred_before
            assert len(c.get(p).json()['predictions'])==2
        else:
            assert v['development_report_verified'] and not v['assessment_prediction_available']
            for kind in ('report','markdown','template'):
                assert c.get(p+'/files/'+kind).status_code==404
            for route in ('predict','predict-bundle','predict-bundle-fact'):
                assert c.post(p+'/'+route,files={'file':('new.csv',b'x\n1\n')}).status_code==409
        wire=next(f for f in paths if json.loads(f.read_bytes())['native_phase']=='decision_2').with_name('response.json')
        orig=wire.read_bytes();wire.write_bytes(b'{}')
        assert c.get(report_route).status_code==404 and c.get(p).json()['report'] is False
        wire.write_bytes(orig)
        assert c.get(report_route).content==html.content
        assert counts()==expected and set((rt.private_root/ident/'mailbox').glob('*/request.json'))==paths
        assert c.post(p+'/retry').status_code==409 and c.post(p+'/resume').status_code==409


@pytest.mark.parametrize('bundle',[False,True])
def test_typed_opt_in_and_cross_version_cancel_consumes_intent(tmp_path,bundle):
    rt,reg,w,app=_host(tmp_path,bundle)
    with pytest.raises(ValueError):
        replace(w,expected_planning_sha256=w.base.expected_planning_sha256)
    with pytest.raises(ValueError):
        studio.create_app(rt.private_root/'unsafe',ORIGIN,'start',root=ROOT,assessment_registry=reg,native_loop_admission=rt)
    with _client(app(rt)) as c:
        ident,route,body=_start(c,w)
        v1route='/api/'+('bundle' if bundle else 'equivalence')+'-sources'
        v1card,=c.get(v1route).json()['sources'];assert not v1card['available']
        assert c.post(v1route+'/'+v1card['handle']+'/start',json=body).status_code==409
        assert c.post('/api/native-loop-admissions/'+ident+'/cancel').is_success
        for _ in range(150):
            if c.get('/api/native-loop-admissions/'+ident).json()['stage']=='cancelled':break
            time.sleep(.04)
        assert c.get('/api/native-loop-admissions/'+ident).json()['stage']=='cancelled'
        assert not c.get(v1route).json()['sources'][0]['available']
        assert c.post(route,json=body).status_code==409
        assert [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]==[0,0,0]


@pytest.mark.parametrize('code',['bundle_csv_header','bundle_zip_envelope'])
def test_bundle_loop_intake_diagnostic_restart_without_new_role(tmp_path,code):
    from harness.model_lab.bundle_intake_diagnostics import intake_reason_message
    rt,reg,wrapped,app=_host(tmp_path,True)
    raw=(multi.archive([(multi.FACT,b"x,site,measured,result\nPRIVATE,1,2,3\n"),(multi.LOOKUP,multi.LOOK)])
         if code=='bundle_csv_header' else b'not-an-archive')
    card=replace(wrapped,base=replace(wrapped.base,fixture_bytes=raw))
    rt=NativeLoopAdmissionRuntime(rt.private_root,reg,sources=(card,))
    with _client(app(rt)) as c:
        pid,route,body=_start(c,card)
        ap='/api/native-loop-admissions/'+pid
        directory=rt.private_root/pid/'mailbox'
        seen=set(); limit=time.monotonic()+45
        while time.monotonic()<limit:
            for f in directory.glob('*/request.json'):
                if f in seen: continue
                req=json.loads(f.read_bytes());assert req['native_phase'] in ('join','outer','inner')
                write_atomic_bytes(f.with_name('response.json'),json_bytes(dict(request_id=req['request_id'],
                    request_sha256=req['request_sha256'],raw_response=json.dumps(multi._answer(req,True)))))
                seen.add(f)
            view=c.get(ap).json()
            if view['stage']=='failed': break
            time.sleep(.04)
        assert len(seen)==3 and view['stage']=='failed' and view['reason']==code
        assert view['reason_message']==intake_reason_message(code) and view['project_id'] is None
        p='/api/projects/'+pid;detail=c.get(p).json()
        assert detail['error']==view['reason_message'] and not detail['report']
        assert 'PRIVATE' not in json.dumps(view) and 'PRIVATE' not in json.dumps(detail)
        assert c.post(route,json=body).status_code==409
    with _client(app(NativeLoopAdmissionRuntime(rt.private_root,reg))) as c:
        assert c.post('/api/session',headers={'X-Launch':'start'}).is_success
        assert c.get(ap).json()['reason']==code and c.get(p).json()['error']==intake_reason_message(code)
        assert c.get(p+'/files/report').status_code==404
        assert c.post(p+'/predict-bundle',files={'file':('unused.zip',b'invalid')}).status_code==409
    assert [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]==[1,0,0]
    assert set(directory.glob('*/request.json'))==seen
