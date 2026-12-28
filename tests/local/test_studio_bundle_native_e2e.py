"""Invented multi-table fixtures through ordinary Studio. No real source, provider or official count."""
from dataclasses import replace
import json
import time

import pytest
from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.broker.dot_bundle_native_transport import BundleNativePlanningScope,BundleNativeMetadata
from harness.bundle_admission_runtime import BundleApprovedSource,BundleAdmissionRuntime
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyLedger
from harness.model_lab.declarative_bundle_custody import bundle_normalization_sha256
from harness.source_intake_reservation import SourceIntakeLedger,ApprovedSource
from test_stage8_synthetic_composition import FACT,LOOKUP,GOAL,MODEL,EFFORT,archive,documents,csv_bytes
from test_studio_combined_fixture_e2e import ORIGIN,ROOT,_rows

pytestmark=pytest.mark.local_contract
KEYS=['01','1','C','D','E','F','G']
# Deliberately neither lexical sort nor the fact's record order.
LOOK=csv_bytes([['site_code','elevation','reference_note'],*[[KEYS[k],k,'LOOKUP_ONLY_MARKER'] for k in (5,6,0,3,1,2,4)]])
HEADER=['obs_id','site','measured']
def _y(meas,height,lookup):
    return 3*meas+(2*height if lookup else 0)+1

def _host(tmp_path,lookup=True):
    private=tmp_path/'host'; private.mkdir(mode=0o700)
    root=private/'bundle';root.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'intake.sqlite')
    conf=CustodyLedger.initialize(private/'conf.sqlite')
    final=CustodyLedger.initialize(private/'final.sqlite')
    reg=AssessmentHostRegistry.initialize(private/'reg.sqlite',intake_ledger=intake,confirmation_ledger=conf,final_ledger=final)
    d,_=documents()
    # The declared dependence is *not* a promise that test sites will be new.
    m=BundleNativeMetadata.model_validate(dict(schema_version='bundle-native-metadata.v1',publisher=d,
        numeric_origins=[dict(member=FACT,column='measured'),dict(member=LOOKUP,column='elevation')]))
    aliases={FACT:('synthetic:obs',),LOOKUP:('synthetic:stations',)}
    s=ApprovedSource('synthetic:catalog','synthetic:edition',sum(aliases.values(),()),'https://fixture.invalid/pair.zip',
                     m.publisher.descriptor_sha256,bundle_normalization_sha256())
    plan=BundleNativePlanningScope(s.binding_sha256,m.descriptor_sha256,canonical_sha256(GOAL),
                    studio.assessment_scope_sha256(GOAL,'team'),MODEL,EFFORT,12,160,16384)
    rows=[[*HEADER,'result'], *[[f'RAW_OBSERVATION_CANARY_{i:03}_{repeat}',KEYS[i%7],i,_y(i,i%7,lookup)]
                 for repeat in range(2) for i in range(80)]]
    raw=archive([(FACT,csv_bytes(rows)),(LOOKUP,LOOK)])
    card=BundleApprovedSource('Invented relational observations',s,m,plan,plan.planning_sha256,GOAL,'team',
                    'fixture.invalid',aliases,fixture_bytes=raw)
    runtime=BundleAdmissionRuntime(root,reg,sources=(card,),initialize=True)
    def app(rt):
        return studio.create_app(tmp_path/'projects',ORIGIN,'launch',root=ROOT,assessment_registry=reg,bundle_admission=rt)
    return app,runtime,reg,card

def _start(c,card):
    assert c.get('/api/bundle-sources').status_code in (401,403)
    assert c.post('/api/session',headers={'X-Launch':'launch'}).is_success
    res=c.get('/api/bundle-sources'); item,=res.json()['sources']
    assert item['fixture_only'] and item['available'] and card.source.locator not in res.text
    assert card.expected_planning_sha256 not in res.text
    route='/api/bundle-sources/'+item['handle']+'/start'
    body=dict(name=item['name'],message=GOAL,research_mode='team',consent=True)
    assert c.post(route,json={**body,'locator':card.source.locator}).status_code==422
    assert c.post(route,json={**body,'consent':False}).status_code==409
    res=c.post(route,json=body)
    assert res.is_success,res.text
    return res.json()['id'],route,body

def _answer(req,lookup):
    phase=req['native_phase'];ctx=json.loads(req['messages'][1][1])
    if phase=='join': plan=documents()[1]
    elif phase=='outer':
        plan=dict(schema_version='equivalence-plan.v1',descriptor_sha256=ctx['descriptor_sha256'],
               task='regression',target_col='result',tuple_cols=['measured','site_height'],
               fraction_numerator=1,fraction_denominator=4,seed=31,conflict_policy='retain_all_rows')
    elif phase=='inner':
        plan=dict(schema_version='equivalence-inner-plan.v1',outer_plan_sha256=ctx['outer_plan_sha256'],
            confirmation_numerator=1,confirmation_denominator=4,confirmation_seed=37,n_splits=3,search_seed=57)
    elif phase in ('consultation','ontology'):
        return dict(action='confirm',scope=ctx['locked_scope'],reason='Confirm the invented original scopes.')
    elif phase=='search':
        # Frozen model order intentionally differs from the approved tuple's order;
        # alternatively omit every lookup predictor while still performing the same join.
        cols=['site_height','measured'] if lookup else ['measured']
        return dict(action='measure',metric_id='mae',rule_id='constant_mean',seed=831,
            experiment=dict(estimator_id='linear_regularized',objective='mae',feature_cols=cols,params=dict(alpha=0),
                   preprocessing=dict(version='static-feature-transform.v1',
                      features={c:dict(kind='numeric',missing_tokens=[],impute='reject',constant=None) for c in cols})),
            confirmation_policy=dict(direction='minimize',pass_rule='gain_at_least',minimum_gain=0))
    else:
        assert phase in ('freeze','prefinal')
        return dict(action='freeze' if phase=='freeze' else 'evaluate_final',candidate_id=ctx['candidate_id'])
    return dict(action='propose',plan=plan,reason='Explicit invented prebody choice.')

def _settle(c,rt,ident,lookup,report_stage=None):
    ap='/api/bundle-admissions/'+ident
    mailbox=rt.private_root/ident/'mailbox'
    phases=[];seen=set()
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        for f in sorted(mailbox.glob('*/request.json')):
            if f in seen: continue
            req=json.loads(f.read_bytes()); phase=req['native_phase']
            assert 'RAW_OBSERVATION_CANARY_' not in f.read_text() and 'LOOKUP_ONLY_MARKER' not in f.read_text()
            answer=dict(action="report",candidate_id=None) if phase==report_stage else _answer(req,lookup)
            seen.add(f);phases.append(phase)
            write_atomic_bytes(f.parent/'response.json',json_bytes(dict(request_id=req['request_id'],
                                request_sha256=req['request_sha256'],raw_response=json.dumps(answer))))
        state=c.get(ap).json()['stage']
        if state in ('completed','reported','deferred','failed','cancelled'): break
        time.sleep(.04)
    assert state==('reported' if report_stage else 'completed'),(state,phases)
    sequence=['join','outer','inner','consultation','ontology','search','freeze','prefinal']
    assert phases==(sequence[:sequence.index(report_stage)+1] if report_stage else sequence)
    return mailbox

def _post(c,p,raw):
    return c.post(p+'/predict-bundle',files={'file':('new.zip',raw,'application/zip')})

@pytest.mark.parametrize('lookup',[True,False])
def test_actual_native_bundle_publication_prediction_reopen_without_cards(tmp_path,lookup):
    app,rt,reg,card=_host(tmp_path,lookup)
    newrows=[['z','1',83],['a','01',83],['b','G',82]] # first two identical fact predictors; lookup distinguishes them
    clean=csv_bytes([HEADER,*newrows])
    raw=archive([(LOOKUP,LOOK),(FACT,clean)])
    expected=[_y(meas,KEYS.index(site),lookup) for _,site,meas in newrows]
    counts=lambda:[_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]
    def pred(c):
        r=_post(c,p,raw)
        assert r.is_success,r.text
        assert r.json()['fixture_only'] and r.json()['rows']==len(newrows)
        csv=c.get(p+'/files/'+r.json()['id'])
        assert csv.is_success
        header,*lines=csv.text.splitlines()
        assert header=='prediction' and list(map(float,lines))==pytest.approx(expected)
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card)
        p='/api/projects/'+ident
        mailbox=_settle(c,rt,ident,lookup)
        assert c.post(route,json=body).status_code==409
        view=c.get(p).json()
        assert view['status']=='completed' and view['assessment_verified'] and view['fixture_prediction_available']
        assert all(not view[k] for k in ('provider_verified','official_evaluation','can_predict','counts_toward_100'))
        features=view['selected_features']
        assert view['lookup_feature_selected'] is lookup and view['retained_reference_available']
        base=dict(feature='measured',source='fact',member=FACT,column='measured')
        ref=dict(feature='site_height',source='lookup',member=LOOKUP,column='elevation')
        assert features==([ref,base] if lookup else [base])
        assert view['assessment_result']['rows']==40 and view['assessment_result']['score']==pytest.approx(0,abs=1e-6)
        report=c.get(p+'/files/report').content
        assert '합성자료'.encode() in report and '통계적 독립'.encode() in report
        assert ('채택한 참조표 특성</th><td>'+('site_height' if lookup else '없음')).encode() in report
        assert c.get(p+'/files/template').text.strip()==','.join(HEADER)
        pred(c)
        changed=LOOK.replace(b'LOOKUP_ONLY_MARKER',b'changed',1)
        for bad in (card.fixture_bytes,clean,archive([(FACT,clean)]),archive([(FACT,clean),(LOOKUP,changed)]),
                    archive([(FACT,csv_bytes([[*HEADER,'result'],[*newrows[0],1]])),(LOOKUP,LOOK)])):
            assert _post(c,p,bad).status_code==409
        assert c.post(p+'/predict',files={'file':('flat.csv',b'measured,site_height\n83,1\n')}).status_code==409
        assert c.post(p+'/retry').status_code==409 and c.post(p+'/resume').status_code==409
        assert counts()==[1,1,1] and len(c.get(p).json()['predictions'])==1
    # No card/fixture bytes or responder configured at restart. No source reopening, re-fit or second score.
    with TestClient(app(BundleAdmissionRuntime(rt.private_root,reg)),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch'}).is_success
        assert not c.get('/api/bundle-sources').json()['sources']
        assert c.get(p+'/files/report').content==report
        pred(c)
        post_fact=lambda data:c.post(p+'/predict-bundle-fact',files={'file':('new.csv',data,'text/csv')})
        res=post_fact(clean)
        assert res.is_success,res.text
        assert list(map(float,c.get(p+'/files/'+res.json()['id']).text.splitlines()[1:]))==pytest.approx(expected)
        assert post_fact(csv_bytes([[*HEADER,'result'],[*newrows[0],5]])).status_code==409
        # Snapshot is reference-only. A mutation cannot affect or reissue a prior Final;
        # it disables the optional CSV route while the original full ZIP still works.
        cache=rt.private_root/ident/'evaluator'/'reference-0.snapshot'
        assert cache.read_bytes()==LOOK and b'RAW_OBSERVATION_CANARY_' not in cache.read_bytes()
        cache.write_bytes(LOOK.replace(b'LOOKUP_ONLY_MARKER',b'bad',1))
        assert post_fact(clean).status_code==409 and not c.get(p).json()['retained_reference_available']
        assert c.get(p+'/files/report').content==report
        pred(c)
        assert len(c.get(p).json()['predictions'])==4 and counts()==[1,1,1]
        cache.write_bytes(LOOK)
        assert len(list(mailbox.glob('*/request.json')))==8
        # Independent private receipt-audit rejection for planning wire, research wire, model.
        paths=[next(f for f in mailbox.glob('*/request.json') if json.loads(f.read_bytes())['native_phase']==phase)
                  .with_name('response.json') for phase in ('join','freeze')]
        paths.extend(rt.private_root/ident/'evaluator'/file for file in ('source_receipt.json','artifact.json'))
        for file in paths:
            original=file.read_bytes()
            file.write_bytes(b'{}')
            assert c.get(p+'/files/report').status_code==404 and not c.get(p).json()['assessment_verified']
            assert _post(c,p,raw).status_code==409 and counts()==[1,1,1]
            file.write_bytes(original)
            assert c.get(p+'/files/report').content==report

def test_metadata_stop_and_no_implicit_card(tmp_path):
    app,rt,reg,card=_host(tmp_path)
    with pytest.raises(ValueError):
        replace(card,member_aliases={})
    with pytest.raises(ValueError):
        replace(card,fixture_bytes=None)
    with pytest.raises(ValueError):
        studio.create_app(rt.private_root/'bad',ORIGIN,'t',root=ROOT,assessment_registry=reg,bundle_admission=rt)
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card)
        ap='/api/bundle-admissions/'+ident
        assert c.post(ap+'/cancel').is_success
        for _ in range(100):
            if c.get(ap).json()['stage']=='cancelled': break
            time.sleep(.04)
        assert c.get(ap).json()['stage']=='cancelled'
        assert c.post(route,json=body).status_code==409
        assert _rows(reg._intake,'intakes')==_rows(reg._confirmation)==_rows(reg._final)==0

def test_readonly_reopen_does_not_enable_documentary_live_card_or_fake_publisher(tmp_path):
    app,rt,reg,card=_host(tmp_path)
    aliases={FACT:('example:observations',),LOOKUP:('example:stations',)}
    src=replace(card.source,family='example:documentary',edition='example:edition',
                aliases=sum(aliases.values(),()),locator='https://example.org/bundle.zip')
    scope=replace(card.planning,source_binding_sha256=src.binding_sha256)
    public=replace(card,source=src,planning=scope,expected_planning_sha256=scope.planning_sha256,member_aliases=aliases,
                   approved_publisher_host='example.org',fixture_bytes=None)
    # No real source fetch in this test. Operational-looking metadata is off by default.
    assert BundleAdmissionRuntime(rt.private_root,reg,sources=(public,)).cards()==[]
    with pytest.raises(ValueError):
        replace(public,fixture_bytes=b'never a publisher')
    with pytest.raises(ValueError):
        replace(public,approved_publisher_host='unapproved.example')
    with pytest.raises(ValueError):
        studio.create_app(tmp_path/'bad',ORIGIN,'t',root=ROOT,assessment_registry=reg,bundle_admission=object())
    with TestClient(studio.create_app(tmp_path/'unconfigured',ORIGIN,'t',root=ROOT),
                    base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'t'}).is_success
        assert c.get('/api/bundle-sources').json()==dict(enabled=False,sources=[])
    assert _rows(reg._intake,'intakes')==_rows(reg._confirmation)==_rows(reg._final)==0

def test_explicit_join_defer_keeps_source_unopened_and_does_not_start_research(tmp_path):
    app,rt,reg,card=_host(tmp_path)
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card)
        ap='/api/bundle-admissions/'+ident
        mailbox=rt.private_root/ident/'mailbox'
        for _ in range(100):
            requests=list(mailbox.glob('*/request.json'))
            if requests: break
            time.sleep(.04)
        f,=requests;req=json.loads(f.read_bytes())
        assert req['native_phase']=='join'
        write_atomic_bytes(f.with_name('response.json'),json_bytes(dict(request_id=req['request_id'],
            request_sha256=req['request_sha256'],raw_response=json.dumps(dict(action='defer',plan=None,reason='Fixture defers.')))))
        for _ in range(100):
            status=c.get(ap).json()
            if status['stage'] in ('failed','deferred'): break
            time.sleep(.04)
        assert status['stage']=='deferred',status
        assert c.post(route,json=body).status_code==409
        assert not c.get('/api/projects/'+ident).json()['assessment_verified']
        assert len(list(mailbox.glob('*/request.json')))==1
        assert _rows(reg._intake,'intakes')==_rows(reg._confirmation)==_rows(reg._final)==0

@pytest.mark.parametrize('report_stage',['freeze','prefinal'])
def test_explicit_report_only_restarts_without_final_or_prediction(tmp_path,report_stage):
    from harness.studio_bundle_publication import BundlePublication
    app,rt,reg,card=_host(tmp_path)
    counts=lambda:[_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]
    expected=[1,0 if report_stage=='freeze' else 1,0]
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card); p='/api/projects/'+ident
        box=_settle(c,rt,ident,True,report_stage)
        assert c.get('/api/bundle-admissions/'+ident).json()['project_id']==ident
        assert c.post(route,json=body).status_code==409
        v=c.get(p).json()
        assert v['status']=='development_report_completed' and v['development_report_verified'] and v['report']
        assert v['assessment_stage']==report_stage and v['report_formats']==['development_report','development_markdown']
        assert v['development_action']=='report_dev_results'
        assert all(not v[k] for k in ('official_evaluation','assessment_verified','assessment_prediction_available','can_predict','counts_toward_100'))
        html=c.get(p+'/files/development_report')
        assert html.is_success,html.text
        assert '개발 폴드 평균 모델 점수' in html.text and '최종 평가는 실행하지 않았' in html.text
        assert 'RAW_OBSERVATION_CANARY_' not in html.text and 'LOOKUP_ONLY_MARKER' not in html.text
        assert all(c.get(p+'/files/'+k).status_code==404 for k in ('report','markdown','template'))
        assert c.get(p+'/files/development_markdown').is_success
        for k in ('predict-bundle','predict-bundle-fact','predict'):
            assert c.post(p+'/'+k,files={'file':('bogus.csv',b'new')}).status_code==409
        assert not (rt.private_root/ident/'evaluator'/'reference-0.snapshot').exists()
        assert counts()==expected
    with TestClient(app(BundleAdmissionRuntime(rt.private_root,reg)),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        c.post('/api/session',headers={'X-Launch':'launch'})
        assert c.get(p+'/files/development_report').content==html.content
        terminal=next(f for f in box.glob('*/request.json') if json.loads(f.read_bytes())['native_phase']==report_stage)
        receipt=terminal.with_name('response.json'); body=receipt.read_bytes();receipt.write_bytes(b'{}')
        assert c.get(p+'/files/development_report').status_code==404 and not c.get(p).json().get('development_report_verified')
        receipt.write_bytes(body)
        assert c.get(p+'/files/development_report').content==html.content and counts()==expected
