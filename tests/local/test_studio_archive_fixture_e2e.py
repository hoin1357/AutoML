"""Archive chronology actual app HTTP fixture-only integration, not an official run.

All records/metadata here are invented. The scripted relay responds ONLY to the
app-authored role schemas. No actual source, provider, or existing store access.
"""
import csv
import io
import json
from dataclasses import replace
from datetime import date,timedelta
from pathlib import Path
from time import monotonic,sleep

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness._artifact_io import sha256,json_bytes,write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.source_intake_reservation import ApprovedSource
from test_studio_temporal_fixture_e2e import _private_host,_count,_assert_no_marker

pytestmark=pytest.mark.local_contract
ROOT=Path(__file__).resolve().parents[2]
ORIGIN='http://127.0.0.1:41892'
_GOAL='Retrospectively reconstruct the recorded same-day outcome from documented same-period measurements. This is archive evaluation, not a forecast or an as-of claim.'
_CANARY='INVENTED_ARCHIVE_CELL_'
_COLUMNS=('observed_date','hour','marker','x','z','derived_y','y')
_SCOPE='retrospective_same_period_archive'


def _day(i):
    return (date(2031,1,1)+timedelta(days=i)).isoformat()


def _descriptor_doc():
    fields=[('observed_date','date','clock'),('hour','integer','key'),('marker','text','metadata'),
        ('x','number','input'),('z','number','input'),('derived_y','number','input'),('y','number','outcome')]
    return {'schema_version':'archive-publisher-descriptor.v1','table_id':'input',
        'columns':[dict(name=name,data_type=kind,role=role,unit=None) for name,kind,role in fields],
        'clock_format':'iso-day','observation_coverage':{'start':_day(0),'end':_day(110)},
        'documented_observation_dates':[{'observation_date_col':'observed_date','description':'Invented day of physical measurement.'}],
        'documented_grain_keys':[['observed_date','hour']],
        'observation_description':'Invented measurements twice per calendar day at two distinct documented hours.',
        'documented_row_grain':{'kind':'separate_observation_rows_documented','description':'Invented date and hour uniquely identify each observation.'},
        'documented_feature_semantics':[
            {'feature_col':'x','relationship':'same_period_measured','description':'An independent same-period measured input.'},
            {'feature_col':'z','relationship':'same_period_measured','description':'Another independent same-period measured input.'},
            {'feature_col':'hour','relationship':'same_period_calendar_component','description':'Documented recurring hour-of-day, also part of the exact observation key.'},
            {'feature_col':'derived_y','relationship':'outcome_derived','description':'A known direct transformation of the outcome, not an admissible predictor.'}]}


def _plan_doc(**changes):
    return {'schema_version':'archive-chronology-plan.v1','task':'regression','target_col':'y','feature_cols':['x','z','hour'],
        'grain_columns':['observed_date','hour'],'row_grain_table':None,'observation_date_col':'observed_date','clock_format':'iso-day',
        'search_windows':[{'fold_id':'fold-1','train_cutoff':_day(30),'validation_start':_day(35),'validation_end':_day(45)},
                          {'fold_id':'fold-2','train_cutoff':_day(55),'validation_start':_day(60),'validation_end':_day(70)}],
        'freeze_cutoff':_day(75),'confirmation_start':_day(80),'confirmation_end':_day(90),
        'final_start':_day(100),'final_end':_day(110),'claim_scope':_SCOPE,
        'method':{'schema_version':'temporal-research-method.v1','metric_id':'mae','comparison_rule_id':'constant_median',
                  'criterion_mode':'named_baseline_gain','max_score':None,'min_gain':.01,'seed':44},
        'rationale':'Invented explicit chronological comparison of a retrospective archive; no publication clocks.',**changes}


def _records(mode='valid'):
    # Both hours of a day deliberately far apart in original source order.
    result=[]
    for hour,days in ((0,range(110)),(12,reversed(range(110)))):
        for day in days:
            index=len(result);x=day*2+(hour==12)
            row={'observed_date':_day(day),'hour':str(hour),'marker':f'{_CANARY}{day:03d}_{hour:02d}.',
                'x':str(x),'z':str((day+hour)%7),'derived_y':str((2*x+1)*3),'y':str(2*x+1)}
            if day==92: row['x']='excluded-not-a-number' # no fit/evaluation ever uses this gap
            if day==104 and hour==12 and mode=='duplicate-grain':row['hour']='0'
            if day==104 and hour==12 and mode=='ambiguous-hour':row['hour']='00'
            if day==104 and hour==12 and mode=='invalid-date':row['observed_date']='4/3/2031'
            if day==104 and hour==12 and mode=='outside-coverage':row['observed_date']=_day(110)
            if day==104 and hour==12 and mode=='held-nonnumeric':row['y']='invalid-invented-held-value'
            if day==84 and hour==12 and mode=='confirmation-nonnumeric':row['y']='invalid-invented-confirmation-value'
            result.append(row)
    return result


def _csv(records):
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=_COLUMNS,lineterminator='\n')
    writer.writeheader();writer.writerows(records);return out.getvalue().encode()


def _populations(records):
    folds=[]
    for train,val_start,val_end in ((30,35,45),(55,60,70)):
        folds.append((tuple(i for i,row in enumerate(records) if row['observed_date']<_day(train)),
                      tuple(i for i,row in enumerate(records) if _day(val_start)<=row['observed_date']<_day(val_end))))
    frozen=tuple(sorted(set().union(*(set(t)|set(v) for t,v in folds))))
    confirmation=tuple(i for i,row in enumerate(records) if _day(80)<=row['observed_date']<_day(90))
    held=tuple(i for i,row in enumerate(records) if _day(100)<=row['observed_date']<_day(110))
    excluded=tuple(sorted(set(range(len(records)))-set(frozen)-set(confirmation)-set(held)))
    assert sum(map(len,(frozen,confirmation,held,excluded)))==len(records)
    # Distinct source positions must not be treated as independently splittable
    # observations of the same date, even with interleaved input order.
    populations=[frozen,confirmation,held,excluded]
    date_sets=[{records[i]['observed_date'] for i in pop} for pop in populations]
    assert all(not a & b for i,a in enumerate(date_sets) for b in date_sets[i+1:])
    for t,v in folds:
        assert not {records[i]['observed_date'] for i in t}&{records[i]['observed_date'] for i in v}
    return folds,frozen,confirmation,held,excluded


def _approved_fixture(mode='valid'):
    from harness.model_lab.declarative_archive_plan import ArchivePublisherDescriptor
    from harness.model_lab.declarative_archive_contracts import ArchivePlanningAuthority
    from harness.archive_admission_runtime import ArchiveApprovedSource
    descriptor=ArchivePublisherDescriptor.model_validate(_descriptor_doc())
    norm=NormalizationPlan('csv_header',_COLUMNS,expected_rows=220)
    source=ApprovedSource('synthetic:archive-http-stage3','synthetic:edition',('synthetic:archive-http-alias',),
        'https://example.invalid/invented-archive.csv',descriptor.descriptor_sha256,norm.digest)
    planning=ArchivePlanningAuthority(source_binding_sha256=source.binding_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        accepted_goal_sha256=canonical_sha256(_GOAL),approved_scope_sha256=studio.assessment_scope_sha256(_GOAL,'guided'),
        model='gpt-6.2-astra',effort='ultra',max_calls=24,max_seconds=180,max_response_bytes=64*1024,fixture_only=True)
    card=ArchiveApprovedSource(display_name='Invented archive chronology',source=source,normalization=norm,
        descriptor=descriptor,planning=planning,accepted_goal=_GOAL,research_mode='guided',
        approved_publisher_host='example.invalid',fixture_bytes=_csv(_records(mode)))
    proposal={'action':'propose','plan':_plan_doc(),'reason':'Invented documented chronology, no ex-ante claim.'}
    return card,proposal


def _app_host(tmp_path,mode='valid'):
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    from harness.studio_archive_publication import ArchivePublication
    runtime_root,prediction_root,registry,intake,confirmation,final=_private_host(tmp_path)
    card,proposal=_approved_fixture(mode)
    runtime=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),initialize=True,root=ROOT)
    publication=ArchivePublication(registry,runtime.publication_directory,prediction_root)
    app=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        archive_admission=runtime,archive_publication=publication)
    return app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,prediction_root


def _start(c):
    assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
    listing=c.get('/api/archive-sources');assert listing.status_code==200,listing.text
    assert 'example.invalid' not in listing.text and _CANARY not in listing.text
    sources=listing.json()['sources'];assert len(sources)==1
    card=sources[0];assert card['fixture_only'] is True
    route='/api/archive-sources/'+card['handle']+'/start'
    body=dict(name='Invented archive HTTP fixture',message=_GOAL,research_mode='guided',consent=True)
    assert c.post('/api/archive-sources/'+'0'*64+'/start',json=body).status_code in (400,404,409,422)
    assert c.post(route,json={**body,'message':'Forecast a future value.'}).status_code in (400,409,422)
    assert c.post(route,json={**body,'consent':False}).status_code in (400,409,422)
    assert c.post(route,json={**body,'fixture_bytes':'invented unauthorized fixture'}).status_code in (400,409,422)
    started=c.post(route,json=body);assert started.status_code in (200,202),started.text
    return started.json()['id'],route,body


def _settle_planning(c,admission_id,runtime_root,descriptor,answers,*,intake,invalid_envelope=False,invalid_plan=False):
    mailbox=runtime_root/admission_id/'planning-mailbox';seen=set();deadline=monotonic()+55
    while monotonic()<deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen:continue
            assert len(seen)<len(answers),'Unexpected extra archive metadata role request'
            request=json.loads(path.read_bytes());payload=json.loads(request['messages'][1][1])
            assert request['schema_name']=='ArchiveAdmissionProposal'
            assert payload['publisher_descriptor']==descriptor.model_dump(mode='json')
            assert payload['accepted_goal']==_GOAL
            assert _count(intake,'intakes')==0 # before prebody answer no acquire was allowed
            _assert_no_marker(request['agent_message'],(_CANARY,'example.invalid',str(runtime_root)))
            answer=answers[len(seen)];seen.add(path)
            if not (invalid_envelope or invalid_plan):
                assert Draft202012Validator(json.loads(request['schema_json'])).is_valid(answer)
            write_atomic_bytes(path.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':'0'*64 if invalid_envelope else request['request_sha256'],
                'raw_response':json.dumps(answer,ensure_ascii=False)}))
        response=c.get('/api/archive-admissions/'+admission_id);assert response.status_code==200,response.text
        _assert_no_marker(response.text,(_CANARY,'example.invalid',str(runtime_root)))
        state=response.json()
        if state['status'] in ('started','deferred','failed','cancelled'):
            return state,seen
        sleep(.02)
    pytest.fail('Archive fixture admission did not settle')


def _research_reply(request,history):
    from test_assessment_worker import _pad
    name=request['schema_name'];schema=json.loads(request['schema_json']);count=history.count(name)
    if name in ('ArchiveConsultationChoice','ArchiveOntologyChoice'):
        # Exact confirm/defer schema may include explicit evidence identities;
        # fixture choices are pinned to the plan and never alter its scope.
        answer={'action':'confirm','reason':'Invented same-period archive and documented date-hour grain.'}
    elif name=='ArchiveSearchTurn':
        specs=[('submit_candidate',{'estimator_id':'linear_regularized','objective':'mse',
                'feature_cols':['x'],'params':{'alpha':1.0}}),
                ('measure_baseline',{'rule_id':'constant_median'}),('finish_search_for_assessment',None)]
        assert count<len(specs),'Unexpected repeated model Search request'
        action,experiment=specs[count]
        answer={'action':action,'experiment':json.dumps(experiment) if experiment else None,
            'reason':None if experiment else 'Invented measured candidate and named comparator.'}
    elif name in ('ArchiveFreezeChoice','ArchiveFinalChoice'):
        candidates=[value for value in schema['properties']['candidate_id']['enum'] if value]
        baselines=[value for value in schema['properties']['baseline_id']['enum'] if value]
        assert len(candidates)==len(baselines)==1
        answer={'action':'freeze_for_confirmation' if name=='ArchiveFreezeChoice' else 'evaluate_frozen',
            'candidate_id':candidates[0],'baseline_id':baselines[0],
            'reason':'Invented exact same frozen candidate and registered comparator.'}
    else:
        pytest.fail('Unexpected archive role '+name)
    answer=_pad(answer,schema)
    errors=list(Draft202012Validator(schema).iter_errors(answer))
    assert not errors,[(str(e.json_path),e.message) for e in errors]
    return answer


def _research(c,project_path,project_root,runtime_root,*,defer_role=None):
    mailbox=project_root/'dot-archive-research-mailbox';seen=set();history=[];deadline=monotonic()+110
    while monotonic()<deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen:continue
            request=json.loads(path.read_bytes())
            _assert_no_marker(request['agent_message'],(_CANARY,'example.invalid',str(runtime_root)))
            answer=({'action':'defer','reason':'Invented scope not accepted.'} if request['schema_name']==defer_role else _research_reply(request,history))
            seen.add(path);history.append(request['schema_name'])
            write_atomic_bytes(path.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':request['request_sha256'],'raw_response':json.dumps(answer,ensure_ascii=False)}))
        got=c.get(project_path);assert got.status_code==200,got.text
        view=got.json();_assert_no_marker(got.text,(_CANARY,'example.invalid',str(runtime_root)))
        if view.get('assessment_verified') and view.get('report') or view['status'] in ('failed','cancelled'):
            return view,history
        sleep(.02)
    pytest.fail('Archive fixture worker did not settle')


def test_archive_fixture_http_actual_search_freeze_confirmation_final_and_keyless_prediction(tmp_path):
    pytest.importorskip('cryptography')
    from harness.model_lab.declarative_archive_contracts import archive_claimed_for_publication
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,prediction_root=_app_host(tmp_path)
    records=_records();folds,frozen,c_rows,h_rows,x_rows=_populations(records)
    forbidden=tuple(records[i]['marker'] for i in sorted(c_rows+h_rows+x_rows))+(str(runtime_root),)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,start_route,start_body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        assert admission['status']=='started',admission
        assert len(seen)==1
        project_id=admission['project_id'];path='/api/projects/'+project_id;project=tmp_path/'projects'/project_id
        assert not (project/'input.csv').exists()
        authority=archive_claimed_for_publication(registry,project_id).authority
        assert authority.scope_lock.plan.model_dump(mode='json')==proposal['plan']
        assert authority.scope_lock.descriptor==card.descriptor
        assert authority.fixture_only is True and authority.admission_calls==1
        assert authority.max_calls==card.planning.max_calls-1 and 0<authority.max_seconds<card.planning.max_seconds
        source_receipt=authority.receipt
        underlying=source_receipt.intake_receipt
        partition=source_receipt.partition_receipt
        assert underlying.raw_sha256==sha256(card.fixture_bytes)
        assert intake.verify_combined_receipt(underlying)==underlying.receipt_sha256
        assert source_receipt.claim_scope==_SCOPE
        # Independently calculate exact original source memberships, not
        # merely the counts reported by the evaluator's internal kernel.
        assert partition.frozen_search.rows==len(frozen)
        assert partition.frozen_search.membership_sha256==canonical_sha256(list(frozen))
        assert partition.confirmation.rows==len(c_rows)
        assert partition.confirmation.membership_sha256==canonical_sha256(list(c_rows))
        assert partition.final.rows==len(h_rows)
        assert partition.final.membership_sha256==canonical_sha256(list(h_rows))
        assert partition.excluded.rows==len(x_rows)
        assert partition.excluded.membership_sha256==canonical_sha256(list(x_rows))
        assert underlying.normalized_sha256!=partition.final.csv_sha256
        for f,(t,v) in zip(partition.folds,folds,strict=True):
            assert f.training.rows==len(t) and f.training.membership_sha256==canonical_sha256(list(t))
            assert f.validation.rows==len(v) and f.validation.membership_sha256==canonical_sha256(list(v))
        assert c.post(start_route,json=start_body).status_code==409
        view,history=_research(c,path,project,runtime_root)
        evaldir=runtime.publication_directory(project_id)
        assert history==['ArchiveConsultationChoice','ArchiveOntologyChoice','ArchiveSearchTurn','ArchiveSearchTurn',
            'ArchiveSearchTurn','ArchiveFreezeChoice','ArchiveFinalChoice'],history
        # No private physical data or full source bytes may be staged as a
        # project artifact. Roles additionally received no Search row ID.
        for file in project.rglob('*'):
            if file.is_file():
                data=file.read_bytes();_assert_no_marker(data,forbidden)
                assert card.fixture_bytes not in data,file.name
        assert _count(intake,'intakes')==_count(confirmation)==_count(final)==1
        with confirmation._transaction(False) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        with final._transaction(False) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False,view
        assert view['assessment_prediction_available'] and view['assessment_result']['passed']
        assert view['assessment_result']['rows']==len(h_rows)
        assert view['assessment_source_kind']=='retrospective-archive-derived'
        assert view['claim_scope']==_SCOPE
        report=c.get(path+'/files/report');assert report.status_code==200,report.text
        template=c.get(path+'/files/template');assert template.status_code==200,template.text
        assert next(csv.reader(io.StringIO(template.content.decode('utf-8-sig'))))==['x']
        _assert_no_marker(report.content,forbidden);_assert_no_marker(template.content,forbidden)
        assert _SCOPE.encode() in report.content
        assert "<th>모델 학습 손실</th><td>MSE</td>" in report.text
        assert "<th>등록 지표</th><td>MAE</td>" in report.text
        prediction_response=c.post(path+'/predict',files={'file':('labels-absent.csv',b'x\n240\n241\n','text/csv')})
        assert prediction_response.status_code==200,prediction_response.text
        prediction=prediction_response.json();assert prediction['rows']==2
        assert prediction['fixture_only'] is True and prediction['official_evaluation'] is False
        assert prediction['claim_scope']==_SCOPE
        download=c.get(path+'/files/'+prediction['id']);assert download.status_code==200,download.text
        pred_rows=list(csv.DictReader(io.StringIO(download.content.decode('utf-8-sig'))))
        assert [float(row['prediction']) for row in pred_rows]==pytest.approx([481,483],abs=1)
        _assert_no_marker(json.dumps(prediction),forbidden)
        assert c.post(path+'/predict',files={'file':('with-label.csv',b'x,y\n240,481\n','text/csv')}).status_code in (400,409,422)
        from harness.model_lab.app_archive_evaluator_process import load_committed_archive_evaluation
        committed=load_committed_archive_evaluation(evaldir,registry,project_id)
        assert committed['final'].rows==len(h_rows) and committed['final'].passed
        assert committed['manifest'].model_binding.training_sha256==partition.frozen_search.csv_sha256
        assert committed['manifest'].model_binding.training_membership_sha256==partition.frozen_search.membership_sha256
        saved=json.loads((prediction_root/project_id/(prediction['id']+'.json')).read_text())
        assert saved['model_sha256']==committed['manifest'].model_sha256
        result_bytes=(evaldir/'final.json').read_bytes()
        assert json.loads(result_bytes)['official_evaluation'] is False
        assert c.post(path+'/resume',json={}).status_code==409
        assert c.post(path+'/retry',json={}).status_code==409
    # Reopening only the durable original metadata cannot trigger acquisition,
    # search, Confirmation or Final. Keyless report is independent of sealed body.
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    from harness.studio_archive_publication import ArchivePublication
    reopened=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    published=ArchivePublication(registry,reopened.publication_directory,prediction_root)
    restarted=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        archive_admission=reopened,archive_publication=published)
    sealed=evaldir/'source.sealed';hidden=sealed.with_suffix('.fixture-hidden');sealed.rename(hidden)
    try:
        with TestClient(restarted,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
            assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
            unavailable=c.get('/api/archive-sources').json()['sources'][0]
            assert unavailable['available'] is False
            assert c.post('/api/archive-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
            assert c.get(path).json()['assessment_verified']
            assert c.get(path+'/files/report').status_code==200
            assert c.get(path+'/files/'+prediction['id']).status_code==200
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
            assert (evaldir/'final.json').read_bytes()==result_bytes and _count(final)==1
            # Direct scope-relay commitment must also survive publication;
            # do not rely merely on a worker's recorded 'confirmed' boolean.
            scope_proof=evaldir/'scope_evidence.json';scope_raw=scope_proof.read_bytes()
            false_scope=json.loads(scope_raw);false_scope['ontology']['role_evidence_sha256']='0'*64
            scope_proof.write_bytes(json_bytes(false_scope))
            try:
                assert not c.get(path).json()['assessment_verified']
                assert c.get(path+'/files/report').status_code==404
            finally:scope_proof.write_bytes(scope_raw)
            assert c.get(path).json()['assessment_verified']
            proof=evaldir/'final.json';missing=evaldir/'final.json.fixture-hidden';proof.rename(missing)
            try:
                assert not c.get(path).json()['assessment_verified']
                assert c.get(path+'/files/report').status_code==404
            finally:missing.rename(proof)
    finally:hidden.rename(sealed)
    assert _count(final)==1 and (evaldir/'final.json').read_bytes()==result_bytes


@pytest.mark.parametrize('mode',['defer','malformed-envelope','invalid-scope','derived-label','duplicate-grain','ambiguous-hour','invalid-date','outside-coverage'])
def test_archive_fixture_http_invalid_admission_never_starts_research(tmp_path,mode):
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,_=_app_host(tmp_path,mode)
    deferred={'action':'defer','plan':None,'reason':'Invented missing archival evidence.'}
    if mode=='defer':answers=[deferred]
    elif mode in ('invalid-scope','derived-label'):
        change={'claim_scope':'forecast'} if mode=='invalid-scope' else {'feature_cols':['x','derived_y']}
        answers=[{**proposal,'plan':_plan_doc(**change)},deferred]
    else:answers=[proposal]
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,start_route,start_body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,answers,intake=intake,
            invalid_envelope=(mode=='malformed-envelope'),invalid_plan=(mode in ('invalid-scope','derived-label')))
        assert admission['status'] in ('deferred','failed') and not admission.get('project_id'),admission
        assert _count(confirmation)==_count(final)==0
        if mode in ('defer','malformed-envelope','invalid-scope','derived-label'):
            assert _count(intake,'intakes')==0
        else:
            # An invalid acquired source is still consumed and can't be
            # re-reserved or repartitioned to make it pass later.
            assert _count(intake,'intakes')==1
        assert not any((tmp_path/'projects').rglob('request.json'))
        assert not any((tmp_path/'projects').rglob('input.csv'))
        assert c.post(start_route,json=start_body).status_code==409
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    reopened=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    restarted=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        archive_admission=reopened)
    with TestClient(restarted,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
        unavailable=c.get('/api/archive-sources').json()['sources'][0]
        assert unavailable['available'] is False
        assert c.post('/api/archive-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
        assert c.get('/api/archive-admissions/'+ident).json()['status']==admission['status']
        assert _count(confirmation)==_count(final)==0


def test_archive_fixture_card_rejects_cross_identity_and_live_masquerade():
    card,_=_approved_fixture()
    with pytest.raises(ValueError):replace(card,source=replace(card.source,edition='synthetic:wrong-edition'))
    live_source=replace(card.source,family='invented-real-like-family',edition='edition',aliases=('invented-live-alias',))
    live_planning=replace(card.planning,source_binding_sha256=live_source.binding_sha256,fixture_only=False)
    with pytest.raises(ValueError):replace(card,source=live_source,planning=live_planning)
    with pytest.raises(ValueError):replace(card,fixture_bytes=None)


@pytest.mark.parametrize('mode',['held-nonnumeric','confirmation-nonnumeric','ontology-defer'])
def test_archive_fixture_later_invalid_or_deferred_consumes_no_extra_evaluation(tmp_path,mode):
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,_=_app_host(tmp_path,mode)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,start_route,start_body=_start(c)
        admission,_=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        # Hidden outcome values are not used to reject or repair the pre-body
        # split. The evaluator's own later one-use scoring reservation governs.
        assert admission['status']=='started',admission
        project_id=admission['project_id'];path='/api/projects/'+project_id;project=tmp_path/'projects'/project_id
        view,history=_research(c,path,project,runtime_root,defer_role='ArchiveOntologyChoice' if mode=='ontology-defer' else None)
        assert view['status']=='failed' and not view.get('assessment_verified') and not view.get('report'),view
        assert _count(intake,'intakes')==1
        if mode=='ontology-defer':
            assert history==['ArchiveConsultationChoice','ArchiveOntologyChoice']
            assert _count(confirmation)==_count(final)==0
        elif mode=='confirmation-nonnumeric':
            assert 'ArchiveFreezeChoice' in history and 'ArchiveFinalChoice' not in history
            assert _count(confirmation)==1 and _count(final)==0
            with confirmation._transaction(False) as db:
                assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='closed_without_result'").fetchone()[0]==1
        else:
            assert 'ArchiveFinalChoice' in history and _count(confirmation)==_count(final)==1
            with confirmation._transaction(False) as db:
                assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
            with final._transaction(False) as db:
                assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='closed_without_result'").fetchone()[0]==1
        assert c.get(path+'/files/report').status_code==404
        assert c.post(path+'/predict',files={'file':('invented.csv',b'x\n240\n','text/csv')}).status_code in (409,422)
        assert c.post(path+'/resume',json={}).status_code==409
        assert c.post(path+'/retry',json={}).status_code==409
        assert c.post(start_route,json=start_body).status_code==409
        assert not (runtime.publication_directory(project_id)/'final.json').exists()
        records=_records(mode);_,_,c_rows,h_rows,x_rows=_populations(records)
        forbidden=tuple(records[i]['marker'] for i in sorted(c_rows+h_rows+x_rows))+(
            'invalid-invented-held-value','invalid-invented-confirmation-value',str(runtime_root))
        for file in project.rglob('*'):
            if file.is_file():_assert_no_marker(file.read_bytes(),forbidden)


def test_archive_actual_identity_hidden_by_default_without_any_source_access(tmp_path):
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    card,_=_approved_fixture()
    live_source=replace(card.source,family='invented-live-family',edition='invented-live-edition',aliases=('invented-live-alias',))
    planning=replace(card.planning,source_binding_sha256=live_source.binding_sha256,fixture_only=False)
    # Only invented metadata: no live body, no source fetch and no role call.
    live=replace(card,source=live_source,planning=planning,fixture_bytes=None)
    runtime_root,_,registry,intake,confirmation,final=_private_host(tmp_path)
    runtime=ArchiveAdmissionRuntime(runtime_root,registry,sources=(live,),initialize=True,root=ROOT)
    assert runtime.cards()==[]
    with pytest.raises(ValueError):
        runtime.begin('0'*64,name='Not authorized',message=_GOAL,research_mode='guided',consent=True,
            stage_and_start=lambda _:pytest.fail('Unexpected source admission'))
    assert _count(intake,'intakes')==_count(confirmation)==_count(final)==0
    assert not any(runtime_root.rglob('request.json'))


def test_archive_dual_use_grain_calendar_requires_explicit_documentary_evidence():
    from harness.model_lab.declarative_archive_plan import (ArchivePublisherDescriptor,ArchiveChronologyPlan,
        validate_archive_plan_against_descriptor)
    plan=ArchiveChronologyPlan.model_validate(_plan_doc())
    descriptor=ArchivePublisherDescriptor.model_validate(_descriptor_doc())
    assert validate_archive_plan_against_descriptor(plan,descriptor)==plan
    doc=_descriptor_doc()
    doc['documented_feature_semantics']=[item for item in doc['documented_feature_semantics'] if item['feature_col']!='hour']
    with pytest.raises(ValueError):
        validate_archive_plan_against_descriptor(plan,ArchivePublisherDescriptor.model_validate(doc))
