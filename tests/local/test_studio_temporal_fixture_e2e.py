"""Stage-2 temporal fixture integration; never a real publisher/provider run.

All source rows are newly invented in this test's trusted fixture card. Model
role answers are scripted solely to exercise the actual app mailboxes, strict
contracts, app-side numerical tools, isolated evaluator and receipt-only
publication. No test outcome counts as an official dataset.
"""
import csv
import io
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic,sleep

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness._artifact_io import sha256,json_bytes,write_atomic_bytes,read_artifact_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyLedger
from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor,TemporalFinalSplitPlan
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
from harness.source_intake_reservation import ApprovedSource,SourceIntakeLedger
from test_temporal_stage1_fixture_composition import _descriptor_doc,_plan_doc,_fixture_records,_csv,_day,_CANARY,_COLUMNS,_GOAL,_ids,_expected_populations

pytestmark=pytest.mark.local_contract
ROOT=Path(__file__).resolve().parents[2]
ORIGIN='http://127.0.0.1:41891'


def _card_metadata(mode='valid'):
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    dev_normalization=NormalizationPlan('csv_header',_COLUMNS,expected_rows=95)
    final_normalization=NormalizationPlan('csv_header',_COLUMNS,expected_rows=10)
    dev_source=ApprovedSource('synthetic:temporal-http-stage2','synthetic:edition',('synthetic:temporal-http-alias',),
        'https://example.invalid/invented-dev.csv',descriptor.descriptor_sha256,dev_normalization.digest)
    final_source=ApprovedSource(dev_source.family,dev_source.edition,dev_source.aliases,
        'https://example.invalid/invented-final.csv',descriptor.descriptor_sha256,final_normalization.digest)
    dev_changes={4:{'x_published':_day(5)}} if mode=='dev-late-feature' else None
    final_changes=({103:{'label_published':_day(115)}} if mode=='held-late-label' else
        {103:{'obs_id':f'{_CANARY}007.'}} if mode=='held-overlap' else
        {103:{'origin':_day(94),'settled':_day(95),'label_published':_day(96),
              'x_published':_day(94),'z_published':_day(94)}} if mode=='held-clock-overlap' else None)
    raw_dev=_csv(_fixture_records(0,95,dev=True,changes=dev_changes))
    raw_final=_csv(_fixture_records(100,110,changes=final_changes))
    proposal={'action':'propose','plan':_plan_doc(),'reason':'Invented explicit publication and maturity dates.'}
    return descriptor,dev_source,final_source,dev_normalization,final_normalization,raw_dev,raw_final,proposal


def _private_host(tmp_path):
    private=tmp_path/'host';private.mkdir(mode=0o700)
    runtime_root=private/'temporal';runtime_root.mkdir(mode=0o700)
    prediction_root=private/'predictions';prediction_root.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'intake.sqlite')
    confirmation=CustodyLedger.initialize(private/'confirmation.sqlite')
    final=CustodyLedger.initialize(private/'final.sqlite')
    registry=AssessmentHostRegistry.initialize(private/'registry.sqlite',intake_ledger=intake,
        confirmation_ledger=confirmation,final_ledger=final)
    return runtime_root,prediction_root,registry,intake,confirmation,final


def _count(ledger,table='attempts'):
    with ledger._transaction(False) as db:
        return db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]


def _assert_no_marker(value,forbidden):
    data=value.encode() if type(value) is str else value
    assert all(marker.encode() not in data for marker in forbidden)


def _start(c):
    assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
    listing=c.get('/api/temporal-sources');assert listing.status_code==200,listing.text
    assert 'example.invalid' not in listing.text and _CANARY not in listing.text
    available=listing.json()['sources'];assert len(available)==1
    card=available[0];assert card['fixture_only'] is True
    route='/api/temporal-sources/'+card['handle']+'/start'
    body=dict(name='Invented temporal HTTP fixture',message=_GOAL,research_mode='guided',consent=True)
    # Browser cannot change the approved metadata, temporal split or source.
    assert c.post('/api/temporal-sources/'+'0'*64+'/start',json=body).status_code in (400,404,409,422)
    assert c.post(route,json={**body,'message':'A different invented goal.'}).status_code in (400,409,422)
    assert c.post(route,json={**body,'consent':False}).status_code in (400,409,422)
    assert c.post(route,json={**body,'freeze_cutoff':_day(88)}).status_code in (400,409,422)
    started=c.post(route,json=body);assert started.status_code in (200,202),started.text
    return started.json()['id'],route,body


def _settle_planning(c,admission_id,runtime_root,descriptor,answers,*,invalid_envelope=False):
    mailbox=runtime_root/admission_id/'planning-mailbox';seen=set();deadline=monotonic()+55
    while monotonic()<deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen:continue
            assert len(seen)<len(answers),'Unexpected extra metadata role request'
            request=json.loads(path.read_bytes());payload=json.loads(request['messages'][1][1])
            assert request['schema_name']=='TemporalFinalPlanProposal'
            assert payload['publisher_descriptor']==descriptor.model_dump(mode='json')
            assert payload['accepted_goal']==_GOAL
            assert 'example.invalid' not in request['agent_message'] and _CANARY not in request['agent_message']
            answer=answers[len(seen)];seen.add(path)
            if not invalid_envelope:
                assert Draft202012Validator(json.loads(request['schema_json'])).is_valid(answer)
            write_atomic_bytes(path.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':'0'*64 if invalid_envelope else request['request_sha256'],
                'raw_response':json.dumps(answer,ensure_ascii=False)}))
        response=c.get('/api/temporal-admissions/'+admission_id);assert response.status_code==200,response.text
        assert _CANARY not in response.text and 'example.invalid' not in response.text
        state=response.json()
        if state['status'] in ('started','deferred','failed','cancelled'):
            return state,seen
        sleep(.02)
    pytest.fail('Temporal fixture metadata admission did not settle')


def _forbidden_markers():
    # Independent oracle from Stage1: Search-only worker must never receive
    # any excluded/C observation or any later Final observation. No marker is
    # supplied to model roles, including those of Search observations.
    rows=_fixture_records(0,95,dev=True)
    _,frozen,confirmation,excluded=_expected_populations(rows)
    assert not frozen & confirmation and not frozen & excluded
    return tuple(f'{_CANARY}{index:03d}.' for index in sorted(confirmation | excluded | set(range(100,110))))


def _research_reply(request,history):
    """Exact scripted role response, based only on the app's visible wire."""
    from test_assessment_worker import _pad
    name=request['schema_name'];schema=json.loads(request['schema_json']);count=history.count(name)
    if name=='TemporalResearchMethodProposal':
        answer={'action':'register','method':{'schema_version':'temporal-research-method.v1',
            'metric_id':'mae','comparison_rule_id':'constant_median','criterion_mode':'named_baseline_gain',
            'max_score':None,'min_gain':.01,'seed':44},'reason':'Invented mean absolute loss and exact comparator.'}
    elif name=='TemporalSearchTurn':
        specs=[('submit_candidate',{'estimator_id':'linear_regularized','objective':'mse',
            'feature_cols':['x'],'params':{'alpha':1.0}}),
            ('measure_baseline',{'rule_id':'constant_median'}),('finish_search_for_assessment',None)]
        assert count<len(specs),'Unexpected repeated model Search request'
        action,experiment=specs[count]
        answer={'action':action,'experiment':json.dumps(experiment) if experiment else None,
            'reason':None if experiment else 'Invented exact measured candidate and comparator for assessment.'}
    elif name in ('TemporalFreezeChoice','TemporalFinalChoice'):
        candidates=[value for value in schema['properties']['candidate_id']['enum'] if value]
        baselines=[value for value in schema['properties']['baseline_id']['enum'] if value]
        assert len(candidates)==len(baselines)==1
        answer={'action':'freeze_for_confirmation' if name=='TemporalFreezeChoice' else 'evaluate_frozen',
            'candidate_id':candidates[0],'baseline_id':baselines[0],
            'reason':'Invented fixture explicitly selects the same measured candidate and registered comparator.'}
    else:
        pytest.fail('Unexpected Stage2 temporal role '+name)
    answer=_pad(answer,schema)
    errors=list(Draft202012Validator(schema).iter_errors(answer))
    assert not errors,[(str(e.json_path),e.message) for e in errors]
    return answer


def _research(c,project_path,project_root,*,expected_terminal='completed'):
    mailbox=project_root/'dot-temporal-research-mailbox';seen=set();history=[];deadline=monotonic()+110
    while monotonic()<deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen:continue
            request=json.loads(path.read_bytes())
            # The worker owns Search-only physical rows, but even Search row
            # values/IDs are not part of a model role request. Only app facts.
            assert _CANARY not in request['agent_message'] and 'example.invalid' not in request['agent_message']
            answer=_research_reply(request,history)
            seen.add(path);history.append(request['schema_name'])
            write_atomic_bytes(path.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':request['request_sha256'],'raw_response':json.dumps(answer,ensure_ascii=False)}))
        got=c.get(project_path);assert got.status_code==200,got.text
        view=got.json();assert _CANARY not in got.text and 'example.invalid' not in got.text
        if view.get('assessment_verified') and view.get('report'):
            return view,history
        if view['status'] in ('failed','cancelled'):
            return view,history
        sleep(.02)
    pytest.fail('Temporal fixture worker did not settle')


def _approved_fixture(mode='valid'):
    from harness.model_lab.declarative_temporal_contracts import TemporalPlanningAuthority
    from harness.temporal_admission_runtime import TemporalApprovedFixture
    descriptor,dev_source,final_source,dev_norm,final_norm,dev_raw,final_raw,proposal=_card_metadata(mode)
    planning=TemporalPlanningAuthority(development_source_binding_sha256=dev_source.binding_sha256,
        final_source_binding_sha256=final_source.binding_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        accepted_goal_sha256=canonical_sha256(_GOAL),approved_scope_sha256=studio.assessment_scope_sha256(_GOAL,'guided'),
        model='gpt-6.2-astra',effort='ultra',max_calls=20,max_seconds=180,max_response_bytes=64*1024)
    card=TemporalApprovedFixture(display_name='Invented temporal fixture',development_source=dev_source,
        final_source=final_source,development_normalization=dev_norm,final_normalization=final_norm,
        descriptor=descriptor,planning=planning,accepted_goal=_GOAL,research_mode='guided',
        development_fixture_bytes=dev_raw,final_fixture_bytes=final_raw)
    return card,proposal


def _app_host(tmp_path,mode='valid'):
    from harness.temporal_admission_runtime import TemporalAdmissionRuntime
    from harness.studio_temporal_publication import TemporalFixturePublication
    runtime_root,prediction_root,registry,intake,confirmation,final=_private_host(tmp_path)
    card,proposal=_approved_fixture(mode)
    runtime=TemporalAdmissionRuntime(runtime_root,registry,sources=(card,),initialize=True,root=ROOT)
    publication=TemporalFixturePublication(registry,runtime.publication_directory,prediction_root)
    app=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        temporal_admission=runtime,temporal_publication=publication)
    return app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,prediction_root


@pytest.mark.parametrize('mode',['valid','held-late-label','held-overlap','held-clock-overlap'])
def test_temporal_fixture_http_actual_search_freeze_confirmation_final_and_keyless_prediction(tmp_path,mode):
    pytest.importorskip('cryptography')
    from harness.model_lab.declarative_temporal_contracts import temporal_claimed_for_publication
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,prediction_root=_app_host(tmp_path,mode)
    forbidden=_forbidden_markers()
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,start_route,start_body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal])
        assert admission['status']=='started',admission
        assert len(seen)==1
        project_id=admission['project_id'];path='/api/projects/'+project_id;project=tmp_path/'projects'/project_id
        assert not (project/'input.csv').exists()  # no full DEV or ordinary upload path
        authority=temporal_claimed_for_publication(registry,project_id).authority
        assert authority.scope_lock.plan.model_dump(mode='json')==proposal['plan']
        assert authority.scope_lock.descriptor==card.descriptor
        assert authority.fixture_only is True and authority.admission_calls==1
        assert authority.max_calls==card.planning.max_calls-1 and 0<authority.max_seconds<card.planning.max_seconds
        assert authority.receipt==authority.final_binding.final_receipt
        assert intake.verify_receipt(authority.receipt)==authority.receipt.receipt_sha256
        assert authority.final_binding.development_sha256==sha256(card.development_fixture_bytes)
        assert authority.holdout_sha256==sha256(card.final_fixture_bytes)
        # Independent recomputation only on invented fixture records; the real
        # worker must not receive this full development body or private slices.
        expected=materialize_temporal_dev_partitions(card.development_fixture_bytes,authority.scope_lock.plan,
            expected_development_sha256=sha256(card.development_fixture_bytes),expected_plan_sha256=authority.plan_sha256,
            descriptor_sha256=authority.descriptor_sha256,role_evidence_sha256=authority.role_evidence_sha256)
        assert authority.dev_receipt==expected.receipt
        assert c.post(start_route,json=start_body).status_code==409
        view,history=_research(c,path,project)
        evaldir=runtime.publication_directory(project_id)
        assert history==['TemporalResearchMethodProposal','TemporalSearchTurn','TemporalSearchTurn','TemporalSearchTurn',
            'TemporalFreezeChoice','TemporalFinalChoice'],history
        # No worker file, including private research logs, may contain an
        # admitted Confirmation row, excluded row or later held row. Exact
        # complete DEV/C/held bytes may never be staged as Studio input.
        protected=(card.development_fixture_bytes,expected.confirmation_csv,card.final_fixture_bytes)
        for file in project.rglob('*'):
            if file.is_file():
                data=file.read_bytes()
                _assert_no_marker(data,forbidden)
                assert all(body not in data for body in protected),file.name
        assert _count(intake,'intakes')==1  # original final source one use
        assert _count(confirmation)==1
        with confirmation._transaction(False) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        assert _count(final)==1
        if mode!='valid':
            assert view['status']=='failed' and not view['assessment_verified'] and not view['report'],view
            with final._transaction(False) as db:
                assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='closed_without_result'").fetchone()[0]==1
            assert c.get(path+'/files/report').status_code==404
            assert c.post(path+'/predict',files={'file':('invented.csv',b'x\n120\n','text/csv')}).status_code in (409,422)
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
            assert not (evaldir/'final.json').exists()
            return
        assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False,view
        assert view['assessment_prediction_available'] and view['assessment_result']['passed']
        assert view['assessment_result']['rows']==10
        assert view['assessment_source_kind']=='temporal-publisher-separated'
        with final._transaction(False) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        report=c.get(path+'/files/report');assert report.status_code==200,report.text
        template=c.get(path+'/files/template');assert template.status_code==200,template.text
        assert next(csv.reader(io.StringIO(template.content.decode('utf-8-sig'))))==['x']
        _assert_no_marker(report.content,forbidden);_assert_no_marker(template.content,forbidden)
        # Targetless fixture prediction uses the explicitly frozen feature order.
        predicted=c.post(path+'/predict',files={'file':('labels-absent.csv',b'x\n120\n121\n','text/csv')})
        assert predicted.status_code==200,predicted.text
        prediction=predicted.json();assert prediction['rows']==2
        download=c.get(path+'/files/'+prediction['id']);assert download.status_code==200
        pred_rows=list(csv.DictReader(io.StringIO(download.content.decode('utf-8-sig'))))
        assert [float(row['prediction']) for row in pred_rows]==pytest.approx([241,243],abs=1)
        _assert_no_marker(json.dumps(prediction),forbidden)
        from harness.model_lab.app_temporal_evaluator_process import load_committed_temporal_evaluation
        committed=load_committed_temporal_evaluation(evaldir,registry,project_id)
        assert committed['final'].rows==10 and committed['final'].passed
        assert committed['manifest'].model_binding.training_sha256==authority.dev_receipt.frozen_search.csv_sha256
        assert committed['manifest'].model_binding.training_membership_sha256==authority.dev_receipt.frozen_search.membership_sha256
        saved=json.loads((prediction_root/project_id/(prediction['id']+'.json')).read_text())
        assert saved['model_sha256']==committed['manifest'].model_sha256
        result_bytes=(evaldir/'final.json').read_bytes()
        assert not json.loads(result_bytes)['official_evaluation']
        assert c.post(path+'/resume',json={}).status_code==409
        assert c.post(path+'/retry',json={}).status_code==409
    # Reopen the existing private runtime/journal and keyless publication only.
    from harness.temporal_admission_runtime import TemporalAdmissionRuntime
    from harness.studio_temporal_publication import TemporalFixturePublication
    reopened=TemporalAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    publication=TemporalFixturePublication(registry,reopened.publication_directory,prediction_root)
    restarted=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        temporal_admission=reopened,temporal_publication=publication)
    sealed=evaldir/'source.sealed';hidden=sealed.with_suffix('.fixture-hidden');sealed.rename(hidden)
    try:
        with TestClient(restarted,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
            assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
            unavailable=c.get('/api/temporal-sources').json()['sources'][0]
            assert unavailable['available'] is False
            assert c.post('/api/temporal-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
            assert c.get(path).json()['assessment_verified']
            assert c.get(path+'/files/report').status_code==200
            assert c.get(path+'/files/'+prediction['id']).status_code==200
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
            assert (evaldir/'final.json').read_bytes()==result_bytes and _count(final)==1
            # Without the committed final receipt no report or prediction may
            # be reconstructed from a worker status, an artifact or a score.
            proof=evaldir/'final.json';missing=evaldir/'final.json.fixture-hidden';proof.rename(missing)
            try:
                assert not c.get(path).json()['assessment_verified']
                assert c.get(path+'/files/report').status_code==404
            finally: missing.rename(proof)
    finally: hidden.rename(sealed)
    assert _count(final)==1 and (evaldir/'final.json').read_bytes()==result_bytes


@pytest.mark.parametrize('mode',['defer','malformed-envelope','dev-late-feature'])
def test_temporal_fixture_http_prebody_or_dev_invalid_never_starts_research(tmp_path,mode):
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root,_=_app_host(tmp_path,mode)
    answer=({'action':'defer','plan':None,'reason':'Invented missing evidence.'} if mode=='defer' else proposal)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,start_route,start_body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[answer],invalid_envelope=(mode=='malformed-envelope'))
        assert admission['status']==('deferred' if mode=='defer' else 'failed'),admission
        assert len(seen)==1 and not admission.get('project_id')
        assert _count(confirmation)==_count(final)==0
        if mode!='dev-late-feature':assert _count(intake,'intakes')==0
        assert not any((tmp_path/'projects').rglob('request.json'))
        assert not any((tmp_path/'projects').rglob('input.csv'))
        assert c.post(start_route,json=start_body).status_code==409

    from harness.temporal_admission_runtime import TemporalAdmissionRuntime
    reopened=TemporalAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    restarted=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        temporal_admission=reopened)
    with TestClient(restarted,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
        unavailable=c.get('/api/temporal-sources').json()['sources'][0]
        assert unavailable['available'] is False
        assert c.post('/api/temporal-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
        assert c.get('/api/temporal-admissions/'+ident).json()['status']==admission['status']
        assert _count(confirmation)==_count(final)==0


def test_temporal_fixture_card_rejects_cross_source_identity_before_any_http_admission():
    card,_=_approved_fixture()
    with pytest.raises(ValueError):
        replace(card,final_source=card.development_source,final_normalization=card.development_normalization)
