"""Stage-3 ASGI HTTP + genuine spawned app/evaluator E2E, invented source only.

Scripted replies stand in for an LLM solely for regression testing. The full
invented body belongs to the trusted fixture card; the browser API and all
research role requests must receive neither full raw data nor held rows. No
network publisher, provider, real data, prior project or existing store used.
"""
import csv
import io
import json
from pathlib import Path
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness._artifact_io import json_bytes, sha256, write_atomic_bytes, read_artifact_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.combined_assessment_authority import CombinedPlanningAuthority
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyLedger
from harness.model_lab.app_evaluator_process import load_committed_app_evaluation
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor, CombinedOuterSplitPlan
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_source_intake import NormalizationPlan, normalize_development_csv
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger, CombinedSourceIntakeReceipt
from harness.studio_assessment_publication import AssessmentPublication
from test_assessment_worker import GOAL, _offer, _ontology, _pad, _property
from test_studio_full_assessment_e2e import _script
from test_declarative_final_plan import proposal, relative

pytestmark = pytest.mark.local_contract
ROOT = Path(__file__).resolve().parents[2]
ORIGIN = 'http://127.0.0.1:41891'
_UNIQUE_ID = 7139200000000


def _invented_card(group=False):
    from harness.combined_admission_runtime import CombinedApprovedSource

    columns = [dict(name='row_id', data_type='integer', role='key', unit=None),
        dict(name='x', data_type='number', role='input', unit=None),
        dict(name='outcome', data_type='number', role='outcome', unit=None)]
    if group:
        columns.insert(1, dict(name='group_code', data_type='integer', role='group', unit=None))
    descriptor = CombinedPublisherDescriptor.model_validate(dict(
        schema_version='combined-publisher-descriptor.v2', table_id='input', columns=columns,
        documented_grain_keys=[['row_id']], documented_group_keys=[['group_code']] if group else [],
        observation_description='Each row records one invented observational measurement.',
        documented_independence_basis=dict(kind='group_dependence_documented' if group else 'separate_observations_documented',
            description='Invented documentation identifies dependent groups.' if group else
                        'Invented documentation identifies independent observations.')))
    source_rows = 240
    normalization = NormalizationPlan('csv_headerless', tuple(col['name'] for col in columns), source_rows)
    out = io.StringIO(newline='')
    writer = csv.writer(out, lineterminator='\n')
    for i in range(source_rows):
        writer.writerow([_UNIQUE_ID+i, i//20, i, 2*i+3] if group else [_UNIQUE_ID+i, i, 2*i+3])
    # Full invented fixture exists only in this trusted host test card; never
    # passed through HTTP or placed in a Studio draft, mailbox or project.
    raw = out.getvalue().encode()
    source = ApprovedSource('synthetic:stage3-http-combined', 'synthetic:edition-one',
        ('synthetic:stage3-http-alias',), 'https://example.invalid/invented-combined.csv',
        descriptor.descriptor_sha256, normalization.digest)
    planning = CombinedPlanningAuthority(source_binding_sha256=source.binding_sha256,
        descriptor_sha256=descriptor.descriptor_sha256, accepted_goal_sha256=canonical_sha256(GOAL),
        approved_scope_sha256=studio.assessment_scope_sha256(GOAL, 'guided'),
        model='gpt-6.2-astra', effort='ultra', max_calls=24, max_seconds=180, max_response_bytes=64*1024)
    card = CombinedApprovedSource(display_name='Invented combined assessment fixture', source=source,
        normalization=normalization, descriptor=descriptor, planning=planning, accepted_goal=GOAL,
        research_mode='guided', approved_publisher_host='example.invalid', fixture_bytes=raw)
    outer = dict(schema_version='combined-outer-split-plan.v1', task='regression', target_col='outcome',
        grain_columns=['row_id'], row_grain_table=None, strategy='group_hash' if group else 'position_hash',
        group_cols=['group_code'] if group else [], fraction_numerator=1, fraction_denominator=5, seed=127,
        decision_time='측정 전', prediction_horizon='같은 관측 결과를 예측', rationale='Invented documented observations.')
    return card, {'action':'propose','plan':outer,'reason':'Invented comparison of the same-observation result.'}


def _host(tmp_path, group=False):
    from harness.combined_admission_runtime import CombinedAdmissionRuntime

    private = tmp_path/'host'; private.mkdir(mode=0o700)
    runtime_root = private/'combined'; runtime_root.mkdir(mode=0o700)
    prediction_root = private/'predictions'; prediction_root.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(private/'intake.sqlite')
    conf = CustodyLedger.initialize(private/'conf.sqlite'); final = CustodyLedger.initialize(private/'final.sqlite')
    registry = AssessmentHostRegistry.initialize(private/'registry.sqlite', intake_ledger=intake,
        confirmation_ledger=conf, final_ledger=final)
    card, proposal = _invented_card(group)
    runtime = CombinedAdmissionRuntime(runtime_root, registry, sources=(card,), root=ROOT, initialize=True)
    publication = AssessmentPublication(registry, runtime.publication_directory, prediction_root)
    app = studio.create_app(tmp_path/'projects', ORIGIN, 'launch-code', root=ROOT,
        assessment_registry=registry, assessment_publication=publication, combined_admission=runtime)
    return app, runtime, registry, intake, conf, final, card, proposal, runtime_root, prediction_root


def _rows(ledger, table='attempts'):
    with ledger._transaction(False) as db:
        return db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]


def _start(c, card):
    assert c.post('/api/session', headers={'X-Launch':'launch-code'}).is_success
    result = c.get('/api/combined-sources'); assert result.status_code == 200, result.text
    sources = result.json()['sources']; assert len(sources) == 1
    item = sources[0]; assert item['fixture_only'] is True
    assert 'example.invalid' not in result.text and str(_UNIQUE_ID) not in result.text
    assert card.source.binding_sha256 not in result.text
    route = '/api/combined-sources/' + item['handle'] + '/start'
    body = dict(name='Invented HTTP combined assessment', message=GOAL, research_mode='guided', consent=True)
    # Browser can't replace the approved source identity, goal or split.
    assert c.post('/api/combined-sources/' + '0'*64 + '/start', json=body).status_code in (404,409,422)
    assert c.post(route, json={**body, 'message':'A different invented goal.'}).status_code in (400,409,422)
    assert c.post(route, json={**body, 'consent':False}).status_code in (400,409,422)
    assert c.post(route, json={**body, 'seed':999}).status_code in (400,409,422)
    response = c.post(route, json=body); assert response.status_code in (200,202), response.text
    return response.json()['id'], route, body


def _prebody(c, admission_id, runtime_root, card, answers, *, malformed=False):
    mailbox = runtime_root/admission_id/'planning-mailbox'
    seen = set(); deadline = monotonic()+45
    while monotonic() < deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen: continue
            assert len(seen) < len(answers), 'Unexpected extra metadata-only role call'
            request = json.loads(path.read_bytes())
            payload = json.loads(request['messages'][1][1])
            assert request['schema_name'] == 'CombinedSourceAdmissionProposal'
            assert payload['publisher_descriptor'] == card.descriptor.model_dump(mode='json')
            assert payload['accepted_goal'] == GOAL
            assert payload['capabilities']['source_access_authorized'] is False
            assert payload['capabilities']['official_evaluation_authorized'] is False
            assert 'example.invalid' not in request['agent_message'] and str(_UNIQUE_ID) not in request['agent_message']
            answer = answers[len(seen)]; seen.add(path)
            write_atomic_bytes(path.parent/'response.json', json_bytes({'request_id':request['request_id'],
                'request_sha256':'bad' if malformed else request['request_sha256'], 'raw_response':json.dumps(answer,ensure_ascii=False)}))
        response = c.get('/api/combined-admissions/'+admission_id)
        assert response.status_code == 200, response.text
        state = response.json()
        assert 'example.invalid' not in response.text and str(_UNIQUE_ID) not in response.text
        if state['status'] in ('started','failed','deferred','cancelled'):
            return state, seen
        sleep(.02)
    pytest.fail('Combined pre-body HTTP admission did not settle')


def _worker_script(request, history, group=False, group_mismatch=False):
    name = request['schema_name']; schema = json.loads(request['schema_json']); count = history.count(name)
    if name == 'ConsultationStep' and count == 1:
        result = _offer(); result['payload']['source_turn_ids'] = ['customer-1','customer-2']
        if 'prediction_horizon' in schema.get('$defs',{}).get('DecisionTerms',{}).get('properties',{}):
            result['payload']['decision_terms']['prediction_horizon'] = '같은 관측 결과를 예측'
    elif name == 'OntologyProposal' and group:
        result = _ontology()
        result['payload']['entities'][0]['properties'].append(_property('group_code',role='metadata',availability='static'))
    elif name == 'FinalSplitPlanProposal':
        result = {**proposal(assessment_criterion=relative(), split_mode='group_kfold' if group and not group_mismatch else 'kfold'),
            'task':'regression','target_col':'outcome','group_col':'group_code' if group and not group_mismatch else None,
            'row_id_col':'row_id'}
    else:
        return _script(request, history, False, GOAL, False)
    result = _pad(result, schema)
    if not (name == 'FinalSplitPlanProposal' and group_mismatch):
        errors = list(Draft202012Validator(schema).iter_errors(result))
        assert not errors, [(str(e.json_path), e.message) for e in errors]
    return result


def _worker(c, path, project, *, group=False, group_mismatch=False, held_ids=()):
    seen=set(); history=[]; answered=[]; deadline=monotonic()+100
    while monotonic() < deadline:
        for req in sorted((project/'dot-assessment-mailbox').glob('*/request.json')):
            if req in seen:continue
            request=json.loads(req.read_bytes())
            assert all(value not in request['agent_message'] for value in held_ids)
            if request['schema_name'] in ('ConsultationStep','OntologyProposal','FinalSplitPlanProposal'):
                locked=json.loads(request['messages'][1][1])['combined_outer_scope']
                assert locked['task']=='regression' and locked['target_col']=='outcome'
                assert locked['grain_columns']==['row_id'] and locked['required_group_cols']==(['group_code'] if group else [])
                assert locked['prior_decision_time']=='측정 전' and locked['prior_prediction_horizon']=='같은 관측 결과를 예측'
            if request['schema_name']=='DeclarativeFinalChoice':
                packet=json.loads(request['messages'][1][1])
                assert packet['assessment_source_kind']=='combined-source-derived'
                assert 'outer_holdout_rows' not in packet and 'full_source_rows' not in packet
            response=_worker_script(request,history,group,group_mismatch)
            seen.add(req); history.append(request['schema_name'])
            write_atomic_bytes(req.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':request['request_sha256'],'raw_response':json.dumps(response,ensure_ascii=False)}))
        view=c.get(path).json(); card=view.get('assessment_card')
        assert all(value not in json.dumps(view) for value in held_ids)
        if card and card['turn'] not in answered:
            text='예. 예측 연구만 진행해 주세요. 실제 업무 적용은 별도로 판단합니다.' if card['kind']=='question' else '수락합니다'
            reply={k:card[k] for k in ('generation','turn','card_sha256')}|{'text':text}
            assert c.post(path+'/reply',json={**reply,'card_sha256':'0'*64}).status_code==409
            assert c.post(path+'/reply',json=reply).status_code==200
            assert c.post(path+'/reply',json=reply).status_code==409
            answered.append(card['turn'])
        if view.get('assessment_verified') and view.get('report'):
            return view, history, answered
        if view['status'] in ('failed','cancelled'):
            return view, history, answered
        sleep(.02)
    pytest.fail('Combined Studio research worker did not settle')


@pytest.mark.parametrize('group,group_mismatch', [(False,False),(True,False),(True,True)],
    ids=['position','group','locked-group-mismatch'])
def test_combined_fixture_http_plan_to_exact_one_shot_report_predict_and_restart(tmp_path, group, group_mismatch):
    pytest.importorskip('cryptography')
    app,runtime,registry,intake,conf,final,card,outer,runtime_root,prediction_root = _host(tmp_path,group)
    result_bytes = None
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        admission_id,start_route,start_body = _start(c,card)
        admission, requests = _prebody(c,admission_id,runtime_root,card,[outer])
        assert admission['status']=='started',admission
        assert len(requests)==1
        ident=admission['project_id']; path='/api/projects/'+ident; project=tmp_path/'projects'/ident
        # A plan accepted by the app's real pre-body mailbox must bind the
        # exact persisted v2 source, DEV and held memberships in the registry.
        authority=registry.claimed_for_publication(ident).authority
        receipt=authority.receipt; assert type(receipt) is CombinedSourceIntakeReceipt
        assert intake.verify_combined_receipt(receipt)==receipt.receipt_sha256
        assert authority.scope_lock.plan.model_dump(mode='json')==outer['plan']
        assert authority.scope_lock.descriptor==card.descriptor
        raw=card.fixture_bytes
        normalized=normalize_development_csv(raw,card.normalization)
        expected=derive_combined_static_partitions(normalized,CombinedOuterSplitPlan.model_validate(outer['plan']),
            expected_source_sha256=sha256(normalized), expected_plan_sha256=receipt.derivation.plan_sha256,
            source_binding_sha256=card.source.binding_sha256, role_evidence_sha256=receipt.derivation.role_evidence_sha256)
        assert receipt.derivation==expected.derivation
        assert read_artifact_bytes(project/'input.csv')==expected.development_csv
        assert sha256(normalized)==receipt.normalized_sha256!=receipt.holdout_sha256
        held_ids=tuple(row[0] for row in list(csv.reader(io.StringIO(expected.holdout_csv.decode())))[1:])
        assert held_ids and all(value.encode() not in expected.development_csv for value in held_ids)
        # Consumed admissions are never reopened or re-split from a browser.
        assert c.post(start_route,json=start_body).status_code==409
        with pytest.raises(ValueError): intake.reserve(card.source)
        view,history,answered=_worker(c,path,project,group=group,group_mismatch=group_mismatch,held_ids=held_ids)
        evaldir=runtime.publication_directory(ident)
        assert answered==[1,2]
        assert 'FinalSplitPlanProposal' in history
        if group_mismatch:
            assert view['status']=='failed' and not view['assessment_verified'] and not view['report']
            assert 'DeclarativeAssessmentSearchTurn' not in history and _rows(conf)==_rows(final)==0
            assert _rows(intake,'intakes')==1
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
            assert not (evaldir/'final.json').exists()
            return
        assert history.count('DeclarativeAssessmentSearchTurn')==4,history
        assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False,view
        assert view['assessment_prediction_available'] and view['assessment_result']['passed']
        assert view['assessment_result']['rows']==receipt.derivation.holdout_rows
        assert view['assessment_source_kind']=='combined-source-derived'
        assert view['assessment_source_rows']=={'full':receipt.derivation.full_rows,'development':receipt.derivation.development_rows,'outer_holdout':receipt.derivation.holdout_rows}
        assert 'DeclarativeFreezeChoice' in history and 'DeclarativeFinalChoice' in history
        report=c.get(path+'/files/report'); assert report.status_code==200,report.text
        template=c.get(path+'/files/template'); assert template.status_code==200,template.text
        assert all(value.encode() not in report.content and value.encode() not in template.content for value in held_ids)
        prediction=c.post(path+'/predict',files={'file':('new-label-free.csv',b'x\n260\n261\n','text/csv')})
        assert prediction.status_code==200,prediction.text
        prediction_result=prediction.json(); assert prediction_result['rows']==2
        assert prediction_result['assessment_source_kind']=='combined-source-derived'
        assert c.get(path+'/files/'+prediction_result['id']).status_code==200
        evidence=load_committed_app_evaluation(evaldir,registry,ident)
        assert evidence['manifest'].fixture_only and evidence['final']['official_evaluation'] is False
        assert evidence['manifest'].holdout_sha256==receipt.holdout_sha256
        assert evidence['manifest'].source_intake_receipt_sha256==receipt.receipt_sha256
        assert _rows(conf)==_rows(final)==1
        with final._transaction(False) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        result_bytes=(evaldir/'final.json').read_bytes()
        receipt_prediction=json.loads((prediction_root/ident/(prediction_result['id']+'.json')).read_bytes())['prediction']
        assert receipt_prediction['model_sha256']==evidence['manifest'].model_sha256
        assert c.post(path+'/resume',json={}).status_code==409
        assert c.post(path+'/retry',json={}).status_code==409
        # Examine only this test's invented project files. Even private worker
        # role transcripts and run artifacts must omit every held observation ID.
        for file in project.rglob('*'):
            if file.is_file():
                data=file.read_bytes()
                assert all(value.encode() not in data for value in held_ids),file.name
        assert all(value.encode() not in (evaldir/'source.sealed').read_bytes() for value in held_ids)
    # Keyless restart recovers only the previously committed fixture report and
    # saved prediction; never reopen or use the held source to re-evaluate.
    from harness.combined_admission_runtime import CombinedAdmissionRuntime
    reopened=CombinedAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    fresh=AssessmentPublication(registry,reopened.publication_directory,prediction_root)
    restart=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,
        assessment_registry=registry,assessment_publication=fresh,combined_admission=reopened)
    ciphertext=evaldir/'source.sealed'; hidden=ciphertext.with_suffix('.fixture-hidden'); ciphertext.rename(hidden)
    try:
        with TestClient(restart,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
            assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
            assert c.get(path).json()['assessment_verified']
            unavailable=c.get('/api/combined-sources').json()['sources'][0]
            assert unavailable['available'] is False
            assert c.post('/api/combined-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
            assert c.get(path+'/files/report').status_code==200
            assert c.get(path+'/files/'+prediction_result['id']).status_code==200
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
            assert (evaldir/'final.json').read_bytes()==result_bytes
            assert _rows(final)==1
            proof=evaldir/'final.json'; missing=evaldir/'final.json.fixture-hidden'; proof.rename(missing)
            try:
                bad=c.get(path).json();assert not bad['assessment_verified'] and not bad['report']
                assert c.get(path+'/files/report').status_code==404
                assert c.post(path+'/predict',files={'file':('new.csv',b'x\n260\n','text/csv')}).status_code in (409,422)
            finally:missing.rename(proof)
    finally:hidden.rename(ciphertext)
    assert (evaldir/'final.json').read_bytes()==result_bytes and _rows(final)==1


@pytest.mark.parametrize('mode',['defer','malformed-envelope'])
def test_combined_http_rejected_prebody_never_admits_raw_or_starts_worker(tmp_path,mode):
    app,runtime,registry,intake,conf,final,card,outer,runtime_root,_ = _host(tmp_path)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        admission_id,start_route,start_body=_start(c,card)
        response = {'action':'defer','plan':None,'reason':'Invented scope unresolved.'} if mode=='defer' else outer
        state,seen=_prebody(c,admission_id,runtime_root,card,[response],malformed=(mode=='malformed-envelope'))
        assert state['status']==('deferred' if mode=='defer' else 'failed'),state
        assert len(seen)==1 and not state.get('project_id')
        assert _rows(intake,'intakes')==_rows(conf)==_rows(final)==0
        assert not (runtime_root/admission_id/'evaluator'/'source.sealed').exists()
        assert c.post(start_route,json=start_body).status_code==409
        assert not any((tmp_path/'projects').rglob('input.csv'))

    # A fresh runtime and regenerated UI handle still cannot replay a consumed
    # metadata-only intent, even though no source body was admitted.
    from harness.combined_admission_runtime import CombinedAdmissionRuntime
    reopened=CombinedAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    app=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,
        assessment_registry=registry,combined_admission=reopened)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
        unavailable=c.get('/api/combined-sources').json()['sources'][0]
        assert unavailable['available'] is False
        assert c.get('/api/combined-admissions/'+admission_id).json()['status']==state['status']
        assert c.post('/api/combined-sources/'+unavailable['handle']+'/start',json=start_body).status_code==409
        assert _rows(intake,'intakes')==_rows(conf)==_rows(final)==0
