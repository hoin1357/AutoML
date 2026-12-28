"""Actual Studio HTTP + spawned worker + separate app evaluator, invented fixtures only."""
import json
from time import monotonic, sleep
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from harness import studio
from harness._artifact_io import sha256, json_bytes, write_atomic_bytes, read_artifact_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.evaluator_reservation import CustodyContext,CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger,ApprovedSource
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.model_lab.app_evaluator_process import AppEvaluatorProcess,load_committed_app_evaluation
from harness.studio_worker import assessment_launcher
from test_assessment_worker import GOAL,_offer,_ontology,_pad
from test_declarative_final_plan import proposal,relative

ROOT=Path(__file__).resolve().parents[2]
ORIGIN='http://127.0.0.1:41891'
TRAIN=('row_id,x,outcome\n'+''.join(f'{i+1},{i},{2*i+3}\n' for i in range(180))).encode()
HELD=('row_id,x,outcome\n'+''.join(f'{i+1},{i},{2*i+3}\n' for i in range(1000,1060))).encode()

def _script(request,history,multiclass=False,goal=GOAL,row_grain=False):
    name=request['schema_name']; schema=json.loads(request['schema_json']); count=history.count(name)
    if name=='ConsultationStep':
        if count==0:
            result={'action':'ask_questions','payload':{'source_turn_ids':['customer-1'],'questions':['이 연구에서 검증 결과를 먼저 비교하고 업무 적용은 별도로 판단할까요?'],'open_questions':[]}}
        elif count==1:
            result=_offer();result['payload']['source_turn_ids']=['customer-1','customer-2']
            if multiclass:
                result['payload']['proposed_direction']='사전 입력 x로 결과 범주를 분류하고 가장 빈번한 범주와 비교합니다.'
                result['payload']['decision_terms'].update(original_option=goal,action='결과 범주 분류',comparison='가장 빈번한 범주',prediction_target='결과 범주',prediction_kind='category',preserve_class_ratio=True,rule_policy={'comparison_rule_id':'majority_class','allowed_fallback_rule_ids':[]})
            if row_grain:
                result['payload']['decision_terms'].update(grain_columns=[],row_grain_table="input",signal_columns=[],input_scope="eligible_discretion",objective_spec={"metric_id":"accuracy"},rule_policy=None)
        else: pytest.fail('unexpected extra consultation')
    elif name=='OntologyProposal':
        result=_ontology()
        if row_grain: result['payload']['entities'][0].update(key_columns=[],source_status="documented")
    elif name=='FinalSplitPlanProposal':
        result={**proposal(assessment_criterion=relative(metric_id='accuracy',comparison_rule_id='majority_class') if multiclass else relative(),split_mode='stratified_kfold' if multiclass else 'kfold'),'task':'multiclass' if multiclass else 'regression','target_col':'outcome','group_col':None,'row_id_col':None if row_grain else 'row_id'}
    elif name=='DeclarativeAssessmentSearchTurn':
        specs=[('submit_candidate',{'estimator_id':'linear_regularized','objective':'mse','feature_cols':['x'],'params':{'alpha':1}}),('screen_candidate',{'estimator_id':'hist_gbdt','objective':'mse','feature_cols':['x'],'params':{'max_iter':20,'max_depth':3}}),('measure_baseline',{'rule_id':'constant_median'}),('finish_search_for_assessment',None)]
        if multiclass:
            specs=[('submit_candidate',{'estimator_id':'linear_regularized','objective':'logloss','feature_cols':['x'],'params':{'C':100}}),('screen_candidate',{'estimator_id':'hist_gbdt','objective':'logloss','feature_cols':['x'],'params':{'max_iter':50,'max_depth':4}}),('measure_baseline',{'rule_id':'majority_class'}),('finish_search_for_assessment',None)]
        action,exp=specs[count]
        result={'action':action,'experiment':json.dumps(exp) if exp else None,'reason':None if exp else 'Fixture requests separate assessment of measured candidates and exact comparator.','recommended_bundle_id':None,'missing_signals':None}
    elif name in {'DeclarativeFreezeChoice','DeclarativeFinalChoice'}:
        candidate_ids=[v for v in schema['properties']['candidate_id']['enum'] if v]
        baseline_ids=[v for v in schema['properties']['baseline_id']['enum'] if v]
        if name=='DeclarativeFreezeChoice':
            packet=json.loads(request['messages'][1][1])
            assert len(packet['models'])==2
            best=(max if multiclass else min)(packet['models'],key=lambda m:m['mean_score'])
            candidate=best['experiment_id']
        else: candidate=candidate_ids[0]
        result={'action':'freeze_for_confirmation' if name=='DeclarativeFreezeChoice' else 'evaluate_frozen','candidate_id':candidate,'baseline_id':baseline_ids[0],'reason':'Synthetic regression fixture chooses the measured candidate and exact comparison.'}
    else: pytest.fail(f'unexpected app schema {name}')
    result=_pad(result,schema)
    errors=list(Draft202012Validator(schema).iter_errors(result))
    assert not errors,[(str(e.json_path),e.message) for e in errors]
    return result

@pytest.mark.parametrize('multiclass,row_grain',[(False,False),(True,False),(True,True)],ids=['regression','ten_class','keyless_ten_class'])
def test_studio_full_assessment_e2e(tmp_path,multiclass,row_grain):
    goal='측정 전에 확인 가능한 x 값으로 결과 범주를 예측해 가장 빈번한 범주와 비교하고 싶어요.' if multiclass else GOAL
    training=('row_id,x,outcome\n'+''.join(f'{i+1},{i%10},{i%10}\n' for i in range(500))).encode() if multiclass else TRAIN
    held=('row_id,x,outcome\n'+''.join(f'{i+1},{i%10},{i%10}\n' for i in range(1000,1060))).encode() if multiclass else HELD
    if row_grain:
        training=('x,outcome\n'+''.join(f'{(i%10)*10+(i//10)*.001:.4f},{i%10}\n' for i in range(500))).encode()
        held=('x,outcome\n'+''.join(f'{(i%10)*10+.6+(i//10)*.001:.4f},{i%10}\n' for i in range(60))).encode()
    from harness.studio_assessment_publication import AssessmentPublication
    from harness.assessment_runtime import run_assessment
    private=tmp_path/'host';private.mkdir(mode=0o700);pred=private/'predictions';pred.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'intake.sqlite')
    conf=CustodyLedger.initialize(private/'conf.sqlite');final=CustodyLedger.initialize(private/'final.sqlite')
    reg=AssessmentHostRegistry.initialize(private/'registry.sqlite',intake_ledger=intake,confirmation_ledger=conf,final_ledger=final)
    plan=NormalizationPlan('csv_header',('x','outcome') if row_grain else ('row_id','x','outcome'),expected_rows=60)
    source=ApprovedSource('synthetic:full-assessment','synthetic:edition-one',('synthetic:alias-one',),'https://example.invalid/fixture.csv',sha256(b'invented publisher'),plan.digest)
    evaldir=private/'evaluator';pub=AssessmentPublication(reg,lambda _:evaldir,pred)
    with AppEvaluatorProcess(evaldir,reg,fixture_only=True) as evaluator:
        receipt=evaluator.acquire(source,plan,pinned_source_binding_sha256=source.binding_sha256,approved_publisher_host='example.invalid',fixture_bytes=held)
        custody=CustodyContext(final,source.family,source.edition,source.aliases,tuple({receipt.raw_sha256}-{receipt.normalized_sha256}))
        def launch(project,claim,generation):
            remote=evaluator.bind_worker(claim)
            try:return assessment_launcher(partial(run_assessment,evaluator=remote,root=ROOT))(project,claim,generation)
            finally:remote.close()
        def app(loader=pub,launch_fn=launch):
            return studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=reg,assessment_launcher=launch_fn,assessment_publication=loader)
        with TestClient(app(),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
            assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
            upload=c.post('/api/upload',files={'file':('invented-training.csv',training,'text/csv')});assert upload.status_code==200,upload.text
            ident=upload.json()['id'];path='/api/projects/'+ident;project=tmp_path/'projects'/ident
            staged=read_artifact_bytes(project.parent/'.drafts'/ident/'input.csv');dig=sha256(staged)
            handle=reg.register(receipt=receipt,custody=custody,draft_id=ident,project_id=ident,upload_sha256=dig,development_sha256=dig,approved_scope_sha256=studio.assessment_scope_sha256(goal,'guided'),model='gpt-6.2-astra',effort='ultra',max_calls=20,max_seconds=120,max_response_bytes=100000,final_capable=True)['handle']
            body=dict(draft=ident,name='Invented HTTP assessment fixture',message=goal,consent=True,assessment_handle=handle)
            got=c.post('/api/projects',json=body);assert got.status_code==200,got.text
            seen=set();history=[];answered=[];deadline=monotonic()+90
            while monotonic()<deadline:
                for req in sorted((project/'dot-assessment-mailbox').glob('*/request.json')):
                    if req in seen:continue
                    request=json.loads(req.read_bytes());response=_script(request,history,multiclass,goal,row_grain);seen.add(req);history.append(request['schema_name'])
                    write_atomic_bytes(req.parent/'response.json',json_bytes({'request_id':request['request_id'],'request_sha256':request['request_sha256'],'raw_response':json.dumps(response,ensure_ascii=False)}))
                view=c.get(path).json();card=view.get('assessment_card')
                if card and card['turn'] not in answered:
                    text='예. 예측 연구만 진행해 주세요. 실제 업무 적용은 별도로 판단합니다.' if card['kind']=='question' else '수락합니다'
                    reply={k:card[k] for k in ('generation','turn','card_sha256')}|{'text':text}
                    assert c.post(path+'/reply',json={**reply,'card_sha256':'0'*64}).status_code==409
                    assert c.post(path+'/reply',json=reply).status_code==200
                    assert c.post(path+'/reply',json=reply).status_code==409;answered.append(card['turn'])
                if view.get('assessment_verified') and view.get('report'):break
                assert view['status'] not in ('failed','cancelled'),view
                sleep(.03)
            assert answered==[1,2];assert history.count('DeclarativeAssessmentSearchTurn')==4
            assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False
            assert view['assessment_prediction_available'];assert view['assessment_result']['rows']==60
            assert view['assessment_result']['passed']
            assert c.get(path+'/files/report').status_code==200
            assert c.get(path+'/files/template').status_code==200
            prediction=c.post(path+'/predict',files={'file':('new-label-free.csv',(b'x\n0\n9\n' if multiclass else b'x\n200\n201\n'),'text/csv')});assert prediction.status_code==200,prediction.text
            prediction_result=prediction.json()
            assert prediction_result["rows"]==2
            assert c.get(path+"/files/"+prediction_result["id"]).status_code==200
            evidence=load_committed_app_evaluation(evaldir,reg,ident);result_bytes=(evaldir/'final.json').read_bytes()
            assert evidence['manifest'].fixture_only and evidence['final']['official_evaluation'] is False
            receipt_prediction=json.loads((pred/ident/(prediction_result['id']+'.json')).read_bytes())['prediction']
            assert receipt_prediction['model_sha256']==evidence['manifest'].model_sha256
            if multiclass:
                assert len(receipt_prediction['class_order'])==10
                assert all(len(row)==10 and sum(row)==pytest.approx(1.0) for row in receipt_prediction['predictions'])
            with final._transaction(False) as db: assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
            assert c.post(path+'/resume',json={}).status_code==409
            assert c.post(path+'/retry',json={}).status_code==409
    fresh=AssessmentPublication(reg,lambda _:evaldir,pred)
    with TestClient(app(fresh,None),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
        assert c.get(path).json()['assessment_verified'];assert c.get(path+'/files/report').status_code==200
        assert (evaldir/'final.json').read_bytes()==result_bytes
        with final._transaction(False) as db: assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]==1
        proof=evaldir/'final.json';hidden=evaldir/'final.json.fixture-hidden';proof.rename(hidden)
        try:
            bad=c.get(path).json();assert not bad['assessment_verified'] and not bad['report']
            assert c.get(path+'/files/report').status_code==404
            assert c.post(path+'/predict',files={'file':('new.csv',b'x\n200\n','text/csv')}).status_code in (409,422)
        finally:hidden.rename(proof)
        assert (evaldir/'final.json').read_bytes()==result_bytes
