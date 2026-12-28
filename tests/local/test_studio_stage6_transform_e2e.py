"""Opt-in mixed-feature tool: invented HTTP source, real application processes.

Scripted role responses exercise the advertised schemas, never a provider,
performance claim, or one of the 100 real datasets. Only temporary fixture
stores exist. No source body, production record, network, or existing project
is used.
"""
import csv
import io
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness._artifact_io import sha256
from harness.combined_admission_runtime import CombinedAdmissionRuntime
from harness.contracts.common import canonical_sha256
from harness.model_lab.app_evaluator_process import load_committed_app_evaluation
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_combined_plan import CombinedOuterSplitPlan, CombinedPublisherDescriptor
from harness.model_lab.declarative_frozen import read_frozen_manifest
from harness.model_lab.declarative_source_intake import NormalizationPlan, normalize_development_csv
from harness.studio_assessment_publication import AssessmentPublication
from test_assessment_worker import _ontology, _pad, _property
import test_studio_combined_fixture_e2e as fixtures

pytestmark = pytest.mark.local_contract
_VERSION = 'static-feature-transform.v1'
_SEARCH = 'DeclarativeTransformedAssessmentSearchTurn'
_GOAL = '측정 전에 확인 가능한 x와 band로 결과 수치를 예측하고 중앙값과 비교하고 싶어요.'
_HELD_MARKER = 'UNSEEN_FROZEN_HOLDOUT_BAND'
_SPEC = {'version': _VERSION, 'features': {
    'x': {'kind': 'numeric', 'missing_tokens': [''], 'impute': 'median', 'constant': None},
    'band': {'kind': 'one_hot', 'missing_tokens': [''], 'missing': 'bucket', 'unknown': 'all_zero'}}}


def _csv(rows):
    buf = io.StringIO(newline='')
    csv.writer(buf, lineterminator='\n').writerows(rows)
    return buf.getvalue().encode()


def _mixed_card(base_card_fn, group=False):
    base, outer = base_card_fn(group)
    assert not group
    doc = base.descriptor.model_dump(mode='json')
    doc['columns'].insert(2, {'name':'band', 'data_type':'categorical','role':'input','unit':None})
    descriptor = CombinedPublisherDescriptor.model_validate(doc)
    columns = tuple(col.name for col in descriptor.columns)
    norm = NormalizationPlan('csv_headerless', columns, 240)
    source = replace(base.source, descriptor_sha256=descriptor.descriptor_sha256,
                     normalization_sha256=norm.digest)
    planning = replace(base.planning, accepted_goal_sha256=canonical_sha256(_GOAL),
                       approved_scope_sha256=studio.assessment_scope_sha256(_GOAL, 'guided'),
                       source_binding_sha256=source.binding_sha256,descriptor_sha256=descriptor.descriptor_sha256,
                       feature_transform_version=_VERSION)
    samples = []
    lexical = ['NA', '001', '1', 'MID', '']
    for i in range(240):
        x = '' if i % 13 == 0 else str(i)
        band = lexical[i % len(lexical)]
        samples.append([str(fixtures._UNIQUE_ID+i), x, band, 2 * (120 if not x else i) + 7*(i%5)])
    # Put a marker into just one *invented* Final observation to prove that
    # unknown handling uses frozen training categories, not new fitting. Only
    # this test constructs or inspects the invented source.
    plan = CombinedOuterSplitPlan.model_validate(outer['plan'])
    raw = normalize_development_csv(_csv(samples), norm)
    part = derive_combined_static_partitions(raw, plan, expected_source_sha256=sha256(raw),
        expected_plan_sha256=plan.plan_sha256, source_binding_sha256=source.binding_sha256,
        role_evidence_sha256='a'*64)
    held_id = next(csv.DictReader(io.StringIO(part.holdout_csv.decode())))['row_id']
    next(row for row in samples if row[0] == held_id)[2] = _HELD_MARKER
    return replace(base,descriptor=descriptor,normalization=norm,source=source,planning=planning,
                   accepted_goal=_GOAL,fixture_bytes=_csv(samples)), outer


def _script(previous, request, history, group=False, group_mismatch=False):
    # All role requests come from the actual application subprocess.
    assert _HELD_MARKER not in request['agent_message']
    name = request['schema_name']
    count = history.count(name)
    schema = json.loads(request['schema_json'])
    if name == _SEARCH:
        measured = [
            ('submit_candidate', {'estimator_id':'linear_regularized','objective':'mse',
                                  'feature_cols':['x','band'],'params':{'alpha':1},'preprocessing':_SPEC}),
            ('screen_candidate', {'estimator_id':'hist_gbdt','objective':'mse',
                                  'feature_cols':['x','band'],'params':{'max_iter':20,'max_depth':3},'preprocessing':_SPEC}),
            ('measure_baseline', {'rule_id':'constant_median'}),
            ('finish_search_for_assessment', None)]
        assert count < len(measured), 'Extra transformed Search turn'
        action, experiment = measured[count]
        result = {'action':action, 'experiment':json.dumps(experiment) if experiment else None,
                  'reason':None if experiment else 'Evaluate the measured fixture candidates.',
                  'recommended_bundle_id':None,'missing_signals':None}
    elif name == 'OntologyProposal':
        result = _ontology()
        result['payload']['entities'][0]['properties'].append({
            **_property('band',availability='static'),'data_type':'categorical'})
    else:
        if name == 'DeclarativeFreezeChoice':
            packet = json.loads(request['messages'][1][1])
            assert len(packet['models'])==2
            assert all(m['experiment']['preprocessing']==_SPEC for m in packet['models'])
            assert 'vocabulary' not in json.dumps(packet['models'])
        result=previous(request,history,group,group_mismatch)
        if name=='ConsultationStep' and count==1:
            terms=result['payload']['decision_terms']
            terms['original_option']=_GOAL
            terms['signal_columns'].append({**terms['signal_columns'][0], 'column':'band'})
            result['payload']['proposed_direction']='사전 입력 x와 band로 결과 수치를 예측하고 중앙값과 비교합니다.'
    result=_pad(result,schema)
    errors=list(Draft202012Validator(schema).iter_errors(result))
    assert not errors, [(str(e.json_path), e.message) for e in errors]
    return result


def test_static_transform_mixed_fixture_full_studio_and_keyless_restart(tmp_path, monkeypatch):
    pytest.importorskip('cryptography')
    original_card = fixtures._invented_card
    original_script = fixtures._worker_script
    monkeypatch.setattr(fixtures,'GOAL',_GOAL)
    # Replace only canned *fixture* inputs/responses, never production paths.
    monkeypatch.setattr(fixtures,'_invented_card',lambda group=False:_mixed_card(original_card,group))
    monkeypatch.setattr(fixtures,'_worker_script',lambda *args: _script(original_script,*args))
    app,runtime,registry,intake,conf,final,card,outer,runtime_root,prediction_root=fixtures._host(tmp_path)
    with TestClient(app,base_url=fixtures.ORIGIN,headers={'X-Studio':'1'}) as c:
        aid,start,body=fixtures._start(c,card)
        state,roles=fixtures._prebody(c,aid,runtime_root,card,[outer])
        assert state['status']=='started' and len(roles)==1,state
        pid=state['project_id']; path='/api/projects/'+pid; project=tmp_path/'projects'/pid
        assert _HELD_MARKER.encode() not in (project/'input.csv').read_bytes()
        view,history,replies=fixtures._worker(c,path,project,held_ids=(_HELD_MARKER,))
        assert view.get('assessment_verified') and view.get('report'),(view,history,replies)
        assert view['fixture_only'] and not view['official_evaluation']
        assert view['assessment_result']['passed'] and view['assessment_prediction_available']
        assert history.count(_SEARCH)==4 and 'DeclarativeAssessmentSearchTurn' not in history
        assert 'DeclarativeFreezeChoice' in history and 'DeclarativeFinalChoice' in history
        assert replies==[1,2]
        evaldir=runtime.publication_directory(pid)
        loaded=load_committed_app_evaluation(evaldir,registry,pid)
        manifest=loaded['manifest']
        info=read_frozen_manifest(loaded['model_bytes'],manifest.model_sha256,manifest.binding)
        assert info['schema_version']=='trusted-transformed-numeric-model.v2'
        assert info['transform_version']==_VERSION and 'transform_state' not in info
        model=json.loads(loaded['model_bytes'])
        vocab=model['transform_state']['columns'][1]['vocabulary']
        assert vocab==[{'tag':'value','value':v} for v in ['001','1','MID','NA']]+[{'tag':'missing'}]
        assert _HELD_MARKER.encode() not in loaded['model_bytes']
        assert c.get(path+'/files/template').content==b'x,band\n'
        report=c.get(path+'/files/report'); assert report.status_code==200
        assert '입력 열 · band' in report.text and '입력 열 · x' in report.text and '범주' in report.text
        assert _HELD_MARKER not in report.text and 'vocabulary' not in report.text
        raw=b'x,band\n,NA\n5,001\n5,1\n5,NEW-FOR-PREDICTION\n'
        result=c.post(path+'/predict',files={'file':('invented.csv',raw,'text/csv')})
        assert result.status_code==200 and result.json()['rows']==4,result.text
        rid=result.json()['id']
        series=c.get(path+'/files/'+rid).content
        values=list(csv.DictReader(io.StringIO(series.decode('utf-8-sig'))))
        assert len(values)==4 and values[1]['numeric_value']!=values[2]['numeric_value']
        pred=json.loads((prediction_root/pid/(rid+'.json')).read_bytes())
        assert pred['prediction']['model_sha256']==manifest.model_sha256
        assert fixtures._rows(conf)==fixtures._rows(final)==fixtures._rows(intake,'intakes')==1
        assert c.post(path+'/retry',json={}).status_code==409 and c.post(path+'/resume',json={}).status_code==409
        assert c.post(start,json=body).status_code==409
        final_bytes=(evaldir/'final.json').read_bytes()
    reopened=CombinedAdmissionRuntime(runtime_root,registry,sources=(card,),root=fixtures.ROOT)
    pub=AssessmentPublication(registry,reopened.publication_directory,prediction_root)
    restart=studio.create_app(tmp_path/'projects', fixtures.ORIGIN,'launch-code',root=fixtures.ROOT,
        assessment_registry=registry,combined_admission=reopened,assessment_publication=pub)
    # No held source on this test restart. Report and prediction must remain
    # backed by the original result; never refit a model, transform or scorer.
    (evaldir/'source.sealed').rename(evaldir/'fixture-offline.bin')
    with TestClient(restart,base_url=fixtures.ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch-code'}).is_success
        assert c.get(path).json()['assessment_verified']
        assert c.get(path+'/files/report').status_code==200
        assert c.get(path+'/files/'+rid).content==series
        got=c.post(path+'/predict',files={'file':('same.csv',raw,'text/csv')})
        assert got.status_code==200 and c.get(path+'/files/'+got.json()['id']).content==series
        assert (evaldir/'final.json').read_bytes()==final_bytes
        assert fixtures._rows(conf)==fixtures._rows(final)==1
