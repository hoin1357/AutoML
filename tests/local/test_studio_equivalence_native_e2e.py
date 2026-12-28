"""Ordinary authenticated Studio, invented rows/role replies, fresh temp stores only.

No real data, real model provider, official completion or external custodian.
The test-generator oracle computes held partitions/expected scores without asking
the app to score twice. The restart has NO source card and NO role responder.
"""
from dataclasses import replace
import json
from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.broker.dot_equivalence_transport import EquivalencePlanningScope
from harness.equivalence_admission_runtime import EquivalenceApprovedSource, EquivalenceAdmissionRuntime
from harness.evaluator_reservation import CustodyLedger
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.source_intake_reservation import SourceIntakeLedger
from test_studio_equivalence_fixture_e2e import _catalog, _design, GOAL, HEADER
from test_studio_equivalence_lifecycle_fixture_e2e import _invented
from test_studio_combined_fixture_e2e import ORIGIN,ROOT,_rows

pytestmark=pytest.mark.local_contract


def _host(tmp_path, objective="mse"):
    private=tmp_path/'host'; private.mkdir(mode=0o700)
    arena=private/'eq';arena.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'intake.sqlite')
    conf=CustodyLedger.initialize(private/'conf.sqlite')
    final=CustodyLedger.initialize(private/'final.sqlite')
    registry=AssessmentHostRegistry.initialize(private/'reg.sqlite',intake_ledger=intake,confirmation_ledger=conf,final_ledger=final)
    pub,source,desc=_catalog()
    norm=NormalizationPlan('csv_header',tuple(HEADER),160)
    source=replace(source,normalization_sha256=norm.digest)
    desc=desc.model_copy(update={'source_binding_sha256':source.binding_sha256})
    raw,oracle=_invented(source.binding_sha256,0,objective=objective)
    plan=EquivalencePlanningScope(source.binding_sha256,desc.descriptor_sha256,canonical_sha256(GOAL),
        studio.assessment_scope_sha256(GOAL,'team'),'gpt-6.2-astra','ultra',12,130,16384)
    card=EquivalenceApprovedSource('Invented tuple comparison',source,norm,pub,desc,plan,plan.planning_sha256,
                GOAL,'team','fixture.invalid',raw)
    runtime=EquivalenceAdmissionRuntime(arena,registry,sources=(card,),initialize=True)
    def app(rt):
        return studio.create_app(tmp_path/'projects',ORIGIN,'launch',root=ROOT,
                                assessment_registry=registry,equivalence_admission=rt)
    return app,runtime,registry,card,oracle


def _answer(request,card,objective="mse"):
    phase=request['native_phase']
    ctx=json.loads(request['messages'][1][1])
    if phase=='outer':
        body=dict(schema_version='equivalence-plan.v1',descriptor_sha256=card.descriptor.descriptor_sha256,
            task='regression',target_col='result',tuple_cols=HEADER[:2],fraction_numerator=1,
            fraction_denominator=4,seed=31,conflict_policy='retain_all_rows')
    elif phase=='inner':
        body=dict(schema_version='equivalence-inner-plan.v1',outer_plan_sha256=ctx['outer_plan_sha256'],
            confirmation_numerator=1,confirmation_denominator=4,confirmation_seed=37,n_splits=3,search_seed=57)
    elif phase in ('consultation','ontology'):
        return dict(action='confirm',scope=ctx['locked_scope'],reason='Confirm this invented documentary scope.')
    elif phase=='search':
        choice=_design()
        if objective=='mae':
            choice['experiment'].update(objective='mae',params={'alpha':0})
        return {**choice,'confirmation_policy':dict(direction='minimize',pass_rule='gain_at_least',minimum_gain=0)}
    else:
        assert phase in ('freeze','prefinal')
        return dict(action='freeze' if phase=='freeze' else 'evaluate_final',candidate_id=ctx['candidate_id'])
    return dict(action='propose',plan=body,reason='Explicit invented fixture plan.')


def _start(c,card):
    assert c.get('/api/equivalence-sources').status_code in (401,403)
    assert c.post('/api/session',headers={'X-Launch':'launch'}).is_success
    res=c.get('/api/equivalence-sources')
    item,=res.json()['sources']
    assert item['fixture_only'] and item['available'] and card.source.locator not in res.text
    assert card.expected_planning_sha256 not in res.text
    route='/api/equivalence-sources/'+item['handle']+'/start'
    body=dict(name=item['name'],message=GOAL,research_mode='team',consent=True)
    assert c.post(route,json={**body,'locator':card.source.locator}).status_code==422
    assert c.post(route,json={**body,'consent':False}).status_code==409
    res=c.post(route,json=body)
    assert res.status_code==200,res.text
    return res.json()['id'],route,body


@pytest.mark.parametrize("objective", ["mse", "mae"])
def test_native_http_invented_transport_score_report_same_model_prediction_restart(tmp_path,objective):
    app,rt,reg,card,oracle=_host(tmp_path,objective)
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card)
        ap='/api/equivalence-admissions/'+ident;p='/api/projects/'+ident
        mailbox=rt.private_root/ident/'mailbox'
        seen=set();phases=[]
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            for f in sorted(mailbox.glob('*/request.json')):
                if f in seen: continue
                req=json.loads(f.read_bytes());answer=_answer(req,card,objective)
                raw=json.dumps(answer)
                seen.add(f);phases.append(req['native_phase'])
                write_atomic_bytes(f.parent/'response.json',json_bytes(dict(request_id=req['request_id'],
                        request_sha256=req['request_sha256'],raw_response=raw)))
            status=c.get(ap).json()
            if status['stage'] in ('completed','reported','deferred','failed','cancelled'): break
            time.sleep(.04)
        assert status['stage']=='completed',(status,phases)
        assert phases==['outer','inner','consultation','ontology','search','freeze','prefinal']
        assert c.post(route,json=body).status_code==409
        view=c.get(p).json()
        assert view['status']=='completed' and view['assessment_verified'] and view['fixture_prediction_available']
        assert not any(view[k] for k in ('official_evaluation','provider_verified','can_predict','counts_toward_100'))
        assert view['assessment_result']['score']==pytest.approx(oracle['final']['candidate_score'])
        assert view['assessment_result']['baseline_score']==pytest.approx(oracle['final']['baseline_score'])
        assert view['assessment_result']['rows']==oracle['final']['row_count']
        assert view['assessment_result']['training_objective']==objective
        report=c.get(p+'/files/report').content
        assert '통계적 독립'.encode() in report and '합성자료'.encode() in report
        assert ('<th>학습 손실</th><td>'+objective+'</td>').encode() in report
        template=c.get(p+'/files/template')
        assert template.text.strip()==','.join(HEADER[:2])
        input_csv=template.content+b'81,4\n82,5\n'
        def pred(client):
            result=client.post(p+'/predict',files={'file':('new.csv',input_csv,'text/csv')})
            assert result.is_success,result.text
            lines=client.get(p+'/files/'+result.json()['id']).text.splitlines()
            assert lines[0]=='prediction'
            return list(map(float,lines[1:]))
        assert pred(c)==pytest.approx(oracle['predictions'])
        assert c.post(p+'/predict',files={'file':('with-label.csv',b'height,width,result\n81,4,1\n','text/csv')}).status_code in (400,409)
        counts=lambda: [_rows(reg._intake,'intakes'),_rows(reg._confirmation),_rows(reg._final)]
        assert counts()==[1,1,1] and len(c.get(p).json()['predictions'])==1
        assert c.post(p+'/retry').status_code==409 and c.post(p+'/resume').status_code==409
    rt2=EquivalenceAdmissionRuntime(rt.private_root,reg)
    with TestClient(app(rt2),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        assert c.post('/api/session',headers={'X-Launch':'launch'}).is_success
        assert c.get('/api/equivalence-sources').json()['sources']==[]
        assert c.get(p+'/files/report').content==report
        assert pred(c)==pytest.approx(oracle['predictions'])
        assert len(c.get(p).json()['predictions'])==2 and counts()==[1,1,1]
        assert len(list(mailbox.glob('*/request.json')))==7
        # A damaged evaluator-owned model fails closed; don't recompute it.
        freeze_request=next(f for f in mailbox.glob('*/request.json') if json.loads(f.read_bytes())['native_phase']=='freeze')
        role_file=freeze_request.with_name('response.json');role_original=role_file.read_bytes()
        role_file.write_bytes(b'{}')
        assert c.get(p+'/files/report').status_code==404 and not c.get(p).json()['assessment_verified']
        assert counts()==[1,1,1]
        assert c.get(p+'/files/template').status_code==404
        assert c.post(p+'/predict',files={'file':('new.csv',input_csv,'text/csv')}).status_code in (400,409)
        role_file.write_bytes(role_original)
        assert c.get(p+'/files/report').content==report
        artifact=rt.private_root/ident/'evaluator'/'artifact.json' 
        assert artifact.is_file()
        artifact.write_bytes(b'{}')
        assert c.get(p+'/files/report').status_code==404
        assert not c.get(p).json()['assessment_verified']
        assert c.post(p+'/predict',files={'file':('new.csv',input_csv,'text/csv')}).status_code in (400,409)
        assert counts()==[1,1,1]


def test_cancelled_planning_spends_metadata_intent_never_touches_source(tmp_path):
    app,rt,reg,card,_=_host(tmp_path)
    with TestClient(app(rt),base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c,card)
        ap='/api/equivalence-admissions/'+ident
        assert c.post(ap+'/cancel').is_success
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            end=c.get(ap).json()
            if end['stage']=='cancelled': break
            time.sleep(.05)
        assert end['stage']=='cancelled',end
        assert c.post(route,json=body).status_code==409
        assert _rows(reg._intake,'intakes')==_rows(reg._confirmation)==_rows(reg._final)==0


def test_no_implicit_operational_card_or_callback_or_journal_replacement(tmp_path):
    app,rt,reg,card,_=_host(tmp_path)
    fake=object()
    with pytest.raises(ValueError):
        studio.create_app(tmp_path/'bad',ORIGIN,'t',root=ROOT,assessment_registry=reg,equivalence_admission=fake)
    with pytest.raises(ValueError):
        studio.create_app(rt.private_root/'projects',ORIGIN,'t',root=ROOT,assessment_registry=reg,equivalence_admission=rt)
    with pytest.raises(ValueError):
        replace(card,fixture_bytes=None)
    # Actual-looking identity is documentary only; never fetched even once.
    src=replace(card.source,family='test:documentary',edition='test:edition',locator='https://example.org/probe.csv')
    desc=card.descriptor.model_copy(update={'source_binding_sha256':src.binding_sha256})
    plan=replace(card.planning,source_binding_sha256=src.binding_sha256,descriptor_sha256=desc.descriptor_sha256)
    closed=replace(card,source=src,descriptor=desc,planning=plan,expected_planning_sha256=plan.planning_sha256,
                   approved_publisher_host='example.org',fixture_bytes=None)
    with pytest.raises(ValueError):
        replace(closed,fixture_bytes=b'forbidden')
    runtime=EquivalenceAdmissionRuntime(rt.private_root,reg,sources=(closed,))
    assert runtime.cards()==[] and not runtime.active()
    assert _rows(reg._intake,'intakes')==_rows(reg._confirmation)==_rows(reg._final)==0
    alt=tmp_path/'untrusted';alt.mkdir(mode=0o700)
    with pytest.raises(ValueError):
        EquivalenceAdmissionRuntime(alt,reg)
