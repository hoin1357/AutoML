"""Isolated ASGI/child/Search integration, no external providers, files or datasets."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import math
import re
import sys
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from harness._artifact_io import json_bytes
from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
from harness.bundle_fixture_authority import BundleFixtureHostPins
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_bundle_bridge import BundlePlanningScope
from harness.model_lab.declarative_bundle_custody import bundle_normalization_sha256
from harness.model_lab.declarative_bundle_plan import BundlePublisherDescriptor
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from harness.studio import assessment_scope_sha256
from harness.studio_bundle_fixture import BundleFixtureInnerDesign, PATH, create_synthetic_bundle_fixture_app
from test_declarative_combined_plan import propose
from test_stage8_synthetic_composition import (FACT, LOOKUP, GOAL, MODEL, EFFORT, archive, documents, members,
                                              state_from_disk)

pytestmark = pytest.mark.local_contract
_linux_child = pytest.mark.skipif(sys.platform != 'linux', reason='Requires the hardened Linux evaluator child')
_PRIVATE = 'PRIVATE_ROLE_DIAGNOSTIC_DO_NOT_PUBLISH'
_INPUTS = ['site_height','measured']


def _design():
    cs = [('obs_id','text','key'),('site','text','metadata'),('measured','number','input'),
          ('result','number','outcome'),('site_height','number','input')]
    table = dict(table_id='input',source_url='urn:invented',asset='derived.csv',table='input',
                 grain='observation',status='documented',columns=[dict(name=c,data_type=t,meaning='Fixture field.')
                                                                  for c,t,_ in cs])
    properties = [dict(name=c,data_type=t,meaning='Fixture field.',role=r,
                    availability='after_outcome' if r=='outcome' else 'static',sources=[dict(table_id='input',column=c)])
                  for c,t,r in cs]
    ontology = dict(service_id='fixture-bundle',service_name='Fixture bundle',scope='Invented observations.',
                    inventory=[table],entities=[dict(entity_id='observations',description='Invented observations',
                    grain='one observation',status='materialized',key=['obs_id'],properties=properties)])
    terms = dict(original_option='Observation prediction',keep_original=True,action='Predict an observation',
              decision_time='Before result.',comparison='Compare a static baseline.',
              grain_columns=[dict(table_id='input',column='obs_id')],row_grain_table=None,
              signal_columns=[dict(table_id='input',column=x) for x in _INPUTS],
              outcome_columns=[dict(table_id='input',column='result')],accepted_external_tables=[],
              rejected_external_tables=[],prediction_kind='quantity',prediction_horizon='Same observation.')
    agreement = dict(recommended_track='predictive_modeling',decision_grain='one observation',
                     decision_time=terms['decision_time'],accepted_terms=[],decision_terms=terms)
    settings = dict(task='regression',target_col='result',target_source=dict(table_id='input',column='result'),
                    feature_cols=_INPUTS,row_id_col='obs_id',group_col='site',split_mode='group_kfold',n_splits=3,
                    confirmation_fraction=.2,screen_fold_ids=['fold-1'],objective_spec=dict(metric_id='mae'),seed=817)
    return BundleFixtureInnerDesign(*(json_bytes(x) for x in (ontology,agreement,settings)))


def _search_turn():
    experiment = {'estimator_id':'linear_regularized','objective':'mse','feature_cols':_INPUTS,'params':{'alpha':1},
                  'preprocessing':{'version':'static-feature-transform.v1','features':{
                      c:{'kind':'numeric','missing_tokens':[],'impute':'reject','constant':None} for c in _INPUTS}}}
    return {'action':'submit_candidate','experiment':json.dumps(experiment),'reason':None,
            'recommended_bundle_id':None,'missing_signals':None}


def fixture_app(tmp_path, *, mode='measured', existing_ledger=None, existing_private=None, on_request=None):
    desc, plan = documents()
    descriptor = BundlePublisherDescriptor.model_validate(desc)
    aliases = {FACT:('synthetic:invented-observations',),LOOKUP:('synthetic:invented-reference',)}
    source = ApprovedSource('synthetic:fixture-app','synthetic:edition',tuple(x[0] for x in aliases.values()),
                            'https://example.invalid/synthetic.zip',descriptor.descriptor_sha256,bundle_normalization_sha256())
    scope = BundlePlanningScope(source.binding_sha256,descriptor.descriptor_sha256,canonical_sha256(GOAL),
                                assessment_scope_sha256(GOAL,'team'),MODEL,EFFORT,12,90,16384)
    planner = BundleFixturePlanningSession(scope=scope,expected_planning_sha256=scope.planning_sha256,
                source=source,descriptor=descriptor,accepted_goal=GOAL,research_mode='team')
    private = existing_private or (tmp_path/'private-fixture')
    if existing_private is None:
        private.mkdir(mode=0o700)
        if mode not in {'no-body','source-missing'}:
            (private/'source.fixture.zip').write_bytes(archive(members().items()))
            (private/'source.fixture.zip').chmod(0o600)
    ledger = existing_ledger if existing_ledger is not None else SourceIntakeLedger.initialize(tmp_path/'intake.db')
    pins = BundleFixtureHostPins(uuid4().hex,uuid4().hex,scope.planning_sha256,ledger.store_id,uuid4().hex,uuid4().hex)
    seen = []

    def exchange(request_json, **limits):
        req = json.loads(request_json)
        seen.append(req)
        if on_request is not None:
            on_request()
        schema = req['schema_name']
        if mode in {'defer','no-body'}:
            reply = {'action':'defer','plan':None,'reason':_PRIVATE}
        elif schema == 'BundleAdmissionProposal':
            reply = dict(action='propose',plan=plan,reason='Join the reviewed static table.')
        elif schema == 'CombinedSourceAdmissionProposal':
            reply = propose(target_col='result',grain_columns=['obs_id'],row_grain_table=None,
                            strategy='group_hash',group_cols=['site'],seed=817,
                            decision_time='Before result.',prediction_horizon='Same observation.')
        else:
            assert schema == 'BundleFixtureSearchTurn'
            if mode=='invalid-worker':
                raise RuntimeError(_PRIVATE)
            reply = _search_turn()
        return json_bytes(dict(request_id=req['request_id'],request_sha256=req['request_sha256'],raw_response=json.dumps(reply)))

    app = create_synthetic_bundle_fixture_app(planning_session=planner,pins=pins,expected_pins_sha256=pins.pins_sha256,
              planning_exchange=exchange,search_exchange=exchange,inner_design=_design(),intake_ledger=ledger,
              private_fixture_dir=private,member_aliases=aliases)
    return app, seen, ledger, planner, private, source


def _redacted(response, tmp_path):
    assert response.headers['cache-control']=='no-store'
    text = response.text
    for leak in [str(tmp_path),FACT,LOOKUP,'obs_id','site_height','OBS_CANARY_','LOOKUP_ONLY_MARKER',_PRIVATE]:
        assert leak not in text
    assert re.search(r'[0-9a-f]{32}',text) is None
    result = response.json()
    assert result['mode']=='synthetic_bundle_search_only' and result['synthetic_only'] is True
    assert result['official_evaluation'] is result['provider_verified'] is False
    assert result['usage_accounting']=='unknown' and result['counts_toward_100'] is False
    return result


@_linux_child
def test_app_runs_three_scoped_fixture_turns_and_an_actual_search_without_final_authority(tmp_path):
    app,seen,ledger,planner,private,source = fixture_app(tmp_path)
    assert {route.path for route in app.routes}=={PATH}
    with TestClient(app) as client:
        assert _redacted(client.get(PATH),tmp_path)['status']=='ready'
        assert client.post(PATH,json={'candidate':'injected','source_url':'https://example.org'}).status_code==400
        assert client.post(PATH+'?mode=official').status_code==400
        assert client.post(PATH,headers={'Origin':'https://other.invalid'}).status_code==400
        assert not seen
        response = client.post(PATH)
        out = _redacted(response,tmp_path)
        assert response.status_code==200 and out['status']=='search_measured', out
        assert out['stage']=='search' and out['metric_id']=='mae' and math.isfinite(out['mean_score'])
        assert out['search_rows']==72 and out['fold_count']==3
        assert client.get(PATH).json()==out
        assert client.post(PATH).status_code==409
        assert client.post(PATH+'/final').status_code==404
    assert [r['schema_name'] for r in seen]==['BundleAdmissionProposal','CombinedSourceAdmissionProposal',
                                             'BundleFixtureSearchTurn']
    assert planner.calls_consumed==3 and [r['request_id'] for r in seen] == list(dict.fromkeys(r['request_id'] for r in seen))
    assert not any(text in json.dumps(seen) for text in ('OBS_CANARY_','LOOKUP_ONLY_MARKER',ledger.store_id,str(private)))
    assert 'reference_note' not in json.dumps(seen[-1])
    # A fresh HTTP app may look ready; the already consumed source lock must not be reset.
    app2,seen2,*_ = fixture_app(tmp_path,existing_private=private,existing_ledger=ledger)
    with TestClient(app2) as c:
        second=c.post(PATH)
        assert second.status_code==409 and _redacted(second,tmp_path)['status']=='blocked'
    assert len(seen2)==2


def test_plan_defer_is_observable_without_a_body_or_an_intake_attempt(tmp_path):
    app,seen,ledger,planner,private,source = fixture_app(tmp_path,mode='no-body')
    with TestClient(app) as client:
        response = client.post(PATH)
        assert response.status_code==200 and _redacted(response,tmp_path)['status']=='deferred'
        assert client.post(PATH).status_code==409
    assert len(seen)==planner.calls_consumed==1
    assert not list(private.iterdir()) and ledger.state(source).status=='unattempted'


@_linux_child
def test_search_transport_failure_never_returns_driver_message_or_a_final_score(tmp_path):
    app,seen,ledger,planner,private,source = fixture_app(tmp_path,mode='invalid-worker')
    with TestClient(app) as client:
        response = client.post(PATH)
        out = _redacted(response,tmp_path)
        assert response.status_code==409 and out['stage']=='search' and out['status']=='blocked'
        assert 'mean_score' not in out and client.get(PATH).json()==out and client.post(PATH).status_code==409
    assert len(seen)==planner.calls_consumed==3


def test_concurrent_read_and_second_start_do_not_dispatch_or_open_twice(tmp_path):
    entered, finish = Event(), Event()
    def hold():
        entered.set()
        assert finish.wait(5)
    app,seen,ledger,planner,_,source = fixture_app(tmp_path,mode='no-body',on_request=hold)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post,PATH)
        try:
            assert entered.wait(5)
            during = _redacted(client.get(PATH),tmp_path)
            assert (during['stage'],during['status'])==('planning','running')
            assert client.post(PATH).status_code==409
        finally:
            finish.set()
        assert first.result(timeout=5).json()['status']=='deferred'
    assert len(seen)==planner.calls_consumed==1 and ledger.state(source).status=='unattempted'


@_linux_child
def test_missing_synthetic_file_after_reservation_closes_intake_without_worker(tmp_path):
    app,seen,ledger,_,_,source = fixture_app(tmp_path,mode='source-missing')
    with TestClient(app) as client:
        response=client.post(PATH)
        out=_redacted(response,tmp_path)
        assert response.status_code==409 and out['stage']=='source_intake' and out['status']=='blocked'
        assert 'mean_score' not in out
    assert len(seen)==2 and state_from_disk(ledger,source)=='closed_without_receipt'


@pytest.mark.parametrize('metric',['balanced_accuracy','macro_f1'])
def test_public_projection_includes_stock_multiclass_metrics_without_unreviewed_fields(metric):
    from harness.studio_bundle_fixture import _measurement
    summary = dict(status='fixture_search_measured',fixture_only=True,official_evaluation=False,
                   provider_verified=False,usage_accounting='unknown',saved_model=False,search_rows=72,
                   fold_count=3,mean_score=.4,metric_id=metric,training_objective='logloss',estimator_id='hist_gbdt',unreviewed='not public')
    assert _measurement(summary)==dict(status='search_measured',stage='search',search_rows=72,
                                      fold_count=3,mean_score=.4,metric_id=metric,training_objective='logloss')
    for override in [dict(training_objective='mae'),dict(metric_id=_PRIVATE),dict(metric_id=['macro_f1']),dict(official_evaluation=True),
                     dict(mean_score=float('nan'))]:
        with pytest.raises(ValueError):
            _measurement(summary | override)


@pytest.mark.skipif(sys.platform == 'linux', reason='Exercises the native unsupported-platform boundary')
def test_nonlinux_stops_before_intake_and_measures_nothing(tmp_path):
    app,seen,ledger,_,_,source = fixture_app(tmp_path)
    with TestClient(app) as client:
        response = client.post(PATH)
        out = _redacted(response,tmp_path)
        assert response.status_code==409 and out['status']=='blocked' and out['stage']=='source_intake'
        assert 'mean_score' not in out
    assert len(seen)==2 and ledger.state(source).status=='unattempted'
