"""Stage 9 real local fitting on invented rows; no provider, real source or official evaluation."""
import json
from dataclasses import replace
import sys

import pytest

from harness._artifact_io import json_bytes
from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
from harness.bundle_fixture_authority import BundleFixtureHostSession, BundleFixtureHostPins
from harness.bundle_fixture_worker import run_bundle_fixture_search, BundleFixtureSearchError
from harness.model_lab.app_bundle_fixture_process import SyntheticBundleFixtureSession
from harness.model_lab.declarative_bundle_custody import prepare_bundle_custody
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.model_lab.declarative_feature_transform import TRANSFORM_VERSION
from harness.model_lab.design_package import (build_design_package, build_execution_contract,
                                               execution_contract_to_referee_recipe)
from harness.service_ontology.catalog import ServiceOntology
from harness.contracts.common import canonical_sha256
from harness.source_intake_reservation import SourceIntakeLedger
from test_stage8_synthetic_composition import (FACT, archive, bound_case, csv_bytes, members, read_rows)

pytestmark = [pytest.mark.local_contract, pytest.mark.skipif(sys.platform!='linux', reason='hardened fixture child')]


def compile_case(authority, release, binding, *, shifted=None):
    """Only fixture metadata + verified host pins, no DEV EDA or row access."""
    columns=binding.derived_descriptor.columns
    features=['site_height','measured']
    table=dict(table_id='input',source_url='urn:invented',asset='derived.csv',table='input',status='profiled',
               grain='observation',rows=release.development_rows,sha256=authority.development_sha256,
               columns=[dict(name=c.name,data_type=c.data_type,meaning='Invented field.') for c in columns])
    props=[dict(name=c.name,data_type=c.data_type,meaning='Invented field.',role=c.role if c.role!='group' else 'metadata',
                sources=[dict(table_id='input',column=c.name)],availability='after_outcome' if c.role=='outcome' else 'static') for c in columns]
    ontology=ServiceOntology.model_validate(dict(service_id='fixture',service_name='Invented',scope='Invented observation.',
        inventory=[table],entities=[dict(entity_id='observations',description='A test fixture',grain='one observation',
                                         status='materialized',key=['obs_id'],properties=props)]))
    terms=dict(original_option='Observation prediction',keep_original=True,action='Predict an observation',
        decision_time=binding.outer_plan.decision_time,comparison='Compare estimates.',
        grain_columns=[dict(table_id='input',column='obs_id')],row_grain_table=None,
        signal_columns=[dict(table_id='input',column=x) for x in features],outcome_columns=[dict(table_id='input',column='result')],
        accepted_external_tables=[],rejected_external_tables=[],prediction_kind='quantity',prediction_horizon=binding.outer_plan.prediction_horizon)
    if shifted is not None:
        terms[shifted]='An entirely different time or horizon.'
    package=build_design_package(ontology=ontology,design_agreement=dict(recommended_track='predictive_modeling',
        decision_grain='one observation',decision_time=terms['decision_time'],accepted_terms=[],decision_terms=terms))
    contract=build_execution_contract(package,dict(task='regression',target_col='result',target_source={'table_id':'input','column':'result'},
        feature_cols=features,row_id_col='obs_id',group_col='site',split_mode='group_kfold',n_splits=3,confirmation_fraction=.2,
        screen_fold_ids=['fold-1'],holdout_sha256=release.holdout_sha256,objective_spec={'metric_id':'mae'},seed=817))
    return dict(package=package,contract=contract,recipe_document=execution_contract_to_referee_recipe(contract))


def host_flow(root, *, member_bytes=None, shifted=None):
    root.mkdir(mode=0o700)
    ledger=SourceIntakeLedger.initialize(root/'invented-intake')
    template=bound_case()
    old=template.binding
    planning=BundleFixturePlanningSession(scope=old.scope,expected_planning_sha256=old.scope.planning_sha256,
        source=template.source,descriptor=old.descriptor,accepted_goal=old.accepted_goal,research_mode=old.research_mode)
    pins=BundleFixtureHostPins('a'*32,'b'*32,old.scope.planning_sha256,ledger.store_id,'c'*32,'d'*32)
    host=BundleFixtureHostSession(pins=pins,expected_pins_sha256=pins.pins_sha256,planning_session=planning)
    def plan_reply(wire,**kwargs):
        req=json.loads(wire)
        recorded=old.join_wire if req['schema_name']=='BundleAdmissionProposal' else old.outer_wire
        return json_bytes(dict(request_id=req['request_id'],request_sha256=req['request_sha256'],
                               raw_response=json.loads(recorded.response_json)['raw_response']))
    binding=planning.run(plan_reply)
    lock=prepare_bundle_custody(source=template.source,binding=binding,expected_binding_sha256=binding.binding_sha256,
                                 member_aliases=dict(template.member_aliases))
    path=root/'private';path.mkdir(mode=0o700)
    z=path/'source.fixture.zip';z.write_bytes(archive((member_bytes or members()).items()));z.chmod(0o600)
    permit=host.prepare_intake(custody=lock, expected_binding_sha256=binding.binding_sha256,
                               expected_custody_sha256=lock.custody_sha256)
    evaluator=SyntheticBundleFixtureSession(intake_permit=permit,custody=lock,expected_custody_sha256=lock.custody_sha256,
        intake_ledger=ledger,pinned_store_id=ledger.store_id,private_fixture_dir=path,deadline_monotonic=planning.deadline_monotonic)
    release=evaluator.acquire()
    authority=host.issue(evaluator_session=evaluator, release=release,expected_binding_sha256=binding.binding_sha256,
                          expected_custody_sha256=lock.custody_sha256)
    return dict(host_session=host,planning_session=planning,evaluator_session=evaluator,authority=authority,release=release,
                **compile_case(authority,release,binding,shifted=shifted))


def turn(cols=('site_height','measured'), *, objective='mse', estimator='linear_regularized'):
    return dict(action='submit_candidate',experiment=json.dumps(dict(estimator_id=estimator,objective=objective,
        params={'alpha':1.0} if estimator=='linear_regularized' else {'max_iter':5},feature_cols=list(cols),preprocessing={'version':TRANSFORM_VERSION,
        'features':{c:{'kind':'numeric','impute':'reject','missing_tokens':[],'constant':None} for c in cols}})),
        reason=None,missing_signals=None,recommended_bundle_id=None)


def run(flow, choice, seen=None, override=None):
    def exchange(wire, *, timeout, max_response_bytes, cancelled):
        assert timeout>0 and not cancelled()
        if seen is not None: seen.append(wire)
        req=json.loads(wire)
        return json_bytes(dict(request_id=req['request_id'],request_sha256=req['request_sha256'],
                               raw_response=json.dumps(choice)) | (override or {}))
    return run_bundle_fixture_search(**flow,exchange=exchange)


def test_live_child_to_bound_explicit_model_search_only(tmp_path):
    flow=host_flow(tmp_path/'original')
    seen=[]; result=run(flow,turn(),seen)
    summary=result.public_summary()
    assert result.status=='fixture_search_measured' and summary['estimator_id']=='linear_regularized'
    assert summary['fold_count']==3 and 0<summary['search_rows']<flow['release'].development_rows
    assert summary['metric_id']=='mae' and summary['mean_score']>=0
    assert summary['fixture_only'] and not summary['official_evaluation'] and not summary['saved_model']
    assert not summary['provider_verified'] and summary['usage_accounting']=='unknown'
    assert flow['planning_session'].calls_consumed==3
    assert len(seen)==1
    req=json.loads(seen[0]); assert req['schema_name']=='BundleFixtureSearchTurn'
    assert req['context']['feature_columns']==[{'name':'site_height','data_type':'number'},{'name':'measured','data_type':'number'}]
    for hidden in (b'LOOKUP_ONLY_MARKER',b'OBS_CANARY_',b'reference/catalog.csv',b'site_code',
                   flow['authority'].holdout_sha256.encode(),flow['authority'].receipt_sha256.encode(),b'zone_'):
        assert hidden not in seen[0]+json_bytes(summary)
    with pytest.raises(ValueError,match='worker_spent'):run(flow,turn())
    # Independent fixture QA oracle: poison every Confirmation measurement and target. The stock
    # Search score must stay exactly unchanged; changed rows must not influence fit, typing or EDA.
    doc=flow['recipe_document']; auth=flow['authority']
    partitions=materialize_static_dev_partitions(flow['release'].development_csv,json_bytes(doc),
        expected_development_sha256=auth.development_sha256,expected_recipe_sha256=canonical_sha256(doc),
        feature_transform_version=TRANSFORM_VERSION)
    confirm_ids={row[0] for row in read_rows(partitions.confirmation_csv)[1:]}
    ms=members(); rows=read_rows(ms[FACT]);count=0
    for row in rows[1:]:
        if row[0] in confirm_ids:
            row[2:4]=['CONFIRMATION_FEATURE_CANARY','CONFIRMATION_LABEL_CANARY'];count+=1
    assert count>0
    ms[FACT]=csv_bytes(rows)
    assert run(host_flow(tmp_path/'independent-fixture',member_bytes=ms), turn()).public_summary()==summary


@pytest.mark.parametrize('case',['wrong_wire','source_alias','no_transform','defer','different_recipe','copied_release'])
def test_no_fallback_or_repartition(tmp_path,case):
    flow=host_flow(tmp_path/'fixture'); seen=[]; choice=turn();override={}
    if case=='defer':
        response=run(flow,dict(action='needs_enrichment',experiment=None,reason='No model requested.',
            recommended_bundle_id=None,missing_signals=['A different explicit feature.']),seen)
        assert response.status=='fixture_research_deferred' and 'mean_score' not in response.public_summary()
        return
    if case=='source_alias': choice=turn(('elevation',))  # lookup source name, not approved derived alias
    elif case=='no_transform':
        exp=json.loads(choice['experiment']);del exp['preprocessing'];choice['experiment']=json.dumps(exp)
    elif case=='different_recipe': flow['recipe_document']={**flow['recipe_document'],'group_col':'obs_id'}
    elif case=='copied_release': flow['release']=replace(flow['release'])
    else: override={'request_id':'0'*32}
    with pytest.raises(ValueError) as bad: run(flow,choice,seen,override)
    assert 'CANARY' not in str(bad.value) and 'obs_id' not in str(bad.value)
    assert len(seen)==int(case not in ('different_recipe','copied_release'))
    if case!='copied_release':
        with pytest.raises(ValueError,match='worker_spent'):run(flow,turn())


@pytest.mark.parametrize('field',['decision_time','prediction_horizon'])
def test_recompiled_plan_with_changed_timing_never_reaches_role(tmp_path, field):
    flow=host_flow(tmp_path/'fixture',shifted=field)
    seen=[]
    with pytest.raises(BundleFixtureSearchError, match='^bundle_search_changed_observation_scope$'):
        run(flow,turn(),seen)
    assert seen==[] and flow['planning_session'].calls_consumed==2

@pytest.mark.parametrize('estimator', ['linear_regularized', 'hist_gbdt'])
def test_explicit_bundle_mae_role_and_objective_specific_limits(tmp_path, estimator):
    from jsonschema import validate, ValidationError
    flow = host_flow(tmp_path/'invented')
    choice = turn(objective='mae', estimator=estimator)
    seen = []
    result = run(flow, choice, seen).public_summary()
    req = json.loads(seen[0])
    inner = req['schema']['properties']['experiment']['contentSchema']
    exp = json.loads(choice['experiment'])
    validate(exp, inner)
    assert req['context']['parameter_limits_by_estimator_and_objective']['linear_regularized']['mae'].keys() == {'alpha'}
    assert result['training_objective'] == 'mae' and result['metric_id'] == 'mae'
    assert result['estimator_id'] == estimator and result['official_evaluation'] is False
    if estimator == 'linear_regularized':
        with pytest.raises(ValidationError):
            validate(exp | {'params': {'tol': .001}}, inner)
