"""Fixture-only archive documentary/role/controller tests; no source access."""
from dataclasses import replace
import json
from threading import Thread
from time import monotonic,sleep

import pytest
from jsonschema import Draft202012Validator
from harness._artifact_io import json_bytes,sha256,write_atomic_bytes
from harness.model_lab.declarative_archive_plan import (
    ArchivePublisherDescriptor,ArchiveChronologyPlan,ArchivePlanRejected,ARCHIVE_CLAIM_SCOPE,
    archive_admission_schema,build_archive_admission_role_context,decode_archive_admission_proposal,
    validate_archive_plan_against_descriptor,
)
from harness.model_lab.declarative_archive_research import (
    ArchiveRelayEvidence,ArchiveResearchRejected,build_archive_scope_packet,verify_archive_scope_evidence,
    run_archive_research,
)
from test_studio_archive_fixture_e2e import _descriptor_doc,_plan_doc,_records,_csv,_GOAL

_AUTH='f'*64
_MODEL='gpt-6.2-astra'
_EFFORT='ultra'


def _descriptor(**updates):return ArchivePublisherDescriptor.model_validate(_descriptor_doc()|updates)
def _plan(**updates):return ArchiveChronologyPlan.model_validate(_plan_doc(**updates))
def _proposal(**changes):return {'action':'propose','plan':_plan_doc(**changes),'reason':'Use reviewed archive chronology.'}


def test_archive_wire_never_claims_publication_clocks_or_forecast():
    desc=_descriptor();plan=_plan()
    context=build_archive_admission_role_context(descriptor=desc,accepted_goal=_GOAL)
    assert (context.role,context.schema_name)==('split_designer','ArchiveAdmissionProposal')
    payload=json.loads(context.messages[1][1])
    assert payload['capabilities']['as_of_or_forecast_supported'] is False
    assert payload['capabilities']['source_access_authorized'] is False
    assert payload['capabilities']['calendar_formats']==['iso-day']
    assert 'target_on_col' not in context.schema_json and 'label_available_on_col' not in context.schema_json
    assert 'feature_available_on' not in context.schema_json and 'evaluation_cutoff' not in context.schema_json
    assert Draft202012Validator(json.loads(context.schema_json)).is_valid(_proposal())
    assert decode_archive_admission_proposal(_proposal(),desc).plan==plan
    for field in ('claim_scope','method','grain_columns','feature_cols','observation_date_col','final_start'):
        bad=_proposal();del bad['plan'][field]
        with pytest.raises(ArchivePlanRejected):decode_archive_admission_proposal(bad,desc)
    for field in ('target_on_col','feature_available_on','publication_clock'):
        bad=_proposal(**{field:'invented'})
        with pytest.raises(ArchivePlanRejected):decode_archive_admission_proposal(bad,desc)
    with pytest.raises(ArchivePlanRejected):decode_archive_admission_proposal(_proposal(claim_scope='forecast'),desc)
    with pytest.raises(ArchivePlanRejected):decode_archive_admission_proposal(_proposal(final_end='2031-04-01'),desc)


def test_outcome_derivative_unknown_and_calendar_dual_role_are_documentary():
    doc=_descriptor_doc()
    doc["documented_feature_semantics"]=[e for e in doc["documented_feature_semantics"] if e["feature_col"]!="hour"]
    desc=ArchivePublisherDescriptor.model_validate(doc)
    for cols in (['derived_y'],['hour'],['marker']):
        with pytest.raises(ArchivePlanRejected,match='archive_undocumented_feature'):
            validate_archive_plan_against_descriptor(_plan(feature_cols=cols),desc)
    evidence={'feature_col':'hour','relationship':'same_period_calendar_component',
        'description':'Hour is a documented numeric recurring calendar component and not outcome-derived.'}
    doc['documented_feature_semantics'].append(evidence)
    reviewed=ArchivePublisherDescriptor.model_validate(doc)
    plan=_plan(feature_cols=['x','hour'])
    assert validate_archive_plan_against_descriptor(plan,reviewed)==plan
    assert Draft202012Validator(archive_admission_schema(reviewed)).is_valid(_proposal(feature_cols=['x','hour']))
    with pytest.raises(ValueError):_plan(feature_cols=['observed_date'])
    unknown=_descriptor(documented_feature_semantics=[])
    with pytest.raises(ArchivePlanRejected):validate_archive_plan_against_descriptor(_plan(),unknown)
    assert Draft202012Validator(archive_admission_schema(unknown)).is_valid({'action':'defer','plan':None,'reason':'No admissible inputs documented.'})


def test_no_grain_or_coverage_or_day_guess():
    desc=_descriptor(documented_grain_keys=[],observation_description=None,
        documented_row_grain={'kind':'unknown','description':None})
    with pytest.raises(ArchivePlanRejected,match='archive_undocumented_grain'):
        validate_archive_plan_against_descriptor(_plan(),desc)
    with pytest.raises(ArchivePlanRejected,match='archive_coverage_unavailable'):
        validate_archive_plan_against_descriptor(_plan(),_descriptor(observation_coverage=None))
    with pytest.raises(ValueError):_plan(clock_format='rfc3339-utc')
    with pytest.raises(ValueError):_plan(final_start='2031-03-20T12:00:00Z')
    folds=_plan_doc()['search_windows'];folds[0]['fold_id']='fold_1'
    with pytest.raises(ValueError):_plan(search_windows=folds)


def _release():
    from harness.model_lab.declarative_archive_source import materialize_archive_partitions
    from harness.model_lab.declarative_archive_numeric import ArchiveSearchRelease
    plan,desc=_plan(),_descriptor();raw=_csv(_records())
    parts=materialize_archive_partitions(raw,plan,desc,expected_source_sha256=sha256(raw),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=desc.descriptor_sha256,role_evidence_sha256='a'*64)
    return plan,desc,ArchiveSearchRelease(parts.receipt,parts.folds,parts.frozen_search_csv,parts.frozen_search_indices)


def _run_fixture(path,answers,*,max_calls=14):
    from harness.broker.dot_archive_research_transport import DotArchiveResearchTransport
    plan,desc,release=_release()
    relay=DotArchiveResearchTransport(path,archive_research_authority_sha256=_AUTH,model=_MODEL,
        reasoning_effort=_EFFORT,max_calls=max_calls,max_seconds=20,max_response_bytes=32768,deadline_monotonic=monotonic()+19)
    output,errors=[],[];requests=[];files=[]
    def run():
        try:output.append(run_archive_research(relay,plan=plan,descriptor=desc,search_release=release,
            accepted_goal=_GOAL,expected_plan_sha256=plan.plan_sha256,expected_receipt_sha256=release.dev_receipt.receipt_sha256,
            expected_research_authority_sha256=_AUTH,max_search_turns=10,fixture_only=True))
        except BaseException as exc:errors.append(exc)
    thread=Thread(target=run,daemon=True);thread.start()
    try:
        until=monotonic()+15
        while thread.is_alive() and monotonic()<until:
            for request_path in path.glob('*/request.json'):
                if request_path in files:continue
                req=json.loads(request_path.read_bytes());payload=json.loads(req['messages'][1][1])
                assert len(files)<len(answers),'Unexpected extra role call.'
                assert payload['claim_scope']==ARCHIVE_CLAIM_SCOPE and payload['as_of_or_forecast_supported'] is False
                for marker in (_AUTH,'INVENTED_ARCHIVE_CELL_','excluded-not-a-number','holdout_sha256','dev_receipt_sha256','membership_sha256'):
                    assert marker not in req['agent_message']
                action=answers[len(files)];action=action(payload) if callable(action) else action
                raw=action if type(action) is str else json.dumps(action)
                write_atomic_bytes(request_path.parent/'response.json',json_bytes({'request_id':req['request_id'],
                    'request_sha256':req['request_sha256'],'raw_response':raw}))
                files.append(request_path);requests.append(req)
            sleep(.01)
    finally:thread.join(21)
    assert not thread.is_alive()
    if errors:raise errors[0]
    assert len(output)==1
    return output[0],requests,files,plan,desc


def _choice(action='confirm'):return {'action':action,'reason':'Review this exact archive scope.'}
def _turn(action,experiment=None):return {'action':action,'experiment':json.dumps(experiment) if experiment is not None else None,'reason':'Use the explicit action.'}
def _model(alpha):return {'estimator_id':'linear_regularized','objective':'mse','feature_cols':['x'],'params':{'alpha':alpha}}


def test_actual_scope_recovery_search_and_explicit_model_selection(tmp_path):
    def freeze(payload):
        first,second=payload['measured_models'];baseline,=payload['measured_comparison']
        assert first['mean_score']<second['mean_score']
        return {'action':'freeze_for_confirmation','candidate_id':second['candidate_id'],
            'baseline_id':baseline['baseline_id'],'reason':'Select this exact less accurate synthetic model.'}
    replies=[{'action':'confirm'},_choice(),_choice(),_turn('finish_search_for_assessment'),
        _turn('submit_candidate',_model(0)),_turn('screen_candidate',_model(0)),
        _turn('measure_baseline',{'rule_id':'constant_mean'}),_turn('submit_candidate',_model(100)),
        _turn('measure_baseline',{'rule_id':'constant_median'}),_turn('finish_search_for_assessment'),freeze]
    result,reqs,files,plan,desc=_run_fixture(tmp_path/'relay',replies)
    assert result.status=='freeze_selected' and len(reqs)==len(replies),result.attempts
    assert [r['schema_name'] for r in reqs]==['ArchiveConsultationChoice']*2+['ArchiveOntologyChoice']+['ArchiveSearchTurn']*7+['ArchiveFreezeChoice']
    assert result.consultation_evidence.receipt['scope_lock_attempt_ordinal']==2
    assert result.consultation_evidence.receipt['previous_validation_error']=='archive_invalid_scope_wire'
    assert result.ontology_evidence.receipt['scope_lock_attempt_ordinal']==1
    assert result.method==plan.method and result.selected_model==result.measurements[1]
    assert result.selected_baseline==result.measurements[2]
    assert [a['error'] for a in result.attempts if a['error']]==['archive_invalid_scope_wire','archive_finish_missing_evidence',
        'archive_experiment_already_attempted','archive_invalid_search_turn']
    for req in reqs[:-1]:
        payload=json.loads(req['messages'][1][1]);assert 'confirmation_measurement' not in payload and 'final_measurement' not in payload
    packet=build_archive_scope_packet(phase='ontology',plan=plan,descriptor=desc,accepted_goal=_GOAL,
        expected_plan_sha256=plan.plan_sha256,expected_research_authority_sha256=_AUTH,
        consultation_evidence_sha256=result.consultation_evidence.role_evidence_sha256)
    evidence=ArchiveRelayEvidence(*((files[2].parent/k).read_bytes() for k in ('request.json','response.json','diagnostic.json')))
    assert verify_archive_scope_evidence(packet,evidence,expected_model=_MODEL,expected_effort=_EFFORT)==result.ontology_evidence
    diag=json.loads(evidence.diagnostic_json);diag['provider_verified']=True
    with pytest.raises(ArchiveResearchRejected):verify_archive_scope_evidence(packet,replace(evidence,diagnostic_json=json_bytes(diag)),expected_model=_MODEL,expected_effort=_EFFORT)


def test_scope_defer_never_starts_search(tmp_path):
    result,reqs,*_=_run_fixture(tmp_path/'defer',[_choice(),_choice('defer')])
    assert result.status=='ontology_deferred' and len(reqs)==2
    assert result.measurements==() and result.selected_model is None and result.freeze_choice is None


def test_archive_search_packet_advertises_and_validates_loss_specific_params():
    from harness.model_lab.declarative_archive_research import build_archive_search_packet,decode_archive_search_turn
    plan,desc,release=_release()
    packet=build_archive_search_packet(plan=plan,descriptor=desc,accepted_goal=_GOAL,method=plan.method,
        measurements=(),remaining_turns=8,expected_receipt_sha256=release.dev_receipt.receipt_sha256,
        expected_research_authority_sha256=_AUTH)
    payload=json.loads(packet.role_context.messages[1][1])
    tools={s["estimator_id"]:s for s in payload["tool_capabilities"]["estimators"]}
    assert set(tools)=={"linear_regularized","hist_gbdt"}
    for tool in tools.values():
        assert set(tool["objectives"])=={"mse","mae"}==set(tool["parameters_by_objective"])
    assert set(tools["linear_regularized"]["parameters_by_objective"]["mae"])=={"alpha"}
    assert "max_iter" in tools["linear_regularized"]["parameters_by_objective"]["mse"]
    assert "max_iter" in tools["hist_gbdt"]["parameters_by_objective"]["mae"]
    assert payload["registered_method"]==plan.method.model_dump(mode="json")
    assert "distinct from" in packet.role_context.messages[0][1]
    exp=dict(_model(0),objective="mae")
    parse=lambda e:decode_archive_search_turn(packet,json.dumps(_turn("submit_candidate",e)),plan=plan,method=plan.method)
    assert parse(exp)[1]==exp
    for bad in (dict(exp,objective="rmse"),dict(exp,params={"max_iter":10}),dict(exp,params={"quantile":0.5}),
                dict(exp,metric_id="mae"),{k:v for k,v in exp.items() if k!="objective"}):
        with pytest.raises(ArchiveResearchRejected,match="archive_invalid_search_turn"):parse(bad)
