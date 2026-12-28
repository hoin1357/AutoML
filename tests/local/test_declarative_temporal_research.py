"""Actual app-authored temporal wire and numeric Search on invented fixtures only."""
from dataclasses import replace
import json
from threading import Thread
from time import monotonic, sleep

from jsonschema import Draft202012Validator
import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker.dot_temporal_research_transport import DotTemporalResearchTransport
from harness.model_lab.declarative_temporal_method import (
    TemporalMethodLocks, TemporalResearchMethod, evaluate_temporal_criterion,
)
from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor, TemporalFinalSplitPlan
from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
from harness.model_lab.declarative_temporal_numeric import TemporalSearchRelease
from harness.model_lab.declarative_temporal_research import (
    TemporalRelayEvidence, TemporalResearchRejected, build_temporal_method_packet,
    build_temporal_prefinal_packet, build_temporal_freeze_packet, decode_temporal_choice, run_temporal_research,
    verify_temporal_choice_evidence,
)
from test_temporal_stage1_fixture_composition import _descriptor_doc, _plan_doc, _fixture_records, _csv

_AUTHORITY = 'e' * 64
_MODEL = 'gpt-6.2-astra'
_EFFORT = 'ultra'
_GOAL = 'Compare invented outcomes with information already available.'


def _method(**updates):
    return {'schema_version':'temporal-research-method.v1', 'metric_id':'mae',
        'comparison_rule_id':'constant_median','criterion_mode':'named_baseline_gain',
        'max_score':None,'min_gain':1.0,'seed':19} | updates


def _register(**updates):
    return {'action':'register','method':_method(**updates),'reason':'Register the invented comparison method.'}


def _turn(action, experiment=None):
    return {'action':action,'experiment':json.dumps(experiment) if experiment is not None else None,
        'reason':'Use the explicit experiment or end step.'}


def _model(alpha):
    return {'estimator_id':'linear_regularized','objective':'mse','feature_cols':['x'],'params':{'alpha':alpha}}


def _release():
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    plan=TemporalFinalSplitPlan.model_validate(_plan_doc())
    raw=_csv(_fixture_records(0,95,dev=True))
    parts=materialize_temporal_dev_partitions(raw,plan,expected_development_sha256=sha256(raw),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256='a'*64)
    release=TemporalSearchRelease(parts.receipt,parts.folds,parts.frozen_search_csv,parts.frozen_search_indices)
    return plan,descriptor,release


def _transport(path, *, max_calls=14, deadline=20):
    return DotTemporalResearchTransport(path,temporal_research_authority_sha256=_AUTHORITY,
        model=_MODEL,reasoning_effort=_EFFORT,max_calls=max_calls,max_seconds=deadline,
        max_response_bytes=32768,deadline_monotonic=monotonic()+deadline-.1)


def _draw(transport,path,replies,operation):
    output,errors,requests=[],[],[]
    files=[]
    def run():
        try:output.append(operation())
        except BaseException as exc:errors.append(exc)
    worker=Thread(target=run,daemon=True)
    worker.start()
    try:
        until=monotonic()+15
        while worker.is_alive() and monotonic()<until:
            for req_path in path.glob('*/request.json'):
                if req_path in files:continue
                req=json.loads(req_path.read_bytes())
                assert len(files)<len(replies),'Unexpected role request.'
                payload=json.loads(req['messages'][1][1])
                context=json.dumps(req['messages'],ensure_ascii=False)
                for secret in (_AUTHORITY,'a'*64,'INVENTED_TEMPORAL_ROW_',str(path),'not-admitted',
                               'dev_receipt_sha256','holdout_sha256','source_sha256','membership_sha256'):
                    assert secret not in context
                response=replies[len(files)]
                response=response(req,payload) if callable(response) else response
                raw=response if type(response) is str else json.dumps(response)
                write_atomic_bytes(req_path.parent/'response.json',json_bytes({'request_id':req['request_id'],
                    'request_sha256':req['request_sha256'],'raw_response':raw}))
                files.append(req_path);requests.append(req)
            sleep(.01)
    finally:worker.join(21)
    assert not worker.is_alive()
    if errors:raise errors[0]
    assert len(output)==1
    return output[0],requests,files


def _run(transport,plan,descriptor,release,*,turns=10,locks=None):
    return run_temporal_research(transport,plan=plan,descriptor=descriptor,search_release=release,
        accepted_goal=_GOAL,expected_plan_sha256=plan.plan_sha256,expected_receipt_sha256=release.dev_receipt.receipt_sha256,
        expected_research_authority_sha256=_AUTHORITY,method_locks=locks,max_search_turns=turns,fixture_only=True)


def _locks():
    return TemporalMethodLocks.model_validate(dict(metric_id='mae',comparison_rule_fixed=False,comparison_rule_id=None,
        criterion_mode='named_baseline_gain',max_score=None,min_gain=1.0,seed=19))


def test_method_has_no_inferred_choice_and_absolute_gain_is_explicit():
    plan,descriptor,_=_release()
    pack=build_temporal_method_packet(plan=plan,descriptor=descriptor,accepted_goal=_GOAL,
        expected_plan_sha256=plan.plan_sha256,expected_research_authority_sha256=_AUTHORITY)
    payload=json.loads(pack.role_context.messages[1][1])
    assert payload['registered_method_constraints'] is None
    assert 'registered_method' not in payload and 'search_measurements' not in payload
    schema=json.loads(pack.role_context.schema_json)
    assert Draft202012Validator(schema).is_valid(_register())
    for key in _method():
        data=_method();del data[key]
        with pytest.raises(ValueError):TemporalResearchMethod.model_validate(data)
    method=TemporalResearchMethod.model_validate(_method())
    assert evaluate_temporal_criterion(method,2.5,3.5)
    assert not evaluate_temporal_criterion(method,3.0,3.5)
    with pytest.raises(ValueError):evaluate_temporal_criterion(method,3.0,None)
    with pytest.raises(ValueError):TemporalResearchMethod.model_validate(_method(comparison_rule_id=None))
    with pytest.raises(ValueError):TemporalResearchMethod.model_validate(_method(min_gain=float('nan')))
    absolute=TemporalResearchMethod.model_validate(_method(comparison_rule_id=None,criterion_mode='absolute',min_gain=None,max_score=4.0))
    assert evaluate_temporal_criterion(absolute,4.0,None)
    with pytest.raises(ValueError):evaluate_temporal_criterion(absolute,3.0,4.0)


def test_actual_relay_recovery_numeric_search_explicit_not_best_selection(tmp_path):
    plan,descriptor,release=_release()
    path=tmp_path/'relay';transport=_transport(path)
    def freeze(req,payload):
        assert len(payload['measured_models'])==2 and len(payload['measured_comparison'])==1
        first,second=payload['measured_models']
        assert first['mean_score']<second['mean_score']
        assert all('fold_scores' in row and row['official_evaluation'] is False for row in (first,second))
        # Explicitly select the worse observed model; the app must not rerank.
        return {'action':'freeze_for_confirmation','candidate_id':second['candidate_id'],
            'baseline_id':payload['measured_comparison'][0]['baseline_id'],'reason':'Select this exact weaker fixture candidate.'}
    replies=[{'action':'register'},_register(metric_id='rmse'),_register(),
        _turn('finish_search_for_assessment'),_turn('submit_candidate',_model(0)),
        _turn('screen_candidate',_model(0)),_turn('measure_baseline',{'rule_id':'constant_mean'}),
        _turn('submit_candidate',_model(100)),_turn('measure_baseline',{'rule_id':'constant_median'}),
        _turn('finish_search_for_assessment'),freeze]
    run,requests,files=_draw(transport,path,replies,lambda:_run(transport,plan,descriptor,release,locks=_locks()))
    assert run.status=='freeze_selected' and len(requests)==len(replies)
    assert [r['schema_name'] for r in requests]==['TemporalResearchMethodProposal']*3+['TemporalSearchTurn']*7+['TemporalFreezeChoice']
    assert run.method.metric_id=='mae' and run.method.seed==19
    assert run.method_evidence.receipt['method_sha256']==run.method.method_sha256
    assert [r['error'] for r in run.attempts if r['error']] == [
        'temporal_invalid_method_wire','temporal_method_lock_conflict','temporal_finish_missing_evidence',
        'temporal_experiment_already_attempted','temporal_invalid_search_turn']
    assert len(run.measurements)==3 and run.selected_model==run.measurements[1]
    assert run.selected_baseline==run.measurements[2]
    assert run.freeze_choice.decision['candidate_id']==run.selected_model.selection_id
    assert run.search_evidence_sha256 is not None and transport.remaining_calls==3
    # These contexts contain only declared temporal dates, approved metadata and completed Search aggregates.
    for req in requests[3:-1]:
        payload=json.loads(req['messages'][1][1])
        assert not any(k in payload for k in ('confirmation_measurement','final_measurement','excluded_rows','confirmation_rows'))
        assert payload['registered_method']==_method()
    assert json.loads(requests[1]['messages'][1][1])['previous_validation_error']['reason']=='temporal_invalid_method_wire'
    assert json.loads(requests[2]['messages'][1][1])['previous_validation_error']['reason']=='temporal_method_lock_conflict'
    finish=run.attempts[-2]['role_evidence_sha256']
    packet=build_temporal_freeze_packet(plan=plan,descriptor=descriptor,method=run.method,accepted_goal=_GOAL,
        measurements=run.measurements,expected_receipt_sha256=release.dev_receipt.receipt_sha256,
        expected_research_authority_sha256=_AUTHORITY,search_finish_evidence_sha256=finish,
        search_evidence_sha256=run.search_evidence_sha256)
    folder=files[-1].parent
    evidence=TemporalRelayEvidence(*( (folder/name).read_bytes() for name in ('request.json','response.json','diagnostic.json') ))
    assert verify_temporal_choice_evidence(packet,evidence,expected_model=_MODEL,expected_effort=_EFFORT)==run.freeze_choice
    diagnostic=json.loads(evidence.diagnostic_json);diagnostic['provider_verified']=True
    with pytest.raises(TemporalResearchRejected):
        verify_temporal_choice_evidence(packet,replace(evidence,diagnostic_json=json_bytes(diagnostic)),
            expected_model=_MODEL,expected_effort=_EFFORT)
    changed=replace(packet,choice_binding_sha256='0'*64)
    assert verify_temporal_choice_evidence(changed,evidence,expected_model=_MODEL,expected_effort=_EFFORT).choice_sha256!=run.freeze_choice.choice_sha256
    with pytest.raises(TemporalResearchRejected):
        verify_temporal_choice_evidence(packet,evidence,expected_model=_MODEL,expected_effort='low')


def test_defer_or_budget_stop_never_chooses_model_or_comparator(tmp_path):
    plan,descriptor,release=_release()
    path=tmp_path/'defer';relay=_transport(path)
    run,requests,_=_draw(relay,path,[{'action':'defer','method':None,'reason':'The objective does not support an agreed criterion.'}],
        lambda:_run(relay,plan,descriptor,release))
    assert run.status=='method_deferred' and run.method is None and run.measurements==() and len(requests)==1
    path=tmp_path/'budget';relay=_transport(path,max_calls=4)
    run,requests,_=_draw(relay,path,[_register(),_turn('submit_candidate',_model(0))],
        lambda:_run(relay,plan,descriptor,release))
    assert run.status=='research_budget_exhausted' and run.freeze_choice is None and len(run.measurements)==1
    assert run.selected_model is None and run.selected_baseline is None and len(requests)==2


def test_prefinal_exact_c_aggregate_ids_and_gate(tmp_path):
    # Reuse the independently typed fixture-only host/manifest/C ledger contracts.
    from test_declarative_temporal_contracts import _case,_manifest,_register as host_register,_claim
    from harness.model_lab.declarative_temporal_contracts import build_temporal_confirmation_receipt
    registry,authority,host_packet=_case(tmp_path)
    claim=_claim(registry,authority,host_register(registry,authority,host_packet)['handle'])
    manifest,method,_,_=_manifest(authority)
    plan=TemporalFinalSplitPlan.model_validate(_plan_doc())
    confirmation=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=claim.confirmation_ledger,
        rows=manifest.confirmation_rows,score=1.0,baseline_score=4.0)
    kwargs=dict(plan=plan,method=method,manifest=manifest,confirmation=confirmation,
        expected_manifest_sha256=manifest.digest(),expected_confirmation_receipt_sha256=confirmation.receipt_sha256,
        expected_research_authority_sha256=authority.authority_sha256)
    packet=build_temporal_prefinal_packet(**kwargs)
    payload=json.loads(packet.role_context.messages[1][1])
    assert payload['confirmation_measurement']['score']==1.0
    assert payload['confirmation_measurement']['baseline_gain']==3.0
    assert payload['confirmation_measurement']['passed'] is True
    assert manifest.holdout_sha256 not in json.dumps(payload)
    assert 'evaluate_frozen' in payload['choices'] and 'final_measurement' not in payload
    decision={'action':'evaluate_frozen','candidate_id':manifest.candidate_id,'baseline_id':manifest.baseline_id,
        'reason':'Evaluate only this frozen fixture candidate.'}
    assert decode_temporal_choice(packet,json.dumps(decision))['decision']==decision
    with pytest.raises(TemporalResearchRejected):
        decode_temporal_choice(packet,json.dumps(decision|{'candidate_id':'temporal-candidate-'+'0'*24}))
    failed=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=claim.confirmation_ledger,
        rows=manifest.confirmation_rows,score=4.0,baseline_score=1.0)
    bad=build_temporal_prefinal_packet(**(kwargs|{'confirmation':failed,'expected_confirmation_receipt_sha256':failed.receipt_sha256}))
    assert 'evaluate_frozen' not in bad.available_actions
    with pytest.raises(TemporalResearchRejected):decode_temporal_choice(bad,json.dumps(decision))
    with pytest.raises(ValueError):build_temporal_prefinal_packet(**(kwargs|{'confirmation':failed}))
