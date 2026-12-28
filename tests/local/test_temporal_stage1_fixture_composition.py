"""Invented temporal Stage-1 composition, no live intake/score/activation.

The metadata role mailbox is the real app-generated contract with a scripted
fixture response. Development rows and the separate later final rows are
invented; no publisher or existing store is read. Any receipt/model-shaped
fixture commitments are boundary checks, not measurements of an actual model.
"""
import csv
from dataclasses import replace
from datetime import date, timedelta
import io
import json
from threading import Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import sha256, json_bytes, write_atomic_bytes
from harness.contracts.common import canonical_sha256

pytestmark = pytest.mark.local_contract
_MODEL, _EFFORT = 'gpt-6.2-astra', 'ultra'
_GOAL = 'Compare the invented next-outcome forecast from information already published at each observation origin.'
_AUTHORITY = sha256(b'invented temporal host-approved pre-body intent')
_CANARY = 'INVENTED_TEMPORAL_ROW_'
_COLUMNS = ('obs_id','origin','settled','label_published','x_published','z_published','x','z','y')


def _day(i):
    return (date(2030,1,1)+timedelta(days=i)).isoformat()


def _descriptor_doc():
    fields = [('obs_id','text','key'),('origin','date','clock'),('settled','date','clock'),
        ('label_published','date','clock'),('x_published','date','clock'),('z_published','date','clock'),
        ('x','number','input'),('z','number','input'),('y','number','outcome')]
    return {'schema_version':'temporal-publisher-descriptor.v1','table_id':'input',
        'columns':[dict(name=name,data_type=typ,role=role,unit=None) for name,typ,role in fields],
        'clock_format':'iso-day',
        'development_origin_coverage':{'start':_day(0),'end':_day(95)},
        'final_origin_coverage':{'start':_day(100),'end':_day(110)},
        'documented_origin_clocks':[{'origin_col':'origin','description':'Invented recorded observation day.'}],
        'documented_target_clocks':[{'target_col':'y','target_on_col':'settled','label_available_on_col':'label_published',
            'description':'Invented outcome settlement and separate label publication dates.'}],
        'documented_feature_availability':[
            {'feature_col':'x','available_on_col':'x_published','description':'Invented publication day of x.'},
            {'feature_col':'z','available_on_col':'z_published','description':'Invented publication day of z.'}],
        'documented_grain_keys':[['obs_id']],
        'observation_description':'Invented one observation per recorded origin.',
        'documented_row_grain':{'kind':'one_observation_per_origin','description':'Invented documentary evidence of one row each day.'}}


def _plan_doc(**changes):
    return {'schema_version':'temporal-separated-final-plan.v1','task':'regression','target_col':'y','feature_cols':['x','z'],
        'grain_columns':['obs_id'],'row_grain_table':None,
        'origin_col':'origin','target_on_col':'settled','label_available_on_col':'label_published',
        'clock_format':'iso-day','feature_available_on':{'x':'x_published','z':'z_published'},
        'search_windows':[{'fold_id':'fold-1','train_cutoff':_day(30),'validation_start':_day(35),'validation_end':_day(45)},
                          {'fold_id':'fold-2','train_cutoff':_day(55),'validation_start':_day(60),'validation_end':_day(70)}],
        'freeze_cutoff':_day(75),'embargo_days':2,'confirmation_start':_day(80),'confirmation_end':_day(90),
        'final_start':_day(100),'final_end':_day(110),'evaluation_cutoff':_day(115),
        'decision_time':'At the published observation origin.','prediction_horizon':'Outcome matures after the observation.',
        'rationale':'Invented forward evaluation with explicitly dated publications and settlement.', **changes}


def _fixture_records(start, end, *, dev=False, changes=None):
    # Injected boundary cases are known by construction, never inferred from
    # the contents of a real source. Distinct large markers identify membership.
    result=[]
    for i in range(start,end):
        row={'obs_id':f'{_CANARY}{i:03d}.','origin':_day(i),'settled':_day(i+1),'label_published':_day(i+2),
             'x_published':_day(i-1),'z_published':_day(i),'x':str(i),'z':str(i%3),'y':str(i*2+1)}
        if dev:
            if i==92: row['x_published']=_day(93);row['x']='not-admitted' # excluded after C; never used
            if i==25: row['label_published']=_day(34) # not eligible for first training cutoff
            if i==69: row['label_published']=_day(73) # exactly freeze-embargo, not earlier
            if i==87: row['label_published']=_day(100) # exactly final start, too late for C
        if changes and i in changes: row.update(changes[i])
        result.append(row)
    return result


def _csv(rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=_COLUMNS,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode()


def _ids(blob):
    if isinstance(blob,bytes):
        return {int(row['obs_id'].removeprefix(_CANARY).rstrip('.')) for row in csv.DictReader(io.StringIO(blob.decode()))}
    return set(blob)


def _run_planning(mailbox, descriptor, replies, *, tampered=False):
    from harness.broker.dot_temporal_planning_transport import DotTemporalPlanningTransport

    relay=DotTemporalPlanningTransport(mailbox,descriptor=descriptor,accepted_goal=_GOAL,
        temporal_planning_authority_sha256=_AUTHORITY,model=_MODEL,reasoning_effort=_EFFORT,
        max_calls=12,max_seconds=90,max_response_bytes=32768,reserve_calls=6)
    results,errors,seen=[],[],[]
    def run():
        try:results.append(relay.run())
        except BaseException as error:errors.append(error)
    thread=Thread(target=run,daemon=True);thread.start()
    deadline=monotonic()+12
    while thread.is_alive() and monotonic()<deadline:
        for path in mailbox.glob('*/request.json'):
            if path in seen:continue
            assert len(seen)<len(replies),'Unexpected additional temporal planning request'
            request=json.loads(path.read_bytes())
            payload=json.loads(request['messages'][1][1])
            assert request['schema_name']=='TemporalFinalPlanProposal'
            assert _CANARY not in request['agent_message'] and 'example.invalid' not in request['agent_message']
            assert _AUTHORITY not in request['agent_message']
            assert payload['accepted_goal']==_GOAL
            assert payload['publisher_descriptor']==descriptor.model_dump(mode='json')
            raw=json.dumps(replies[len(seen)],ensure_ascii=False)
            write_atomic_bytes(path.parent/'response.json',json_bytes({
                'request_id':request['request_id'],'request_sha256':'0'*64 if tampered else request['request_sha256'],
                'raw_response':raw}))
            seen.append(path)
        sleep(.01)
    thread.join(2)
    assert not thread.is_alive()
    if errors:raise errors[0]
    assert len(results)==1
    return relay,results[0],seen


def _verify_plan(descriptor,result,paths):
    from harness.model_lab.declarative_temporal_plan import verify_temporal_admission_evidence

    attempt=result.attempts[-1];path=paths[-1]
    assert attempt.request_id==path.parent.name
    files={f'{name}_json':(path.parent/f'{name}.json').read_bytes() for name in ('request','response','diagnostic')}
    for key,raw in files.items():
        assert sha256(raw)==getattr(attempt,key.removesuffix('_json')+'_file_sha256')
    kwargs=dict(descriptor=descriptor,accepted_goal=_GOAL,attempt_ordinal=attempt.ordinal,
        previous_validation_error=result.attempts[-2].reason if len(result.attempts)>1 else None,
        expected_planning_authority_sha256=_AUTHORITY,expected_model=_MODEL,expected_effort=_EFFORT,**files)
    checked=verify_temporal_admission_evidence(**kwargs)
    assert checked.proposal==result.evidence.proposal and checked.receipt==result.evidence.receipt
    assert checked.role_evidence_sha256==result.evidence.role_evidence_sha256
    assert checked.receipt['descriptor_sha256']==descriptor.descriptor_sha256
    assert checked.receipt['accepted_goal_sha256']==canonical_sha256(_GOAL)
    assert checked.receipt['provider_verified'] is False
    assert checked.receipt['source_access_authorized'] is False
    assert checked.receipt['official_access_authorized'] is False
    return checked,kwargs


def _expected_populations(rows):
    # Independently calculate the documented half-open split, label
    # settlement/publication strictly before explicit cutoff minus embargo,
    # and per-row publication no later than its own decision origin.
    def usable(row):
        return row['x_published']<=row['origin'] and row['z_published']<=row['origin']
    def mature(row,boundary):
        return row['settled']<boundary and row['label_published']<boundary
    def index(row):return int(row['obs_id'].removeprefix(_CANARY).rstrip('.'))
    folds=[]
    for train_cutoff,val_start,val_end in [(30,35,45),(55,60,70)]:
        train={index(row) for row in rows if usable(row) and row['origin']<_day(train_cutoff)
            and mature(row,_day(train_cutoff-2))}
        val={index(row) for row in rows if usable(row) and _day(val_start)<=row['origin']<_day(val_end)
            and mature(row,_day(75-2))}
        folds.append((train,val))
    frozen=set().union(*(train|val for train,val in folds))
    confirmation={index(row) for row in rows if usable(row) and _day(80)<=row['origin']<_day(90) and mature(row,_day(100))}
    excluded={index(row) for row in rows}-frozen-confirmation
    return folds,frozen,confirmation,excluded


def _approved_temporal_plan(tmp_path):
    from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor

    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    choice={'action':'propose','plan':_plan_doc(),'reason':'Invented explicit time cutoffs and publication clocks.'}
    relay,result,paths=_run_planning(tmp_path/'metadata-mailbox',descriptor,[choice])
    assert result.status=='plan_accepted' and result.ready_for_admission_review
    assert result.calls_consumed==1 and result.remaining_calls==11
    assert not result.provider_verified and not result.official_evaluation_authorized and not result.source_access_authorized
    evidence,args=_verify_plan(descriptor,result,paths)
    assert evidence.proposal.model_dump(mode='json')==choice
    assert evidence.receipt['plan_sha256']==evidence.proposal.plan.plan_sha256
    with pytest.raises(ValueError):
        from harness.model_lab.declarative_temporal_plan import verify_temporal_admission_evidence
        verify_temporal_admission_evidence(**{**args,'accepted_goal':'A different invented goal.'})
    with pytest.raises(ValueError):relay.run()
    return descriptor,evidence


@pytest.mark.parametrize('mode',['defer','invalid_envelope'])
def test_temporal_metadata_only_defer_or_invalid_receipt_never_materializes_body(tmp_path,mode):
    from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    answer=({'action':'defer','plan':None,'reason':'Invented missing temporal evidence.'} if mode=='defer' else
            {'action':'propose','plan':_plan_doc(),'reason':'Invented expected plan.'})
    relay,result,paths=_run_planning(tmp_path/'metadata-mailbox',descriptor,[answer],tampered=(mode=='invalid_envelope'))
    assert result.status==('deferred' if mode=='defer' else 'transport_failed')
    assert not result.ready_for_admission_review and len(paths)==1
    # No development or final bytes are constructed in this test. The inactive
    # planning module has no acquisition, scoring or retry capability.
    assert not result.provider_verified and not result.source_access_authorized and not result.official_evaluation_authorized
    with pytest.raises(ValueError):relay.run()


@pytest.mark.parametrize('change', [
    {'feature_cols':['x','y'],'feature_available_on':{'x':'x_published','y':'label_published'}},
    {'feature_cols':['x','label_published'],'feature_available_on':{'x':'x_published','label_published':'origin'}},
    {'freeze_cutoff':'03/04/2030'},
    {'evaluation_cutoff':_day(109)},
])
def test_temporal_plan_rejects_label_or_clock_predictor_and_ambiguous_cutoff(change):
    from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor, decode_temporal_final_plan_proposal
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    with pytest.raises(ValueError):
        decode_temporal_final_plan_proposal({'action':'propose','plan':_plan_doc(**change),
            'reason':'Invented invalid temporal choice.'},descriptor)


def _planned_fixture():
    from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor, decode_temporal_final_plan_proposal
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    response={'action':'propose','plan':_plan_doc(),'reason':'Invented direct boundary fixture.'}
    return descriptor,decode_temporal_final_plan_proposal(response,descriptor).plan,canonical_sha256({'synthetic_only':response})


def _parts(descriptor,plan,evidence_sha,rows):
    from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
    development=_csv(rows)
    parts=materialize_temporal_dev_partitions(development,plan,expected_development_sha256=sha256(development),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=evidence_sha)
    return development,parts


def _sources(descriptor,plan,*,dev_rows=95,held_rows=10):
    from harness.model_lab.declarative_source_intake import NormalizationPlan
    from harness.model_lab.declarative_temporal_source import validate_temporal_source_metadata
    from harness.source_intake_reservation import ApprovedSource
    dev_normalization=NormalizationPlan('csv_header',_COLUMNS,expected_rows=dev_rows)
    held_normalization=NormalizationPlan('csv_header',_COLUMNS,expected_rows=held_rows)
    # Same dataset lineage (not two independent counted datasets), distinct
    # exact publisher locators and normalization identities. No body here.
    dev_source=ApprovedSource('synthetic:temporal-composition','synthetic:edition',('synthetic:dataset-alias',),
        'https://example.invalid/invented-dev.csv',descriptor.descriptor_sha256,dev_normalization.digest)
    held_source=ApprovedSource(dev_source.family,dev_source.edition,dev_source.aliases,
        'https://example.invalid/invented-final.csv',descriptor.descriptor_sha256,held_normalization.digest)
    options=dict(development_source=dev_source,final_source=held_source,
        development_normalization=dev_normalization,final_normalization=held_normalization,
        expected_descriptor_sha256=descriptor.descriptor_sha256,expected_plan_sha256=plan.plan_sha256,
        expected_development_source_binding_sha256=dev_source.binding_sha256,
        expected_final_source_binding_sha256=held_source.binding_sha256)
    metadata=validate_temporal_source_metadata(descriptor,plan,**options)
    return metadata,options


def _judge_fixture(tmp_path,descriptor,plan,metadata,development,parts,held):
    """Inactive synthetic orchestration: real v1 seal; no score or actual fit.

    The pure final gate itself cannot issue a reservation. This test-owned
    driver proves the ordering of the existing source/final ledger APIs with
    that new gate. Do not represent it as a deployed temporal judge.
    """
    from harness.evaluator_reservation import CustodyLedger,FrozenEvaluation,LedgerState
    from harness.model_lab import declarative_source_vault as vault
    from harness.model_lab.declarative_source_intake import acquire_synthetic_source_fixture
    from harness.model_lab.declarative_temporal_receipt import (bind_temporal_final_source,
        verify_temporal_final_source_binding,temporal_final_source_binding_json,temporal_final_source_binding_from_json)
    from harness.source_intake_reservation import SourceIntakeLedger
    private=tmp_path/'synthetic-temporal-evaluator';private.mkdir(mode=0o700)
    intake=SourceIntakeLedger.initialize(private/'source.sqlite')
    final=CustodyLedger.initialize(private/'final.sqlite')
    key=bytes(range(32)) # explicit invented fixture key, never a live custody key
    sealed=private/'source.sealed'
    receipt=acquire_synthetic_source_fixture(fixture_bytes=held,source=metadata.final_source,
        pinned_source_binding_sha256=metadata.final_source.binding_sha256,normalization=metadata.final_normalization,
        intake_ledger=intake,pinned_store_id=intake.store_id,approved_publisher_host='example.invalid',
        evaluator_key=key,sealed_destination=sealed)
    assert intake.verify_receipt(receipt)==receipt.receipt_sha256
    # Existing v1 receipt digest and schema remain valid.
    import dataclasses
    expected_v1=sha256(('source-intake-receipt-v1\0'+json.dumps(dataclasses.asdict(receipt),sort_keys=True,
        separators=(',',':'),ensure_ascii=False)).encode())
    assert receipt.receipt_sha256==expected_v1
    alias_digests=tuple(sorted({receipt.raw_sha256}-{receipt.normalized_sha256}))
    binding=bind_temporal_final_source(parts.receipt,plan,
        expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
        development_source=metadata.development_source,development_raw_sha256=sha256(development),
        final_receipt=receipt,holdout_alias_digests=alias_digests)
    assert temporal_final_source_binding_from_json(temporal_final_source_binding_json(binding))==binding
    verified=verify_temporal_final_source_binding(binding,dev_receipt=parts.receipt,plan=plan,
        expected_binding_sha256=binding.binding_sha256,expected_dev_receipt_sha256=parts.receipt.receipt_sha256,
        expected_plan_sha256=plan.plan_sha256,expected_final_receipt_sha256=receipt.receipt_sha256,
        expected_development_source_binding_sha256=metadata.development_source.binding_sha256,
        expected_development_raw_sha256=sha256(development),descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=parts.receipt.role_evidence_sha256)
    assert verified==binding.binding_sha256
    assert binding.holdout_sha256==sha256(held) and binding.development_sha256==sha256(development)
    # Only inert candidate/model hashes exist in this Stage-1 boundary test.
    # Do not fake a fitted model, official result or score receipt.
    frozen=FrozenEvaluation(receipt.source.family,receipt.source.edition,receipt.source.aliases,
        binding.holdout_sha256,binding.binding_sha256,plan.plan_sha256,
        sha256(b'invented inactive candidate identity'),sha256(b'invented inactive model identity'),alias_digests)
    assert final.state(frozen)==LedgerState('unattempted')
    attempt=final.reserve(frozen)
    try:
        assert final.state(frozen)==LedgerState('reserved')
        # This is the only held decryption in this test driver, strictly after
        # the commit. Ordinary v1 source acquisition never returns the body.
        opened=vault.open_committed_source(artifact=sealed.read_bytes(),key=key,intake_ledger=intake,intake_receipt=receipt)
        assert opened==held
        yield opened,binding
    finally:
        assert final.finish(frozen,attempt)==LedgerState('closed_without_result')
        with pytest.raises(ValueError):final.reserve(frozen)
        assert final.state(frozen)==LedgerState('closed_without_result')
        assert intake.verify_receipt(receipt)==expected_v1


def _gate_options(metadata,parts,binding):
    return dict(expected_metadata_sha256=metadata.metadata_sha256,
        expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_final_binding_sha256=binding.binding_sha256)


def test_temporal_exact_role_receipt_search_freeze_confirmation_and_separate_final_boundary(tmp_path):
    from contextlib import contextmanager
    from harness.model_lab.declarative_temporal_receipt import (verify_temporal_dev_receipt,
        temporal_dev_receipt_json,temporal_dev_receipt_from_json)
    from harness.model_lab.declarative_temporal_source import (validate_temporal_final_body,validate_temporal_development_body,TemporalSourceGateRejected)
    descriptor,evidence=_approved_temporal_plan(tmp_path);plan=evidence.proposal.plan
    metadata,_=_sources(descriptor,plan) # metadata-only gate before rows
    rows=_fixture_records(0,95,dev=True)
    development,parts=_parts(descriptor,plan,evidence.role_evidence_sha256,rows)
    expected_folds,frozen,confirmation,excluded=_expected_populations(rows)
    assert len(parts.folds)==2
    for ordinal,(fold,(train,valid)) in enumerate(zip(parts.folds,expected_folds,strict=True),1):
        assert fold.fold_id==f'fold-{ordinal}'
        assert set(fold.training_indices)==train and set(fold.validation_indices)==valid
        assert _ids(fold.training_csv)==train and _ids(fold.validation_csv)==valid
        proof=parts.receipt.folds[ordinal-1]
        assert proof.training.csv_sha256==sha256(fold.training_csv) and proof.validation.csv_sha256==sha256(fold.validation_csv)
    assert 25 not in expected_folds[0][0] and 25 in expected_folds[1][0] # late publication
    assert 26 not in expected_folds[0][0] # exactly first label-clock cutoff including embargo
    assert 69 in excluded and 87 in excluded and 92 in excluded
    assert set(parts.frozen_search_indices)==frozen and _ids(parts.frozen_search_csv)==frozen
    assert set(parts.confirmation_indices)==confirmation and _ids(parts.confirmation_csv)==confirmation
    assert set(parts.excluded_indices)==excluded
    assert frozen.isdisjoint(confirmation) and frozen|confirmation|excluded==set(range(95))
    # Mature earlier rows not present in any admitted Search fold never enter
    # frozen fit, and no Confirmation row is ever returned as Search data.
    assert 72 in excluded and 72 not in frozen
    assert parts.receipt.frozen_search.csv_sha256==sha256(parts.frozen_search_csv)
    assert parts.receipt.confirmation.csv_sha256==sha256(parts.confirmation_csv)
    assert parts.receipt.excluded.membership_sha256==canonical_sha256(sorted(excluded))
    assert set().union(*map(set,parts.excluded_by_reason.values()))==excluded
    assert parts.receipt.role_evidence_sha256==evidence.role_evidence_sha256
    assert temporal_dev_receipt_from_json(temporal_dev_receipt_json(parts.receipt))==parts.receipt
    kwargs=dict(development_csv=development,plan=plan,expected_development_sha256=sha256(development),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256)
    assert verify_temporal_dev_receipt(parts.receipt,expected_receipt_sha256=parts.receipt.receipt_sha256,**kwargs).receipt==parts.receipt
    assert validate_temporal_development_body(development,plan,descriptor,metadata,parts.receipt,
        expected_metadata_sha256=metadata.metadata_sha256,expected_dev_receipt_sha256=parts.receipt.receipt_sha256) is None
    # A newly plausible embargo is still a different plan, not permission to
    # silently repartition the admitted DEV.
    from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions,TemporalPartitionRejected
    alternate=type(plan).model_validate({**plan.model_dump(mode='json'),'embargo_days':3})
    with pytest.raises(TemporalPartitionRejected,match='temporal_partition_plan_identity_mismatch'):
        materialize_temporal_dev_partitions(development,alternate,expected_development_sha256=sha256(development),
            expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
            role_evidence_sha256=evidence.role_evidence_sha256)
    forged=replace(parts.receipt,excluded=replace(parts.receipt.excluded,membership_sha256='b'*64))
    with pytest.raises(ValueError):
        verify_temporal_dev_receipt(forged,expected_receipt_sha256=forged.receipt_sha256,**kwargs)
    held=_csv(_fixture_records(100,110))
    with contextmanager(_judge_fixture)(tmp_path,descriptor,plan,metadata,development,parts,held) as (opened,binding):
        # No prediction values or held rows are returned by this pure boundary gate.
        assert validate_temporal_final_body(development,opened,plan,descriptor,metadata,parts.receipt,binding,
            **_gate_options(metadata,parts,binding)) is None
        with pytest.raises(TemporalSourceGateRejected):
            validate_temporal_final_body(development,opened,plan,descriptor,metadata,forged,binding,
                **_gate_options(metadata,parts,binding))
    assert _ids(parts.frozen_search_csv).isdisjoint(_ids(held))


@pytest.mark.parametrize('changes,expected', [
    ({4:{'x_published':_day(5)}},'temporal_partition_feature_unavailable_at_origin'),
    ({18:{'label_published':'03/04/2030'}},'temporal_partition_invalid_clock'),
    ({18:{'label_published':_day(17)}},'temporal_partition_premature_label_clock'),
    ({94:{'origin':_day(100),'settled':_day(101),'label_published':_day(102)}},'temporal_partition_development_crosses_final'),
])
def test_temporal_development_future_feature_ambiguous_clock_and_premature_labels(changes,expected):
    from harness.model_lab.declarative_temporal_partition import TemporalPartitionRejected
    descriptor,plan,evidence_sha=_planned_fixture()
    with pytest.raises(TemporalPartitionRejected) as caught:
        _parts(descriptor,plan,evidence_sha,_fixture_records(0,95,dev=True,changes=changes))
    assert caught.value.code==expected and _CANARY not in str(caught.value)


def test_temporal_identical_source_metadata_is_rejected_without_body():
    from harness.model_lab.declarative_temporal_source import validate_temporal_source_metadata,TemporalSourceGateRejected
    descriptor,plan,_=_planned_fixture();_,options=_sources(descriptor,plan)
    with pytest.raises(TemporalSourceGateRejected):
        validate_temporal_source_metadata(descriptor,plan,**{**options,'final_source':options['development_source'],
            'final_normalization':options['development_normalization'],
            'expected_final_source_binding_sha256':options['development_source'].binding_sha256})


@pytest.mark.parametrize('changes,expected', [
    ({103:{'obs_id':f'{_CANARY}007.'}},'temporal_source_population_overlap'),
    ({103:{'origin':_day(110),'settled':_day(111),'label_published':_day(112)}},'temporal_source_final_boundary'),
    ({103:{'label_published':_day(115)}},'temporal_source_final_maturity'),
    ({103:{'x_published':_day(104)}},'temporal_source_feature_unavailable'),
    ({103:{'origin':'03/04/2030'}},'temporal_source_clock_invalid'),
    ({103:{'settled':_day(102)}},'temporal_source_clock_order_invalid'),
])
def test_temporal_reserved_fixture_final_rejects_overlap_late_maturity_and_feature(tmp_path,changes,expected):
    from contextlib import contextmanager
    from harness.model_lab.declarative_temporal_source import validate_temporal_final_body,TemporalSourceGateRejected
    descriptor,plan,evidence_sha=_planned_fixture();metadata,_=_sources(descriptor,plan)
    development,parts=_parts(descriptor,plan,evidence_sha,_fixture_records(0,95,dev=True))
    held=_csv(_fixture_records(100,110,changes=changes))
    with contextmanager(_judge_fixture)(tmp_path,descriptor,plan,metadata,development,parts,held) as (opened,binding):
        with pytest.raises(TemporalSourceGateRejected) as caught:
            validate_temporal_final_body(development,opened,plan,descriptor,metadata,parts.receipt,binding,
                **_gate_options(metadata,parts,binding))
        assert caught.value.code==expected and _CANARY not in str(caught.value)
