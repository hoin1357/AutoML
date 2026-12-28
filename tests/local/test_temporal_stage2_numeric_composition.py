"""Invented temporal Search/method composition, independent of HTTP launch.

Actual Search estimators and app-generated method/Search/freeze-choice wire
contracts are exercised on evaluator-shaped Search-only release bytes. The
initial pre-body planning mailbox is actual app code with a fixture response;
subsequent packets are decoded here using explicitly scripted test answers.
Not a provider run, official assessment, Confirmation or Final score.
"""
import json
from dataclasses import replace

import pytest

from harness._artifact_io import json_bytes,sha256
from harness.contracts.common import canonical_sha256
from test_temporal_stage1_fixture_composition import _approved_temporal_plan,_fixture_records,_parts,_CANARY,_GOAL
from test_studio_temporal_fixture_e2e import _research_reply

pytestmark=pytest.mark.local_contract


def test_temporal_numeric_measured_search_and_exact_selected_freeze_intent(tmp_path):
    from harness.model_lab.declarative_temporal_numeric import (TemporalSearchRelease,measure_temporal_search,
        measure_temporal_baseline,validate_temporal_search_release)
    from harness.model_lab.declarative_temporal_research import (build_temporal_method_packet,decode_temporal_method_proposal,
        build_temporal_search_packet,decode_temporal_search_turn,build_temporal_freeze_packet,decode_temporal_choice)
    descriptor,evidence=_approved_temporal_plan(tmp_path);plan=evidence.proposal.plan
    _,parts=_parts(descriptor,plan,evidence.role_evidence_sha256,_fixture_records(0,95,dev=True))
    release=TemporalSearchRelease(parts.receipt,parts.folds,parts.frozen_search_csv,parts.frozen_search_indices)
    authority=sha256(b'invented inactive research authority')
    history=[]
    def reply(packet):
        context=packet.role_context
        assert all(_CANARY not in text for _,text in context.messages)
        request={'schema_name':context.schema_name,'schema_json':context.schema_json,'messages':context.messages}
        answer=_research_reply(request,history);history.append(context.schema_name)
        return json.dumps(answer,ensure_ascii=False)

    method_packet=build_temporal_method_packet(plan=plan,descriptor=descriptor,accepted_goal=_GOAL,
        expected_plan_sha256=plan.plan_sha256,expected_research_authority_sha256=authority)
    method_result=decode_temporal_method_proposal(method_packet,reply(method_packet))
    assert method_result.action=='register' and method_result.method is not None
    method=method_result.method
    pins=dict(expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
        expected_method_sha256=method.method_sha256,expected_authority_sha256=authority)
    measurements=[]
    for i in range(3):
        packet=build_temporal_search_packet(plan=plan,descriptor=descriptor,method=method,accepted_goal=_GOAL,
            measurements=tuple(measurements),expected_receipt_sha256=parts.receipt.receipt_sha256,
            expected_research_authority_sha256=authority,remaining_turns=3-i)
        answer=reply(packet);turn,experiment=decode_temporal_search_turn(packet,answer,plan=plan,method=method)
        if turn.action=='finish_search_for_assessment':
            assert i==2 and experiment is None
            # This fixture commitment only drives the inactive app packet; no
            # claim of an actual accepted downstream provider/relay exists.
            finish_pin=canonical_sha256({'synthetic_test_finish':json.loads(answer),'context':packet.digest()})
            break
        action=json_bytes({'action':turn.action,'experiment':experiment})
        measured=(measure_temporal_search if turn.action=='submit_candidate' else measure_temporal_baseline)(
            action,release,plan,method,**pins)
        assert measured.official_evaluation is False
        assert measured.training_sha256==parts.receipt.frozen_search.csv_sha256
        assert measured.training_membership_sha256==parts.receipt.frozen_search.membership_sha256
        assert [(f.training_rows,f.validation_rows) for f in measured.fold_scores]==[
            (len(f.training_indices),len(f.validation_indices)) for f in parts.folds]
        measurements.append(measured)
    assert len(measurements)==2 and measurements[0].mean_score<measurements[1].mean_score
    assert measurements[0].mean_score>=0
    # Invalid private release must fail before any estimator fit. No C bytes
    # may be substituted for an admitted validation population.
    substituted=replace(release,folds=(replace(release.folds[0],validation_csv=parts.confirmation_csv),*release.folds[1:]))
    with pytest.raises(ValueError):validate_temporal_search_release(substituted,plan,method,**pins)
    freeze=build_temporal_freeze_packet(plan=plan,descriptor=descriptor,method=method,accepted_goal=_GOAL,
        measurements=tuple(measurements),expected_receipt_sha256=parts.receipt.receipt_sha256,
        expected_research_authority_sha256=authority,search_finish_evidence_sha256=finish_pin)
    choice=decode_temporal_choice(freeze,reply(freeze))
    assert choice['decision']['action']=='freeze_for_confirmation'
    assert choice['decision']['candidate_id']==measurements[0].selection_id and choice['decision']['baseline_id']==measurements[1].selection_id
    assert all(not value.official_evaluation for value in measurements)

    # Actual frozen model and exact target-only baseline fitted on the union
    # of measured Search populations, never on Confirmation or held rows.
    from harness.model_lab.declarative_temporal_contracts import TemporalFrozenTrainingBinding
    from harness.model_lab.declarative_temporal_frozen import (fit_temporal_frozen,freeze_temporal_baseline,
        predict_temporal_frozen,predict_temporal_baseline,read_temporal_frozen_manifest)
    from statistics import median
    common=dict(source_sha256=parts.receipt.development_sha256,training_sha256=parts.receipt.frozen_search.csv_sha256,
        training_membership_sha256=parts.receipt.frozen_search.membership_sha256,training_rows=parts.receipt.frozen_search.rows,
        plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256,dev_receipt_sha256=parts.receipt.receipt_sha256,
        authority_sha256=authority,method_sha256=method.method_sha256,search_evidence_sha256=finish_pin,
        freeze_choice_sha256=canonical_sha256(choice),candidate_id=measurements[0].selection_id,
        baseline_id=measurements[1].selection_id)
    candidate=TemporalFrozenTrainingBinding(**common,engine_sha256=measurements[0].engine_sha256,
        experiment_sha256=measurements[0].experiment_sha256,measurement_sha256=measurements[0].measurement_sha256,
        artifact_kind='candidate')
    baseline=TemporalFrozenTrainingBinding(**common,engine_sha256=measurements[1].engine_sha256,
        experiment_sha256=measurements[1].experiment_sha256,measurement_sha256=measurements[1].measurement_sha256,
        artifact_kind='baseline')
    frozen_model=fit_temporal_frozen(release,plan,method,measurements[0],candidate)
    frozen_baseline=freeze_temporal_baseline(release,plan,method,measurements[1],baseline)
    info=read_temporal_frozen_manifest(frozen_model,sha256(frozen_model),candidate)
    assert info['feature_cols']==['x'] and info['training_rows']==parts.receipt.frozen_search.rows
    replay=predict_temporal_frozen(frozen_model,sha256(frozen_model),candidate,b'x\n120\n121\n')
    assert list(replay)==pytest.approx([241,243],abs=1)
    expected_median=median(2*i+1 for i in parts.frozen_search_indices)
    assert list(predict_temporal_baseline(frozen_baseline,sha256(frozen_baseline),baseline,2))==[expected_median]*2
    with pytest.raises(ValueError):predict_temporal_frozen(frozen_model,sha256(frozen_model),candidate,b'x,y\n120,241\n')
    with pytest.raises(ValueError):fit_temporal_frozen(release,plan,method,measurements[0],
        replace(candidate,training_membership_sha256='0'*64))
