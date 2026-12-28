"""Synthetic temporal metadata/one-use commitment tests, no real evaluation."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from harness._artifact_io import sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyLedger,CustodyContext,FrozenEvaluation
from harness.model_lab import referee
from harness.model_lab.declarative_temporal_contracts import (
    TemporalPlanningAuthority,TemporalHostAuthority,TemporalScopeLock,TemporalClaimedHost,
    TemporalFrozenTrainingBinding,TemporalJudgeManifest,TemporalFinalBinding,
    TemporalConfirmationReceipt,TemporalFinalReceipt,
    temporal_authority_json,temporal_authority_from_json,register_temporal,claim_temporal,
    verify_temporal_claim,temporal_claimed_for_publication,temporal_public_status,
    temporal_manifest_json,temporal_manifest_from_json,verify_temporal_manifest,
    temporal_training_binding_json,temporal_training_binding_from_json,
    temporal_final_binding_json,temporal_final_binding_from_json,
    build_temporal_confirmation_receipt,verify_temporal_confirmation_receipt,
    build_temporal_final_receipt,verify_temporal_final_receipt,
    temporal_confirmation_receipt_json,temporal_confirmation_receipt_from_json,
    temporal_final_receipt_json,temporal_final_receipt_from_json,
)
from harness.model_lab.declarative_temporal_method import TemporalResearchMethod
from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor,verify_temporal_admission_evidence
from harness.model_lab.declarative_temporal_receipt import bind_temporal_final_source
from harness.source_intake_reservation import ApprovedSource,SourceIntakeLedger

from test_declarative_temporal_evidence import _relay_packet
from test_temporal_stage1_fixture_composition import _descriptor_doc,_plan_doc,_fixture_records,_csv


_GOAL="Compare invented later outcome from available information."


def _case(tmp_path,*,role_model=None):
    tmp_path.chmod(0o700)
    intake=SourceIntakeLedger.initialize(tmp_path/"intake.sqlite")
    confirmation=CustodyLedger.initialize(tmp_path/"confirmation.sqlite")
    final=CustodyLedger.initialize(tmp_path/"final.sqlite")
    registry=AssessmentHostRegistry.initialize(tmp_path/"registry.sqlite",intake_ledger=intake,
                                                 confirmation_ledger=confirmation,final_ledger=final)
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    development_source=ApprovedSource("synthetic:temporal-family","synthetic:edition",
        ("synthetic:known-alias",),"https://example.invalid/dev.csv",descriptor.descriptor_sha256,
        sha256(b"invented normalization"))
    final_source=replace(development_source,locator="https://example.invalid/final.csv")
    planning=TemporalPlanningAuthority(development_source.binding_sha256,final_source.binding_sha256,
        descriptor.descriptor_sha256,canonical_sha256(_GOAL),canonical_sha256({"goal":_GOAL}),
        "gpt-6.2-astra","ultra",24,1800,100_000)
    packet=_relay_packet(descriptor_doc=descriptor.model_dump(mode="json"),accepted_goal=_GOAL,
        authority=planning.planning_authority_sha256,model=role_model or planning.model,effort=planning.effort,
        raw_response=json.dumps({"action":"propose","plan":_plan_doc(),"reason":"Invented explicit clock plan."}))
    evidence=verify_temporal_admission_evidence(**packet)
    plan=evidence.proposal.plan
    dev=_csv(_fixture_records(0,95))
    parts=materialize_temporal_dev_partitions(dev,plan,expected_development_sha256=sha256(dev),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256)
    held=_csv(_fixture_records(100,110))
    source_receipt=intake.commit(final_source,intake.reserve(final_source),retrieved_locator=final_source.locator,
        raw_sha256=sha256(held),normalized_sha256=sha256(held),custody_artifact_sha256=sha256(b"invented envelope"))
    bound=bind_temporal_final_source(parts.receipt,plan,expected_dev_receipt_sha256=parts.receipt.receipt_sha256,
        expected_plan_sha256=plan.plan_sha256,development_source=development_source,
        development_raw_sha256=sha256(dev),final_receipt=source_receipt,holdout_alias_digests=())
    authority=TemporalHostAuthority("1"*32,"2"*32,sha256(dev),planning.approved_scope_sha256,
        parts.receipt,bound,intake.store_id,confirmation.store_id,final.store_id,planning,
        TemporalScopeLock.from_plan_descriptor(plan=plan,descriptor=descriptor),1,5.0)
    return registry,authority,packet


def _register(registry,authority,packet,**overrides):
    values={key:packet[key] for key in ("descriptor","accepted_goal","previous_validation_error",
                                      "request_json","response_json","diagnostic_json")}
    values.update(expected_authority_sha256=authority.authority_sha256,
        expected_planning_authority_sha256=authority.planning.planning_authority_sha256,
        observed_admission_calls=authority.admission_calls,observed_admission_elapsed_seconds=authority.admission_elapsed_seconds)
    values.update(overrides)
    return register_temporal(registry,authority,**values)


def _claim(registry,authority,handle,**overrides):
    args=dict(draft_id=authority.draft_id,project_id=authority.project_id,
        development_sha256=authority.development_sha256,approved_scope_sha256=authority.approved_scope_sha256)
    args.update(overrides)
    return claim_temporal(registry,handle,**args)


def _manifest(authority,*,comparator=True):
    receipt=authority.dev_receipt
    method=TemporalResearchMethod.model_validate({"schema_version":"temporal-research-method.v1",
        "metric_id":"mae","comparison_rule_id":"constant_mean" if comparator else None,
        "criterion_mode":"named_baseline_gain" if comparator else "absolute",
        "max_score":None if comparator else 5.0,"min_gain":1.0 if comparator else None,"seed":1})
    candidate_experiment=canonical_sha256({"estimator_id":"invented numeric artifact"})
    baseline_experiment=canonical_sha256({"rule_id":"constant_mean"})
    def selection(kind,experiment):
        return ("temporal-candidate-" if kind=="model" else "temporal-baseline-")+canonical_sha256({
            "measurement_kind":kind,"plan_sha256":authority.plan_sha256,"method_sha256":method.method_sha256,
            "dev_receipt_sha256":receipt.receipt_sha256,"experiment_sha256":experiment})[:24]
    candidate_id=selection("model",candidate_experiment)
    baseline_id=selection("baseline",baseline_experiment) if comparator else None
    common=dict(source_sha256=receipt.development_sha256,training_sha256=receipt.frozen_search.csv_sha256,
        training_membership_sha256=receipt.frozen_search.membership_sha256,training_rows=receipt.frozen_search.rows,
        plan_sha256=receipt.plan_sha256,descriptor_sha256=receipt.descriptor_sha256,
        role_evidence_sha256=receipt.role_evidence_sha256,dev_receipt_sha256=receipt.receipt_sha256,
        authority_sha256=authority.authority_sha256,method_sha256=method.method_sha256,
        search_evidence_sha256=sha256(b"invented measured search"),engine_sha256=referee._engine_digest(),
        freeze_choice_sha256=sha256(b"invented explicit fixture freeze choice"),candidate_id=candidate_id,baseline_id=baseline_id)
    model=TemporalFrozenTrainingBinding(**common,experiment_sha256=candidate_experiment,
        measurement_sha256=sha256(b"invented candidate measurement commitment"),artifact_kind="candidate")
    baseline=TemporalFrozenTrainingBinding(**common,experiment_sha256=baseline_experiment,
        measurement_sha256=sha256(b"invented baseline measurement commitment"),artifact_kind="baseline") if comparator else None
    model_bytes=b"invented inert artifact commitment"
    baseline_bytes=b"invented inert comparator commitment" if comparator else None
    source=authority.receipt.source
    manifest=TemporalJudgeManifest(authority.authority_sha256,authority.final_binding.binding_sha256,
        receipt.receipt_sha256,authority.plan_sha256,method.method_sha256,model,sha256(model_bytes),baseline,
        sha256(baseline_bytes) if comparator else None,method.comparison_rule_id,
        receipt.confirmation.csv_sha256,receipt.confirmation.rows,authority.holdout_sha256,authority.holdout_alias_digests,
        source.family,source.edition,source.aliases,authority.intake_store_id,authority.confirmation_store_id,
        authority.final_store_id)
    return manifest,method,model_bytes,baseline_bytes


def _binding(manifest,authority,c):
    return TemporalFinalBinding(manifest.digest(),authority.authority_sha256,manifest.final_source_binding_sha256,
        manifest.dev_receipt_sha256,manifest.plan_sha256,manifest.method_sha256,c.receipt_sha256,
        sha256(b"invented prefinal packet"),sha256(b"invented prefinal choice"),
        sha256(b"invented prefinal relay"),manifest.candidate_id,manifest.baseline_id,authority.model,authority.effort)


def test_exact_temporal_registration_claim_and_restart_metadata_only(tmp_path):
    registry,authority,packet=_case(tmp_path)
    assert temporal_authority_from_json(temporal_authority_json(authority))==authority
    assert authority.max_calls==23 and authority.max_seconds==1795
    public=_register(registry,authority,packet)
    handle=public["handle"]
    assert public["status"]=="registered" and public["capabilities"]["fixture_only"] is True
    assert public["capabilities"]["official_evaluation_authorized"] is False
    assert authority.holdout_sha256 not in json.dumps(public)
    with pytest.raises(ValueError):_register(registry,authority,packet)
    with pytest.raises(ValueError):_claim(registry,authority,handle,development_sha256=authority.holdout_sha256)
    assert temporal_public_status(registry,handle)["status"]=="registered"
    claim=_claim(registry,authority,handle)
    assert type(claim) is TemporalClaimedHost and claim.authority==authority
    assert claim.verify_source()==authority.receipt.receipt_sha256
    with pytest.raises(ValueError):_claim(registry,authority,handle)
    intake,confirmation,final=registry._ledgers()
    reopened=AssessmentHostRegistry(registry.path,registry.store_id,intake_ledger=intake,
                                    confirmation_ledger=confirmation,final_ledger=final)
    assert verify_temporal_claim(reopened,handle,claim.claim_id,authority.authority_sha256)==authority
    assert temporal_claimed_for_publication(reopened,authority.project_id).authority==authority


def test_temporal_authority_wrong_role_budget_and_nonfixture_fail(tmp_path):
    registry,authority,packet=_case(tmp_path,role_model="wrong-model")
    with pytest.raises(ValueError):_register(registry,authority,packet)
    with pytest.raises(ValueError):replace(authority,fixture_only=False)
    with pytest.raises(ValueError):replace(authority,admission_elapsed_seconds=1800)
    with pytest.raises(ValueError):_register(registry,authority,packet,observed_admission_calls=2)
    with registry._transaction(False) as db:
        assert db.execute("SELECT COUNT(*) FROM authorities").fetchone()==(0,)


def test_concurrent_temporal_register_and_claim_one_use(tmp_path):
    registry,authority,packet=_case(tmp_path)
    def attempt_register():
        try:return _register(registry,authority,packet)
        except ValueError:return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        registrations=list(pool.map(lambda _:attempt_register(),range(2)))
    winners=[item for item in registrations if item is not None]
    assert len(winners)==1
    handle=winners[0]["handle"]
    def attempt_claim():
        try:return _claim(registry,authority,handle)
        except ValueError:return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims=list(pool.map(lambda _:attempt_claim(),range(2)))
    assert sum(item is not None for item in claims)==1


@pytest.mark.parametrize("comparator",[True,False])
def test_manifest_exact_frozen_bindings_and_committed_confirmation_final_receipts(tmp_path,comparator):
    registry,authority,packet=_case(tmp_path)
    claim=_claim(registry,authority,_register(registry,authority,packet)["handle"])
    manifest,method,model,baseline=_manifest(authority,comparator=comparator)
    assert temporal_training_binding_from_json(temporal_training_binding_json(manifest.model_binding))==manifest.model_binding
    assert temporal_manifest_from_json(temporal_manifest_json(manifest))==manifest
    assert verify_temporal_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
                                   model_bytes=model,baseline_bytes=baseline)==manifest.digest()
    with pytest.raises(ValueError):
        verify_temporal_manifest(manifest,authority=authority,method=method,expected_manifest_sha256=manifest.digest(),
                                 model_bytes=b"changed",baseline_bytes=baseline)
    ledger=claim.confirmation_ledger
    score,base=1.0,4.0 if comparator else None
    confirmation=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=ledger,
        rows=manifest.confirmation_rows,score=score,baseline_score=base)
    assert type(confirmation) is TemporalConfirmationReceipt and confirmation.passed
    assert temporal_confirmation_receipt_from_json(temporal_confirmation_receipt_json(confirmation))==confirmation
    with pytest.raises(ValueError):
        verify_temporal_confirmation_receipt(confirmation,manifest=manifest,method=method,
            confirmation_ledger=ledger,expected_receipt_sha256=confirmation.receipt_sha256)
    frozen_c=manifest.frozen("confirmation",manifest.digest())
    ledger.finish(frozen_c,ledger.reserve(frozen_c),result_sha256=confirmation.receipt_sha256)
    assert verify_temporal_confirmation_receipt(confirmation,manifest=manifest,method=method,
        confirmation_ledger=ledger,expected_receipt_sha256=confirmation.receipt_sha256)==confirmation.receipt_sha256
    binding=_binding(manifest,authority,confirmation)
    assert temporal_final_binding_from_json(temporal_final_binding_json(binding))==binding
    result=build_temporal_final_receipt(manifest,binding,method,authority=authority,custody=claim.custody,
        confirmation_ledger=ledger,confirmation_receipt=confirmation,rows=10,score=2.,baseline_score=base)
    assert type(result) is TemporalFinalReceipt and result.passed and result.official_evaluation is False
    assert temporal_final_receipt_from_json(temporal_final_receipt_json(result))==result
    kwargs=dict(manifest=manifest,binding=binding,method=method,authority=authority,custody=claim.custody,
                confirmation_ledger=ledger,confirmation_receipt=confirmation,expected_receipt_sha256=result.receipt_sha256)
    with pytest.raises(ValueError):verify_temporal_final_receipt(result,**kwargs)
    frozen_final=binding.frozen(manifest)
    final_ledger=claim.custody.ledger
    final_ledger.finish(frozen_final,final_ledger.reserve(frozen_final),result_sha256=result.receipt_sha256)
    assert verify_temporal_final_receipt(result,**kwargs)==result.receipt_sha256
    with pytest.raises(ValueError):final_ledger.reserve(frozen_final)
    with pytest.raises(ValueError):
        verify_temporal_final_receipt(result,**{**kwargs,"binding":replace(binding,prefinal_choice_sha256="b"*64)})


def test_failed_committed_confirmation_cannot_construct_final(tmp_path):
    registry,authority,packet=_case(tmp_path)
    claim=_claim(registry,authority,_register(registry,authority,packet)["handle"])
    manifest,method,_,_=_manifest(authority)
    ledger=claim.confirmation_ledger
    failed=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=ledger,
        rows=manifest.confirmation_rows,score=5.,baseline_score=4.)
    assert not failed.passed
    frozen_c=manifest.frozen("confirmation",manifest.digest())
    ledger.finish(frozen_c,ledger.reserve(frozen_c),result_sha256=failed.receipt_sha256)
    with pytest.raises(ValueError):
        build_temporal_final_receipt(manifest,_binding(manifest,authority,failed),method,authority=authority,
            custody=claim.custody,confirmation_ledger=ledger,confirmation_receipt=failed,
            rows=10,score=1.,baseline_score=4.)


def test_prior_registered_separate_source_alias_blocks_temporal(tmp_path):
    registry,authority,packet=_case(tmp_path)
    intake,_,final=registry._ledgers()
    separate=ApprovedSource("synthetic:prior","synthetic:prior-edition",(),
        "https://example.invalid/other.csv",authority.descriptor_sha256,sha256(b"other normalization"))
    other_digest=sha256(b"other synthetic held body")
    source_receipt=intake.commit(separate,intake.reserve(separate),retrieved_locator=separate.locator,
        raw_sha256=other_digest,normalized_sha256=other_digest,custody_artifact_sha256=sha256(b"other envelope"))
    # A known alternative held digest in a prior v1 registered project
    # need not be in the source content index or evaluator ledger yet.
    custody=CustodyContext(final,separate.family,separate.edition,separate.aliases,
        (authority.dev_receipt.frozen_search.csv_sha256,))
    unrelated_dev=sha256(b"other synthetic development")
    registry.register(receipt=source_receipt,custody=custody,draft_id="3"*32,project_id="4"*32,
        upload_sha256=unrelated_dev,development_sha256=unrelated_dev,
        approved_scope_sha256=authority.approved_scope_sha256,model=authority.model,effort=authority.effort,
        max_calls=24,max_seconds=1800,max_response_bytes=100_000,final_capable=True)
    with pytest.raises(ValueError,match="Existing host authority"):
        _register(registry,authority,packet)


def test_claim_refuses_fresh_evaluation_identity_appearing_after_registration(tmp_path):
    registry,authority,packet=_case(tmp_path)
    handle=_register(registry,authority,packet)["handle"]
    frozen=FrozenEvaluation("synthetic:other-evaluation","synthetic:edition",(),
        authority.dev_receipt.confirmation.csv_sha256,sha256(b"other manifest"),sha256(b"other recipe"),
        sha256(b"other candidate"),sha256(b"other model"))
    registry._final.reserve(frozen)
    with pytest.raises(ValueError,match="Existing evaluation identity"):
        _claim(registry,authority,handle)
    assert temporal_public_status(registry,handle)["status"]=="registered"


def test_manifest_rehash_cannot_override_exact_search_union_or_confirmation_population(tmp_path):
    _,authority,_=_case(tmp_path)
    manifest,method,model,baseline=_manifest(authority)
    wrong_model=replace(manifest.model_binding,training_sha256=sha256(b"wrong training snapshot"))
    wrong_baseline=replace(manifest.baseline_binding,training_sha256=wrong_model.training_sha256)
    forged=replace(manifest,model_binding=wrong_model,baseline_binding=wrong_baseline)
    with pytest.raises(ValueError,match="Search membership"):
        verify_temporal_manifest(forged,authority=authority,method=method,expected_manifest_sha256=forged.digest(),
            model_bytes=model,baseline_bytes=baseline)
    changed=replace(manifest,confirmation_rows=manifest.confirmation_rows+1)
    with pytest.raises(ValueError):
        verify_temporal_manifest(changed,authority=authority,method=method,expected_manifest_sha256=changed.digest(),
            model_bytes=model,baseline_bytes=baseline)
    with pytest.raises(ValueError):
        replace(manifest.model_binding,candidate_id="temporal-candidate-"+"0"*24)
