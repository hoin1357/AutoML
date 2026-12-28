"""Invented archive commitments and mixed-version registry regression only."""
from dataclasses import replace
import json

import pytest

from harness._artifact_io import sha256
from harness.assessment_host import AssessmentHostAuthority,AssessmentHostRegistry,_authority_json
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext,FrozenEvaluation,LedgerState
from harness.source_intake_reservation import ApprovedSource
from harness.model_lab.declarative_archive_contracts import (
    ArchiveHostAuthority,ArchiveScopeLock,ArchiveFrozenTrainingBinding,ArchiveJudgeManifest,ArchiveFinalBinding,
    archive_authority_json,archive_authority_from_json,register_archive,claim_archive,verify_archive_claim,
    archive_claimed_for_publication,archive_public_status,verify_archive_manifest,verify_archive_training_binding,
    build_archive_confirmation_receipt,verify_archive_confirmation_receipt,
    build_archive_final_receipt,verify_archive_final_receipt,
    archive_final_receipt_json,archive_final_receipt_from_json,
)
from harness.model_lab.declarative_archive_receipt import (
    ArchiveSourceReceipt,archive_partition_receipt_json,archive_partition_receipt_from_json,
    archive_source_receipt_json,archive_source_receipt_from_json,verify_archive_source_receipt,
)
from harness.model_lab.declarative_archive_source import materialize_archive_partitions
from harness.model_lab.declarative_source_intake import normalize_development_csv
from test_app_archive_evaluator_process import _case as planning_case
from test_app_evaluator_process import provision


def _archive(registry,tmp_path,*,actual=False,clock_format="iso-day",project_id="1"*32):
    role=tmp_path/"archive-role"
    role.mkdir()
    case,plan,raw=planning_case(role,actual=actual,clock_format=clock_format)
    normalized=normalize_development_csv(raw,case["normalization"])
    parts=materialize_archive_partitions(normalized,plan,case["descriptor"],
        expected_source_sha256=sha256(normalized),expected_plan_sha256=plan.plan_sha256,
        descriptor_sha256=case["descriptor"].descriptor_sha256,role_evidence_sha256=case["expected_role_evidence_sha256"])
    intake,confirmation,final=registry._ledgers()
    source=case["source"]
    attempt=intake.reserve_combined(source,plan_sha256=plan.plan_sha256,role_evidence_sha256=case["expected_role_evidence_sha256"])
    original=intake.commit_combined(source,attempt,retrieved_locator=source.locator,raw_sha256=sha256(raw),
        normalized_sha256=sha256(normalized),custody_artifact_sha256=sha256(b"invented archive envelope"),
        derivation=parts.derivation)
    receipt=ArchiveSourceReceipt(original,parts.receipt,tuple(sorted({original.raw_sha256,original.normalized_sha256})))
    a=ArchiveHostAuthority(draft_id=project_id,project_id=project_id,development_sha256=receipt.development_sha256,
        approved_scope_sha256=case["planning"].approved_scope_sha256,receipt=receipt,intake_store_id=intake.store_id,
        confirmation_store_id=confirmation.store_id,final_store_id=final.store_id,planning=case["planning"],
        scope_lock=ArchiveScopeLock.from_plan_descriptor(plan=plan,descriptor=case["descriptor"]),
        admission_calls=case["observed_admission_calls"],admission_elapsed_seconds=case["observed_admission_elapsed_seconds"],
        fixture_only=not actual)
    args={key:case[key] for key in ("descriptor","accepted_goal","previous_validation_error","request_json",
        "response_json","diagnostic_json","observed_admission_calls","observed_admission_elapsed_seconds",
        "expected_planning_authority_sha256")}
    args["expected_authority_sha256"]=a.authority_sha256
    return a,args,parts


def _claim(registry,a,handle):
    return claim_archive(registry,handle,draft_id=a.draft_id,project_id=a.project_id,
        development_sha256=a.development_sha256,approved_scope_sha256=a.approved_scope_sha256)


def test_archive_source_receipt_commitments_and_metadata_restart(tmp_path):
    root,registry,*_=provision(tmp_path)
    a,args,p=_archive(registry,tmp_path)
    assert p.receipt.full_source.rows==120 and p.receipt.full_development.rows==100 and p.receipt.final.rows==20
    assert p.receipt.full_source.csv_sha256==a.receipt.normalized_sha256
    assert a.receipt.receipt_sha256!=a.receipt.underlying_receipt_sha256
    encoded=archive_partition_receipt_json(p.receipt)
    assert archive_partition_receipt_from_json(encoded)==p.receipt
    for forbidden in (b"label_available_on_col",b"target_on_col",b"embargo_days",b"evaluation_cutoff"):
        assert forbidden not in encoded
    assert archive_source_receipt_from_json(archive_source_receipt_json(a.receipt))==a.receipt
    assert archive_authority_from_json(archive_authority_json(a))==a
    handle=register_archive(registry,a,**args)["handle"]
    with registry._transaction(False) as db:
        assert db.execute("SELECT source_receipt FROM authorities WHERE handle=?",(handle,)).fetchone()==(
            a.receipt.underlying_receipt_sha256,)
    with pytest.raises(ValueError):register_archive(registry,a,**args)
    claim=_claim(registry,a,handle)
    assert claim.verify_source()==a.receipt.receipt_sha256
    with pytest.raises(ValueError):_claim(registry,a,handle)
    intake,confirmation,final=registry._ledgers()
    restarted=AssessmentHostRegistry(registry.path,registry.store_id,intake_ledger=intake,confirmation_ledger=confirmation,final_ledger=final)
    assert archive_public_status(restarted,handle)["status"]=="claimed"
    assert verify_archive_claim(restarted,handle,claim.claim_id,a.authority_sha256)==a
    assert archive_claimed_for_publication(restarted,a.project_id).authority==a


def _old_v1(registry):
    intake,_,final=registry._ledgers()
    source=ApprovedSource("synthetic:old-family","synthetic:edition",(),
        "https://example.invalid/old.csv",sha256(b"old descriptor"),sha256(b"old normalization"))
    dev=b"x,y\n1,2\n";held=b"x,y\n3,4\n";held_sha=sha256(held)
    receipt=intake.commit(source,intake.reserve(source),retrieved_locator=source.locator,raw_sha256=held_sha,
        normalized_sha256=held_sha,custody_artifact_sha256=sha256(b"old synthetic envelope"))
    before=AssessmentHostAuthority("a"*32,"a"*32,sha256(dev),sha256(dev),sha256(b"old scope"),receipt,(),
        intake.store_id,registry._confirmation.store_id,final.store_id,"gpt-6.2-astra","ultra",24,1800,100_000,True)
    custody=CustodyContext(final,source.family,source.edition,source.aliases)
    handle=registry.register(receipt=receipt,custody=custody,draft_id=before.draft_id,project_id=before.project_id,
        upload_sha256=before.upload_sha256,development_sha256=before.development_sha256,
        approved_scope_sha256=before.approved_scope_sha256,model=before.model,effort=before.effort,
        max_calls=before.max_calls,max_seconds=before.max_seconds,max_response_bytes=before.max_response_bytes,
        final_capable=True)["handle"]
    claim=registry.claim(handle,draft_id=before.draft_id,project_id=before.project_id,upload_bytes=dev,
                         approved_scope_sha256=before.approved_scope_sha256)
    # Simulate only the committed result identity in this metadata regression;
    # separate full HTTP tests verify actual invented model/receipt execution.
    frozen=FrozenEvaluation(source.family,source.edition,source.aliases,held_sha,sha256(b"old manifest"),
        sha256(b"old recipe"),sha256(b"old candidate"),sha256(b"old model"))
    result=sha256(b"invented old committed result identity")
    final.finish(frozen,final.reserve(frozen),result_sha256=result)
    return before,claim,frozen,result


def _unrelated_v2(registry):
    from harness.combined_assessment_authority import CombinedPlanningAuthority,CombinedAssessmentHostAuthority,CombinedScopeLock
    from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor,verify_combined_admission_evidence
    from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
    from test_declarative_combined_plan import descriptor
    from test_declarative_combined_evidence import _relay_packet
    doc=descriptor(columns=[{"name":"x","data_type":"number","role":"input","unit":None},
        {"name":"label","data_type":"integer","role":"outcome","unit":None}],documented_grain_keys=[],documented_group_keys=[])
    typed=CombinedPublisherDescriptor.model_validate(doc)
    source=ApprovedSource("synthetic:next-combined","synthetic:edition",(),
        "https://example.invalid/next-combined.csv",typed.descriptor_sha256,sha256(b"other normalization"))
    goal="Compare invented independent observations."
    planning=CombinedPlanningAuthority(source.binding_sha256,typed.descriptor_sha256,canonical_sha256(goal),
        sha256(b"other scope"),"gpt-6.2-astra","ultra",24,1800,100_000)
    packet=_relay_packet(descriptor_doc=doc,accepted_goal=goal,authority=planning.planning_authority_sha256)
    evidence=verify_combined_admission_evidence(**packet)
    plan=evidence.proposal.plan
    full=b"x,label\n"+b"".join(f"{i},{i*2}\n".encode() for i in range(50))
    parts=derive_combined_static_partitions(full,plan,expected_source_sha256=sha256(full),
        expected_plan_sha256=plan.plan_sha256,source_binding_sha256=source.binding_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256)
    intake,confirmation,final=registry._ledgers()
    attempt=intake.reserve_combined(source,plan_sha256=plan.plan_sha256,role_evidence_sha256=evidence.role_evidence_sha256)
    receipt=intake.commit_combined(source,attempt,retrieved_locator=source.locator,raw_sha256=sha256(full),
        normalized_sha256=sha256(full),custody_artifact_sha256=sha256(b"next invented envelope"),derivation=parts.derivation)
    auth=CombinedAssessmentHostAuthority(draft_id="b"*32,project_id="b"*32,
        upload_sha256=parts.derivation.development_sha256,development_sha256=parts.derivation.development_sha256,
        approved_scope_sha256=planning.approved_scope_sha256,receipt=receipt,holdout_alias_digests=(receipt.raw_sha256,),
        intake_store_id=intake.store_id,confirmation_store_id=confirmation.store_id,final_store_id=final.store_id,
        planning=planning,plan_sha256=plan.plan_sha256,role_evidence_sha256=evidence.role_evidence_sha256,
        admission_calls=1,admission_elapsed_seconds=1.0,final_capable=True,
        scope_lock=CombinedScopeLock.from_plan_descriptor(plan=plan,descriptor=typed))
    selected={k:packet[k] for k in ("descriptor","accepted_goal","previous_validation_error","request_json","response_json","diagnostic_json","expected_planning_authority_sha256")}
    handle=registry.register_combined(auth,expected_authority_sha256=auth.authority_sha256,
        observed_admission_calls=1,observed_admission_elapsed_seconds=1.0,**selected)["handle"]
    claimed=registry.claim(handle,draft_id=auth.draft_id,project_id=auth.project_id,
        upload_bytes=parts.development_csv,approved_scope_sha256=auth.approved_scope_sha256)
    assert claimed.authority==auth
    return claimed


def test_old_committed_run_then_archive_then_unrelated_v2_same_master_registry(tmp_path):
    _,registry,*_=provision(tmp_path)
    old,old_claim,frozen,result=_old_v1(registry)
    old_encoded=_authority_json(old)
    archive,args,_=_archive(registry,tmp_path)
    archive_claim=_claim(registry,archive,register_archive(registry,archive,**args)["handle"])
    next_claim=_unrelated_v2(registry)
    assert registry.verify_claim(old_claim.handle,old_claim.claim_id,old.authority_sha256)==old
    assert registry.claimed_for_publication(old.project_id).authority==old
    assert registry._final.state(frozen)==LedgerState("committed",result)
    assert archive_claimed_for_publication(registry,archive.project_id).authority==archive_claim.authority
    assert registry.claimed_for_publication(next_claim.authority.project_id).authority==next_claim.authority
    with registry._transaction(False) as db:
        assert db.execute("SELECT authority FROM authorities WHERE project_id=?",(old.project_id,)).fetchone()==(old_encoded,)
        assert db.execute("SELECT COUNT(*) FROM authorities").fetchone()==(3,)


def test_existing_archive_blocks_later_v1_alias_overlap_without_blocking_valid_v1(tmp_path):
    _,registry,*_=provision(tmp_path)
    archive,args,_=_archive(registry,tmp_path)
    register_archive(registry,archive,**args)
    intake,_,final=registry._ledgers()
    source=ApprovedSource("synthetic:overlap-other","synthetic:edition",(),
        "https://example.invalid/alias-other.csv",archive.descriptor_sha256,sha256(b"other normalization"))
    held=sha256(b"unrelated synthetic held")
    receipt=intake.commit(source,intake.reserve(source),retrieved_locator=source.locator,raw_sha256=held,
        normalized_sha256=held,custody_artifact_sha256=sha256(b"other envelope"))
    overlapping=CustodyContext(final,source.family,source.edition,source.aliases,
        (archive.dev_receipt.frozen_search.csv_sha256,))
    kwargs=dict(receipt=receipt,draft_id="c"*32,project_id="c"*32,upload_sha256=sha256(b"unrelated dev"),
        development_sha256=sha256(b"unrelated dev"),approved_scope_sha256=sha256(b"scope"),
        model=archive.model,effort=archive.effort,max_calls=24,max_seconds=1800,max_response_bytes=100_000,final_capable=True)
    with pytest.raises(ValueError,match="existing host authority"):
        registry.register(custody=overlapping,**kwargs)
    unrelated=CustodyContext(final,source.family,source.edition,source.aliases)
    assert registry.register(custody=unrelated,**kwargs)["status"]=="registered"


def _unrelated_v3(registry):
    from harness.model_lab.declarative_temporal_contracts import (
        TemporalPlanningAuthority,TemporalHostAuthority,TemporalScopeLock,register_temporal,claim_temporal,
    )
    from harness.model_lab.declarative_temporal_plan import TemporalPublisherDescriptor,verify_temporal_admission_evidence
    from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
    from harness.model_lab.declarative_temporal_receipt import bind_temporal_final_source
    from test_declarative_temporal_evidence import _relay_packet
    from test_temporal_stage1_fixture_composition import _descriptor_doc,_plan_doc,_fixture_records,_csv
    descriptor=TemporalPublisherDescriptor.model_validate(_descriptor_doc())
    dev_source=ApprovedSource("synthetic:next-temporal","synthetic:edition",(),
        "https://example.invalid/temporal-dev.csv",descriptor.descriptor_sha256,sha256(b"temporal normalization"))
    final_source=replace(dev_source,locator="https://example.invalid/temporal-final.csv")
    goal="Compare invented later observations."
    planning=TemporalPlanningAuthority(dev_source.binding_sha256,final_source.binding_sha256,
        descriptor.descriptor_sha256,canonical_sha256(goal),sha256(b"temporal scope"),
        "gpt-6.2-astra","ultra",24,1800,100_000)
    packet=_relay_packet(descriptor_doc=descriptor.model_dump(mode="json"),accepted_goal=goal,
        authority=planning.planning_authority_sha256,raw_response=json.dumps(
            {"action":"propose","plan":_plan_doc(),"reason":"Invented explicit forward validation."}))
    evidence=verify_temporal_admission_evidence(**packet);plan=evidence.proposal.plan
    dev=_csv(_fixture_records(0,95));held=_csv(_fixture_records(100,110))
    parts=materialize_temporal_dev_partitions(dev,plan,expected_development_sha256=sha256(dev),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256)
    intake,confirmation,final=registry._ledgers()
    receipt=intake.commit(final_source,intake.reserve(final_source),retrieved_locator=final_source.locator,
        raw_sha256=sha256(held),normalized_sha256=sha256(held),custody_artifact_sha256=sha256(b"temporal fixture envelope"))
    binding=bind_temporal_final_source(parts.receipt,plan,expected_dev_receipt_sha256=parts.receipt.receipt_sha256,
        expected_plan_sha256=plan.plan_sha256,development_source=dev_source,development_raw_sha256=sha256(dev),
        final_receipt=receipt,holdout_alias_digests=())
    authority=TemporalHostAuthority("d"*32,"d"*32,sha256(dev),planning.approved_scope_sha256,
        parts.receipt,binding,intake.store_id,confirmation.store_id,final.store_id,planning,
        TemporalScopeLock.from_plan_descriptor(plan=plan,descriptor=descriptor),1,1.0)
    selected={k:packet[k] for k in ("descriptor","accepted_goal","previous_validation_error","request_json",
        "response_json","diagnostic_json","expected_planning_authority_sha256")}
    handle=register_temporal(registry,authority,expected_authority_sha256=authority.authority_sha256,
        observed_admission_calls=1,observed_admission_elapsed_seconds=1.0,**selected)["handle"]
    return claim_temporal(registry,handle,draft_id=authority.draft_id,project_id=authority.project_id,
        development_sha256=authority.development_sha256,approved_scope_sha256=authority.approved_scope_sha256)


def test_unrelated_v3_can_register_and_claim_after_archive(tmp_path):
    from harness.model_lab.declarative_temporal_contracts import temporal_claimed_for_publication
    _,registry,*_=provision(tmp_path)
    a,args,_=_archive(registry,tmp_path)
    claimed_archive=_claim(registry,a,register_archive(registry,a,**args)["handle"])
    temporal=_unrelated_v3(registry)
    assert archive_claimed_for_publication(registry,a.project_id).authority==claimed_archive.authority
    assert temporal_claimed_for_publication(registry,temporal.authority.project_id).authority==temporal.authority


def test_explicit_nonfixture_archive_authority_is_distinct_but_not_yet_an_official_result(tmp_path):
    # A deliberately invented body and exact mock relay on a disposable
    # registry checks actual-mode metadata. No publisher or real result.
    _,registry,*_=provision(tmp_path)
    a,args,_=_archive(registry,tmp_path,actual=True)
    assert a.fixture_only is False and a.planning.fixture_only is False
    with pytest.raises(ValueError):replace(a,fixture_only=True)
    registered=register_archive(registry,a,**args)
    assert registered["capabilities"]["fixture_only"] is False
    assert registered["capabilities"]["official_evaluation_authorized"] is False
    claim=_claim(registry,a,registered["handle"])
    assert claim.authority.fixture_only is False
    assert claim.authority.study_mode=="retrospective_same_period_archive"


@pytest.mark.parametrize("clock_format",["dmy-slash-day","local-timestamp-calendar-day"])
def test_archive_physical_format_is_pinned_but_boundaries_always_iso(tmp_path,clock_format):
    from datetime import date
    _,registry,*_=provision(tmp_path)
    authority,args,parts=_archive(registry,tmp_path,clock_format=clock_format)
    receipt=parts.receipt
    plan=authority.scope_lock.plan
    assert receipt.clock_format==plan.clock_format==clock_format
    assert receipt.final.rows==20
    assert all(date.fromisoformat(value).isoformat()==value for value in (
        receipt.freeze_cutoff,receipt.confirmation_start,receipt.confirmation_end,
        receipt.final_start,receipt.final_end,*[v for fold in receipt.folds for v in
            (fold.train_cutoff,fold.validation_start,fold.validation_end)]))
    raw=archive_partition_receipt_json(receipt)
    assert archive_partition_receipt_from_json(raw)==receipt
    for unsupported in ("rfc3339-utc","guessed","ISO-DAY",None):
        with pytest.raises(ValueError):replace(receipt,clock_format=unsupported)
    for invalid_boundary in ("20/02/2031","2031-02-20 00:00:00","2031-2-20"):
        with pytest.raises(ValueError):replace(receipt,final_start=invalid_boundary)
        with pytest.raises(ValueError):replace(receipt,folds=(replace(receipt.folds[0],
            train_cutoff=invalid_boundary),*receipt.folds[1:]))
    # Both formats use identical ISO boundaries, but their source semantics
    # cannot be exchanged without changing the original role/authority.
    forged=replace(receipt,clock_format="iso-day")
    assert forged.receipt_sha256!=receipt.receipt_sha256
    assert forged.plan_sha256==receipt.plan_sha256
    forged_source=replace(authority.receipt,partition_receipt=forged)
    with pytest.raises(ValueError,match="exact committed source and chronology"):
        replace(authority,receipt=forged_source)
    # A self-consistent replacement of the record and selected ID still
    # cannot claim the original plan's physical encoding at freeze time.
    # These are invented metadata commitments, not measured model results.
    for item in (receipt,forged):
        experiment=sha256(b"invented experiment identity")
        candidate="archive-candidate-"+canonical_sha256({"measurement_kind":"model",
            "plan_sha256":plan.plan_sha256,"method_sha256":plan.method.method_sha256,
            "dev_receipt_sha256":item.receipt_sha256,"experiment_sha256":experiment})[:24]
        search,measurement,freeze,engine=tuple(sha256(text) for text in
            (b"invented search",b"invented measurement",b"invented freeze",b"invented engine"))
        binding=ArchiveFrozenTrainingBinding(item.full_source.csv_sha256,item.frozen_search.csv_sha256,
            item.frozen_search.membership_sha256,item.frozen_search.rows,plan.plan_sha256,item.descriptor_sha256,
            item.role_evidence_sha256,item.receipt_sha256,authority.authority_sha256,plan.method.method_sha256,
            search,engine,experiment,measurement,freeze,candidate,None,"candidate")
        expected=dict(dev_receipt=item,plan=plan,expected_authority_sha256=authority.authority_sha256,
            expected_method_sha256=plan.method.method_sha256,expected_search_evidence_sha256=search,
            expected_experiment_sha256=experiment,expected_measurement_sha256=measurement,
            expected_freeze_choice_sha256=freeze,expected_engine_sha256=engine,candidate_id=candidate,
            baseline_id=None,artifact_kind="candidate")
        if item is receipt:
            assert verify_archive_training_binding(binding,**expected)==binding.binding_sha256
        else:
            with pytest.raises(ValueError):verify_archive_training_binding(binding,**expected)
    handle=register_archive(registry,authority,**args)["handle"]
    claim=_claim(registry,authority,handle)
    assert claim.verify_source()==authority.receipt.receipt_sha256


@pytest.mark.parametrize("clock_format",["dmy-slash-day","local-timestamp-calendar-day"])
def test_prior_iso_archive_and_new_encodings_keep_exact_mixed_registry_reads(tmp_path,monkeypatch,clock_format):
    import test_app_archive_evaluator_process as fixtures
    _,registry,*_=provision(tmp_path)
    old_path=tmp_path/"old";old_path.mkdir()
    old,args,_=_archive(registry,old_path)
    old_claim=_claim(registry,old,register_archive(registry,old,**args)["handle"])
    old_encoded=archive_authority_json(old)
    old_receipt_encoded=archive_source_receipt_json(old.receipt)
    original=fixtures.fixture
    def unrelated_fixture(**kwargs):
        source,normalization,descriptor,plan,raw=original(**kwargs)
        source=replace(source,family="synthetic:other-encoding-family",aliases=("synthetic:other-encoding-alias",),
                       locator="https://example.invalid/another-invented-archive.csv")
        return source,normalization,descriptor,plan,raw
    monkeypatch.setattr(fixtures,"fixture",unrelated_fixture)
    new_path=tmp_path/"new";new_path.mkdir()
    new,args,_=_archive(registry,new_path,clock_format=clock_format,project_id="2"*32)
    new_claim=_claim(registry,new,register_archive(registry,new,**args)["handle"])
    assert new.plan_sha256!=old.plan_sha256 and new.dev_receipt.full_source.rows==old.dev_receipt.full_source.rows
    assert new.dev_receipt.final.membership_sha256==old.dev_receipt.final.membership_sha256
    assert new.dev_receipt.final.csv_sha256!=old.dev_receipt.final.csv_sha256
    # Metadata-only restart. No receipt migration, source reopening, or
    # reissuance of either already-consumed host claim.
    intake,confirmation,final=registry._ledgers()
    restarted=AssessmentHostRegistry(registry.path,registry.store_id,intake_ledger=intake,
        confirmation_ledger=confirmation,final_ledger=final)
    for a,claim,expected_format in ((old,old_claim,"iso-day"),(new,new_claim,clock_format)):
        same=archive_claimed_for_publication(restarted,a.project_id)
        assert same.authority==verify_archive_claim(restarted,claim.handle,claim.claim_id,a.authority_sha256)==a
        assert same.authority.dev_receipt.clock_format==expected_format
        assert not hasattr(same,"verify_source")  # publication identity is not a live claim
        assert verify_archive_source_receipt(same.authority.receipt,intake_ledger=intake,
            expected_receipt_sha256=a.receipt.receipt_sha256)==a.receipt.receipt_sha256
        with pytest.raises(ValueError):_claim(restarted,a,claim.handle)
    with restarted._transaction(False) as db:
        assert db.execute("SELECT authority FROM authorities WHERE project_id=?",(old.project_id,)).fetchone()==(old_encoded.decode(),)
        assert db.execute("SELECT COUNT(*) FROM authorities").fetchone()==(2,)
    assert archive_authority_json(archive_authority_from_json(old_encoded))==old_encoded
    assert archive_source_receipt_json(archive_source_receipt_from_json(old_receipt_encoded))==old_receipt_encoded
