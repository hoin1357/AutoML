"""Invented temporal receipt/identity tests; no source store, fetch or score."""
from dataclasses import replace
from datetime import date, timedelta
import csv
import io
import json

import pytest

from harness._artifact_io import sha256
from harness.contracts.common import canonical_json, canonical_sha256
from harness.model_lab.declarative_temporal_plan import TemporalFinalSplitPlan
from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
from harness.model_lab.declarative_temporal_receipt import (
    TemporalDevReceipt, TemporalPopulation, TemporalFinalSourceBinding,
    build_temporal_dev_receipt, verify_temporal_dev_receipt,
    temporal_dev_receipt_json, temporal_dev_receipt_from_json,
    bind_temporal_final_source, verify_temporal_final_source_binding,
    temporal_final_source_binding_json, temporal_final_source_binding_from_json,
    temporal_known_source_keys,
)
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt


_DESC=sha256(b"invented reviewed temporal descriptor")
_ROLE=sha256(b"invented metadata-only fixture role evidence")
_FIELDS=("obs_id","origin","settled","published","x","x_published","y")


def _clock(i,fmt="iso-day"):
    value=(date(2030,1,1)+timedelta(days=i)).isoformat()
    return value if fmt=="iso-day" else value+"T12:00:00Z"


def _plan(fmt="iso-day", *, no_exclusions=False):
    clock=lambda i:_clock(i,fmt)
    if no_exclusions:
        first=(25,25,45); second=(45,45,60)
        freeze,c_start,c_end,embargo=60,60,70,0
    else:
        first=(30,35,45); second=(55,60,70)
        freeze,c_start,c_end,embargo=75,80,90,2
    return TemporalFinalSplitPlan.model_validate({
        "schema_version":"temporal-separated-final-plan.v1","task":"regression",
        "target_col":"y","feature_cols":["x"],"grain_columns":["obs_id"],"row_grain_table":None,
        "origin_col":"origin","target_on_col":"settled","label_available_on_col":"published",
        "clock_format":fmt,"feature_available_on":{"x":"x_published"},
        "search_windows":[dict(fold_id=f"fold-{n}",train_cutoff=clock(train),
            validation_start=clock(start),validation_end=clock(end))
            for n,(train,start,end) in enumerate((first,second),1)],
        "freeze_cutoff":clock(freeze),"embargo_days":embargo,
        "confirmation_start":clock(c_start),"confirmation_end":clock(c_end),
        "final_start":clock(100),"final_end":clock(110),"evaluation_cutoff":clock(115),
        "decision_time":"At the recorded origin.","prediction_horizon":"Future outcomes at explicit settlement.",
        "rationale":"Invented temporal validation windows separated from final data.",
    })


def _body(fmt="iso-day",*,no_exclusions=False,start=0,end=None):
    end=(70 if no_exclusions else 95) if end is None else end
    stream=io.StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(_FIELDS)
    for i in range(start,end):
        settlement=i if no_exclusions else i+1
        publication=i if no_exclusions else i+2
        if not no_exclusions:
            publication={25:34,69:73,87:100}.get(i,publication)
        writer.writerow([f"INVENTED_OBSERVATION_{i}",_clock(i,fmt),_clock(settlement,fmt),
            _clock(publication,fmt),str(i),_clock(i,fmt),str(2*i+1)])
    return stream.getvalue().encode()


def _case(fmt="iso-day",*,no_exclusions=False):
    plan=_plan(fmt,no_exclusions=no_exclusions)
    dev=_body(fmt,no_exclusions=no_exclusions)
    pins=dict(expected_development_sha256=sha256(dev),expected_plan_sha256=plan.plan_sha256,
              descriptor_sha256=_DESC,role_evidence_sha256=_ROLE)
    parts=materialize_temporal_dev_partitions(dev,plan,**pins)
    return dev,plan,parts,pins


def _project(raw, indices):
    selected=set(indices)
    with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig",newline="") as source:
        reader=csv.reader(source,strict=True)
        stream=io.StringIO(newline="")
        writer=csv.writer(stream,lineterminator="\r\n")
        writer.writerow(next(reader))
        writer.writerows(row for index,row in enumerate(reader) if index in selected)
        return stream.getvalue().encode()


def _build(dev,plan,parts,pins,**changes):
    kwargs=dict(plan=plan,development_csv=dev,folds=parts.folds,
        frozen_search_csv=parts.frozen_search_csv,frozen_search_indices=parts.frozen_search_indices,
        confirmation_csv=parts.confirmation_csv,confirmation_indices=parts.confirmation_indices,
        excluded_csv=_project(dev,parts.excluded_indices),excluded_indices=parts.excluded_indices,
        excluded_by_reason=parts.excluded_by_reason,**pins)
    kwargs.update(changes)
    return build_temporal_dev_receipt(**kwargs)


def _verify(dev,plan,receipt,pins,**changes):
    kwargs=dict(development_csv=dev,plan=plan,expected_receipt_sha256=receipt.receipt_sha256,**pins)
    kwargs.update(changes)
    return verify_temporal_dev_receipt(receipt,**kwargs)


@pytest.mark.parametrize("fmt",["iso-day","rfc3339-utc"])
def test_exact_temporal_receipt_commitment_and_independent_rederivation(fmt):
    dev,plan,parts,pins=_case(fmt)
    receipt=parts.receipt
    assert type(receipt) is TemporalDevReceipt
    assert receipt.full_development.rows==95 and receipt.development_sha256==sha256(dev)
    assert receipt.full_development.membership_sha256==canonical_sha256(list(range(95)))
    assert receipt.clock.freeze_label_cutoff==_clock(73,fmt)
    assert receipt.clock.confirmation_label_cutoff==plan.final_start
    assert receipt.clock.evaluation_cutoff==plan.evaluation_cutoff
    for n,fold in enumerate(parts.folds):
        committed=receipt.folds[n]
        assert committed.training.csv_sha256==sha256(fold.training_csv)
        assert committed.training.membership_sha256==canonical_sha256(list(fold.training_indices))
        assert committed.validation.csv_sha256==sha256(fold.validation_csv)
        assert committed.validation.membership_sha256==canonical_sha256(list(fold.validation_indices))
        assert committed.training_label_cutoff==_clock(28 if n==0 else 53,fmt)
    assert receipt.frozen_search.csv_sha256==sha256(parts.frozen_search_csv)
    assert receipt.confirmation.csv_sha256==sha256(parts.confirmation_csv)
    assert receipt.excluded.csv_sha256==sha256(_project(dev,parts.excluded_indices))
    for item in receipt.excluded_by_reason:
        positions=parts.excluded_by_reason[item.reason]
        assert item.population.csv_sha256==sha256(_project(dev,positions))
        assert item.population.membership_sha256==canonical_sha256(list(positions))
    assert _build(dev,plan,parts,pins)==receipt
    observed=_verify(dev,plan,receipt,pins)
    assert observed.receipt==receipt and observed.frozen_search_csv==parts.frozen_search_csv
    encoded=temporal_dev_receipt_json(receipt)
    assert b"INVENTED_OBSERVATION_" not in encoded and b"training_indices" not in encoded
    assert receipt.receipt_sha256==sha256(encoded)
    assert temporal_dev_receipt_from_json(encoded)==receipt


def test_empty_excluded_population_has_header_only_identity_and_no_reason(tmp_path):
    dev,plan,parts,pins=_case(no_exclusions=True)
    receipt=parts.receipt
    assert receipt.frozen_search.rows==60 and receipt.confirmation.rows==10
    assert receipt.excluded.rows==0 and receipt.excluded_by_reason==()
    assert receipt.excluded.csv_sha256==sha256(_project(dev,()))
    assert receipt.excluded.membership_sha256==canonical_sha256([])
    assert _verify(dev,plan,receipt,pins).receipt==receipt


def test_membership_overlap_nonexhaustive_and_wrong_snapshot_rejected():
    dev,plan,parts,pins=_case()
    fold=parts.folds[0]
    overlapping=replace(fold,training_indices=tuple(sorted(set(fold.training_indices)|{fold.validation_indices[0]})))
    with pytest.raises(ValueError,match="fold membership overlaps"):
        _build(dev,plan,parts,pins,folds=(overlapping,*parts.folds[1:]))
    with pytest.raises(ValueError,match="disjoint and exhaustive"):
        _build(dev,plan,parts,pins,excluded_indices=parts.excluded_indices[1:])
    # Invent a frozen row outside all registered fold train/validation sets,
    # while still keeping the primary populations disjoint and exhaustive.
    extra=parts.excluded_indices[0]
    new_frozen=tuple(sorted((*parts.frozen_search_indices,extra)))
    new_excluded=tuple(index for index in parts.excluded_indices if index!=extra)
    changed_reasons={reason:tuple(i for i in indices if i!=extra)
                     for reason,indices in parts.excluded_by_reason.items()}
    changed_reasons={reason:indices for reason,indices in changed_reasons.items() if indices}
    with pytest.raises(ValueError,match="exact union"):
        _build(dev,plan,parts,pins,frozen_search_indices=new_frozen,excluded_indices=new_excluded,
            frozen_search_csv=_project(dev,new_frozen),excluded_csv=_project(dev,new_excluded),
            excluded_by_reason=changed_reasons)
    with pytest.raises(ValueError,match="projection"):
        _build(dev,plan,parts,pins,confirmation_csv=parts.confirmation_csv+b"\r\n")
    with pytest.raises(ValueError):
        _build(dev,plan,parts,pins,frozen_search_csv=None)
    with pytest.raises(ValueError):
        _build(dev,plan,parts,pins,excluded_by_reason={"invented_exclusion":parts.excluded_indices})


def test_structurally_valid_but_mislabeled_exclusion_fails_independent_time_verification():
    dev,plan,parts,pins=_case()
    reasons=dict(parts.excluded_by_reason)
    first,second=tuple(reasons)[:2]
    reasons[first],reasons[second]=reasons[second],reasons[first]
    # The receipt builder validates algebra and bytes, not arbitrary semantic
    # labels from a caller. Independent kernel rederivation must reject this.
    mislabeled=_build(dev,plan,parts,pins,excluded_by_reason=reasons)
    assert mislabeled!=parts.receipt and mislabeled.excluded==parts.receipt.excluded
    with pytest.raises(ValueError,match="Recomputed temporal membership"):
        _verify(dev,plan,mislabeled,pins)


def test_wrong_time_evidence_plan_and_schema_commitment_rejected():
    dev,plan,parts,pins=_case()
    receipt=parts.receipt
    fold=receipt.folds[0]
    forged=replace(receipt,folds=(replace(fold,train_cutoff=_clock(29),
        training_label_cutoff=_clock(27)),*receipt.folds[1:]))
    with pytest.raises(ValueError,match="Recomputed temporal membership"):
        _verify(dev,plan,forged,pins)
    for changes in ({"role_evidence_sha256":"b"*64},{"descriptor_sha256":"b"*64},
                    {"expected_plan_sha256":"b"*64},{"expected_receipt_sha256":"b"*64}):
        with pytest.raises(ValueError):
            _verify(dev,plan,receipt,pins,**changes)
    with pytest.raises(ValueError):
        _verify(dev+b"\n",plan,receipt,pins)
    encoded=temporal_dev_receipt_json(receipt)
    doc=json.loads(encoded)
    for invalid in (b" "+encoded,canonical_json({**doc,"schema_version":"trusted-static-partitions.v1"}),
                    canonical_json({**doc,"full_development":{**doc["full_development"],"rows":True}}),
                    canonical_json({**doc,"extra":"unexpected"}),
                    encoded[:-1]+b',"schema_version":"temporal-development-receipt.v3"}'):
        with pytest.raises(ValueError):
            temporal_dev_receipt_from_json(invalid)


def _sources(dev_receipt):
    dev=ApprovedSource("synthetic:temporal-family","synthetic:edition",("synthetic:known-alias",),
        "https://example.invalid/dev.csv",dev_receipt.descriptor_sha256,sha256(b"normalization"))
    final=replace(dev,locator="https://example.invalid/final.csv")
    original=_body(start=100,end=110)
    held=original.replace(b"\n",b"\r\n")
    receipt=SourceIntakeReceipt(final,"1"*32,"2"*32,sha256(original),sha256(held),sha256(b"invented envelope"))
    return dev,receipt,sha256(b"invented original dev body")


def _bind(dev_receipt,plan,*,development_source=None,final_receipt=None,development_raw_sha256=None,
          holdout_alias_digests=None):
    default_source,default_final,default_raw=_sources(dev_receipt)
    return bind_temporal_final_source(dev_receipt,plan,
        expected_dev_receipt_sha256=dev_receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
        development_source=default_source if development_source is None else development_source,
        development_raw_sha256=default_raw if development_raw_sha256 is None else development_raw_sha256,
        final_receipt=default_final if final_receipt is None else final_receipt,
        holdout_alias_digests=(default_final.raw_sha256,) if holdout_alias_digests is None else holdout_alias_digests)


def _verify_final(binding,dev_receipt,plan,**overrides):
    kwargs=dict(dev_receipt=dev_receipt,plan=plan,expected_binding_sha256=binding.binding_sha256,
        expected_dev_receipt_sha256=dev_receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
        expected_final_receipt_sha256=binding.final_receipt.receipt_sha256,
        expected_development_source_binding_sha256=binding.development_source.binding_sha256,
        expected_development_raw_sha256=binding.development_raw_sha256,
        descriptor_sha256=dev_receipt.descriptor_sha256,role_evidence_sha256=dev_receipt.role_evidence_sha256)
    kwargs.update(overrides)
    return verify_temporal_final_source_binding(binding,**kwargs)


def test_final_metadata_binds_original_separate_v1_receipt_and_explicit_interval():
    _,plan,parts,_=_case()
    receipt=parts.receipt
    binding=_bind(receipt,plan)
    assert type(binding) is TemporalFinalSourceBinding and type(binding.final_receipt) is SourceIntakeReceipt
    assert binding.dev_receipt_sha256==receipt.receipt_sha256 and binding.development_sha256==receipt.development_sha256
    assert binding.final_start==plan.final_start and binding.final_end==plan.final_end
    assert binding.evaluation_cutoff==plan.evaluation_cutoff
    assert binding.development_source.family==binding.final_receipt.source.family
    assert binding.development_source.locator!=binding.final_receipt.source.locator
    assert binding.holdout_sha256==binding.final_receipt.normalized_sha256
    encoded=temporal_final_source_binding_json(binding)
    assert binding.binding_sha256==sha256(encoded)
    assert temporal_final_source_binding_from_json(encoded)==binding
    assert _verify_final(binding,receipt,plan)==binding.binding_sha256
    keys=temporal_known_source_keys(binding,dev_receipt=receipt)
    assert "content:"+receipt.frozen_search.csv_sha256 in keys
    assert "content:"+receipt.confirmation.csv_sha256 in keys
    assert "content:"+binding.holdout_sha256 in keys
    for value in (_DESC,_ROLE,plan.plan_sha256,binding.final_receipt.custody_artifact_sha256):
        assert "content:"+value not in keys
    with pytest.raises(ValueError):
        temporal_dev_receipt_from_json(encoded)
    with pytest.raises(ValueError):
        temporal_final_source_binding_from_json(temporal_dev_receipt_json(receipt))
    with pytest.raises(ValueError):
        _verify_final(binding,receipt,plan,expected_final_receipt_sha256="b"*64)
    with pytest.raises(ValueError):
        _verify_final(binding,receipt,plan,expected_development_raw_sha256="b"*64)


@pytest.mark.parametrize("digest_kind",["full","frozen","confirmation","fold_train","fold_validation","excluded","raw_dev"])
def test_final_source_and_aliases_cannot_reuse_any_known_development_population(digest_kind):
    _,plan,parts,_=_case()
    receipt=parts.receipt
    source,final,raw_dev=_sources(receipt)
    digest={"full":receipt.development_sha256,"frozen":receipt.frozen_search.csv_sha256,
            "confirmation":receipt.confirmation.csv_sha256,"fold_train":receipt.folds[0].training.csv_sha256,
            "fold_validation":receipt.folds[0].validation.csv_sha256,"excluded":receipt.excluded.csv_sha256,
            "raw_dev":raw_dev}[digest_kind]
    with pytest.raises(ValueError):
        _bind(receipt,plan,final_receipt=replace(final,normalized_sha256=digest))
    with pytest.raises(ValueError):
        _bind(receipt,plan,holdout_alias_digests=(final.raw_sha256,digest))
    with pytest.raises(ValueError):
        _bind(receipt,plan,final_receipt=replace(final,raw_sha256=digest),
            holdout_alias_digests=(digest,))


def test_final_source_rejects_same_locator_missing_alias_and_wrong_receipt_cutoff():
    _,plan,parts,_=_case()
    receipt=parts.receipt
    source,final,_=_sources(receipt)
    with pytest.raises(ValueError):
        _bind(receipt,plan,final_receipt=replace(final,source=source))
    with pytest.raises(ValueError):
        _bind(receipt,plan,holdout_alias_digests=())
    changed=replace(receipt,folds=(replace(receipt.folds[0],train_cutoff=_clock(29),
        training_label_cutoff=_clock(27)),*receipt.folds[1:]))
    with pytest.raises(ValueError):
        _bind(changed,plan)
