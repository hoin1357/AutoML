"""Invented publisher-separated temporal sources, no files, stores or network."""
from dataclasses import replace
from datetime import date, timedelta
import csv
import io

import pytest

from harness._artifact_io import sha256
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt
from harness.model_lab import declarative_temporal_source as gate
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.model_lab.declarative_temporal_plan import TemporalFinalSplitPlan, TemporalPublisherDescriptor
from harness.model_lab.declarative_temporal_partition import materialize_temporal_dev_partitions
from harness.model_lab.declarative_temporal_receipt import bind_temporal_final_source


def _day(i, utc=False):
    day = (date(2030,1,1)+timedelta(days=i)).isoformat()
    return day+"T00:00:00Z" if utc else day


def _descriptor(utc=False, **changes):
    clock_type = "timestamp" if utc else "date"
    fields = [("obs_id","text","key"),("origin",clock_type,"clock"),("settled",clock_type,"clock"),
              ("label_published",clock_type,"clock"),("x_published",clock_type,"clock"),
              ("x","number","input"),("y","number","outcome")]
    return TemporalPublisherDescriptor.model_validate(dict(
        schema_version="temporal-publisher-descriptor.v1",table_id="input",
        columns=[dict(name=name,data_type=typ,role=role,unit=None) for name,typ,role in fields],
        clock_format="rfc3339-utc" if utc else "iso-day",
        development_origin_coverage={"start":_day(0,utc),"end":_day(95,utc)},
        final_origin_coverage={"start":_day(100,utc),"end":_day(110,utc)},
        documented_origin_clocks=[{"origin_col":"origin","description":"Invented recorded observation boundary."}],
        documented_target_clocks=[{"target_col":"y","target_on_col":"settled","label_available_on_col":"label_published",
            "description":"Invented settlement and separate label publication boundaries."}],
        documented_feature_availability=[{"feature_col":"x","available_on_col":"x_published",
            "description":"Invented input documented usable by its recorded publication boundary."}],
        documented_grain_keys=[["obs_id"]],
        observation_description="Each invented observation is recorded independently by origin.",
        documented_row_grain={"kind":"one_observation_per_origin","description":"Invented one observation at each origin."},
    )|changes)


def _plan(utc=False, **changes):
    return TemporalFinalSplitPlan.model_validate(dict(
        schema_version="temporal-separated-final-plan.v1",task="regression",target_col="y",feature_cols=["x"],
        grain_columns=["obs_id"],row_grain_table=None,origin_col="origin",target_on_col="settled",
        label_available_on_col="label_published",clock_format="rfc3339-utc" if utc else "iso-day",
        feature_available_on={"x":"x_published"},
        search_windows=[{"fold_id":"fold-1","train_cutoff":_day(30,utc),"validation_start":_day(35,utc),"validation_end":_day(45,utc)},
                        {"fold_id":"fold-2","train_cutoff":_day(55,utc),"validation_start":_day(60,utc),"validation_end":_day(70,utc)}],
        freeze_cutoff=_day(75,utc),embargo_days=2,confirmation_start=_day(80,utc),confirmation_end=_day(90,utc),
        final_start=_day(100,utc),final_end=_day(110,utc),evaluation_cutoff=_day(115,utc),
        decision_time="At the observation boundary.",prediction_horizon="Outcome matures after the origin.",
        rationale="Invented forward evaluation with explicitly documented publication clocks.")|changes)


def _records(start,end,utc=False,**changes):
    rows = []
    for i in range(start,end):
        row = dict(obs_id=f"invented-{i:03}",origin=_day(i,utc),settled=_day(i+1,utc),
            label_published=_day(i+2,utc),x_published=_day(i,utc),x=str(i),y=str(2*i+1))
        if i == 73:
            # This valid late label is excluded from all Search/C windows.
            # Its feature/numeric content must not be inspected by either
            # DEV-only or after-reserve boundary verification.
            row.update(label_published=_day(90,utc),x_published="excluded-invalid-clock",x="excluded-invalid-number",
                       y="excluded-invalid-target")
        row.update(changes.get(str(i),{}))
        rows.append(row)
    return rows


def _csv(rows):
    output=io.StringIO(newline="")
    writer=csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _fixture(*, utc=False, dev_changes=None, held_changes=None, descriptor=None, plan=None):
    descriptor = _descriptor(utc) if descriptor is None else descriptor
    plan = _plan(utc) if plan is None else plan
    dev = _csv(_records(0,95,utc,**(dev_changes or {})))
    held = _csv(_records(100,110,utc,**(held_changes or {})))
    columns = tuple(c.name for c in descriptor.columns)
    dn = NormalizationPlan("csv_header",columns,expected_rows=95,expected_raw_sha256=sha256(dev))
    hn = NormalizationPlan("csv_header",columns,expected_rows=10,expected_raw_sha256=sha256(held))
    # Same dataset family/edition; distinct exact physical publisher files.
    ds = ApprovedSource("synthetic:temporal-family","synthetic:edition",("synthetic:known-lineage",),
                        "https://example.invalid/invented-dev.csv",descriptor.descriptor_sha256,dn.digest)
    hs = replace(ds, locator="https://example.invalid/invented-final.csv",normalization_sha256=hn.digest)
    kw=dict(development_source=ds,final_source=hs,development_normalization=dn,final_normalization=hn,
        expected_descriptor_sha256=descriptor.descriptor_sha256,expected_plan_sha256=plan.plan_sha256,
        expected_development_source_binding_sha256=ds.binding_sha256,expected_final_source_binding_sha256=hs.binding_sha256)
    metadata=gate.validate_temporal_source_metadata(descriptor,plan,**kw)
    parts=materialize_temporal_dev_partitions(dev,plan,expected_development_sha256=sha256(dev),
        expected_plan_sha256=plan.plan_sha256,descriptor_sha256=descriptor.descriptor_sha256,
        role_evidence_sha256=sha256(b"invented temporal planning evidence"))
    final=SourceIntakeReceipt(hs,"a"*32,"b"*32,sha256(held),sha256(held),sha256(b"invented sealed envelope"))
    binding=bind_temporal_final_source(parts.receipt,plan,expected_dev_receipt_sha256=parts.receipt.receipt_sha256,
        expected_plan_sha256=plan.plan_sha256,development_source=ds,development_raw_sha256=sha256(dev),
        final_receipt=final,holdout_alias_digests=())
    return dict(descriptor=descriptor,plan=plan,metadata=metadata,dev_receipt=parts.receipt,final_binding=binding,
        development_csv=dev,holdout_csv=held,expected_metadata_sha256=metadata.metadata_sha256,
        expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_final_binding_sha256=binding.binding_sha256),kw,parts


def _dev_only(args):
    return gate.validate_temporal_development_body(**{key:args[key] for key in (
        "development_csv","plan","descriptor","metadata","dev_receipt","expected_metadata_sha256","expected_dev_receipt_sha256")})


@pytest.mark.parametrize("utc",[False,True])
def test_exact_temporal_receipt_and_excluded_late_rows_validate_without_final_stats(utc):
    args,_,parts = _fixture(utc=utc)
    assert 73 in parts.excluded_indices and 73 not in parts.frozen_search_indices
    assert b"excluded-invalid-clock" not in parts.frozen_search_csv
    assert b"excluded-invalid-target" not in parts.confirmation_csv
    assert args["dev_receipt"].full_development.rows == 95
    assert _dev_only(args) is None
    # This pure test represents after-reserve judge validation, not a read
    # grant or score; the call returns no held rows/counts/labels/statistics.
    assert gate.validate_temporal_final_body(**args) is None


@pytest.mark.parametrize("row_changes,code", [
    ({"109":{"origin":_day(110),"settled":_day(111),"label_published":_day(112),"x_published":_day(110)}},
        "temporal_source_final_boundary"),
    ({"100":{"origin":_day(94),"settled":_day(95),"label_published":_day(96),"x_published":_day(94)}},
        "temporal_source_final_boundary"),
    ({"109":{"label_published":_day(115)}},"temporal_source_final_maturity"),
    ({"109":{"settled":_day(116),"label_published":_day(116)}},"temporal_source_final_maturity"),
    ({"109":{"settled":_day(108)}},"temporal_source_clock_order_invalid"),
    ({"109":{"label_published":_day(108)}},"temporal_source_clock_order_invalid"),
    ({"109":{"x_published":_day(110)}},"temporal_source_feature_unavailable"),
    ({"109":{"label_published":"secret-held-invalid-clock"}},"temporal_source_clock_invalid"),
    ({"109":{"y":"secret-held-invalid-label"}},"temporal_source_numeric_invalid"),
    ({"109":{"x":"NaN"}},"temporal_source_numeric_invalid"),
    ({"109":{"obs_id":"invented-073"}},"temporal_source_population_overlap"), # excluded DEV ID still counts
    ({"109":{"obs_id":"invented-108"}},"temporal_source_identity_invalid"),
    ({"109":{"origin":_day(108),"x_published":_day(108)}},"temporal_source_identity_invalid"), # reviewed one observation/origin
])
def test_final_interval_maturity_features_and_cross_source_id_checks_return_only_fixed_code(row_changes,code):
    args,_,_= _fixture(held_changes=row_changes)
    assert _dev_only(args) is None
    with pytest.raises(gate.TemporalSourceGateRejected) as error:
        gate.validate_temporal_final_body(**args)
    assert type(error.value) is gate.TemporalSourceGateRejected
    assert str(error.value) == error.value.code == code
    assert "secret" not in str(error.value) and "invented-" not in str(error.value)


def test_utc_offset_or_fraction_is_not_guessed():
    args,_,_ = _fixture(utc=True, held_changes={"109":{"x_published":"2030-04-20T00:00:00+00:00"}})
    with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_clock_invalid"):
        gate.validate_temporal_final_body(**args)


def test_dev_preflight_does_not_inspect_confirmation_numeric_labels_but_final_judge_rejects():
    args,_,_= _fixture(dev_changes={"81":{"y":"invented-private-invalid-confirmation-label"}})
    assert _dev_only(args) is None
    with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_numeric_invalid") as error:
        gate.validate_temporal_final_body(**args)
    assert "invented-private" not in str(error.value)


def test_dev_origin_documentary_identity_violation_stops_before_final():
    args,_,_= _fixture(dev_changes={"94":{"origin":_day(93)}})
    with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_identity_invalid"):
        _dev_only(args)


def test_exact_dev_receipt_and_binding_digests_cannot_be_replaced():
    args,_,_= _fixture()
    for key in ("expected_metadata_sha256","expected_dev_receipt_sha256","expected_final_binding_sha256"):
        with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_binding_mismatch"):
            gate.validate_temporal_final_body(**(args|{key:"f"*64}))
    changed = args["holdout_csv"].replace(b"invented-100",b"invented-999")
    with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_binding_mismatch"):
        gate.validate_temporal_final_body(**(args|{"holdout_csv":changed}))


def test_recomputed_dev_memberships_reject_even_rebound_false_receipt():
    args,_,_= _fixture()
    receipt = args["dev_receipt"]
    forged = replace(receipt, frozen_search=replace(receipt.frozen_search,membership_sha256="c"*64))
    binding = bind_temporal_final_source(forged,args["plan"],expected_dev_receipt_sha256=forged.receipt_sha256,
        expected_plan_sha256=args["plan"].plan_sha256,development_source=args["metadata"].development_source,
        development_raw_sha256=args["final_binding"].development_raw_sha256,
        final_receipt=args["final_binding"].final_receipt,holdout_alias_digests=())
    with pytest.raises(gate.TemporalSourceGateRejected,match="temporal_source_membership_mismatch"):
        gate.validate_temporal_final_body(**(args|{"dev_receipt":forged,"final_binding":binding,
            "expected_dev_receipt_sha256":forged.receipt_sha256,"expected_final_binding_sha256":binding.binding_sha256}))


@pytest.mark.parametrize("bad",["same-locator","descriptor-pin","plan-pin","normalizer","source-pin","mixed-mode"])
def test_prebody_metadata_and_source_pair_are_explicit_and_distinct(bad):
    args,kw,_ = _fixture()
    if bad == "same-locator":
        kw["final_source"]=replace(kw["final_source"],locator=kw["development_source"].locator)
        kw["expected_final_source_binding_sha256"]=kw["final_source"].binding_sha256
    elif bad == "descriptor-pin":
        kw["expected_descriptor_sha256"]="f"*64
    elif bad == "plan-pin":
        kw["expected_plan_sha256"]="f"*64
    elif bad == "normalizer":
        kw["development_normalization"]=replace(kw["development_normalization"],
                                                columns=tuple(reversed(kw["development_normalization"].columns)))
    elif bad == "source-pin":
        kw["expected_final_source_binding_sha256"]="f"*64
    else:
        kw["final_source"]=replace(kw["final_source"],family="nonsynthetic:invented-family",aliases=())
        kw["expected_final_source_binding_sha256"]=kw["final_source"].binding_sha256
    with pytest.raises(gate.TemporalSourceGateRejected):
        gate.validate_temporal_source_metadata(args["descriptor"],args["plan"],**kw)
