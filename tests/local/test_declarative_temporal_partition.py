"""Exact temporal memberships and leakage boundaries on invented CSVs only."""
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import io
import math

import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_temporal_plan import TemporalFinalSplitPlan
from harness.model_lab.declarative_temporal_partition import (
    TemporalPartitionReason as Reason, TemporalPartitionRejected,
    materialize_temporal_dev_partitions, parse_temporal_numeric,
)

_HEADER = ["obs_id","origin_day","settled_day","published_day","known_day","x","z","outcome","memo"]
_DESCRIPTOR = "a"*64
_ROLE_EVIDENCE = "b"*64
_DAY_ZERO = date(2020,1,1)


def _clock(index, format="iso-day"):
    day = _DAY_ZERO + timedelta(days=index)
    return day.isoformat() if format=="iso-day" else day.isoformat()+"T00:00:00Z"


def _plan(format="iso-day", **updates):
    def clock(i):
        return _clock(i,format)
    return TemporalFinalSplitPlan.model_validate({
        "schema_version":"temporal-separated-final-plan.v1","task":"regression",
        "target_col":"outcome","feature_cols":["x","z"],"grain_columns":["obs_id"],"row_grain_table":None,
        "origin_col":"origin_day","target_on_col":"settled_day","label_available_on_col":"published_day",
        "clock_format":format,"feature_available_on":{"x":"known_day","z":"origin_day"},
        "search_windows":[{"fold_id":f"fold-{n}","train_cutoff":clock(start),
                           "validation_start":clock(start),"validation_end":clock(end)}
                          for n,(start,end) in enumerate([(40,50),(60,70),(76,86)],1)],
        "freeze_cutoff":clock(90),"confirmation_start":clock(100),"confirmation_end":clock(113),
        "embargo_days":2,"final_start":clock(120),"final_end":clock(140),"evaluation_cutoff":clock(148),
        "decision_time":"At the documented origin.","prediction_horizon":"Next observed outcome.",
        "rationale":"Invented ordered expanding Search windows and later Confirmation."
    } | updates)


def _rows(format="iso-day"):
    rows = []
    for i in range(120):
        # The 47th origin matures too late for the Search freeze. The
        # 111th origin's labels arrive exactly at the final-start boundary.
        settled = i+1
        published = 90 if i==47 else 120 if i==111 else i+2
        rows.append([str(i),_clock(i,format),_clock(settled,format),_clock(published,format),
                     _clock(i,format),str(i),f"{i}e0",str(2*i),f'합성 {i}, "quote"\nnext'])
    # Input is not sorted: membership must use actual registered clocks,
    # while preserving original logical-record ordering in each snapshot.
    return rows[1::2] + rows[::2]


def _csv(rows, header=_HEADER, terminator="\n"):
    # CRLF quoting is used for canonical projections, while source may be LF.
    out=io.StringIO(newline="")
    writer=csv.writer(out,lineterminator=terminator)
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def _read(raw):
    reader=csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
    assert next(reader)==_HEADER
    return list(reader)


def _positions(rows, values):
    return tuple(i for i,row in enumerate(rows) if int(row[0]) in values)


def _materialize(raw, plan=None, **overrides):
    plan=_plan() if plan is None else plan
    pins={"expected_development_sha256":sha256(raw).hexdigest(),
          "expected_plan_sha256":plan.plan_sha256,"descriptor_sha256":_DESCRIPTOR,
          "role_evidence_sha256":_ROLE_EVIDENCE}
    return materialize_temporal_dev_partitions(raw,plan,**(pins | overrides))


def _fail(reason, raw, plan=None, **overrides):
    with pytest.raises(TemporalPartitionRejected) as caught:
        _materialize(raw,plan,**overrides)
    assert caught.value.reason is reason
    assert str(caught.value)==caught.value.code==reason.value


@pytest.mark.parametrize("format",["iso-day","rfc3339-utc"])
def test_exact_maturity_embargo_union_and_exhaustive_exclusions(format):
    rows,plan=_rows(format),_plan(format)
    raw=_csv(rows)
    parts=_materialize(raw,plan)
    assert len(parts.folds)==3
    expected_folds=[
        (set(range(36)),set(range(40,50))-{47}),
        (set(range(56))-{47},set(range(60,70))),
        (set(range(72))-{47},set(range(76,86))),
    ]
    eligible_union=set().union(*(train|valid for train,valid in expected_folds))
    confirmed=set(range(100,113))-{111}
    expected_reasons={
        "outside_registered_search_folds":set(range(72,76)),
        "search_label_not_available_at_freeze":{47,*range(86,90)},
        "outside_registered_time_windows":{*range(90,100),*range(113,120)},
        "confirmation_label_not_available_before_final":{111},
    }
    for fold,(train,valid),receipt in zip(parts.folds,expected_folds,parts.receipt.folds,strict=True):
        train_indices,valid_indices=_positions(rows,train),_positions(rows,valid)
        assert fold.training_indices==train_indices
        assert fold.validation_indices==valid_indices
        assert fold.training_csv==_csv([rows[i] for i in train_indices],terminator="\r\n")
        assert fold.validation_csv==_csv([rows[i] for i in valid_indices],terminator="\r\n")
        assert receipt.training.membership_sha256==canonical_sha256(list(train_indices))
        assert receipt.validation.membership_sha256==canonical_sha256(list(valid_indices))
    assert parts.frozen_search_indices==_positions(rows,eligible_union)
    assert parts.confirmation_indices==_positions(rows,confirmed)
    assert parts.frozen_search_csv==_csv([rows[i] for i in parts.frozen_search_indices],terminator="\r\n")
    assert parts.confirmation_csv==_csv([rows[i] for i in parts.confirmation_indices],terminator="\r\n")
    assert parts.excluded_by_reason=={reason:_positions(rows,values) for reason,values in sorted(expected_reasons.items())}
    assert parts.excluded_indices==_positions(rows,set().union(*expected_reasons.values()))
    assert len(parts.frozen_search_indices)+len(parts.confirmation_indices)+len(parts.excluded_indices)==len(rows)
    assert 72 not in {int(row[0]) for row in _read(parts.frozen_search_csv)}
    assert parts.receipt.full_development.csv_sha256==sha256(raw).hexdigest()
    assert parts.receipt.frozen_search.csv_sha256==sha256(parts.frozen_search_csv).hexdigest()
    assert parts.receipt.confirmation.csv_sha256==sha256(parts.confirmation_csv).hexdigest()
    assert parts.receipt.excluded.csv_sha256==sha256(_csv([rows[i] for i in parts.excluded_indices],
                                                       terminator="\r\n")).hexdigest()
    assert parts.receipt.clock.clock_format==format
    assert not hasattr(parts,"excluded_csv") and "합성" not in repr(parts)


def test_deterministic_source_order_not_chronological_sort_and_numeric_future_privacy():
    rows,plan=_rows(),_plan()
    raw=_csv(rows)
    first=_materialize(raw,plan)
    assert first==_materialize(raw,plan)
    rev=list(reversed(rows))
    reversed_parts=_materialize(_csv(rev),plan)
    assert _read(reversed_parts.frozen_search_csv)==list(reversed(_read(first.frozen_search_csv)))
    assert _read(reversed_parts.confirmation_csv)==list(reversed(_read(first.confirmation_csv)))
    for original,reordered in zip(first.folds,reversed_parts.folds,strict=True):
        assert _read(reordered.training_csv)==list(reversed(_read(original.training_csv)))
        assert _read(reordered.validation_csv)==list(reversed(_read(original.validation_csv)))
    # Changing C/excluded numerical values must not change any Search type,
    # membership, or snapshot. C's judge will validate numeric values later.
    changed=[list(row) for row in rows]
    for i in (*first.confirmation_indices,*first.excluded_indices):
        changed[i][5]="not-a-numeric-feature"
        changed[i][7]="not-a-numeric-label"
    # Excluded feature publication clocks are never needed for a decision.
    for i in first.excluded_indices:
        changed[i][4]="not-an-admitted-clock"
    altered=_materialize(_csv(changed),plan)
    assert altered.folds==first.folds
    assert altered.frozen_search_csv==first.frozen_search_csv
    assert altered.frozen_search_indices==first.frozen_search_indices
    assert altered.excluded_by_reason==first.excluded_by_reason
    assert altered.confirmation_indices==first.confirmation_indices
    assert altered.confirmation_csv!=first.confirmation_csv
    assert altered.receipt.receipt_sha256!=first.receipt.receipt_sha256


@pytest.mark.parametrize("format",["iso-day","rfc3339-utc"])
def test_same_origin_ties_never_cross_fold_or_confirmation_boundary(format):
    rows,plan=_rows(format),_plan(format)
    # Same origin as the first validation record and first C record, distinct
    # physical observation keys. Neither can enter the earlier training cut.
    additions=[]
    for origin in (40,60,100):
        row=next(row for row in rows if int(row[0])==origin)[:]
        row[0]=f"second-{origin}"
        additions.append(row)
    rows=additions+rows
    parts=_materialize(_csv(rows),plan)
    for fold in parts.folds:
        train={row[1] for row in _read(fold.training_csv)}
        valid={row[1] for row in _read(fold.validation_csv)}
        assert not train & valid
    first_fold=_read(parts.folds[0].validation_csv)
    assert sum(row[1]==_clock(40,format) for row in first_fold)==2
    assert sum(row[1]==_clock(100,format) for row in _read(parts.confirmation_csv))==2
    assert not {row[1] for row in _read(parts.frozen_search_csv)} & {row[1] for row in _read(parts.confirmation_csv)}


def test_invalid_clock_order_ambiguous_time_future_feature_and_outer_overlap_fail_closed():
    mutations=[
        (50,2,_clock(49),Reason.PREMATURE_LABEL_CLOCK),
        (50,3,_clock(50),Reason.PREMATURE_LABEL_CLOCK),
        (50,1,"2020-2-01",Reason.INVALID_CLOCK),
        (50,1,"2020-02-20T00:00:00",Reason.INVALID_CLOCK),
        (50,1,_clock(120),Reason.DEVELOPMENT_CROSSES_FINAL),
        (45,4,_clock(46),Reason.FEATURE_UNAVAILABLE_AT_ORIGIN),
        (103,4,_clock(104),Reason.FEATURE_UNAVAILABLE_AT_ORIGIN),
        (45,4,"unknown",Reason.INVALID_CLOCK),
        (45,5,"NaN",Reason.INVALID_SEARCH_NUMERIC),
        (45,7,"not-label",Reason.INVALID_SEARCH_NUMERIC),
    ]
    for ident,column,value,reason in mutations:
        rows=_rows()
        next(row for row in rows if int(row[0])==ident)[column]=value
        _fail(reason,_csv(rows))
    for ambiguous in ("2020-01-01T00:00:00+00:00","2020-01-01T00:00:00",
                      "2020-01-01T00:00:00.000Z","2020-01-01t00:00:00z"):
        rows=_rows("rfc3339-utc")
        rows[10][1]=ambiguous
        _fail(Reason.INVALID_CLOCK,_csv(rows),_plan("rfc3339-utc"))


def test_grain_ambiguity_row_grain_and_no_synthetic_identity():
    rows=_rows()
    rows[0][0]=rows[1][0]
    _fail(Reason.INVALID_GRAIN,_csv(rows))
    rows=_rows()
    rows[0][0]="   "
    _fail(Reason.INVALID_GRAIN,_csv(rows))
    # Explicit documented row grain does not invent an observation key.
    plan=_plan(grain_columns=[],row_grain_table="input")
    parts=_materialize(_csv(rows),plan)
    assert all(next(csv.reader(io.StringIO(raw.decode())))==_HEADER
               for raw in (parts.frozen_search_csv,parts.confirmation_csv,*(
                   snap for fold in parts.folds for snap in (fold.training_csv,fold.validation_csv))))


def test_too_small_windows_bad_pins_and_shape_do_not_trigger_alternate_split():
    raw=_csv(_rows())
    plan=_plan()
    _fail(Reason.DEVELOPMENT_IDENTITY_MISMATCH,raw,plan,expected_development_sha256="0"*64)
    _fail(Reason.PLAN_IDENTITY_MISMATCH,raw,plan,expected_plan_sha256="0"*64)
    _fail(Reason.INVALID_INPUT,raw,plan,descriptor_sha256="unverified")
    _fail(Reason.INVALID_INPUT,raw,plan,role_evidence_sha256="unverified")
    rows=_rows()
    # All chosen early training rows remain below the technical minimum.
    windows=[w.model_dump(mode="json") for w in plan.search_windows]
    windows[0].update(train_cutoff=_clock(8))
    _fail(Reason.INSUFFICIENT_SEARCH_FOLD,_csv(rows),_plan(search_windows=windows))
    _fail(Reason.INSUFFICIENT_CONFIRMATION,raw,_plan(confirmation_end=_clock(103)))
    _fail(Reason.INVALID_INPUT,_csv(rows,header=[*_HEADER[:-1],"outcome"]))
    oversized=b"origin_day,outcome\n" + b"2020-01-01,1\n"*50_001
    _fail(Reason.INVALID_INPUT,oversized)
    old_pin=plan.plan_sha256
    plan.feature_cols.append("outcome")
    _fail(Reason.PLAN_IDENTITY_MISMATCH,raw,plan,expected_plan_sha256=old_pin)


def test_exact_finite_numeric_contract_matches_trusted_temporal_predictor_bounds():
    for value in ("0","-1.25","+0.5","2e3",".25","5.","-1e-12","1000000000000"):
        assert math.isfinite(parse_temporal_numeric(value))
    for invalid in ("","NaN","Inf","1_0"," 1","1 ","∞","1,0","1e13","1e1000",True):
        with pytest.raises(ValueError):
            parse_temporal_numeric(invalid)
