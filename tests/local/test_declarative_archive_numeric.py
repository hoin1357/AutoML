"""Synthetic chronological retrospective numeric release and frozen replay."""
from dataclasses import replace
from datetime import date,timedelta
from hashlib import sha256
import csv
import io
import json

import numpy as np
import pytest

from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_archive_numeric as numeric
from harness.model_lab.declarative_archive_numeric import (
    ARCHIVE_CLAIM_SCOPE, ArchiveSearchRelease, measure_archive_search, measure_archive_baseline,
    validate_archive_search_release,
)
from harness.model_lab.declarative_archive_frozen import (
    fit_archive_frozen, freeze_archive_baseline, predict_archive_frozen, predict_archive_baseline,
    read_archive_frozen_manifest, read_archive_baseline_manifest,
)
from harness.model_lab.declarative_archive_contracts import ArchiveFrozenTrainingBinding
from harness.model_lab.declarative_archive_plan import ArchiveChronologyPlan,ArchivePublisherDescriptor
from harness.model_lab.declarative_archive_source import materialize_archive_partitions
from harness.model_lab.declarative_temporal_method import TemporalResearchMethod
from harness.model_lab.declarative_temporal_numeric import TemporalSearchRelease, measure_temporal_search
from harness.model_lab.declarative_temporal_receipt import TemporalPopulation


def _day(day):
    return (date(2010,1,1)+timedelta(days=day)).isoformat()


def _csv(header,rows):
    dest=io.StringIO(newline="");writer=csv.writer(dest,lineterminator="\r\n")
    writer.writerow(header);writer.writerows(rows)
    return dest.getvalue().encode("utf-8")


def _read(raw):
    return list(csv.DictReader(io.StringIO(raw.decode(),newline="")))


def _case(*,metric="mae",comparator="constant_median",calendar_predictor=False,clock_format="iso-day",outliers=False):
    timestamp=clock_format=="local-timestamp-calendar-day"
    grain=["observation_day"] if timestamp else ["observation_day","slot"]
    method=TemporalResearchMethod.model_validate({"schema_version":"temporal-research-method.v1",
        "metric_id":metric,"comparison_rule_id":comparator,"criterion_mode":"absolute",
        "max_score":20.0,"min_gain":None,"seed":53})
    d=ArchivePublisherDescriptor.model_validate({"schema_version":"archive-publisher-descriptor.v1",
        "table_id":"input","clock_format":clock_format,"observation_coverage":{"start":_day(0),"end":_day(80)},
        "columns":[{"name":name,"role":role,"data_type":kind,"unit":None} for name,role,kind in
            (("observation_day","clock","timestamp" if timestamp else "date"),("slot","input" if calendar_predictor else "key","integer"),("x","input","number"),
             ("z","input","number"),("outcome","outcome","number"))],
        "documented_observation_dates":[{"observation_date_col":"observation_day","description":"Recorded period."}],
        "documented_grain_keys":[grain],"observation_description":"Two documented separate observations per period.",
        "documented_row_grain":{"kind":"separate_observation_rows_documented","description":"Each row is one period and slot."},
        "documented_feature_semantics":[{"feature_col":name,"relationship":"same_period_measured",
            "description":"Independent measured same-period numeric input."} for name in ("x","z")] +
            ([{"feature_col":"slot","relationship":"same_period_calendar_component",
               "description":"Documented hour within the observation day; both numeric input and physical grain component."}]
             if calendar_predictor else [])})
    p=ArchiveChronologyPlan.model_validate({"schema_version":"archive-chronology-plan.v1","task":"regression",
        "target_col":"outcome","feature_cols":["x","z"]+(["slot"] if calendar_predictor else []),"grain_columns":grain,
        "row_grain_table":None,"observation_date_col":"observation_day","clock_format":clock_format,
        "search_windows":[{"fold_id":"fold-1","train_cutoff":_day(15),"validation_start":_day(17),"validation_end":_day(22)},
                          {"fold_id":"fold-2","train_cutoff":_day(30),"validation_start":_day(34),"validation_end":_day(40)}],
        "freeze_cutoff":_day(44),"confirmation_start":_day(47),"confirmation_end":_day(56),
        "final_start":_day(60),"final_end":_day(80),"claim_scope":ARCHIVE_CLAIM_SCOPE,
        "method":method.model_dump(mode="json"),"rationale":"Earlier observed periods and later archival comparison only."})
    # Source intentionally not sorted by observation date. Non-Search target
    # strings cannot be parsed as numbers, proving Search doesn't consume them.
    rows=[]
    for day in reversed(range(80)):
        for slot in (1,0):
            x=day*2+slot
            label=2*x+1+(80 if outliers and x%5==1 else 0) if day<30 or 34<=day<40 else "UNAVAILABLE_TO_SEARCH"
            observed=_day(day)
            if clock_format=="dmy-slash-day":
                observed=date.fromisoformat(observed).strftime("%d/%m/%Y")
            elif timestamp:
                observed+= " 23:59:59" if slot else " 00:00:00"
            rows.append([observed,slot,x,x%7,label])
    raw=_csv(["observation_day","slot","x","z","outcome"],rows)
    parts=materialize_archive_partitions(raw,p,d,expected_source_sha256=sha256(raw).hexdigest(),
        expected_plan_sha256=p.plan_sha256,descriptor_sha256=d.descriptor_sha256,role_evidence_sha256="a"*64)
    release=ArchiveSearchRelease(parts.receipt,parts.folds,parts.frozen_search_csv,parts.frozen_search_indices)
    pins=dict(expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_plan_sha256=p.plan_sha256,
              expected_method_sha256=method.method_sha256,expected_authority_sha256="b"*64)
    return release,p,method,pins,raw


def _action(estimator_id="linear_regularized",objective="mse",feature_cols=None,params=None):
    return json_bytes({"action":"submit_candidate","experiment":{"estimator_id":estimator_id,
        "objective":objective,"feature_cols":["x"] if feature_cols is None else feature_cols,
        "params":{"alpha":0} if params is None else params}})


def _baseline(rule_id):
    return json_bytes({"action":"measure_baseline","experiment":{"rule_id":rule_id}})


def _binding(measurement,candidate_id,baseline_id,kind="candidate"):
    fields=("source_sha256","training_sha256","training_membership_sha256","training_rows","plan_sha256",
            "descriptor_sha256","role_evidence_sha256","dev_receipt_sha256","authority_sha256","method_sha256",
            "engine_sha256","experiment_sha256","measurement_sha256")
    return ArchiveFrozenTrainingBinding(**{key:getattr(measurement,key) for key in fields},
        search_evidence_sha256="c"*64,freeze_choice_sha256="d"*64,candidate_id=candidate_id,
        baseline_id=baseline_id,artifact_kind=kind,study_mode=ARCHIVE_CLAIM_SCOPE)


@pytest.mark.parametrize("comparator",["constant_mean","constant_median"])
def test_actual_archive_ridge_and_named_rule_exact_frozen_union(comparator):
    release,plan,method,pins,raw=_case(comparator=comparator)
    model=measure_archive_search(_action(),release,plan,method,**pins)
    baseline=measure_archive_baseline(_baseline(comparator),release,plan,method,**pins)
    assert model.source_sha256==sha256(raw).hexdigest() and model.mean_score<1e-6<baseline.mean_score
    assert model.training_rows==baseline.training_rows==72
    assert model.selection_id.startswith("archive-candidate-") and baseline.selection_id.startswith("archive-baseline-")
    assert model.role_facts()["claim_scope"]==ARCHIVE_CLAIM_SCOPE
    assert model.role_facts()["official_evaluation"] is False
    assert model.source_sha256 not in json.dumps(model.role_facts())
    assert b"UNAVAILABLE_TO_SEARCH" not in release.frozen_search_csv
    assert not any(hasattr(release,key) for key in ("confirmation_csv","holdout_csv","excluded_indices","full_development_csv"))
    statistic=np.mean if comparator=="constant_mean" else np.median
    for item,fold in zip(baseline.fold_scores,release.folds,strict=True):
        train=np.array([float(row["outcome"]) for row in _read(fold.training_csv)])
        valid=np.array([float(row["outcome"]) for row in _read(fold.validation_csv)])
        assert item.score==pytest.approx(np.abs(valid-statistic(train)).mean())
        assert (item.training_rows,item.validation_rows)==(len(train),len(valid))
    b=_binding(model,model.selection_id,baseline.selection_id)
    bb=_binding(baseline,model.selection_id,baseline.selection_id,"baseline")
    artifact=fit_archive_frozen(release,plan,method,model,b)
    base=freeze_archive_baseline(release,plan,method,baseline,bb)
    info=read_archive_frozen_manifest(artifact,sha256(artifact).hexdigest(),b)
    assert info["schema_version"]=="trusted-archive-numeric-model.v4" and info["claim_scope"]==ARCHIVE_CLAIM_SCOPE
    assert info["binding"]["study_mode"]==ARCHIVE_CLAIM_SCOPE and "model" not in info
    predicted=predict_archive_frozen(artifact,sha256(artifact).hexdigest(),b,b"x\n1\n4\n101\n")
    np.testing.assert_allclose(predicted,[3,9,203],atol=1e-6)
    base_info=read_archive_baseline_manifest(base,sha256(base).hexdigest(),bb)
    value=statistic([float(row["outcome"]) for row in _read(release.frozen_search_csv)])
    assert base_info["prediction"]==value and base_info["claim_scope"]==ARCHIVE_CLAIM_SCOPE
    assert np.all(predict_archive_baseline(base,sha256(base).hexdigest(),bb,3)==value)


@pytest.mark.parametrize("objective",["mse","mae"])
def test_actual_archive_hist_gbdt_loss_rmse_and_inert_replay(objective):
    release,plan,method,pins,_=_case(metric="rmse",comparator=None)
    model=measure_archive_search(_action("hist_gbdt",objective,["z","x"],
        {"max_iter":6,"min_samples_leaf":3,"max_depth":3}),release,plan,method,**pins)
    assert np.isfinite(model.mean_score) and model.experiment["objective"]==objective and model.metric_id=="rmse"
    b=_binding(model,model.selection_id,None)
    artifact=fit_archive_frozen(release,plan,method,model,b)
    out=predict_archive_frozen(artifact,sha256(artifact).hexdigest(),b,b"z,x\n2,12\n3,19\n")
    assert out.shape==(2,) and np.isfinite(out).all()
    assert read_archive_frozen_manifest(artifact,sha256(artifact).hexdigest(),b)["feature_cols"]==["z","x"]


@pytest.mark.parametrize("objective",["mse","mae"])
def test_only_exact_search_fold_fits_and_validation_inputs(monkeypatch,objective):
    release,plan,method,pins,_=_case()
    calls=[];original=numeric.make_standard_estimator
    class Spy:
        def __init__(self,m):self.m=m
        def fit(self,X,y):calls.append(("fit",X[:,0].tolist(),y.tolist()));self.m.fit(X,y)
        def predict(self,X):calls.append(("predict",X[:,0].tolist()));return self.m.predict(X)
    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *a,**k:Spy(original(*a,**k)))
    measure_archive_search(_action(objective=objective),release,plan,method,**pins)
    expected=[]
    for fold in release.folds:
        train=_read(fold.training_csv);val=_read(fold.validation_csv)
        expected.extend([("fit",[float(r["x"]) for r in train],[float(r["outcome"]) for r in train]),
                         ("predict",[float(r["x"]) for r in val])])
    assert calls==expected


def test_bad_receipts_and_semantic_changes_reject_before_estimator(monkeypatch):
    release,plan,method,pins,_=_case()
    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *a,**k:pytest.fail("No fit of invalid archive."))
    first=release.folds[0]
    bad=[replace(release,frozen_search_indices=tuple(reversed(release.frozen_search_indices))),
         replace(release,folds=(replace(first,training_indices=first.validation_indices),*release.folds[1:])),
         replace(release,folds=(replace(first,training_csv=first.validation_csv),*release.folds[1:])),
         replace(release,folds=tuple(reversed(release.folds))),
         replace(release,frozen_search_csv=release.frozen_search_csv+b"\r\n"),
         TemporalSearchRelease(release.dev_receipt,release.folds,release.frozen_search_csv,release.frozen_search_indices)]
    for obj in bad:
        with pytest.raises(ValueError):measure_archive_search(_action(),obj,plan,method,**pins)
    for key in ("expected_dev_receipt_sha256","expected_plan_sha256","expected_method_sha256"):
        with pytest.raises(ValueError):measure_archive_search(_action(),release,plan,method,**(pins|{key:"0"*64}))
    changed=method.model_copy(update={"seed":123})
    with pytest.raises(ValueError):measure_archive_search(_action(),release,plan,changed,**(pins|{"expected_method_sha256":changed.method_sha256}))
    with pytest.raises(ValueError):measure_temporal_search(_action(),release,plan,method,**pins)
    for col in ("outcome","observation_day","slot","unknown"):
        with pytest.raises(ValueError):measure_archive_search(_action(feature_cols=[col]),release,plan,method,**pins)
    for objective in ("rmse","huber","quantile","absolute_error",None):
        with pytest.raises(ValueError):measure_archive_search(_action(objective=objective),release,plan,method,**pins)
    for params in ({"quantile":0.5},{"max_iter":10},{"tol":0.01},{"solver":"highs"},{"alpha":True},{"alpha":-1}):
        with pytest.raises(ValueError):measure_archive_search(_action(objective="mae",params=params),release,plan,method,**pins)
    # Other modes do not gain a new estimator/parameter contract implicitly.
    from harness.model_lab.declarative_temporal_numeric import validate_temporal_model_experiment
    with pytest.raises(ValueError):
        validate_temporal_model_experiment(json.loads(_action(objective="mae"))["experiment"],plan.feature_cols,plan.target_col)
    with pytest.raises(ValueError):measure_archive_baseline(_baseline("constant_mean"),release,plan,method,**pins)


@pytest.mark.parametrize("clock_format",["iso-day","dmy-slash-day","local-timestamp-calendar-day"])
def test_forged_hash_consistent_projection_does_not_misassign_same_day(monkeypatch,clock_format):
    release,plan,method,pins,_=_case(clock_format=clock_format)
    # Even a structurally self-consistent forged receipt with caller-updated
    # pin cannot put a same-day validation observation in the first train.
    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *a,**k:pytest.fail("No fit after date mismatch."))
    first=release.folds[0];commit=release.dev_receipt.folds[0]
    valid_ordinal=first.validation_indices[0];train_ordinal=first.training_indices[0]
    all_rows=list(csv.reader(io.StringIO(release.frozen_search_csv.decode(),newline="")))
    row_by_idx=dict(zip(release.frozen_search_indices,all_rows[1:],strict=True))
    train=tuple(sorted((set(first.training_indices)-{train_ordinal})|{valid_ordinal}))
    val=tuple(sorted((set(first.validation_indices)-{valid_ordinal})|{train_ordinal}))
    traw=_csv(all_rows[0],[row_by_idx[i] for i in train]);vraw=_csv(all_rows[0],[row_by_idx[i] for i in val])
    pop=lambda r,idx:TemporalPopulation(len(idx),sha256(r).hexdigest(),canonical_sha256(list(idx)))
    forged_receipt=replace(release.dev_receipt,folds=(replace(commit,training=pop(traw,train),validation=pop(vraw,val)),*release.dev_receipt.folds[1:]))
    forged=replace(release,dev_receipt=forged_receipt,folds=(replace(first,training_indices=train,validation_indices=val,
        training_csv=traw,validation_csv=vraw),*release.folds[1:]))
    with pytest.raises(ValueError):measure_archive_search(_action(),forged,plan,method,
        **(pins|{"expected_dev_receipt_sha256":forged_receipt.receipt_sha256}))


def test_archive_frozen_artifact_cannot_change_binding_schema_scope_or_inputs():
    release,plan,method,pins,_=_case(comparator=None)
    model=measure_archive_search(_action(),release,plan,method,**pins)
    b=_binding(model,model.selection_id,None)
    artifact=fit_archive_frozen(release,plan,method,model,b);digest=sha256(artifact).hexdigest()
    for field in ("measurement_sha256","engine_sha256","training_sha256"):
        with pytest.raises(ValueError):fit_archive_frozen(release,plan,method,model,replace(b,**{field:"0"*64}))
    for change in ({"claim_scope":"prospective"},{"schema_version":"trusted-temporal-numeric-model.v3"}):
        forged=json_bytes(json.loads(artifact)|change)
        with pytest.raises(ValueError):read_archive_frozen_manifest(forged,sha256(forged).hexdigest(),b)
    for bad in (b"x,outcome\n1,2\n",b"observation_day\n2010-01-01\n",b"z\n2\n",b"x\nNaN\n"):
        with pytest.raises(ValueError):predict_archive_frozen(artifact,digest,b,bad)


def test_explicit_documented_calendar_grain_input_is_not_an_opaque_identity():
    release,plan,method,pins,_=_case(comparator=None,calendar_predictor=True)
    model=measure_archive_search(_action(feature_cols=["slot","x"]),release,plan,method,**pins)
    b=_binding(model,model.selection_id,None)
    artifact=fit_archive_frozen(release,plan,method,model,b)
    info=read_archive_frozen_manifest(artifact,sha256(artifact).hexdigest(),b)
    assert info["feature_cols"]==["slot","x"] and model.mean_score<1e-2
    np.testing.assert_allclose(predict_archive_frozen(artifact,sha256(artifact).hexdigest(),b,b"slot,x\n1,10\n"),[21],atol=1e-2)


@pytest.mark.parametrize("clock_format",["dmy-slash-day","local-timestamp-calendar-day"])
def test_explicit_archive_clock_format_actual_fit_freeze_and_label_free_replay(clock_format):
    release,plan,method,pins,raw=_case(clock_format=clock_format)
    # Same exact source ordinals as ISO-day; different physical CSV identity.
    iso,_,_,_,_=_case()
    assert release.frozen_search_indices==iso.frozen_search_indices
    assert release.dev_receipt.frozen_search.membership_sha256==iso.dev_receipt.frozen_search.membership_sha256
    assert release.dev_receipt.frozen_search.csv_sha256!=iso.dev_receipt.frozen_search.csv_sha256
    assert release.frozen_search_csv!=iso.frozen_search_csv and b"UNAVAILABLE_TO_SEARCH" not in release.frozen_search_csv
    for fold,iso_fold in zip(release.folds,iso.folds,strict=True):
        assert fold.training_indices==iso_fold.training_indices and fold.validation_indices==iso_fold.validation_indices
        assert fold.training_csv!=iso_fold.training_csv and fold.validation_csv!=iso_fold.validation_csv
    if clock_format=="local-timestamp-calendar-day":
        # Full original timestamps are unique physical observations, while
        # their printed days are shared grouping keys, not inferred UTC.
        assert plan.grain_columns==["observation_day"]
        observed=[r["observation_day"] for r in _read(release.frozen_search_csv)]
        assert len(set(observed))==72 and len({v[:10] for v in observed})==36
        assert any(v.endswith("00:00:00") for v in observed) and any(v.endswith("23:59:59") for v in observed)
    with pytest.raises(ValueError):
        measure_archive_search(_action(feature_cols=["observation_day"]),release,plan,method,**pins)
    model=measure_archive_search(_action(),release,plan,method,**pins)
    baseline=measure_archive_baseline(_baseline("constant_median"),release,plan,method,**pins)
    assert model.training_rows==baseline.training_rows==72 and model.mean_score<1e-6
    assert model.source_sha256==sha256(raw).hexdigest()
    b=_binding(model,model.selection_id,baseline.selection_id)
    bb=_binding(baseline,model.selection_id,baseline.selection_id,"baseline")
    artifact=fit_archive_frozen(release,plan,method,model,b)
    base=freeze_archive_baseline(release,plan,method,baseline,bb)
    assert read_archive_frozen_manifest(artifact,sha256(artifact).hexdigest(),b)["claim_scope"]==ARCHIVE_CLAIM_SCOPE
    np.testing.assert_allclose(predict_archive_frozen(artifact,sha256(artifact).hexdigest(),b,b"x\n6\n42\n"),[13,85],atol=1e-6)
    value=np.median([float(row["outcome"]) for row in _read(release.frozen_search_csv)])
    assert np.all(predict_archive_baseline(base,sha256(base).hexdigest(),bb,2)==value)


@pytest.mark.parametrize("clock_format,bad",[
    ("dmy-slash-day","2010-01-01"),("dmy-slash-day","1/01/2010"),("dmy-slash-day","31/02/2010"),
    ("local-timestamp-calendar-day","2010-01-01T00:00:00Z"),
    ("local-timestamp-calendar-day","2010-01-01 24:00:00"),
    ("local-timestamp-calendar-day","2010-01-01 00:00:00+01:00"),
])
def test_hash_consistent_release_with_wrong_observation_grammar_cannot_fit(monkeypatch,clock_format,bad):
    release,plan,method,pins,_=_case(clock_format=clock_format)
    # Invalid observation text could not come from the trusted kernel. Forge
    # every relevant disclosed-slice digest and pin anyway, to exercise the
    # independent Search-only parser rather than a simple hash mismatch.
    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *a,**k:pytest.fail("Invalid date must not reach fit."))
    all_rows=list(csv.reader(io.StringIO(release.frozen_search_csv.decode(),newline="")))
    row_by_idx=dict(zip(release.frozen_search_indices,all_rows[1:],strict=True))
    first=release.frozen_search_indices[0]
    row_by_idx[first][0]=bad
    pop=lambda raw,idx:TemporalPopulation(len(idx),sha256(raw).hexdigest(),canonical_sha256(list(idx)))
    project=lambda idx:_csv(all_rows[0],[row_by_idx[i] for i in idx])
    folds=[];commits=[]
    for fold,commit in zip(release.folds,release.dev_receipt.folds,strict=True):
        traw,vraw=project(fold.training_indices),project(fold.validation_indices)
        folds.append(replace(fold,training_csv=traw,validation_csv=vraw))
        commits.append(replace(commit,training=pop(traw,fold.training_indices),validation=pop(vraw,fold.validation_indices)))
    frozen=project(release.frozen_search_indices)
    receipt=replace(release.dev_receipt,folds=tuple(commits),frozen_search=pop(frozen,release.frozen_search_indices))
    forged=replace(release,dev_receipt=receipt,folds=tuple(folds),frozen_search_csv=frozen)
    with pytest.raises(ValueError,match="Archive Search projection could not be verified"):
        measure_archive_search(_action(),forged,plan,method,**(pins|{"expected_dev_receipt_sha256":receipt.receipt_sha256}))


def test_linear_median_training_not_scoring_metric_and_exact_stock_export():
    from sklearn.linear_model import QuantileRegressor
    release,plan,method,pins,_=_case(metric="rmse",comparator=None,outliers=True)
    median=measure_archive_search(_action(objective="mae"),release,plan,method,**pins)
    ridge=measure_archive_search(_action(objective="mse"),release,plan,method,**pins)
    assert median.training_membership_sha256==ridge.training_membership_sha256
    assert median.dev_receipt_sha256==ridge.dev_receipt_sha256
    assert median.selection_id!=ridge.selection_id and median.mean_score!=ridge.mean_score
    # Check native median training and the independent RMSE calculation fold by fold.
    def xy(raw):
        rows=_read(raw)
        return np.array([[float(r["x"])] for r in rows]),np.array([float(r["outcome"]) for r in rows])
    def median_reference(raw):
        X,y=xy(raw)
        return QuantileRegressor(quantile=0.5,alpha=0,solver="highs",
                                 solver_options={"threads":1}).fit(X,y)
    for score,fold in zip(median.fold_scores,release.folds,strict=True):
        Xv,yv=xy(fold.validation_csv)
        preds=median_reference(fold.training_csv).predict(Xv)
        assert score.score==pytest.approx(np.sqrt(np.mean((preds-yv)**2)))
        assert score.score!=pytest.approx(np.mean(np.abs(preds-yv)))
    binding=_binding(median,median.selection_id,None)
    artifact=fit_archive_frozen(release,plan,method,median,binding)
    digest=sha256(artifact).hexdigest()
    manifest=read_archive_frozen_manifest(artifact,digest,binding)
    assert (manifest["estimator_id"],manifest["objective"],manifest["metric_id"])==("linear_regularized","mae","rmse")
    reference=median_reference(release.frozen_search_csv)
    raw=json.loads(artifact)["model"]
    np.testing.assert_array_equal(raw["coef"],[reference.coef_])
    np.testing.assert_array_equal(raw["intercept"],[reference.intercept_])
    replay=predict_archive_frozen(artifact,digest,binding,b"x\n-4\n0\n12.25\n104\n")
    np.testing.assert_array_equal(replay,reference.predict(np.array([[-4.],[0],[12.25],[104]])))
    # A different fit cannot inherit the measured median selection or artifact.
    with pytest.raises(ValueError):fit_archive_frozen(release,plan,method,ridge,binding)
