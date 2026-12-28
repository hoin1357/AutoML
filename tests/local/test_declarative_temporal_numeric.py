"""Temporal Search/frozen numeric regression on invented evaluator releases only."""
from dataclasses import replace
from hashlib import sha256
import json
import math

import numpy as np
import pytest

from harness._artifact_io import json_bytes
from harness.model_lab import declarative_temporal_numeric as numeric
from harness.model_lab.declarative_temporal_numeric import (
    TemporalSearchRelease, measure_temporal_search, measure_temporal_baseline, score_temporal_metric,
)
from harness.model_lab.declarative_temporal_frozen import (
    fit_temporal_frozen, freeze_temporal_baseline, predict_temporal_frozen, predict_temporal_baseline,
    read_temporal_frozen_manifest, read_temporal_baseline_manifest,
)
from harness.model_lab.declarative_temporal_contracts import TemporalFrozenTrainingBinding
from harness.model_lab.declarative_temporal_method import TemporalResearchMethod
from test_declarative_temporal_partition import _plan, _materialize, _csv, _rows, _read


def _method(**updates):
    return TemporalResearchMethod.model_validate({
        "schema_version":"temporal-research-method.v1","metric_id":"mae",
        "comparison_rule_id":"constant_median","criterion_mode":"absolute","max_score":10.0,
        "min_gain":None,"seed":42} | updates)


def _case(method=None):
    rows,plan=_rows(),_plan()
    parts=_materialize(_csv(rows),plan)
    release=TemporalSearchRelease(parts.receipt,parts.folds,parts.frozen_search_csv,parts.frozen_search_indices)
    method=method or _method()
    pins=dict(expected_dev_receipt_sha256=parts.receipt.receipt_sha256,expected_plan_sha256=plan.plan_sha256,
              expected_method_sha256=method.method_sha256,expected_authority_sha256="1"*64)
    return release,plan,method,pins


def _action(estimator_id="linear_regularized",objective="mse",feature_cols=None,params=None):
    return json_bytes({"action":"submit_candidate","experiment":{
        "estimator_id":estimator_id,"objective":objective,"feature_cols":["x"] if feature_cols is None else feature_cols,
        "params":{"alpha":0} if params is None else params}})


def _baseline(rule_id="constant_median"):
    return json_bytes({"action":"measure_baseline","experiment":{"rule_id":rule_id}})


def _binding(measurement,candidate_id,baseline_id,kind="candidate"):
    fields=("source_sha256","training_sha256","training_membership_sha256","training_rows","plan_sha256",
            "descriptor_sha256","role_evidence_sha256","dev_receipt_sha256","authority_sha256","method_sha256",
            "engine_sha256","experiment_sha256","measurement_sha256")
    return TemporalFrozenTrainingBinding(**{key:getattr(measurement,key) for key in fields},
        search_evidence_sha256="2"*64,freeze_choice_sha256="3"*64,candidate_id=candidate_id,
        baseline_id=baseline_id,artifact_kind=kind)


def test_real_ridge_and_named_baseline_search_and_frozen_exact_union_prediction():
    release,plan,method,pins=_case()
    model=measure_temporal_search(_action(),release,plan,method,**pins)
    baseline=measure_temporal_baseline(_baseline(),release,plan,method,**pins)
    assert model.mean_score<1e-6 and baseline.mean_score>model.mean_score
    assert model.training_rows==baseline.training_rows==release.dev_receipt.frozen_search.rows
    assert model.selection_id.startswith("temporal-candidate-")
    assert baseline.selection_id.startswith("temporal-baseline-")
    for item,fold in zip(baseline.fold_scores,release.folds,strict=True):
        train_y=np.array([float(row[7]) for row in _read(fold.training_csv)])
        valid_y=np.array([float(row[7]) for row in _read(fold.validation_csv)])
        assert item.score==pytest.approx(np.abs(valid_y-np.median(train_y)).mean())
        assert item.training_rows==len(train_y) and item.validation_rows==len(valid_y)
    assert model.role_facts()["experiment"]=={"estimator_id":"linear_regularized","objective":"mse","feature_cols":["x"],"params":{"alpha":0}}
    assert model.role_facts()["official_evaluation"] is False
    assert model.source_sha256 not in json.dumps(model.role_facts())
    assert not hasattr(release,"confirmation_csv") and not hasattr(release,"excluded_indices")

    binding=_binding(model,model.selection_id,baseline.selection_id)
    base_binding=_binding(baseline,model.selection_id,baseline.selection_id,"baseline")
    artifact=fit_temporal_frozen(release,plan,method,model,binding)
    base_artifact=freeze_temporal_baseline(release,plan,method,baseline,base_binding)
    info=read_temporal_frozen_manifest(artifact,sha256(artifact).hexdigest(),binding)
    assert info["schema_version"]=="trusted-temporal-numeric-model.v3"
    assert info["feature_cols"]==["x"] and info["training_rows"]==model.training_rows
    assert info["objective"]=="mse" and info["metric_id"]=="mae"
    assert "model" not in info  # no learned coefficients in metadata
    predicted=predict_temporal_frozen(artifact,sha256(artifact).hexdigest(),binding,b"x\n5\n20\n50\n")
    np.testing.assert_allclose(predicted,[10,40,100],atol=1e-6)
    expected_median=np.median([float(row[7]) for row in _read(release.frozen_search_csv)])
    base_info=read_temporal_baseline_manifest(base_artifact,sha256(base_artifact).hexdigest(),base_binding)
    assert base_info["prediction"]==expected_median
    assert np.all(predict_temporal_baseline(base_artifact,sha256(base_artifact).hexdigest(),base_binding,3)==expected_median)


@pytest.mark.parametrize("objective",["mse","mae"])
def test_histogram_native_explicit_loss_exports_inert_model_and_rmse_eval(objective):
    release,plan,method,pins=_case(_method(metric_id="rmse",comparison_rule_id=None))
    model=measure_temporal_search(_action("hist_gbdt",objective,["x","z"],
        {"max_iter":6,"min_samples_leaf":3,"max_depth":3}),release,plan,method,**pins)
    assert math.isfinite(model.mean_score)
    assert model.experiment["objective"]==objective and model.metric_id=="rmse"
    binding=_binding(model,model.selection_id,None)
    artifact=fit_temporal_frozen(release,plan,method,model,binding)
    info=read_temporal_frozen_manifest(artifact,sha256(artifact).hexdigest(),binding)
    assert info["feature_cols"]==["x","z"] and info["objective"]==objective
    predictions=predict_temporal_frozen(artifact,sha256(artifact).hexdigest(),binding,b"x,z\n10,10\n50,50\n")
    assert predictions.shape==(2,) and np.isfinite(predictions).all()
    with pytest.raises(ValueError):
        measure_temporal_baseline(_baseline(),release,plan,method,**pins)


def test_only_exact_fold_training_rows_and_label_free_validation_predict(monkeypatch):
    release,plan,method,pins=_case()
    calls=[]
    original=numeric.make_standard_estimator

    class Observer:
        def __init__(self,estimator):
            self.estimator=estimator
        def fit(self,X,y):
            calls.append(("fit",X[:,0].tolist(),y.tolist()))
            self.estimator.fit(X,y)
        def predict(self,X):
            calls.append(("predict",X[:,0].tolist()))
            return self.estimator.predict(X)

    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *args,**kwargs:Observer(original(*args,**kwargs)))
    measure_temporal_search(_action(),release,plan,method,**pins)
    expected=[]
    for fold in release.folds:
        train=_read(fold.training_csv);valid=_read(fold.validation_csv)
        expected.extend([("fit",[float(row[5]) for row in train],[float(row[7]) for row in train]),
                         ("predict",[float(row[5]) for row in valid])])
    assert calls==expected


def test_changed_release_membership_bytes_identity_and_method_block_before_fit(monkeypatch):
    release,plan,method,pins=_case()
    def forbidden(*args,**kwargs):
        pytest.fail("Unadmitted temporal input must not reach estimator.")
    monkeypatch.setattr(numeric,"make_standard_estimator",forbidden)
    first=release.folds[0]
    invalid_releases=[
        replace(release,frozen_search_csv=release.frozen_search_csv.replace(b'0,2020-',b'9,2020-',1)),
        replace(release,frozen_search_indices=tuple(reversed(release.frozen_search_indices))),
        replace(release,folds=(replace(first,training_indices=first.validation_indices),*release.folds[1:])),
        replace(release,folds=(replace(first,training_csv=first.validation_csv),*release.folds[1:])),
        replace(release,folds=tuple(reversed(release.folds))),
    ]
    # The replacement above can be a no-op depending on original CSV;
    # explicitly require every mutated test bundle differs from its source.
    for bad in invalid_releases:
        assert bad!=release
        with pytest.raises(ValueError):
            measure_temporal_search(_action(),bad,plan,method,**pins)
    for key in ("expected_dev_receipt_sha256","expected_plan_sha256","expected_method_sha256"):
        with pytest.raises(ValueError):
            measure_temporal_search(_action(),release,plan,method,**(pins|{key:"0"*64}))
    with pytest.raises(ValueError):
        measure_temporal_search(_action(),release,plan,_method(metric_id="rmse"),**pins)


def test_no_semantic_fallback_unsupported_targets_features_losses_params_or_rule(monkeypatch):
    release,plan,method,pins=_case()
    monkeypatch.setattr(numeric,"make_standard_estimator",lambda *a,**k:pytest.fail("Reject before fit."))
    trials=[_action(feature_cols=[name]) for name in ("outcome","obs_id","origin_day","settled_day",
                                                    "published_day","known_day","unapproved")]
    trials += [_action(objective="mae"),_action(objective="rmse"),_action("hist_gbdt","rmse",params={}),
               _action(params={"alpha":True}),_action(params={"seed":5}),_action("hist_gbdt",params={"max_iter":101}),
               json_bytes({"action":"submit_candidate","experiment":{
                   "estimator_id":"linear_regularized","objective":"mse","feature_cols":["x"],
                   "params":{},"target_col":"other"}})]
    for action in trials:
        with pytest.raises(ValueError):
            measure_temporal_search(action,release,plan,method,**pins)
    with pytest.raises(ValueError):
        measure_temporal_baseline(_baseline("constant_mean"),release,plan,method,**pins)


def test_exact_selected_measurement_and_inert_manifest_prediction_guards():
    release,plan,method,pins=_case(_method(comparison_rule_id=None))
    model=measure_temporal_search(_action(),release,plan,method,**pins)
    binding=_binding(model,model.selection_id,None)
    artifact=fit_temporal_frozen(release,plan,method,model,binding)
    digest=sha256(artifact).hexdigest()
    for changes in ({"measurement_sha256":"0"*64},{"engine_sha256":"0"*64},
                    {"training_sha256":"0"*64},{"experiment_sha256":"0"*64},
                    {"candidate_id":"temporal-candidate-"+"a"*24}):
        with pytest.raises(ValueError):
            wrong=replace(binding,**changes)
            fit_temporal_frozen(release,plan,method,model,wrong)
    for bad in (b"x,outcome\n1,2\n",b"origin_day\n2020-01-01\n",b"z\n2\n",b"x\nNaN\n",b"x\n 1\n"):
        with pytest.raises(ValueError):
            predict_temporal_frozen(artifact,digest,binding,bad)
    with pytest.raises(ValueError):
        predict_temporal_frozen(artifact,"0"*64,binding,b"x\n1\n")
    payload=json.loads(artifact);payload["model"]["coef"]=[[1,2,3]]
    tampered=json_bytes(payload)
    with pytest.raises(ValueError):
        predict_temporal_frozen(tampered,sha256(tampered).hexdigest(),binding,b"x\n1\n")


def test_mae_and_rmse_are_actual_distinct_metrics_not_loss_alias():
    y=np.array([0,2,9]);pred=np.array([1,1,1])
    assert score_temporal_metric("mae",y,pred)==pytest.approx(10/3)
    assert score_temporal_metric("rmse",y,pred)==pytest.approx(math.sqrt(66/3))
    with pytest.raises(ValueError):
        score_temporal_metric("mse",y,pred)
