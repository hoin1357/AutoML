"""Stage 14, invented observations only. No provider, dataset, durable ledger, nor official result."""

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness import equivalence_fixture_worker as w, equivalence_actual_controller as ctrl
from harness.model_lab import declarative_equivalence_actual_frozen as actual
from harness.model_lab import declarative_equivalence_fixture_frozen as fixture
from test_declarative_equivalence_fixture_frozen import _args, _case
from test_equivalence_fixture_worker import fixture as search_fixture, choice


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_closed_role_schema_exact_per_estimator_loss_bounds(task):
    _, _, profile = search_fixture(task)
    for eid in w._IDS:
        losses = ("mse", "mae") if task == "regression" else ("logloss",)
        for loss in (*losses, "huber", "mse" if task != "regression" else "logloss", None):
            turn = choice(task, eid)
            exp = turn["experiment"]
            exp["objective"] = loss
            del exp["preprocessing"]["features"]["shade"]
            exp["feature_cols"] = ["x"]
            for params in ({}, {"max_iter": 4}, {"alpha": 1}, {"loss": "mae"}):
                exp["params"] = params
                ok = loss in losses and set(params) <= w.dev.parameter_limits(task,eid,loss).keys()
                native = turn | {"confirmation_policy": {
                    "direction": "minimize", "pass_rule": "gain_at_least", "minimum_gain": 0}}
                for wire, schema in ((turn,w._schema(task)), (native,ctrl._search_schema(task))):
                    # A oneOf match is unique: neither a default objective nor an estimator-only fallback.
                    assert Draft202012Validator(schema).is_valid(wire) is ok
                if ok:
                    assert w._choice(turn,profile)[1].objective == loss
                else:
                    with pytest.raises(ValueError):
                        w._choice(turn,profile)


@pytest.mark.parametrize("eid", ["linear_regularized", "hist_gbdt"])
def test_same_search_mae_in_both_inert_routes_selects_native_loss_not_scoring_metric(eid,monkeypatch):
    # Explicit MAE training, RMSE *evaluation*. Metric/policy/baseline stay independent.
    view, binding, role = _case(estimator=eid, metric="rmse", rule="constant_mean")
    exp = role["experiment"]
    exp.update(objective="mae", feature_cols=["sensor"])
    del exp["preprocessing"]["features"]["switch"]
    args = _args(view,binding,role)
    profile = args["profile"]
    observed = []
    factory = w.dev.make_standard_estimator
    def inspect(*aa, **kw):
        assert kw["objective"]=="mae" and aa[0]==eid
        model = factory(*aa,**kw)
        if eid == "linear_regularized":
            assert isinstance(model,QuantileRegressor) and model.quantile == .5
        else:
            assert isinstance(model,HistGradientBoostingRegressor) and model.loss == "absolute_error"
        observed.append(model)
        return model
    for mod in (w.dev,actual,fixture):
        monkeypatch.setattr(mod,"make_standard_estimator",inspect)
    with w.threadpool_limits(limits=1):
        measured = w._measure_view(view,view.projection_sha256,*w._choice(role,profile))
    assert len(observed)==len(view.folds) and measured["search_rows"]==profile["row_count"]
    args["measurement_sha256"]=sha256(json_bytes(measured))
    test_blob=fixture.fit_fixture_frozen(**args)
    pins={k:"8"*64 for k in actual.PINS}
    for k in ("source_binding_sha256","descriptor_sha256","outer_plan_sha256","inner_plan_sha256",
              "inner_role_evidence_sha256","outer_derivation_sha256","search_sha256"):
        pins[k]=getattr(view,k)
    pins.update(search_projection_sha256=view.projection_sha256, choice_sha256=sha256(json_bytes(role)),
                engine_sha256=actual.engine_sha256(), measurement_sha256=args["measurement_sha256"])
    native_blob=actual.fit_actual_frozen(search_view=view, pins=pins, profile=profile,
        header=["sensor","switch","result"], measure_choice=json_bytes(role),
        policy={"direction":"minimize","pass_rule":"gain_at_least","minimum_gain":7})
    assert len(observed)==len(view.folds)+2
    for mod in (w.dev,actual,fixture):
        monkeypatch.setattr(mod,"make_standard_estimator",lambda *a,**kw:pytest.fail("replay must not fit"))
    for blob, reader, wrong_reader, predict in (
        (native_blob,actual.read_actual_frozen_manifest,fixture.read_fixture_frozen_manifest,actual.predict_actual_frozen),
        (test_blob,fixture.read_fixture_frozen_manifest,actual.read_actual_frozen_manifest,fixture.predict_fixture_frozen)):
        pin=sha256(blob)
        manifest=reader(blob,pin)
        assert manifest["training_objective"]=="mae" and manifest["metric_id"]=="rmse"
        assert manifest["rule_id"]=="constant_mean" and manifest["training_rows"]==profile["row_count"]
        np.testing.assert_allclose(predict(blob,pin,b"sensor\n5\n42\n"),observed[-1].predict(np.array([[5.],[42.]])),
                                   rtol=1e-10,atol=1e-10)
        with pytest.raises(ValueError): wrong_reader(blob,pin)
        with pytest.raises(ValueError): predict(blob,pin,b"sensor,result\n2,9\n")
        altered=_llm_json.loads(blob)
        altered["measure_choice"]["experiment"]["objective"]="mse"
        edited=json_bytes(altered)
        with pytest.raises(ValueError): reader(edited,sha256(edited))
