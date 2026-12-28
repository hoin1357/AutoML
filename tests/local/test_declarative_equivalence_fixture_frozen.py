"""Inert artifacts on invented observations. Neither provider attestation nor official scoring."""
from copy import deepcopy
import csv
from dataclasses import replace
import io

import numpy as np
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
from harness import equivalence_fixture_worker as w
from harness.model_lab import declarative_equivalence_fixture_frozen as f
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_plan import EquivalencePlan
from harness.model_lab.declarative_equivalence_search_view import build_equivalence_search_profile
from harness.model_lab.declarative_equivalence_nested import build_nested_equivalence_partitions
from harness.model_lab.declarative_equivalence_partition import derive_equivalence_partitions
from harness.model_lab.declarative_feature_transform import TRANSFORM_VERSION
from test_equivalence_fixture_planning_transport import arrange, RoleDriver


def _profile(view, binding):
    return build_equivalence_search_profile(
        publisher_descriptor=binding.publisher_descriptor, descriptor=binding.descriptor, plan=binding.outer_plan,
        search_view=view, source_binding_sha256=binding.source_binding_sha256, expected_descriptor_sha256=view.descriptor_sha256,
        expected_plan_sha256=view.outer_plan_sha256, expected_inner_plan_sha256=view.inner_plan_sha256,
        expected_projection_sha256=view.projection_sha256)


def _args(view, binding, choice, *, measurement_sha256="4"*64, selection_sha256="5"*64):
    raw = json_bytes(choice)
    return dict(search_view=view, planning_binding=binding, profile=_profile(view, binding),
                expected_projection_sha256=view.projection_sha256, measure_choice=raw, expected_choice_sha256=sha256(raw),
                measurement_sha256=measurement_sha256, selection_sha256=selection_sha256)


def numeric_pair(view, binding, choice, *, measurement_sha256="4"*64, selection_sha256="5"*64):
    """Test-only fixture construction; passing hashes is NOT authenticating a measurement/role."""
    return f.fit_fixture_frozen(**_args(view, binding, choice, measurement_sha256=measurement_sha256,
                                        selection_sha256=selection_sha256))


def _csv(header, rows):
    sio = io.StringIO(newline="")
    wr = csv.writer(sio)
    wr.writerow(header)
    wr.writerows(rows)
    return sio.getvalue().encode()


def _case(task="regression", estimator="linear_regularized", metric="mae", rule="constant_mean"):
    args, outer, inner = arrange()
    pubdict = args["publisher_descriptor"].model_dump(mode="json")
    pubdict["columns"][1]["data_type"] = "categorical"
    pubdict["columns"][2]["data_type"] = "number" if task == "regression" else "categorical"
    pub = CombinedPublisherDescriptor.model_validate(pubdict)
    src = replace(args["source"], descriptor_sha256=pub.descriptor_sha256)
    desc = args["descriptor"].model_copy(update=dict(publisher_descriptor_sha256=pub.descriptor_sha256,
                                                     source_binding_sha256=src.binding_sha256))
    scope = replace(args["scope"], source_binding_sha256=src.binding_sha256, descriptor_sha256=desc.descriptor_sha256)
    args.update(publisher_descriptor=pub, source=src, descriptor=desc, scope=scope, expected_planning_sha256=scope.planning_sha256)
    outer["plan"].update(descriptor_sha256=desc.descriptor_sha256, task=task)
    inner["plan"].update(outer_plan_sha256=EquivalencePlan.model_validate(outer["plan"]).plan_sha256)
    session = EquivalenceFixturePlanningSession(**args)
    session.bind_fixture_host_once()
    b = session.run(RoleDriver(outer,inner))
    source = _csv(["sensor","switch","result"],
                  [(str(i),["a","NA","0"][i%3], f"{3*i+rep}" if task=="regression" else ["001"," 1","1.0"][rep])
                   for i in range(120) for rep in range(3 if task=="multiclass" else 2)])
    outer_parts = derive_equivalence_partitions(source,b.outer_plan,publisher_descriptor=pub,descriptor=desc,
        expected_source_sha256=sha256(source),expected_descriptor_sha256=desc.descriptor_sha256,
        expected_plan_sha256=b.outer_plan.plan_sha256,source_binding_sha256=src.binding_sha256,
        role_evidence_sha256=b.outer_role_evidence_sha256)
    nested = build_nested_equivalence_partitions(outer_parts.development_csv,b.inner_plan,
        outer_derivation=outer_parts.derivation,outer_sidecar=outer_parts.sidecar,
        expected_outer_derivation_sha256=outer_parts.derivation.derivation_sha256,
        expected_inner_plan_sha256=b.inner_plan.plan_sha256,inner_role_evidence_sha256=b.inner_role_evidence_sha256)
    choice = dict(action="measure", seed=739, metric_id=metric, rule_id=rule,
                  experiment=dict(estimator_id=estimator,objective="mse" if task=="regression" else "logloss",
                    feature_cols=["sensor","switch"],params={"max_iter":5} if estimator=="hist_gbdt" else {},
                    preprocessing={"version":TRANSFORM_VERSION,"features":{
                        "sensor":{"kind":"numeric","missing_tokens":["NA"],"impute":"median","constant":None},
                        "switch":{"kind":"one_hot","missing_tokens":[],"missing":"reject","unknown":"all_zero"}}}))
    return nested.search_view, b, choice


@pytest.mark.parametrize("task,metric,rule,estimator",[
    ("regression","mae","constant_mean","linear_regularized"),
    ("regression","rmse","constant_median","hist_gbdt"),
    ("binary","log_loss","majority_class","linear_regularized"),
    ("binary","brier","class_prior","hist_gbdt"),
    ("multiclass","macro_f1","class_prior","linear_regularized"),
    ("multiclass","log_loss","majority_class","hist_gbdt"),
    ("multiclass","accuracy","majority_class","hist_gbdt"),
    ("multiclass","balanced_accuracy","class_prior","linear_regularized")])
def test_measured_pair_fits_all_only_search_then_serves_without_refit(task,metric,rule,estimator,monkeypatch):
    view, binding, choice = _case(task, estimator, metric, rule)
    args = _args(view,binding,choice)
    # Actual explicit Stage-11 fold measurement, always on invented data.
    with w.threadpool_limits(limits=1):
        measured = w._measure_view(view,view.projection_sha256,*w._choice(choice,args["profile"]))
    args["measurement_sha256"] = sha256(json_bytes(measured))
    observed = []
    original = f.make_standard_estimator
    def observe(*aa, **kk):
        sk = original(*aa, **kk)
        fit = sk.fit
        def fit_spy(x,y):
            observed.append((len(x), y.copy()))
            return fit(x,y)
        sk.fit = fit_spy
        return sk
    monkeypatch.setattr(f,"make_standard_estimator",observe)
    def nofit(*a, **k):
        pytest.fail("unexpected resplit, fit or remeasurement during frozen replay")
    for name in ("_search_layout","_development_search","prepare_frame","make_folds","_fit_predict"):
        monkeypatch.setattr(w.dev,name,nofit)
    blob = f.fit_fixture_frozen(**args)
    digest = sha256(blob)
    m = f.read_fixture_frozen_manifest(blob,digest)
    raw = _llm_json.loads(blob)
    rows = list(csv.DictReader(io.StringIO(view.search_csv.decode())))
    train = [r["result"] for r in rows]
    oracle_class = sorted(set(train)) if task!="regression" else []
    assert len(observed)==1 and observed[0][0] == len(rows) == m["training_rows"] == measured["search_rows"]
    assert observed[0][1].tolist() == ([oracle_class.index(t) for t in train] if oracle_class else list(map(float,train)))
    assert m["classes"]==oracle_class and m["tuple_cols"]==["switch","sensor"] and m["feature_cols"]==["sensor","switch"]
    assert m["measurement_sha256"]==sha256(json_bytes(measured)) and m["selection_sha256"]=="5"*64
    assert m["binding_sha256"] == binding.binding_sha256 and m["choice_sha256"]==sha256(json_bytes(choice))
    assert not {"candidate","baseline","original_header","measure_choice"} & m.keys()
    monkeypatch.setattr(f,"fit_transform_state",nofit)
    monkeypatch.setattr(f,"make_standard_estimator",nofit)
    monkeypatch.setattr(f,"fit_baselines",nofit)
    held_features = [("NA","new category"),("1","a"),("5","NA")]
    y = [1,5,9] if not oracle_class else [oracle_class[i%len(oracle_class)] for i in range(3)]
    pred = f.predict_fixture_frozen(blob,digest,_csv(m["feature_cols"],held_features))
    graded = f.score_fixture_frozen(blob,digest,_csv(["sensor","switch","result"],[(*pair,label) for pair,label in zip(held_features,y)]))
    assert graded["rows"]==3 and set(graded)=={"rows","baseline_score","candidate_score"}
    assert pred.shape==((3,3) if task=="multiclass" else (3,))
    if task=="regression":
        expected_const = np.mean(list(map(float,train))) if rule=="constant_mean" else np.median(list(map(float,train)))
        assert raw["baseline"]["prediction"] == pytest.approx(expected_const)
    else:
        priors=[train.count(label)/len(train) for label in oracle_class]
        expected_const=np.eye(len(priors))[np.argmax(priors)] if rule=="majority_class" else np.asarray(priors)
        assert raw["baseline"]["prediction"]==pytest.approx(expected_const)
    base = (np.tile(expected_const,(3,1)) if task=="multiclass" else np.full(3, expected_const[-1]
                   if task=="binary" else expected_const))
    for name, dyn in (("candidate_score",pred),("baseline_score",base)):
        assert graded[name] == pytest.approx(f.score_objective(task,{"metric_id":metric},y,dyn,classes=oracle_class))
    assert np.isfinite(pred).all() and all(np.isfinite(list(graded.values())))
    assert raw["candidate"]["parity_max_error"] <= 1e-9


def test_wrong_pin_choice_and_profile_fail_before_fit(monkeypatch):
    view,b,choice = _case()
    args = _args(view,b,choice)
    monkeypatch.setattr(f,"make_standard_estimator",lambda *a,**k:pytest.fail("fit without validated inputs"))
    badchoice = deepcopy(choice)
    badchoice["experiment"]["feature_cols"]=["result","switch"]
    for changes in ({"search_view":replace(view,search_csv=view.search_csv+b"\n")},
                    {"expected_projection_sha256":"f"*64},{"expected_choice_sha256":"f"*64},
                    {"measure_choice":json_bytes(badchoice),"expected_choice_sha256":sha256(json_bytes(badchoice))},
                    {"selection_sha256":None},{"measurement_sha256":123},{"planning_binding":None},
                    {"profile":dict(args["profile"],target_col="sensor")},{"search_view":view.search_csv},
                    {"measure_choice":b'{}',"expected_choice_sha256":sha256(b'{}')}):
        with pytest.raises(ValueError,match="^equivalence_fixture_frozen_fit_failed$"):
            f.fit_fixture_frozen(**(args|changes))


def test_reject_foreign_or_structurally_invalid_artifacts_and_label_injection():
    view,b,choice = _case("binary","hist_gbdt","brier","class_prior")
    blob = numeric_pair(view,b,choice)
    digest = sha256(blob)
    for bad in (b"not JSON", blob+b"\n"):
        with pytest.raises(ValueError):
            f.read_fixture_frozen_manifest(bad,digest)
    for changes in ({"schema_version":"trusted-numeric-model.v1"},{"fixture_only":False},{"feature_cols":["result"]},
                    {"rule_id":"majority_class"},{"classes":["0","0"]},{"seed":True},{"choice_sha256":"a"*64},
                    {"tuple_cols":["switch","result"]},{"candidate_sha256":"b"*64},{"engine_sha256":"e"*64}):
        mutated = json_bytes(_llm_json.loads(blob)|changes)
        with pytest.raises(ValueError,match="^equivalence_fixture_frozen_invalid$"):
            f.read_fixture_frozen_manifest(mutated,sha256(mutated))
    for feature_csv in (b"switch,sensor\na,1\n",b"sensor,switch,result\n1,a,1\n",b"sensor\n1\n"):
        with pytest.raises(ValueError):
            f.predict_fixture_frozen(blob,digest,feature_csv)
    for held in (b"switch,sensor,result\na,5,001\n",b"sensor,switch,result\n1,a,SENSITIVE UNKNOWN\n"):
        with pytest.raises(ValueError,match="^equivalence_fixture_frozen_scoring_rejected$"):
            f.score_fixture_frozen(blob,digest,held)


def test_identical_parameters_and_data_cannot_transplant_baseline_or_candidate_across_freezes():
    view, binding, choice = _case()
    a = numeric_pair(view, binding, choice, selection_sha256="7"*64)
    b = numeric_pair(view, binding, choice, selection_sha256="8"*64)
    x,y = map(_llm_json.loads,(a,b))
    assert x["candidate"]["model"] == y["candidate"]["model"]
    assert x["baseline"]["prediction"] == y["baseline"]["prediction"]
    assert x["candidate_sha256"] != y["candidate_sha256"] and x["baseline_sha256"] != y["baseline_sha256"]
    for key in ("candidate","baseline"):
        inject = json_bytes(x|{key:y[key], key+"_sha256":y[key+"_sha256"]})
        with pytest.raises(ValueError):
            f.read_fixture_frozen_manifest(inject,sha256(inject))


def test_explicit_subset_and_order_continue_to_mean_full_tuple_scope_only():
    view, binding, choice = _case()
    exp = choice["experiment"]
    exp["feature_cols"] = ["switch"]
    del exp["preprocessing"]["features"]["sensor"]
    a = numeric_pair(view, binding, choice)
    m = f.read_fixture_frozen_manifest(a,sha256(a))
    assert m["tuple_cols"] == ["switch","sensor"] and m["feature_cols"] == ["switch"]
    assert m["split_claim"]=="unseen_full_predictor_tuples_only"
    assert f.predict_fixture_frozen(a,sha256(a),b"switch\nnew\n").shape==(1,)
