"""Invented data, temporary authority, scripted mailbox. Never official results."""
from contextlib import contextmanager
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness import equivalence_actual_controller as c
from harness.equivalence_actual_audit import verify_committed_equivalence_decisions
from harness.model_lab import app_equivalence_actual_process as e
from harness.model_lab import declarative_equivalence_actual_frozen as f
from harness.model_lab import declarative_equivalence_fixture_frozen as old
from harness.model_lab.declarative_feature_transform import TRANSFORM_VERSION
from harness.model_lab.declarative_equivalence_registry import register_equivalence, claim_equivalence
from test_app_equivalence_actual_process import study
from test_app_evaluator_process import provision
from test_equivalence_fixture_worker import fixture, choice


def experiment(target="sensor", *, threshold=0, objective="mse"):
    return dict(action="measure", seed=1807, metric_id="mae", rule_id="constant_median",
                experiment=dict(estimator_id="linear_regularized",objective=objective,params={},feature_cols=[target],
                    preprocessing=dict(version=TRANSFORM_VERSION,features={target:dict(
                        kind="numeric",impute="reject",constant=None,missing_tokens=[])})),
                confirmation_policy=dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=threshold))


@contextmanager
def responder(mail, *, freeze, prefinal, threshold, objective="mse"):
    stages=[]
    seen=set(mail.glob("*/request.json"))
    stop=Event()
    errors=[]
    def work():
        try:
            while not stop.wait(.008):
                for path in mail.glob("*/request.json"):
                    if path in seen: continue
                    seen.add(path)
                    req=_llm_json.loads(path.read_bytes())
                    stage=req["native_phase"]
                    payload=_llm_json.loads(req["messages"][-1][1])
                    stages.append(stage)
                    if stage in ("consultation","ontology"):
                        ans=dict(action="confirm",scope=payload["locked_scope"],reason="Use the locked task.")
                    elif stage=="search":
                        ans=experiment(threshold=threshold, objective=objective)
                    else:
                        assert payload["training_objective"] == objective
                        act=freeze if stage=="freeze" else prefinal
                        ans=dict(action=act,candidate_id=payload["candidate_id"] if act in ("freeze","evaluate_final") else None)
                    write_atomic_bytes(path.parent/"response.json",json_bytes(dict(request_id=req["request_id"],
                         request_sha256=req["request_sha256"],raw_response=json_bytes(ans).decode())))
        except Exception as ex:
            errors.append(ex)
    thread=Thread(target=work,daemon=True)
    thread.start()
    try:
        yield stages
    finally:
        stop.set()
        thread.join(1)
        assert not errors


@pytest.mark.parametrize("freeze,prefinal,threshold,expected,c_count,f_count,objective",[
    ("report","evaluate_final",0,"reported",0,0,"mse"),
    ("freeze","hold",0,"deferred",1,0,"mse"),
    ("freeze","evaluate_final",1e6,"deferred",1,0,"mse"),
    ("freeze","evaluate_final",0,"completed",1,1,"mse"),
    ("freeze","evaluate_final",0,"completed",1,1,"mae")])
def test_native_study_original_folds_roles_and_one_shot_scores(tmp_path,freeze,prefinal,threshold,expected,c_count,f_count,objective):
    norm,src,relay,b,raw=study(tmp_path)
    root,reg,lo,cl,fl=provision(tmp_path)
    evaluator=e.ActualEquivalenceEvaluator(registry=reg,state_dir=root/"native",authority=relay,
        approved_publisher_host="publisher.invalid",normalization=norm,test_transport=raw)
    try:
        rel=evaluator.acquire(binding=b)
        ids=dict(draft_id="1"*32,project_id="2"*32)
        h=register_equivalence(reg,**ids,receipt=rel.source_receipt,planning_session=relay,
                               expected_binding_sha256=b.binding_sha256)
        claim=claim_equivalence(reg,h["handle"],**ids,search_sha256=rel.search_view.search_sha256,
                                approved_scope_sha256=b.scope.approved_scope_sha256)
        evaluator.bind_claim(claim)
        ctrl=c.ActualEquivalenceController(relay=relay,evaluator=evaluator,binding=b,release=rel)
        for phase in ("confirmation","final"):
            with pytest.raises(ValueError,match="unarmed"):
                ctrl.verify_live(phase,evaluator_session=evaluator,release=rel)
        with responder(tmp_path/"mail",freeze=freeze,prefinal=prefinal,threshold=threshold,objective=objective) as phases:
            out=ctrl.run()
            assert out.public_summary()["status"]==expected
        assert phases==["consultation","ontology","search","freeze"]+(["prefinal"] if c_count else [])
        with cl._transaction(False) as db: assert len(db.execute("SELECT * FROM attempts").fetchall())==c_count
        with fl._transaction(False) as db: assert len(db.execute("SELECT * FROM attempts").fetchall())==f_count
        with pytest.raises(ValueError): ctrl.run()
        if expected!="completed":
            assert out.final_receipt is out.artifact is None
        else:
            saved=e.load_committed_equivalence_evaluation(root/"native",reg,project_id=ids["project_id"])
            m=saved["manifest"]
            assert m["training_objective"] == objective == out.public_summary()["training_objective"]
            assert saved["model_bytes"]==out.artifact
            assert m["source_receipt_sha256"]==rel.source_receipt.receipt_sha256 and m["search_sha256"]==rel.search_view.search_sha256
            assert m["tuple_cols"]==list(b.outer_plan.tuple_cols) and m["feature_cols"]==["sensor"]
            assert out.final_receipt==saved["final"] and saved["confirmation"].artifact_sha256==out.artifact_sha256
            assert f.predict_actual_frozen(out.artifact,out.artifact_sha256,b"sensor\n7\n").shape==(1,)
            with pytest.raises(ValueError):
                f.predict_actual_frozen(out.artifact,out.artifact_sha256,b"sensor,result\n7,10\n")
            with pytest.raises(ValueError):
                old.read_fixture_frozen_manifest(out.artifact,out.artifact_sha256)
            assert verify_committed_equivalence_decisions(tmp_path/"mail",saved,saved["binding"])==out.public_summary()["search"]
            role=relay.stage_evidence("freeze")
            folder=tmp_path/"mail"/_llm_json.loads(role.request_json)["request_id"]
            write_atomic_bytes(folder/"diagnostic.json",role.diagnostic_json+b" ")
            with pytest.raises(ValueError,match="original_decisions_unverified"):
                verify_committed_equivalence_decisions(tmp_path/"mail",saved,saved["binding"])
    finally:
        evaluator.close()


def artifact_args(task="regression",estimator="linear_regularized"):
    view,projection,profile=fixture(task)
    raw=choice(task,estimator)
    del raw["experiment"]["preprocessing"]["features"]["shade"]
    raw["experiment"]["feature_cols"]=["x"]
    profile={k:profile[k] for k in ("task","target_col","row_count","approved_inputs","split_claim","population")}
    pins={k:"1"*64 for k in f.PINS}
    for k in ("source_binding_sha256","descriptor_sha256","outer_plan_sha256","inner_plan_sha256",
               "outer_derivation_sha256","inner_role_evidence_sha256","search_sha256"):
        pins[k]=getattr(view,k)
    pins.update(search_projection_sha256=projection,engine_sha256=f.engine_sha256(),choice_sha256=sha256(json_bytes(raw)))
    return dict(search_view=view,pins=pins,profile=profile,measure_choice=json_bytes(raw),
                header=["x","shade","y","identity","forbidden"],
                policy=dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=0))


@pytest.mark.parametrize("task,estimator", [("binary","linear_regularized"),("multiclass","hist_gbdt"),("regression","hist_gbdt")])
def test_numeric_artifact_tamper_reject_and_no_refit(task,estimator,monkeypatch):
    a=artifact_args(task,estimator)
    blob=f.fit_actual_frozen(**a)
    pin=sha256(blob)
    monkeypatch.setattr(f,"make_standard_estimator",lambda *a,**k:pytest.fail("refit"))
    m=f.read_actual_frozen_manifest(blob,pin)
    assert m["classes"]==sorted(m["classes"]) and m["confirmation_policy"]==a["policy"]
    assert m["schema_version"]=="equivalence-assessment-frozen-pair.v1" and "fixture_only" not in m
    assert f.predict_actual_frozen(blob,pin,b"x\n3\n").shape==((1,3) if task=="multiclass" else (1,))
    for change in ({"source_receipt_sha256":"e"*64},{"measurement_sha256":"c"*64},{"engine_sha256":"0"*64},
                   {"schema_version":"synthetic-equivalence-frozen-pair.v1"},{"fixture_only":False},
                   {"confirmation_policy":dict(a["policy"],minimum_gain=3)}):
        evil=json_bytes(_llm_json.loads(blob)|change)
        with pytest.raises(ValueError,match="artifact_invalid"): f.read_actual_frozen_manifest(evil,sha256(evil))
    bad=dict(a,pins=dict(a["pins"],search_projection_sha256="f"*64))
    with pytest.raises(ValueError): f.fit_actual_frozen(**bad)


def test_packet_aggregates_and_scope_do_not_accept_unreviewed_fields_or_method():
    args=artifact_args()
    p=args["profile"]
    b=SimpleNamespace(outer_plan=SimpleNamespace(task="regression",target_col="y",tuple_cols=("x","shade")),
        publisher_descriptor=SimpleNamespace(columns=[SimpleNamespace(name=i["name"],data_type=i["documented_type"])
                                                      for i in p["approved_inputs"]]),
        inner_plan=SimpleNamespace(n_splits=3))
    payload,schema=c._search_payload(p,3),c._search_schema("regression")
    assert c.verify_equivalence_research_packet("search",payload,schema,b)
    for pkg in (dict(payload,path="/private"),dict(payload,search_profile=dict(p,rows=[[1]])),
                dict(payload,search_profile=dict(p,row_count=True)),dict(payload,fold_count=4)):
        with pytest.raises(ValueError): c.verify_equivalence_research_packet("search",pkg,schema,b)
    with pytest.raises(ValueError): c.verify_equivalence_research_packet("search",payload,{},b)
    with pytest.raises(ValueError,match="numeric_features_required"): f.require_numeric(choice(),p)
    with pytest.raises(ValueError): f.check_policy(dict(args["policy"],direction="maximize"),"mae")
    for value in (False,float("nan"),-1):
        with pytest.raises(ValueError): f.check_policy(dict(args["policy"],minimum_gain=value),"mae")


def test_legacy_pair_and_flipped_fixture_flag_never_make_a_native_artifact():
    from test_declarative_equivalence_fixture_frozen import _case, numeric_pair
    view,binding,candidate=_case()
    blob=numeric_pair(view,binding,candidate)
    old.read_fixture_frozen_manifest(blob,sha256(blob))
    for altered in (blob,json_bytes(_llm_json.loads(blob)|dict(
            schema_version="equivalence-assessment-frozen-pair.v1",fixture_only=False))):
        with pytest.raises(ValueError,match="artifact_invalid"):
            f.read_actual_frozen_manifest(altered,sha256(altered))
