"""Invented public dictionaries and explicit synthetic mailbox responders only."""
from copy import deepcopy
from dataclasses import asdict,replace
from threading import Event
import pickle

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.broker import dot_bundle_native_transport as native
from harness.broker.dot_transport import DotAgentMailboxTransport
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_bundle_custody import bundle_normalization_sha256
from harness.model_lab.declarative_bundle_plan import BundleJoinPlan
from harness.model_lab.declarative_bundle_native_metadata import project_bundle_origins
from harness.source_intake_reservation import ApprovedSource
from harness.studio import assessment_scope_sha256
from test_declarative_bundle_plan import fixture as make_documents
from test_dot_equivalence_transport import MailboxProbe

GOAL = "Estimate the observation's yield from the documented measurements and fixed reference attributes."


def arrange(path,*,cancelled=None):
    d,p = make_documents()
    m = native.BundleNativeMetadata.model_validate(dict(schema_version="bundle-native-metadata.v1",publisher=d,
            numeric_origins=[{"member":"facts.csv","column":"weather"},{"member":"reference/areas.csv","column":"height"}]))
    source = ApprovedSource("synthetic:bundle","synthetic:issue",("synthetic:fact","synthetic:ref"),
            "https://example.invalid/bundle.zip",m.publisher.descriptor_sha256,bundle_normalization_sha256())
    scope = native.BundleNativePlanningScope(source.binding_sha256,m.descriptor_sha256,canonical_sha256(GOAL),
            assessment_scope_sha256(GOAL,"team"),"invented-model","high",8,360,65536)
    args = dict(scope=scope,expected_planning_sha256=scope.planning_sha256,source=source,metadata=m,
                accepted_goal=GOAL,research_mode="team")
    r = native.DotBundleNativeTransport(path,**args,cancelled=cancelled)
    _,_,eq = project_bundle_origins(m,BundleJoinPlan.model_validate(p),source.binding_sha256)
    outer = dict(schema_version="equivalence-plan.v1",descriptor_sha256=eq.descriptor_sha256,task="regression",
             target_col="yield_value",tuple_cols=["area_height","weather"],fraction_numerator=1,fraction_denominator=5,
             seed=17,conflict_policy="retain_all_rows")
    inner = dict(schema_version="equivalence-inner-plan.v1",outer_plan_sha256=canonical_sha256(outer),
          confirmation_numerator=1,confirmation_denominator=4,confirmation_seed=17,n_splits=3,search_seed=7)
    return r,args,{s:dict(action="propose",plan=v,reason="Use the documented fixed reference and exact group definition.")
                   for s,v in (("join",p),("outer",outer),("inner",inner))}


def probe_for(path,plans,edit=None):
    probe = MailboxProbe(path,plans["outer"],plans["inner"],edit)
    probe.plans.update(plans)
    return probe


def test_three_original_plans_drive_order_and_all_five_research_requests(tmp_path):
    from harness import equivalence_actual_controller as controller
    path = tmp_path/"mail"
    r,args,plans = arrange(path)
    policy = dict(direction="minimize",pass_rule="gain_at_least",minimum_gain=.25)
    cid = "e"*32
    experiment=dict(estimator_id="linear_regularized",objective="mae",feature_cols=["area_height"],params={},
           preprocessing={"version":controller.numeric.TRANSFORM_VERSION,"features":{
            "area_height":dict(kind="numeric",missing_tokens=[],impute="reject",constant=None)}})
    decisions=dict(search=dict(action="measure",metric_id="mae",rule_id="constant_mean",seed=1,
                  experiment=experiment,confirmation_policy=policy),freeze=dict(action="freeze",candidate_id=cid),
                  prefinal=dict(action="evaluate_final",candidate_id=cid))
    with probe_for(path,plans|decisions) as probe:
        deadline = r.deadline_monotonic
        b = r.run_planning()
        assert r.calls_consumed==r.planning_calls_consumed==3 and r.remaining_calls==5
        assert b.bundle_descriptor.descriptor_sha256==args["source"].descriptor_sha256
        assert b.descriptor.publisher_descriptor_sha256==b.publisher_descriptor.descriptor_sha256!=args["source"].descriptor_sha256
        assert b.descriptor.source_binding_sha256==b.source_binding_sha256==args["source"].binding_sha256
        assert b.outer_plan.tuple_cols==("area_height","weather")
        assert [asdict(o) for o in b.feature_lineage]==[
               dict(member="facts.csv",column="weather",alias="weather"),
               dict(member="reference/areas.csv",column="height",alias="area_height")]
        assert native.load_bundle_native_binding(b.to_bytes(),expected_binding_sha256=b.binding_sha256,source=args["source"])==b
        assert r.require_verified_binding(b.binding_sha256) is b
        consult,ontology=r.consult(),r.ontology()
        names=dict(rule_id="constant_mean",metric_id="mae",estimator_id="linear_regularized",training_objective="mae")
        cols=[dict(name=n,documented_type="number",empty_string_rows=0,distinct_nonempty_strings=4) for n in b.outer_plan.tuple_cols]
        packet = controller._search_payload(dict(task="regression",target_col="yield_value",row_count=80,population="search_only",
                          split_claim=b.descriptor.scope,approved_inputs=cols),3)
        with pytest.raises(ValueError): r.research_turn("search",payload=packet|{"rows":[]},schema=controller._search_schema("regression"))
        search = r.research_turn("search",payload=packet,schema=controller._search_schema("regression"))
        for stage,scores in (("freeze",dict(fold_count=3,search_rows=80,candidate_mean_score=1.,baseline_mean_score=2.)),
                     ("prefinal",dict(row_count=20,candidate_score=1.,baseline_score=2.))):
            choice=r.research_turn(stage,payload=controller._decision_payload(stage,cid,names,scores,policy),
                             schema=controller._decision_schema(stage,cid))
            assert choice.answer==decisions[stage]
        assert r.remaining_calls==0 and r.deadline_monotonic==deadline
    assert [req["native_phase"] for req in probe.requests]==list(native._ROLES)
    last = None
    for req in probe.requests:
        stage=req["native_phase"]
        w=r.stage_evidence(stage)
        diag=_llm_json.loads(w.diagnostic_json)
        assert req["parent_role_evidence_sha256"]==last
        assert req["relay_scope"]=="bundle_native_research_only" and req["schema_name"].startswith("BundleNative")
        assert not diag["provider_verified"] and not diag["official_action_authorized"] and not diag["source_access_authorized"]
        assert diag["input_tokens"] is diag["output_tokens"] is diag["cost"] is None
        assert args["source"].locator not in req["agent_message"] and "synthetic:" not in req["agent_message"]
        last=w.evidence_sha256
    assert "approved_numeric_origins" in probe.requests[0]["agent_message"]
    assert "area_height" in probe.requests[1]["agent_message"] and "feature_lineage" in probe.requests[1]["agent_message"]
    assert "approved_numeric_origins" not in probe.requests[2]["agent_message"]


@pytest.mark.parametrize("fault",["wrong_origin","omitted_origin","duplicate_alias","changed_scope","inner","defer","bad_diag","wrong_source"])
def test_fail_closed_before_body_and_binding_replay(tmp_path,fault):
    path=tmp_path/"mail"
    r,args,plans=arrange(path)
    if fault=="wrong_origin": plans["join"]["plan"]["joins"][0]["outputs"][0]["column"]="no_such_input"
    if fault=="omitted_origin": plans["join"]["plan"]["joins"][0]["outputs"][0]["role"]="metadata"
    if fault=="duplicate_alias": plans["join"]["plan"]["joins"][0]["outputs"][0]["alias"]="weather"
    if fault=="changed_scope": plans["outer"]["plan"]["tuple_cols"]=["area_height"]
    if fault=="inner": plans["inner"]["plan"]["outer_plan_sha256"]="f"*64
    if fault=="defer": plans["join"].update(action="defer",plan=None)
    with probe_for(path,plans) as probe:
        if fault in ("bad_diag","wrong_source"):
            b=r.run_planning()
            raw,source=b.to_bytes(),args["source"]
            if fault=="bad_diag":
                data=_llm_json.loads(raw);data["wires"][0][2]+=" ";raw=json_bytes(data)
            else: source=replace(source,aliases=("synthetic:new",))
            with pytest.raises(ValueError): native.load_bundle_native_binding(raw,expected_binding_sha256=b.binding_sha256,source=source)
        else:
            with pytest.raises(ValueError):r.run_planning()
            assert r.calls_consumed==len(probe.requests)=={"changed_scope":2,"inner":3}.get(fault,1)
            with pytest.raises(ValueError):r.run_planning()


def test_native_session_cannot_retag_replay_share_or_renew(tmp_path):
    path=tmp_path/"mail"
    flag=Event()
    r,args,plans=arrange(path,cancelled=flag.is_set)
    with pytest.raises(ValueError): replace(args["scope"],max_calls=7)
    with pytest.raises((ValueError,TypeError)):pickle.dumps(r)
    ctx=native._join_context(r._doc)
    ordinary=DotAgentMailboxTransport(tmp_path/"generic",model="invented",reasoning_effort="high",dev_only=True)
    assert ordinary._exchange(ctx,timeout=.01,max_response_bytes=1024,dev_action=True).status=="unsupported"
    assert DotAgentMailboxTransport._exchange(r,ctx,timeout=.01,max_response_bytes=1024,dev_action=True,
                     on_bundle_native_settlement=lambda *x:None).status=="unsupported"
    assert not list(path.iterdir()) and not (tmp_path/"generic").exists()
    flag.set()
    with pytest.raises(ValueError):r.run_planning()
    flag.clear()
    with pytest.raises(ValueError):r.run_planning()
    assert r.calls_consumed==0


def test_only_literal_documented_numeric_original_pairs(tmp_path):
    _,a,_=arrange(tmp_path/"orig")
    doc=a["metadata"].model_dump(mode="json")
    for bad in ({"member":"facts.csv","column":"area_code"},{"member":"facts.csv","column":"yield_value"},
                {"member":"reference/areas.csv","column":"note"},{"member":"*.csv","column":"height"},
                {"member":"reference/areas.csv","column":"*"},{"member":"references.csv","column":"height"}):
        edited=deepcopy(doc); edited["numeric_origins"]=[bad]
        with pytest.raises(ValueError):native.BundleNativeMetadata.model_validate(edited)
    with pytest.raises(ValueError): native.DotBundleNativeTransport(tmp_path/"bad",**(a|dict(source=replace(a["source"],edition="different"))))
    with pytest.raises(TypeError): native.DotBundleNativeTransport(tmp_path/"bad",**a,driver=lambda _:None)
    assert not (tmp_path/"bad").exists()


def test_two_literal_lookups_same_attribute_distinct_origins_and_reordered_joins():
    d,p=make_documents()
    ref=deepcopy(d["lookups"][0]);ref["member"]="calibration/other.csv"
    d["lookups"].append(ref)
    step=deepcopy(p["joins"][0]);step["lookup_member"]=ref["member"]
    step.update(cardinality="1:1",unmatched="keep",outputs=[dict(column="height",alias="second_height",role="input")])
    p["joins"].insert(0,step)
    origins=[{"member":ref["member"],"column":"height"},{"member":"facts.csv","column":"weather"},
             {"member":d["lookups"][0]["member"],"column":"height"}]
    m=native.BundleNativeMetadata.model_validate(dict(schema_version="bundle-native-metadata.v1",publisher=d,numeric_origins=origins))
    prepared,lineage,dsc=project_bundle_origins(m,BundleJoinPlan.model_validate(p),"a"*64)
    assert dsc.approved_predictor_cols==("second_height","weather","area_height")
    assert [o.member for o in lineage]==[o["member"] for o in origins]
    assert [c.name for c in prepared.derived_descriptor.columns][-3:]==["second_height","area_height","area_note"]
    # Distinct aliases must not erase physical origin: replacing one input by
    # another member's equally named field (or a second metadata field) fails.
    m.numeric_origins.pop()
    with pytest.raises(ValueError): project_bundle_origins(m,BundleJoinPlan.model_validate(p),"a"*64)


def test_replay_original_join_settlement_unchanged_at_acquisition(tmp_path):
    from harness._artifact_io import write_atomic_bytes
    path=tmp_path/"mail"
    r,args,plans=arrange(path)
    with probe_for(path,plans): b=r.run_planning()
    req=_llm_json.loads(b.join_wire.request_json)
    f=path/req["request_id"]/"diagnostic.json"
    diag=_llm_json.loads(f.read_bytes());diag["provider_verified"]=True
    write_atomic_bytes(f,json_bytes(diag))
    with pytest.raises(ValueError):r.require_verified_binding(b.binding_sha256)
    assert r.calls_consumed==3
    with pytest.raises(ValueError):r.consult()


def test_planning_bindings_not_interchangeable_between_single_table_and_bundle(tmp_path):
    import harness.broker.dot_equivalence_transport as single
    from test_dot_equivalence_transport import arrange as arrange_single
    p=tmp_path/"bundle"
    r,args,plans=arrange(p)
    with probe_for(p,plans): lock=r.run_planning()
    path=tmp_path/"single"
    s,sargs,o,i=arrange_single(path)
    with MailboxProbe(path,o,i): one=s.run_planning()
    for loader,other in ((single.load_equivalence_binding,lock),(native.load_bundle_native_binding,one)):
        with pytest.raises(ValueError):loader(other.to_bytes(),expected_binding_sha256=other.binding_sha256,
                                           source=sargs["source"] if other is lock else args["source"])
    swapped=_llm_json.loads(lock.to_bytes())
    swapped["wires"][1:]=_llm_json.loads(one.to_bytes())["wires"]
    with pytest.raises(ValueError):
        native.load_bundle_native_binding(json_bytes(swapped),expected_binding_sha256=lock.binding_sha256,source=args["source"])
