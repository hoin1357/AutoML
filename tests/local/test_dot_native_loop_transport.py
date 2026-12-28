"""Source-only v2 session and replay regressions using invented metadata."""
from dataclasses import asdict,replace
from threading import Event
import copy
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes,write_atomic_bytes
from harness.broker import dot_native_loop_transport as loop
from harness.broker import dot_equivalence_transport as eq
from harness.broker import dot_bundle_native_transport as bu
from harness.broker.dot_transport import DotAgentMailboxTransport
from test_dot_equivalence_transport import MailboxProbe,arrange as arrange_eq
from test_dot_bundle_native_transport import arrange as arrange_bu


def arrange(tmp_path, family, *, calls=None, cancelled=None):
    if family=="equivalence":
        _, kw,a,b = arrange_eq(tmp_path/"old")
        cls,sc = loop.DotEquivalenceLoopTransport,loop.EquivalenceLoopPlanningScope
        plans=dict(outer=a,inner=b)
    else:
        _,kw,plans = arrange_bu(tmp_path/"old")
        cls,sc = loop.DotBundleLoopTransport,loop.BundleLoopPlanningScope
    old = kw["scope"]
    scope = sc(**(asdict(old)|dict(max_calls=calls or 12)))
    kw.update(scope=scope,expected_planning_sha256=scope.planning_sha256)
    p=tmp_path/"mail"
    r=cls(p,**kw,cancelled=cancelled)
    probe=MailboxProbe(p,plans["outer"],plans["inner"])
    probe.plans.update(plans)
    return r,kw,old,probe


@pytest.mark.parametrize("family",["equivalence","bundle"])
def test_v2_domain_binding_and_live_authority(tmp_path, family):
    r,kw,old,probe=arrange(tmp_path,family)
    loader,old_load = ((loop.load_equivalence_loop_binding,eq.load_equivalence_binding)
                       if family=="equivalence" else (loop.load_bundle_loop_binding,bu.load_bundle_native_binding))
    assert r.scope.planning_sha256!=replace(old,max_calls=r.scope.max_calls).planning_sha256
    with probe:
        b=r.run_planning()
        assert loader(b.to_bytes(),expected_binding_sha256=b.binding_sha256,source=kw["source"])==b
        with pytest.raises(ValueError):
            old_load(b.to_bytes(),expected_binding_sha256=b.binding_sha256,source=kw["source"])
        with pytest.raises(ValueError):
            loader(b.to_bytes(),expected_binding_sha256=b.binding_sha256,source=replace(kw["source"],edition="another"))
        r.consult();r.ontology()
    stages = [q["native_phase"] for q in probe.requests]
    turns=[(k,r.stage_evidence(k)) for k in stages]
    ans,info=loop.replay_loop_trace(b,turns)
    assert ans['consultation']['action']==ans['ontology']['action']=='confirm' and not info
    assert all(q["schema_name"].startswith(loop._name(b.scope)) and q["native_wire_version"]=="native-loop-wire.v2"
               and q["decision_index"] is None for q in probe.requests)
    assert all(not _llm_json.loads(w.diagnostic_json)["provider_verified"] for _,w in turns)
    with pytest.raises(ValueError): loop.replay_loop_trace(b,turns[::-1])
    with pytest.raises(ValueError): copy.copy(r)
    with pytest.raises(ValueError): r.run_planning()
    rid=probe.requests[-1]["request_id"]
    path=tmp_path/"mail"/rid/"response.json"
    write_atomic_bytes(path,path.read_bytes()+b" ")
    with pytest.raises(ValueError): r.stage_evidence("ontology")


@pytest.mark.parametrize("family",["equivalence","bundle"])
def test_scope_cancel_and_generic_injection_cannot_publish(tmp_path,family):
    flag=Event();r,kw,old,pr=arrange(tmp_path,family,cancelled=flag.is_set)
    ctx=loop._planning_context(r._doc,r._planning_stages[0],{})
    generic=DotAgentMailboxTransport(tmp_path/"generic",model="invented",reasoning_effort="high",dev_only=True)
    assert generic.send(ctx).status=="unsupported"
    assert generic._exchange(ctx,timeout=.01,max_response_bytes=1024,dev_action=True).status=="unsupported"
    for key in ("on_equivalence_settlement","on_bundle_native_settlement","on_equivalence_loop_settlement",
                "on_bundle_loop_settlement"):
        assert DotAgentMailboxTransport._exchange(r,ctx,timeout=.01,max_response_bytes=1024,
                      dev_action=True,**{key:lambda *x:None}).status=="unsupported"
    generic_ctx=replace(ctx,schema_name="UnrelatedModelDesign",role="model_design")
    assert DotAgentMailboxTransport._exchange(r,generic_ctx,timeout=.01,max_response_bytes=1024,
                                              dev_action=True).status=="unsupported"
    assert not (tmp_path/"generic").exists()
    flag.set()
    with pytest.raises(ValueError,match="cancelled"): r.run_planning()
    flag.clear()
    with pytest.raises(ValueError,match="cancelled"): r.run_planning()
    assert not list((tmp_path/"mail").iterdir()) and r.calls_consumed==0


def experiment(feature, seed, *, first=False):
    from harness import equivalence_actual_controller as c
    experiment = dict(estimator_id="linear_regularized",objective="mae",feature_cols=[feature],params={},
            preprocessing={"version":c.numeric.TRANSFORM_VERSION,"features":{
             feature:dict(kind="numeric",missing_tokens=[],impute="reject",constant=None)}})
    answer=dict(action="measure",seed=seed,experiment=experiment)
    if first:
        answer.update(metric_id="mae",rule_id="constant_mean",confirmation_policy=dict(
            direction="minimize",pass_rule="gain_at_least",minimum_gain=.125))
    return answer


def profile(b):
    types={c.name:c.data_type for c in b.publisher_descriptor.columns}
    return dict(task=b.outer_plan.task,target_col=b.outer_plan.target_col,row_count=48,population="search_only",
                split_claim=b.descriptor.scope,approved_inputs=[dict(name=n,documented_type=types[n],empty_string_rows=0,
                      distinct_nonempty_strings=4) for n in b.outer_plan.tuple_cols])


def propose(r, stage, packet):
    return r.research_turn(stage,payload=packet[0],schema=packet[1])


@pytest.mark.parametrize("family",["equivalence","bundle"])
@pytest.mark.parametrize("final",["evaluate_final","report","defer"])
def test_indexed_original_chain_freezes_earlier_role_choice(tmp_path,family,final):
    from harness import native_loop_packets as pk, native_loop_trials as tr
    r,kw,old,probe=arrange(tmp_path,family)
    cids=["1"*32,"2"*32]
    with probe:
        b=r.run_planning();r.consult();r.ontology()
        p=profile(b); nfold=b.inner_plan.n_splits
        first=experiment(b.outer_plan.tuple_cols[0],1,first=True)
        second=experiment(b.outer_plan.tuple_cols[-1],2)
        probe.plans.update(search=first,decision_1=second,decision_2=dict(action="freeze",candidate_id=cids[0]),
                           prefinal=dict(action=final,candidate_id=cids[0] if final=="evaluate_final" else None))
        search=pk.search_packet(p,nfold)
        lock=tr.lock_from_search(first)
        propose(r,"search",search)
        rows=[]
        for idx,(stage,answer) in enumerate([("search",first),("decision_1",second)]):
            s,rid="decision_"+str(idx+1),cids[idx]
            _,recipe,_=tr.recipe_info(tr.measure_choice(stage,answer,lock),p,b)
            rows.append(dict(trial=idx+1,candidate_id=rid,status="measured",reason_code=None,
                       search=dict(search_rows=48,fold_count=nfold,candidate_mean_score=float(idx),baseline_mean_score=3.),
                       reused_from=None,recipe=recipe))
            def packet(rws):return pk.decision_packet(p,nfold,lock,rws,remaining_calls=r.remaining_calls)
            before=r.calls_consumed
            # Cannot submit a final role, skip an attempt, change a settled score, or re-author a recipe.
            for bad in ("prefinal","decision_"+str(idx+2)):
                with pytest.raises(ValueError): propose(r,bad,packet(rows))
            bad=copy.deepcopy(rows);bad[-1]["recipe"]["seed"]+=1
            with pytest.raises(ValueError): propose(r,s,packet(bad))
            if idx:
                bad=copy.deepcopy(rows);bad[0]["search"]["candidate_mean_score"]=17.
                with pytest.raises(ValueError): propose(r,s,packet(bad))
            assert r.calls_consumed==before
            assert propose(r,s,packet(rows)).answer==probe.plans[s]
        names=dict(estimator_id="linear_regularized",training_objective="mae",metric_id="mae",rule_id="constant_mean")
        scored=dict(row_count=12,baseline_score=3.,candidate_score=0.)
        def pre(cid):return pk.prefinal_packet(cid,names,scored,lock["confirmation_policy"])
        with pytest.raises(ValueError):propose(r,"prefinal",pre(cids[1]))
        assert propose(r,"prefinal",pre(cids[0])).answer==probe.plans["prefinal"]
        with pytest.raises(ValueError):propose(r,"prefinal",pre(cids[0]))
    stages=[q["native_phase"] for q in probe.requests]
    pairs=[(s,r.stage_evidence(s)) for s in stages]
    ans,inputs=loop.replay_loop_trace(b,pairs)
    assert ans["decision_2"]["candidate_id"]==ans["prefinal"]["candidate_id"] if final=="evaluate_final" else ans["prefinal"]["candidate_id"] is None
    assert inputs["decision_2"]["history"]==rows and stages==[*r._planning_stages,"consultation","ontology",
                                                              "search","decision_1","decision_2","prefinal"]
    assert [x["decision_index"] for x in probe.requests[-3:]]==[1,2,None]
    with pytest.raises(ValueError): loop.replay_loop_trace(b,pairs[:-3]+pairs[-2:])
    damaged=replace(pairs[-2][1],diagnostic_json=pairs[-2][1].diagnostic_json+b" ")
    with pytest.raises(ValueError): loop.replay_loop_trace(b,pairs[:-2]+[("decision_2",damaged),pairs[-1]])


def test_minimum_budget_preserves_prefinal_and_latches_invalid_retry(tmp_path):
    from harness import native_loop_packets as pk, native_loop_trials as tr
    r,_,_,probe=arrange(tmp_path,"equivalence",calls=7)
    with probe:
        b=r.run_planning();r.consult();r.ontology()
        p=profile(b);f=b.inner_plan.n_splits
        probe.plans.update(search=experiment(b.outer_plan.tuple_cols[0],1,first=True),
                           decision_1=experiment(b.outer_plan.tuple_cols[0],2))
        answer=propose(r,"search",pk.search_packet(p,f)).answer
        lock=tr.lock_from_search(answer)
        _,recipe,_=tr.recipe_info(tr.measure_choice("search",answer,lock),p,b)
        rows=[dict(trial=1,status="measured",reason_code=None,reused_from=None,candidate_id="e"*32,recipe=recipe,
            search=dict(fold_count=f,search_rows=48,baseline_mean_score=2.,candidate_mean_score=1.))]
        assert r.remaining_calls==2
        packet=pk.decision_packet(p,f,lock,rows,remaining_calls=r.remaining_calls)
        assert packet[0]["can_measure"] is False
        with pytest.raises(ValueError): propose(r,"decision_1",packet)
        assert r.calls_consumed==6
        with pytest.raises(ValueError): propose(r,"decision_1",packet)
        with pytest.raises(ValueError): propose(r,"prefinal",packet)
        assert r.calls_consumed==6


def test_deadline_before_research_has_no_new_writes(tmp_path,monkeypatch):
    from harness import native_loop_packets as pk
    r,_,_,probe=arrange(tmp_path,"equivalence")
    with probe:
        b=r.run_planning();r.consult();r.ontology()
        monkeypatch.setattr(eq,"monotonic",lambda:r.deadline_monotonic+1)
        with pytest.raises(ValueError,match="deadline"):
            propose(r,"search",pk.search_packet(profile(b),b.inner_plan.n_splits))
    assert len(probe.requests)==r.calls_consumed==4


def test_eight_rejected_trials_can_only_report_or_defer(tmp_path):
    from harness import native_loop_packets as pk, native_loop_trials as tr
    r,_,_,probe=arrange(tmp_path,"equivalence",calls=16)
    with probe:
        b=r.run_planning();r.consult();r.ontology()
        p=profile(b); f=b.inner_plan.n_splits
        probe.plans["search"]=experiment("not_a_documented_input",1,first=True)
        for i in range(1,8):
            probe.plans[f"decision_{i}"]=experiment("not_a_documented_input",i+1)
        probe.plans["decision_8"]=dict(action="report")
        first=propose(r,"search",pk.search_packet(p,f)).answer
        lock=tr.lock_from_search(first); rows=[]
        for i in range(1,9):
            rows.append(dict(trial=i,status="rejected",reason_code="invalid_numeric_recipe",
                             reused_from=None,candidate_id=None,recipe=None,search=None))
            packet=pk.decision_packet(p,f,lock,rows,remaining_calls=r.remaining_calls)
            assert packet[0]["can_measure"] is (i<8)
            turn=propose(r,f"decision_{i}",packet)
            assert turn.answer==probe.plans[f"decision_{i}"]
        with pytest.raises(ValueError): propose(r,"decision_9",packet)
        with pytest.raises(ValueError): propose(r,"prefinal",packet)
    assert r.calls_consumed==13
    pairs=[(q["native_phase"],r.stage_evidence(q["native_phase"])) for q in probe.requests]
    answers,_=loop.replay_loop_trace(b,pairs)
    assert answers["decision_8"]=={"action":"report"} and len(answers)==13
