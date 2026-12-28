"""Invented inputs, fresh temporary stores and explicitly scripted role responses only."""
from dataclasses import asdict,replace
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness import native_loop_controller as controller,native_loop_audit as audit
from harness.broker import dot_native_loop_transport as wire
from harness.model_lab import app_native_loop_process as p,declarative_native_loop_registry as reg
from harness.model_lab import declarative_native_loop_frozen as frozen
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.model_lab.declarative_equivalence_plan import EquivalencePlan
from test_app_evaluator_process import provision
from test_equivalence_fixture_planning_transport import arrange as flat_setup
from test_equivalence_actual_controller import experiment
from test_dot_equivalence_transport import MailboxProbe
from test_bundle_actual_lifecycle import ALIASES,rows,dataset,zipped,arrange as bundle_setup


def setup(tmp,bundle):
    mail=tmp/"mail"
    if bundle:
        _,args,plans=bundle_setup(tmp/"unused")
        t,s=wire.DotBundleLoopTransport,wire.BundleLoopPlanningScope
        kw=dict(test_transport=zipped(dataset()),member_aliases=ALIASES,approved_publisher_host="example.invalid")
        feature="area_height"
    else:
        args,o,i=flat_setup()
        norm=NormalizationPlan("csv_headerless",("sensor","switch","result"),expected_rows=150)
        src=replace(args["source"],normalization_sha256=norm.digest)
        desc=args["descriptor"].model_copy(update={"source_binding_sha256":src.binding_sha256})
        args["scope"]=replace(args["scope"],source_binding_sha256=src.binding_sha256,descriptor_sha256=desc.descriptor_sha256)
        args.update(source=src,descriptor=desc)
        o["plan"]["descriptor_sha256"]=desc.descriptor_sha256
        i["plan"]["outer_plan_sha256"]=EquivalencePlan.model_validate(o["plan"]).plan_sha256
        t,s=wire.DotEquivalenceLoopTransport,wire.EquivalenceLoopPlanningScope
        plans=dict(outer=o,inner=i)
        raw="".join(f"{i},{i%2},{3*i+j}\n" for i in range(75) for j in (0,1)).encode()
        kw=dict(test_transport=raw,normalization=norm,approved_publisher_host="publisher.invalid")
        feature="sensor"
    scope=s(**(asdict(args["scope"])|dict(max_calls=12,max_seconds=180)))
    args.update(scope=scope,expected_planning_sha256=scope.planning_sha256)
    return t(mail,**args),plans,kw,feature


@pytest.mark.parametrize("bundle,stop",[(False,"final"),(True,"final"),(False,"decision_3"),(True,"prefinal")])
def test_original_chain_selects_an_earlier_nonbest_fit_or_terminal_report(tmp_path,bundle,stop):
    r,plans,kw,x=setup(tmp_path,bundle)
    root,registry,intake,conf,final=provision(tmp_path)
    with registry._transaction(True) as db:
        db.execute("CREATE TABLE loop16_development(project_id TEXT PRIMARY KEY, receipt_sha256 TEXT NOT NULL)")
    e=(p.ActualBundleLoopEvaluator if bundle else p.ActualEquivalenceLoopEvaluator)(registry=registry,state_dir=root/"study",authority=r,**kw)
    exp=experiment(x,objective="mse")
    exp["experiment"]["params"]={"alpha":10000}
    rev=experiment(x,objective="mse")["experiment"]; rev["params"]={"alpha":0.01}
    plans.update(search=exp,decision_1=dict(action="measure",experiment=rev,seed=310),
                 decision_2=dict(action="measure",experiment=rev,seed=310),decision_3={},prefinal={})
    def answer(stage,out):
        if stage not in ("decision_3","prefinal"): return
        data=_llm_json.loads(pr.requests[-1]["messages"][1][1])
        if stage==stop:
            value=dict(action="report")
            if stage=="prefinal": value["candidate_id"]=None
        elif stage=="decision_3":
            hist=data["history"]
            assert hist[2]["reused_from"]==2 and hist[2]["candidate_id"]==hist[1]["candidate_id"]
            value=dict(action="freeze",candidate_id=hist[0]["candidate_id"])
        else: value=dict(action="evaluate_final",candidate_id=data["candidate_id"])
        out["raw_response"]=json_bytes(value).decode()
    mail=tmp_path/"mail"
    pr=MailboxProbe(mail,plans["outer"],plans["inner"],edit=answer)
    pr.plans.update(plans)
    ids=dict(draft_id="1"*32,project_id="2"*32)
    try:
        with pr:
            b=r.run_planning()
            rel=e.acquire(binding=b)
            h=reg.register_native_loop(registry,**ids,receipt=rel.source_receipt,planning_session=r,expected_binding_sha256=b.binding_sha256)
            claim=reg.claim_native_loop(registry,h["handle"],**ids,search_sha256=rel.search_view.search_sha256,
                                        approved_scope_sha256=b.scope.approved_scope_sha256)
            e.bind_claim(claim)
            c=(controller.ActualBundleLoopController if bundle else controller.ActualEquivalenceLoopController)(
                relay=r,evaluator=e,binding=b,release=rel)
            with pytest.raises(ValueError): c.verify_live("confirmation",evaluator_session=e,release=rel)
            result=c.run()
            with pytest.raises(ValueError): c.run()
        e.close()
        (root/"study"/"source.sealed").rename(root/"study"/"vault-unavailable")
        load=p.load_committed_bundle_loop_evaluation if bundle else p.load_committed_equivalence_loop_evaluation
        project=ids["project_id"]
        if stop=="final":
            assert result.public_summary()["status"]=="completed"
            full=load(root/"study",registry,project_id=project)
            facts=audit.verify_committed_native_loop_decisions(mail,full,full["binding"],bundle=bundle)
            assert full["model_bytes"]==result.artifact and full["final"]==result.final_receipt
            assert facts["candidate_id"]==result.public_summary()["candidate_id"]
            assert facts["search"]==facts["candidates"]["attempts"][0]["scores"]
            with pytest.raises(ValueError):
                (p.relational.frozen if bundle else frozen.kernel).read_actual_frozen_manifest(result.artifact,result.artifact_sha256)
            with pytest.raises(ValueError):
                frozen.read_actual_frozen_manifest(result.artifact,result.artifact_sha256,bundle=not bundle)
            assert frozen.predict_actual_frozen(result.artifact,result.artifact_sha256,f"{x}\n7\n".encode(),bundle=bundle).shape==(1,)
            with pytest.raises(ValueError):
                frozen.predict_actual_frozen(result.artifact,result.artifact_sha256,f"{x},target\n7,5\n".encode(),bundle=bundle)
        else:
            assert result.public_summary()["status"]=="reported" and result.artifact is result.final_receipt is None
            with pytest.raises(ValueError): load(root/"study",registry,project_id=project)
            facts=audit.load_native_loop_development_report(mail,root/"study",registry,project_id=project,bundle=bundle)
            assert not {"final","confirmation","model_bytes"} & set(facts)
            assert bool(facts["candidate_id"])==(stop=="prefinal")
        pair=facts["candidates"]["attempts"]
        assert pair[1]["scores"]["candidate_mean_score"]<pair[0]["scores"]["candidate_mean_score"]
        assert [a["status"] for a in facts["candidates"]["attempts"]]==["measured","measured","duplicate"]
        assert rows(conf)==([] if stop=="decision_3" else [("committed",)])
        assert rows(final)==([("committed",)] if stop=="final" else [])
        # A non-selected trial cannot be removed or rewritten on recovery.
        wire1=r.stage_evidence("decision_1")
        path=mail/_llm_json.loads(wire1.request_json)["request_id"]/"response.json"
        path.write_bytes(path.read_bytes()+b" ")
        with pytest.raises(ValueError):
            if stop=="final": audit.verify_committed_native_loop_decisions(mail,full,full["binding"],bundle=bundle)
            else: audit.load_native_loop_development_report(mail,root/"study",registry,project_id=project,bundle=bundle)
    finally: e.close()


@pytest.mark.parametrize("bundle",[False,True])
def test_v2_claim_and_registry_cannot_retag_or_reset_intake(tmp_path,bundle):
    from harness.combined_assessment_authority import _known_source_keys,_read_stored_authority
    from harness.model_lab.declarative_equivalence_registry import equivalence_claimed_for_publication,reserve_equivalence_source
    from harness.model_lab.declarative_bundle_actual_registry import bundle_claimed_for_publication,reserve_bundle_source
    r,plans,kw,_=setup(tmp_path,bundle)
    root,registry,_,conf,final=provision(tmp_path)
    e=(p.ActualBundleLoopEvaluator if bundle else p.ActualEquivalenceLoopEvaluator)(registry=registry,state_dir=root/"study",authority=r,**kw)
    ids=dict(draft_id="3"*32,project_id="4"*32)
    try:
        pr=MailboxProbe(tmp_path/"mail",plans["outer"],plans["inner"]); pr.plans.update(plans)
        with pr: b=r.run_planning()
        release=e.acquire(binding=b)
        src=release.source_receipt
        h=reg.register_native_loop(registry,**ids,receipt=src,planning_session=r,expected_binding_sha256=b.binding_sha256)
        args=ids|dict(search_sha256=src.search_sha256,approved_scope_sha256=b.scope.approved_scope_sha256)
        with pytest.raises(ValueError): (reg.claim_equivalence_loop if bundle else reg.claim_bundle_loop)(registry,h["handle"],**args)
        cl=(reg.claim_bundle_loop if bundle else reg.claim_equivalence_loop)(registry,h["handle"],**args)
        with pytest.raises(ValueError): reg.claim_native_loop(registry,h["handle"],**args)
        with pytest.raises(ValueError):
            (bundle_claimed_for_publication if bundle else equivalence_claimed_for_publication)(registry,ids["project_id"])
        # Same shared host row must contribute its full v2 provenance even when
        # queried by a v1 source/alias comparison; no second launch or intake.
        with registry._transaction(False) as db:
            row=db.execute(f"SELECT {reg._COLS} FROM authorities WHERE handle=?",(cl.handle,)).fetchone()
        stored=_read_stored_authority(row)
        assert stored==cl.authority
        assert {f"content:{x}" for x in src.content_digests} | src.source._keys() <= _known_source_keys(stored)
        with pytest.raises(ValueError): (reserve_bundle_source if bundle else reserve_equivalence_source)(registry,src.binding)
        assert rows(conf)==rows(final)==[]
    finally: e.close()
