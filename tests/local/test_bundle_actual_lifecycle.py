"""Native evaluator arithmetic/authority checks, invented data + temporary stores only."""
from dataclasses import asdict, replace
from time import monotonic

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.bundle_actual_controller import ActualBundleController
from harness.bundle_actual_audit import verify_committed_bundle_decisions
from harness.model_lab import app_bundle_actual_process as e
from harness.model_lab import declarative_bundle_actual_frozen as codec
from harness.model_lab import declarative_equivalence_actual_frozen as flat
from harness.model_lab.declarative_bundle_actual_custody import verify_bundle_receipt, bundle_state, BundleIntakeBinding
from harness.model_lab.declarative_bundle_actual_materialize import predict_bundle_features
from harness.model_lab.declarative_bundle_actual_registry import register_bundle,claim_bundle
from test_dot_bundle_native_transport import arrange, probe_for
from test_app_evaluator_process import provision
from test_app_equivalence_actual_process import Wire
from test_equivalence_actual_controller import experiment
from test_declarative_bundle_actual_materialize import dataset,zipped,FACT,REF

ALIASES={FACT:("synthetic:fact",), REF:("synthetic:ref",)}


def rows(ledger):
    with ledger._transaction(False) as db:
        return db.execute("SELECT status FROM attempts").fetchall()


@pytest.mark.parametrize("objective,action", [("mse","hold"),("mae","evaluate_final"),("mse","evaluate_final")])
def test_eight_authored_turns_original_bundle_frozen_pair(tmp_path,objective,action):
    mail=tmp_path/"mail"
    relay,_,plans=arrange(mail)
    data=dataset()
    raw=zipped(data)
    root,registry,intake,conf,final=provision(tmp_path)
    evaluator=e.ActualBundleEvaluator(registry=registry,state_dir=root/"run",authority=relay,
                approved_publisher_host="example.invalid",member_aliases=ALIASES,test_transport=raw)
    ids=dict(draft_id="1"*32,project_id="2"*32)
    plans.update(search=experiment("area_height",objective=objective),freeze={},prefinal={})
    def decide(stage,resp):
        if stage not in ("freeze","prefinal"): return
        p=_llm_json.loads(probe.requests[-1]["messages"][1][1])
        assert p["training_objective"]==objective
        a="freeze" if stage=="freeze" else action
        resp["raw_response"]=json_bytes(dict(action=a,candidate_id=None if a=="hold" else p["candidate_id"])).decode()
    probe=probe_for(mail,plans,edit=decide)
    try:
        with probe:
            b=relay.run_planning()
            rel=evaluator.acquire(binding=b)
            r=rel.source_receipt
            assert r.raw_sha256==sha256(raw) and r.normalized_sha256==r.join.output_sha256!=r.raw_sha256
            assert verify_bundle_receipt(intake,r)==r.receipt_sha256
            assert {m.raw_sha256 for m in r.members}=={sha256(x) for x in data.values()}
            assert rel.search_view.search_sha256==r.nested.search_sha256 and r.join.fact_rows==280
            assert not any(hasattr(rel,k) for k in ("development_csv","holdout_csv","confirmation_csv","joined_csv"))
            with pytest.raises(ValueError): evaluator.verify_returned_release(replace(rel))
            reg=register_bundle(registry,**ids,receipt=r,planning_session=relay,expected_binding_sha256=b.binding_sha256)
            claim=claim_bundle(registry,reg["handle"],**ids,search_sha256=r.search_sha256,
                               approved_scope_sha256=b.scope.approved_scope_sha256)
            evaluator.bind_claim(claim)
            c=ActualBundleController(relay=relay,evaluator=evaluator,binding=b,release=rel)
            with pytest.raises(ValueError): c.verify_live("confirmation",evaluator_session=evaluator,release=rel)
            out=c.run()
            assert [p["native_phase"] for p in probe.requests]==["join","outer","inner","consultation","ontology",
                                                              "search","freeze","prefinal"]
        assert rows(conf)==[("committed",)]
        if action=="hold":
            assert not list((root/"run").glob("reference-*.snapshot"))
            assert rows(final)==[] and out.artifact is None and out.public_summary()["status"]=="deferred"
            with pytest.raises(ValueError): evaluator.finalize(permit=c,artifact=b"attempt")
            return
        assert out.public_summary()["status"]=="completed" and rows(final)==[("committed",)]
        assert (root/"run"/"reference-0.snapshot").read_bytes()==data[REF]
        # Vault loss cannot force a re-fetch; publication verifies linked original stores.
        (root/"run"/"source.sealed").rename(root/"run"/"source-unavailable")
        saved=e.load_committed_bundle_evaluation(root/"run",registry,project_id=ids["project_id"])
        assert verify_committed_bundle_decisions(mail,saved,saved["binding"])==out.public_summary()["search"]
        assert saved["model_bytes"]==out.artifact and saved["final"]==out.final_receipt
        m=saved["manifest"]
        assert m["training_objective"]==objective and m["feature_cols"]==["area_height"]
        assert m["rule_id"]=="constant_median" and m["training_rows"]==r.nested.search_rows
        assert m["archive_sha256"]==r.raw_sha256 and m["prediction_contract_sha256"]==r.prediction_contract_sha256
        assert set(m["tuple_cols"])=={"weather","area_height"}
        for ledger in (conf,final):
            with ledger._transaction(False) as db:
                keys=set(x[0] for x in db.execute("SELECT key FROM aliases"))
                assert {"content:"+d for d in r.content_digests}<=keys
        for phase in ("confirmation","final"):
            assert saved[phase].artifact_sha256==out.artifact_sha256 and saved[phase].transport_kind=="invented_test_transport"
        contract=saved["prediction_contract"]
        features=predict_bundle_features(zipped({REF:data[REF], FACT:b"unit,area_code,weather\nf,A000,10\ns,B070,18\n"}),
                binding=b,expected_binding_sha256=b.binding_sha256,prediction_contract=contract,
                expected_contract_sha256=r.prediction_contract_sha256,feature_cols=m["feature_cols"])
        predictions=codec.predict_actual_frozen(saved["model_bytes"],out.artifact_sha256,features)
        assert len(predictions)==2 and predictions[0]!=predictions[1]  # changing selected lookup input has effect
        with pytest.raises(ValueError): flat.read_actual_frozen_manifest(out.artifact,out.artifact_sha256)
        for key in ("join_role_evidence_sha256","archive_sha256","prediction_contract_sha256","member_identities_sha256"):
            changed=json_bytes(_llm_json.loads(out.artifact)|{key:"e"*64})
            with pytest.raises(ValueError): codec.read_actual_frozen_manifest(changed,sha256(changed))
        diag=next(mail.glob("*/diagnostic.json"))
        diag.write_bytes(diag.read_bytes()+b" ")
        with pytest.raises(ValueError): verify_committed_bundle_decisions(mail,saved,saved["binding"])
        assert rows(final)==[("committed",)] and rows(conf)==[("committed",)]
    finally:
        evaluator.close()


def test_failed_observed_zip_spends_lease_and_no_model(tmp_path):
    relay,_,plans=arrange(tmp_path/"mail")
    with probe_for(tmp_path/"mail",plans): b=relay.run_planning()
    root,reg,intake,cl,fl=provision(tmp_path)
    kwargs=dict(registry=reg,authority=relay,member_aliases=ALIASES,approved_publisher_host="example.invalid")
    malformed=b"invented invalid archive"
    ev=e.ActualBundleEvaluator(state_dir=root/"first",test_transport=malformed,**kwargs)
    with pytest.raises(ValueError): ev.acquire(binding=b)
    low=BundleIntakeBinding.from_planning(relay.source,b,member_aliases=ALIASES)
    assert bundle_state(intake,low).status=="closed_without_receipt"
    with intake._transaction(False) as db:
        assert db.execute("SELECT family FROM content WHERE digest=?",(sha256(malformed),)).fetchone()==(relay.source.family,)
    with pytest.raises(ValueError):
        e.ActualBundleEvaluator(state_dir=root/"second",test_transport=zipped(dataset()),**kwargs).acquire(binding=b)
    assert rows(cl)==rows(fl)==[]
    with pytest.raises(ValueError): e.ActualBundleEvaluator(state_dir=root/"bad",enable_actual=True,**kwargs)


def test_original_publisher_transport_after_durable_reserve_only(tmp_path,monkeypatch):
    """One invented URL intercepted locally. No real network or historical ledger."""
    from harness.broker.dot_bundle_native_transport import DotBundleNativeTransport,BundleNativePlanningScope
    from harness.contracts.common import canonical_sha256
    from harness.model_lab.declarative_bundle_native_metadata import project_bundle_origins
    from harness.model_lab.declarative_bundle_plan import BundleJoinPlan
    _,args,plans=arrange(tmp_path/"unused")
    s=replace(args["source"],family="invented-eval",edition="invented-edition",aliases=("table-f","table-r"),
              locator="https://publisher.example/invented.zip")
    scope=BundleNativePlanningScope(**(asdict(args["scope"])|dict(source_binding_sha256=s.binding_sha256)))
    _,_,desc=project_bundle_origins(args["metadata"],BundleJoinPlan.model_validate(plans["join"]["plan"]),s.binding_sha256)
    plans["outer"]["plan"]["descriptor_sha256"]=desc.descriptor_sha256
    plans["inner"]["plan"]["outer_plan_sha256"]=canonical_sha256(plans["outer"]["plan"])
    relay=DotBundleNativeTransport(tmp_path/"mail",**(args|dict(source=s,scope=scope,expected_planning_sha256=scope.planning_sha256)))
    with probe_for(tmp_path/"mail",plans): b=relay.run_planning()
    root,reg,intake,cl,fl=provision(tmp_path)
    low=BundleIntakeBinding.from_planning(s,b,member_aliases={FACT:("table-f",),REF:("table-r",)})
    received=[]
    raw=zipped(dataset())
    def fetch(locator,*,deadline_monotonic):
        assert bundle_state(intake,low).status=="reserved"
        received.append(locator)
        return raw,locator
    monkeypatch.setattr(e,"_fetch_exact",fetch)
    r,view,held=e._acquire(Wire(b"fetch"),monotonic()+30,e.common._ACTUAL,s,b,low,(),reg,intake,root)
    assert received==[s.locator] and verify_bundle_receipt(intake,r)==r.receipt_sha256
    assert r.nested.search_sha256==view.search_sha256 and r.nested.confirmation_sha256==sha256(held[0])
    assert r.holdout_sha256==sha256(held[1])
    with pytest.raises(ValueError):
        e._acquire(Wire(b"fetch"),monotonic()+30,e.common._ACTUAL,s,b,low,(),reg,intake,root)
    assert received==[s.locator] and rows(cl)==rows(fl)==[]


@pytest.mark.parametrize("stop",["freeze","prefinal"])
def test_explicit_dev_report_original_roles_and_restart_no_final(tmp_path,stop,monkeypatch):
    from harness.bundle_actual_audit import load_bundle_development_report
    mail=tmp_path/"mail"
    relay,_,plans=arrange(mail)
    data=dataset(); raw=zipped(data)
    root,registry,intake,conf,final=provision(tmp_path)
    # This temporary test registry gets the same bundle-only publication table
    # as the explicit Studio admission initialization.
    with registry._transaction(True) as db:
        db.execute("CREATE TABLE bundle15_development(project_id TEXT PRIMARY KEY, receipt_sha256 TEXT NOT NULL)")
    ev=e.ActualBundleEvaluator(registry=registry,state_dir=root/"dev",authority=relay,
                approved_publisher_host="example.invalid",member_aliases=ALIASES,test_transport=raw)
    ids=dict(draft_id="1"*32,project_id="2"*32)
    plans.update(search=experiment("area_height",objective="mae"),freeze={},prefinal={})
    def edit(stage,resp):
        if stage not in ("freeze","prefinal"): return
        p=_llm_json.loads(probe.requests[-1]["messages"][1][1])
        assert p["training_objective"]=="mae"
        action="report" if stage==stop else "freeze"
        resp["raw_response"]=json_bytes(dict(action=action,candidate_id=None if stage==stop else p["candidate_id"])).decode()
    probe=probe_for(mail,plans,edit=edit)
    try:
        with probe:
            b=relay.run_planning(); rel=ev.acquire(binding=b); r=rel.source_receipt
            reg=register_bundle(registry,**ids,receipt=r,planning_session=relay,expected_binding_sha256=b.binding_sha256)
            ev.bind_claim(claim_bundle(registry,reg["handle"],**ids,search_sha256=r.search_sha256,
                                      approved_scope_sha256=b.scope.approved_scope_sha256))
            controller=ActualBundleController(relay=relay,evaluator=ev,binding=b,release=rel)
            result=controller.run()
            assert result.artifact is result.artifact_sha256 is result.final_receipt is None
            s=result.public_summary()
            assert s["status"]=="reported" and s["stage"]==stop and s["action"]=="report_dev_results"
            assert "confirmation" not in s and "final" not in s
            assert [q["native_phase"] for q in probe.requests][-1]==stop
            with pytest.raises(ValueError): controller.run()
        assert rows(final)==[] and rows(conf)==([("committed",)] if stop=="prefinal" else [])
        assert not (root/"dev"/"final.json").exists()
        assert not list((root/"dev").glob("reference-*.snapshot"))
        assert (root/"dev"/"artifact.json").exists() is (stop=="prefinal")
    finally:
        ev.close()
    # No live role or source. Recovery may not refit, score, predict, or use
    # the caller's unauthenticated aggregate. Private source vault unavailable.
    (root/"dev"/"source.sealed").rename(root/"dev"/"offline-vault")
    monkeypatch.setattr(codec,"fit_actual_frozen",lambda *_a,**_k:pytest.fail("report refit"))
    monkeypatch.setattr(codec,"score_actual_frozen",lambda *_a,**_k:pytest.fail("report rescore"))
    out=load_bundle_development_report(mail,root/"dev",registry,project_id=ids["project_id"])
    assert out["search"]==s["search"] and out["feature_cols"]==["area_height"]
    assert out["fixture_only"] and out["action"]=="report_dev_results" and out["role_action"]=="report"
    assert "confirmation" not in out and "final" not in out and "model_bytes" not in out
    receipt=(root/"dev"/"development.json").read_bytes()
    assert str(s["search"]["candidate_mean_score"]).encode() not in receipt
    path=root/"dev"/"development.json"
    doc=_llm_json.loads(receipt); doc["measurement_sha256"]="8"*64
    path.write_bytes(json_bytes(doc))
    with pytest.raises(ValueError):
        load_bundle_development_report(mail,root/"dev",registry,project_id=ids["project_id"])
    path.write_bytes(receipt)
    with pytest.raises(ValueError):
        e.load_committed_bundle_evaluation(root/"dev",registry,project_id=ids["project_id"])
    assert load_bundle_development_report(mail,root/"dev",registry,project_id=ids["project_id"])["receipt_sha256"]==out["receipt_sha256"]
    original=next(mail.glob("*/diagnostic.json"))
    original.write_bytes(original.read_bytes()+b" ")
    with pytest.raises(ValueError):
        load_bundle_development_report(mail,root/"dev",registry,project_id=ids["project_id"])
    assert rows(final)==[] and rows(conf)==([("committed",)] if stop=="prefinal" else [])
