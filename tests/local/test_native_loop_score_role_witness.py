"""Invented data and scripted local mailbox only; no real source or authority."""
from dataclasses import asdict,replace

import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes,sha256
from harness import native_loop_audit as audit,native_loop_controller as controller
from harness.model_lab import app_native_loop_process as p,declarative_native_loop_registry as reg
from test_app_evaluator_process import provision
from test_equivalence_actual_controller import experiment
from test_dot_equivalence_transport import MailboxProbe
from test_native_loop_lifecycle import setup


@pytest.mark.parametrize("bundle",[False,True])
def test_exact_ordered_witness_matches_original_live_decision_before_each_score(tmp_path,bundle,monkeypatch):
    relay,plans,kw,x=setup(tmp_path,bundle)
    root,registry,_,_,_=provision(tmp_path)
    E=p.ActualBundleLoopEvaluator if bundle else p.ActualEquivalenceLoopEvaluator
    e=E(registry=registry,state_dir=root/"study",authority=relay,**kw)
    exp=experiment(x,objective="mse")
    # Use the already validated synthetic recipe on both lifecycle fixtures.
    exp["experiment"]["params"]={"alpha":10000}
    revised=experiment(x,objective="mse")["experiment"]
    revised["params"]={"alpha":0.01}
    plans.update(search=exp,decision_1=dict(action="measure",experiment=revised,seed=310),
                 decision_2=dict(action="measure",experiment=revised,seed=310),decision_3={},prefinal={})
    observed={}; errors=[]
    mail=tmp_path/"mail"

    def answer(stage,out):
        data=_llm_json.loads(pr.requests[-1]["messages"][1][1])
        if stage=="decision_3":
            value=dict(action="freeze",candidate_id=data["history"][0]["candidate_id"])
        elif stage=="prefinal":
            value=dict(action="evaluate_final",candidate_id=data["candidate_id"])
        else: return
        out["raw_response"]=json_bytes(value).decode()

    pr=MailboxProbe(mail,plans["outer"],plans["inner"],edit=answer)
    pr.plans.update(plans)
    ids=dict(draft_id="1"*32,project_id="2"*32)
    original=e._before_score_reservation

    def check(phase,grant,artifact,prev):
        try:
            r=e._release.source_receipt; b=e.binding
            manifest=p._check_manifest(artifact,grant,r,b,bundle=bundle)
            args=(mail,b,r,manifest,sha256(artifact),grant)
            opts=dict(bundle=bundle,confirmation=prev)
            live=e._controller.verify_live_role_witness(phase,evaluator_session=e,release=e._release)
            before={str(path):path.read_bytes() for path in mail.glob("*/*.json")}
            witness=audit.verify_native_loop_score_role_witness(*args,**opts)
            assert live==witness and witness.sha256==live.sha256
            assert before=={str(path):path.read_bytes() for path in mail.glob("*/*.json")}
            stages=(("join",) if bundle else ())+ ("outer","inner","consultation","ontology","search","decision_1","decision_2","decision_3")
            if phase=="final": stages+=("prefinal",)
            assert witness.ordered_roles==tuple((s,relay.stage_evidence(s).evidence_sha256) for s in stages)
            assert set(asdict(witness))=={"phase","bundle","ordered_roles","candidate_id","trial_chain_sha256",
                "measurement_sha256","selection_sha256","artifact_sha256","confirmation_receipt_sha256","grant_sha256"}
            assert witness.selection_sha256==manifest["selection_sha256"] and witness.grant_sha256==grant["grant_sha256"]
            assert witness.confirmation_receipt_sha256==(prev.receipt_sha256 if prev is not None else None)
            with pytest.raises(ValueError):
                audit.verify_native_loop_score_role_witness(*args[:-1],grant|{"grant_sha256":"7"*64},**opts)
            with pytest.raises(ValueError):
                audit.verify_native_loop_score_role_witness(*args[:3],manifest|{"trial_chain_sha256":"8"*64},*args[4:],**opts)
            if phase=="final":
                with pytest.raises(ValueError):
                    audit.verify_native_loop_score_role_witness(*args,bundle=bundle,confirmation=None)
                # Same candidate and artifact but different Confirmation receipt.
                with pytest.raises(ValueError):
                    audit.verify_native_loop_score_role_witness(*args,bundle=bundle,confirmation=replace(prev,authority_sha256="9"*64))
            # Any original role mutation, even whitespace, stops replay.
            turn=relay.stage_evidence(stages[-1])
            path=mail/_llm_json.loads(turn.request_json)["request_id"]/"diagnostic.json"
            raw=path.read_bytes()
            try:
                path.write_bytes(raw+b" ")
                with pytest.raises(ValueError,match="score_role_witness_unverified"):
                    audit.verify_native_loop_score_role_witness(*args,**opts)
            finally: path.write_bytes(raw)
            assert audit.verify_native_loop_score_role_witness(*args,**opts)==witness
            observed[phase]=(witness,args,opts)
        except BaseException as exc:
            errors.append(exc); raise
        return original(phase,grant,artifact,prev)

    monkeypatch.setattr(e,"_before_score_reservation",check)
    try:
        with pr:
            b=relay.run_planning()
            rel=e.acquire(binding=b)
            ticket=reg.register_native_loop(registry,**ids,receipt=rel.source_receipt,planning_session=relay,
                                            expected_binding_sha256=b.binding_sha256)
            e.bind_claim(reg.claim_native_loop(registry,ticket["handle"],**ids,search_sha256=rel.search_view.search_sha256,
                                              approved_scope_sha256=b.scope.approved_scope_sha256))
            C=controller.ActualBundleLoopController if bundle else controller.ActualEquivalenceLoopController
            c=C(relay=relay,evaluator=e,binding=b,release=rel)
            with pytest.raises(ValueError): c.verify_live_role_witness("confirmation",evaluator_session=e,release=rel)
            try: result=c.run()
            except Exception:
                if errors: raise errors[0]
                raise
            assert result.public_summary()["status"]=="completed"
            with pytest.raises(ValueError): c.verify_live_role_witness("final",evaluator_session=e,release=rel)
        a,b=(observed[ph][0] for ph in ("confirmation","final"))
        assert b.ordered_roles[:-1]==a.ordered_roles
        assert a.artifact_sha256==b.artifact_sha256 and a.selection_sha256==b.selection_sha256
        assert a.sha256!=b.sha256 and a.grant_sha256!=b.grant_sha256
        # Confirmation cannot be newly reconstructed from a later terminal
        # mailbox; only its exact original pre-score prefix was acceptable.
        with pytest.raises(ValueError):
            audit.verify_native_loop_score_role_witness(*observed["confirmation"][1],**observed["confirmation"][2])
        # A shorter otherwise well-formed role trace can be serialized, but
        # cannot be substituted for the independently reconstructed witness.
        assert replace(a,ordered_roles=a.ordered_roles[:-1]).sha256!=a.sha256
        with pytest.raises(ValueError): replace(a,ordered_roles=a.ordered_roles[:-2]+a.ordered_roles[-1:])
        with pytest.raises(ValueError): replace(b,ordered_roles=tuple(reversed(b.ordered_roles)))
        with pytest.raises(ValueError): replace(a,confirmation_receipt_sha256="1"*64)
        with pytest.raises(ValueError): replace(b,confirmation_receipt_sha256=None)
    finally: e.close()
