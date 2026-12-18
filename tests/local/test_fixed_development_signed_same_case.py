"""Same-case staged bytes -> app's 3 typed roles -> separately signed fixture-only learner.

Replies are scripted through the real private app mailbox, never an LLM.
A dedicated Windows caller can run the same fixture with the stock native guard.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import csv
import json
import os
import pickle
import struct
from threading import Lock
from time import monotonic, sleep

import pytest

from harness import studio_desktop, studio_lifecycle, studio_overview
from harness._artifact_io import json_bytes, sha256
from harness.broker import dot_assisted_transport as relay
from harness.contracts.common import canonical_json, canonical_sha256
from harness.model_lab import fixed_development_multiclass as app, fixed_development_synthetic_signed_case as signed, kitchen
from harness.model_lab.runtime.common import SCREEN_FAST
from harness.studio_fixed_development_candidates import FixedCandidateRoleCapability, propose_fixed_development_candidates
from harness.studio_intake_custody import IntakeTransmissionPermit, seal_intake
from harness.studio_predefined_development_plan import (
    ClassificationTarget, PredefinedPlanningAdmission, PredefinedPlanningCapability, PublicDevelopmentLayout,
    propose_predefined_development,
)

_COLUMNS=("shape","texture","outcome")
_TRAIN=tuple((10*category+offset%3,offset%2,label) for category,label in enumerate(("a","b","c")) for offset in range(12))
_VAL=tuple((10*category+offset,offset%2,label) for category,label in enumerate(("a","b","c")) for offset in range(3))
_ROLE_NAMES=("ontology_preview","predefined_development_proposal","fixed_development_candidate_selection")
_INTENT={"direction":"Investigate the registered categorical outcome within this development sample.","question":"",
    "strategy":"single","suggested":[1],"roles":["main"],"mode":"static","origin":"","settled":"","lag":None,
    "group":"","id":"","composite":None,"research_intent":"predictive_research","intent_reason":"Registered outcome."}
_PLAN={"action":"propose","reason":"Compare the fixed documented development layout.","plan":{
    "option":"fixture_pub","task":"multiclass","target":"outcome","features":["shape"],"objective_metric_id":"macro_f1"}}
_CANDIDATES={"action":"design","reason":"Try a linear and a nonlinear probability model.","timeout_seconds":25,
    "recipes":[
        {"estimator":"linear_regularized","training_objective":"logloss","preprocessing":"standardize","seed":23,
         "max_iter":120,"logistic_c":8.0,"learning_rate":None,"max_leaf_nodes":None,"min_samples_leaf":None,
         "l2_regularization":None},
        {"estimator":"hist_gbdt","training_objective":"logloss","preprocessing":"raw","seed":11,
         "max_iter":45,"logistic_c":None,"learning_rate":0.2,"max_leaf_nodes":6,"min_samples_leaf":2,
         "l2_regularization":0.2}]}


def _private(path):
    if os.name=="nt":
        with relay.dot_windows_private.private_directory(path,create=True):
            pass
    else:
        path.mkdir(mode=0o700)
    return path


def _csv_bytes():
    from io import StringIO
    stream=StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\r\n")
    writer.writerow(_COLUMNS)
    writer.writerows((*_TRAIN,*_VAL))
    return stream.getvalue().encode("ascii")


class _Session:
    autonomous_research_intake=True
    first_message="Design a historical classification development experiment for this fixture."
    def __init__(self,meta,custody,transport):
        self.meta,self.intake_custody,self.transport=meta,custody,transport
    def send(self,context):
        assert self.intake_custody.current()
        value=self.transport.send(context)
        assert self.intake_custody.current()
        return value


def _prep(tmp_path):
    root=_private(tmp_path.resolve()/"fixed-same")
    project=_private(root/("3"*32))
    mailbox=_private(root/"mail")
    data=_csv_bytes()
    source=root/"publisher-fixture.csv"
    source.write_bytes(data)
    source_hash=sha256(data)
    t,v=tuple(range(len(_TRAIN))),tuple(range(len(_TRAIN),len(_TRAIN)+len(_VAL)))
    # This role never signs owner modeling rights, opens any other partition, or grants a fit.
    source_only={"kind":"synthetic_independent_staging_only.v1","source":source_hash,"columns":list(_COLUMNS),
                 "membership":app.membership_digest(t,v),"tail_access":False,"may_fit":False}
    source_proof=canonical_sha256(source_only)
    profile=studio_desktop.prepare_upload([source],project,desktop=False)
    assert sha256((project/"input.csv").read_bytes())==source_hash
    assert profile["rows"]==len(_TRAIN)+len(_VAL) and tuple(profile["columns"])==_COLUMNS
    generation="6"*32
    build=studio_lifecycle.resume_contract()
    meta={"id":project.name,"resume_contract":build,"autonomous_research_intake":"v1","search_only":True,
          "provider":"dot_assisted","public_research":False,"model":relay.MODEL,"effort":relay.EFFORT,
          "max_seconds":60,"dot_max_calls":3,"message":_Session.first_message,"profile":profile}
    studio_lifecycle.save(project/"meta.json",meta)
    studio_lifecycle.register(project,os.getpid(),generation)
    permit=IntakeTransmissionPermit(source_hash,_COLUMNS,source_proof,lambda:source_proof)
    custody=seal_intake(project,generation,permit,current_catalog_sha256=lambda:None,origin_meta_sha256=canonical_sha256(meta))
    session=_Session(meta,custody,relay.DotAssistedTransport(mailbox,project_id=project.name,max_calls=3,max_seconds=60,
                      max_request_bytes=40_000,max_response_bytes=16_384))
    # All facts below are deterministic public/synthetic staging inputs, independently held
    # outside the metadata role. Full admitted view pin never imposes the role's feature order.
    layout=PublicDevelopmentLayout(option="fixture_pub",source_rows=profile["rows"],train_rows=len(t),
        validation_rows=len(v),publisher_edition_sha256="1"*64,custodian_receipt_sha256=source_proof,
        membership_sha256=app.membership_digest(t,v),
        training_view_sha256=app.view_digest(_COLUMNS,t,_TRAIN),validation_view_sha256=app.view_digest(_COLUMNS,v,_VAL),
        same_source_disjoint_and_exhaustive=True,scope="publisher_defined_development_only")
    return root,project,mailbox,source_hash,source_only,source_proof,profile,session,layout,t,v


def _roles(prep, final_reply):
    root,project,mailbox,source_hash,source_only,source_proof,profile,session,layout,t,v=prep
    pins=[]
    def take(pin):
        if pin in pins:
            return False
        pins.append(pin)
        return True
    def control():
        intent=studio_overview.review_tables(session,[profile])
        assert intent["research_intent"]=="predictive_research" and intent["indices"]==[0]
        admission=PredefinedPlanningAdmission(project_id=project.name,source_sha256=source_hash,
            intake_pins_sha256=session.intake_custody.pins_sha256,first_intent_sha256=intent["first_intent_sha256"],
            layouts=(layout,),targets=(ClassificationTarget(column="outcome",task="multiclass"),),
            inputs=("shape","texture"))
        ah=canonical_sha256(admission.model_dump(mode="json"))
        proposal=propose_predefined_development(session,PredefinedPlanningCapability(ah,lambda:admission,take),
                        intent,custody=session.intake_custody)
        assert proposal["status"]=="proposed" and proposal["execution_authority"] is False
        pin=proposal["proposal_sha256"]
        chosen=propose_fixed_development_candidates(session,FixedCandidateRoleCapability(pin,lambda:pin,take),
                        proposal,custody=session.intake_custody)
        return admission,proposal,chosen
    witnesses=[]
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(control)
        for role,reply in zip(_ROLE_NAMES,(_INTENT,_PLAN,final_reply),strict=True):
            pending=None
            end=monotonic()+12
            while not future.done() and monotonic()<end:
                run=relay._read_json(mailbox/"run.json")
                ticket=run["active"]
                if ticket and (mailbox/ticket/"waiting.json").is_file():
                    pending=relay.pending(mailbox)
                if pending:
                    break
                sleep(.03)
            if future.done():
                future.result()  # Natural error, not a subsequent attempt.
            assert pending and pending["role"]==role
            ticket=pending["ticket"]
            raw,rh=relay.claim_envelope(mailbox,ticket)
            wire=json.loads(raw)
            assert wire["project_id"]==project.name and wire["model"]==relay.MODEL
            text=wire["messages"][1][1]
            assert all(forbidden not in text for forbidden in ('"a"','"b"','"c"',str(project),source_hash,source_proof,
                 "train_ordinals","validation_ordinals","class_values","class_proportions"))
            response=json_bytes(reply)
            relay.submit(mailbox,ticket,rh,response)
            witnesses.append((ticket,rh,sha256(response)))
        admitted,proposal,chosen=future.result(timeout=10)
    assert len(pins)==2 and relay._read_json(mailbox/"run.json")["calls"]==3
    for ticket,request_sha,response_sha in witnesses:
        terminal=relay._read_json(mailbox/ticket/"terminal.json")
        assert terminal["provider_verified"] is False and terminal["actual_model"] is None
        assert (terminal["request_sha256"],terminal["response_sha256"])==(request_sha,response_sha)
    return admitted,proposal,chosen,witnesses


def _execute(prep,stages,*,signature_backend):
    if signature_backend not in {"python_ed25519","windows_pinned_node"}:
        raise ValueError("Unknown fixture-only signature backend.")
    root,project,mailbox,source_hash,staging_only,staging_proof,_,session,layout,t,v=prep
    admitted,proposal,result,witnesses=stages
    assert result["status"]=="designed" and result["execution_authority"] is False and staging_only["may_fit"] is False
    assert {p.name for p in project.iterdir()}=={"input.csv","meta.json","worker.json"}
    selected=result["receipt"]
    choices=selected.choices
    assert selected.plan_sha256==proposal["proposal_sha256"] and len(choices.candidate_sha256s)==2
    # Staging role receipt and candidate role result alone do not grant one file open.
    with pytest.raises(PermissionError):
        app.execute_fixed_development_multiclass(admitted,proposal,choices,None,enabled=True)
    build=studio_lifecycle.resume_contract()
    executor_generation="7"*32
    assert build==session.meta["resume_contract"]
    studio_lifecycle.register(project,os.getpid(),executor_generation)
    assert not session.intake_custody.current(), "Closed planning generation cannot authorize learning."
    execution=canonical_sha256({"contract":"fixed-public-development-multiclass-execution-v1",
        "admission_sha256":proposal["admission_sha256"],"proposal_sha256":proposal["proposal_sha256"],
        "source_sha256":source_hash,"layout":layout.model_dump(mode="json"),"candidates":choices.model_dump(mode="json")})
    local_model_scope={"owner":"synthetic-only","may_fit":True,"no_official":True,"execution":execution,
                       "build":build,"accepted_private_wire_hashes":[pair[1:] for pair in witnesses]}
    revision=canonical_sha256(local_model_scope)
    bound=signed.SyntheticFixedCase(scope=signed._PURPOSE,cohort="synthetic_fixture_only",nonce_sha256="8"*64,
        project=project.name,planning_generation=session.intake_custody.generation,executor_generation=executor_generation,
        build_sha256=build,source_sha256=source_hash,membership_sha256=layout.membership_sha256,
        train_view_sha256=layout.training_view_sha256,validation_view_sha256=layout.validation_view_sha256,
        accepted_intent_sha256=admitted.first_intent_sha256,accepted_plan_sha256=proposal["proposal_sha256"],
        accepted_candidate_action_sha256=selected.sha256_of_choices,developer_execution_sha256=execution,
        independent_custody_receipt_sha256=staging_proof, authenticated_owner_evidence_sha256=canonical_sha256(local_model_scope),
        owner_principal_sha256="a"*64,active_owner_revision_sha256=revision,approved_column_aliases=_COLUMNS,
        approved_target_alias="outcome",train_rows=len(t),validation_rows=len(v),after_ms=1000,before_ms=3000,
        local_guarded_development=True,allow_donor_test=False,allow_official=False,allow_model_export=False,
        allow_prediction_output=False,allow_external_release=False)
    canonical=canonical_json(bound.model_dump(mode="json"))
    expected=canonical_sha256(bound.model_dump(mode="json"))
    if signature_backend=="windows_pinned_node":
        from harness.model_lab._synthetic_fixed_native_crypto import fixture_proof

        owner_pub,owner_signature=fixture_proof(signed._OWNER_DOMAIN+canonical)
        custody_pub,custody_signature=fixture_proof(signed._CUSTODY_DOMAIN+canonical)
    else:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        owner,custodian=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
        pub=lambda key:key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
        owner_pub,custody_pub=pub(owner),pub(custodian)
        owner_signature,custody_signature=owner.sign(signed._OWNER_DOMAIN+canonical),custodian.sign(signed._CUSTODY_DOMAIN+canonical)
    evidence=signed.SignedSyntheticFixedCase(canonical,owner_signature,custody_signature)
    visited,spent=[],[]
    locker=Lock()
    def active():
        studio_lifecycle.check_worker(project,executor_generation)
        return revision,build,executor_generation
    def reserve(nonce,scope):
        with locker:
            if spent or nonce!=bound.nonce_sha256 or scope!=expected:
                return False
            spent.append(scope)
            return True
    def reader(case):
        assert case==bound and spent==[expected]
        visited.append(case.nonce_sha256)
        path=project/"input.csv"
        assert sha256(path.read_bytes())==source_hash
        with path.open(encoding="ascii",newline="") as stream:
            rows=csv.reader(stream,strict=True)
            assert tuple(next(rows))==_COLUMNS
            exact=tuple((int(f1),int(f2),label) for f1,f2,label in rows)
        assert len(exact)==len(t)+len(v)
        return app.FixedDevelopmentInputs(execution,source_hash,"publisher_defined_development_only",t,v,
            tuple(exact[i] for i in t),tuple(exact[i] for i in v),selected.sources)
    gate=signed.SyntheticFixedCaseHost(bound,expected,owner_pub,custody_pub,lambda:2000,active,reserve,reader,signature_backend)
    for invalid in (None, replace(evidence,detached_owner_signature=evidence.detached_custody_signature)):
        with pytest.raises(PermissionError):
            signed.establish_fixture_authority(invalid,host=gate,enabled=True)
    assert not visited and not spent
    capability=signed.establish_fixture_authority(evidence,host=gate,enabled=True)
    assert not visited and not spent
    out=app.execute_fixed_development_multiclass(admitted,proposal,choices,capability,enabled=True)
    assert [m.candidate_sha256 for m in out["observations"]]==list(choices.candidate_sha256s)
    assert [m.value for m in out["observations"]]==pytest.approx([1.0,1.0])
    assert out["official_evaluation"] is out["model_exported"] is False
    assert len(spent)==len(visited)==1
    with pytest.raises(PermissionError):
        app.execute_fixed_development_multiclass(admitted,proposal,choices,capability,enabled=True)
    assert {p.name for p in project.iterdir()}=={"input.csv","meta.json","worker.json"}
    assert len(spent)==len(visited)==1
    return out


def test_same_staged_source_app_roles_signed_development_without_real_role_or_fit(tmp_path,monkeypatch):
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519", exc_type=ImportError)
    prep=_prep(tmp_path)
    stages=_roles(prep,_CANDIDATES)
    calls=[]
    def transport(data,timeout,*,execution_profile):
        assert 0<timeout<=25 and execution_profile==SCREEN_FAST
        with BytesIO(data) as stream:
            request=pickle.load(stream)
            ((batch,_),)=pickle.load(stream)
            assert not stream.read(1)
        assert tuple(request["train"].columns)==("shape","outcome")
        assert tuple(batch.columns)==("shape",)
        assert list(batch.index)==list(range(len(_VAL)))
        calls.append(sha256(request["source"].encode()))
        estimates=[[float(value//10==index) for index in range(3)] for value in batch["shape"]]
        body=json.dumps({"predictions":[estimates]}).encode()
        return struct.pack("!Q",len(body))+body
    monkeypatch.setattr(kitchen,"run_worker",transport)
    _execute(prep,stages,signature_backend="python_ed25519")
    assert calls==list(stages[2]["receipt"].choices.candidate_sha256s)


def test_candidate_hold_and_no_staging_rights_promotion(tmp_path):
    prep=_prep(tmp_path)
    admitted,proposal,held,_=_roles(prep,{"action":"hold","reason":"Not enough evidence to set candidate parameters.",
                                          "recipes":None,"timeout_seconds":None})
    assert held=={"status":"held","reason":"Not enough evidence to set candidate parameters.","execution_authority":False}
    assert prep[4]["may_fit"] is False
    assert {p.name for p in prep[1].iterdir()}=={"input.csv","meta.json","worker.json"}


def genuine_windows_fixed_same_case(tmp_path):
    from harness.model_lab.runtime import select_backend
    assert os.name=="nt" and select_backend()=="windows_guarded"
    prep=_prep(tmp_path)
    return _execute(prep,_roles(prep,_CANDIDATES),signature_backend="windows_pinned_node")


def test_app_rejects_duplicate_recipe_in_actual_private_mailbox(tmp_path):
    prep=_prep(tmp_path)
    replies={**_CANDIDATES,"recipes":[_CANDIDATES["recipes"][0],_CANDIDATES["recipes"][0]]}
    _,_,reply,_=_roles(prep,replies)
    assert reply=={"status":"rejected","reason":"fixed_candidate_duplicate"}
    assert {p.name for p in prep[1].iterdir()}=={"input.csv","meta.json","worker.json"}
