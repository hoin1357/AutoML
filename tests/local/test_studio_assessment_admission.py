"""Actual Studio upload/Start API, synthetic host registry and launcher only.

No live model, publisher retrieval, fixture scoring, or production activation.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from harness import studio, studio_connection, studio_lifecycle
from harness._artifact_io import read_artifact_bytes, sha256
from harness.assessment_host import AssessmentHostRegistry, ClaimedAssessmentHost
from harness.evaluator_reservation import CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from test_assessment_host import _source

ORIGIN = "http://127.0.0.1:41891"
_GOAL = "공개 훈련 자료에서 검증 가능한 예측 연구 목표를 제안해 주세요."
_RAW = b"x,y\n1,2\n3,4\n5,6\n7,8\n"


def _fail(*args, **kwargs):
    pytest.fail("Unexpected ordinary/DEV launcher or unverified assessment action")


def _stores(tmp_path):
    private = tmp_path / "private-host"; private.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(private/"intake.db")
    confirmation = CustodyLedger.initialize(private/"confirmation.db")
    final = CustodyLedger.initialize(private/"final.db")
    registry = AssessmentHostRegistry.initialize(private/"registry.db", intake_ledger=intake,
                                               confirmation_ledger=confirmation, final_ledger=final)
    receipt, custody = _source(intake, final)
    return registry, receipt, custody


def _start_client(tmp_path, monkeypatch, *, registry=None, launcher=None):
    monkeypatch.setattr(studio, "_launch", _fail)
    monkeypatch.setattr(studio_connection.Connection, "settings", _fail)
    # Assessor source-body/scoring APIs are off limits even when injecting a
    # real registry and a synthetic launcher. This test registers invented
    # metadata, never accesses its source body or evaluates any data.
    from harness.model_lab import declarative_source_intake, declarative_source_vault, declarative_judge
    monkeypatch.setattr(declarative_source_intake, "_fetch_exact", _fail)
    monkeypatch.setattr(declarative_source_vault, "open_committed_source", _fail)
    monkeypatch.setattr(declarative_judge, "evaluate_synthetic_holdout", _fail)
    return TestClient(studio.create_app(tmp_path / "projects", ORIGIN, "launch-code", root=tmp_path,
        assessment_registry=registry, assessment_launcher=launcher), base_url=ORIGIN, headers={"X-Studio":"1"})


def _draft(client, tmp_path):
    assert client.post("/api/session", headers={"X-Launch":"launch-code"}).is_success
    res = client.post("/api/upload", files={"file":("invented-training.csv",_RAW,"text/csv")})
    assert res.status_code==200, res.text
    ident = res.json()["id"]; folder = tmp_path / "projects/.drafts" / ident
    staged = read_artifact_bytes(folder/"input.csv")
    return ident, folder, staged


def _register(registry, receipt, custody, ident, staged, **updates):
    values = dict(receipt=receipt,custody=custody,draft_id=ident,project_id=ident,
                  upload_sha256=sha256(staged),development_sha256=sha256(staged),
                  approved_scope_sha256=studio.assessment_scope_sha256(_GOAL,"guided"),model="gpt-6.2-astra",
                  effort="ultra",max_calls=24,max_seconds=1800,max_response_bytes=100_000,final_capable=True)
    values.update(updates)
    return registry.register(**values)["handle"]


def _body(ident, handle):
    return {"draft":ident,"name":"invented assessment","message":_GOAL,"consent":True,"assessment_handle":handle}


@pytest.mark.parametrize("injected",["neither","registry_only","launcher_only"])
def test_absent_host_pair_never_claims_or_mutates_upload(tmp_path,monkeypatch,injected):
    registry, receipt,custody = _stores(tmp_path)
    with _start_client(tmp_path,monkeypatch,registry=registry if injected=="registry_only" else None,
                       launcher=_fail if injected=="launcher_only" else None) as client:
        ident,draft,staged=_draft(client,tmp_path); handle=_register(registry,receipt,custody,ident,staged)
        before = (draft/"profile.json").read_bytes()
        response=client.post("/api/projects",json=_body(ident,handle))
        assert response.status_code==409
        assert registry.public_status(handle)["status"]=="registered"
        assert (draft/"input.csv").read_bytes()==staged and (draft/"profile.json").read_bytes()==before
        assert not (tmp_path/"projects"/ident).exists()


@pytest.mark.parametrize("change",[
    {"message":"다른 목표"},{"research_mode":"team"},{"consent":"true"},{"consent":False},
    {"search_only":True},{"public_research":True},{"max_tokens":10000},{"max_seconds":1800},{"input_price":0},{"output_price":0},
    {"options":{}},{"options":{"holdout":"private-path"}},{"model":"arbitrary"},{"approved_scope_sha256":"0"*64},
    {"assessment_handle":"bad"},{"dot_dev":{"provider":"dot-dev-mailbox","model":"fixture-agent","effort":"ultra",
        "max_calls":24,"max_response_bytes":100000,"execution_kind":"trusted_declarative_dev"}},
])
def test_browser_cannot_override_registered_scope_or_connection(tmp_path,monkeypatch,change):
    registry,receipt,custody=_stores(tmp_path)
    monkeypatch.setenv("HARNESS_STUDIO_DOT_DEV_MAILBOX","1")
    with _start_client(tmp_path,monkeypatch,registry=registry,launcher=_fail) as client:
        ident,draft,staged=_draft(client,tmp_path);handle=_register(registry,receipt,custody,ident,staged)
        response=client.post("/api/projects",json={**_body(ident,handle),**change})
        assert response.status_code in (400,409,422), response.text
        assert registry.public_status(handle)["status"]=="registered" and (draft/"input.csv").read_bytes()==staged
        assert not (tmp_path/"projects"/ident).exists()


@pytest.mark.parametrize("damage",["wrong-upload-hash","wrong-development-hash","mutated-staged-bytes","other-draft"])
def test_claim_requires_exact_current_normalized_draft_and_project(tmp_path,monkeypatch,damage):
    registry,receipt,custody=_stores(tmp_path)
    with _start_client(tmp_path,monkeypatch,registry=registry,launcher=_fail) as client:
        ident,draft,staged=_draft(client,tmp_path)
        original=ident
        updates={}
        if damage=="wrong-upload-hash": updates["upload_sha256"]=sha256(_RAW + b"different raw")
        elif damage=="wrong-development-hash": updates["development_sha256"]=sha256(staged+b"different transform")
        handle=_register(registry,receipt,custody,ident,staged,**updates)
        if damage=="mutated-staged-bytes": (draft/"input.csv").write_bytes(staged+b"\n")
        elif damage=="other-draft": ident,draft,staged=_draft(client,tmp_path)
        expected=(draft/"input.csv").read_bytes()
        response=client.post("/api/projects",json=_body(ident,handle))
        assert response.status_code==409
        assert registry.public_status(handle)["status"]=="registered"
        assert (draft/"input.csv").read_bytes()==expected
        assert not (tmp_path/"projects"/original).exists()


def test_exact_private_claim_and_sanitized_public_status_no_recipe_or_score_authority(tmp_path,monkeypatch):
    registry,receipt,custody=_stores(tmp_path); launched=[]; watched=[]
    # Synthetic callback, not a real worker. The watcher is a synthetic spy to
    # avoid creating an OS child or treating the current test PID as a job.
    monkeypatch.setattr(studio.RunSupervisor,"watch",lambda self,folder,proc: watched.append((folder,proc)))
    monkeypatch.setattr(studio._dashboard,"_snapshot",_fail)
    def launch(folder,claim,generation):
        assert type(claim) is ClaimedAssessmentHost
        assert registry.public_status(claim.handle)["status"]=="claimed"
        assert claim.authority.receipt==receipt and claim.custody==custody
        assert claim.authority.draft_id==claim.authority.project_id==folder.name
        assert sha256((folder/"input.csv").read_bytes())==claim.authority.development_sha256
        studio_lifecycle.register(folder,os.getpid(),generation)
        # An unverified runner cannot turn files or flags into an official
        # score, deployment, or public private capability projection.
        studio._save(folder/"state.json",{"status":"completed","messages":[{"role":"assistant","text":receipt.source.locator}],
            "tokens":123,"total_tokens":123,"official_evaluation_authorized":True,"assessment_verified":True,
            "evaluation_attempt":"score_recorded","private_claim":claim.handle,"private_receipt":receipt.receipt_sha256})
        report=folder/"run/08_report";report.mkdir(parents=True);(report/"customer_report.html").write_text("unverified")
        (report/"input_template.csv").write_text("x\n")
        studio._save(folder/"run/pipeline_summary.json",{"status":"completed","holdout":{"status":"OFFICIAL_HOLDOUT_SCORED"}})
        process=SimpleNamespace(pid=os.getpid(),wait=lambda:None)
        launched.append((folder,claim,generation));return process
    with _start_client(tmp_path,monkeypatch,registry=registry,launcher=launch) as client:
        ident,draft,staged=_draft(client,tmp_path);handle=_register(registry,receipt,custody,ident,staged)
        response=client.post("/api/projects",json={**_body(ident,handle),"name":"display-only name","message":"  "+_GOAL+"  "})
        assert response.status_code==200,response.text
        result=response.json();folder,claim,gen=launched[0];assert len(watched)==1
        assert not draft.exists() and registry.public_status(handle)["status"]=="claimed"
        assert result["status"]=="failed" and result["worker_status"]=="completed" and result["assessment_mode"] is True
        assert result["assessment_status"]=="worker_ended_unverified"
        assert result["execution_kind"]=="trusted_declarative_assessment" and result["assessment_verified"] is False
        assert result["official_evaluation_authorized"] is False and result["evaluation_attempt"] is None
        assert result["provider_verified"] is result["usage_available"] is False
        assert result["usage_missing"] and result["total_tokens"] is result["provider_cost"] is result["cost"] is None
        assert result["max_calls"]==24 and result["max_seconds"]==1800 and result["effort"]=="ultra"
        assert all(result[k] is False for k in ("report","can_predict","can_resume","can_review_prediction","can_forecast"))
        assert result["experiments"]==[] and result["progress"]["stages"]=={}
        assert client.get("/api/projects").json()[0]["status"]=="failed"
        path="/api/projects/"+ident
        stored=(folder/"meta.json").read_text();public=[response.text,client.get(path).text,client.get(path+"/events").text,client.get("/api/projects").text]
        for secret in (claim.handle,claim.claim_id,claim.authority_sha256,receipt.source.locator,receipt.source.family,
                       receipt.receipt_sha256,receipt.normalized_sha256,receipt.custody_artifact_sha256,
                       registry.store_id,custody.ledger.store_id,str(registry.path),str(custody.ledger.path)):
            assert secret not in stored and all(secret not in item for item in public)
        assert client.post(path+"/retry").status_code==409 and client.post(path+"/resume").status_code==409
        assert client.post(path+"/predict",files={"file":("x.csv",b"x\n4\n","text/csv")}).status_code==409
        assert client.get(path+"/files/report").status_code==404 and client.post(path+"/review-prediction").status_code==409
        assert client.post(path+"/reply",json={"turn":1,"text":"x"}).status_code==409
        assert studio._finish_interrupted_report(folder) is False
        assert client.post("/api/projects",json=_body(ident,handle)).status_code in (404,409)
        assert len(launched)==1 and len(watched)==1


@pytest.mark.parametrize("failure",["callback-error","unregistered-process"])
def test_consumed_handle_when_launcher_fails_no_private_error_or_fallback(tmp_path,monkeypatch,failure):
    registry,receipt,custody=_stores(tmp_path); calls=[]
    def launch(folder,claim,generation):
        calls.append(claim.handle)
        if failure=="callback-error": raise RuntimeError("private key and source path: "+receipt.source.locator)
        return SimpleNamespace(pid=os.getpid(),wait=lambda:None)
    with _start_client(tmp_path,monkeypatch,registry=registry,launcher=launch) as client:
        ident,draft,staged=_draft(client,tmp_path);handle=_register(registry,receipt,custody,ident,staged)
        response=client.post("/api/projects",json=_body(ident,handle));assert response.status_code==200
        state=response.json();assert state["status"]=="failed" and state["assessment_status"]=="launch_or_worker_failed"
        assert not state["can_predict"] and not state["can_resume"] and state["evaluation_attempt"] is None
        assert receipt.source.locator not in response.text and "private key" not in response.text
        assert registry.public_status(handle)["status"]=="claimed"
        path="/api/projects/"+ident
        assert client.post(path+"/retry").status_code==409 and client.post(path+"/resume").status_code==409
        assert len(calls)==1
