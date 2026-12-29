"""Source-only tests of the dedicated native Studio construction port.

All data, role responses and independent CAS/receipts are invented fixtures.
TestClient here is not serving-process or restart attestation.
"""
from dataclasses import asdict,replace
import json
import pickle
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from harness._artifact_io import sha256
from harness.model_lab.app_evaluator_process import _registry_config
from harness.recovery_host_runtime import build_recovery_studio_host,current_serving_snapshot
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from test_studio_combined_fixture_e2e import ORIGIN
import test_studio_recovery_checkpoint_e2e as fixture
import test_studio_equivalence_native_e2e as single
import test_studio_bundle_native_e2e as multi


def _setup(tmp_path,bundle=False,*,live=False):
    rt,reg,card,app,cfg,fake=fixture._recovery_host(tmp_path,bundle,timeout=35,live=live)
    storage=tmp_path/"dedicated-projects";storage.mkdir(mode=0o700)
    token=secrets.token_urlsafe(32)
    kwargs=dict(registry_config=_registry_config(reg),recovery=cfg,private_root=rt.private_root,storage=storage,
                sources=(card,),mode="original",origin=ORIGIN,token=token)
    return reg,card,cfg,fake,kwargs


def _client(host,token):
    c=TestClient(host.app,base_url=ORIGIN,headers={"X-Studio":"1"})
    assert c.post("/api/session",headers={"X-Launch":token}).is_success
    return c


def _start(c):
    entry,=c.get("/api/native-loop-sources").json()["sources"]
    assert entry["available"] is True and entry["fixture_only"] is True
    route="/api/native-loop-sources/"+entry["handle"]+"/start"
    body={k:entry[k] for k in ("name","message","research_mode")}|{"consent":True}
    r=c.post(route,json=body)
    assert r.is_success,r.text
    return r.json()["id"],route,body


def test_factory_opens_only_pinned_original_existing_stores_and_native_surface(tmp_path):
    reg,card,cfg,fake,kwargs=_setup(tmp_path)
    config=kwargs["registry_config"]
    wrong=dict(config,registry_id="f"*32)
    for override in ({"registry_config":wrong},{"sources":()},{"token":"short"},
                     {"origin":"http://0.0.0.0:41891"},{"origin":ORIGIN+"/path"},
                     {"mode":"publication_only","sources":(),"project_id":"a"*32},
                     {"private_root":kwargs["storage"]}):
        with pytest.raises(ValueError):build_recovery_studio_host(**(kwargs|override))
    # Dedicated host cannot reattach or launch an ordinary project/draft.
    bogus=kwargs["storage"]/("a"*32)
    bogus.mkdir(mode=0o700)
    with pytest.raises(ValueError):build_recovery_studio_host(**kwargs)
    bogus.rmdir()
    host=build_recovery_studio_host(**kwargs)
    assert type(host.runtime) is NativeLoopAdmissionRuntime and host.publication.runtime is host.runtime
    assert host.runtime.registry.store_id==reg.store_id and fixture._counts(reg)==[0,0,0]
    with pytest.raises(TypeError):pickle.dumps(host)
    with _client(host,kwargs["token"]) as c:
        for path in ("/api/settings","/api/projects","/api/bundle-sources","/api/equivalence-sources"):
            assert c.get(path).status_code==403
        for path in ("/api/models","/api/settings","/api/upload","/api/projects"):
            assert c.post(path,json={}).status_code==403
        assert c.get("/api/native-loop-admissions/"+("f"*32)).status_code==403
        entry,=c.get("/api/native-loop-sources").json()["sources"]
        assert entry["fixture_only"] and entry["available"]
    assert fixture._counts(reg)==[0,0,0]


def test_documentary_live_card_cannot_be_implicitly_enabled(tmp_path):
    reg,card,cfg,fake,kwargs=_setup(tmp_path,live=True)
    assert not card.base.fixture_only
    with pytest.raises(ValueError):build_recovery_studio_host(**kwargs)
    assert fixture._counts(reg)==[0,0,0]


@pytest.mark.parametrize("bundle",[False,True])
def test_factory_original_and_publication_only_readback_same_invented_final(tmp_path,bundle):
    reg,card,cfg,fake,kwargs=_setup(tmp_path,bundle)
    host=build_recovery_studio_host(**kwargs)
    c=_client(host,kwargs["token"])
    with c:
        pid,route,body=_start(c)
        project="/api/projects/"+pid
        # No verified final before real original app flow.
        with pytest.raises(ValueError):current_serving_snapshot(host,project_id=pid,source_binding_sha256=card.base.source.binding_sha256,
            current_version=cfg.initial_version,current_journal=cfg.journal)
        fixture._drive(c,host.runtime,host.runtime.registry,card,pid,cfg,fake,bundle=bundle,terminal="final")
        version,j=fake.version,fake.journal
        args=dict(project_id=pid,source_binding_sha256=card.base.source.binding_sha256,current_version=version,current_journal=j)
        before=current_serving_snapshot(host,**args)
        assert before.mode=="original" and before.synthetic and before.final_receipt_sha256==j.events[-1].evidence_sha256
        assert before.checkpoint_sha256==j.sha256 and before.registry_id==reg.store_id
        assert before.epoch_binding_sha256==cfg.binding.sha256
        with pytest.raises(ValueError):current_serving_snapshot(host,**(args|{"current_version":version+1}))
        with pytest.raises(ValueError):current_serving_snapshot(host,**(args|{"source_binding_sha256":"f"*64}))
        raw=(multi.csv_bytes([multi.HEADER,["z","01",40]]) if bundle else
             (",".join(single.HEADER[:2])+"\n81,4\n82,5\n").encode())
        endpoint=project+("/predict-bundle-fact" if bundle else "/predict")
        predicted=c.post(endpoint,files={"file":("new.csv",raw)})
        assert predicted.is_success,predicted.text
        prediction_id=predicted.json()["id"]
        prediction=c.get(project+"/files/"+prediction_id).content
        report=c.get(project+"/files/markdown").content
        assert c.post(endpoint,files={"file":("retry.csv",raw)}).status_code==403
        assert fixture._counts(reg)==[1,1,1]
    # In-process fresh construction test only, not a genuine process restart.
    recovered_cfg=replace(cfg,initial_version=version,initial_journal_bytes=j.bytes,
                           expected_initial_checkpoint_sha256=j.sha256,reviewed_cards=())
    restart_kwargs=kwargs|dict(recovery=recovered_cfg,mode="publication_only",sources=(),project_id=pid,
                                token=secrets.token_urlsafe(32))
    with pytest.raises(ValueError):build_recovery_studio_host(**(restart_kwargs|{"project_id":"a"*32}))
    # Narrow publication boot must not recreate or clean an empty drafts folder.
    (kwargs["storage"]/".drafts").rmdir()
    restart=build_recovery_studio_host(**restart_kwargs)
    assert not (kwargs["storage"]/".drafts").exists()
    after=current_serving_snapshot(restart,**args)
    assert asdict(after)==(asdict(before)|{"mode":"publication_only"})
    with _client(restart,restart_kwargs["token"]) as c2:
        assert c2.get("/api/health").json()=={"ok":True,"publication_only":True}
        assert c2.get(project+"/files/markdown").content==report
        assert c2.get(project+"/files/"+prediction_id).content==prediction
        assert c2.get(project).json()["predictions"][0]["id"]==prediction_id
        assert c2.post(endpoint,files={"file":("again.csv",raw)}).status_code==403
        assert c2.get("/api/native-loop-sources").status_code==404
        assert c2.post(route,json=body).status_code==403
        assert c2.post(project+"/resume",json={}).status_code==403
        assert c2.post(project+"/delete",json={}).status_code==403
        assert c2.get("/api/projects/"+("f"*32)).status_code==404
    assert fixture._counts(reg)==[1,1,1]
