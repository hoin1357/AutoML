"""Combined metadata card route and durable pre-admission reservation regressions."""
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
import json

import pytest
from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.assessment_host import AssessmentHostRegistry
from harness.combined_admission_runtime import CombinedAdmissionRuntime
from harness.source_intake_reservation import SourceIntakeLedger
from harness.evaluator_reservation import CustodyLedger
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from test_studio_combined_fixture_e2e import _invented_card

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "http://127.0.0.1:41891"


def _host(tmp_path):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    root = private / "admissions"
    root.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(private/"intake.sqlite")
    conf = CustodyLedger.initialize(private/"conf.sqlite")
    final = CustodyLedger.initialize(private/"final.sqlite")
    registry = AssessmentHostRegistry.initialize(private/"host.sqlite", intake_ledger=intake,
        confirmation_ledger=conf, final_ledger=final)
    card, _ = _invented_card()
    return root, registry, card


def _client(tmp_path, registry=None, runtime=None):
    return TestClient(studio.create_app(tmp_path/"projects",ORIGIN,"launch",root=ROOT,
        assessment_registry=registry,combined_admission=runtime),base_url=ORIGIN,headers={"X-Studio":"1"})


def _unlock(client):
    assert client.post("/api/session",headers={"X-Launch":"launch"}).is_success


def _begin(client, source):
    route=f"/api/combined-sources/{source['handle']}/start"
    body={"name":"invented fixture","message":source["message"],"research_mode":source["research_mode"],"consent":True}
    response=client.post(route,json=body)
    assert response.is_success,response.text
    return response.json()["id"],route,body


def _defer(root, ident, client):
    mailbox=root/ident/"planning-mailbox"
    until=monotonic()+10
    seen=set()
    while monotonic()<until:
        for path in mailbox.glob("*/request.json"):
            if path in seen:continue
            seen.add(path)
            doc=json.loads(path.read_bytes())
            assert doc["schema_name"]=="CombinedSourceAdmissionProposal"
            reply={"request_id":doc["request_id"],"request_sha256":doc["request_sha256"],
                "raw_response":json.dumps({"action":"defer","plan":None,"reason":"Invented documentary information is insufficient."})}
            write_atomic_bytes(path.parent/"response.json",json_bytes(reply))
        status=client.get(f"/api/combined-admissions/{ident}").json()
        if status["status"] in ("failed","deferred","started","cancelled"):return status,seen
        sleep(.02)
    pytest.fail("Metadata-only fixture did not reach a bounded outcome.")


def test_feature_disabled_no_source_or_setup_needed_for_ordinary_upload(tmp_path):
    with _client(tmp_path) as client:
        _unlock(client)
        assert client.get("/api/combined-sources").json()=={"enabled":False,"sources":[]}
        assert client.post("/api/combined-sources/"+"a"*64+"/start",json={
            "name":"invented","message":"invented goal","research_mode":"guided","consent":True}).status_code==409
        upload=client.post("/api/upload",files={"file":("ordinary.csv",b"x,y\n1,2\n3,4\n","text/csv")})
        assert upload.is_success and upload.json()["rows"]==2


def test_approved_scope_only_and_durable_deferred_no_replay(tmp_path):
    root,registry,card=_host(tmp_path)
    runtime=CombinedAdmissionRuntime(root,registry,sources=(card,),initialize=True,root=ROOT)
    with _client(tmp_path,registry,runtime) as client:
        assert client.get("/api/combined-sources").status_code==401
        _unlock(client)
        public,=client.get("/api/combined-sources").json()["sources"]
        assert public["available"] and public["fixture_only"]
        assert card.source.locator not in json.dumps(public)
        route=f"/api/combined-sources/{public['handle']}/start"
        valid={"name":"invented","message":public["message"],"research_mode":public["research_mode"],"consent":True}
        for bad in ({**valid,"message":"A different goal"},{**valid,"consent":False},
                    {**valid,"source_url":card.source.locator},{**valid,"model":"different"},
                    {**valid,"fixture":card.fixture_bytes.decode()}):
            assert client.post(route,json=bad).status_code in (409,422)
        assert client.get("/api/combined-sources").json()["sources"][0]["available"]
        assert not list(root.glob("*/planning-mailbox"))
        ident, route, valid = _begin(client,public)
        assert client.post(route,json=valid).status_code==409
        result, paths = _defer(root,ident,client)
        assert result["status"]=="deferred" and len(paths)==1
        assert result["calls_consumed"]==1 and result["provider_verified"] is False
        assert result["project_id"] is None and not (root/ident/"evaluator").exists()
        assert not (tmp_path/"projects"/ident).exists()
        assert client.post(route,json=valid).status_code==409
    reopened=CombinedAdmissionRuntime(root,registry,sources=(card,),root=ROOT)
    with _client(tmp_path,registry,reopened) as client:
        _unlock(client)
        public,=client.get("/api/combined-sources").json()["sources"]
        assert public["available"] is False
        route=f"/api/combined-sources/{public['handle']}/start"
        assert client.post(route,json=valid).status_code==409
        assert client.get(f"/api/combined-admissions/{ident}").json()["status"]=="deferred"
    # The pre-body admission ledger is pinned independently of the runtime
    # directory. A missing identity cannot be recreated, even using new root.
    (root/"combined_admissions.sqlite").unlink()  # invented fixture failure simulation only
    with pytest.raises((ValueError,OSError)):
        CombinedAdmissionRuntime(root,registry,sources=(card,),root=ROOT)
    with pytest.raises((ValueError,OSError)):
        CombinedAdmissionRuntime(root,registry,sources=(card,),initialize=True,root=ROOT)
    new_root=root.parent/"new-empty"
    new_root.mkdir(mode=0o700)
    with pytest.raises((ValueError,OSError)):
        CombinedAdmissionRuntime(new_root,registry,sources=(card,),initialize=True,root=ROOT)


def test_no_implicit_initialization_or_live_cards(tmp_path):
    root, registry, card = _host(tmp_path)
    with pytest.raises((ValueError,OSError)):
        CombinedAdmissionRuntime(root,registry,sources=(card,))
    source=replace(card.source,family="invented:actual-mode",edition="invented:edition",aliases=("invented:alias",))
    planning=replace(card.planning,source_binding_sha256=source.binding_sha256)
    real=replace(card,source=source,planning=planning,fixture_bytes=None)
    runtime=CombinedAdmissionRuntime(root,registry,sources=(real,),initialize=True)
    with _client(tmp_path,registry,runtime) as client:
        _unlock(client)
        assert client.get("/api/combined-sources").json()=={"enabled":True,"sources":[]}
        assert not list(root.glob("*/planning-mailbox"))


def test_original_deadline_is_not_reset_by_downstream_transport(tmp_path):
    deadline=monotonic()+.4
    relay=DotAssessmentResearchTransport(tmp_path/"later-stage-mailbox",model="gpt-6.2-astra",
        reasoning_effort="ultra",assessment_authority_sha256="c"*64,max_calls=10,max_seconds=80,
        max_response_bytes=8192,deadline_monotonic=deadline)
    assert 0 < relay.remaining_seconds <= .4
    sleep(.45)
    assert relay.remaining_calls==0 and relay.remaining_seconds==0
