"""Invented rows, fresh temporary stores and scripted test settlements only."""
from dataclasses import replace
import json
import time

from fastapi.testclient import TestClient
import pytest

from harness._artifact_io import json_bytes, write_atomic_bytes
from harness.model_lab import bundle_intake_diagnostics as diag
from harness.model_lab import declarative_bundle_actual_materialize as mat
from test_declarative_bundle_actual_materialize import binding_for, dataset, zipped, FACT, REF


@pytest.fixture(scope="module")
def binding(tmp_path_factory):
    return binding_for(tmp_path_factory.mktemp("wire")/"mail")


@pytest.mark.parametrize("bad,code",[
    ("envelope","bundle_zip_envelope"),("missing","bundle_declared_members"),
    ("extra","bundle_declared_members"),("header","bundle_csv_header"),
    ("syntax","bundle_csv_syntax"),("encoding","bundle_csv_encoding"),
    ("blank","bundle_join_key"),("missingkey","bundle_join_key"),
    ("duplicate","bundle_join_cardinality"),("partition","bundle_partition"),("observe","bundle_ledger_observe"),
])
def test_classifies_only_failed_check(binding,bad,code):
    members=dataset()
    if bad=="header": members[FACT]=members[FACT].replace(b"unit,area_code",b"oops,area_code",1)
    if bad=="syntax": members[REF]+=b'"unterminated-canary'
    if bad=="encoding": members[REF]+=b'broken,3,\xff\n'
    if bad=="missing": del members[REF]
    if bad=="extra": members["private-marker.csv"]=b"secret"
    if bad=="blank": members[FACT]=members[FACT].replace(b",A000,",b", ,",1)
    if bad=="missingkey": members[FACT]=members[FACT].replace(b",A000,",b",MISSING-CANARY,",1)
    if bad=="duplicate": members[REF]+=b"A000,222,PRIVATE-CANARY\r\n"
    if bad=="partition": members[FACT]=b"unit,area_code,weather,yield_value\n"+b"a,A000,1,7\n"*70
    def observe(_):
        if bad=="observe": raise ValueError("private ledger/path: CANARY")
    with pytest.raises(mat.BundleExactRejected) as err:
        mat.materialize_bundle_exact(b"fake-zip" if bad=="envelope" else zipped(members),binding=binding,
            expected_binding_sha256=binding.binding_sha256,observe=observe)
    assert diag.public_intake_reason(err.value)==code and err.value.args==(code,)
    frame=diag.intake_rejection_frame(err.value)
    assert len(frame)<=32
    with pytest.raises(diag.BundleIntakeRejected) as parent:
        diag.receive_intake_frame(frame)
    assert diag.public_intake_reason(parent.value)==code and diag.intake_reason_message(code)


def test_unknown_raw_or_encoded_details_cannot_be_forwarded():
    class Fake(ValueError):
        code="bundle_ledger_commit"
    for raw in ("private error",Fake("bundle_fetch"),ValueError("bundle_zip_envelope"),None):
        assert diag.public_intake_reason(raw) is None
        assert diag.intake_rejection_frame(raw)==b"native-rejected"
    assert diag.validated_intake_reason("bundle_join_key PRIVATE") is None
    err=diag.BundleIntakeRejected("PRIVATE")
    assert err.args==("bundle_intake_unknown",)
    with pytest.raises(diag.BundleIntakeRejected) as error:
        diag.receive_intake_frame(b"\x00BI:private row 3")
    assert error.value.args==err.args and diag.intake_reason_message("private") is None


@pytest.mark.parametrize("code",["bundle_csv_header","bundle_zip_envelope"])
def test_committed_admission_diagnostic_after_child_exit_and_reopen(tmp_path,code):
    from test_studio_bundle_native_e2e import _host, _start, _answer, ORIGIN, LOOKUP, LOOK, archive, FACT as SITE_FACT
    from test_studio_combined_fixture_e2e import _rows
    app,rt,reg,card=_host(tmp_path)
    raw=(archive([(SITE_FACT,b"x,site,measured,result\nPRIVATE,1,2,3\n"),(LOOKUP,LOOK)])
         if code=="bundle_csv_header" else b"not-an-archive")
    replacement=replace(card,fixture_bytes=raw)
    # Only the fresh test journal and source card, no production ledger.
    rt=type(rt)(rt.private_root,reg,sources=(replacement,))
    with TestClient(app(rt),base_url=ORIGIN,headers={"X-Studio":"1"}) as client:
        ident,route,body=_start(client,replacement)
        url="/api/bundle-admissions/"+ident
        directory=rt.private_root/ident/"mailbox"
        seen=set()
        limit=time.monotonic()+30
        while time.monotonic()<limit:
            for reqfile in directory.glob("*/request.json"):
                if reqfile in seen: continue
                req=json.loads(reqfile.read_bytes())
                assert req["native_phase"] in ("join","outer","inner")
                write_atomic_bytes(reqfile.parent/"response.json",json_bytes(dict(request_id=req["request_id"],
                    request_sha256=req["request_sha256"],raw_response=json.dumps(_answer(req,True)))))
                seen.add(reqfile)
            view=client.get(url).json()
            if view["stage"]=="failed": break
            time.sleep(.04)
        assert view["stage"]=="failed" and view["reason"]==code and view["reason_message"]==diag.intake_reason_message(code)
        assert len(seen)==3 and view["calls_consumed"]==3 and view["project_id"] is None
        assert "PRIVATE" not in json.dumps(view)
        detail=client.get("/api/projects/"+ident).json()
        assert detail["error"]==view["reason_message"] and detail["assessment_reason"]==code
        assert client.post(route,json=body).status_code==409
    reopened=type(rt)(rt.private_root,reg,sources=(replacement,))
    assert reopened.status(ident)==view and not reopened.cards()[0]["available"]
    assert [_rows(reg._intake,"intakes"),_rows(reg._confirmation),_rows(reg._final)]==[1,0,0]
    with reg._intake._transaction(False) as db:
        assert db.execute("SELECT status FROM intakes").fetchall()==[("closed_without_receipt",)]
    # Corrupt/stale diagnostic observations must never leak via public status.
    with reg._transaction(True) as db:
        db.execute("UPDATE bundle15_failures SET reason=? WHERE id=?",("PRIVATE-CANARY",ident))
    hidden=reopened.status(ident)
    assert hidden["reason"] is None and "PRIVATE-CANARY" not in json.dumps(hidden)
    with reg._transaction(True) as db:
        db.execute("DROP TABLE bundle15_failures")
    old=reopened.status(ident)
    assert old["reason"] is None and "reason_message" not in old


@pytest.mark.parametrize("phase",["fetch","reserve"])
def test_source_control_failure_is_bounded_and_never_retried(tmp_path,monkeypatch,phase):
    # Control-flow fault injection, never a publisher request or actual store.
    from types import SimpleNamespace
    from time import monotonic
    from harness.model_lab import app_bundle_actual_process as app, declarative_bundle_actual_registry as registry
    from harness.model_lab import declarative_bundle_actual_custody as custody
    calls=[]
    def reserve(*args):
        calls.append("reserve")
        if phase=="reserve": raise ValueError("private-store-path")
        return "invented-attempt"
    def fail_fetch(*args,**kwargs):
        calls.append("fetch")
        raise OSError("private-host/private-archive")
    monkeypatch.setattr(registry,"reserve_bundle_source",reserve)
    monkeypatch.setattr(custody,"close_bundle",lambda *args:calls.append("close"))
    monkeypatch.setattr(app,"_fetch_exact",fail_fetch)
    monkeypatch.setattr(app,"_preflight_destination",lambda *_:None)
    monkeypatch.setattr(app,"verify_vault_available",lambda *_:None)
    pipe=SimpleNamespace(send_bytes=lambda _:None)
    monkeypatch.setattr(app.common,"_recv",lambda *args:b"fetch")
    with pytest.raises(diag.BundleIntakeRejected) as err:
        app._acquire(pipe,monotonic()+20,app.common._ACTUAL,SimpleNamespace(locator="https://fixture.invalid/f"),
                     None,None,(),None,None,tmp_path)
    assert err.value.args==(("bundle_fetch",) if phase=="fetch" else ("bundle_ledger_reserve",))
    assert calls==(["reserve","fetch","close"] if phase=="fetch" else ["reserve"])
