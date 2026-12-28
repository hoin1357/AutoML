"""Invented publisher bytes; private fetch monkeypatched, no external body access."""
import secrets
from pathlib import Path
import pytest
pytest.importorskip("cryptography")
from harness.model_lab import declarative_source_intake as intake
from harness.model_lab.declarative_source_vault import open_committed_source
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger


def setup(tmp_path):
    normal=intake.NormalizationPlan("whitespace_headerless",("x","y"),expected_rows=2)
    source=ApprovedSource("fixture:intake-family","fixture:edition",(),"https://example.invalid/body","a"*64,normal.digest)
    ledger=SourceIntakeLedger.initialize(tmp_path/"intake.db")
    vault=tmp_path/"evaluator";vault.mkdir(mode=0o700)
    key=secrets.token_bytes(32)
    return source,ledger,key,dict(source=source,pinned_source_binding_sha256=source.binding_sha256,
        normalization=normal,intake_ledger=ledger,pinned_store_id=ledger.store_id,approved_publisher_host="example.invalid",
        evaluator_key=key,sealed_destination=vault/"sealed.bin")


def test_acquisition_before_body_and_durable_sealed_only(tmp_path,monkeypatch):
    source,ledger,key,args=setup(tmp_path)
    calls=[]
    def get(location):
        assert ledger.state(source).status=="reserved"
        assert location==source.locator
        calls.append(location)
        return b"1 2\n3 4\n",location
    monkeypatch.setattr(intake,"_fetch_exact",get)
    receipt=intake.acquire_approved_source(**args)
    assert ledger.verify_receipt(receipt)==receipt.receipt_sha256
    artifact=args["sealed_destination"].read_bytes()
    assert b"1 2\n3 4\n" not in artifact and b"x,y\n1,2\n3,4\n" not in artifact
    # Test of the sealed intake boundary only, not an official evaluation.
    assert open_committed_source(artifact=artifact,key=key,intake_ledger=ledger,intake_receipt=receipt)==b"x,y\n1,2\n3,4\n"
    with pytest.raises(ValueError): intake.acquire_approved_source(**args)
    assert len(calls)==1


@pytest.mark.parametrize("wrong",["redirect","malformed","missing_rows"])
def test_invalid_source_consumes_reservation_no_second_fetch(tmp_path,monkeypatch,wrong):
    source,ledger,key,args=setup(tmp_path)
    bodies={"redirect":(b"1 2\n3 4\n","https://example.invalid/other"),
            "malformed":(b"1 2 3\n3 4\n",source.locator),"missing_rows":(b"1 2\n",source.locator)}
    calls=[]
    def get(location):
        assert ledger.state(source).status=="reserved"
        calls.append(location);return bodies[wrong]
    monkeypatch.setattr(intake,"_fetch_exact",get)
    with pytest.raises(ValueError): intake.acquire_approved_source(**args)
    assert ledger.state(source).status=="closed_without_receipt" and not args["sealed_destination"].exists()
    with pytest.raises(ValueError): intake.acquire_approved_source(**args)
    assert len(calls)==1


def test_wrong_host_or_pin_rejected_before_reserve(tmp_path,monkeypatch):
    source,ledger,key,args=setup(tmp_path)
    monkeypatch.setattr(intake,"_fetch_exact",lambda *a:pytest.fail("No body read"))
    for changed in ({"approved_publisher_host":"other.invalid"},{"pinned_store_id":"c"*32}, {"pinned_source_binding_sha256":"c"*64}):
        with pytest.raises(ValueError): intake.acquire_approved_source(**(args|changed))
    assert ledger.state(source).status=="unattempted"


def test_headerless_csv_normalizes_exact_bounded_rows():
    from harness.model_lab.declarative_source_intake import NormalizationPlan, _normalize
    plan = NormalizationPlan("csv_headerless", ("x", "label"), expected_rows=2)
    assert _normalize(b'1,"two,word"\r\n3,other\r\n', plan) == b'x,label\n1,"two,word"\n3,other\n'
    for raw in (b'1,2,3\n4,5\n', b'1,2\n', b'1,2\n3,4\n5,6\n'):
        with pytest.raises(ValueError):
            _normalize(raw, plan)
