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


def test_registered_csv_preamble_header_has_exact_documented_leading_column():
    plan = intake.NormalizationPlan("csv_preamble_header", ("label", "f1", "f2"), expected_rows=2,
        preamble_comment_prefix=";;;", preamble_max_lines=3, header_missing_leading=1)
    raw = b';;; invented release\r\n;;; invented schema\r\n\r\nf1,f2\r\n\r\nA,1,2\r\nB,"3,4",5\r\n'
    assert intake._normalize(raw,plan) == b'label,f1,f2\nA,1,2\nB,"3,4",5\n'


def test_preamble_can_register_full_header_without_inventing_or_removing_columns():
    plan = intake.NormalizationPlan("csv_preamble_header", ("label", "f1"), expected_rows=2,
        preamble_comment_prefix="#", preamble_max_lines=1, header_missing_leading=0)
    assert intake._normalize(b"# invented\nlabel,f1\nA,1\nB,2\n",plan) == b"label,f1\nA,1\nB,2\n"


@pytest.mark.parametrize("changes", [
    {"preamble_comment_prefix":None}, {"preamble_comment_prefix":""}, {"preamble_comment_prefix":"\n#"},
    {"preamble_max_lines":None}, {"preamble_max_lines":33}, {"preamble_max_lines":True},
    {"header_missing_leading":None}, {"header_missing_leading":2}, {"header_missing_leading":True},
    {"columns":("label",)}, {"expected_rows":None},
])
def test_preamble_requires_explicit_bounded_contract(changes):
    args=dict(format="csv_preamble_header",columns=("label","f1"),expected_rows=2,
        preamble_comment_prefix=";;;",preamble_max_lines=3,header_missing_leading=1)
    with pytest.raises(ValueError,match="Preamble normalization"):
        intake.NormalizationPlan(**(args|changes))


@pytest.mark.parametrize("raw", [
    b"unregistered note\nf1,f2\nA,1,2\nB,3,4\n",
    b";;;one\n;;;two\n\n\nf1,f2\nA,1,2\nB,3,4\n",
    b";;;" + b"x"*4096 + b"\nf1,f2\nA,1,2\nB,3,4\n",
    b";;;note\nlabel,f1,f2\nA,1,2\nB,3,4\n",
    b";;;note\nf2,f1\nA,1,2\nB,3,4\n",
    b";;;note\nf1\nA,1,2\nB,3,4\n",
    b";;;note\nf1,f2\nA,1\nB,3,4\n",
    b";;;note\nf1,f2\nA,1,2\n;;;hidden,3,4\n",
    b";;;note\nf1,f2\nA,1,2\n",
    b";;;note\nf1,f2\nA,1,2\nB,3,4\nC,5,6\n",
    b";;;only note\n",
])
def test_preamble_rejects_unregistered_skip_header_and_rows(raw):
    plan=intake.NormalizationPlan("csv_preamble_header",("label","f1","f2"),expected_rows=2,
        preamble_comment_prefix=";;;",preamble_max_lines=3,header_missing_leading=1)
    with pytest.raises(ValueError):
        intake._normalize(raw,plan)


def test_original_normalization_digests_and_validation_do_not_change():
    from harness.contracts.common import canonical_sha256
    for format in ("csv_header","csv_headerless","whitespace_headerless"):
        plan=intake.NormalizationPlan(format,("x","y"),expected_rows=2)
        assert plan.digest == canonical_sha256({"schema_version":"publisher-normalization.v1","format":format,
            "columns":["x","y"],"expected_rows":2,"expected_raw_sha256":None})
        with pytest.raises(ValueError,match="explicit CSV preamble"):
            intake.NormalizationPlan(format,("x","y"),preamble_comment_prefix="#")


def test_preamble_exact_publisher_checksum_remains_enforced():
    from hashlib import sha256
    raw=b";;;note\nf1\nA,1\nB,2\n"
    plan=intake.NormalizationPlan("csv_preamble_header",("label","f1"),expected_rows=2,
        expected_raw_sha256=sha256(raw).hexdigest(),preamble_comment_prefix=";;;",preamble_max_lines=1,
        header_missing_leading=1)
    assert intake._normalize(raw,plan)==b"label,f1\nA,1\nB,2\n"
    with pytest.raises(ValueError,match="checksum differs"):
        intake._normalize(raw.replace(b"note",b"changed"),plan)
