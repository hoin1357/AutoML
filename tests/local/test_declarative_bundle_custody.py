"""Invented records, in-memory ZIPs, fake role wires and fresh tmp test ledger only."""
import csv
from dataclasses import asdict, fields, replace
import hashlib
import io
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from harness.model_lab import declarative_bundle_custody as c
from harness.model_lab.declarative_bundle_bridge import bind_bundle_outer_plan
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from test_declarative_bundle_bridge import fixture_docs, first, second


IGNORE = ("docs/info.txt",)
ALIASES = {"fact.csv": ("synthetic:fact",), "ref.csv": ("synthetic:ref",)}
FACT = b"\xef\xbb\xbfobs,batch,measure,result,alt\n" + b"".join(
    f"{i},{i%10:02},{i*0.5},{i*2},0\n".encode() for i in range(100))
REF = b"code,nominal\n" + b"".join(f"{i:02},{i*3}\n".encode() for i in range(10))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source_contract(*, attested=None):
    d, j, o = fixture_docs()
    if attested:
        d.fact.publisher_sha256 = attested
    source = ApprovedSource("synthetic:bundle", "synthetic:edition",
        ("synthetic:fact", "synthetic:ref", "synthetic:alt-archive"), "https://example.invalid/archive.zip",
        d.descriptor_sha256, c.bundle_normalization_sha256(ignored_members=IGNORE))
    args = first(d, j, source=source)
    binding = bind_bundle_outer_plan(**args, outer_wire=second(args, o))
    return dict(source=source,binding=binding,expected_binding_sha256=binding.binding_sha256,
        ignored_members=IGNORE,member_aliases=ALIASES)


@pytest.fixture(scope="module")
def custody():
    return c.prepare_bundle_custody(**source_contract())


def zip_bytes(fact=FACT, ref=REF, note=b"opaque fixture not a CSV"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for n,raw in (("ref.csv",ref),(IGNORE[0],note),("fact.csv",fact)):
            z.writestr(n,raw)
    return buf.getvalue()


def setup(tmp_path, custody):
    return dict(custody=custody,expected_custody_sha256=custody.custody_sha256,
        intake_ledger=(ledger:=SourceIntakeLedger.initialize(tmp_path/"fixture.sqlite")),
        pinned_store_id=ledger.store_id,evaluator_key=b"Z"*32,sealed_path=tmp_path/"sealed.fixture")


def test_private_join_proof_and_exact_static_derivation(custody):
    raw = zip_bytes()
    kwargs=dict(custody=custody,expected_custody_sha256=custody.custody_sha256)
    a,b=(c.materialize_bundle_partitions(raw,**kwargs) for _ in range(2))
    assert a==b
    m, p = a.receipt, a.partitions
    assert m.archive_sha256==sha(raw) and m.derivation==p.derivation
    assert [x.member for x in m.members]==["fact.csv","ref.csv"]
    assert [x.raw_sha256 for x in m.members]==[sha(FACT),sha(REF)]
    assert [x.normalized_sha256 for x in m.members]==[
        sha(FACT[3:].replace(b"\n",b"\r\n")),sha(REF.replace(b"\n",b"\r\n"))]
    assert [x.normalized_lf_sha256 for x in m.members]==[sha(FACT[3:]),sha(REF)]
    assert m.join.fact_rows==100 and m.join.steps[0].matched==100
    assert m.join.output_sha256==m.derivation.full_normalized_sha256
    rows=[list(csv.DictReader(io.StringIO(x.decode(),newline=""))) for x in
          (p.development_csv,p.holdout_csv)]
    assert [len(r) for r in rows]==[80,20]
    assert not ({r["batch"] for r in rows[0]} & {r["batch"] for r in rows[1]})
    assert all(int(r["nominal_ref"])==3*int(r["batch"]) and len(r["batch"])==2 for r in sum(rows,[]))
    assert m.derivation.role_evidence_sha256==custody.binding.role_evidence_sha256
    assert "nominal_ref" not in repr(m) and "raw_archive" not in asdict(m)


def test_missing_alias_wrong_control_and_different_approved_skip_rejected_prebody():
    config=source_contract()
    for changes in (dict(member_aliases={"fact.csv":("synthetic:fact",)}),
                    dict(member_aliases={"fact.csv":("synthetic:fact",),"ref.csv":("synthetic:fact",)}),
                    dict(member_aliases={"fact.csv":("synthetic:fact",),"ref.csv":("synthetic:missing",)}),
                    dict(ignored_members=("docs/other.txt",)),
                    dict(expected_binding_sha256="e"*64)):
        with pytest.raises(c.BundleCustodyRejected): c.prepare_bundle_custody(**(config|changes))


def test_reserved_before_read_dev_only_commit_reopen_and_cross_mode_dedup(tmp_path,custody):
    k = setup(tmp_path, custody)
    ledger=k["intake_ledger"]
    raw=zip_bytes()
    ordinary=lambda family: ApprovedSource("synthetic:"+family,"synthetic:later",(),
        "https://example.invalid/"+family,"a"*64,"b"*64)
    def read():
        with sqlite3.connect(ledger.path) as db:
            assert db.execute("SELECT status FROM intakes").fetchall()==[("reserved",)]
            assert db.execute("SELECT count(*) FROM aliases").fetchone()[0]==len(custody.source._keys())
        with pytest.raises(ValueError): ledger.reserve(ordinary("ref"))
        return raw
    v=c.acquire_synthetic_bundle(**k,read_fixture=read)
    assert [f.name for f in fields(v)]==["development_csv","receipt"]
    assert raw not in k["sealed_path"].read_bytes() and len(v.development_csv.splitlines())==81
    verify=dict(intake_ledger=ledger,pinned_store_id=ledger.store_id,custody=custody,
                expected_custody_sha256=custody.custody_sha256,expected_receipt_sha256=v.receipt.receipt_sha256)
    assert c.verify_committed_bundle_receipt(v.receipt, **verify)==v.receipt.receipt_sha256
    changed=replace(v.receipt,materialization=replace(v.receipt.materialization,archive_sha256="e"*64))
    with pytest.raises(ValueError):
        c.verify_committed_bundle_receipt(changed, **(verify|{"expected_receipt_sha256":changed.receipt_sha256}))
    with pytest.raises(ValueError):
        ledger.state_combined(custody.source,plan_sha256=custody.binding.outer_plan.plan_sha256,
                              role_evidence_sha256=custody.binding.role_evidence_sha256)
    for i, h in enumerate([sha(FACT),sha(REF),v.receipt.materialization.members[1].normalized_sha256]):
        separate=ordinary("another"+str(i)); attempt=ledger.reserve(separate)
        with pytest.raises(ValueError,match="already admitted"):
            ledger.commit(separate,attempt,retrieved_locator=separate.locator,
                raw_sha256=h,normalized_sha256="b"*64,custody_artifact_sha256="d"*64)
        assert ledger.state(separate).status=="closed_without_receipt"
    with pytest.raises(ValueError,match="reservation"):
        c.acquire_synthetic_bundle(**(k|{"sealed_path":tmp_path/"again"}),read_fixture=lambda:pytest.fail("replay"))
    assert not (tmp_path/"again").exists()


@pytest.mark.parametrize("case",["read","failed_join","seal","lost_commit_readback"])
def test_failure_never_returns_data_or_reissues_read(tmp_path,custody,monkeypatch,case):
    k=setup(tmp_path,custody)
    calls=[]
    def body():
        calls.append(1)
        if case=="read": raise ValueError("secret_fixture_text")
        return zip_bytes(ref=REF+b"01,9\n") if case=="failed_join" else zip_bytes()
    def fail(*a,**kw): raise ValueError("secret_fixture_text")
    if case=="seal":monkeypatch.setattr(c,"_store_sealed",fail)
    if case=="lost_commit_readback":
        old=c._commit
        def uncertain(*a,**kw):
            old(*a,**kw)
            fail()
        monkeypatch.setattr(c,"_commit",uncertain)
    with pytest.raises(c.BundleCustodyRejected) as error: c.acquire_synthetic_bundle(**k,read_fixture=body)
    assert "secret_fixture_text" not in str(error.value)
    with sqlite3.connect(k["intake_ledger"].path) as db:
        status,=db.execute("SELECT status FROM intakes").fetchone()
    assert status==("committed" if case=="lost_commit_readback" else "closed_without_receipt")
    with pytest.raises(c.BundleCustodyRejected):
        c.acquire_synthetic_bundle(**(k|{"sealed_path":tmp_path/"attempt-two"}),read_fixture=body)
    assert calls==[1]


@pytest.mark.parametrize(("attested","prior_hash"),[(True,sha(FACT)),(False,sha(FACT)),(False,sha(FACT[3:]))])
def test_previous_legacy_source_member_overlap_blocks_and_does_not_retry(tmp_path,attested,prior_hash):
    custody=c.prepare_bundle_custody(**source_contract(attested=sha(FACT) if attested else None))
    k=setup(tmp_path,custody); ledger=k["intake_ledger"]
    other=ApprovedSource("synthetic:prior","synthetic:e",(),"https://example.invalid/prior","a"*64,"b"*64)
    attempt=ledger.reserve(other)
    ledger.commit(other,attempt,retrieved_locator=other.locator,raw_sha256="8"*64,
                  normalized_sha256=prior_hash,custody_artifact_sha256="a"*64)
    calls=[]
    for i in (1,2):
        with pytest.raises(c.BundleCustodyRejected):
            c.acquire_synthetic_bundle(**(k|{"sealed_path":tmp_path/f"attempt{i}"}),
                                       read_fixture=lambda:(calls.append(1),zip_bytes())[1])
    assert len(calls)==(0 if attested else 1)
    with sqlite3.connect(ledger.path) as db:
        result=db.execute("SELECT status FROM intakes WHERE family=?",(custody.source.family,)).fetchall()
    assert result==([] if attested else [("closed_without_receipt",)])
    if not attested:
        # The previously unknown failed bundle's other observed member is
        # tombstoned too; no unrelated single-source route can claim it.
        another=replace(other,family="synthetic:unrelated",locator="https://example.invalid/unrelated")
        next_attempt=ledger.reserve(another)
        with pytest.raises(ValueError,match="already admitted"):
            ledger.commit(another,next_attempt,retrieved_locator=another.locator,raw_sha256=sha(REF),
                          normalized_sha256="c"*64,custody_artifact_sha256="d"*64)


def test_racing_reservations_only_one_synthetic_fixture_read(tmp_path,custody):
    k=setup(tmp_path,custody)
    calls=[]
    def go(i):
        try:
            c.acquire_synthetic_bundle(**(k|{"sealed_path":tmp_path/f"r{i}"}),
                read_fixture=lambda:(calls.append(i),zip_bytes())[1])
            return True
        except c.BundleCustodyRejected: return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(go,(1,2)))==[False,True]
    assert len(calls)==1

@pytest.mark.parametrize("bad",["store","pin","world_readable","public_ledger","preexisting_path","nonfixture"])
def test_preflight_does_not_consume_or_receive(tmp_path,custody,bad):
    k=setup(tmp_path,custody)
    if bad=="store": k["pinned_store_id"]="1"*32
    elif bad=="pin": k["expected_custody_sha256"]="f"*64
    elif bad=="world_readable":
        dest=tmp_path/"public";dest.mkdir(mode=0o755);dest.chmod(0o755)
        k["sealed_path"]=dest/"output"
    elif bad=="public_ledger": k["intake_ledger"].path.chmod(0o644)
    elif bad=="preexisting_path": k["sealed_path"].write_bytes(b"unrelated fixture")
    else:
        k["custody"]=replace(custody,source=replace(custody.source,locator="https://example.org/fixture.zip"))
        k["expected_custody_sha256"]=k["custody"].custody_sha256
    with pytest.raises(c.BundleCustodyRejected):
        c.acquire_synthetic_bundle(**k,read_fixture=lambda:pytest.fail("preflight read"))
    with sqlite3.connect(k["intake_ledger"].path) as db:
        assert db.execute("SELECT count(*) FROM intakes").fetchone()==(0,)
