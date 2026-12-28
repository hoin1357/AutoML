"""Invented source header alias normalization, exact reviewed metadata only."""
from dataclasses import asdict, replace
import csv
import io
import json

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_source_intake as intake
from harness.source_intake_reservation import ApprovedSource


FORMAT="csv_header_aliases"
COLS=("quantity","outcome")
ALTERNATIVES=(("Count (reviewed)","Observed value"),("Count, total","Result"))


def _plan(**updates):
    return intake.NormalizationPlan(**(dict(format=FORMAT,columns=COLS,header_aliases=ALTERNATIVES)|updates))


def _read(raw):
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True))


@pytest.mark.parametrize("raw",[
    b'Count (reviewed),Observed value\r\n001," hello, world "\r\n2,+03.00\r\n',
    b'\xef\xbb\xbf"Count, total",Result\r\n001," hello, world "\r\n2,+03.00\r\n',
])
def test_explicit_ordered_complete_header_match_renames_only_header(raw):
    plan=_plan(expected_rows=2,expected_raw_sha256=sha256(raw))
    normalized=intake.normalize_development_csv(raw,plan)
    assert normalized==b'quantity,outcome\n001," hello, world "\n2,+03.00\n'
    assert _read(normalized)[1:]==_read(raw)[1:]
    assert intake.validate_development_csv_against_source_plan(normalized,plan) is None
    with pytest.raises(ValueError,match="checksum differs"):
        intake.normalize_development_csv(raw+b"\n",plan)
    with pytest.raises(ValueError,match="canonical alias schema"):
        intake.validate_development_csv_against_source_plan(raw,plan)


def test_header_aliases_preserve_quoted_embedded_newlines_as_exact_values():
    raw=b'Count (reviewed),Observed value\n1,"a\rb\nc"\n'
    normalized=intake._normalize(raw,_plan(expected_rows=1))
    assert _read(normalized)==[list(COLS),["1","a\rb\nc"]]
    assert _read(normalized)[1:]==_read(raw)[1:]


@pytest.mark.parametrize("raw",[
    b"Count (reviewed),Result\n1,2\n", # mixing variants is not registration
    b"Observed value,Count (reviewed)\n1,2\n", # no implicit reorder
    b"count (reviewed),Observed value\n1,2\n", # no case guess
    b"Count (reviewed) ,Observed value\n1,2\n", # no trim guess
    b"quantity,outcome\n1,2\n", # no silent canonical fallback
    b"Count (reviewed),Count (reviewed)\n1,2\n", # no collisions
    b"Count (reviewed),Observed value,extra\n1,2,3\n",
    b"Count (reviewed),Observed value\n1,2,3\n",
    b"Count (reviewed),Observed value\n1\n",
    b"Count (reviewed),Observed value\n",
    b"Count (reviewed),Observed value\n1,\xff\n", # no encoding guess
])
def test_unreviewed_headers_formats_and_shapes_are_not_inferred(raw):
    with pytest.raises(ValueError):intake._normalize(raw,_plan())


@pytest.mark.parametrize("aliases",[
    None,(),(("a",),),(("a","a"),),(("a",""),),(("a","\nfoo"),),
    (("a","b"),("a","b")), (("a","b"),("b","c")),
    (("outcome","x"),), # canonical spelling assigned to wrong position
    tuple((f"physical-{i}",f"value-{i}") for i in range(9)),
    (["a","b"],), # dataclass itself needs an immutable declared tuple
])
def test_invalid_reviewed_header_metadata_fails_before_body(aliases):
    with pytest.raises(ValueError):_plan(header_aliases=aliases)


def test_alias_variant_order_and_names_bound_in_digest_and_wire_roundtrip():
    p=_plan(expected_rows=2)
    doc=intake.normalization_plan_document(p)
    assert doc["header_aliases"]==ALTERNATIVES
    assert p.digest==canonical_sha256({"schema_version":"publisher-normalization.v1","format":FORMAT,
        "columns":list(COLS),"expected_rows":2,"expected_raw_sha256":None,"header_aliases":ALTERNATIVES})
    assert intake.normalization_plan_from_document(json.loads(json_bytes(doc)))==p
    assert intake.normalization_plan_from_document(doc)==p
    assert p.digest!=_plan(expected_rows=2,header_aliases=tuple(reversed(ALTERNATIVES))).digest
    assert p.digest!=_plan(expected_rows=2,header_aliases=(ALTERNATIVES[0],)).digest
    with pytest.raises(ValueError):intake.NormalizationPlan("csv_header",COLS,header_aliases=ALTERNATIVES)
    with pytest.raises(ValueError):intake.normalization_plan_from_document(doc|{"header_aliases":"wrong"})
    explicit=_plan(header_aliases=(COLS,*ALTERNATIVES))
    assert intake._normalize(b"quantity,outcome\n1,2\n",explicit)==b"quantity,outcome\n1,2\n"


def test_old_plan_wire_and_metadata_hash_preexisting_document_shape():
    from harness.model_lab.declarative_temporal_source import TemporalSourceMetadata
    from harness.model_lab.app_temporal_evaluator_process import _metadata_from_doc, _normalizer
    for fmt in ("csv_header","csv_headerless","whitespace_headerless","csv_headerless_numeric_trim_ascii","csv_preamble_header"):
        extra=dict(preamble_comment_prefix="#",preamble_max_lines=1,header_missing_leading=0) if fmt=="csv_preamble_header" else {}
        p=intake.NormalizationPlan(fmt,COLS,2,**extra)
        old_doc={"format":fmt,"columns":COLS,"expected_rows":2,"expected_raw_sha256":None,
            "preamble_comment_prefix":None,"preamble_max_lines":None,"header_missing_leading":None}|extra
        assert intake.normalization_plan_document(p)==old_doc
        digest_doc=old_doc if extra else {k:old_doc[k] for k in ("format","columns","expected_rows","expected_raw_sha256")}
        assert p.digest==canonical_sha256({"schema_version":"publisher-normalization.v1",**digest_doc})
        assert _normalizer(json.loads(json_bytes(old_doc)))==p
        src=ApprovedSource("synthetic:aliases-old","synthetic:fixture",(),"https://example.invalid/dev.csv","a"*64,p.digest)
        final=replace(src,locator="https://example.invalid/final.csv")
        meta=TemporalSourceMetadata(src,final,p,p,"a"*64,"b"*64)
        old_meta={"development_source":asdict(src),"final_source":asdict(final),"development_normalization":old_doc,
                  "final_normalization":old_doc,"descriptor_sha256":"a"*64,"plan_sha256":"b"*64}
        assert meta.document()==old_meta
        assert meta.metadata_sha256==canonical_sha256({"schema_version":"temporal-separated-source-metadata.v1",**old_meta})
        assert _metadata_from_doc(json.loads(json_bytes(meta.document())))==meta
    # New plan nested JSON aliases survive the very same private channel.
    p=_plan()
    src=ApprovedSource("synthetic:aliases-new","synthetic:fixture",(),"https://example.invalid/dev.csv","a"*64,p.digest)
    metadata=TemporalSourceMetadata(src,replace(src,locator="https://example.invalid/final.csv"),p,p,"a"*64,"b"*64)
    assert _metadata_from_doc(json.loads(json_bytes(metadata.document())))==metadata


def test_static_app_child_uses_actual_verified_alias_contract(tmp_path):
    from test_app_evaluator_process import provision
    from harness.model_lab.app_evaluator_process import AppEvaluatorProcess
    root,registry,ledger,_,_=provision(tmp_path)
    raw=b'"Count, total",Result\r\n1,3\r\n2,5\r\n'
    normalized=b"quantity,outcome\n1,3\n2,5\n"
    p=_plan(expected_rows=2,expected_raw_sha256=sha256(raw))
    source=ApprovedSource("synthetic:aliases-child","synthetic:fixture",(),"https://example.invalid/source.csv","a"*64,p.digest)
    with AppEvaluatorProcess(root/"case",registry,fixture_only=True) as evaluator:
        receipt=evaluator.acquire(source,p,pinned_source_binding_sha256=source.binding_sha256,
            approved_publisher_host="example.invalid",fixture_bytes=raw)
        assert receipt.raw_sha256==sha256(raw)
        assert receipt.normalized_sha256==sha256(normalized)
        assert receipt.source.normalization_sha256==p.digest
        assert ledger.verify_receipt(receipt)==receipt.receipt_sha256
