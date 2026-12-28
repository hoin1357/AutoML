"""Invented source envelopes only; no file/network or real-held access."""
from hashlib import sha256
import secrets

import pytest
pytest.importorskip("cryptography")
from harness.model_lab.declarative_source_vault import seal_source, open_normalized_source


def test_source_envelope_authenticates_receipt_and_releases_only_normalized_bytes():
    raw=b"secret invented raw records"
    normalized=b"feature,target\n1,0\n2,1\n"
    key=secrets.token_bytes(32)
    s=seal_source(raw_bytes=raw,normalized_bytes=normalized,key=key,source_binding_sha256="a"*64,intake_attempt_id="b"*32)
    assert raw not in s.artifact and normalized not in s.artifact and key not in s.artifact
    params=dict(artifact=s.artifact,key=key,expected_artifact_sha256=s.custody_artifact_sha256,
            source_binding_sha256=s.source_binding_sha256,intake_attempt_id=s.intake_attempt_id,
            expected_raw_sha256=s.raw_sha256,expected_normalized_sha256=s.normalized_sha256)
    assert open_normalized_source(**params)==normalized
    for changes in ({"key":secrets.token_bytes(32)}, {"source_binding_sha256":"c"*64},
                    {"intake_attempt_id":"c"*32}, {"expected_raw_sha256":"d"*64},
                    {"expected_normalized_sha256":"d"*64}):
        with pytest.raises(ValueError): open_normalized_source(**(params|changes))
    broken=s.artifact[:-1]+bytes([s.artifact[-1]^1])
    # Even a changed externally pinned artifact digest cannot forge the AEAD tag.
    with pytest.raises(ValueError): open_normalized_source(**(params|{"artifact":broken,"expected_artifact_sha256":sha256(broken).hexdigest()}))


def test_identical_source_encryptions_have_distinct_nonce_and_artifact_identity():
    kwargs=dict(raw_bytes=b"raw",normalized_bytes=b"normalized",key=secrets.token_bytes(32),source_binding_sha256="a"*64,intake_attempt_id="b"*32)
    a,b=seal_source(**kwargs),seal_source(**kwargs)
    assert a.raw_sha256==b.raw_sha256 and a.normalized_sha256==b.normalized_sha256
    assert a.custody_artifact_sha256!=b.custody_artifact_sha256
    with pytest.raises(ValueError): seal_source(**(kwargs|{"key":b"short"}))


def test_committed_source_intake_sealed_artifact_identity_fixture(tmp_path):
    from dataclasses import replace
    from harness.model_lab.declarative_source_vault import open_committed_source
    from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
    location="https://example.invalid/fixture.csv"
    source=ApprovedSource("fixture-source","fixture-edition",(),location,"a"*64,"b"*64)
    ledger=SourceIntakeLedger.initialize(tmp_path/"intake.db")
    attempt=ledger.reserve(source)
    key=secrets.token_bytes(32)
    sealed=seal_source(raw_bytes=b"invented|raw",normalized_bytes=b"x,y\n1,2\n",key=key,
                       source_binding_sha256=source.binding_sha256,intake_attempt_id=attempt)
    path=tmp_path/"sealed.bin";path.write_bytes(sealed.artifact)
    assert sha256(path.read_bytes()).hexdigest()==sealed.custody_artifact_sha256
    receipt=ledger.commit(source,attempt,retrieved_locator=location,raw_sha256=sealed.raw_sha256,
        normalized_sha256=sealed.normalized_sha256,custody_artifact_sha256=sealed.custody_artifact_sha256)
    # This tests the intake/crypto boundary only; a real judge must separately reserve before calling.
    assert open_committed_source(artifact=path.read_bytes(),key=key,intake_ledger=ledger,intake_receipt=receipt)==b"x,y\n1,2\n"
    with pytest.raises(ValueError): open_committed_source(artifact=sealed.artifact,key=key,intake_ledger=ledger,
        intake_receipt=replace(receipt,normalized_sha256="c"*64))
    with pytest.raises(ValueError): ledger.reserve(source)
