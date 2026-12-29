"""Invented publication metadata/bytes only; never fit, score or open a source.

These narrow persistence tests stub the existing verified publication/model
boundary. Synthetic HTTP/native evaluation integration is tested separately.
"""
import json
from types import SimpleNamespace

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.studio_equivalence_publication import EquivalencePublication
from harness.studio_bundle_publication import BundlePublication
from harness.studio_native_loop_publication import NativeLoopPublication

PID = "1"*32
MODEL = b"synthetic receipt marker; not a model"
FINAL = sha256(b"invented final receipt")
CONTRACT = sha256(b"invented bundle prediction contract")
PROJECTED = b"predictor\n9\n"
SCHEMA = "native-loop-prediction.v3"
FLAT = "flat_feature_csv"
FACT = "bundle_fact_csv"
ZIP = "bundle_archive_zip"
OLD_FLAT_FIELDS = {"id","created","columns","predictions","model","final","digest"}
OLD_BUNDLE_FIELDS = OLD_FLAT_FIELDS | {"input_zip","feature_projection","prediction_contract"}
EXTRA_FIELDS = {"schema_version","submitted_input_kind","submitted_input_sha256"}


class FakeArray:
    """Tiny fixed invented output; no learner or predictor is invoked."""
    ndim = 1

    def __len__(self):
        return 1

    def reshape(self, rows, cols):
        assert rows == cols == 1
        return self

    def tolist(self):
        return [[0.125]]


@pytest.fixture
def publication_fixture(tmp_path, monkeypatch):
    from harness.model_lab import (
        declarative_native_loop_frozen as frozen,
        declarative_bundle_actual_materialize as materialize,
        bundle_reference_snapshot as refs,
    )
    root = tmp_path/"private"
    root.mkdir(mode=0o700)
    project = root/PID
    project.mkdir(mode=0o700)
    (project/"evaluator").mkdir(mode=0o700)
    predict_calls, pack_calls, projection_calls = [], [], []

    def invented_predict(model, artifact_sha256, feature_csv, *, bundle):
        assert model == MODEL and artifact_sha256 == sha256(MODEL)
        predict_calls.append((bundle,feature_csv))
        return FakeArray()

    def invented_pack(path, receipt, fact):
        assert path == project/"evaluator"
        pack_calls.append(fact)
        # Deliberately distinguish the submitted bytes from the reassembled
        # archive, and never open any real reference data.
        return b"invented derived archive:"+fact

    def invented_projection(archive, **kwargs):
        projection_calls.append(archive)
        return PROJECTED

    monkeypatch.setattr(frozen, "predict_actual_frozen", invented_predict)
    monkeypatch.setattr(refs, "pack_new_fact", invented_pack)
    monkeypatch.setattr(materialize, "predict_bundle_features", invented_projection)

    def fake_pub(bundle):
        v=dict(
            bundle=bundle,
            final=SimpleNamespace(artifact_sha256=sha256(MODEL),transport_kind="invented_test_transport"),
            confirmation=SimpleNamespace(), receipt_sha256=FINAL, model_bytes=MODEL,
            manifest={"task":"regression","feature_cols":["predictor"]},
            binding=SimpleNamespace(binding_sha256=sha256(b"invented binding")),
            prediction_contract=object(),source_receipt=SimpleNamespace(prediction_contract_sha256=CONTRACT),
        )
        p=object.__new__(NativeLoopPublication)
        p.runtime=SimpleNamespace(private_root=root)
        p.read=lambda pid: v if pid==PID else (_ for _ in ()).throw(ValueError())
        return p,v

    return fake_pub,project,predict_calls,pack_calls,projection_calls


def saved(path, response):
    f = path/"published-predictions"/(response["id"]+".json")
    return f, json.loads(f.read_bytes())


def rewrite(path, doc):
    body={k:v for k,v in doc.items() if k!="digest"}
    path.write_bytes(json_bytes(body|{"digest":canonical_sha256(body)}))


def test_flat_exact_submitted_bytes_differ_even_if_output_same(publication_fixture):
    new,project,calls,pack,projection=publication_fixture
    p,v=new(False)
    inputs=(b"predictor\n7\n", b"predictor\r\n7\r\n")
    responses=[p.predict(PID,raw) for raw in inputs]
    records=[saved(project,r)[1] for r in responses]
    assert set(records[0])==set(records[1])==OLD_FLAT_FIELDS|EXTRA_FIELDS
    assert records[0]["predictions"]==records[1]["predictions"]
    assert records[0]["submitted_input_sha256"] != records[1]["submitted_input_sha256"]
    for raw,r,doc in zip(inputs,responses,records,strict=True):
        assert doc["schema_version"]==SCHEMA and doc["submitted_input_kind"]==FLAT
        assert doc["submitted_input_sha256"]==sha256(raw)
        assert p.verify_prediction_input(PID,r["id"],expected_input_sha256=sha256(raw),
                                         expected_kind=FLAT)==doc["digest"]
        assert r["synthetic"] is True and r["official_evaluation"] is False
    assert calls==[(False,x) for x in inputs] and not pack and not projection

    # Synthetic reload of publication metadata only, not a real process
    # restart claim. Verification reads the same records without predicting.
    reopened,_=new(False)
    for raw,r,doc in zip(inputs,responses,records,strict=True):
        assert reopened.verify_prediction_input(PID,r["id"],expected_input_sha256=sha256(raw),
                                                expected_kind=FLAT)==doc["digest"]
    assert len(calls)==2


def test_bundle_fact_preserves_original_fact_separately_and_zip_is_exact(publication_fixture):
    new,project,calls,pack,projection=publication_fixture
    p,v=new(True)
    fact=b"key,value\r\nnew,3\r\n"
    r=p.predict_new_fact(PID,fact)
    _,doc=saved(project,r)
    archive=b"invented derived archive:"+fact
    assert set(doc)==OLD_BUNDLE_FIELDS|EXTRA_FIELDS and doc["schema_version"]==SCHEMA
    assert doc["submitted_input_kind"]==FACT and doc["submitted_input_sha256"]==sha256(fact)
    assert doc["input_zip"]==sha256(archive) and doc["feature_projection"]==sha256(PROJECTED)
    assert doc["submitted_input_sha256"] not in (doc["input_zip"],doc["feature_projection"])
    assert doc["prediction_contract"]==CONTRACT
    assert p.verify_prediction_input(PID,r["id"],expected_input_sha256=sha256(fact),
                                     expected_kind=FACT)==doc["digest"]

    raw_zip=b"invented original uploaded ZIP"
    z=p.predict_bundle(PID,raw_zip)
    _,zip_doc=saved(project,z)
    assert zip_doc["submitted_input_kind"]==ZIP
    assert zip_doc["submitted_input_sha256"]==zip_doc["input_zip"]==sha256(raw_zip)
    assert zip_doc["feature_projection"]==sha256(PROJECTED)
    assert pack==[fact] and projection==[archive,raw_zip] and calls==[(True,PROJECTED)]*2
    reopened,_=new(True)
    assert reopened.verify_prediction_input(PID,r["id"],expected_input_sha256=sha256(fact),
                                            expected_kind=FACT)==doc["digest"]
    assert reopened.verify_prediction_input(PID,z["id"],expected_input_sha256=sha256(raw_zip),
                                            expected_kind=ZIP)==zip_doc["digest"]
    assert len(calls)==2 and len(pack)==1 and len(projection)==2


@pytest.mark.parametrize("bundle", [False,True])
def test_legacy_record_visible_but_not_original_input_proof(publication_fixture,bundle):
    new,project,calls,_,_=publication_fixture
    p,v=new(bundle)
    raw=b"invented targetless input"
    result=p.predict_new_fact(PID,raw) if bundle else p.predict(PID,raw)
    path,doc=saved(project,result)
    kind=FACT if bundle else FLAT
    legacy={k:v for k,v in doc.items() if k not in EXTRA_FIELDS}
    rewrite(path,legacy)
    snap=p._snapshot(PID,v)
    # Old separately-typed standalone validators remain exactly compatible
    # with this legacy record; the native adapter still displays it.
    base=object.__new__(BundlePublication if bundle else EquivalencePublication)
    assert base._record(path,v)["id"]==result["id"]
    assert snap._history(PID,v)==[dict(id=result["id"],created=doc["created"])]
    assert p.report(PID,result["id"])[0]==b"prediction\n0.125\n"
    with pytest.raises(ValueError,match="submitted"):
        p.verify_prediction_input(PID,result["id"],expected_input_sha256=sha256(raw),expected_kind=kind)
    assert not EXTRA_FIELDS.intersection(json.loads(path.read_bytes())) and len(calls)==1


@pytest.mark.parametrize("bundle", [False,True])
def test_rehashed_tampered_input_fails_independent_expected_pin(publication_fixture,bundle):
    new,project,calls,_,_=publication_fixture
    p,v=new(bundle)
    raw=b"original bytes"
    r=p.predict_new_fact(PID,raw) if bundle else p.predict(PID,raw)
    path,doc=saved(project,r)
    kind=FACT if bundle else FLAT
    tampered=doc|{"submitted_input_sha256":sha256(b"different bytes")}
    rewrite(path,tampered)
    assert p._snapshot(PID,v)._record(path,v)["submitted_input_sha256"]==tampered["submitted_input_sha256"]
    with pytest.raises(ValueError,match="submitted"):
        p.verify_prediction_input(PID,r["id"],expected_input_sha256=sha256(raw),expected_kind=kind)
    assert len(calls)==1


@pytest.mark.parametrize("fault", ["wrong-kind","wrong-version","wrong-hash","extra-payload",
                                  "missing-kind","zip-mismatch","fact-zip-substitution"])
def test_strict_new_record_fields_and_no_arbitrary_payload(publication_fixture,fault):
    new,project,_,_,_=publication_fixture
    bundle=fault in ("zip-mismatch","fact-zip-substitution")
    p,v=new(bundle)
    if fault=="zip-mismatch":
        r=p.predict_bundle(PID,b"invented ZIP")
    elif fault=="fact-zip-substitution":
        r=p.predict_new_fact(PID,b"invented fact")
    else:
        r=p.predict(PID,b"invented flat")
    path,doc=saved(project,r)
    if fault=="wrong-kind": doc["submitted_input_kind"]=FACT
    elif fault=="wrong-version": doc["schema_version"]="native-loop-prediction.v2"
    elif fault=="wrong-hash": doc["submitted_input_sha256"]="0"*63
    elif fault=="extra-payload": doc["submitted_input_bytes"]="forbidden"
    elif fault=="missing-kind": doc.pop("submitted_input_kind")
    elif fault=="zip-mismatch": doc["submitted_input_sha256"]=sha256(b"wrong archive")
    elif fault=="fact-zip-substitution": doc["submitted_input_sha256"]=doc["input_zip"]
    rewrite(path,doc)
    snap=p._snapshot(PID,v)
    with pytest.raises(ValueError):snap._record(path,v)
    assert snap._history(PID,v)==[]


@pytest.mark.parametrize("bundle", [False,True])
def test_standalone_legacy_publication_does_not_accept_native_extensions(publication_fixture,bundle):
    new,project,_,_,_=publication_fixture
    p,v=new(bundle)
    r=p.predict_bundle(PID,b"ZIP") if bundle else p.predict(PID,b"CSV")
    path,doc=saved(project,r)
    base=object.__new__(BundlePublication if bundle else EquivalencePublication)
    with pytest.raises(ValueError):base._record(path,v)
    assert p._snapshot(PID,v)._record(path,v)==doc


def test_invalid_bounded_inputs_do_not_invoke_prediction_or_write(publication_fixture):
    new,project,calls,_,_=publication_fixture
    p,v=new(False)
    for raw in (b"", bytearray(b"input"), "not bytes"):
        with pytest.raises(ValueError):p.predict(PID,raw)
    with pytest.raises(ValueError):
        p._save_prediction(PID,v,b"feature",submitted_input=b"different",submitted_kind=FLAT)
    assert not calls and not (project/"published-predictions").exists()
