"""HTTP publication-only route from real invented-data evaluator receipts."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from harness import studio
from harness._artifact_io import json_bytes, sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.model_lab import (
    declarative_frozen as frozen, declarative_judge as judge,
    declarative_baseline as baseline, declarative_source_vault as vault,
    declarative_sealed_receiver as receiver, referee,
)
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.reporting.declarative_assessment_report import FixtureReportInputs
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from harness.studio_assessment_publication import AssessmentPublication
from test_declarative_sealed_receiver import _relay

pytestmark = pytest.mark.local_contract
ORIGIN = "http://127.0.0.1:41891"
PROJECT = "a" * 32


def _fail(*args, **kwargs):
    pytest.fail("No evaluation, protected source, training, or stock model/retry route")


def _setup(tmp_path, monkeypatch, *, bad_final=False):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    research = tmp_path / "research"
    research.mkdir()
    outputs = private / "predictions"
    outputs.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(private / "intake.sqlite")
    conf = CustodyLedger.initialize(private / "confirmation.sqlite")
    final = CustodyLedger.initialize(private / "final.sqlite")
    stores = dict(intake_ledger=intake, confirmation_ledger=conf, final_ledger=final)
    registry = AssessmentHostRegistry.initialize(private / "host.sqlite", **stores)
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final.store_id)
    train = pd.DataFrame({"x": np.arange(150.), "outcome": 2 * np.arange(150.) + 3})
    held = pd.DataFrame({"x": np.arange(160., 180.), "outcome": 2 * np.arange(160., 180.) + 3})
    if bad_final:
        held["outcome"] = 1.0
    dev, normalized = train.to_csv(index=False).encode(), held.to_csv(index=False).encode()
    raw = held.to_csv(index=False, lineterminator="\r\n").encode()
    source = ApprovedSource("synthetic:publication-family", "synthetic:edition", ("synthetic:alias",),
        "https://publisher.example/test.csv", sha256(b"invented source"), sha256(b"invented normalization"))
    attempt = intake.reserve(source)
    key = bytes(range(32))
    sealed = vault.seal_source(raw_bytes=raw, normalized_bytes=normalized, key=key,
        source_binding_sha256=source.binding_sha256, intake_attempt_id=attempt)
    sealed_path = private / "source.sealed"
    sealed_path.write_bytes(sealed.artifact)
    sealed_path.chmod(0o600)
    receipt = intake.commit(source, attempt, retrieved_locator=source.locator,
        raw_sha256=sealed.raw_sha256, normalized_sha256=sealed.normalized_sha256,
        custody_artifact_sha256=sealed.custody_artifact_sha256)
    custody = CustodyContext(final, source.family, source.edition, source.aliases, (receipt.raw_sha256,))
    scope = studio.assessment_scope_sha256("합성 확인", "guided")
    handle = registry.register(receipt=receipt, custody=custody, draft_id=PROJECT, project_id=PROJECT,
        upload_sha256=sha256(dev), development_sha256=sha256(dev), approved_scope_sha256=scope,
        model="gpt-6.2-astra", effort="ultra", max_calls=24, max_seconds=1800,
        max_response_bytes=100_000, final_capable=True)["handle"]
    with pytest.raises(ValueError):
        registry.claimed_for_publication(PROJECT)
    authority = registry.claim(handle, draft_id=PROJECT, project_id=PROJECT, upload_bytes=dev,
                               approved_scope_sha256=scope)
    doc = dict(task="regression", target_col="outcome", feature_cols=["x"], split_mode="kfold",
               confirmation_fraction=.25, n_splits=3, seed=42, final_fit_scope="development_excluding_confirmation",
               objective_spec={"metric_id":"mae"}, gate={"min_gain":.01},
               holdout_sha256=receipt.normalized_sha256)
    recipe = json_bytes(doc)
    parts = materialize_static_dev_partitions(dev, recipe, expected_development_sha256=sha256(dev),
                                              expected_recipe_sha256=canonical_sha256(doc))
    part = parts.receipt
    experiment = {"estimator_id":"linear_regularized","objective":"mse","feature_cols":["x"],"params":{"alpha":0.0}}
    training_binding = frozen.FrozenTrainingBinding(part["source_sha256"], part["training_sha256"], part["recipe_sha256"],
        referee._engine_digest(), canonical_sha256(experiment), sha256(b"invented app selection"), part["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":experiment}),
        parts.training_csv, recipe, training_binding)
    baseline_decision = sha256(b"invented presearch baseline")
    comparator = baseline.freeze_target_baseline("constant_mean", baseline_decision,
        parts.training_csv, recipe, training_binding)
    manifest = judge.SyntheticJudgeManifest(custody.family, custody.edition, custody.aliases,
        part["confirmation_sha256"], receipt.normalized_sha256, custody.holdout_alias_digests,
        sha256(recipe), sha256(model), training_binding, conf.store_id, final.store_id,
        baseline_rule_id="constant_mean", baseline_sha256=sha256(comparator), baseline_decision_sha256=baseline_decision)
    conf_path, conf_result = private / "confirmation.csv", private / "confirmation.json"
    conf_path.write_bytes(parts.confirmation_csv)
    confirmed = judge.evaluate_synthetic_confirmation(manifest=manifest, approved_manifest_sha256=manifest.digest(),
        custody=custody, confirmation_ledger=conf, recipe_bytes=recipe, model_bytes=model,
        confirmation_path=conf_path, result_path=conf_result, baseline_bytes=comparator)
    assert confirmed["confirmation_passed"]
    proof = sha256(conf_result.read_bytes())
    candidate_id, baseline_id = "decl-"+"a"*24, "decl-"+"b"*24
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmed,
        confirmation_receipt_sha256=proof, authority_sha256=authority.authority_sha256,
        candidate_id=candidate_id, baseline_id=baseline_id)
    response = json.dumps({"action":"evaluate_frozen","candidate_id":candidate_id,"baseline_id":baseline_id,"reason":"Invented test."})
    relay = _relay(research / "mailbox", packet, response)
    binding = receiver.SealedFixtureFinalBinding(manifest.digest(), receipt.receipt_sha256, intake.store_id,
        canonical_sha256(part), proof, authority.authority_sha256, candidate_id, baseline_id, packet.digest(),
        canonical_sha256(decode_assessment_choice(packet,response)), relay.digest(), "gpt-6.2-astra","ultra")
    final_result = private / "final-receipt.json"
    # Persist exact host-owned pins and frozen artifacts before final evaluation;
    # the app's source-body receiver writes the committed result itself.
    for name, payload in (("manifest.json",json_bytes(asdict(manifest))), ("binding.json",json_bytes(asdict(binding))),
                          ("pins.json",json_bytes({"manifest":manifest.digest(),"binding":binding.digest()})),
                          ("recipe.json",recipe),("model.json",model),("baseline.json",comparator)):
        (private / name).write_bytes(payload)

    result = receiver.evaluate_sealed_fixture_final(manifest=manifest, binding=binding,
        approved_final_binding_sha256=binding.digest(), custody=custody, confirmation_ledger=conf,
        intake_ledger=intake, intake_receipt=receipt, sealed_path=sealed_path, evaluator_key=key,
        development_csv=dev, recipe_bytes=recipe, model_bytes=model, baseline_bytes=comparator,
        confirmation_receipt_path=conf_result, prefinal_relay=relay, result_path=final_result)
    assert registry.verify_claim(handle, authority.claim_id, authority.authority_sha256) == authority.authority
    assert registry.claimed_for_publication(PROJECT).authority == authority.authority
    storage = tmp_path / "projects"
    folder = storage / PROJECT
    folder.mkdir(parents=True)
    (folder / "meta.json").write_bytes(json_bytes({"id":PROJECT,"name":"합성 테스트","filename":"invented.csv",
        "message":"합성 확인","created":"today","assessment_mode":True,"profile":{"rows":150,"columns":["x","outcome"]}}))
    # Even a crashed or uncertain worker is separate from its committed
    # evaluator receipt. It cannot run again to reconstruct the report.
    (folder / "state.json").write_bytes(json_bytes({"status":"failed","messages":[],"turn":0,"tokens":0}))
    # Deliberately leave a forged ordinary report in the project; assessment
    # download must never serve it as the verified result.
    forged = folder / "run/08_report"
    forged.mkdir(parents=True)
    (forged / "customer_report.html").write_text("unverified QUALIFIED")
    for method in ("reserve", "finish"):
        monkeypatch.setattr(CustodyLedger, method, _fail)
    monkeypatch.setattr(judge,"_read_body",_fail)
    monkeypatch.setattr(judge,"evaluate_synthetic_holdout",_fail)
    monkeypatch.setattr(receiver,"evaluate_sealed_fixture_final",_fail)
    monkeypatch.setattr(vault,"open_committed_source",_fail)
    monkeypatch.setattr(frozen,"fit_frozen",_fail)
    monkeypatch.setattr(studio,"_launch",_fail)

    def reconnect():
        # Exercise actual immutable host publication metadata, now with the
        # sealed fixture unavailable to the server. No cache/state replay.
        current = AssessmentHostRegistry(registry.path,registry.store_id,**stores)
        def load(project_id):
            assert project_id == PROJECT
            m = json.loads((private / "manifest.json").read_bytes())
            m["binding"] = frozen.FrozenTrainingBinding(**m["binding"])
            m["aliases"] = tuple(m["aliases"])
            m["holdout_alias_digests"] = tuple(m["holdout_alias_digests"])
            b = receiver.SealedFixtureFinalBinding(**json.loads((private / "binding.json").read_bytes()))
            pins = json.loads((private / "pins.json").read_bytes())
            return FixtureReportInputs(judge.SyntheticJudgeManifest(**m),pins["manifest"],custody,conf,
                (private/"recipe.json").read_bytes(),(private/"model.json").read_bytes(),(private/"baseline.json").read_bytes(),
                conf_result.read_bytes(),final_result.read_bytes(),b,pins["binding"])
        publication = AssessmentPublication(current,load,outputs)
        return publication, TestClient(studio.create_app(storage,ORIGIN,"launch-code",root=tmp_path,
            assessment_registry=current,assessment_publication=publication),base_url=ORIGIN,headers={"X-Studio":"1"})
    return reconnect, result, private, registry, authority


def _session(client):
    assert client.post("/api/session", headers={"X-Launch":"launch-code"}).is_success


def test_http_fixture_publication_predict_and_restart(tmp_path, monkeypatch):
    reconnect,result,private,registry,authority = _setup(tmp_path,monkeypatch)
    prefix = f"/api/projects/{PROJECT}"
    # Protected fixture physically absent. Publication and prediction do not
    # require even the ciphertext, never mind decryption or raw labels.
    (private / "source.sealed").unlink()
    service,client = reconnect()
    with client:
        _session(client)
        view = client.get(prefix).json()
        assert view["assessment_verified"] and view["report"] and view["fixture_prediction_available"]
        assert view["assessment_result"]["score"] == result["score"]
        assert view["synthetic"] and not view["official_evaluation"] and not view["can_predict"]
        html = client.get(prefix + "/files/report?inline=true")
        assert html.status_code == 200 and "합성 최종 기준을 통과했습니다" in html.text
        assert "unverified QUALIFIED" not in html.text
        assert client.get(prefix + "/files/markdown").status_code == 200
        assert client.get(prefix + "/files/template").content == b"x\n"
        assert client.get(prefix + "/files/pdf").status_code == 404
        assert client.post(prefix + "/pdf").status_code == 409
        assert client.post(prefix + "/retry").status_code == 409
        denied = client.post(prefix + "/predict",files={"file":("outcomes.csv",b"x,outcome\n201,0\n","text/csv")})
        assert denied.status_code == 409
        pred = client.post(prefix + "/predict",files={"file":("new.csv",b"x\n201\n202\n","text/csv")})
        assert pred.status_code == 200, pred.text
        answer = pred.json()
        assert answer["synthetic"] and not answer["official_evaluation"] and answer["rows"] == 2
        ident = answer["id"]
        csv = client.get(prefix + "/files/" + ident)
        assert csv.status_code == 200 and csv.content.startswith(b"fixture_only,row,numeric_value")
        assert "true,1," in csv.text
    # Restart app and loader: history, report and exact frozen output remain
    # available independent of the original worker's failure.
    service2,client2 = reconnect()
    with client2:
        _session(client2)
        assert client2.get(prefix + "/files/" + ident).content == csv.content
        assert client2.get(prefix + "/files/report").status_code == 200
        assert client2.get(prefix).json()["predictions"][0]["id"] == ident
        # Corruption of the committed final receipt blocks all future reads
        # and predictions, never falls back to stock report/model.
        with (private / "final-receipt.json").open("ab") as stream:
            stream.write(b" ")
        assert client2.get(prefix + "/files/report").status_code == 404
        assert client2.get(prefix + "/files/" + ident).status_code == 404
        assert client2.post(prefix + "/predict",files={"file":("new.csv",b"x\n203\n","text/csv")}).status_code == 409


def test_http_low_final_report_no_predictions(tmp_path,monkeypatch):
    reconnect,result,*_ = _setup(tmp_path,monkeypatch,bad_final=True)
    service,client = reconnect()
    prefix = f"/api/projects/{PROJECT}"
    assert not result["final_gate_passed"]
    with client:
        _session(client)
        view = client.get(prefix).json()
        assert view["report"] and view["assessment_verified"] and not view["fixture_prediction_available"]
        result_text = client.get(prefix+"/files/markdown")
        assert result_text.status_code == 200 and "합성 최종 기준을 통과하지 못했습니다" in result_text.text
        assert repr(result["score"]) in result_text.text
        assert client.get(prefix+"/files/template").status_code == 404
        assert client.post(prefix+"/predict",files={"file":("new.csv",b"x\n203\n","text/csv")}).status_code == 409


def test_http_native_child_fixture_publication_keyless_after_restart(tmp_path, monkeypatch):
    from harness.model_lab import app_evaluator_process as evaluator_process
    from test_app_evaluator_process import provision, _acquire, _claim_and_freeze

    root, registry, intake, conf, final = provision(tmp_path)
    state_dir = root / "native-case"
    monkeypatch.delenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", raising=False)
    with evaluator_process.AppEvaluatorProcess(state_dir, registry, fixture_only=True) as evaluator:
        receipt, _ = _acquire(evaluator)
        claim, preparation = _claim_and_freeze(registry, final, receipt)
        manifest, confirmation = evaluator.confirm(claim, **preparation)
        proof = conf.state(manifest._frozen("confirmation", manifest.digest())).result_sha256
        packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
            confirmation_receipt_sha256=proof, authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id, baseline_id=manifest.baseline_id)
        raw = json.dumps({"action":"evaluate_frozen","candidate_id":manifest.candidate_id,
            "baseline_id":manifest.baseline_id,"reason":"Invented fixture."})
        relay = _relay(tmp_path / "native-mailbox", packet, raw)
        binding = receiver.AppOwnedFinalBinding(manifest.digest(), receipt.receipt_sha256, intake.store_id,
            preparation["partition_receipt_sha256"], proof, claim.authority_sha256, manifest.candidate_id,
            manifest.baseline_id, packet.digest(), canonical_sha256(decode_assessment_choice(packet, raw)),
            relay.digest(), claim.authority.model, claim.authority.effort)
        result = evaluator.final(claim, binding=binding, prefinal_relay=relay)
        assert result["fixture_only"] and not result["official_evaluation"] and result["final_gate_passed"]

    # The actual child has exited. Test publication without ciphertext or
    # evaluation pin/key in Studio, including fresh process-independent loader.
    (state_dir / "source.sealed").unlink()
    original_read = judge._read_body
    def read_only_artifacts(path, limit):
        assert not str(path).endswith(("source.sealed","confirmation.csv"))
        return original_read(path, limit)
    monkeypatch.setattr(judge, "_read_body", read_only_artifacts)
    monkeypatch.setattr(vault,"open_committed_source",_fail)
    monkeypatch.setattr(CustodyLedger,"reserve",_fail)
    monkeypatch.setattr(frozen,"fit_frozen",_fail)
    storage = tmp_path / "studio-native"
    folder = storage / PROJECT
    folder.mkdir(parents=True)
    (folder/"meta.json").write_bytes(json_bytes({"id":PROJECT,"name":"합성 실제 프로세스","filename":"invented.csv",
        "message":"합성 확인","created":"today","assessment_mode":True,"profile":{"rows":100,"columns":["x","y"]}}))
    (folder/"state.json").write_bytes(json_bytes({"status":"failed","messages":[],"turn":0,"tokens":0}))
    prediction_root = root / "predictions"
    prediction_root.mkdir(mode=0o700)
    scoped = f"/api/projects/{PROJECT}"
    def client():
        fresh = AssessmentHostRegistry(registry.path,registry.store_id,intake_ledger=intake,
                                       confirmation_ledger=conf,final_ledger=final)
        service = AssessmentPublication(fresh, lambda project_id: state_dir, prediction_root)
        return TestClient(studio.create_app(storage,ORIGIN,"launch-code",root=tmp_path,
            assessment_registry=fresh,assessment_publication=service),base_url=ORIGIN,headers={"X-Studio":"1"})
    with client() as first:
        _session(first)
        view = first.get(scoped).json()
        assert view["report"] and view["assessment_verified"] and view["fixture_prediction_available"]
        assert not view["official_evaluation"] and view["assessment_result"]["score"] == result["score"]
        assert first.get(scoped+"/files/report").status_code == 200
        computed = first.post(scoped+"/predict",files={"file":("features.csv",b"x\n555\n","text/csv")})
        assert computed.status_code == 200, computed.text
        prediction_id = computed.json()["id"]
        payload = first.get(scoped+"/files/"+prediction_id)
        assert payload.status_code == 200
        assert payload.text.splitlines()[1].startswith("true,1,")
    with client() as second:
        _session(second)
        assert second.get(scoped+"/files/"+prediction_id).content == payload.content
        assert second.get(scoped+"/files/template").content == b"x\n"
        assert second.get(scoped+"/files/markdown").status_code == 200
        assert second.post(scoped+"/retry").status_code == 409
        # Publication still serves a bounded, expanded label-free prediction
        # from the same committed aggregate/model after the evaluator exits.
        larger = second.post(scoped+"/predict",
            files={"file": ("features.csv", b"x\n" + b"555\n" * 50_000, "text/csv")})
        assert larger.status_code == 200 and larger.json()["rows"] == 50_000
        exported = second.get(scoped+"/files/"+larger.json()["id"])
        assert exported.status_code == 200 and len(exported.content.splitlines()) == 50_001
        excessive = second.post(scoped+"/predict",
            files={"file": ("features.csv", b"x\n" + b"555\n" * 50_001, "text/csv")})
        assert excessive.status_code == 409
