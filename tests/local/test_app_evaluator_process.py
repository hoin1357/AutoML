"""Same app-owned child path on invented bytes; no actual source acquisition."""
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes, sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import declarative_frozen as frozen, declarative_baseline as baseline, referee
from harness.model_lab import app_evaluator_process as process, declarative_sealed_receiver as receiver
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.model_lab.declarative_source_intake import NormalizationPlan
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from test_declarative_sealed_receiver import _relay

pytestmark = pytest.mark.local_contract


def provision(tmp_path):
    root = tmp_path / "evaluator-host"
    root.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(root / "intake.sqlite")
    confirmation = CustodyLedger.initialize(root / "confirmation.sqlite")
    final = CustodyLedger.initialize(root / "final.sqlite")
    registry = AssessmentHostRegistry.initialize(root / "host.sqlite", intake_ledger=intake,
        confirmation_ledger=confirmation, final_ledger=final)
    return root, registry, intake, confirmation, final


def invented_source(*, overlap=False):
    # Generic headerless normalization, actual invented bytes only.
    hold = pd.DataFrame({"id": [f"fixture-{i}" for i in range(500, 540)],
        "x": np.arange(500, 540), "y": np.arange(500, 540)*2+3})
    if overlap:
        hold.loc[0, "id"] = "fixture-0"  # invented known TRAIN row ID
    raw = hold.to_csv(index=False, header=False, lineterminator="\r\n").encode()
    normalized = hold.to_csv(index=False).encode()
    normalization = NormalizationPlan("csv_headerless", ("id","x","y"), expected_rows=len(hold))
    source = ApprovedSource("synthetic:process-family", "synthetic:process-edition", ("synthetic:other-name",),
        "https://publisher.example/test.csv", sha256(b"invented approval"), normalization.digest)
    return source, normalization, raw, normalized


def _acquire(evaluator, *, overlap=False):
    source, normalization, raw, normalized = invented_source(overlap=overlap)
    receipt = evaluator.acquire(source, normalization, pinned_source_binding_sha256=source.binding_sha256,
        approved_publisher_host="publisher.example", fixture_bytes=raw)
    assert receipt.raw_sha256 == sha256(raw) and receipt.normalized_sha256 == sha256(normalized)
    return receipt, normalized


def _claim_and_freeze(registry, final, receipt, *, compare=True):
    x = np.arange(100)
    development = pd.DataFrame({"id": [f"fixture-{i}" for i in x], "x": x, "y":2*x+3}).to_csv(index=False).encode()
    custody = CustodyContext(final, receipt.source.family, receipt.source.edition, receipt.source.aliases, (receipt.raw_sha256,))
    scope = sha256(b"invented app-approved scope")
    public = registry.register(receipt=receipt, custody=custody, draft_id="a"*32, project_id="a"*32,
        upload_sha256=sha256(development), development_sha256=sha256(development), approved_scope_sha256=scope,
        model="gpt-6.2-astra", effort="ultra", max_calls=24,max_seconds=1800,max_response_bytes=100_000,final_capable=True)
    claim = registry.claim(public["handle"], draft_id="a"*32, project_id="a"*32, upload_bytes=development,
        development_bytes=development, approved_scope_sha256=scope)
    doc = dict(task="regression", target_col="y", feature_cols=["x"], row_id_col="id",
        split_mode="kfold", confirmation_fraction=.25,n_splits=3,seed=42,
        final_fit_scope="development_excluding_confirmation", holdout_sha256=receipt.normalized_sha256,
        objective_spec={"metric_id":"mae"}, gate={"min_gain":.1} if compare else {"mean_max":.01})
    recipe = json_bytes(doc)
    parts = materialize_static_dev_partitions(development,recipe,expected_development_sha256=sha256(development),
        expected_recipe_sha256=canonical_sha256(doc))
    partition = parts.receipt
    experiment = {"estimator_id":"linear_regularized","objective":"mse","feature_cols":["x"],"params":{"alpha":0.0}}
    training = frozen.FrozenTrainingBinding(partition["source_sha256"],partition["training_sha256"],
        partition["recipe_sha256"],referee._engine_digest(),canonical_sha256(experiment),sha256(b"invented freeze choice"),
        partition["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":experiment}),
        parts.training_csv,recipe,training)
    base_decision = sha256(b"invented baseline choice") if compare else None
    base = baseline.freeze_target_baseline("constant_mean",base_decision,parts.training_csv,recipe,training) if compare else None
    confirmation = dict(development_csv=development,recipe_bytes=recipe,model_bytes=model,training_binding=training,
        partition_receipt_sha256=canonical_sha256(partition),candidate_id="decl-"+"a"*24,
        baseline_id="decl-"+"b"*24 if compare else None,baseline_rule_id="constant_mean" if compare else None,
        baseline_decision_sha256=base_decision,baseline_bytes=base)
    return claim, confirmation


@pytest.mark.parametrize("compare", [True, False])
def test_actual_child_source_confirmation_final_and_keyless_recovery(tmp_path, monkeypatch, compare):
    root,registry,intake,conf,final = provision(tmp_path)
    state_dir = root / "case"
    with process.AppEvaluatorProcess(state_dir,registry,fixture_only=True) as evaluator:
        assert evaluator.boundary["non_dumpable"] and evaluator.boundary["core_dumps_disabled"]
        assert evaluator._process.pid != os.getpid()
        receipt,normalized = _acquire(evaluator)
        assert intake.verify_receipt(receipt) == receipt.receipt_sha256
        assert (state_dir / "source.sealed").read_bytes().startswith(b"HARNESS-SEALED-SOURCE")
        claim,confirm = _claim_and_freeze(registry,final,receipt,compare=compare)
        manifest,confirmation = evaluator.confirm(claim,**confirm)
        assert type(manifest) is receiver.AppOwnedJudgeManifest and manifest.fixture_only
        assert confirmation["confirmation_passed"] and not confirmation["official_evaluation"]
        proof = conf.state(manifest._frozen("confirmation", manifest.digest())).result_sha256
        assert proof == sha256((state_dir/"confirmation.json").read_bytes())
        packet = receiver.build_sealed_fixture_final_packet(manifest=manifest,confirmation=confirmation,
            confirmation_receipt_sha256=proof,authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id,baseline_id=manifest.baseline_id)
        raw = json.dumps({"action":"evaluate_frozen","candidate_id":manifest.candidate_id,
            "baseline_id":manifest.baseline_id,"reason":"Invented fixture evidence."})
        relay = _relay(tmp_path/"mailbox",packet,raw)
        binding = receiver.AppOwnedFinalBinding(manifest.digest(),receipt.receipt_sha256,intake.store_id,
            confirm["partition_receipt_sha256"],proof,claim.authority_sha256,manifest.candidate_id,manifest.baseline_id,
            packet.digest(),canonical_sha256(decode_assessment_choice(packet,raw)),relay.digest(),
            claim.authority.model,claim.authority.effort)
        result = evaluator.final(claim,binding=binding,prefinal_relay=relay)
        assert result["fixture_only"] and result["synthetic"] and not result["official_evaluation"]
        assert result["rows"] == 40 and result["final_gate_passed"]
        assert evaluator._process.exitcode == 0  # key gone with child
        assert final.state(binding.frozen(manifest)) == LedgerState("committed",sha256((state_dir/"final.json").read_bytes()))
        with pytest.raises(RuntimeError,match="unavailable"):
            evaluator.final(claim,binding=binding,prefinal_relay=relay)
    assert not any(p.read_bytes()==normalized for p in tmp_path.rglob("*") if p.is_file())
    assert not (state_dir/"confirmation.csv").exists()
    # No decryption or protected-source access required for publication.
    original = process.judge._read_body
    def guarded(path,limit):
        assert path.name != "source.sealed"
        return original(path,limit)
    monkeypatch.setattr(process.judge,"_read_body",guarded)
    recovered = process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)
    assert recovered["manifest"] == manifest and recovered["binding"] == binding
    assert recovered["final"] == result and recovered["model_bytes"] == confirm["model_bytes"]
    assert recovered["receipt_sha256"] == sha256((state_dir/"final.json").read_bytes())
    (state_dir/"final.json").write_bytes(b"{}")
    with pytest.raises(ValueError,match="digest"):
        process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)


def test_lost_evaluator_cannot_resume_key_or_reacquire_same_family(tmp_path):
    root,registry,intake,_,_ = provision(tmp_path)
    with process.AppEvaluatorProcess(root/"first",registry,fixture_only=True) as evaluator:
        receipt,_ = _acquire(evaluator)
    assert evaluator._process.exitcode is not None
    source,normalization,raw,_ = invented_source()
    # Fresh child generates its own key and cannot re-open a committed source.
    with process.AppEvaluatorProcess(root/"second",registry,fixture_only=True) as replacement:
        with pytest.raises(RuntimeError,match="acquire"):
            replacement.acquire(source,normalization,pinned_source_binding_sha256=source.binding_sha256,
                approved_publisher_host="publisher.example",fixture_bytes=raw)
    assert intake.state(source).receipt == receipt
    assert not (root/"second"/"source.sealed").exists()


def test_actual_mode_cannot_promote_fixture_or_accept_fixture_body(tmp_path):
    root,registry,intake,_,_ = provision(tmp_path)
    source,normalization,raw,_ = invented_source()
    with process.AppEvaluatorProcess(root/"actual",registry,fixture_only=False) as evaluator:
        with pytest.raises(ValueError,match="cannot be mixed"):
            evaluator.acquire(source,normalization,pinned_source_binding_sha256=source.binding_sha256,
                approved_publisher_host="publisher.example",fixture_bytes=raw)
        # Child itself rejects synthetic IDs in real mode before any network call.
        with pytest.raises(RuntimeError,match="acquire"):
            evaluator.acquire(source,normalization,pinned_source_binding_sha256=source.binding_sha256,
                approved_publisher_host="publisher.example")
    assert intake.state(source).status == "unattempted"


def _trusted_worker(client, claim, confirm, mailbox, out):
    # Spawned app worker receives only the private bounded one-claim endpoint;
    # the scripted relay is a local fixture, not an actual LLM.
    try:
        manifest, confirmation = client.confirm(claim, **confirm)
        proof = sha256(json_bytes(confirmation))
        packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
            confirmation_receipt_sha256=proof, authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id, baseline_id=manifest.baseline_id)
        raw = json.dumps({"action":"evaluate_frozen","candidate_id":manifest.candidate_id,
            "baseline_id":manifest.baseline_id,"reason":"Invented spawned-worker fixture choice."})
        relay = _relay(mailbox, packet, raw)
        binding = receiver.AppOwnedFinalBinding(manifest.digest(), claim.authority.receipt.receipt_sha256,
            claim.authority.intake_store_id, confirm["partition_receipt_sha256"], proof, claim.authority_sha256,
            manifest.candidate_id, manifest.baseline_id, packet.digest(),
            canonical_sha256(decode_assessment_choice(packet, raw)), relay.digest(), claim.authority.model, claim.authority.effort)
        out.put((manifest, binding, client.final(claim, binding=binding, prefinal_relay=relay)))
    finally:
        client.close()


def test_spawned_worker_uses_one_claim_private_client_not_evaluator_key_or_path(tmp_path):
    import multiprocessing
    root,registry,_,_,final = provision(tmp_path)
    with process.AppEvaluatorProcess(root/"worker-case",registry,fixture_only=True) as evaluator:
        receipt,_ = _acquire(evaluator)
        claim,confirm = _claim_and_freeze(registry,final,receipt)
        client = evaluator.bind_worker(claim)
        assert set(vars(client)) == {"_pipe", "_ref"}
        assert not hasattr(client,"acquire") and not hasattr(client,"state_dir")
        with pytest.raises(ValueError,match="already bound"):
            evaluator.bind_worker(claim)
        ctx = multiprocessing.get_context("spawn")
        out = ctx.Queue()
        worker = ctx.Process(target=_trusted_worker,args=(client,claim,confirm,tmp_path/"worker-mailbox",out))
        worker.start()
        client.close()  # only the spawned app worker retains its endpoint
        try:
            manifest,binding,result = out.get(timeout=30)
        finally:
            worker.join(10)
            if worker.is_alive():
                worker.terminate(); worker.join(5)
        assert worker.exitcode == 0
        assert result["fixture_only"] and not result["official_evaluation"]
        assert final.state(binding.frozen(manifest)).status == "committed"
    recovered = process.load_committed_app_evaluation(root/"worker-case",registry,claim.authority.project_id)
    assert recovered["final"] == result


def _trusted_worker_failure(client, claim, confirm, mailbox, out):
    from harness.evaluator_failure import EvaluatorProcessFailure
    try:
        _trusted_worker(client,claim,confirm,mailbox,out)
    except EvaluatorProcessFailure as error:
        out.put(error.envelope())


def test_evaluator_child_overlap_failure_reaches_spawned_worker_not_eof(tmp_path):
    import multiprocessing
    root,registry,_,_,final = provision(tmp_path)
    state_dir=root/"overlap"
    with process.AppEvaluatorProcess(state_dir,registry,fixture_only=True) as evaluator:
        receipt,_ = _acquire(evaluator,overlap=True)
        claim,confirm = _claim_and_freeze(registry,final,receipt)
        client=evaluator.bind_worker(claim)
        ctx=multiprocessing.get_context("spawn")
        out=ctx.Queue()
        worker=ctx.Process(target=_trusted_worker_failure,args=(client,claim,confirm,tmp_path/"failure-mailbox",out))
        worker.start()
        client.close()
        try:
            result=out.get(timeout=30)
        finally:
            worker.join(10)
            if worker.is_alive():
                worker.terminate();worker.join(5)
        assert worker.exitcode==0
        assert result=={"status":"failed","stage":"final","error_code":"final_source_overlap",
            "ledger_status":"closed_without_result","failure_receipt_recorded":True,"retry_permitted":False}
        manifest=process._manifest(json.loads((state_dir/"manifest.json").read_bytes()))
        binding=receiver.AppOwnedFinalBinding(**json.loads((state_dir/"final_binding.json").read_bytes()))
        assert final.state(binding.frozen(manifest))==LedgerState("closed_without_result")
    failure=json.loads((state_dir/"final.failure.json").read_bytes())
    assert failure["error_code"]=="final_source_overlap" and not failure["score_committed"]
    assert not (state_dir/"final.json").exists()
    assert "fixture-0" not in json.dumps(failure)
    with pytest.raises(ValueError,match="No ledger-committed"):
        process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)


def test_actual_process_post_commit_response_loss_recovers_publication_only(tmp_path,monkeypatch):
    from harness.evaluator_failure import EvaluatorProcessFailure
    root,registry,intake,conf,final=provision(tmp_path)
    state_dir=root/"post-commit"
    with process.AppEvaluatorProcess(state_dir,registry,fixture_only=True) as evaluator:
        receipt,_=_acquire(evaluator)
        claim,confirm=_claim_and_freeze(registry,final,receipt)
        manifest,confirmation=evaluator.confirm(claim,**confirm)
        proof=conf.state(manifest._frozen("confirmation",manifest.digest())).result_sha256
        packet=receiver.build_sealed_fixture_final_packet(manifest=manifest,confirmation=confirmation,
            confirmation_receipt_sha256=proof,authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id,baseline_id=manifest.baseline_id)
        raw=json.dumps({"action":"evaluate_frozen","candidate_id":manifest.candidate_id,
            "baseline_id":manifest.baseline_id,"reason":"Invented response-loss fixture."})
        relay=_relay(tmp_path/"lost-response-mailbox",packet,raw)
        binding=receiver.AppOwnedFinalBinding(manifest.digest(),receipt.receipt_sha256,intake.store_id,
            confirm["partition_receipt_sha256"],proof,claim.authority_sha256,manifest.candidate_id,manifest.baseline_id,
            packet.digest(),canonical_sha256(decode_assessment_choice(packet,raw)),relay.digest(),
            claim.authority.model,claim.authority.effort)
        original=process._exchange
        def lost(pipe,command,timeout):
            value=original(pipe,command,timeout)
            if command["command"]=="final":
                raise EvaluatorProcessFailure("final","evaluator_response_lost")
            return value
        monkeypatch.setattr(process,"_exchange",lost)
        with pytest.raises(EvaluatorProcessFailure) as caught:
            evaluator.final(claim,binding=binding,prefinal_relay=relay)
        assert caught.value.error_code=="evaluator_response_lost"
        assert caught.value.ledger_status=="unknown"  # no inference from a lost pipe
        assert final.state(binding.frozen(manifest)).status=="committed"
    original_read=process.judge._read_body
    def read(path,limit):
        assert path.name!="source.sealed"
        return original_read(path,limit)
    monkeypatch.setattr(process.judge,"_read_body",read)
    recovered=process.load_committed_app_evaluation(state_dir,registry,claim.authority.project_id)
    assert recovered["final"]["fixture_only"] and not recovered["final"]["official_evaluation"]
    assert recovered["receipt_sha256"]==final.state(binding.frozen(manifest)).result_sha256
