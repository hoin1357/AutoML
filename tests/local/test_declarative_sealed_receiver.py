"""Invented-data receiver capability: real trusted fits, local synthetic relay only."""
from dataclasses import replace
import json
import os
from threading import Thread
from time import monotonic, sleep

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker.dot_assessment_transport import DotAssessmentResearchTransport
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import (
    declarative_judge as judge, declarative_frozen as frozen, declarative_sealed_receiver as receiver,
    declarative_source_vault as vault, declarative_baseline as baseline, referee,
)
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger

pytestmark = pytest.mark.local_contract


def _fail(*a, **k):
    pytest.fail("Protected sealed source must not be decrypted or scored")


def _relay(mailbox, packet, raw):
    """Invoke the real file relay with a scripted *synthetic* response."""
    transport = DotAssessmentResearchTransport(mailbox, model="gpt-6.2-astra", reasoning_effort="ultra",
        assessment_authority_sha256=packet.authority_sha256, max_calls=1, max_seconds=5, max_response_bytes=4096)
    results = []
    thread = Thread(target=lambda: results.append(transport.send(packet.role_context)))
    thread.start()
    try:
        deadline = monotonic() + 4
        while monotonic() < deadline:
            files = list(mailbox.glob("*/request.json"))
            if files:
                break
            sleep(.01)
        assert len(files) == 1
        path = files[0]
        request = json.loads(path.read_bytes())
        response = {"request_id": request["request_id"], "request_sha256": request["request_sha256"],
                    "raw_response": raw}
        write_atomic_bytes(path.parent / "response.json", json_bytes(response))
    finally:
        thread.join(6)
    assert not thread.is_alive() and results[0].status == "completed" and results[0].output == raw
    return receiver.PrefinalRelayEvidence(*( (path.parent / name).read_bytes()
        for name in ("request.json", "response.json", "diagnostic.json")))


def _case(tmp, monkeypatch, *, comparison=True, overlap=None, action="evaluate_frozen", task="regression",
          bad_final=False):
    # All invented, no network. The external test bytes exist only in memory;
    # only AES-GCM ciphertext is persisted in the evaluator-private directory.
    evaluator = tmp / "evaluator"
    evaluator.mkdir(mode=0o700)
    research = tmp / "research"
    research.mkdir()

    def dataset(start, length):
        indices = np.arange(start, start + length)
        x = indices / 10 if task == "regression" else indices % 3
        target = 3 * x + 2 if task == "regression" else x.astype(int)
        return pd.DataFrame({"id": [f"invented-{i}" for i in indices],
            "group": [f"g{i//8}" for i in indices], "x": x, "target": target})

    source = dataset(0, 160)
    hold = dataset(500, 60)
    if bad_final:
        hold["target"] = 2.0
    development = source.to_csv(index=False).encode()
    doc = dict(task=task, target_col="target", feature_cols=["x"], row_id_col="id",
               split_mode="group_kfold" if overlap == "group" else "kfold" if task == "regression" else "stratified_kfold",
               confirmation_fraction=.25, n_splits=3, seed=42, final_fit_scope="development_excluding_confirmation",
               objective_spec={"metric_id": "mae" if task == "regression" else "accuracy"},
               gate={"min_gain": .01} if comparison else {"mean_max": .02} if task == "regression" else {"mean_min": .9})
    if task == "multiclass":
        doc["classes"] = [2,0,1]
    if overlap == "group":
        doc["group_col"] = "group"
    if overlap == "row":
        doc.pop("row_id_col")

    def encode(frame, newline="\n"):
        return frame.to_csv(index=False, lineterminator=newline).encode()

    if overlap:
        # Pick an actual Confirmation-only row using the stock deterministic
        # split with an initially distinct invented test body. Admission never
        # uses a guessed digest, and the final recipe is registered only below.
        initial = {**doc, "holdout_sha256": sha256(encode(hold))}
        initial_parts = materialize_static_dev_partitions(development, json_bytes(initial),
            expected_development_sha256=sha256(development), expected_recipe_sha256=canonical_sha256(initial))
        from io import BytesIO
        confirmation = pd.read_csv(BytesIO(initial_parts.confirmation_csv))
        row = confirmation.iloc[0]
        if overlap == "group":
            hold.loc[hold.index[0], "group"] = row["group"]
        elif overlap == "id":
            hold.loc[hold.index[0], "id"] = row["id"]
        else:
            hold.loc[hold.index[0]] = row

    normalized, raw = encode(hold), encode(hold, "\r\n")
    intake_ledger = SourceIntakeLedger.initialize(evaluator / "intake.sqlite")
    approved = ApprovedSource("synthetic:family", "synthetic:edition", ("synthetic:alias",),
        "https://publisher.example/test.csv", sha256(b"invented metadata"), sha256(b"invented normalizer"))
    attempt = intake_ledger.reserve(approved)
    key = bytes(range(32))
    artifact = vault.seal_source(raw_bytes=raw, normalized_bytes=normalized, key=key,
        source_binding_sha256=approved.binding_sha256, intake_attempt_id=attempt)
    sealed_path = evaluator / "source.sealed"
    fd = os.open(sealed_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(artifact.artifact)
        stream.flush()
        os.fsync(stream.fileno())
    assert sealed_path.read_bytes() == artifact.artifact
    receipt = intake_ledger.commit(approved, attempt, retrieved_locator=approved.locator,
        raw_sha256=artifact.raw_sha256, normalized_sha256=artifact.normalized_sha256,
        custody_artifact_sha256=artifact.custody_artifact_sha256)
    doc["holdout_sha256"] = receipt.normalized_sha256
    recipe_bytes = json_bytes(doc)
    parts = materialize_static_dev_partitions(development, recipe_bytes,
        expected_development_sha256=sha256(development), expected_recipe_sha256=canonical_sha256(doc))
    part = parts.receipt
    if overlap:
        # Verify the manipulated overlap source was excluded from actual fit.
        from io import BytesIO
        check = pd.read_csv(BytesIO(parts.confirmation_csv))
        assert row["id"] in set(check["id"])
    experiment = {"estimator_id": "linear_regularized", "objective": "mse" if task == "regression" else "logloss",
                  "feature_cols": ["x"], "params": {"alpha": 0.0} if task == "regression" else {"C": 1000.0}}
    model_binding = frozen.FrozenTrainingBinding(part["source_sha256"], part["training_sha256"], part["recipe_sha256"],
        referee._engine_digest(), canonical_sha256(experiment), sha256(b"invented freeze choice"), part["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action": "submit_candidate", "experiment": experiment}),
        parts.training_csv, recipe_bytes, model_binding)
    baseline_rule = ("constant_mean" if task == "regression" else "majority_class") if comparison else None
    baseline_decision = sha256(b"invented baseline plan and selection") if comparison else None
    baseline_bytes = baseline.freeze_target_baseline(baseline_rule, baseline_decision, parts.training_csv,
        recipe_bytes, model_binding) if comparison else None

    final = CustodyLedger.initialize(evaluator / "final.sqlite")
    conf = CustodyLedger.initialize(evaluator / "confirmation.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final.store_id)
    custody = CustodyContext(final, approved.family, approved.edition, approved.aliases, (receipt.raw_sha256,))
    manifest = judge.SyntheticJudgeManifest(custody.family, custody.edition, custody.aliases,
        part["confirmation_sha256"], receipt.normalized_sha256, custody.holdout_alias_digests,
        sha256(recipe_bytes), sha256(model), model_binding, conf.store_id, final.store_id,
        baseline_rule_id=baseline_rule, baseline_sha256=sha256(baseline_bytes) if comparison else None,
        baseline_decision_sha256=baseline_decision)
    confirmation_path = evaluator / "confirmation.csv"
    confirmation_path.write_bytes(parts.confirmation_csv)
    conf_result = evaluator / "confirmation.json"
    confirmation = judge.evaluate_synthetic_confirmation(manifest=manifest, approved_manifest_sha256=manifest.digest(),
        custody=custody, confirmation_ledger=conf, recipe_bytes=recipe_bytes, model_bytes=model,
        confirmation_path=confirmation_path, result_path=conf_result, baseline_bytes=baseline_bytes)
    assert confirmation["confirmation_passed"] is True
    proof = sha256(conf_result.read_bytes())
    authority = sha256(b"invented prospective fixture authority")
    candidate_id, baseline_id = "decl-" + "a"*24, "decl-" + "b"*24 if comparison else None
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
        confirmation_receipt_sha256=proof, authority_sha256=authority, candidate_id=candidate_id, baseline_id=baseline_id)
    response = json.dumps({"action": action, "candidate_id": candidate_id, "baseline_id": baseline_id,
                           "reason": "Invented test fixture choice."})
    relay = _relay(research / "mailbox", packet, response)
    binding = receiver.SealedFixtureFinalBinding(manifest.digest(), receipt.receipt_sha256, intake_ledger.store_id,
        canonical_sha256(part), proof, authority, candidate_id, baseline_id, packet.digest(),
        canonical_sha256(decode_assessment_choice(packet, response)), relay.digest(), "gpt-6.2-astra", "ultra")
    kwargs = dict(manifest=manifest, binding=binding, approved_final_binding_sha256=binding.digest(), custody=custody,
        confirmation_ledger=conf, intake_ledger=intake_ledger, intake_receipt=receipt,
        sealed_path=sealed_path, evaluator_key=key, development_csv=development, recipe_bytes=recipe_bytes,
        model_bytes=model, baseline_bytes=baseline_bytes, confirmation_receipt_path=conf_result,
        prefinal_relay=relay, result_path=evaluator / "final.json")
    return kwargs, final, conf, normalized


@pytest.mark.parametrize("comparison,task", [(True,"regression"), (False,"regression"), (True,"multiclass")])
def test_actual_sealed_receiver_opens_only_after_final_reserve_and_commits_aggregate(tmp_path, monkeypatch, comparison, task):
    kwargs, final, conf, normalized = _case(tmp_path, monkeypatch, comparison=comparison, task=task)
    binding, manifest = kwargs["binding"], kwargs["manifest"]
    reservation = binding.frozen(manifest)
    opens, predictions, ciphertext_reads = [], [], []
    original_open, original_predict, original_read = vault.open_committed_source, receiver.predict_frozen, judge._read_body

    def guarded_open(**options):
        assert final.state(reservation) == LedgerState("reserved")
        assert conf.state(manifest._frozen("confirmation", manifest.digest())).status == "committed"
        opens.append(True)
        opened = original_open(**options)
        assert opened == normalized
        return opened

    def guarded_read(path, limit):
        if path == kwargs["sealed_path"]:
            assert final.state(reservation) == LedgerState("reserved")
            ciphertext_reads.append(True)
        return original_read(path, limit)

    def feature_only(model, digest, model_binding, features):
        assert model == kwargs["model_bytes"] and model_binding == manifest.binding
        assert features.splitlines()[0] == b"x"
        assert b"target" not in features and b"invented-" not in features
        predictions.append(True)
        return original_predict(model, digest, model_binding, features)

    monkeypatch.setattr(vault, "open_committed_source", guarded_open)
    monkeypatch.setattr(judge, "_read_body", guarded_read)
    monkeypatch.setattr(receiver, "predict_frozen", feature_only)
    monkeypatch.setattr(frozen, "make_standard_estimator", _fail)
    result = receiver.evaluate_sealed_fixture_final(**kwargs)
    assert opens == predictions == ciphertext_reads == [True]
    assert result["fixture_only"] and result["synthetic"] and not result["official_evaluation"]
    assert not result["provider_verified"] and result["rows"] == 60 and result["final_gate_passed"]
    assert result["source_intake_receipt_sha256"] == kwargs["intake_receipt"].receipt_sha256
    assert result["prefinal_choice_sha256"] == binding.prefinal_choice_sha256
    if comparison:
        assert result["strict_baseline_improvement"] and result["comparative_passed"]
    assert final.state(reservation) == LedgerState("committed", sha256(kwargs["result_path"].read_bytes()))
    assert json.loads(kwargs["result_path"].read_bytes()) == result
    # No label, source path/locator, raw record, key, or class values in aggregate.
    output = json.dumps(result)
    for item in (manifest.family, manifest.edition, kwargs["intake_receipt"].source.locator,
                 str(kwargs["sealed_path"]), "invented-", "target", "actual_model", "input_tokens"):
        assert item not in output
    assert not any(p.read_bytes() == normalized for p in tmp_path.rglob("*") if p.is_file())
    with pytest.raises(ValueError, match="already spent"):
        receiver.evaluate_sealed_fixture_final(**{**kwargs, "result_path": tmp_path / "evaluator" / "second.json"})
    assert opens == predictions == ciphertext_reads == [True]
    with pytest.raises(ValueError, match="conflict"):
        final.reserve(manifest._frozen("holdout", manifest.digest()))


def test_low_final_score_is_committed_but_not_qualified(tmp_path, monkeypatch):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch, bad_final=True)
    result = receiver.evaluate_sealed_fixture_final(**kwargs)
    assert result["baseline_gain"] < 0
    assert not result["strict_baseline_improvement"] and not result["final_gate_passed"]
    assert result["official_evaluation"] is False
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    assert final.state(reservation) == LedgerState("committed", sha256(kwargs["result_path"].read_bytes()))


def test_legacy_spent_fixture_family_prevents_new_sealed_receiver_attempt(tmp_path, monkeypatch):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch)
    manifest = kwargs["manifest"]
    old = manifest._frozen("holdout", manifest.digest())
    attempt = final.reserve(old)
    final.finish(old, attempt)
    monkeypatch.setattr(vault, "open_committed_source", _fail)
    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    with pytest.raises(ValueError, match="conflict"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert final.state(old) == LedgerState("closed_without_result")


@pytest.mark.parametrize("overlap", ["id","group","row"])
def test_overlap_with_confirmation_only_rejects_before_prediction_after_reserve(tmp_path, monkeypatch, overlap):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch, overlap=overlap)
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    original = vault.open_committed_source
    count = []

    def opened(**options):
        assert final.state(reservation) == LedgerState("reserved")
        count.append(True)
        return original(**options)

    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    monkeypatch.setattr(vault, "open_committed_source", opened)
    with pytest.raises(ValueError, match="reservation consumed"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert count == [True]
    assert final.state(reservation) == LedgerState("closed_without_result")
    assert not kwargs["result_path"].exists()
    with pytest.raises(ValueError, match="already spent"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert count == [True]


@pytest.mark.parametrize("damage", [
    "final-pin","intake-pin","intake-receipt","train","model","recipe","baseline",
    "confirmation","packet","relay","diagnostic","wrong-model","hold-choice","partition",
])
def test_pre_reservation_invalid_bindings_never_read_or_decrypt_fixture(tmp_path, monkeypatch, damage):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch, action="hold" if damage == "hold-choice" else "evaluate_frozen")
    binding, manifest = kwargs["binding"], kwargs["manifest"]
    if damage == "final-pin":
        kwargs["approved_final_binding_sha256"] = "0"*64
    elif damage == "intake-pin":
        kwargs["intake_ledger"] = SourceIntakeLedger(kwargs["intake_ledger"].path, "0"*32)
    elif damage == "intake-receipt":
        kwargs["intake_receipt"] = replace(kwargs["intake_receipt"], custody_artifact_sha256="0"*64)
    elif damage == "train":
        kwargs["development_csv"] += b"\n"
    elif damage == "model":
        kwargs["model_bytes"] += b" "
    elif damage == "recipe":
        kwargs["recipe_bytes"] += b" "
    elif damage == "baseline":
        kwargs["baseline_bytes"] += b" "
    elif damage == "confirmation":
        kwargs["confirmation_receipt_path"].write_bytes(b"{}")
    elif damage == "packet":
        binding = replace(binding, prefinal_request_sha256="0"*64)
    elif damage == "relay":
        kwargs["prefinal_relay"] = replace(kwargs["prefinal_relay"], response_json=b"{}")
    elif damage == "diagnostic":
        relay = kwargs["prefinal_relay"]
        diag = json.loads(relay.diagnostic_json)
        diag["provider_verified"] = True
        kwargs["prefinal_relay"] = replace(relay, diagnostic_json=json_bytes(diag))
        binding = replace(binding, prefinal_relay_evidence_sha256=kwargs["prefinal_relay"].digest())
    elif damage == "wrong-model":
        binding = replace(binding, requested_model="different-model")
    elif damage == "partition":
        binding = replace(binding, partition_receipt_sha256="0"*64)
    if binding != kwargs["binding"]:
        kwargs["binding"], kwargs["approved_final_binding_sha256"] = binding, binding.digest()
    original_read = judge._read_body

    def read(path, limit):
        if path == kwargs["sealed_path"]:
            _fail()
        return original_read(path, limit)

    monkeypatch.setattr(judge, "_read_body", read)
    monkeypatch.setattr(vault, "open_committed_source", _fail)
    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    with pytest.raises(ValueError):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert final.state(binding.frozen(manifest)) == LedgerState("unattempted")
    assert not kwargs["result_path"].exists()


@pytest.mark.parametrize("backend", ["crypto", "result-storage"])
def test_unavailable_preflight_never_spends_or_reads_sealed_fixture(tmp_path, monkeypatch, backend):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch)
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    original = judge._read_body

    def no_sealed(path, limit):
        if path == kwargs["sealed_path"]:
            _fail()
        return original(path, limit)

    def unavailable(*a, **k):
        raise RuntimeError("invented unavailable deployment capability")

    monkeypatch.setattr(judge, "_read_body", no_sealed)
    monkeypatch.setattr(vault, "open_committed_source", _fail)
    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    if backend == "crypto":
        monkeypatch.setattr(vault, "_cipher", unavailable)
    else:
        monkeypatch.setattr(receiver.os, "fsync", unavailable)
    with pytest.raises(RuntimeError, match="unavailable"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert final.state(reservation) == LedgerState("unattempted")
    assert not kwargs["result_path"].exists()
    assert not list(kwargs["result_path"].parent.glob(".sealed-result-preflight-*"))


@pytest.mark.parametrize("damage", ["ciphertext","key","publication"])
def test_failure_or_uncertain_publication_never_reopens(tmp_path, monkeypatch, damage):
    kwargs, final, _, _ = _case(tmp_path, monkeypatch)
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    if damage == "ciphertext":
        with kwargs["sealed_path"].open("ab") as stream:
            stream.write(b"tampered")
    elif damage == "key":
        kwargs["evaluator_key"] = b"a"*32
    else:
        def publication_error(*a, **k):
            raise OSError("invented publication failure")
        monkeypatch.setattr(judge, "_durable_result", publication_error)
    with pytest.raises((ValueError, OSError)):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    expected = "reserved" if damage == "publication" else "closed_without_result"
    assert final.state(reservation) == LedgerState(expected)
    monkeypatch.setattr(vault, "open_committed_source", _fail)
    with pytest.raises(ValueError, match="already spent"):
        receiver.evaluate_sealed_fixture_final(**kwargs)


@pytest.mark.parametrize("stage,code,ledger_status", [
    ("sealed_read","final_sealed_read_failed","closed_without_result"),
    ("vault_open","final_vault_open_failed","closed_without_result"),
    ("source_binding","final_source_binding_mismatch","closed_without_result"),
    ("overlap","final_source_overlap","closed_without_result"),
    ("schema","final_source_schema_invalid","closed_without_result"),
    ("feature_prep","final_feature_preparation_failed","closed_without_result"),
    ("candidate","final_candidate_inference_failed","closed_without_result"),
    ("baseline","final_baseline_inference_failed","closed_without_result"),
    ("metric","final_metric_failed","closed_without_result"),
    ("assembly","final_result_assembly_failed","closed_without_result"),
    ("storage","final_result_storage_failed","reserved"),
    ("commit","final_result_commit_unconfirmed","reserved"),
])
def test_allowlisted_final_stage_diagnostic_is_private_one_shot(tmp_path, monkeypatch, stage, code, ledger_status):
    from harness.evaluator_failure import FinalEvaluationFailure
    kwargs, final, _, _ = _case(tmp_path, monkeypatch, overlap="id" if stage=="overlap" else None)
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    private_text = "INVENTED_PRIVATE_LABEL_529 /private/example/held.csv"
    def bad(*a, **k):
        assert final.state(reservation) == LedgerState("reserved")
        raise ValueError(private_text)
    if stage == "sealed_read":
        original = judge._read_body
        def read(path, limit):
            if path == kwargs["sealed_path"]: bad()
            return original(path, limit)
        monkeypatch.setattr(judge, "_read_body", read)
    elif stage == "vault_open":
        monkeypatch.setattr(vault, "open_committed_source", bad)
    elif stage == "source_binding":
        monkeypatch.setattr(vault, "open_committed_source", lambda **k: b"wrong invented bytes")
    elif stage == "schema":
        monkeypatch.setattr(receiver, "prepare_frame", bad)
    elif stage == "feature_prep":
        monkeypatch.setattr(receiver, "_numeric", bad)
    elif stage == "candidate":
        monkeypatch.setattr(receiver, "predict_frozen", bad)
    elif stage == "baseline":
        monkeypatch.setattr(receiver, "predict_target_baseline", bad)
    elif stage == "metric":
        monkeypatch.setattr(receiver, "score_objective", bad)
    elif stage == "assembly":
        monkeypatch.setattr(receiver, "_assemble_final_result", bad)
    elif stage == "storage":
        original = judge._durable_result
        def storage(path, payload):
            if path == kwargs["result_path"]: bad()
            return original(path,payload)
        monkeypatch.setattr(judge,"_durable_result",storage)
    elif stage == "commit":
        original = CustodyLedger.finish
        def finish(self, binding, attempt, **options):
            if self.store_id == final.store_id and options.get("result_sha256"): bad()
            return original(self,binding,attempt,**options)
        monkeypatch.setattr(CustodyLedger,"finish",finish)
    with pytest.raises(FinalEvaluationFailure) as caught:
        receiver.evaluate_sealed_fixture_final(**kwargs)
    error = caught.value
    assert error.error_code == code and error.ledger_status == ledger_status and error.failure_receipt_recorded
    assert final.state(reservation).status == ledger_status
    path = kwargs["result_path"].with_name(kwargs["result_path"].stem+".failure.json")
    raw = path.read_bytes()
    doc = json.loads(raw)
    assert doc == {"schema_version":"sealed-final-failure.v1","phase":"holdout","error_code":code,
        "ledger_status":ledger_status,"retry_permitted":False,"fixture_only":True,"score_committed":False,
        "final_binding_sha256":kwargs["binding"].digest(),
        "custody_binding_sha256":kwargs["custody"].binding_sha256(reservation),
        **({"overlap_kind": "registered_row_ids"} if stage == "overlap" else {})}
    assert private_text not in raw.decode() and private_text not in str(error)
    assert os.stat(path).st_mode & 0o077 == 0
    assert kwargs["result_path"].exists() is (stage=="commit")
    monkeypatch.setattr(vault,"open_committed_source",_fail)
    with pytest.raises(ValueError,match="already spent|Result path already exists"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert path.read_bytes()==raw


def test_post_commit_error_records_committed_but_does_not_reopen(tmp_path, monkeypatch):
    from harness.evaluator_failure import FinalEvaluationFailure
    kwargs, final, _, _ = _case(tmp_path, monkeypatch)
    reservation = kwargs["binding"].frozen(kwargs["manifest"])
    original = CustodyLedger.finish

    def finish(self,binding,attempt,**options):
        result = original(self,binding,attempt,**options)
        if self.store_id==final.store_id and options.get("result_sha256"):
            raise OSError("invented lost commit response")
        return result

    monkeypatch.setattr(CustodyLedger,"finish",finish)
    with pytest.raises(FinalEvaluationFailure) as caught:
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert caught.value.error_code=="final_result_commit_unconfirmed"
    assert caught.value.ledger_status=="committed"
    assert final.state(reservation)==LedgerState("committed",sha256(kwargs["result_path"].read_bytes()))
    failure=json.loads(kwargs["result_path"].with_name(kwargs["result_path"].stem+".failure.json").read_bytes())
    assert failure["score_committed"] is True and failure["retry_permitted"] is False
