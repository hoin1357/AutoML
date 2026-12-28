"""Explicit source-padding convention, invented bytes/stores only."""
from dataclasses import asdict
import json

import pytest

from harness._artifact_io import json_bytes, sha256
from harness._pipeline_partition import PartitionOverlapError, _validate_deferred_external
from harness.contracts.common import canonical_sha256
from harness.model_lab import declarative_source_intake as intake
from harness.model_lab._referee_data import parse_recipe
from harness.source_intake_reservation import ApprovedSource, SourceIntakeReceipt

FORMAT = "csv_headerless_numeric_trim_ascii"


def test_explicit_numeric_padding_preserves_lexical_decimal_values_and_checksums():
    raw = b' 1,\t-02  , "not supported"\n'
    plan = intake.NormalizationPlan(FORMAT, ("x", "y", "z"))
    with pytest.raises(ValueError):
        intake.normalize_development_csv(raw, plan)
    raw = b' 1,\t-02  ," 3.500e-1\t"\r\n+.25, -0.0 \t, 4E+2\n'
    plan = intake.NormalizationPlan(FORMAT, ("x", "y", "z"), 2, sha256(raw))
    expected = b"x,y,z\n1,-02,3.500e-1\n+.25,-0.0,4E+2\n"
    assert intake.normalize_development_csv(raw, plan) == expected
    assert intake._normalize(raw, plan) == expected
    with pytest.raises(ValueError, match="checksum"):
        intake.normalize_development_csv(raw.replace(b"-02", b"-2 "), plan)
    assert asdict(plan)["format"] == FORMAT
    assert plan.digest == canonical_sha256({"schema_version": "publisher-normalization.v1",
        "format": FORMAT, "columns": ["x", "y", "z"], "expected_rows": 2,
        "expected_raw_sha256": sha256(raw)})


@pytest.mark.parametrize("value", ["", " ", "\t", "word", "1 2", "1\t2", "2,5",
                                  "1_000", "NaN", "-Inf", "1e9999", "1e+", "0x10",
                                  "１２", "1\u00a0", "\u20032", "\n3", "\v4"])
def test_empty_or_non_ascii_decimal_literal_rejected(value):
    import csv
    import io
    stream = io.StringIO(newline="")
    csv.writer(stream).writerow([value, "5"])
    with pytest.raises(ValueError, match="finite ASCII decimal"):
        intake.normalize_development_csv(stream.getvalue().encode(),
            intake.NormalizationPlan(FORMAT, ("x", "y"), 1))


def test_blank_csv_record_rejected_and_legacy_digests_and_receipts_unchanged():
    plan = intake.NormalizationPlan(FORMAT, ("x", "y"))
    with pytest.raises(ValueError):
        intake._normalize(b" 1, 2\n\n3,4\n", plan)
    legacy = intake.NormalizationPlan("csv_headerless", ("x", "y"), 2)
    raw = b" 1, 2\n\n3,4\n"
    old_digest = canonical_sha256({"schema_version": "publisher-normalization.v1",
        "format": "csv_headerless", "columns": ["x", "y"], "expected_rows": 2,
        "expected_raw_sha256": None})
    assert legacy.digest == old_digest
    assert intake.normalize_development_csv(raw, legacy) == b"x,y\n 1, 2\n3,4\n"
    assert intake.NormalizationPlan(FORMAT, ("x", "y"), 2).digest != old_digest
    source = ApprovedSource("synthetic:whitespace", "synthetic:1", (),
                            "https://example.invalid/invented", "a"*64, old_digest)
    receipt = SourceIntakeReceipt(source, "b"*32, "c"*32, sha256(raw),
        sha256(b"x,y\n 1, 2\n3,4\n"), "d"*64)
    # New formatting has no authority to restamp a legacy source/receipt.
    assert source.binding_sha256 == _legacy_source_binding(source)
    assert receipt.receipt_sha256 == _legacy_receipt_digest(receipt)


def _legacy_source_binding(source):
    from hashlib import sha256 as digest
    identity = json.dumps(asdict(source), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return digest(("approved-source-v1\0" + identity).encode()).hexdigest()


def _legacy_receipt_digest(receipt):
    from hashlib import sha256 as digest
    identity = json.dumps(asdict(receipt), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return digest(("source-intake-receipt-v1\0" + identity).encode()).hexdigest()


def test_padding_cannot_hide_equivalent_row_from_unchanged_overlap_gate_after_studio_ingest(tmp_path):
    from harness.studio_data import prepare_data
    cols = ("x", "y")
    raw_dev = b"1,\t2\r\n 3, 4\n"
    raw_held = b" 3\t,\t4 \r\n5,6\n"
    plan_dev = intake.NormalizationPlan(FORMAT, cols, 2)
    development = intake.normalize_development_csv(raw_dev, plan_dev)
    upload = tmp_path/"invented_upload.csv"
    upload.write_bytes(development)
    admitted = tmp_path/"input.csv"
    assert prepare_data(upload, admitted)["rows"] == 2
    development = admitted.read_bytes()
    assert development == b"x,y\r\n1,2\r\n3,4\r\n"
    old = intake._normalize(raw_held, intake.NormalizationPlan("csv_headerless", cols, 2))
    new = intake._normalize(raw_held, intake.NormalizationPlan(FORMAT, cols, 2))
    doc = dict(task="regression", target_col="y", feature_cols=["x"], split_mode="kfold",
        n_splits=2, seed=42, holdout_sha256=sha256(old), gate={"mean_max":1.0})
    # Reproduce original padding-specific hole: exact lexical comparison did
    # not match an otherwise identical row when only held padding differed.
    _validate_deferred_external(development, old, parse_recipe(doc))
    # Same exact unchanged overlap gate rejects after explicitly applying
    # the same publisher padding policy to both populations.
    with pytest.raises(PartitionOverlapError) as error:
        _validate_deferred_external(development, new, parse_recipe({**doc, "holdout_sha256":sha256(new)}))
    assert error.value.overlap_kind == "identical_rows"


@pytest.mark.parametrize("development", [
    b"y,x\n1,2\n", b"x,y\n 1,2\n", b"x,y\n1,NaN\n",
    b"x,y\n1,2\n\n", b"x,y\n1,2,3\n", b"other,y\n1,2\n",
])
def test_numeric_policy_requires_exact_header_and_already_normalized_development(development):
    plan = intake.NormalizationPlan(FORMAT, ("x", "y"), expected_rows=12)
    with pytest.raises(ValueError):
        intake.validate_development_csv_against_source_plan(development, plan)
    # Different row count than HELD is normal; line endings are not fields.
    assert intake.validate_development_csv_against_source_plan(b"x,y\r\n1,2\r\n", plan) is None
    # The check is strictly opt-in, preserving every older plan's behavior.
    old = intake.NormalizationPlan("csv_headerless", ("x","y"))
    assert intake.validate_development_csv_against_source_plan(development, old) is None


@pytest.mark.parametrize("dev_padding_mismatch", [False, True])
def test_numeric_policy_in_actual_fixture_child_rejects_overlap_one_shot(tmp_path, dev_padding_mismatch):
    from harness.evaluator_failure import EvaluatorProcessFailure
    from harness.evaluator_reservation import CustodyContext, LedgerState
    from harness.model_lab import app_evaluator_process as process, declarative_frozen as frozen
    from harness.model_lab import declarative_sealed_receiver as receiver, referee
    from harness.model_lab.declarative_final_choice import decode_assessment_choice
    from harness.model_lab.declarative_partition import materialize_static_dev_partitions
    from harness.studio_data import prepare_data
    from test_app_evaluator_process import provision
    from test_declarative_sealed_receiver import _relay

    pytest.importorskip("cryptography")
    root, registry, ledger, conf, final = provision(tmp_path)
    cols = ("x", "y")
    dev_raw = "".join(f" {i},\t{2*i+3} \r\n" for i in range(100)).encode()
    dev_format = "csv_headerless" if dev_padding_mismatch else FORMAT
    train = intake.normalize_development_csv(dev_raw, intake.NormalizationPlan(dev_format, cols, 100))
    upload = tmp_path/"invented_upload.csv"
    upload.write_bytes(train)
    admitted = tmp_path/"input.csv"
    prepare_data(upload, admitted)
    development = admitted.read_bytes()
    raw_held = b"   13\t,\t29\n  500,1003 \n"
    plan = intake.NormalizationPlan(FORMAT, cols, 2)
    source = ApprovedSource("synthetic:whitespace", "synthetic:1", (), "https://example.invalid/invented",
        sha256(b"invented numeric publisher contract"), plan.digest)
    with process.AppEvaluatorProcess(root/"fixture", registry, fixture_only=True) as child:
        receipt = child.acquire(source, plan, pinned_source_binding_sha256=source.binding_sha256,
            approved_publisher_host="example.invalid", fixture_bytes=raw_held)
        assert receipt.raw_sha256 == sha256(raw_held)
        assert receipt.normalized_sha256 == sha256(b"x,y\n13,29\n500,1003\n")
        custody = CustodyContext(final, receipt.source.family, receipt.source.edition,
            receipt.source.aliases, (receipt.raw_sha256,))
        scope = sha256(b"invented scope")
        public = registry.register(receipt=receipt, custody=custody, draft_id="a"*32, project_id="a"*32,
            upload_sha256=sha256(development), development_sha256=sha256(development), approved_scope_sha256=scope,
            model="gpt-6.2-astra", effort="ultra", max_calls=24, max_seconds=1800,
            max_response_bytes=100_000, final_capable=True)
        claim = registry.claim(public["handle"], draft_id="a"*32, project_id="a"*32,
            upload_bytes=development, development_bytes=development, approved_scope_sha256=scope)
        doc = dict(task="regression", target_col="y", feature_cols=["x"], split_mode="kfold",
            confirmation_fraction=.25, n_splits=3, seed=42,
            final_fit_scope="development_excluding_confirmation", holdout_sha256=receipt.normalized_sha256,
            objective_spec={"metric_id":"mae"}, gate={"mean_max":.01})
        recipe = json_bytes(doc)
        parts = materialize_static_dev_partitions(development, recipe, expected_development_sha256=sha256(development),
            expected_recipe_sha256=canonical_sha256(doc))
        part = parts.receipt
        experiment = {"estimator_id":"linear_regularized", "objective":"mse", "feature_cols":["x"],
                      "params":{"alpha":0.0}}
        training = frozen.FrozenTrainingBinding(part["source_sha256"], part["training_sha256"],
            part["recipe_sha256"], referee._engine_digest(), canonical_sha256(experiment),
            sha256(b"invented freeze choice"), part["class_order_sha256"])
        model = frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":experiment}),
                                  parts.training_csv, recipe, training)
        confirm_args = dict(development_csv=development, recipe_bytes=recipe,
            model_bytes=model, training_binding=training, partition_receipt_sha256=canonical_sha256(part),
            candidate_id="decl-"+"a"*24)
        if dev_padding_mismatch:
            with pytest.raises(EvaluatorProcessFailure) as error:
                child.confirm(claim, **confirm_args)
            assert error.value.error_code == "evaluator_confirm_failed"
            assert error.value.envelope()["retry_permitted"] is False
            assert ledger.state(source).receipt == receipt
            assert not (root/"fixture"/"manifest.json").exists()
            assert not (root/"fixture"/"confirmation.json").exists()
            assert not (root/"fixture"/"final.json").exists()
            return
        manifest, confirmation = child.confirm(claim, **confirm_args)
        assert confirmation["confirmation_passed"] and not confirmation["official_evaluation"]
        proof = conf.state(manifest._frozen("confirmation", manifest.digest())).result_sha256
        packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
            confirmation_receipt_sha256=proof, authority_sha256=claim.authority_sha256,
            candidate_id=manifest.candidate_id, baseline_id=None)
        response = json.dumps({"action":"evaluate_frozen", "candidate_id":manifest.candidate_id,
            "baseline_id":None, "reason":"Invented fixture choice."})
        relay = _relay(tmp_path/"invented-mailbox", packet, response)
        binding = receiver.AppOwnedFinalBinding(manifest.digest(), receipt.receipt_sha256, ledger.store_id,
            canonical_sha256(part), proof, claim.authority_sha256, manifest.candidate_id, None, packet.digest(),
            canonical_sha256(decode_assessment_choice(packet,response)), relay.digest(),
            claim.authority.model, claim.authority.effort)
        with pytest.raises(EvaluatorProcessFailure) as error:
            child.final(claim, binding=binding, prefinal_relay=relay)
        assert error.value.error_code == "final_source_overlap"
        assert error.value.envelope()["retry_permitted"] is False
        assert final.state(binding.frozen(manifest)) == LedgerState("closed_without_result")
        with pytest.raises(RuntimeError):
            child.final(claim, binding=binding, prefinal_relay=relay)
    failure = json.loads((root/"fixture"/"final.failure.json").read_bytes())
    assert failure["overlap_kind"] == "identical_rows" and failure["score_committed"] is False
    assert not (root/"fixture"/"final.json").exists()
    assert ledger.state(source).receipt == receipt
