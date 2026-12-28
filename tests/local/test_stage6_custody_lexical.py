"""Only invented data: frozen lexical inputs, Confirmation, sealed Final and one-shot failure."""
import csv
import io
import json
import os
from types import SimpleNamespace

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import FinalEvaluationFailure
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.model_lab import (
    declarative_feature_transform as transform, declarative_frozen as frozen,
    declarative_judge as judge, declarative_sealed_receiver as receiver,
    declarative_source_vault as vault, referee,
)
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger

from test_declarative_sealed_receiver import _relay

pytestmark = pytest.mark.local_contract


def _csv(rows):
    out = io.StringIO(newline="")
    csv.writer(out).writerows(rows)
    return out.getvalue().encode()


def test_lexical_projection_preserves_only_ordered_selected_original_fields():
    header = ["outcome", "num", "code", "id", "group"]
    rows = [["do-not-send", "001", v, "removed", "removed"] for v in
            ("001", "1", "NA", "", " x ", "a\rb", "a\nb", 'a,"b"')]
    projected = judge._lexical_feature_csv(header, rows, ["code", "num"])
    assert frozen._read_csv(projected) == (["code", "num"], [[r[2], "001"] for r in rows])
    assert b"do-not-send" not in projected and b"removed" not in projected


def _study(tmp, monkeypatch, unknown, overlap):
    tmp.chmod(0o700)
    def dataset(start, size, held):
        yield ["row_key", "outcome", "level", "unit", "code"]
        for j in range(size):
            i = start + j
            category = ("NA", "", "001", "1")[i % 4]
            level = "" if i % 7 == 0 else str(i % 17)
            group = "unit-0" if held and overlap and not j else f"unit-{i // 8}"
            yield [f"id-{i}", float(i % 17 + (i % 4)*10), level, group,
                   "invented-unseen" if held and not j else category]
    dev = _csv(dataset(0, 160, False))
    held = _csv(dataset(1000, 40, True))
    key = bytes(range(32))
    intake = SourceIntakeLedger.initialize(tmp / "source.sqlite")
    final = CustodyLedger.initialize(tmp / "final.sqlite")
    conf = CustodyLedger.initialize(tmp / "confirmation.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final.store_id)
    source = ApprovedSource("synthetic:typed", "synthetic:edition", ("synthetic:alias",),
        "https://example.invalid/fixture", sha256(b"invented metadata"), sha256(b"normalization"))
    attempt = intake.reserve(source)
    raw = held.replace(b"\r\n", b"\n")
    sealed = vault.seal_source(raw_bytes=raw, normalized_bytes=held, key=key,
        source_binding_sha256=source.binding_sha256, intake_attempt_id=attempt)
    path = tmp / "held.sealed"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(sealed.artifact)
    receipt = intake.commit(source, attempt, retrieved_locator=source.locator, raw_sha256=sealed.raw_sha256,
        normalized_sha256=sealed.normalized_sha256, custody_artifact_sha256=sealed.custody_artifact_sha256)
    custody = CustodyContext(final, source.family, source.edition, source.aliases, (receipt.raw_sha256,))
    doc = dict(task="regression", target_col="outcome", feature_cols=["code","level"], group_col="unit",
        row_id_col="row_key", column_types={"code":"categorical","level":"number"}, split_mode="group_kfold",
        n_splits=3, seed=42, final_fit_scope="development_excluding_confirmation", confirmation_fraction=.25,
        gate={"mean_max":1000}, objective_spec={"metric_id":"mae"}, holdout_sha256=sha256(held))
    recipe = json_bytes(doc)
    parts = materialize_static_dev_partitions(dev, recipe, expected_development_sha256=sha256(dev),
                                             expected_recipe_sha256=canonical_sha256(doc),
                                             feature_transform_version=transform.TRANSFORM_VERSION)
    policies = {"code":{"kind":"one_hot","missing_tokens":[""],"missing":"bucket","unknown":unknown},
                "level":{"kind":"numeric","missing_tokens":[""],"impute":"median","constant":None}}
    experiment = {"estimator_id":"linear_regularized", "params":{"alpha":1}, "objective":"mse",
                  "feature_cols":["code","level"],"preprocessing":{"version":transform.TRANSFORM_VERSION,"features":policies}}
    part = parts.receipt
    binding = frozen.FrozenTrainingBinding(part["source_sha256"], part["training_sha256"], part["recipe_sha256"],
        referee._engine_digest(), canonical_sha256(experiment), sha256(b"invented freeze choice"), part["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action":"submit_candidate","experiment":experiment}), parts.training_csv,
        recipe, binding, feature_transform_version=transform.TRANSFORM_VERSION)
    manifest = judge.SyntheticJudgeManifest(custody.family,custody.edition,custody.aliases,sha256(parts.confirmation_csv),
        sha256(held),custody.holdout_alias_digests,sha256(recipe),sha256(model),binding,conf.store_id,final.store_id)
    assert frozen.read_frozen_manifest(model, sha256(model), binding)["schema_version"] == frozen.TRANSFORMED_MODEL_SCHEMA
    # Once fitted, both evaluators must replay the same model; neither may fit on a held row.
    def no_fit(*args, **kwargs):
        pytest.fail("A held partition must not fit a vocabulary, imputation statistic, or estimator")
    monkeypatch.setattr(transform, "fit_transform_state", no_fit)
    monkeypatch.setattr(frozen, "make_standard_estimator", no_fit)
    def watch(module, original_csv):
        hd, records = frozen._read_csv(original_csv)
        expected = [[r[hd.index(c)] for c in ("code","level")] for r in records]
        forwarded = []
        predict = module.predict_frozen
        def observed(m, digest, b, feature_csv):
            assert (m,digest,b) == (model,sha256(model),binding)
            assert frozen._read_csv(feature_csv) == (["code","level"], expected)
            forwarded.append(len(expected))
            return predict(m,digest,b,feature_csv)
        monkeypatch.setattr(module,"predict_frozen", observed)
        return forwarded
    seen_c = watch(judge, parts.confirmation_csv)
    c_raw, c_result = tmp / "confirmation.csv", tmp / "confirmation.json"
    c_raw.write_bytes(parts.confirmation_csv)
    confirmed = judge.evaluate_synthetic_confirmation(manifest=manifest, approved_manifest_sha256=manifest.digest(),
        custody=custody,confirmation_ledger=conf,recipe_bytes=recipe,model_bytes=model,
        confirmation_path=c_raw,result_path=c_result)
    assert seen_c == [part["confirmation_rows"]] and confirmed["confirmation_passed"]
    proof = sha256(c_result.read_bytes())
    authority = sha256(b"invented authority")
    candidate = "decl-" + "c"*24
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest,confirmation=confirmed,
        confirmation_receipt_sha256=proof,authority_sha256=authority,candidate_id=candidate,baseline_id=None)
    response=json.dumps(dict(action="evaluate_frozen",candidate_id=candidate,baseline_id=None,reason="Evaluate the fixed fixture."))
    relay=_relay(tmp / "relay",packet,response)
    final_binding=receiver.SealedFixtureFinalBinding(manifest.digest(),receipt.receipt_sha256,intake.store_id,
        canonical_sha256(part),proof,authority,candidate,None,packet.digest(),canonical_sha256(decode_assessment_choice(packet,response)),
        relay.digest(),"gpt-6.2-astra","ultra")
    seen_f = watch(receiver, held)
    reservation = final_binding.frozen(manifest)
    opens = []
    real_open = vault.open_committed_source
    def observed_open(**kw):
        assert final.state(reservation).status == "reserved"
        opens.append(True)
        return real_open(**kw)
    monkeypatch.setattr(vault,"open_committed_source",observed_open)
    args = dict(manifest=manifest,binding=final_binding,approved_final_binding_sha256=final_binding.digest(),custody=custody,
        confirmation_ledger=conf,intake_ledger=intake,intake_receipt=receipt,sealed_path=path,evaluator_key=key,
        development_csv=dev,recipe_bytes=recipe,model_bytes=model,baseline_bytes=None,confirmation_receipt_path=c_result,
        prefinal_relay=relay,result_path=tmp/"final.json")
    return args, final, reservation, opens, seen_f


@pytest.mark.parametrize("unknown,overlap,expected", [
    ("all_zero",False,None),
    ("reject",False,"final_candidate_inference_failed"),
    ("all_zero",True,"final_source_overlap"),
])
def test_transformed_confirmation_and_sealed_final_are_lexical_and_one_shot(tmp_path,monkeypatch,unknown,overlap,expected):
    args, final, reservation, opens, seen = _study(tmp_path,monkeypatch,unknown,overlap)
    if expected:
        with pytest.raises(FinalEvaluationFailure) as failure:
            receiver.evaluate_sealed_fixture_final(**args)
        assert failure.value.error_code == expected
        assert final.state(reservation).status == "closed_without_result" and not args["result_path"].exists()
        assert b"invented-unseen" not in (tmp_path/"final.failure.json").read_bytes()
    else:
        result = receiver.evaluate_sealed_fixture_final(**args)
        assert result["rows"] == 40 and result["official_evaluation"] is False
        assert result["model_sha256"] == args["manifest"].model_sha256
        assert final.state(reservation).status == "committed"
    assert opens == [True] and seen == ([] if overlap else [40])
    with pytest.raises((ValueError,OSError)):
        receiver.evaluate_sealed_fixture_final(**args)
    assert opens == [True] and seen == ([] if overlap else [40])


@pytest.mark.parametrize("pinned,model_version,schema,accept", [
    (None,None,"trusted-numeric-model.v1",True),
    (transform.TRANSFORM_VERSION,transform.TRANSFORM_VERSION,frozen.TRANSFORMED_MODEL_SCHEMA,True),
    (transform.TRANSFORM_VERSION,None,"trusted-numeric-model.v1",False),
    (None,transform.TRANSFORM_VERSION,frozen.TRANSFORMED_MODEL_SCHEMA,False),
    (None,None,frozen.TRANSFORMED_MODEL_SCHEMA,False),
    ("unknown-profile","unknown-profile",frozen.TRANSFORMED_MODEL_SCHEMA,False),
])
def test_native_host_profile_cannot_mix_with_wrong_frozen_model(pinned,model_version,schema,accept):
    info = {"schema_version":schema}
    if model_version is not None:
        info["transform_version"] = model_version
    host = SimpleNamespace(feature_transform_version=pinned) if pinned else SimpleNamespace()
    if accept:
        receiver._require_native_model_profile(info,host)
    else:
        with pytest.raises(ValueError,match="profile"):
            receiver._require_native_model_profile(info,host)


def test_native_wrong_model_profile_stops_before_partition_or_sealed_access(tmp_path, monkeypatch):
    from test_declarative_combined_sealed_receiver import _case as combined_fixture
    args, _ = combined_fixture(tmp_path, monkeypatch)
    manifest = args["manifest"]
    final = args["custody"].ledger
    confirmation = args["confirmation_ledger"]
    c_key = manifest._frozen("confirmation", manifest.digest())
    f_key = args["binding"].frozen(manifest)
    before = (confirmation.state(c_key), final.state(f_key))
    assert before[0].status == "committed" and before[1].status == "unattempted"
    # Simulate an otherwise authenticated candidate with a different capability stamp.
    checked = judge.read_frozen_manifest
    def mismatch(*a, **kw):
        return {**checked(*a, **kw), "schema_version": frozen.TRANSFORMED_MODEL_SCHEMA,
                "transform_version": transform.TRANSFORM_VERSION}
    monkeypatch.setattr(judge, "read_frozen_manifest", mismatch)
    def forbidden(*a, **kw):
        pytest.fail("Wrong-profile evaluation may not access or reserve any partitions")
    monkeypatch.setattr(receiver, "materialize_static_dev_partitions", forbidden)
    monkeypatch.setattr(vault, "open_committed_combined_holdout", forbidden)
    c_args = {k:args[k] for k in (
        "manifest", "authority", "intake_receipt", "intake_ledger", "custody", "confirmation_ledger",
        "development_csv", "recipe_bytes", "model_bytes", "baseline_bytes",
    )}
    with pytest.raises(ValueError, match="feature transform profile"):
        receiver._evaluate_app_owned_confirmation(**c_args, approved_manifest_sha256=manifest.digest(),
            partition_receipt_sha256=args["binding"].partition_receipt_sha256,
            result_path=tmp_path / "unreachable-confirmation.json")
    with pytest.raises(ValueError, match="feature transform profile"):
        receiver._evaluate_app_owned_sealed_final(**args)
    assert before == (confirmation.state(c_key), final.state(f_key))
