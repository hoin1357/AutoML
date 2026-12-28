"""Invented combined-source receiver and publication regressions only."""
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.combined_assessment_authority import (
    CombinedAssessmentHostAuthority, CombinedPlanningAuthority, CombinedScopeLock,
)
from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import FinalEvaluationFailure
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import declarative_frozen as frozen, declarative_judge as judge, declarative_sealed_receiver as receiver
from harness.model_lab import declarative_source_vault as vault, referee
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor, verify_combined_admission_evidence
from harness.model_lab.declarative_final_choice import decode_assessment_choice
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger

from test_declarative_combined_evidence import _relay_packet
from test_declarative_combined_plan import descriptor
from test_declarative_sealed_receiver import _relay


def _case(tmp, monkeypatch):
    root = tmp / "evaluator"
    root.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(root / "intake.sqlite")
    conf = CustodyLedger.initialize(root / "confirmation.sqlite")
    final = CustodyLedger.initialize(root / "final.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final.store_id)
    dictionary = descriptor(columns=[
        {"name": "x", "data_type": "number", "role": "input", "unit": None},
        {"name": "label", "data_type": "number", "role": "outcome", "unit": None},
    ], documented_grain_keys=[], documented_group_keys=[])
    reviewed = CombinedPublisherDescriptor.model_validate(dictionary)
    goal = "Compare separately sampled observations."
    source = ApprovedSource("synthetic:combined-family", "synthetic:edition", ("synthetic:combined-alias",),
        "https://example.invalid/combined.csv", reviewed.descriptor_sha256, sha256(b"invented normalization"))
    planning = CombinedPlanningAuthority(source.binding_sha256, reviewed.descriptor_sha256,
        canonical_sha256(goal), canonical_sha256({"goal": goal}), "gpt-6.2-astra", "ultra", 22, 120, 4096)
    plan_evidence = verify_combined_admission_evidence(**_relay_packet(
        descriptor_doc=dictionary, accepted_goal=goal, authority=planning.planning_authority_sha256))
    plan = plan_evidence.proposal.plan
    normalized = b"x,label\n" + b"".join(f"{i},{3*i+2}\n".encode() for i in range(220))
    raw = normalized.replace(b"\n", b"\r\n")
    admission = intake.reserve_combined(source, plan_sha256=plan.plan_sha256,
                                        role_evidence_sha256=plan_evidence.role_evidence_sha256)
    outer = derive_combined_static_partitions(normalized, plan, expected_source_sha256=sha256(normalized),
        expected_plan_sha256=plan.plan_sha256, source_binding_sha256=source.binding_sha256,
        role_evidence_sha256=plan_evidence.role_evidence_sha256)
    key = bytes(range(32))
    sealed = vault.seal_combined_source(raw_bytes=raw, holdout_bytes=outer.holdout_csv,
        derivation=outer.derivation, key=key, source_binding_sha256=source.binding_sha256, intake_attempt_id=admission)
    path = root / "source.sealed"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(sealed.artifact)
    receipt = intake.commit_combined(source, admission, retrieved_locator=source.locator,
        raw_sha256=sealed.raw_sha256, normalized_sha256=outer.derivation.full_normalized_sha256,
        custody_artifact_sha256=sealed.custody_artifact_sha256, derivation=outer.derivation)
    aliases = tuple(sorted({receipt.raw_sha256, receipt.normalized_sha256}))
    authority = CombinedAssessmentHostAuthority(draft_id="1"*32, project_id="1"*32,
        upload_sha256=outer.derivation.development_sha256, development_sha256=outer.derivation.development_sha256,
        approved_scope_sha256=planning.approved_scope_sha256, receipt=receipt, holdout_alias_digests=aliases,
        intake_store_id=intake.store_id, confirmation_store_id=conf.store_id, final_store_id=final.store_id,
        planning=planning, plan_sha256=plan.plan_sha256, role_evidence_sha256=plan_evidence.role_evidence_sha256,
        scope_lock=CombinedScopeLock.from_plan_descriptor(plan=plan, descriptor=reviewed),
        admission_calls=1, admission_elapsed_seconds=1.0, final_capable=True)
    custody = CustodyContext(final, source.family, source.edition, source.aliases, aliases)
    recipe_doc = {"task": "regression", "target_col": "label", "feature_cols": ["x"], "split_mode": "kfold",
        "confirmation_fraction": .2, "n_splits": 3, "seed": 44, "final_fit_scope": "development_excluding_confirmation",
        "objective_spec": {"metric_id": "mae"}, "gate": {"mean_max": .02}, "holdout_sha256": receipt.holdout_sha256}
    recipe = json_bytes(recipe_doc)
    parts = materialize_static_dev_partitions(outer.development_csv, recipe,
        expected_development_sha256=outer.derivation.development_sha256, expected_recipe_sha256=canonical_sha256(recipe_doc))
    part = parts.receipt
    experiment = {"estimator_id": "linear_regularized", "objective": "mse", "feature_cols": ["x"], "params": {"alpha": 0.0}}
    training = frozen.FrozenTrainingBinding(part["source_sha256"], part["training_sha256"], part["recipe_sha256"],
        referee._engine_digest(), canonical_sha256(experiment), sha256(b"invented freeze selection"), part["class_order_sha256"])
    model = frozen.fit_frozen(json_bytes({"action": "submit_candidate", "experiment": experiment}),
        parts.training_csv, recipe, training)
    manifest = receiver.CombinedAppOwnedJudgeManifest(
        source.family, source.edition, source.aliases, part["confirmation_sha256"], receipt.holdout_sha256,
        aliases, sha256(recipe), sha256(model), training, conf.store_id, final.store_id,
        authority_sha256=authority.authority_sha256, source_intake_receipt_sha256=receipt.receipt_sha256,
        candidate_id="decl-" + "d"*24, baseline_id=None, fixture_only=True, combined_derivation=outer.derivation,
        source_full_raw_sha256=receipt.raw_sha256)
    conf_path = root / "confirmation.json"
    confirmation = receiver._evaluate_app_owned_confirmation(manifest=manifest, approved_manifest_sha256=manifest.digest(),
        authority=authority, intake_receipt=receipt, intake_ledger=intake, custody=custody, confirmation_ledger=conf,
        development_csv=outer.development_csv, recipe_bytes=recipe, model_bytes=model, baseline_bytes=None,
        partition_receipt_sha256=canonical_sha256(part), result_path=conf_path)
    assert confirmation["confirmation_passed"] is True
    assert confirmation["schema_version"] == "app-owned-combined-confirmation-receipt.v2"
    assert confirmation["assessment_source_kind"] == "combined-source-derived"
    assert confirmation["rows"] == part["confirmation_rows"]
    proof = sha256(conf_path.read_bytes())
    packet = receiver.build_sealed_fixture_final_packet(manifest=manifest, confirmation=confirmation,
        confirmation_receipt_sha256=proof, authority_sha256=authority.authority_sha256,
        candidate_id=manifest.candidate_id, baseline_id=None)
    packet_payload = json.loads(packet.role_context.messages[1][1])
    assert packet_payload["assessment_source_kind"] == "combined-source-derived"
    assert not (set(packet_payload) & {"derivation_sha256", "full_source_rows", "development_source_rows", "outer_holdout_rows"})
    assert set(packet_payload["confirmation_measurement"]) == {"metric_id", "rows", "score"}
    reply = json.dumps({"action": "evaluate_frozen", "candidate_id": manifest.candidate_id,
                        "baseline_id": None, "reason": "Invented fixture evaluation."})
    relay = _relay(tmp / "mailbox", packet, reply)
    binding = receiver.CombinedAppOwnedFinalBinding(manifest.digest(), receipt.receipt_sha256, intake.store_id,
        canonical_sha256(part), proof, authority.authority_sha256, manifest.candidate_id, None, packet.digest(),
        canonical_sha256(decode_assessment_choice(packet, reply)), relay.digest(), "gpt-6.2-astra", "ultra",
        derivation_sha256=outer.derivation.derivation_sha256)
    return dict(authority=authority, manifest=manifest, binding=binding, approved_final_binding_sha256=binding.digest(),
        custody=custody, confirmation_ledger=conf, intake_ledger=intake, intake_receipt=receipt, sealed_path=path,
        evaluator_key=key, development_csv=outer.development_csv, recipe_bytes=recipe, model_bytes=model,
        baseline_bytes=None, confirmation_receipt_path=conf_path, prefinal_relay=relay, result_path=root / "final.json"), outer


def test_combined_final_reads_only_held_section_after_exact_one_shot_reservation(tmp_path, monkeypatch):
    kwargs, outer = _case(tmp_path, monkeypatch)
    manifest, binding = kwargs["manifest"], kwargs["binding"]
    ledger = kwargs["custody"].ledger
    reservation = binding.frozen(manifest)
    reads, opens = [], []
    original_read, original_open = judge._read_body, vault.open_committed_combined_holdout

    def deny(*args, **kw):
        pytest.fail("A combined assessment must never open the full/raw source.")

    def guard_read(path, limit):
        if path == kwargs["sealed_path"]:
            assert ledger.state(reservation).status == "reserved"
            reads.append(True)
        return original_read(path, limit)

    def guard_open(**kw):
        assert ledger.state(reservation).status == "reserved"
        assert kw["frozen_binding"] == reservation
        assert kw["intake_receipt"] == kwargs["intake_receipt"]
        result = original_open(**kw)
        assert result == outer.holdout_csv
        opens.append(True)
        return result

    monkeypatch.setattr(vault, "open_committed_source", deny)
    monkeypatch.setattr(vault, "open_committed_combined_holdout", guard_open)
    monkeypatch.setattr(judge, "_read_body", guard_read)
    result = receiver._evaluate_app_owned_sealed_final(**kwargs)
    assert reads == opens == [True]
    assert result["schema_version"] == "app-owned-combined-final-receipt.v2"
    assert result["synthetic"] is result["fixture_only"] is True and result["official_evaluation"] is False
    assert result["rows"] == outer.derivation.holdout_rows
    assert result["final_gate_passed"] is True
    assert all(result[k] == v for k, v in receiver._combined_receipt_fields(manifest).items())
    assert ledger.state(reservation) == LedgerState("committed", sha256(kwargs["result_path"].read_bytes()))
    with pytest.raises((ValueError, OSError)):
        receiver._evaluate_app_owned_sealed_final(**kwargs)
    assert reads == opens == [True]


def test_combined_manifest_and_receipt_cannot_be_rebound_or_downcast(tmp_path, monkeypatch):
    kwargs, _ = _case(tmp_path, monkeypatch)
    manifest, binding = kwargs["manifest"], kwargs["binding"]
    ledger = kwargs["custody"].ledger
    reservation = binding.frozen(manifest)
    def deny(*args, **kw):
        pytest.fail("Mismatched combined authority must fail before reading the sealed source.")
    monkeypatch.setattr(vault, "open_committed_source", deny)
    monkeypatch.setattr(vault, "open_committed_combined_holdout", deny)
    altered = replace(manifest.combined_derivation, development_membership_sha256="8"*64)
    new_manifest = replace(manifest, combined_derivation=altered)
    new_binding = replace(binding, derivation_sha256=altered.derivation_sha256, manifest_sha256=new_manifest.digest())
    variants = (
        {"manifest": new_manifest, "binding": new_binding, "approved_final_binding_sha256": new_binding.digest()},
        {"binding": replace(binding, derivation_sha256="7"*64)},
        {"intake_receipt": replace(kwargs["intake_receipt"], derivation=altered)},
        {"authority": replace(kwargs["authority"], final_capable=False)},
    )
    for changes in variants:
        with pytest.raises(ValueError):
            receiver._evaluate_app_owned_sealed_final(**(kwargs | changes))
    legacy_manifest = receiver.AppOwnedJudgeManifest(**{
        k: v for k,v in vars(manifest).items() if k not in ("combined_derivation","source_full_raw_sha256","schema_version")})
    with pytest.raises(ValueError):
        receiver._verify_app_authority(legacy_manifest, kwargs["authority"], kwargs["intake_receipt"])
    assert manifest.digest() != legacy_manifest.digest()
    assert ledger.state(reservation).status == "unattempted"


def test_combined_measured_population_mismatch_consumes_reservation_without_score(tmp_path, monkeypatch):
    kwargs, outer = _case(tmp_path, monkeypatch)
    manifest, binding = kwargs["manifest"], kwargs["binding"]
    ledger = kwargs["custody"].ledger
    reservation = binding.frozen(manifest)
    def wrong_count(*args, **kw):
        assert ledger.state(reservation).status == "reserved"
        return outer.derivation.holdout_rows + 1, .01, None
    monkeypatch.setattr(receiver, "_score", wrong_count)
    with pytest.raises(FinalEvaluationFailure):
        receiver._evaluate_app_owned_sealed_final(**kwargs)
    assert ledger.state(reservation).status == "closed_without_result"
    assert not kwargs["result_path"].exists()


def test_keyless_combined_report_and_prediction_distinguish_committed_same_source_partition(tmp_path, monkeypatch):
    from harness.assessment_host import AssessmentHostRegistry
    from harness.model_lab import app_evaluator_process
    from harness.reporting import declarative_assessment_report as report
    from harness.studio_assessment_publication import AssessmentPublication

    kwargs, outer = _case(tmp_path, monkeypatch)
    result = receiver._evaluate_app_owned_sealed_final(**kwargs)
    authority, manifest, binding = (kwargs[name] for name in ("authority", "manifest", "binding"))
    final, conf, intake = kwargs["custody"].ledger, kwargs["confirmation_ledger"], kwargs["intake_ledger"]
    reservation = binding.frozen(manifest)
    registry = AssessmentHostRegistry.initialize(tmp_path / "evaluator" / "registry.sqlite",
        intake_ledger=intake, confirmation_ledger=conf, final_ledger=final)
    root = tmp_path / "evaluator"
    # Unit-test seam at the trusted loader boundary; genuine spawned process
    # and durable registry registration are independently covered end-to-end.
    # All supplied models and scores here are actual ledger-committed synthetic
    # receiver output, not fabricated measurements.
    monkeypatch.setattr(registry, "claimed_for_publication", lambda project_id: SimpleNamespace(authority=authority))
    part = materialize_static_dev_partitions(outer.development_csv, kwargs["recipe_bytes"],
        expected_development_sha256=authority.development_sha256,
        expected_recipe_sha256=manifest.binding.recipe_sha256).receipt
    loaded = {"manifest": manifest, "binding": binding, "partition": part, "recipe_bytes": kwargs["recipe_bytes"],
        "model_bytes": kwargs["model_bytes"], "baseline_bytes": None,
        "confirmation": json.loads(kwargs["confirmation_receipt_path"].read_bytes()), "final": result,
        "confirmation_receipt_sha256": binding.confirmation_receipt_sha256,
        "receipt_sha256": sha256(kwargs["result_path"].read_bytes())}
    monkeypatch.setattr(app_evaluator_process, "load_committed_app_evaluation", lambda *a: loaded)

    def deny(*args, **kw):
        pytest.fail("Keyless publication/prediction must not read, open or evaluate the source.")
    monkeypatch.setattr(vault, "open_committed_source", deny)
    monkeypatch.setattr(vault, "open_committed_combined_holdout", deny)
    monkeypatch.setattr(CustodyLedger, "reserve", deny)
    prediction_dir = root / "predictions"
    prediction_dir.mkdir(mode=0o700)
    publication = AssessmentPublication(registry, lambda ident: root, prediction_dir)
    ident = authority.project_id
    evidence = report.read_app_assessment(report.AppAssessmentReportInputs(root, registry, ident))
    assert type(evidence) is report.CombinedAppAssessmentEvidence
    assert evidence.derivation_sha256 == outer.derivation.derivation_sha256
    detail = publication.details(ident)
    assert detail["assessment_source_kind"] == "combined-source-derived"
    assert detail["assessment_source_rows"] == {"full": outer.derivation.full_rows,
        "development": outer.derivation.development_rows, "outer_holdout": outer.derivation.holdout_rows}
    assert not detail["official_evaluation"] and detail["assessment_result"]["rows"] == outer.derivation.holdout_rows
    markdown, _, filename = publication.report(ident, "markdown")
    assert "단일원본분할" in filename
    text = markdown.decode()
    assert "같은 하나의 원본" in text and "별도로 제공한 독립 평가 자료가 아닙니다" in text
    template, _, template_filename = publication.report(ident, "template")
    assert template == b"x\n" and "단일원본분할" in template_filename
    prediction = publication.predict(ident, b"x\n999\n1000\n")
    assert prediction["assessment_source_kind"] == "combined-source-derived" and prediction["rows"] == 2
    pred_bytes, _, pred_filename = publication.report(ident, prediction["id"])
    assert "단일원본분할" in pred_filename
    assert b"assessment_source_kind" in pred_bytes and b"combined-source-derived" in pred_bytes
    record_path = prediction_dir / ident / (prediction["id"] + ".json")
    record = json.loads(record_path.read_bytes())
    assert record["prediction"]["schema_version"] == "app-owned-combined-frozen-prediction.v2"
    assert record["prediction"]["derivation_sha256"] == evidence.derivation_sha256
    saved = record_path.read_bytes()
    record["prediction"]["derivation_sha256"] = "0"*64
    record_path.write_bytes(json_bytes(record))
    with pytest.raises(ValueError):
        publication.report(ident, prediction["id"])
    record_path.write_bytes(saved)
    assert final.state(reservation) == LedgerState("committed", loaded["receipt_sha256"])
    loaded["partition"] = {**part, "training_rows": part["training_rows"] + 1}
    assert publication.details(ident) is None


def test_v1_prefinal_packet_does_not_gain_combined_fields(tmp_path, monkeypatch):
    from test_declarative_sealed_receiver import _case as separate_case
    kwargs, _, _, _ = separate_case(tmp_path, monkeypatch, comparison=False)
    request = json.loads(kwargs["prefinal_relay"].request_json)
    payload = json.loads(request["messages"][1][1])
    assert not (set(payload) & {"assessment_source_kind", "derivation_sha256", "outer_holdout_rows"})
    assert set(payload["confirmation_measurement"]) == {"metric_id", "rows", "score"}
