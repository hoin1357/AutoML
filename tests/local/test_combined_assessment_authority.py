"""Inactive combined authority tests, using invented records and disposable stores."""
from dataclasses import asdict, replace
import json

import pytest

from harness._artifact_io import sha256
from harness.assessment_host import (
    AssessmentHostAuthority, AssessmentHostRegistry, _authority_from_json, _authority_json,
)
from harness.combined_assessment_authority import (
    CombinedAssessmentHostAuthority, CombinedPlanningAuthority, combined_authority_from_json,
    combined_authority_json, verify_combined_authority,
)
from harness.contracts.common import canonical_json, canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor, verify_combined_admission_evidence
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger, SourceIntakeReceipt

from test_declarative_combined_evidence import _relay_packet
from test_declarative_combined_plan import descriptor, propose


_GOAL = "Compare outcomes of separately sampled observations."


def _stores(root):
    root.mkdir(mode=0o700)
    intake = SourceIntakeLedger.initialize(root / "synthetic-intake.sqlite")
    confirm = CustodyLedger.initialize(root / "synthetic-confirm.sqlite")
    final = CustodyLedger.initialize(root / "synthetic-final.sqlite")
    registry = AssessmentHostRegistry.initialize(root / "synthetic-registry.sqlite",
        intake_ledger=intake, confirmation_ledger=confirm, final_ledger=final)
    return registry, intake, confirm, final


def _case(tmp_path, *, role_model=None, role_effort=None, raw_equals_normalized=False):
    registry, intake, confirm, final = _stores(tmp_path / "stores")
    dictionary = descriptor(columns=[
        {"name":"x", "data_type":"number", "role":"input", "unit":None},
        {"name":"label", "data_type":"integer", "role":"outcome", "unit":None},
    ], documented_grain_keys=[], documented_group_keys=[])
    doc = CombinedPublisherDescriptor.model_validate(dictionary)
    source = ApprovedSource("synthetic:combined-parent", "synthetic:edition-1", ("synthetic:parent-alias",),
        "https://example.invalid/combined.csv", doc.descriptor_sha256, sha256(b"invented normalization"))
    planning = CombinedPlanningAuthority(source.binding_sha256, doc.descriptor_sha256, canonical_sha256(_GOAL),
        canonical_sha256({"goal":_GOAL,"mode":"guided"}), "gpt-6.2-astra", "ultra", 24, 1800, 100_000)
    packet = _relay_packet(descriptor_doc=dictionary, accepted_goal=_GOAL,
        authority=planning.planning_authority_sha256, model=role_model or planning.model,
        effort=role_effort or planning.effort, attempt_ordinal=2,
        previous_validation_error="invalid_combined_plan_schema")
    evidence = verify_combined_admission_evidence(**packet)
    plan = evidence.proposal.plan
    full = b"x,label\n" + b"".join(f"{i},{i*2}\n".encode() for i in range(50))
    raw = full if raw_equals_normalized else full.replace(b"\n", b"\r\n")
    attempt = intake.reserve_combined(source, plan_sha256=plan.plan_sha256,
                                      role_evidence_sha256=evidence.role_evidence_sha256)
    parts = derive_combined_static_partitions(full, plan, expected_source_sha256=sha256(full),
        expected_plan_sha256=plan.plan_sha256, source_binding_sha256=source.binding_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256)
    receipt = intake.commit_combined(source, attempt, retrieved_locator=source.locator,
        raw_sha256=sha256(raw), normalized_sha256=sha256(full),
        custody_artifact_sha256=sha256(b"invented envelope identity"), derivation=parts.derivation)
    authority = CombinedAssessmentHostAuthority(draft_id="1"*32, project_id="2"*32,
        upload_sha256=sha256(parts.development_csv), development_sha256=sha256(parts.development_csv),
        approved_scope_sha256=planning.approved_scope_sha256, receipt=receipt,
        holdout_alias_digests=tuple({receipt.raw_sha256, receipt.normalized_sha256, sha256(b"reviewed alternative")}),
        intake_store_id=intake.store_id, confirmation_store_id=confirm.store_id, final_store_id=final.store_id,
        planning=planning, plan_sha256=plan.plan_sha256, role_evidence_sha256=evidence.role_evidence_sha256,
        admission_calls=2, admission_elapsed_seconds=10.25, final_capable=True)
    return registry, authority, packet


def _verify(registry, authority, packet, **overrides):
    selected = {key: packet[key] for key in ("descriptor", "accepted_goal", "previous_validation_error",
                                            "request_json", "response_json", "diagnostic_json")}
    selected.update(registry=registry, expected_authority_sha256=authority.authority_sha256,
        expected_planning_authority_sha256=authority.planning.planning_authority_sha256,
        observed_admission_calls=authority.admission_calls,
        observed_admission_elapsed_seconds=authority.admission_elapsed_seconds)
    selected.update(overrides)
    return verify_combined_authority(authority, **selected)


@pytest.mark.parametrize("raw_equals_normalized", [True, False])
def test_exact_combined_authority_metadata_readback_only(tmp_path, monkeypatch, raw_equals_normalized):
    registry, authority, packet = _case(tmp_path, raw_equals_normalized=raw_equals_normalized)
    receipt = authority.receipt
    assert authority.upload_sha256 == authority.development_sha256 == receipt.derivation.development_sha256
    assert authority.holdout_sha256 == receipt.derivation.holdout_sha256 != receipt.normalized_sha256
    assert authority.model == "gpt-6.2-astra" and authority.effort == "ultra"
    assert authority.max_calls == 22 and authority.max_seconds == 1789.75
    assert authority.max_response_bytes == 100_000
    encoded = combined_authority_json(authority)
    assert authority.authority_sha256 == sha256(encoded.encode("utf-8"))
    assert combined_authority_from_json(encoded) == authority
    assert json.loads(encoded)["schema_version"] == "prospective-combined-assessment-host.v2"
    assert json.loads(encoded)["planning"]["schema_version"] == "combined-planning-authority.v1"
    assert set(authority.holdout_alias_digests) >= {receipt.raw_sha256, receipt.normalized_sha256}
    assert {authority.holdout_sha256, authority.development_sha256}.isdisjoint(authority.holdout_alias_digests)
    before = {obj.path:obj.path.read_bytes() for obj in (registry,*registry._ledgers())}
    def forbidden(*args, **kwargs):
        pytest.fail("Inactive authority validation must not launch, reserve, score or write.")
    for cls, names in ((AssessmentHostRegistry, ("register","claim")),
                       (SourceIntakeLedger, ("reserve","reserve_combined","commit","commit_combined")),
                       (CustodyLedger, ("reserve","finish"))):
        for name in names:
            monkeypatch.setattr(cls, name, forbidden)
    assert _verify(registry, authority, packet) == authority.authority_sha256
    assert before == {path:path.read_bytes() for path in before}
    with registry._transaction(False) as db:
        assert db.execute("SELECT COUNT(*) FROM authorities").fetchone() == (0,)


def test_separate_v1_receipt_registration_and_serializer_unchanged(tmp_path):
    registry, combined, packet = _case(tmp_path)
    intake, confirm, final = registry._ledgers()
    source = ApprovedSource("synthetic:other-family","synthetic:other-edition",("synthetic:other-alias",),
        "https://example.invalid/separate.csv", sha256(b"ordinary descriptor"), sha256(b"ordinary normalization"))
    held = sha256(b"x,label\n800,900\n")
    dev = sha256(b"x,label\n900,1000\n")
    receipt = intake.commit(source, intake.reserve(source), retrieved_locator=source.locator,
        raw_sha256=held, normalized_sha256=held, custody_artifact_sha256=sha256(b"other invented envelope"))
    old = AssessmentHostAuthority("3"*32,"4"*32,dev,dev,sha256(b"ordinary scope"),receipt,(),
        intake.store_id,confirm.store_id,final.store_id,"gpt-6.2-astra","ultra",24,1800,100_000,True)
    encoded = _authority_json(old)
    assert _authority_from_json(encoded) == old
    assert old.authority_sha256 == canonical_sha256({"schema_version":"prospective-assessment-host.v1", **asdict(old)})
    assert encoded.encode("utf-8") == canonical_json(asdict(old))
    with pytest.raises(ValueError):
        combined_authority_from_json(encoded)
    with pytest.raises(ValueError):
        _authority_from_json(combined_authority_json(combined))
    with pytest.raises(ValueError):
        replace(old, receipt=combined.receipt)
    with pytest.raises(ValueError):
        replace(combined, receipt=receipt)
    # A syntactically v1 wrapper cannot reinterpret a combined source row.
    wrapped = SourceIntakeReceipt(combined.receipt.source, intake.store_id, combined.receipt.attempt_id,
        combined.receipt.raw_sha256, combined.receipt.normalized_sha256, combined.receipt.custody_artifact_sha256)
    with pytest.raises(ValueError):
        intake.verify_receipt(wrapped)
    custody = CustodyContext(final, source.family, source.edition, source.aliases)
    registered = registry.register(receipt=receipt,custody=custody,draft_id=old.draft_id, project_id=old.project_id,
        upload_sha256=dev, development_sha256=dev, approved_scope_sha256=old.approved_scope_sha256,
        model=old.model,effort=old.effort,max_calls=old.max_calls,max_seconds=old.max_seconds,
        max_response_bytes=old.max_response_bytes,final_capable=True)
    assert registry.public_status(registered["handle"])["status"] == "registered"
    assert _verify(registry, combined, packet) == combined.authority_sha256
    with registry._transaction(False) as db:
        assert db.execute("SELECT authority FROM authorities").fetchall() == [(encoded,)]
    with pytest.raises(ValueError, match="already has prospective authority"):
        _verify(registry, replace(combined, draft_id=old.draft_id), packet)


def _register_prior_v1(registry, authority, overlap):
    intake, _, final = registry._ledgers()
    combined = authority.receipt.source
    # Identical dictionary/normalization metadata is not itself identity
    # overlap. Distinct publishers can legitimately use the same schema.
    source = ApprovedSource("synthetic:prior-family", "synthetic:prior-edition", ("synthetic:prior-alias",),
        "https://example.invalid/prior.csv", combined.descriptor_sha256, combined.normalization_sha256)
    held, dev, aliases = sha256(b"unrelated held"), sha256(b"unrelated dev"), ()
    if overlap == "prior_held_alias":
        aliases = (authority.development_sha256,)
    elif overlap == "prior_dev":
        dev = authority.holdout_sha256
    elif overlap == "combined_held_alias":
        held = sha256(b"reviewed alternative")
    receipt = intake.commit(source, intake.reserve(source), retrieved_locator=source.locator,
        raw_sha256=held, normalized_sha256=held, custody_artifact_sha256=authority.receipt.custody_artifact_sha256)
    custody = CustodyContext(final, source.family, source.edition, source.aliases, aliases)
    return registry.register(receipt=receipt,custody=custody,draft_id="8"*32,project_id="9"*32,
        upload_sha256=dev,development_sha256=dev,approved_scope_sha256=authority.approved_scope_sha256,
        model=authority.model,effort=authority.effort,max_calls=24,max_seconds=1800,max_response_bytes=100_000,
        final_capable=True)


@pytest.mark.parametrize("overlap", ["prior_held_alias","prior_dev","combined_held_alias"])
def test_prior_registered_but_unused_authority_identity_blocks_fresh_validation(tmp_path, overlap):
    registry, authority, packet = _case(tmp_path)
    registered = _register_prior_v1(registry, authority, overlap)
    assert registry.public_status(registered["handle"])["status"] == "registered"
    with pytest.raises(ValueError, match="existing host authority"):
        _verify(registry, authority, packet)


def test_unrelated_common_metadata_not_source_overlap_and_prior_record_must_be_canonical(tmp_path):
    registry, authority, packet = _case(tmp_path)
    registered = _register_prior_v1(registry, authority, "metadata_only")
    assert _verify(registry, authority, packet) == authority.authority_sha256
    # Invented corrupt metadata in this disposable store cannot be ignored
    # while deciding whether a new prospective source is independent.
    with registry._transaction(True) as db:
        db.execute("UPDATE authorities SET authority_sha=? WHERE handle=?", ("b"*64,registered["handle"]))
    with pytest.raises(ValueError, match="existing host source authority record"):
        _verify(registry, authority, packet)


def test_invalid_alias_and_identity_combinations_fail_closed(tmp_path):
    _, authority, _ = _case(tmp_path)
    receipt = authority.receipt
    aliases = authority.holdout_alias_digests
    invalid = [
        {"upload_sha256":receipt.raw_sha256}, {"development_sha256":receipt.holdout_sha256},
        {"development_sha256":"b"*64}, {"plan_sha256":"b"*64}, {"role_evidence_sha256":"b"*64},
        {"approved_scope_sha256":"b"*64}, {"confirmation_store_id":authority.intake_store_id},
        {"final_store_id":authority.intake_store_id}, {"draft_id":"invalid"},
        {"holdout_alias_digests":tuple(d for d in aliases if d != receipt.raw_sha256)},
        {"holdout_alias_digests":tuple(d for d in aliases if d != receipt.normalized_sha256)},
        {"holdout_alias_digests":aliases+(receipt.holdout_sha256,)},
        {"holdout_alias_digests":aliases+(authority.development_sha256,)},
        {"holdout_alias_digests":aliases+(receipt.custody_artifact_sha256,)},
        {"holdout_alias_digests":aliases+(aliases[0],)}, {"final_capable":1},
    ]
    for changes in invalid:
        with pytest.raises(ValueError):
            replace(authority, **changes)
    for changes in ({"descriptor_sha256":"b"*64}, {"source_binding_sha256":"b"*64},
                    {"approved_scope_sha256":"b"*64}):
        with pytest.raises(ValueError):
            replace(authority, planning=replace(authority.planning, **changes))


def test_budget_never_resets_and_observed_costs_must_match(tmp_path):
    registry, authority, packet = _case(tmp_path)
    for changes in ({"admission_calls":0}, {"admission_calls":4}, {"admission_calls":True},
                    {"admission_elapsed_seconds":-1}, {"admission_elapsed_seconds":float("nan")},
                    {"admission_elapsed_seconds":10**1000}, {"admission_elapsed_seconds":1741},
                    {"planning":replace(authority.planning,max_calls=2)}):
        with pytest.raises(ValueError):
            replace(authority, **changes)
    for changes in ({"max_calls":25}, {"max_seconds":1801}, {"max_seconds":float("inf")},
                    {"model":"codex-default"}, {"effort":"invented"}, {"max_response_bytes":0}):
        with pytest.raises(ValueError):
            replace(authority.planning, **changes)
    for observations in ({"observed_admission_calls":1}, {"observed_admission_calls":True},
                         {"observed_admission_elapsed_seconds":0}, {"observed_admission_elapsed_seconds":float("nan")}):
        with pytest.raises(ValueError):
            _verify(registry, authority, packet, **observations)
    # A different cost snapshot still needs its actual role ordinal and
    # independently authenticated planning digest.
    with pytest.raises(ValueError):
        _verify(registry, replace(authority,admission_calls=1), packet)
    with pytest.raises(ValueError):
        _verify(registry, authority, packet, expected_planning_authority_sha256="b"*64)


@pytest.mark.parametrize("settings", [{"role_model":"different-model"}, {"role_effort":"high"}])
def test_wrong_requested_role_model_or_effort_cannot_be_authorized(tmp_path, settings):
    registry, authority, wrong_packet = _case(tmp_path, **settings)
    # Even if the intake receipt commits to a structurally valid role
    # response, its actual wire must match the approved planning settings.
    with pytest.raises(ValueError):
        _verify(registry, authority, wrong_packet)


def test_tampered_derivation_or_relay_and_altered_expected_pin_fail(tmp_path):
    registry, authority, packet = _case(tmp_path)
    receipt = authority.receipt
    derivation = replace(receipt.derivation, development_membership_sha256=sha256(b"changed membership"))
    forged = replace(authority, receipt=replace(receipt, derivation=derivation))
    with pytest.raises(ValueError):
        _verify(registry, forged, packet)
    derivation = replace(receipt.derivation, development_sha256=sha256(b"other dev bytes"))
    forged = replace(authority, receipt=replace(receipt, derivation=derivation),
                     upload_sha256=derivation.development_sha256,development_sha256=derivation.development_sha256)
    with pytest.raises(ValueError):
        _verify(registry, forged, packet)
    with pytest.raises(ValueError):
        _verify(registry, authority, packet, expected_authority_sha256="b"*64)
    changed = dict(packet)
    response = json.loads(changed["response_json"])
    response["raw_response"] = json.dumps(propose(seed=876))
    changed["response_json"] = canonical_json(response)
    with pytest.raises(ValueError):
        _verify(registry, authority, changed)
    with pytest.raises(ValueError):
        _verify(registry, authority, packet, accepted_goal="Different scope.")


@pytest.mark.parametrize("phase", [1, 2])
@pytest.mark.parametrize("overlap", ["family", "alias", "whole_raw", "whole_normalized", "dev", "holdout", "known_alias"])
def test_prior_evaluation_family_or_any_known_content_identity_blocks_fresh_validation(tmp_path, phase, overlap):
    registry, authority, packet = _case(tmp_path)
    receipt = authority.receipt
    family, aliases, held = "synthetic:other-family", (), sha256(b"unrelated body")
    if overlap == "family":
        family = receipt.source.family
    elif overlap == "alias":
        aliases = receipt.source.aliases
    else:
        held = {"whole_raw":receipt.raw_sha256, "whole_normalized":receipt.normalized_sha256,
                "dev":authority.development_sha256, "holdout":authority.holdout_sha256,
                "known_alias":sha256(b"reviewed alternative")}[overlap]
    frozen = FrozenEvaluation(family, "synthetic:other-edition", aliases, held,
        sha256(b"manifest"),sha256(b"recipe"),sha256(b"candidate"),sha256(b"model"))
    ledger = registry._ledgers()[phase]
    ledger.reserve(frozen)
    with pytest.raises(ValueError, match="Existing evaluation identity"):
        _verify(registry, authority, packet)


def test_pinned_registry_paths_and_strict_v2_serialization(tmp_path):
    registry, authority, packet = _case(tmp_path)
    other_registry, *_ = _stores(tmp_path/"other-stores")
    with pytest.raises(ValueError):
        _verify(other_registry, authority, packet)
    encoded = combined_authority_json(authority)
    doc = json.loads(encoded)
    for invalid in (
        " " + encoded,
        canonical_json({**doc,"schema_version":"prospective-assessment-host.v1"}).decode(),
        canonical_json({key:value for key,value in doc.items() if key!="schema_version"}).decode(),
        canonical_json({**doc,"admission_calls":True}).decode(),
        canonical_json({**doc,"unexpected":"value"}).decode(),
        canonical_json({**doc,"planning":{**doc["planning"],"schema_version":"unknown"}}).decode(),
        canonical_json({**doc,"receipt":{**doc["receipt"],"extra_receipt_field":"invalid"}}).decode(),
        canonical_json({**doc,"holdout_alias_digests":list(reversed(doc["holdout_alias_digests"]))}).decode(),
        encoded[:-1] + ',"schema_version":"prospective-combined-assessment-host.v2"}',
    ):
        with pytest.raises(ValueError):
            combined_authority_from_json(invalid)
