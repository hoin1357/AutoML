"""Prospective registry tests with invented source metadata; never open/score a source."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import sqlite3

import pytest

from harness._artifact_io import sha256
from harness.assessment_host import AssessmentHostRegistry, AssessmentStartRef
from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger


def _source(intake, final, name="first"):
    raw = f"invented sealed raw fixture {name}".encode()
    normalized = f"invented sealed normalized fixture {name}".encode()
    artifact = f"invented sealed ciphertext fixture {name}".encode()
    source = ApprovedSource(f"synthetic:family-{name}", f"synthetic:edition-{name}",
        (f"synthetic:alias-{name}",), f"https://example.test/{name}.data",
        sha256(f"synthetic descriptor {name}".encode()), sha256(b"invented normalization"))
    attempt = intake.reserve(source)
    receipt = intake.commit(source, attempt, retrieved_locator=source.locator, raw_sha256=sha256(raw),
                            normalized_sha256=sha256(normalized), custody_artifact_sha256=sha256(artifact))
    custody = CustodyContext(final, source.family, source.edition, source.aliases, (receipt.raw_sha256,))
    return receipt, custody


def _fixture(tmp_path, *, different_development=False):
    tmp_path.chmod(0o700)
    intake = SourceIntakeLedger.initialize(tmp_path / "intake.sqlite")
    confirmation = CustodyLedger.initialize(tmp_path / "confirmation.sqlite")
    final = CustodyLedger.initialize(tmp_path / "final.sqlite")
    stores = dict(intake_ledger=intake, confirmation_ledger=confirmation, final_ledger=final)
    registry = AssessmentHostRegistry.initialize(tmp_path / "host.sqlite", **stores)
    receipt, custody = _source(intake, final)
    upload = b"x,outcome\n1,3\n2,5\n"
    development = b"x,outcome\n1,3\n2,5\n3,7\n" if different_development else upload
    registration = dict(receipt=receipt, custody=custody, draft_id="a"*32, project_id="a"*32,
        upload_sha256=sha256(upload), development_sha256=sha256(development),
        approved_scope_sha256=sha256(b"actual synthetic host-approved scope"),
        model="gpt-6.2-astra", effort="ultra", max_calls=24, max_seconds=1800,
        max_response_bytes=100_000, final_capable=True)
    claim = dict(draft_id=registration["draft_id"], project_id=registration["project_id"], upload_bytes=upload,
                 development_bytes=development, approved_scope_sha256=registration["approved_scope_sha256"])
    return registry, stores, registration, claim


def test_registry_private_projection_and_one_claim_survives_restart(tmp_path, monkeypatch):
    registry, stores, registration, claim = _fixture(tmp_path)
    # Register and claim read committed metadata only; no acquisition,
    # private source open or model/score operation may occur.
    from harness.model_lab import declarative_source_intake, declarative_source_vault, declarative_judge
    def fail(*a, **k):
        pytest.fail("No source retrieval or scoring is authorized by the registry")
    monkeypatch.setattr(declarative_source_intake, "_fetch_exact", fail)
    monkeypatch.setattr(declarative_source_vault, "open_committed_source", fail)
    monkeypatch.setattr(declarative_judge, "evaluate_synthetic_holdout", fail)
    public = registry.register(**registration)
    handle = public["handle"]
    assert len(handle) == 64 and set(public) == {"handle", "status", "capabilities"}
    assert public["status"] == "registered"
    encoded = json.dumps(public)
    for banned in (registration["receipt"].source.locator, registration["receipt"].source.family,
                   registration["receipt"].receipt_sha256, registration["receipt"].normalized_sha256,
                   registration["receipt"].custody_artifact_sha256, registration["approved_scope_sha256"],
                   registration["upload_sha256"], registration["draft_id"], stores["final_ledger"].store_id,
                   str(tmp_path)):
        assert banned not in encoded
    assert public["capabilities"]["official_evaluation_authorized"] is False
    assert public["capabilities"]["final_capable"] is True
    ticket = registry.claim(handle, **claim)
    assert ticket.authority.receipt == registration["receipt"] and ticket.custody == registration["custody"]
    assert ticket.authority.approved_scope_sha256 == registration["approved_scope_sha256"]
    assert ticket.research_settings() == {"model": "gpt-6.2-astra", "reasoning_effort": "ultra", "max_calls": 24,
        "max_seconds": 1800, "max_response_bytes": 100_000, "assessment_authority_sha256": ticket.authority_sha256}
    assert registry.public_status(handle)["status"] == "claimed"
    # A subsequent launch failure does not reset the claim; reopen exact store.
    reopened = AssessmentHostRegistry(registry.path, registry.store_id, **stores)
    with pytest.raises(ValueError, match="already spent"):
        reopened.claim(handle, **claim)
    with pytest.raises(ValueError):
        reopened.register(**registration)
    assert reopened.public_status(handle)["status"] == "claimed"


@pytest.mark.parametrize("replacement", [
    {"draft_id": "b"*32}, {"project_id": "b"*32}, {"upload_bytes": b"different"},
    {"development_bytes": b"different"}, {"approved_scope_sha256": "b"*64},
])
def test_wrong_route_bytes_or_scope_cannot_claim(tmp_path, replacement):
    registry, _, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    with pytest.raises(ValueError, match="exact authorized"):
        registry.claim(handle, **{**claim, **replacement})
    assert registry.public_status(handle)["status"] == "registered"
    registry.claim(handle, **claim)


def test_transformed_development_must_also_match_exact_digest(tmp_path):
    registry, _, registration, claim = _fixture(tmp_path, different_development=True)
    handle = registry.register(**registration)["handle"]
    with pytest.raises(ValueError):
        registry.claim(handle, **{**claim, "development_bytes": None})
    ticket = registry.claim(handle, **claim)
    assert ticket.authority.upload_sha256 != ticket.authority.development_sha256


@pytest.mark.parametrize("bad", [
    {"model": "sk-sensitive"}, {"model": "codex-default"}, {"effort": "arbitrary"},
    {"max_calls": 25}, {"max_calls": True}, {"max_seconds": 1801}, {"max_seconds": float("nan")},
    {"max_response_bytes": 2_000_001}, {"final_capable": "yes"}, {"approved_scope_sha256": "missing"},
])
def test_host_cannot_register_unbounded_or_implicit_research_settings(tmp_path, bad):
    registry, _, registration, _ = _fixture(tmp_path)
    with pytest.raises(ValueError):
        registry.register(**{**registration, **bad})


def test_no_reissue_same_source_or_cross_reuse_draft_project(tmp_path):
    registry, stores, registration, _ = _fixture(tmp_path)
    registry.register(**registration)
    with pytest.raises(ValueError):
        registry.register(**{**registration, "draft_id": "b"*32, "project_id": "c"*32})
    receipt, custody = _source(stores["intake_ledger"], stores["final_ledger"], "other")
    with pytest.raises(ValueError, match="Draft or project"):
        registry.register(**{**registration, "draft_id": "b"*32, "project_id": registration["draft_id"],
                             "receipt": receipt, "custody": custody})


def test_sealed_source_alias_and_exact_upload_overlap_denied(tmp_path):
    registry, _, registration, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="identities"):
        registry.register(**{**registration, "custody": replace(registration["custody"], holdout_alias_digests=())})
    for value in (registration["receipt"].raw_sha256, registration["receipt"].normalized_sha256,
                  registration["receipt"].custody_artifact_sha256):
        with pytest.raises(ValueError, match="overlaps"):
            registry.register(**{**registration, "development_sha256": value})


def test_forged_receipt_not_registered(tmp_path):
    registry, _, registration, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="committed source intake receipt"):
        registry.register(**{**registration, "receipt": replace(registration["receipt"],
            custody_artifact_sha256="b"*64)})


def test_current_store_identity_verified_again_at_claim(tmp_path):
    registry, stores, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    with sqlite3.connect(stores["final_ledger"].path) as db:
        db.execute("UPDATE identity SET id=?", ("0"*32,))
    with pytest.raises(ValueError, match="identity/version"):
        registry.claim(handle, **claim)
    # No successful validation/launch has committed.
    assert registry.public_status(handle)["status"] == "registered"


def test_committed_source_receipt_verified_again_at_claim(tmp_path):
    registry, stores, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    with sqlite3.connect(stores["intake_ledger"].path) as db:
        db.execute("UPDATE intakes SET artifact=?", ("0"*64,))
    with pytest.raises(ValueError, match="committed source intake receipt"):
        registry.claim(handle, **claim)


def test_already_spent_family_cannot_get_prospective_launch(tmp_path):
    registry, stores, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    receipt = registration["receipt"]
    store = stores["final_ledger"]
    frozen = FrozenEvaluation(receipt.source.family, receipt.source.edition, receipt.source.aliases,
        receipt.normalized_sha256, sha256(b"synthetic frozen manifest"), sha256(b"synthetic recipe"),
        sha256(b"synthetic candidate"), sha256(b"synthetic artifact"), (receipt.raw_sha256,))
    store.reserve(frozen)
    with pytest.raises(ValueError, match="Existing evaluation claim"):
        registry.claim(handle, **claim)


def test_unknown_or_inactive_handle_never_returns_private_state(tmp_path):
    registry, _, registration, claim = _fixture(tmp_path)
    public = registry.register(**{**registration, "final_capable": False})
    assert public["capabilities"]["final_capable"] is False
    with pytest.raises(ValueError):
        registry.public_status("0"*64)
    ticket = registry.claim(public["handle"], **claim)
    assert ticket.authority.final_capable is False
    assert "official_evaluation_authorized" not in ticket.research_settings()


def test_concurrent_claim_only_one_survives(tmp_path):
    registry, _, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    def try_claim():
        try:
            return registry.claim(handle, **claim)
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: try_claim(), range(2)))
    assert sum(r is not None for r in results) == 1


def test_uncertain_post_commit_validation_consumes_handle(tmp_path, monkeypatch):
    registry, _, registration, claim = _fixture(tmp_path)
    handle = registry.register(**registration)["handle"]
    current = registry._current
    calls = []
    def after_commit(authorized):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("synthetic postcommit uncertainty")
        return current(authorized)
    monkeypatch.setattr(registry, "_current", after_commit)
    with pytest.raises(ValueError, match="postcommit uncertainty"):
        registry.claim(handle, **claim)
    assert registry.public_status(handle)["status"] == "claimed"
    with pytest.raises(ValueError, match="already spent"):
        registry.claim(handle, **claim)


def test_registry_cannot_open_with_another_store_or_reset(tmp_path):
    registry, stores, registration, claim = _fixture(tmp_path)
    public = registry.register(**registration)
    moved = CustodyLedger.initialize(tmp_path / "alternate.sqlite")
    wrong = AssessmentHostRegistry(registry.path, registry.store_id, **{**stores, "final_ledger": moved})
    with pytest.raises(ValueError, match="configuration differs"):
        wrong.claim(public["handle"], **claim)
    with pytest.raises(FileExistsError):
        AssessmentHostRegistry.initialize(registry.path, **stores)


def test_browser_ref_carries_only_the_opaque_handle():
    assert AssessmentStartRef.model_validate({"handle": "a"*64}).model_dump() == {"handle": "a"*64}
    for field in ("approved_scope_sha256", "model", "effort", "final_capable", "gate", "source", "url",
                  "path", "key", "receipt", "store_id"):
        with pytest.raises(ValueError):
            AssessmentStartRef.model_validate({"handle": "a"*64, field: "untrusted"})
    with pytest.raises(ValueError):
        AssessmentStartRef.model_validate({"handle": "not-a-handle"})
