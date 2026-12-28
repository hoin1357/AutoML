"""Dependency/storage failure must not spend a one-use source intake."""
import secrets
import pytest
from harness.model_lab import declarative_source_intake as intake
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger


@pytest.mark.parametrize("component",["verify_vault_available","_preflight_destination"])
def test_preflight_failure_does_not_reserve_or_read(tmp_path,monkeypatch,component):
    plan=intake.NormalizationPlan("csv_header",("x","y"),expected_rows=2)
    source=ApprovedSource("fixture:family","fixture:edition",(),"https://example.invalid/body","a"*64,plan.digest)
    ledger=SourceIntakeLedger.initialize(tmp_path/"intake.db")
    folder=tmp_path/"private";folder.mkdir(mode=0o700)
    def fail(*a,**k): raise RuntimeError("synthetic unavailable dependency or destination")
    monkeypatch.setattr(intake,component,fail)
    if component=="_preflight_destination":monkeypatch.setattr(intake,"verify_vault_available",lambda key:None)
    monkeypatch.setattr(intake,"_fetch_exact",lambda *a:pytest.fail("No held body"))
    with pytest.raises(RuntimeError): intake.acquire_approved_source(source=source,pinned_source_binding_sha256=source.binding_sha256,normalization=plan,
        intake_ledger=ledger,pinned_store_id=ledger.store_id,approved_publisher_host="example.invalid",evaluator_key=secrets.token_bytes(32),sealed_destination=folder/"sealed")
    assert ledger.state(source).status=="unattempted"
