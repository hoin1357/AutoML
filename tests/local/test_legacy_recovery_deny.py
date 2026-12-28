"""Invented temporary ledgers only: no publisher, durable service or provider."""
from uuid import uuid4

import pytest

from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
from harness.recovery_epoch_guard import RecoveryEpochBinding, install_new_epoch_exclusions
from harness.source_intake_reservation import SourceIntakeLedger
from harness.model_lab import declarative_source_intake as intake, declarative_judge as judge
from harness.model_lab import declarative_sealed_receiver as receiver, referee
from test_recovery_epoch_guard import M
from test_declarative_source_intake import setup
from test_verified_combined_evaluator import _settled, _host
from test_combined_fixture_custody import _setup as combined_fixture
from test_declarative_judge import _case as judge_case
from test_declarative_sealed_receiver import _case as receiver_case

pytestmark = pytest.mark.local_contract


def _unexpected(*args, **kwargs):
    pytest.fail("legacy protected retrieval, validation or scoring began")


def _mark(ledger, role):
    ids={k:uuid4().hex for k in ("registry_id","intake_id","confirmation_id","final_id")}
    ids[role+"_id"]=ledger.store_id
    binding=RecoveryEpochBinding(M.epoch_id,M.sha256,**ids,engine_sha256="a"*64,dependency_sha256="b"*64)
    install_new_epoch_exclusions(ledger,M,binding=binding,
        expected_manifest_sha256=M.sha256,expected_binding_sha256=binding.sha256)


def _empty(ledger, table):
    with ledger._transaction(False) as db:
        assert db.execute("SELECT count(*) FROM "+table).fetchone()==(0,)


def test_legacy_direct_actual_acquisition_stops_before_reservation_or_get(tmp_path,monkeypatch):
    _,ledger,_,args=setup(tmp_path)
    _mark(ledger,"intake")
    monkeypatch.setattr(intake,"_fetch_exact",_unexpected)
    monkeypatch.setattr(intake,"verify_vault_available",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        intake.acquire_approved_source(**args)
    _empty(ledger,"intakes")
    assert not args["sealed_destination"].exists()


def test_legacy_direct_verified_combined_acquisition_stops_before_get(tmp_path,monkeypatch):
    case,_=_settled(tmp_path,mock_actual=True)
    args=_host(tmp_path,case)
    ledger=args["intake_ledger"]
    _mark(ledger,"intake")
    monkeypatch.setattr(intake,"_fetch_exact",_unexpected)
    monkeypatch.setattr(intake,"verify_combined_prebody_admission",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        intake.acquire_approved_combined_source(**args)
    _empty(ledger,"intakes")
    assert not args["sealed_destination"].exists()


def test_legacy_combined_fixture_uses_same_marked_intake_gate(tmp_path,monkeypatch):
    args=combined_fixture(tmp_path)
    _mark(args["intake_ledger"],"intake")
    monkeypatch.setattr(intake,"verify_vault_available",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        intake.acquire_combined_fixture(**args)
    _empty(args["intake_ledger"],"intakes")


@pytest.mark.parametrize("role",["confirmation","final"])
def test_legacy_judge_c_and_final_stop_before_protected_input(tmp_path,monkeypatch,role):
    _,c,f,cargs,fargs=judge_case(tmp_path,monkeypatch)
    _mark(c if role=="confirmation" else f,role)
    monkeypatch.setattr(judge,"_read_body",_unexpected)
    monkeypatch.setattr(judge,"read_frozen_manifest",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        judge.evaluate_synthetic_confirmation(**cargs)
    with pytest.raises(ValueError,match="Recovery-marked"):
        judge.evaluate_synthetic_holdout(**fargs)
    _empty(c,"attempts")
    _empty(f,"attempts")


def test_legacy_sealed_receiver_stops_before_decryption_or_frozen_check(tmp_path,monkeypatch):
    args,f,_,_=receiver_case(tmp_path,monkeypatch)
    _mark(f,"final")  # genuine invented legacy C already committed on its unmarked store
    monkeypatch.setattr(judge,"_validate_frozen_host",_unexpected)
    monkeypatch.setattr(receiver.vault,"open_committed_source",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        receiver.evaluate_sealed_fixture_final(**args)
    _empty(f,"attempts")
    assert not args["result_path"].exists()


def test_legacy_referee_stops_before_opening_run_or_holdout(tmp_path,monkeypatch):
    f=CustodyLedger.initialize(tmp_path/"final.sqlite")
    _mark(f,"final")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID",f.store_id)
    context=CustodyContext(f,"synthetic:fresh","synthetic:edition")
    monkeypatch.setattr(referee,"_verified_holdout_run",_unexpected)
    with pytest.raises(ValueError,match="Recovery-marked"):
        referee.freeze_and_evaluate_holdout(tmp_path/"run",tmp_path/"held.csv",isolated_custody=context)
    _empty(f,"attempts")


def test_partial_recovery_marker_is_not_legacy(tmp_path):
    for item,cls in enumerate((SourceIntakeLedger,CustodyLedger)):
        ledger=cls.initialize(tmp_path/f"{item}.db")
        require_legacy_unmarked_ledgers(ledger)
        # An incomplete marker is still not a healthy legacy environment.
        with ledger._transaction(True) as db:
            db.execute("CREATE TABLE recovery_incomplete (marker TEXT)")
        with pytest.raises(ValueError,match="Recovery-marked"):
            require_legacy_unmarked_ledgers(ledger)
