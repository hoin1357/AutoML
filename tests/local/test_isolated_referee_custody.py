"""Real referee entrypoint with a synthetic frozen run and separate pinned registry."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sqlite3
import json

import pytest

from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import kitchen, referee
from test_living_ontology_lifecycle import frozen_runs, _frozen_predictions
from test_independent_study_evidence import study


@pytest.fixture
def context(tmp_path, monkeypatch):
    ledger = CustodyLedger.initialize(tmp_path / "isolated.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", ledger.store_id)
    return CustodyContext(ledger, "synthetic:family", "synthetic:edition", ("synthetic:alternate",))


def _binding(run, context):
    ticket, files, recipe, *_ = referee._verified_holdout_run(run, False)
    return referee._isolated_ticket(ticket, files, recipe, context)


def _fail(*args, **kwargs):
    raise AssertionError("Unexpected score, inference, or protected read")


def test_reservations_precede_single_read_and_alias_replays_cannot_score(frozen_runs, context, monkeypatch):
    run, held, _ = frozen_runs("isolated", 20, bias=1)
    other, other_held, _ = frozen_runs("different-bytes", 25, bias=2)
    ticket, (ledger, bound) = _binding(run, context)
    reads = []
    read_bytes = Path.read_bytes

    def guard(path):
        if path in (held, other_held):
            assert path == held
            assert ledger.state(bound) == LedgerState("reserved")
            assert ticket.state(None) == {"status": "pending", "seal": ticket.seal, "forward_binding": None}
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    receipt = referee.freeze_and_evaluate_holdout(run, held, isolated_custody=context)
    assert receipt["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert receipt["metrics"]["mae"] == 1
    assert receipt["seal"] == ticket.seal
    encoded = json.dumps(receipt)
    assert all(value not in encoded for value in (context.family, context.edition, *context.aliases,
                                                 ledger.store_id, str(ledger.path)))
    assert ledger.state(bound) == LedgerState("committed", sha256((run / "holdout.json").read_bytes()).hexdigest())
    assert reads == [held]
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _fail)
    monkeypatch.setattr(referee, "_score_holdout", _fail)
    aliased = replace(context, family=context.aliases[0], aliases=(), edition="another-edition")
    with pytest.raises(ValueError, match="conflict"):
        referee.freeze_and_evaluate_holdout(other, other_held, isolated_custody=aliased)
    with pytest.raises(ValueError, match="already been claimed"):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=context)
    with pytest.raises(ValueError, match="required by this deployment"):
        referee.recover_holdout_receipt(run)
    # The saved custody seal also blocks inadvertent legacy recovery on this
    # local registry, even in a process without the deployment setting.
    with monkeypatch.context() as m:
        m.delenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID")
        with pytest.raises(ValueError, match="already been claimed"):
            referee.recover_holdout_receipt(run)
    assert reads == [held]


def test_reservation_survives_failure_between_stores_without_opening_input(frozen_runs, context, monkeypatch, tmp_path):
    run, held, _ = frozen_runs("interrupted", 20, bias=1)
    ticket, (ledger, bound) = _binding(run, context)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    read_bytes = Path.read_bytes

    def guard(path):
        if path == held:
            return _fail()
        return read_bytes(path)

    def fail_legacy_reserve(*args):
        assert ledger.state(bound) == LedgerState("reserved")
        raise OSError("legacy reservation interrupted")

    monkeypatch.setattr(Path, "read_bytes", guard)
    with monkeypatch.context() as m:
        m.setattr(referee.HoldoutTicket, "reserve", fail_legacy_reserve)
        with pytest.raises(OSError, match="legacy reservation interrupted"):
            referee.freeze_and_evaluate_holdout(run, held, isolated_custody=context)
    assert ledger.state(bound) == LedgerState("reserved")
    assert not ticket.claim_path.exists()
    assert not (run / "holdout.json").exists()

    monkeypatch.setattr(kitchen, "predict_frozen_batches", _fail)
    monkeypatch.setattr(referee, "_score_holdout", _fail)
    restarted = replace(context, ledger=CustodyLedger(ledger.path, ledger.store_id))
    for attempt in (
        lambda: referee.freeze_and_evaluate_holdout(run, held, isolated_custody=restarted),
        lambda: referee.recover_holdout_receipt(run, isolated_custody=restarted),
    ):
        with pytest.raises(referee.ReservedWithoutScoreReceipt, match="reservation is spent"):
            attempt()
    with pytest.raises(ValueError, match="required by this deployment"):
        referee.freeze_and_evaluate_holdout(run, held)
    assert not ticket.claim_path.exists()


@pytest.mark.parametrize("interruption", ["before_custody_commit", "before_legacy_commit"])
def test_completed_checkpoint_recovery_only_publishes_verified_result(
        frozen_runs, context, monkeypatch, interruption):
    run, held, _ = frozen_runs("recoverable", 20, bias=1)
    ticket, (ledger, bound) = _binding(run, context)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)

    def crash(*args, **kwargs):
        raise OSError("publication interrupted")

    with monkeypatch.context() as m:
        if interruption == "before_custody_commit":
            m.setattr(CustodyLedger, "_commit_verified_receipt", crash)
        else:
            m.setattr(referee.HoldoutTicket, "commit", crash)
        with pytest.raises(OSError, match="publication interrupted"):
            referee.freeze_and_evaluate_holdout(run, held, isolated_custody=context)
    saved = (ticket.checkpoint / "holdout.json").read_bytes()
    digest = sha256(saved).hexdigest()
    expected = (LedgerState("reserved") if interruption == "before_custody_commit"
                else LedgerState("committed", digest))
    assert ledger.state(bound) == expected
    assert ticket.state(None)["status"] == "pending"
    if interruption == "before_custody_commit":
        assert not (run / "holdout.json").exists()
    else:
        (run / "holdout.json").unlink()
    held.unlink()
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _fail)
    monkeypatch.setattr(referee, "_score_holdout", _fail)
    restarted = replace(context, ledger=CustodyLedger(ledger.path, ledger.store_id))
    receipt = referee.recover_holdout_receipt(run, isolated_custody=restarted)
    assert receipt["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert ledger.state(bound) == LedgerState("committed", digest)
    assert ticket.state(None)["status"] == "committed"
    assert (run / "holdout.json").read_bytes() == (run / "evaluation.json").read_bytes() == saved
    assert referee.recover_holdout_receipt(run, isolated_custody=restarted) == receipt
    with pytest.raises(ValueError, match="already been claimed"):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=restarted)


def test_missing_store_and_wrong_pin_never_fall_back_to_legacy(frozen_runs, context, monkeypatch, tmp_path):
    run, held, _ = frozen_runs("unusable-store", 20, bias=1)
    ticket, (ledger, bound) = _binding(run, context)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _fail)
    missing = replace(context, ledger=CustodyLedger(tmp_path / "not-provisioned", ledger.store_id))
    with pytest.raises(sqlite3.OperationalError):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=missing)
    assert not missing.ledger.path.exists()
    wrong = replace(context, ledger=CustodyLedger(ledger.path, "1" * 32))
    with pytest.raises(ValueError, match="deployment store pin"):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=wrong)
    replacement = CustodyLedger.initialize(tmp_path / "replacement.sqlite")
    wrong_db = replace(context, ledger=CustodyLedger(replacement.path, ledger.store_id))
    with pytest.raises(ValueError, match="identity/version"):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=wrong_db)
    assert replacement.state(bound) == LedgerState("unattempted")
    assert ledger.state(bound) == LedgerState("unattempted")
    assert not ticket.claim_path.exists()


def test_legacy_behavior_and_seal_remain_unchanged_without_explicit_mode(frozen_runs, monkeypatch):
    monkeypatch.delenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", raising=False)
    run, held, _ = frozen_runs("legacy", 20, bias=1)
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _frozen_predictions)
    receipt = referee.freeze_and_evaluate_holdout(run, held)
    assert receipt["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert "custody_binding_sha256" not in receipt["seal"]
    assert referee.recover_holdout_receipt(run) == receipt

def test_isolated_rule_freeze_and_score_use_real_app_code(study, context, tmp_path):
    # Actual rule fitting and adjudication on invented rows, no predictor mock.
    document, development, held = study
    run = tmp_path / "rule"
    recommendation = referee.evaluate_search_rules(document, development)
    referee.freeze_search_rule(document, development, run, expected_recommendation=recommendation)
    ticket, files, recipe, *_ = referee._verified_holdout_run(run, True)
    ticket, (ledger, bound) = referee._isolated_ticket(ticket, files, recipe, context)
    result = referee.freeze_and_evaluate_holdout(run, held, approve_rule=True, isolated_custody=context)
    assert result["status"] == "OFFICIAL_HOLDOUT_SCORED"
    assert ticket.seal["custody_binding_sha256"] == result["seal"]["custody_binding_sha256"]
    assert bound.holdout_alias_digests == ("2" * 64,)
    assert ledger.state(bound) == LedgerState("committed", sha256((run / "holdout.json").read_bytes()).hexdigest())
    assert referee.recover_holdout_receipt(run, approve_rule=True, isolated_custody=context) == result


@pytest.mark.parametrize("release", ["release_error_examples", "release_regression_holdout_rows"])
def test_isolated_mode_rejects_row_release_before_any_reservation(frozen_runs, context, monkeypatch, release):
    run, held, _ = frozen_runs("row-release", 20, bias=1, recipe_overrides={release: True})
    monkeypatch.setattr(kitchen, "predict_frozen_batches", _fail)
    with pytest.raises(ValueError, match="aggregate-only"):
        referee.freeze_and_evaluate_holdout(run, held, isolated_custody=context)
    with sqlite3.connect(context.ledger.path) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (0,)
    assert not list((referee._ledger() / "holdouts").glob("*.json"))
