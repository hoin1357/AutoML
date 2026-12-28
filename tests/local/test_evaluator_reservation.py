"""Synthetic metadata only. Nothing in this suite downloads or opens evaluation data."""
from dataclasses import replace
from hashlib import sha256
import multiprocessing
import os
import sqlite3

import pytest

from harness.evaluator_reservation import CustodyLedger, FrozenEvaluation, LedgerState


def _sha(s):
    return sha256(s.encode()).hexdigest()


def _frozen():
    return FrozenEvaluation("example:family", "edition-1", ("mirror:b", "publisher:a"),
                            *map(_sha, ("holdout", "manifest", "recipe", "candidate", "model")), (_sha("canonical-holdout"),))


def _race(path, pin, ready, start, out):
    store = CustodyLedger(path, pin)
    ready.put(1)
    if not start.wait(15):
        raise RuntimeError("race barrier timed out")
    try:
        attempt = store.reserve(_frozen())
    except ValueError as exc:
        out.put(("rejected", str(exc)))
    else:
        out.put(("winner", attempt))


def _crash(path, pin):
    CustodyLedger(path, pin).reserve(_frozen())
    os._exit(77)  # Sudden termination after reservation, before any evaluation.


def test_only_winning_process_can_spend_and_result_is_immutable(tmp_path):
    path = tmp_path / "judge #1.sqlite"
    store = CustodyLedger.initialize(path)
    frozen = _frozen()
    assert store.state(frozen) == LedgerState("unattempted")
    ctx = multiprocessing.get_context("spawn")
    ready, start, out = ctx.Queue(), ctx.Event(), ctx.Queue()
    workers = [ctx.Process(target=_race, args=(path, store.store_id, ready, start, out)) for _ in range(4)]
    try:
        for p in workers:
            p.start()
        for _ in workers:
            assert ready.get(timeout=20) == 1
        start.set()
        results = [out.get(timeout=20) for _ in workers]
        for p in workers:
            p.join(10)
            assert p.exitcode == 0
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join(5)
    winners = [value for kind, value in results if kind == "winner"]
    assert len(winners) == 1
    assert all("already spent" in v for k, v in results if k == "rejected")
    other = CustodyLedger(path, store.store_id)
    assert other.state(frozen) == LedgerState("reserved")
    with pytest.raises(ValueError, match="matching reservation"):
        other.finish(frozen, "wrong-attempt", result_sha256=_sha("score"))
    state = other.finish(frozen, winners[0], result_sha256=_sha("official-receipt"))
    assert state == LedgerState("committed", _sha("official-receipt"))
    assert store.finish(frozen, winners[0], result_sha256=_sha("official-receipt")) == state
    with pytest.raises(ValueError, match="cannot change"):
        store.finish(frozen, winners[0], result_sha256=_sha("replacement-score"))
    with pytest.raises(ValueError, match="already spent"):
        other.reserve(frozen)


def test_process_death_burns_reservation_without_registering_a_score(tmp_path):
    path = tmp_path / "ledger.sqlite"
    store = CustodyLedger.initialize(path)
    p = multiprocessing.get_context("spawn").Process(target=_crash, args=(path, store.store_id))
    p.start()
    p.join(20)
    assert p.exitcode == 77
    restarted = CustodyLedger(path, store.store_id)
    assert restarted.state(_frozen()) == LedgerState("reserved")  # Unknown outcome, no committed result.
    with pytest.raises(ValueError, match="already spent"):
        restarted.reserve(_frozen())


def test_known_failure_closes_without_a_score_and_alias_conflicts_are_atomic(tmp_path):
    store = CustodyLedger.initialize(tmp_path / "store.sqlite")
    f = _frozen()
    attempt = store.reserve(f)
    assert store.finish(f, attempt) == LedgerState("closed_without_result")
    assert store.finish(f, attempt) == LedgerState("closed_without_result")
    with pytest.raises(ValueError, match="cannot change"):
        store.finish(f, attempt, result_sha256=_sha("later"))
    with pytest.raises(ValueError, match="already spent"):
        store.reserve(replace(f, aliases=tuple(reversed(f.aliases))))
    for alternate in (replace(f, edition="later"), replace(f, model_sha256=_sha("other model")),
                      replace(f, recipe_sha256=_sha("other recipe")), replace(f, aliases=()),
                      replace(f, family="mirror:b", aliases=("invented",), holdout_sha256=_sha("other")),
                      replace(f, family="unrelated", aliases=()),
                      replace(f, family="unrelated", aliases=(), holdout_sha256=_sha("canonical-holdout"),
                              holdout_alias_digests=())):
        with pytest.raises(ValueError, match="conflict"):
            store.reserve(alternate)
    # Failed alias collision must not reserve previously unused family or alias.
    other = replace(f, family="unrelated", aliases=("invented",), holdout_sha256=_sha("distinct"), holdout_alias_digests=())
    assert store.state(other) == LedgerState("unattempted")
    store.reserve(other)


def test_explicit_init_and_pinned_existing_db_only(tmp_path):
    path = tmp_path / "ledger.sqlite"
    missing = CustodyLedger(path, "0"*32)
    with pytest.raises(sqlite3.OperationalError):
        missing.reserve(_frozen())
    assert not path.exists()
    store = CustodyLedger.initialize(path)
    with pytest.raises(FileExistsError):
        CustodyLedger.initialize(path)
    with pytest.raises(ValueError, match="identity/version"):
        missing.state(_frozen())
    path.rename(tmp_path / "original.sqlite")
    replacement = CustodyLedger.initialize(path)
    assert replacement.store_id != store.store_id
    with pytest.raises(ValueError, match="identity/version"):
        store.reserve(_frozen())
    empty = tmp_path / "empty.sqlite"
    empty.touch()
    with pytest.raises(FileExistsError):
        CustodyLedger.initialize(empty)
    with pytest.raises(sqlite3.DatabaseError):
        CustodyLedger(empty, store.store_id).reserve(_frozen())


def test_partial_alias_record_blocks_read_and_writes(tmp_path):
    store = CustodyLedger.initialize(tmp_path / "db")
    attempt = store.reserve(_frozen())
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM aliases WHERE key='id:mirror:b'")
    for op in (store.state, store.reserve, lambda f: store.finish(f, attempt)):
        with pytest.raises(ValueError, match="conflict"):
            op(_frozen())


def test_transaction_rolls_back_every_alias_on_write_error(tmp_path):
    store = CustodyLedger.initialize(tmp_path / "db")
    with sqlite3.connect(store.path) as db:
        db.execute("""CREATE TRIGGER injected_failure BEFORE INSERT ON aliases
                   WHEN NEW.key='id:publisher:a' BEGIN SELECT RAISE(ABORT,'injected write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        store.reserve(_frozen())
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM aliases").fetchone()[0] == 0
    assert store.state(_frozen()) == LedgerState("unattempted")


def _crash_mid_transaction(path, pin):
    store = CustodyLedger(path, pin)
    connect = store._connect

    def instrumented_connection():
        db = connect()
        # Simulate process death after the attempt row and several aliases
        # exist inside the write transaction, still before permission returns.
        def trace(sql):
            if sql.startswith("INSERT INTO aliases") and "'id:publisher:a'" in sql:
                os._exit(78)

        db.set_trace_callback(trace)
        return db

    store._connect = instrumented_connection
    store.reserve(_frozen())


def test_crash_before_commit_never_publishes_a_partial_reservation(tmp_path):
    store = CustodyLedger.initialize(tmp_path / "db")
    p = multiprocessing.get_context("spawn").Process(
        target=_crash_mid_transaction, args=(store.path, store.store_id))
    p.start()
    p.join(20)
    assert p.exitcode == 78
    reopened = CustodyLedger(store.path, store.store_id)
    assert reopened.state(_frozen()) == LedgerState("unattempted")
    reopened.reserve(_frozen())
    assert store.state(_frozen()) == LedgerState("reserved")
