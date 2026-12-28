"""Invented bytes only; no publisher URL is fetched, no held data opened."""
from dataclasses import replace
from hashlib import sha256
import multiprocessing
import os
import sqlite3

import pytest

from harness.evaluator_reservation import CustodyLedger
from harness.source_intake_reservation import (
    ApprovedSource, IntakeState, SourceIntakeLedger, SourceIntakeReceipt,
)


# Synthetic actual bytes, intentionally different to demonstrate normalization.
RAW = b"x,y\r\n1,2\r\n3,4\r\n"
NORMALIZED = b"x,y\n1,2\n3,4\n"
SEALED = b"synthetic sealed artifact representation"


def _sha(value):
    return sha256(value).hexdigest()


def _source():
    return ApprovedSource("example:family", "edition-1", ("publisher:test", "mirror:alternate"),
                          "https://publisher.example/releases/v1/test.csv",
                          _sha(b"reviewed discovery metadata"), _sha(b"normalization spec v1"))


def _commit(store, source, attempt, *, raw=RAW, normalized=NORMALIZED, artifact=SEALED, locator=None):
    return store.commit(source, attempt, retrieved_locator=source.locator if locator is None else locator,
                        raw_sha256=_sha(raw), normalized_sha256=_sha(normalized),
                        custody_artifact_sha256=_sha(artifact))


def _race(path, pin, source, ready, start, out):
    store = SourceIntakeLedger(path, pin)
    ready.put(1)
    if not start.wait(15):
        raise RuntimeError("race barrier timed out")
    try:
        attempt = store.reserve(source)
    except ValueError as exc:
        out.put(("rejected", str(exc)))
    else:
        out.put(("winner", (source, attempt)))


def _crash_after_read(path, pin, marker):
    store = SourceIntakeLedger(path, pin)
    store.reserve(_source())
    # Represents a protected-body read after reserve, with invented bytes.
    with open(marker, "xb") as stream:
        stream.write(_sha(RAW).encode("ascii"))
        stream.flush()
        os.fsync(stream.fileno())
    os._exit(77)


def _crash_mid_reserve(path, pin):
    store = SourceIntakeLedger(path, pin)
    connect = store._connect

    def instrumented_connection():
        db = connect()

        def trace(sql):
            if sql.startswith("INSERT INTO aliases") and "'id:publisher:test'" in sql:
                os._exit(78)

        db.set_trace_callback(trace)
        return db

    store._connect = instrumented_connection
    store.reserve(_source())


def _crash_after_commit(path, pin, attempt):
    store = SourceIntakeLedger(path, pin)
    connect = store._connect
    calls = 0

    def instrumented_connection():
        nonlocal calls
        calls += 1
        if calls == 2:
            os._exit(79)  # durable commit, receipt readback not yet returned
        return connect()

    store._connect = instrumented_connection
    _commit(store, _source(), attempt)


def test_synthetic_body_is_opened_once_before_verified_receipt(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake #1.sqlite")
    source = _source()
    read_count = 0
    with pytest.raises(ValueError, match="matching source intake reservation"):
        _commit(store, source, "not-reserved")
    assert store.state(source) == IntakeState("unattempted")

    def synthetic_intake():
        nonlocal read_count
        attempt = store.reserve(source)
        assert store.state(source) == IntakeState("reserved")
        read_count += 1
        # Actual invented bytes; artifact durability must be verified by the
        # host before commit, even though this test's object isn't encrypted.
        sealed_path = tmp_path / "sealed-demo.bin"
        with sealed_path.open("xb") as stream:
            stream.write(SEALED)
            stream.flush()
            os.fsync(stream.fileno())
        assert sealed_path.read_bytes() == SEALED
        return attempt, _commit(store, source, attempt, artifact=sealed_path.read_bytes())

    attempt, receipt = synthetic_intake()
    assert isinstance(receipt, SourceIntakeReceipt)
    assert receipt.raw_sha256 == _sha(RAW)
    assert receipt.normalized_sha256 == _sha(NORMALIZED)
    assert receipt.custody_artifact_sha256 == _sha(SEALED)
    assert receipt.source.binding_sha256 == source.binding_sha256
    assert store.state(source) == IntakeState("committed", receipt)

    reopened = SourceIntakeLedger(store.path, store.store_id)
    assert reopened.verify_receipt(receipt) == receipt.receipt_sha256
    assert _commit(reopened, source, attempt) == receipt  # metadata replay only
    with pytest.raises(ValueError, match="already spent"):
        synthetic_intake()
    assert read_count == 1
    with pytest.raises(ValueError, match="cannot change"):
        _commit(reopened, source, attempt, artifact=b"replacement")
    with pytest.raises(ValueError, match="cannot change"):
        reopened.close_without_receipt(source, attempt)
    with pytest.raises(ValueError, match="matching committed"):
        reopened.verify_receipt(replace(receipt, normalized_sha256=_sha(b"other")))
    # Different schema/identity, not official evaluation authority.
    final_store = CustodyLedger.initialize(tmp_path / "final.sqlite")
    with pytest.raises(ValueError, match="matching committed"):
        SourceIntakeLedger(final_store.path, final_store.store_id).verify_receipt(receipt)
    with pytest.raises(sqlite3.DatabaseError):
        SourceIntakeLedger(final_store.path, store.store_id).verify_receipt(receipt)


def test_alias_and_locator_reservation_is_cross_process_and_atomic(tmp_path):
    path = tmp_path / "intake.sqlite"
    store = SourceIntakeLedger.initialize(path)
    source = _source()
    alternatives = [
        source, source,
        replace(source, family="mirror:alternate", aliases=()),
        replace(source, family="other-family", aliases=()),  # same reviewed locator
    ]
    ctx = multiprocessing.get_context("spawn")
    ready, start, out = ctx.Queue(), ctx.Event(), ctx.Queue()
    workers = [ctx.Process(target=_race, args=(path, store.store_id, item, ready, start, out))
               for item in alternatives]
    try:
        for worker in workers:
            worker.start()
        for _ in workers:
            assert ready.get(timeout=20) == 1
        start.set()
        outcomes = [out.get(timeout=20) for _ in workers]
        for worker in workers:
            worker.join(10)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    winners = [data for kind, data in outcomes if kind == "winner"]
    assert len(winners) == 1
    approved, attempt = winners[0]
    assert store.state(approved) == IntakeState("reserved")
    assert store.close_without_receipt(approved, attempt) == IntakeState("closed_without_receipt")
    assert store.close_without_receipt(approved, attempt) == IntakeState("closed_without_receipt")
    for item in alternatives:
        with pytest.raises(ValueError, match="spent|conflict"):
            store.reserve(item)
    with pytest.raises(ValueError, match="cannot change"):
        _commit(store, approved, attempt)


def test_every_identity_binding_is_exact_and_no_partial_alias_is_spent(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    attempt = store.reserve(source)
    for alternate in (
        replace(source, edition="edition-2"),
        replace(source, aliases=()),
        replace(source, locator="https://publisher.example/other.csv"),
        replace(source, descriptor_sha256=_sha(b"new approval")),
        replace(source, normalization_sha256=_sha(b"new transform")),
        replace(source, family="other", aliases=("publisher:test", "previously-unused")),
        replace(source, family="other", aliases=("previously-unused",)),
    ):
        with pytest.raises(ValueError, match="conflict"):
            store.reserve(alternate)
    assert store.state(replace(source, aliases=tuple(reversed(source.aliases)))) == IntakeState("reserved")
    with pytest.raises(ValueError, match="Retrieved locator"):
        _commit(store, source, attempt, locator="https://other.example/redirect.csv")
    assert store.state(source) == IntakeState("reserved")
    unused = replace(source, family="other", aliases=("previously-unused",),
                     locator="https://publisher.example/release-2.csv")
    assert store.state(unused) == IntakeState("unattempted")
    store.reserve(unused)


@pytest.mark.parametrize("raw,normalized", [
    (RAW, b"other normalized"), (b"other raw", NORMALIZED),
    (NORMALIZED, b"other normalized"), (b"other raw", RAW),
])
def test_unknown_alias_duplicate_content_cannot_create_second_receipt(tmp_path, raw, normalized):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    receipt = _commit(store, source, store.reserve(source))
    other = replace(source, family="previously unknown", aliases=(),
                    locator="https://unrelated.example/other.csv")
    # Previously unknown alias can only be identified after bytes arrive.
    # Its intake is burned; it must not become another scoring receipt.
    attempt = store.reserve(other)
    with pytest.raises(ValueError, match="already admitted"):
        _commit(store, other, attempt, raw=raw, normalized=normalized)
    assert store.state(other) == IntakeState("closed_without_receipt")
    with pytest.raises(ValueError, match="already spent"):
        store.reserve(other)
    with pytest.raises(ValueError, match="cannot change"):
        _commit(store, other, attempt, raw=b"new bytes", normalized=b"new normalized")
    assert store.verify_receipt(receipt) == receipt.receipt_sha256


def test_identity_normalization_accepts_same_raw_and_normalized_hash(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    receipt = _commit(store, source, store.reserve(source), normalized=RAW)
    assert receipt.raw_sha256 == receipt.normalized_sha256
    assert store.verify_receipt(receipt) == receipt.receipt_sha256


def test_process_crash_after_open_spends_without_receipt(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    marker = tmp_path / "read-once"
    process = multiprocessing.get_context("spawn").Process(target=_crash_after_read,
                                                             args=(store.path, store.store_id, marker))
    process.start()
    process.join(20)
    assert process.exitcode == 77
    assert marker.read_text() == _sha(RAW)
    reopened = SourceIntakeLedger(store.path, store.store_id)
    assert reopened.state(_source()) == IntakeState("reserved")
    with pytest.raises(ValueError, match="already spent"):
        reopened.reserve(_source())


def test_crash_before_reservation_commit_never_opens_body_or_leaves_partial_alias(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    process = multiprocessing.get_context("spawn").Process(target=_crash_mid_reserve,
                                                             args=(store.path, store.store_id))
    process.start()
    process.join(20)
    assert process.exitcode == 78
    assert store.state(_source()) == IntakeState("unattempted")
    # The prior process died before atomically acquiring a read permit.
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM aliases").fetchone() == (0,)
    store.reserve(_source())


def test_crash_after_commit_recovers_receipt_without_retrieval(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    attempt = store.reserve(source)
    process = multiprocessing.get_context("spawn").Process(target=_crash_after_commit,
                                                             args=(store.path, store.store_id, attempt))
    process.start()
    process.join(20)
    assert process.exitcode == 79
    reopened = SourceIntakeLedger(store.path, store.store_id)
    receipt = reopened.state(source).receipt
    assert receipt == SourceIntakeReceipt(source, store.store_id, attempt, _sha(RAW),
                                           _sha(NORMALIZED), _sha(SEALED))
    assert reopened.verify_receipt(receipt) == receipt.receipt_sha256
    with pytest.raises(ValueError, match="already spent"):
        reopened.reserve(source)


def test_commit_failure_rolls_back_content_index_but_intake_stays_spent(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    attempt = store.reserve(source)
    with sqlite3.connect(store.path) as db:
        db.execute("""CREATE TRIGGER injected_failure BEFORE UPDATE ON intakes
                   WHEN NEW.status='committed' BEGIN SELECT RAISE(ABORT,'injected write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        _commit(store, source, attempt)
    assert store.state(source) == IntakeState("reserved")
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM content").fetchone() == (0,)
    with pytest.raises(ValueError, match="already spent"):
        store.reserve(source)


def test_pinned_existing_source_store_only(tmp_path):
    path = tmp_path / "intake"
    missing = SourceIntakeLedger(path, "0" * 32)
    with pytest.raises(sqlite3.OperationalError):
        missing.reserve(_source())
    assert not path.exists()
    store = SourceIntakeLedger.initialize(path)
    with pytest.raises(FileExistsError):
        SourceIntakeLedger.initialize(path)
    with pytest.raises(ValueError, match="identity/version"):
        missing.state(_source())
    path.rename(tmp_path / "old")
    replacement = SourceIntakeLedger.initialize(path)
    assert replacement.store_id != store.store_id
    with pytest.raises(ValueError, match="identity/version"):
        store.reserve(_source())
    path = tmp_path / "empty"
    path.touch()
    with pytest.raises(FileExistsError):
        SourceIntakeLedger.initialize(path)
    with pytest.raises(sqlite3.DatabaseError):
        SourceIntakeLedger(path, store.store_id).reserve(_source())


def test_corruption_of_alias_or_content_index_fails_closed(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    receipt = _commit(store, source, store.reserve(source))
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM content WHERE digest=?", (receipt.normalized_sha256,))
    with pytest.raises(ValueError, match="content index conflict"):
        store.verify_receipt(receipt)
    with pytest.raises(ValueError, match="content index conflict"):
        store.reserve(source)
    with sqlite3.connect(store.path) as db:
        db.execute("DELETE FROM aliases WHERE key='id:publisher:test'")
    with pytest.raises(ValueError, match="descriptor conflict"):
        store.state(source)


@pytest.mark.parametrize("locator", [
    "http://publisher.example/test", "https://user:pass@publisher.example/test",
    "https://publisher.example/test?token=secret", "https://publisher.example/test#fragment",
    "https://PUBLISHER.example/test", "https://publisher.example/../test",
    "https://publisher.example:443/test", "https://publisher.example/te\\st",
])
def test_narrow_exact_https_locator(locator):
    with pytest.raises(ValueError, match="canonical public HTTPS"):
        replace(_source(), locator=locator)


def test_invalid_digest_or_wrong_attempt_never_commits(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path / "intake")
    source = _source()
    attempt = store.reserve(source)
    with pytest.raises(ValueError, match="matching source intake reservation"):
        _commit(store, source, "incorrect")
    with pytest.raises(ValueError, match="actual lowercase SHA-256"):
        store.commit(source, attempt, retrieved_locator=source.locator, raw_sha256="unknown",
                     normalized_sha256=_sha(NORMALIZED), custody_artifact_sha256=_sha(SEALED))
    assert store.state(source) == IntakeState("reserved")
