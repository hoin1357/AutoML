"""Invented bytes and disposable source ledgers; no publishers or scoring."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import multiprocessing
import os
import sqlite3

import pytest

from harness.source_intake_reservation import (
    ApprovedSource, CombinedDerivation, CombinedIntakeState, CombinedSourceIntakeReceipt,
    IntakeState, SourceIntakeLedger, SourceIntakeReceipt,
)


def _sha(value):
    return sha256(value).hexdigest()


def _plan():
    return {"plan_sha256": _sha(b"invented explicit split plan"),
            "role_evidence_sha256": _sha(b"invented role evidence")}


def _source(name="one"):
    return ApprovedSource(f"synthetic:family-{name}", "synthetic:edition-1", (f"synthetic:alias-{name}",),
                          f"https://example.invalid/{name}.csv", _sha(b"invented descriptor"),
                          _sha(b"invented normalization"))


def _bodies(offset=0, *, raw_crlf=True):
    rows = [f"{i+offset},{2*i+offset}\n".encode() for i in range(4)]
    header = b"x,y\n"
    full = header + b"".join(rows)
    return {"raw": full.replace(b"\n", b"\r\n") if raw_crlf else full, "full": full,
            "development": header+b"".join(rows[:2]), "holdout": header+b"".join(rows[2:])}


def _derivation(bodies=None, *, plan=None):
    bodies = _bodies() if bodies is None else bodies
    return CombinedDerivation(full_normalized_sha256=_sha(bodies["full"]),
        development_sha256=_sha(bodies["development"]), holdout_sha256=_sha(bodies["holdout"]),
        full_rows=4, development_rows=2, holdout_rows=2,
        development_membership_sha256=_sha(b"[0,1]"), holdout_membership_sha256=_sha(b"[2,3]"),
        **(_plan() if plan is None else plan))


def _commit(store, source, attempt, *, bodies=None, derivation=None, **changes):
    bodies = _bodies() if bodies is None else bodies
    derivation = _derivation(bodies) if derivation is None else derivation
    return store.commit_combined(source, attempt, **(dict(retrieved_locator=source.locator,
        raw_sha256=_sha(bodies["raw"]), normalized_sha256=_sha(bodies["full"]),
        custody_artifact_sha256=_sha(b"invented ciphertext representation"),
        derivation=derivation) | changes))


def _legacy_commit(store, source, attempt, body):
    return store.commit(source, attempt, retrieved_locator=source.locator,
        raw_sha256=_sha(body), normalized_sha256=_sha(body),
        custody_artifact_sha256=_sha(b"invented separated ciphertext"))


def _identity_and_schema(path):
    with sqlite3.connect(path) as db:
        return (db.execute("SELECT * FROM source_intake_identity").fetchall(),
                db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall())


def _row(path, source):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT * FROM intakes WHERE family=?", (source.family,)).fetchone()


def test_combined_receipt_exact_plan_and_all_digests_without_changing_legacy_schema(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    shape = _identity_and_schema(store.path)
    legacy = _source("legacy")
    old = _legacy_commit(store, legacy, store.reserve(legacy), b"x,y\n100,101\n")
    old_binding = _row(store.path, legacy)
    old_json = json.dumps(asdict(old), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    old_digest = _sha(("source-intake-receipt-v1\0"+old_json).encode())
    assert old.receipt_sha256 == old_digest
    assert old_binding[1] == json.dumps(asdict(legacy), sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    source = _source()
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("unattempted")
    attempt = store.reserve_combined(source, **_plan())
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("reserved")
    reservation = json.loads(_row(store.path, source)[1])
    assert reservation == {"schema_version":"combined-intake-binding.v1", "source":json.loads(json.dumps(asdict(source))),
        **_plan(), "derivation":None}
    bodies = _bodies()
    new = _commit(store, source, attempt, bodies=bodies)
    assert type(new) is CombinedSourceIntakeReceipt and not isinstance(new, SourceIntakeReceipt)
    assert new.raw_sha256 == _sha(bodies["raw"])
    assert new.normalized_sha256 == _sha(bodies["full"])
    assert new.holdout_sha256 == _sha(bodies["holdout"]) != new.normalized_sha256
    assert new.derivation.development_sha256 == _sha(bodies["development"])
    assert new.derivation == _derivation(bodies)
    assert new.receipt_sha256 == _sha(("source-intake-receipt-v2\0"+
        json.dumps(asdict(new), sort_keys=True, ensure_ascii=False, separators=(",", ":"))).encode())
    committed = json.loads(_row(store.path, source)[1])
    assert committed == {**reservation, "derivation":asdict(new.derivation)}
    with sqlite3.connect(store.path) as db:
        assert {row[0] for row in db.execute("SELECT digest FROM content WHERE family=?", (source.family,))} == {
            _sha(body) for body in bodies.values()}
    reopened = SourceIntakeLedger(store.path, store.store_id)
    assert reopened.verify_combined_receipt(new) == new.receipt_sha256
    assert reopened.state_combined(source, **_plan()) == CombinedIntakeState("committed", new)
    assert _commit(reopened, source, attempt, bodies=bodies) == new  # exact metadata replay only
    assert reopened.state(legacy) == IntakeState("committed", old)
    assert reopened.verify_receipt(old) == old_digest
    assert _row(store.path, legacy) == old_binding
    assert _identity_and_schema(store.path) == shape


def test_identity_normalization_raw_equals_full_allowed_but_slices_remain_distinct(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    bodies = _bodies(raw_crlf=False)
    new = _commit(store, source, store.reserve_combined(source, **_plan()), bodies=bodies)
    assert new.raw_sha256 == new.normalized_sha256
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM content WHERE family=?", (source.family,)).fetchone() == (3,)
    assert store.verify_combined_receipt(new) == new.receipt_sha256


def test_plan_evidence_exact_and_mode_locks_are_bidirectional(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    legacy = _source("legacy")
    first = store.reserve(legacy)
    for action in (lambda:store.reserve_combined(legacy, **_plan()),
                   lambda:store.state_combined(legacy, **_plan()),
                   lambda:_commit(store, legacy, first),
                   lambda:store.close_combined_without_receipt(legacy, first, **_plan())):
        with pytest.raises(ValueError):
            action()
    assert store.state(legacy) == IntakeState("reserved")

    attempt = store.reserve_combined(source, **_plan())
    for changes in ({"plan_sha256":_sha(b"different plan")}, {"role_evidence_sha256":_sha(b"different evidence")}):
        other = _plan() | changes
        for action in (lambda:store.state_combined(source, **other),
                       lambda:store.reserve_combined(source, **other),
                       lambda:store.close_combined_without_receipt(source, attempt, **other),
                       lambda:_commit(store, source, attempt, derivation=_derivation(plan=other))):
            with pytest.raises(ValueError, match="conflict"):
                action()
    for action in (lambda:store.reserve(source), lambda:store.state(source),
                   lambda:store.close_without_receipt(source, attempt),
                   lambda:_legacy_commit(store, source, attempt, b"invented body")):
        with pytest.raises(ValueError):
            action()
    for change in ({"edition":"synthetic:alternate-edition"}, {"aliases":()},
                   {"normalization_sha256":_sha(b"different normalization")},
                   {"descriptor_sha256":_sha(b"different descriptor")},
                   {"locator":"https://example.invalid/different.csv"},
                   {"family":source.aliases[0], "aliases":()},
                   {"family":"synthetic:unknown", "aliases":()}):
        with pytest.raises(ValueError, match="conflict"):
            store.reserve_combined(replace(source, **change), **_plan())
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("reserved")
    combined = _commit(store, source, attempt)
    old = _legacy_commit(store, legacy, first, b"independent invented bytes")
    with pytest.raises(ValueError):
        store.verify_receipt(combined)
    with pytest.raises(ValueError):
        store.verify_combined_receipt(old)
    # Forging a legacy-looking receipt for a v2 record does not bypass tags.
    forged = SourceIntakeReceipt(source, store.store_id, attempt, combined.raw_sha256,
                                 combined.normalized_sha256, combined.custody_artifact_sha256)
    with pytest.raises(ValueError):
        store.verify_receipt(forged)
    for changed in (_derivation(plan={**_plan(), "plan_sha256":_sha(b"changed")}),
                    replace(combined.derivation, development_membership_sha256=_sha(b"[0,2]"))):
        with pytest.raises(ValueError):
            store.verify_combined_receipt(replace(combined, derivation=changed))
    with pytest.raises(ValueError, match="cannot change"):
        _commit(store, source, attempt, derivation=replace(combined.derivation,
            development_membership_sha256=_sha(b"[0,2]")))
    with pytest.raises(ValueError, match="cannot change"):
        store.close_combined_without_receipt(source, attempt, **_plan())
    with pytest.raises(ValueError, match="already spent"):
        store.reserve_combined(source, **_plan())


@pytest.mark.parametrize("direction", ["combined_then_separated", "separated_then_combined"])
@pytest.mark.parametrize("slot", ["raw","full","development","holdout"])
def test_unrecognized_alias_collision_blocks_both_modes_on_every_content_identity(tmp_path, direction, slot):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    combo, separated = _source("combo"), _source("separated")
    bodies = _bodies()
    if direction == "combined_then_separated":
        receipt = _commit(store, combo, store.reserve_combined(combo, **_plan()), bodies=bodies)
        second = store.reserve(separated)
        with pytest.raises(ValueError, match="already admitted"):
            _legacy_commit(store, separated, second, bodies[slot])
        assert store.state(separated) == IntakeState("closed_without_receipt")
        assert store.verify_combined_receipt(receipt) == receipt.receipt_sha256
        with pytest.raises(ValueError, match="already spent"):
            store.reserve(separated)
    else:
        receipt = _legacy_commit(store, separated, store.reserve(separated), bodies[slot])
        second = store.reserve_combined(combo, **_plan())
        with pytest.raises(ValueError, match="already admitted"):
            _commit(store, combo, second, bodies=bodies)
        assert store.state_combined(combo, **_plan()) == CombinedIntakeState("closed_without_receipt")
        assert store.verify_receipt(receipt) == receipt.receipt_sha256
        assert json.loads(_row(store.path, combo)[1])["derivation"] is None
        with pytest.raises(ValueError, match="already spent"):
            store.reserve_combined(combo, **_plan())
    with sqlite3.connect(store.path) as db:
        # Collision did not partly write digests for the failed family.
        spent = separated if direction == "combined_then_separated" else combo
        assert db.execute("SELECT COUNT(*) FROM content WHERE family=?", (spent.family,)).fetchone() == (0,)


def test_original_dev_slice_cannot_become_new_combined_publisher_source(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source, renamed = _source("original"), _source("unknown-alias")
    bodies = _bodies()
    first = _commit(store, source, store.reserve_combined(source, **_plan()), bodies=bodies)
    # Repack the first source's actual DEV as a new complete publisher body.
    # It now has two data records and two newly derived one-record slices.
    new_bodies = {"raw":bodies["development"], "full":bodies["development"],
                  "development":b"x,y\n0,0\n", "holdout":b"x,y\n1,2\n"}
    derivation = replace(_derivation(new_bodies), full_rows=2, development_rows=1, holdout_rows=1,
        development_membership_sha256=_sha(b"[0]"), holdout_membership_sha256=_sha(b"[1]"))
    second = store.reserve_combined(renamed, **_plan())
    with pytest.raises(ValueError, match="already admitted"):
        _commit(store, renamed, second, bodies=new_bodies, derivation=derivation)
    assert store.state_combined(renamed, **_plan()) == CombinedIntakeState("closed_without_receipt")
    assert store.verify_combined_receipt(first) == first.receipt_sha256


def _race(path, pin, mode, source, ready, start, output):
    store = SourceIntakeLedger(path, pin)
    ready.put(1)
    if not start.wait(15):
        raise RuntimeError("race barrier timed out")
    try:
        attempt = store.reserve_combined(source, **_plan()) if mode == "combined" else store.reserve(source)
    except ValueError:
        output.put(("rejected", mode, source, None))
    else:
        output.put(("winner", mode, source, attempt))


def test_v1_v2_alias_and_locator_reservation_cross_process_race(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    candidates = [("combined", source), ("combined", source), ("legacy", source),
                  ("legacy", replace(source, family=source.aliases[0], aliases=())),
                  ("combined", replace(source, family="synthetic:other", aliases=()))]
    ctx = multiprocessing.get_context("spawn")
    ready, start, output = ctx.Queue(), ctx.Event(), ctx.Queue()
    processes = [ctx.Process(target=_race, args=(store.path, store.store_id, mode, src, ready, start, output))
                 for mode,src in candidates]
    try:
        for process in processes:
            process.start()
        for _ in processes:
            assert ready.get(timeout=20) == 1
        start.set()
        results = [output.get(timeout=20) for _ in processes]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
    winners = [(mode, item, attempt) for status,mode,item,attempt in results if status=="winner"]
    assert len(winners) == 1
    mode, winner, attempt = winners[0]
    if mode == "combined":
        assert store.close_combined_without_receipt(winner, attempt, **_plan()) == CombinedIntakeState("closed_without_receipt")
    else:
        assert store.close_without_receipt(winner, attempt) == IntakeState("closed_without_receipt")
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM intakes").fetchone() == (1,)
        assert {row[0] for row in db.execute("SELECT key FROM aliases")} == winner._keys()
    for _,candidate in candidates:
        with pytest.raises(ValueError):
            store.reserve(candidate)
        with pytest.raises(ValueError):
            store.reserve_combined(candidate, **_plan())


@pytest.mark.parametrize("change", [
    {"full_rows":5}, {"full_rows":0}, {"holdout_rows":True}, {"development_rows":2.0},
    {"full_rows":50_001, "development_rows":50_000, "holdout_rows":1},
    {"holdout_rows":0,"development_rows":4}, {"holdout_sha256":_sha(_bodies()["development"])},
    {"development_sha256":_sha(_bodies()["full"])},
    {"holdout_membership_sha256":_sha(b"[0,1]")},
    {"plan_sha256":"not-a-digest"}, {"role_evidence_sha256":"A"*64},
])
def test_invalid_derivation_metadata_never_admissible(change):
    with pytest.raises(ValueError):
        replace(_derivation(), **change)


def test_invalid_plan_preflight_and_failed_combined_attempt_spent(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    for invalid in ({"plan_sha256":"bad"}, {"role_evidence_sha256":"bad"}):
        with pytest.raises(ValueError):
            store.reserve_combined(source, **(_plan()|invalid))
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("unattempted")
    attempt = store.reserve_combined(source, **_plan())
    for change in ({"retrieved_locator":"https://example.invalid/redirect"},
                   {"raw_sha256":_sha(_bodies()["holdout"])},
                   {"normalized_sha256":_sha(b"different full")},
                   {"custody_artifact_sha256":"bad"}):
        with pytest.raises(ValueError):
            _commit(store, source, attempt, **change)
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("reserved")
    with pytest.raises(ValueError):
        _commit(store, source, "f"*32)
    with pytest.raises(ValueError, match="already spent"):
        store.reserve_combined(source, **_plan())
    assert store.close_combined_without_receipt(source, attempt, **_plan()) == CombinedIntakeState("closed_without_receipt")
    assert store.close_combined_without_receipt(source, attempt, **_plan()) == CombinedIntakeState("closed_without_receipt")
    with pytest.raises(ValueError, match="cannot change"):
        _commit(store, source, attempt)


def test_uncertain_reserve_readback_never_returns_attempt_or_reopens(tmp_path, monkeypatch):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    connect = store._connect
    count = 0
    def lose_readback():
        nonlocal count
        count += 1
        if count == 2:
            raise sqlite3.OperationalError("invented readback loss")
        return connect()
    monkeypatch.setattr(store, "_connect", lose_readback)
    with pytest.raises(sqlite3.OperationalError):
        store.reserve_combined(source, **_plan())
    reopened = SourceIntakeLedger(store.path, store.store_id)
    assert reopened.state_combined(source, **_plan()) == CombinedIntakeState("reserved")
    with pytest.raises(ValueError, match="already spent"):
        reopened.reserve_combined(source, **_plan())
    with pytest.raises(ValueError):
        reopened.reserve(source)


def _crash_after_combined_commit(path, pin, source, attempt):
    store = SourceIntakeLedger(path, pin)
    connect = store._connect
    calls = 0
    def lose_reply():
        nonlocal calls
        calls += 1
        if calls == 2:
            os._exit(79)
        return connect()
    store._connect = lose_reply
    _commit(store, source, attempt)


def test_postcommit_crash_recovers_only_exact_combined_metadata(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    attempt = store.reserve_combined(source, **_plan())
    process = multiprocessing.get_context("spawn").Process(target=_crash_after_combined_commit,
        args=(store.path, store.store_id, source, attempt))
    process.start()
    process.join(20)
    try:
        assert process.exitcode == 79
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
    reopened = SourceIntakeLedger(store.path, store.store_id)
    receipt = reopened.state_combined(source, **_plan()).receipt
    assert receipt == CombinedSourceIntakeReceipt(source, store.store_id, attempt, _sha(_bodies()["raw"]),
        _sha(_bodies()["full"]), _sha(b"invented ciphertext representation"), _derivation())
    assert reopened.verify_combined_receipt(receipt) == receipt.receipt_sha256
    with pytest.raises(ValueError, match="already spent"):
        reopened.reserve_combined(source, **_plan())
    assert type(receipt.derivation) is CombinedDerivation


def test_atomic_commit_failure_leaves_no_derived_index_or_receipt_and_attempt_spent(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    attempt = store.reserve_combined(source, **_plan())
    with sqlite3.connect(store.path) as db:
        db.execute("""CREATE TRIGGER injected_failure BEFORE UPDATE ON intakes
                    WHEN NEW.status='committed' BEGIN SELECT RAISE(ABORT,'injected write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        _commit(store, source, attempt)
    assert store.state_combined(source, **_plan()) == CombinedIntakeState("reserved")
    assert json.loads(_row(store.path, source)[1])["derivation"] is None
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM content").fetchone() == (0,)
    with pytest.raises(ValueError, match="already spent"):
        store.reserve_combined(source, **_plan())


@pytest.mark.parametrize("corruption", ["missing_index","wrong_hash","legacy_binding","plan","role","derivation",
                                        "noncanonical","duplicate_json","malformed"])
def test_corrupted_combined_tag_bound_metadata_or_index_fails_closed(tmp_path, corruption):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    source = _source()
    receipt = _commit(store, source, store.reserve_combined(source, **_plan()))
    row = _row(store.path, source)
    with sqlite3.connect(store.path) as db:
        if corruption == "missing_index":
            db.execute("DELETE FROM content WHERE digest=?", (receipt.derivation.development_sha256,))
        elif corruption == "wrong_hash":
            db.execute("UPDATE intakes SET normalized=? WHERE family=?", (_sha(b"other"),source.family))
        elif corruption == "legacy_binding":
            # A v1 tag cannot validate while derived content identities remain.
            db.execute("UPDATE intakes SET binding=? WHERE family=?", (
                json.dumps(asdict(source), sort_keys=True, ensure_ascii=False,separators=(",",":")),source.family))
        else:
            doc = json.loads(row[1])
            if corruption in ("plan", "role"):
                doc["plan_sha256" if corruption=="plan" else "role_evidence_sha256"] = _sha(b"changed")
            elif corruption == "derivation":
                doc["derivation"]["holdout_rows"] += 1
            encoded = json.dumps(doc, sort_keys=True, ensure_ascii=False,separators=(",",":"))
            if corruption == "noncanonical":
                encoded = json.dumps(doc, indent=2)
            elif corruption == "duplicate_json":
                encoded = '{"schema_version":"bogus",'+encoded[1:]
            elif corruption == "malformed":
                encoded = "invalid JSON"
            db.execute("UPDATE intakes SET binding=? WHERE family=?", (encoded,source.family))
    for action in (lambda:store.state_combined(source, **_plan()),
                   lambda:store.verify_combined_receipt(receipt),
                   lambda:store.reserve_combined(source, **_plan()),
                   lambda:store.reserve(source)):
        with pytest.raises(ValueError):
            action()


def test_combined_wrong_store_pin_rejected_without_provisioning(tmp_path):
    store = SourceIntakeLedger.initialize(tmp_path/"synthetic.sqlite")
    receipt = _commit(store, _source(), store.reserve_combined(_source(), **_plan()))
    other = SourceIntakeLedger.initialize(tmp_path/"other.sqlite")
    with pytest.raises(ValueError):
        other.verify_combined_receipt(receipt)
    with pytest.raises(ValueError, match="identity/version"):
        SourceIntakeLedger(store.path, other.store_id).state_combined(_source(), **_plan())
    missing = SourceIntakeLedger(tmp_path/"missing.sqlite", store.store_id)
    with pytest.raises(sqlite3.OperationalError):
        missing.reserve_combined(_source(), **_plan())
    assert not missing.path.exists()
