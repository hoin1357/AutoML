"""Synthetic-only tests for the host's developmental, not official, source registry."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import sqlite3
from threading import Barrier

import pytest

from harness.grouped_source_ledger import (
    canonical_source_identity, require_grouped_official_freshness, reserve_grouped_source,
)


HEADER = "machine,lot,response\n"
ROWS = ["west,01,3.125", "east,2,9", "west,01,3.125", "east,8,17"]
POLICY = hashlib.sha256(b"static-v1-seed-123").hexdigest()
APPROVAL = hashlib.sha256(b"synthetic-approved-target-response-v1").hexdigest()


def csv_source(root, name, rows=ROWS, header=HEADER):
    path = root / name
    path.write_bytes((header + "\n".join(rows) + "\n").encode())
    return path


def register(root, identity, **kwargs):
    plan = {"group_columns": ["machine", "lot"], "split_policy_sha256": POLICY, "approval_sha256": APPROVAL}
    return reserve_grouped_source(root, identity, **(plan | kwargs))


def test_source_aliases_are_not_another_ticket(tmp_path):
    a = canonical_source_identity(csv_source(tmp_path, "first.csv"), target_column="response")
    alias = tmp_path / "renamed.csv"
    alias.write_bytes(b'\xef\xbb\xbfresponse,lot,machine\r\n"17.00",8,east\r\n3.12500,1,west\r\n9e0,2,east\r\n3.125,01,west\r\n')
    b = canonical_source_identity(alias, target_column="response")
    assert a.source_sha256 == b.source_sha256 and a.raw_sha256 != b.raw_sha256
    assert a.row_count == 4 and a.columns == ("lot", "machine", "response")
    root = tmp_path / "registry"
    assert register(root, a).resumed is False
    assert register(root, a).resumed is True
    with pytest.raises(ValueError, match="already_bound"):
        register(root, b)


def test_parquet_matches_csv_but_does_not_resume(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    csv = csv_source(tmp_path, "source.csv")
    p = tmp_path / "source.parquet"
    pq.write_table(pa.table({"response": [9.0, 17.0, 3.125, 3.125],
                             "machine": ["east", "east", "west", "west"], "lot": [2, 8, 1, 1]}), p)
    ids = [canonical_source_identity(src, target_column="response") for src in (csv, p)]
    assert ids[0].source_sha256 == ids[1].source_sha256
    register(tmp_path, ids[0])
    with pytest.raises(ValueError, match="already_bound"):
        register(tmp_path, ids[1])


@pytest.mark.parametrize("change", ["target", "order", "seed", "receipt"])
def test_repartition_change_or_relabel_cannot_reserve_again(tmp_path, change):
    p = csv_source(tmp_path, "source.csv")
    a = canonical_source_identity(p, target_column="response")
    register(tmp_path, a)
    opts = {}
    if change == "target":
        a = canonical_source_identity(p, target_column="lot")
        opts["group_columns"] = ["machine", "response"]
    elif change == "order":
        opts["group_columns"] = ["lot", "machine"]
    elif change == "seed":
        opts["split_policy_sha256"] = "2" * 64
    else:
        opts["approval_sha256"] = "3" * 64
    with pytest.raises(ValueError, match="already_bound"):
        register(tmp_path, a, **opts)


def test_partial_overlap_rolls_back_whole_claim(tmp_path):
    base = canonical_source_identity(csv_source(tmp_path, "a.csv"), target_column="response")
    register(tmp_path, base)
    shorter = canonical_source_identity(csv_source(tmp_path, "b.csv", ROWS[1:]), target_column="response")
    assert shorter.source_sha256 != base.source_sha256  # multiplicity retained
    with pytest.raises(ValueError, match="known_record_overlap"):
        register(tmp_path, shorter)
    partial = canonical_source_identity(csv_source(tmp_path, "c.csv", ["z,37,9", "east,2,9.0"]),
                                        target_column="response")
    with pytest.raises(ValueError, match="known_record_overlap"):
        register(tmp_path, partial)
    new = canonical_source_identity(csv_source(tmp_path, "d.csv", ["z,37,9", "z,39,11"]),
                                    target_column="response")
    assert not register(tmp_path, new).resumed
    with sqlite3.connect(tmp_path / "grouped-development-v1" / "sources.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM plans").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM members").fetchone() == (5,)


@pytest.mark.parametrize("kind", ["same_source", "overlap", "identical"])
def test_concurrent_writers_are_serialized_without_silent_repair(tmp_path, kind):
    a = canonical_source_identity(csv_source(tmp_path, "a.csv"), target_column="response")
    b = a if kind != "overlap" else canonical_source_identity(
        csv_source(tmp_path, "b.csv", ["east,2.0,9", "other,99,25"]), target_column="response")
    barrier = Barrier(2)

    def writer(pair):
        identity, policy = pair
        barrier.wait(timeout=10)
        try:
            return "resumed" if register(tmp_path, identity, split_policy_sha256=policy).resumed else "reserved"
        except ValueError as e:
            return str(e)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(writer, [(a, POLICY), (b, POLICY if kind == "identical" else "3" * 64)]))
    assert results.count("reserved") == 1
    assert {"same_source": "grouped_source_already_bound", "overlap": "grouped_source_known_record_overlap",
            "identical": "resumed"}[kind] in results


def test_fresh_empty_local_registry_cannot_authorize_official_or_rewrite_legacy(tmp_path):
    root = tmp_path / "registry"
    paths = [root / stage / ("a" * 64 + ".json") for stage in ("preregistrations", "confirmations", "holdouts")]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"legacy receipt preserved verbatim")
    a = canonical_source_identity(csv_source(tmp_path, "case.csv"), target_column="response")
    assert register(root, a).resumed is False
    with pytest.raises(ValueError, match="grouped_source_freshness_unverified"):
        require_grouped_official_freshness()
    assert all(path.read_bytes() == b"legacy receipt preserved verbatim" for path in paths)


def test_digest_contract_validation_and_incomplete_registry_fail_closed(tmp_path):
    p = csv_source(tmp_path, "case.csv")
    a = canonical_source_identity(p, target_column="response", expected_raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="digest_changed"):
        canonical_source_identity(p, target_column="response", expected_raw_sha256="f" * 64)
    for opts in ({"group_columns": ["machine", "response"]}, {"group_columns": ["machine", "machine"]},
                 {"group_columns": ["machine", "absent"]}, {"split_policy_sha256": "bad"}):
        with pytest.raises(ValueError, match="plan_invalid"):
            register(tmp_path, a, **opts)
    register(tmp_path, a)
    with sqlite3.connect(tmp_path / "grouped-development-v1" / "sources.sqlite3") as db:
        db.execute("DELETE FROM members")
    with pytest.raises(ValueError, match="registry_inconsistent"):
        register(tmp_path, a)


def test_unreadable_shapes_declined_without_ledger_write(tmp_path):
    for content in [b"", b"machine,lot,lot,response\na,2,2,9\n",
                    b"machine,lot,response\na,2\n", b"machine,lot,response\n"]:
        p = tmp_path / "bad.csv"
        p.write_bytes(content)
        with pytest.raises(ValueError):
            canonical_source_identity(p, target_column="response")
    assert not (tmp_path / "grouped-development-v1").exists()

def _race_process(path, ledger, policy, barrier, results):
    try:
        identity = canonical_source_identity(path, target_column="response")
        barrier.wait(timeout=30)
        winner = register(ledger, identity, split_policy_sha256=policy)
        results.put("resumed" if winner.resumed else "reserved")
    except ValueError as e:
        results.put(str(e))


def test_two_processes_cannot_claim_conflicting_plans(tmp_path):
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    barrier, results = ctx.Barrier(2), ctx.Queue()
    source = csv_source(tmp_path, "source.csv")
    children = [ctx.Process(target=_race_process, args=(source, tmp_path, d * 64, barrier, results))
                for d in ("a", "b")]
    for child in children:
        child.start()
    try:
        assert sorted(results.get(timeout=45) for _ in children) == ["grouped_source_already_bound", "reserved"]
        for child in children:
            child.join(timeout=10)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(timeout=5)
        results.close()
        results.join_thread()


def test_equal_typed_time_and_precision_without_rounding(tmp_path):
    header = "machine,lot,response\n"
    same_a = csv_source(tmp_path, "a.csv", ["2026-12-01 02:00:00+02:00,1234567890123456789012345678901,4"], header)
    same_b = csv_source(tmp_path, "b.csv", ["2026-12-01T00:00Z,1234567890123456789012345678901.0,4.00"], header)
    changed = csv_source(tmp_path, "c.csv", ["2026-12-01T00:00Z,1234567890123456789012345678902.0,4.00"], header)
    a, b, c = (canonical_source_identity(x, target_column="response") for x in [same_a, same_b, changed])
    assert a.source_sha256 == b.source_sha256 != c.source_sha256