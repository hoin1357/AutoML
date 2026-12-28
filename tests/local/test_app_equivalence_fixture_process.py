"""Real hardened child/pipe, original host/roles, invented CSV and fresh directory only."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import csv
from dataclasses import asdict, fields, replace
from hashlib import sha256
import io
import pickle
import sys
from threading import Event

import pytest

from harness.broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
from harness.contracts.common import canonical_json
from harness.equivalence_fixture_authority import (
    EquivalenceFixtureHostPins, EquivalenceFixtureHostSession, EquivalenceFixtureIntakePermit,
)
from harness.model_lab import app_equivalence_fixture_process as p
from test_equivalence_fixture_planning_transport import RoleDriver, arrange

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires a hardened Linux child")


def _csv(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["sensor", "switch", "result"])
    writer.writerows(rows)
    return out.getvalue().encode()


def _arrange(directory, *, rows=None, pin=None, stop=None, existing=False):
    args, outer, inner = arrange()
    # Exact lexical tuples, two different results per tuple. A quoted line
    # break is one field in one logical record, not two observations.
    if rows is None:
        rows = [[f"{g//4}", ("1", "1.0", ' ,\r\n"', "1 ")[g%4], f"outcome-{g}-{rep}"]
                for rep in range(2) for g in range(96)]
    data = _csv(rows)
    if not existing:
        directory.mkdir(mode=0o700)
        srcfile = directory / "source.fixture.csv"
        srcfile.write_bytes(data)
        srcfile.chmod(0o600)
    planner = EquivalenceFixturePlanningSession(**args, cancelled=None if stop is None else stop.is_set)
    digest = sha256(data).hexdigest() if pin is None else pin
    pins = EquivalenceFixtureHostPins("1"*32, "2"*32, args["scope"].planning_sha256, digest)
    host = EquivalenceFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256,
        planning_session=planner, private_fixture_dir=directory)
    binding = planner.run(RoleDriver(outer, inner))
    permit = host.prepare_intake(expected_binding_sha256=binding.binding_sha256)
    params = dict(intake_permit=permit, source=args["source"], binding=binding, expected_binding_sha256=binding.binding_sha256,
        expected_source_sha256=digest, private_fixture_dir=directory, deadline_monotonic=planner.deadline_monotonic)
    return rows, params, host


def _oracle(rows, lock):
    # Independent assignment from the documented domain/rank, never a partition
    # helper or a self-supplied projection pin. Role chose reversed physical order.
    def key(row):
        return row[1], row[0]
    def sorted_keys(keys, seed, domain):
        prefix = canonical_json({"schema_version":"equivalence-unit-rank.v1", "domain":domain,
                "source_binding_sha256":lock.source_binding_sha256, "seed":seed}) + b"\0"
        def rank(k):
            token = sha256(canonical_json(k)).digest()
            return sha256(prefix+token).digest(), token
        return sorted(set(keys), key=rank)
    o, i = lock.outer_plan, lock.inner_plan
    ordered = sorted_keys(map(key, rows), o.seed, "outer_holdout")
    dev = ordered[len(ordered)*o.fraction_numerator//o.fraction_denominator:]
    ranked = sorted_keys(dev, i.confirmation_seed, "inner_confirmation")
    search = sorted_keys(ranked[len(ranked)*i.confirmation_numerator//i.confirmation_denominator:],
                         i.search_seed, "search_folds")
    retained = [row for row in rows if key(row) in set(search)]
    folds = []
    for f in range(i.n_splits):
        valid = set(search[f::i.n_splits])
        folds.append((tuple(n for n, row in enumerate(retained) if key(row) not in valid),
                      tuple(n for n, row in enumerate(retained) if key(row) in valid)))
    return _csv(retained), folds


def test_search_only_child_exact_bytes_folds_and_release_identity(tmp_path, monkeypatch):
    directory = tmp_path/"private"
    rows, params, host = _arrange(directory)
    lock = params["binding"]
    # Spawn imports the child afresh. No body reader runs in the app parent.
    monkeypatch.setattr(p, "_read_body", lambda *_: pytest.fail("parent opened invented source"))
    session = p.SyntheticEquivalenceFixtureSession(**params)
    release = session.acquire()
    commit = session.verify_returned_release(release)
    expected, folds = _oracle(rows, lock)
    assert {f.name for f in fields(release)} == {"search_view","commitment"}
    assert {f.name for f in fields(release.search_view)} == {"schema_version","scope","source_binding_sha256",
        "descriptor_sha256","outer_plan_sha256","inner_plan_sha256","outer_derivation_sha256",
        "inner_role_evidence_sha256","search_csv","folds"}
    assert release.search_view.search_csv == expected
    assert [(f.train_indices, f.validation_indices) for f in release.search_view.folds] == folds
    assert commit is release.commitment
    assert commit.body_sha256 == params["expected_source_sha256"]
    assert commit.source_binding_sha256 == lock.source_binding_sha256
    assert commit.descriptor_sha256 == lock.descriptor.descriptor_sha256
    assert commit.outer_plan_sha256 == lock.outer_plan.plan_sha256
    assert commit.inner_plan_sha256 == lock.inner_plan.plan_sha256
    assert commit.outer_role_evidence_sha256 == lock.outer_role_evidence_sha256
    assert commit.inner_role_evidence_sha256 == lock.inner_role_evidence_sha256
    assert commit.search_projection_sha256 == release.search_view.projection_sha256
    assert all(type(v) is str and len(bytes.fromhex(v)) == 32 for v in asdict(commit).values())
    assert host.issue(evaluator_session=session, release=release).official_action_authorized is False
    assert sorted(f.name for f in directory.iterdir()) == [p._SPENT,"source.fixture.csv"]
    assert (directory/p._SPENT).read_bytes() == b""
    with pytest.raises(p.EquivalenceFixtureProcessRejected, match="unverified_delivery"):
        session.verify_returned_release(replace(release))
    with pytest.raises(p.EquivalenceFixtureProcessRejected, match="session_spent"):
        session.acquire()
    with pytest.raises(TypeError): pickle.dumps(release)
    # A mutated field cannot supply its own expected pin, even when the
    # private release object itself is unchanged.
    object.__setattr__(release.search_view, "search_csv", expected+b"unverified")
    with pytest.raises(p.EquivalenceFixtureProcessRejected, match="unverified_delivery"):
        session.verify_returned_release(release)


@pytest.mark.parametrize("case", ["missing", "bad-body-pin", "wrong-file-type", "not-private", "too-few-groups"])
def test_failed_or_uncertain_reads_stay_spent(tmp_path, case):
    directory = tmp_path/"private"
    rows = [["only","one",str(i)] for i in range(100)] if case == "too-few-groups" else None
    _, params, _ = _arrange(directory, rows=rows, pin="c"*64 if case == "bad-body-pin" else None)
    src = directory/"source.fixture.csv"
    if case == "missing": src.rename(directory/"unused")
    if case == "wrong-file-type":
        src.rename(directory/"unused"); src.symlink_to(directory/"unused")
    if case == "not-private": src.chmod(0o644)
    s = p.SyntheticEquivalenceFixtureSession(**params)
    with pytest.raises(p.EquivalenceFixtureProcessRejected) as error:
        s.acquire()
    assert "outcome-" not in str(error.value) and str(directory) not in str(error.value)
    assert (directory/p._SPENT).is_file()
    with pytest.raises(p.EquivalenceFixtureProcessRejected): s.acquire()
    # Fresh independent host is NOT a way to reopen a spent fixture directory.
    _, new, _ = _arrange(directory, existing=True)
    with pytest.raises(p.EquivalenceFixtureProcessRejected): p.SyntheticEquivalenceFixtureSession(**new).acquire()


@pytest.mark.parametrize("case", ["fake-permit", "copy-binding", "different-directory", "cancelled"])
def test_no_child_launch_without_right_original_live_pins(tmp_path, monkeypatch, case):
    directory = tmp_path/"private"
    stop = Event()
    _, params, _ = _arrange(directory, stop=stop)
    if case == "fake-permit": params["intake_permit"] = EquivalenceFixtureIntakePermit(params["intake_permit"]._host)
    if case == "copy-binding": params["binding"] = copy(params["binding"])
    if case == "different-directory": params["private_fixture_dir"] = tmp_path/"unapproved"
    if case == "cancelled": stop.set()
    monkeypatch.setattr(p.multiprocessing, "get_context", lambda *_: pytest.fail("child started"))
    with pytest.raises(p.EquivalenceFixtureProcessRejected): p.SyntheticEquivalenceFixtureSession(**params).acquire()
    assert not (directory/p._SPENT).exists()


def test_two_original_sessions_share_one_host_permit(tmp_path):
    _, params, _ = _arrange(tmp_path/"private")
    def run(_):
        try: return p.SyntheticEquivalenceFixtureSession(**params).acquire().commitment
        except p.EquivalenceFixtureProcessRejected: return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, (1,2)))
    assert sum(isinstance(v,p.EquivalenceReleaseCommitment) for v in results) == 1


def test_stopped_after_reservation_never_delivers_search(tmp_path):
    directory = tmp_path/"private"
    class StopAtReservation:
        def is_set(self): return (directory / p._SPENT).exists()
    _, params, _ = _arrange(directory, stop=StopAtReservation())
    session = p.SyntheticEquivalenceFixtureSession(**params)
    with pytest.raises(p.EquivalenceFixtureProcessRejected, match="cancelled"):
        session.acquire()
    assert (directory/p._SPENT).is_file() and session._release is None
    with pytest.raises(p.EquivalenceFixtureProcessRejected, match="session_spent"):
        session.acquire()
