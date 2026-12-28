"""Real spawned process, invented source fixture, temporary existing ledger. Never a score."""
from copy import copy
from dataclasses import fields, replace
import hashlib
from concurrent.futures import ThreadPoolExecutor
import pickle
import sqlite3
import sys
from time import monotonic

import pytest

from harness.model_lab import app_bundle_fixture_process as proc
from harness.model_lab.declarative_bundle_custody import prepare_bundle_custody
from harness.source_intake_reservation import SourceIntakeLedger
from test_declarative_bundle_custody import source_contract, zip_bytes
from test_declarative_bundle_bridge import fixture_docs, first

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="A hardened Linux child is required")

class _TestBoundaryProcess(proc._SyntheticBundleFixtureProcess):
    """Only this fixture test double may exercise the raw process primitive."""
    def _authorize(self):
        pass



@pytest.fixture
def host(tmp_path):
    directory=tmp_path/"private"
    directory.mkdir(mode=0o700)
    fixture=directory/"source.fixture.zip"
    fixture.write_bytes(zip_bytes())
    fixture.chmod(0o600)
    ledger=SourceIntakeLedger.initialize(tmp_path/"test-only.sqlite")
    custody=prepare_bundle_custody(**source_contract())
    return dict(custody=custody, expected_custody_sha256=custody.custody_sha256,
        intake_ledger=ledger, pinned_store_id=ledger.store_id, private_fixture_dir=directory,
        deadline_monotonic=monotonic()+60)


def state(host):
    with sqlite3.connect(host["intake_ledger"].path) as db:
        return db.execute("SELECT status FROM intakes").fetchall()


def test_real_child_fixture_host_dev_and_verified_one_shot(tmp_path, host, monkeypatch):
    # Parent's evaluator body reader must never be called. With spawn the child
    # imports a fresh module and is the only process that can invoke the reader.
    monkeypatch.setattr(proc, "_file_body",lambda *args: pytest.fail("parent read source"))
    fixture=host["private_fixture_dir"]/"source.fixture.zip"
    staged=fixture.with_name("pending")
    fixture.rename(staged)
    opened=[]
    def make_available_once_reserved():
        if not opened and state(host)==[("reserved",)]:
            staged.rename(fixture)  # no body is read here
            opened.append(True)
        return False
    session=_TestBoundaryProcess(**host,cancelled=make_available_once_reserved)
    release=session.acquire()
    assert opened==[True]
    assert state(host)==[("committed",)] and len(list(host["private_fixture_dir"].glob("sealed-*")))==1
    assert session.verify_returned_release(release) is release.commitment
    assert {f.name for f in fields(release)}=={"development_csv","holdout_sha256","development_rows","commitment"}
    assert release.development_rows==80 and len(release.development_csv.splitlines())==81
    assert len(release.holdout_sha256)==64
    assert release.commitment.development_sha256==hashlib.sha256(release.development_csv).hexdigest()
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unverified_delivery"):
        session.verify_returned_release(replace(release))
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unverified_delivery"):
        copy(session).verify_returned_release(release)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="session_spent"): session.acquire()
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unavailable"):
        _TestBoundaryProcess(**host).acquire()
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unverified_delivery"):
        _TestBoundaryProcess(**host).verify_returned_release(release)


@pytest.mark.parametrize("when", ["reserved", "committed"])
def test_cancelled_or_lost_reply_leaves_durable_lease_spent(host, when):
    # At 'reserved' child cannot open anything until parent consents. At
    # 'committed' the DEV delivery is deliberately lost before acknowledgement.
    def cancel():
        return state(host)==[(when,)]
    session=_TestBoundaryProcess(**host,cancelled=cancel)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="cancelled"):
        session.acquire()
    assert session._delivered_release is None
    status=state(host)
    if when=="reserved":
        assert status in ([("reserved",)], [("closed_without_receipt",)])
        assert not list(host["private_fixture_dir"].glob("sealed-*"))
    else:
        assert status==[("committed",)]
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unavailable"):
        _TestBoundaryProcess(**host).acquire()
    assert state(host)==status


def test_bad_pin_deadline_preflight_and_prelaunch_cancel_do_not_reserve(host):
    for change in (dict(expected_custody_sha256="0"*64),dict(pinned_store_id="0"*32),
                   dict(deadline_monotonic=monotonic()-1),dict(cancelled=lambda: True)):
        with pytest.raises(proc.BundleFixtureProcessRejected):
            _TestBoundaryProcess(**(host|change)).acquire()
    assert state(host)==[]


def test_unreadable_source_closed_and_never_reopened(host):
    directory=host["private_fixture_dir"]
    fixture=directory/"source.fixture.zip"
    original=directory/"original"
    fixture.rename(original)
    fixture.symlink_to(original)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unavailable"):
        _TestBoundaryProcess(**host).acquire()
    assert state(host)==[("closed_without_receipt",)]
    fixture.unlink()
    original.rename(fixture)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="unavailable"):
        _TestBoundaryProcess(**host).acquire()
    assert state(host)==[("closed_without_receipt",)]


def test_pickle_is_not_an_ipc_format(host):
    # Harmless scalar only: neither side's byte-frame parser accepts Python serialization.
    payload=pickle.dumps(17)
    with pytest.raises(ValueError):
        proc._unpack(payload)
    with pytest.raises(ValueError):
        proc._decode_release(payload,b"not data",host["custody"],host["expected_custody_sha256"])
    assert state(host)==[]


def test_racing_two_children_do_not_reissue_lease(host):
    def compete(_):
        try:
            return _TestBoundaryProcess(**host).acquire().development_rows
        except proc.BundleFixtureProcessRejected:
            return 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(compete, (0,1)))==[0,80]
    assert state(host)==[("committed",)] and len(list(host["private_fixture_dir"].glob("sealed-*")))==1


def _live_permit(config, *, cancelled=None):
    # Construct a genuinely live planning coordinator, pre-pin the host, ask
    # both exact roles with fresh request IDs. Only this binding may reserve.
    from harness._llm_json import loads
    from harness._artifact_io import json_bytes
    from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
    from harness.bundle_fixture_authority import BundleFixtureHostSession, BundleFixtureHostPins

    template = config["custody"]
    descriptor, join, outer = fixture_docs()
    args = first(descriptor, join, source=template.source)
    del args["join_wire"]
    planner=BundleFixturePlanningSession(**args,cancelled=cancelled)
    pins=BundleFixtureHostPins("1"*32,"2"*32,planner.scope.planning_sha256,config["pinned_store_id"],"4"*32,"5"*32)
    host=BundleFixtureHostSession(pins=pins,expected_pins_sha256=pins.pins_sha256,planning_session=planner)

    def exchange(raw, **options):
        req=loads(raw)
        choice=join if req["schema_name"]=="BundleAdmissionProposal" else outer
        return json_bytes({"request_id":req["request_id"],"request_sha256":req["request_sha256"],
                           "raw_response":json_bytes(choice).decode()})

    binding=planner.run(exchange)
    custody=prepare_bundle_custody(source=template.source, binding=binding,
        expected_binding_sha256=binding.binding_sha256, member_aliases=dict(template.member_aliases),
        ignored_members=template.ignored_members)
    permit=host.prepare_intake(custody=custody,expected_binding_sha256=binding.binding_sha256,
                               expected_custody_sha256=custody.custody_sha256)
    return config|dict(custody=custody, expected_custody_sha256=custody.custody_sha256,
                       intake_permit=permit, deadline_monotonic=planner.deadline_monotonic)


def test_public_intake_rejects_detached_or_copied_permit_before_reservation(host):
    with pytest.raises(TypeError): proc.SyntheticBundleFixtureSession(**host)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc.SyntheticBundleFixtureSession(**host,intake_permit=object())
    live=_live_permit(host)
    assert state(host)==[]
    with pytest.raises(TypeError): copy(live["intake_permit"])
    from harness.bundle_fixture_authority import BundleFixtureIntakePermit
    fake=BundleFixtureIntakePermit(live["intake_permit"]._host)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc.SyntheticBundleFixtureSession(**(live|{"intake_permit":fake})).acquire()
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc.SyntheticBundleFixtureSession(**(live|{"deadline_monotonic":live["deadline_monotonic"]-1.})).acquire()
    assert state(host)==[]
    # A bad/uncertain consume still spends the original permit; cannot retry.
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc.SyntheticBundleFixtureSession(**live).acquire()
    assert state(host)==[]


def test_public_intake_obeys_original_planner_cancellation_no_local_override(host):
    stop=[False]
    live=_live_permit(host,cancelled=lambda: stop[0])
    session=proc.SyntheticBundleFixtureSession(**live,cancelled=lambda: False)
    stop[0]=True
    with pytest.raises(proc.BundleFixtureProcessRejected,match="cancelled"):
        session.acquire()
    assert state(host)==[]
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc.SyntheticBundleFixtureSession(**live).acquire()


def test_same_live_permit_two_sessions_admits_only_once(host):
    live=_live_permit(host)
    def compete(_):
        try:
            session=proc.SyntheticBundleFixtureSession(**live)
            release=session.acquire()
            assert session.verify_returned_release(release) is release.commitment
            return release.development_rows
        except proc.BundleFixtureProcessRejected:
            return 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(compete, (0,1)))==[0,80]
    assert state(host)==[("committed",)]
    assert len(list(host["private_fixture_dir"].glob("sealed-*")))==1


def test_private_base_process_is_fail_closed_without_live_host(host, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Spawn reached without a live permit")
    monkeypatch.setattr(proc.multiprocessing, "get_context", forbidden)
    with pytest.raises(proc.BundleFixtureProcessRejected,match="permit"):
        proc._SyntheticBundleFixtureProcess(**host).acquire()
    assert state(host)==[]
