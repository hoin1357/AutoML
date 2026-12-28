"""Fixture-only private host proof; fresh synthetic archive/temp store, no network or provider."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, replace
import json
import os
import sys
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from harness.assessment_host import _registry_authority_from_json
from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
from harness.bundle_fixture_authority import BundleFixtureHostPins, BundleFixtureHostSession
from harness.combined_assessment_authority import combined_authority_json
from harness.contracts.common import canonical_json
from harness.model_lab.app_bundle_fixture_process import SyntheticBundleFixtureSession
from harness.model_lab.declarative_bundle_custody import bundle_normalization_sha256, prepare_bundle_custody
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from test_declarative_bundle_bridge import fixture_docs, first


def _setup(store, *, cancelled=None, intake_pin=None):
    d, j, o = fixture_docs()
    source = ApprovedSource("synthetic:fixture", "synthetic:edition",
        ("synthetic:fact", "synthetic:ref"), "https://fixture.invalid/private.zip",
        d.descriptor_sha256, bundle_normalization_sha256())
    args = first(d, j, source=source)
    del args["join_wire"]
    planner = BundleFixturePlanningSession(**args, cancelled=cancelled)
    pins = BundleFixtureHostPins("1"*32, "2"*32, planner.scope.planning_sha256, intake_pin or store, "4"*32, "5"*32)
    def exchange(raw, **options):
        packet = json.loads(raw)
        proposal = j if packet["schema_name"] == "BundleAdmissionProposal" else o
        return canonical_json(dict(request_id=packet["request_id"], request_sha256=packet["request_sha256"],
                                   raw_response=canonical_json(proposal).decode()))
    return planner, pins, exchange


def _invent_archive(folder):
    disk = folder/"source.fixture.zip"
    with zipfile.ZipFile(disk, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("fact.csv", "obs,batch,measure,result,alt\n" + "".join(
            f"{i},{i%10},{i*3},{i*4},0\n" for i in range(100)))
        archive.writestr("ref.csv", "code,nominal\n" + "".join(f"{i},{i*5}\n" for i in range(10)))
    disk.chmod(0o600)


class BundleFixtureAuthorityTests(unittest.TestCase):
    def test_stored_native_and_lookalike_pins_not_accepted(self):
        p, pins, exchange = _setup("3"*32)
        for changes in (dict(schema_version="prospective-combined-assessment-host.v2"),
                        dict(final_store_id=pins.intake_store_id), dict(project_id=True),
                        dict(planning_sha256="F"*64)):
            with self.assertRaises(ValueError): replace(pins, **changes)
        for other, pin in ((pins, "e"*64), (replace(pins, draft_id="6"*32), pins.pins_sha256),
                           (replace(pins, planning_sha256="7"*64), replace(pins, planning_sha256="7"*64).pins_sha256)):
            with self.assertRaises(ValueError):
                BundleFixtureHostSession(pins=other, expected_pins_sha256=pin, planning_session=p)
        self.assertEqual(p.calls_consumed, 0)
        h = BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=p)
        with self.assertRaises(ValueError):
            BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=p)
        p.run(exchange)
        with self.assertRaises(ValueError): combined_authority_json(h)
        with self.assertRaises(ValueError):
            _registry_authority_from_json(canonical_json(asdict(pins)).decode())
        self.assertIs(h.planning_session, p)

    def test_replay_cannot_create_host_after_either_plan(self):
        p, pins, exchange = _setup("3"*32)
        p.run(exchange)
        with self.assertRaises(ValueError):
            BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=p)
        self.assertEqual((p.planning_calls_consumed, p.remaining_calls), (2, 6))

    @unittest.skipUnless(sys.platform == "linux", "fixture child requires Linux")
    def test_genuine_child_readback_and_one_worker_one_search_lock(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            ledger = SourceIntakeLedger.initialize(folder/"invented.sqlite")
            _invent_archive(folder)
            stopped = [False]
            planner, pins, exchange = _setup(ledger.store_id, cancelled=lambda:stopped[0])
            host = BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=planner)
            binding = planner.run(exchange)
            custody = prepare_bundle_custody(source=planner.source, binding=binding,
                expected_binding_sha256=binding.binding_sha256,
                member_aliases={"fact.csv":("synthetic:fact",), "ref.csv":("synthetic:ref",)})
            permit = host.prepare_intake(custody=custody, expected_binding_sha256=binding.binding_sha256,
                                         expected_custody_sha256=custody.custody_sha256)
            with self.assertRaises(TypeError): pickle.dumps(permit)
            with self.assertRaises(ValueError): replace(permit, _host=object())
            with self.assertRaisesRegex(ValueError, "intake_spent"):
                host.prepare_intake(custody=custody, expected_binding_sha256=binding.binding_sha256,
                                    expected_custody_sha256=custody.custody_sha256)
            config = dict(intake_permit=permit, custody=custody, expected_custody_sha256=custody.custody_sha256,
                intake_ledger=ledger, pinned_store_id=pins.intake_store_id,
                private_fixture_dir=folder, deadline_monotonic=planner.deadline_monotonic)
            child = SyntheticBundleFixtureSession(**config)
            fake = SyntheticBundleFixtureSession(**(config | {"intake_permit":replace(permit)}))
            with patch("multiprocessing.get_context") as spawn:
                with self.assertRaises(ValueError): fake.acquire()
                spawn.assert_not_called()
            release = child.acquire()
            with patch("multiprocessing.get_context") as spawn:
                with self.assertRaises(ValueError): SyntheticBundleFixtureSession(**config).acquire()
                spawn.assert_not_called()
            live = dict(evaluator_session=child, release=release)
            issuance = dict(**live, expected_binding_sha256=binding.binding_sha256, expected_custody_sha256=custody.custody_sha256)
            with self.assertRaises(ValueError): copy(host).issue(**issuance)
            authority = host.issue(**issuance)
            self.assertEqual(authority.commitment_sha256, release.commitment.commitment_sha256)
            self.assertEqual(authority.receipt_sha256, release.commitment.receipt_sha256)
            self.assertEqual(authority.development_sha256, release.commitment.development_sha256)
            self.assertEqual(authority.holdout_sha256, release.holdout_sha256)
            self.assertEqual((authority.draft_id, authority.project_id), (pins.draft_id, pins.project_id))
            self.assertEqual((authority.intake_store_id, authority.confirmation_store_id, authority.final_store_id),
                             (pins.intake_store_id, pins.confirmation_store_id, pins.final_store_id))
            self.assertEqual(authority.deadline_monotonic, planner.deadline_monotonic)
            self.assertEqual(authority.planning.max_calls, 8)
            self.assertEqual(planner.remaining_calls, 6)
            self.assertIs(authority.fixture_only, True)
            self.assertIs(authority.official_action_authorized, False)
            with self.assertRaises(ValueError): replace(authority, fixture_only=False)
            with self.assertRaises(ValueError): replace(authority, official_action_authorized=1)
            with self.assertRaises(ValueError): replace(authority, commitment_sha256="8"*64)
            with self.assertRaises(ValueError): replace(authority, planning_calls_consumed=True)
            with self.assertRaises(ValueError): combined_authority_json(authority)
            with self.assertRaises(ValueError):
                _registry_authority_from_json(canonical_json(asdict(authority)).decode())
            for private_bytes in (b"private.zip", b"fact.csv", b"raw_response", b"publisher_descriptor"):
                self.assertNotIn(private_bytes, canonical_json(asdict(authority)))
            self.assertIs(host.verify(authority, **live), authority)
            with self.assertRaises(ValueError): host.issue(**issuance)
            with self.assertRaises(ValueError): host.verify(replace(authority), **live)
            with self.assertRaises(ValueError): host.verify(authority, **(live | {"release":replace(release)}))
            with self.assertRaises(ValueError):
                host.verify(authority, **(live | {"evaluator_session":SyntheticBundleFixtureSession(**config)}))
            with self.assertRaises(ValueError): host.lock_search_once(authority, **live, recipe_sha256="9"*64)
            def claim(_):
                try: host.claim_worker(authority, **live)
                except ValueError: return False
                return True
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sorted(pool.map(claim, range(2))), [False, True])
            planner.charge_worker_call(binding.binding_sha256)
            def lock(value):
                try: host.lock_search_once(authority, **live, recipe_sha256=value*64)
                except ValueError: return False
                return True
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(sorted(pool.map(lock, "89")), [False, True])
            self.assertEqual(planner.remaining_calls, 5)
            stopped[0] = True
            with self.assertRaises(ValueError): host.verify(authority, **live)

    @unittest.skipUnless(sys.platform == "linux", "fixture child requires Linux")
    def test_changed_child_store_or_original_deadline_rejected_before_delivery_access(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            ledger = SourceIntakeLedger.initialize(folder/"unused.sqlite")
            for case in ("store", "deadline", "cancelled", "original_deadline_expired"):
                with self.subTest(case=case):
                    cancelled = [False]
                    p, pins, exchange = _setup(ledger.store_id, intake_pin="9"*32 if case=="store" else None,
                                               cancelled=lambda:cancelled[0])
                    host = BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=p)
                    binding = p.run(exchange)
                    custody = prepare_bundle_custody(source=p.source, binding=binding,
                        expected_binding_sha256=binding.binding_sha256,
                        member_aliases={"fact.csv":("synthetic:fact",), "ref.csv":("synthetic:ref",)})
                    permit = host.prepare_intake(custody=custody, expected_binding_sha256=binding.binding_sha256,
                                                 expected_custody_sha256=custody.custody_sha256)
                    with patch("multiprocessing.get_context") as spawn:
                        with self.assertRaises(ValueError):
                            child = SyntheticBundleFixtureSession(intake_permit=permit, custody=custody,
                                expected_custody_sha256=custody.custody_sha256, intake_ledger=ledger,
                                pinned_store_id=ledger.store_id, private_fixture_dir=folder,
                                deadline_monotonic=p.deadline_monotonic - int(case=="deadline"))
                            cancelled[0] = case=="cancelled"
                            if case=="original_deadline_expired":
                                with patch("harness.broker.bundle_fixture_planning_transport.monotonic",
                                           return_value=p.deadline_monotonic):
                                    child.acquire()
                            else:
                                child.acquire()
                        spawn.assert_not_called()
                    with ledger._transaction(False) as db:
                        self.assertEqual(db.execute("SELECT count(*) FROM intakes").fetchone(), (0,))
                    self.assertFalse((folder/"source.fixture.zip").exists())

    def test_no_child_result_no_authority_even_at_original_deadline(self):
        p, pins, exchange = _setup("3"*32)
        host = BundleFixtureHostSession(pins=pins, expected_pins_sha256=pins.pins_sha256, planning_session=p)
        binding = p.run(exchange)
        kwargs = dict(evaluator_session=object(), release=object(), expected_binding_sha256=binding.binding_sha256,
                      expected_custody_sha256="1"*64)
        with self.assertRaises(ValueError): host.issue(**kwargs)
        with self.assertRaisesRegex(ValueError, "issue_spent"): host.issue(**kwargs)
        with patch("harness.broker.bundle_fixture_planning_transport.monotonic", return_value=p.deadline_monotonic):
            self.assertEqual(host.remaining_seconds, 0)


if __name__ == "__main__":
    unittest.main()
