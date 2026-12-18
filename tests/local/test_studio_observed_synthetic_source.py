"""Synthetic-only issuer, persisted permission checks and existing approval use."""
import csv
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from harness._artifact_io import sha256
from harness.observed_association import AggregateObserved
from harness.studio_lifecycle import resume_contract
from harness.studio_observed_approval import ObservedApproval, ObservedRoleSelection
from harness.studio_observed_synthetic_source import (
    _Original, _generate, SyntheticDescriptionOptIn, SyntheticObservedStore,
)

PROJECT = "ab" * 16
PRINCIPAL = "cd" * 32
OPT_IN = SyntheticDescriptionOptIn(action="generate_synthetic_description_only",
                                  principal_sha256=PRINCIPAL, consent_sha256="ef" * 32)


class SyntheticProducerPureTests(unittest.TestCase):
    def test_exact_regeneration_and_distinct_cohort_ids(self):
        raw = _generate(PROJECT)
        self.assertEqual(raw, _generate(PROJECT))
        self.assertNotEqual(raw, _generate("12" * 16))
        parsed = list(csv.DictReader(io.StringIO(raw.decode())))
        self.assertEqual(len(parsed), 24)
        self.assertEqual(len({r["synthetic_observation"] for r in parsed}), 24)
        self.assertTrue(all(r["synthetic_observation"].startswith("synth-" + PROJECT) for r in parsed))

    def test_untrusted_input_cannot_become_a_typed_opt_in(self):
        with self.assertRaises(ValidationError):
            SyntheticDescriptionOptIn.model_validate(OPT_IN.model_dump() | {"csv": "raw values"})
        with self.assertRaises(ValidationError):
            SyntheticDescriptionOptIn.model_validate(OPT_IN.model_dump() | {"action": "predictive_research"})
        with self.assertRaises(ValidationError):
            _Original.model_validate(dict(official_use="allowed", scope="description_only"))


@unittest.skipUnless(os.name == "posix", "The synthetic adapter has no Windows admission yet.")
class SyntheticProducerFilesystemTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        self.store = SyntheticObservedStore(self.workspace)

    def _mint(self):
        return self.store.create(project_id=PROJECT, opt_in=OPT_IN)

    def _proof(self, handle):
        return handle.verify_description_view(project_id=PROJECT, build_sha256=resume_contract(),
                                               view_sha256=sha256(handle.private_view()))

    def test_durable_restart_without_any_raw_source_file(self):
        handle = self._mint()
        old = self._proof(handle)
        fresh = SyntheticObservedStore(self.workspace).open(project_id=PROJECT, principal_sha256=PRINCIPAL)
        self.assertEqual(self._proof(fresh), old)
        self.assertEqual(fresh.private_view(), handle.private_view())
        [receipt] = self.store.root.iterdir()
        self.assertEqual(receipt.suffix, ".json")
        self.assertEqual(sha256(receipt.read_bytes()), old.claim_sha256)
        content = json.loads(receipt.read_bytes())
        self.assertEqual(content["official_use"], "forbidden")
        self.assertEqual(content["opt_in"]["consent_sha256"], OPT_IN.consent_sha256)
        self.assertFalse(any(self.workspace.rglob("*.csv")))
        with self.assertRaises(FileExistsError):
            self._mint()
        self.assertEqual(self._proof(fresh), old)

    def test_wrong_scope_project_build_or_bytes_never_issues(self):
        with self.assertRaises(PermissionError):
            self.store.create(project_id=PROJECT, opt_in=OPT_IN.model_dump())
        handle = self._mint()
        with self.assertRaises(PermissionError):
            self.store.open(project_id=PROJECT, principal_sha256="00" * 32)
        bound = {"project_id": PROJECT, "build_sha256": resume_contract(), "view_sha256": sha256(handle.private_view())}
        for updates in ({"project_id": "00" * 16}, {"build_sha256": "00" * 32}, {"view_sha256": "00" * 32}):
            self.assertIsNone(handle.verify_description_view(**(bound | updates)))

    def test_invalid_or_indirect_receipt_is_refused(self):
        handle = self._mint()
        view = sha256(handle.private_view())
        [receipt] = self.store.root.iterdir()
        other = self.workspace / "extra-link"
        os.link(receipt, other)
        args = dict(project_id=PROJECT, build_sha256=resume_contract(), view_sha256=view)
        self.assertIsNone(handle.verify_description_view(**args))
        other.unlink()
        receipt.chmod(0o600)
        self.assertIsNone(handle.verify_description_view(**args))
        receipt.chmod(0o400)
        self.assertIsNotNone(handle.verify_description_view(**args))

    def test_real_approval_and_one_use_aggregate_no_predictive_context(self):
        original = self._mint()
        view = original.private_view()
        project = self.workspace / PROJECT
        project.mkdir(mode=0o700)
        plan = AggregateObserved(action="aggregate", clock="observed_day", measure="measured_quantity",
                                  start="2024-01-01", end="2024-03-01", basis="date", group_by="month", statistic="count")
        approval = ObservedApproval(project, principal_sha256=PRINCIPAL, permission=original)
        selected = ObservedRoleSelection(request_sha256="31" * 32, response_sha256="41" * 32, plan=plan)
        offer = approval.issue(turn=1, selection=selected, view=view)
        approval.decide(turn=1, offer_sha256=offer.offer_sha256, token=offer.token, choice="accept")
        args = dict(turn=1, offer_sha256=offer.offer_sha256, plan=plan, view=view, check_limits=lambda: None)
        evidence = approval.execute(**args)
        self.assertEqual(evidence["buckets"], [{"bucket": 1, "n": 12, "value": 12},
                                               {"bucket": 2, "n": 12, "value": 12}])
        self.assertFalse(evidence["prediction"] or evidence["official_evaluation"])
        with self.assertRaises(PermissionError):
            approval.execute(**args)
        self.assertFalse(any(self.workspace.rglob("*.csv")))
        self.assertFalse((project / "run").exists())
