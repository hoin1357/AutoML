"""Grouped descriptive arithmetic on generated, non-evaluation views only."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from harness._artifact_io import sha256
from harness.contracts.common import canonical_sha256
from harness.observed_association import ReportObserved
from harness.observed_grouped_summary import (
    AggregateGroupedObserved, GroupedObservedAuthority, aggregate_grouped_observed, select_grouped_observed_evidence,
)
from harness.studio_lifecycle import resume_contract
from harness.studio_observed_approval import DescriptionSourceProof, ObservedApproval, ObservedRoleSelection

PROJECT = "ab" * 16
HEADINGS = ["setting", "layout", "motion_x", "motion_y", "motion_z", "excluded"]


def _csv(rows):
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows([HEADINGS, *rows])
    return buf.getvalue().encode()


def _plan(**overrides):
    return AggregateGroupedObserved.model_validate({
        "action": "aggregate_grouped", "groups": [{"field": "setting", "domain": ["slow", "fast"]},
                                                   {"field": "layout", "domain": ["front", "side"]}],
        "measures": HEADINGS[2:5], "statistics": ["median", "iqr", "range"], **overrides,
    })


def _authority(plan, raw):
    return GroupedObservedAuthority(scope="description_only", project_id=PROJECT, claim_sha256="aa" * 32,
        consent_sha256="bb" * 32, view_sha256=sha256(raw), plan_sha256=canonical_sha256(plan.model_dump(mode="json")))


def _compute(plan, raw, authority=None, check_limits=lambda: None):
    return aggregate_grouped_observed(plan, authority=authority or _authority(plan, raw),
                                      project_id=PROJECT, view=raw, check_limits=check_limits)


def _samples():
    return _csv([["slow", "front", i, i if i <= 3 else ("NaN" if i == 4 else ""), 2*i, "unreleased"]
                 for i in range(1, 7)] + [["fast", "side", 10, 11, 12, "underpowered"],
                                         ["", "side", 11, 12, 13, "missing"],
                                         ["unreviewed-label", "side", 11, 12, 13, "unknown"]])


class GroupedObservedPureTests(unittest.TestCase):
    def test_three_independent_axes_with_explicit_quartiles_and_suppression(self):
        facts = _compute(_plan(), _samples())
        self.assertEqual((facts["rows"], facts["missing_group_rows"], facts["undeclared_group_rows"],
                          facts["included_group_rows"], facts["suppressed_buckets"]), (9, 1, 1, 7, 1))
        self.assertEqual(len(facts["buckets"]), 1)
        bucket = facts["buckets"][0]
        self.assertEqual((bucket["group_codes"], bucket["rows"]), ([0, 0], 6))
        self.assertEqual(bucket["measures"]["motion_x"], {"status": "measured", "n": 6, "missing": 0,
            "invalid": 0, "statistics": {"median": 3.5, "iqr": 2.5, "range": 5.0}})
        self.assertEqual(bucket["measures"]["motion_y"],
                         {"status": "insufficient_support", "n": 3, "missing": 2, "invalid": 1})
        self.assertEqual(bucket["measures"]["motion_z"]["statistics"]["median"], 7.0)
        self.assertEqual(facts["measure_counts"]["motion_y"], {"valid": 4, "missing": 2, "invalid": 1})
        self.assertEqual(facts["group_codes_basis"], "zero_based_indices_in_approved_domain_order")
        self.assertEqual(facts["quantile_method"], "linear_index_n_minus_one")
        self.assertFalse(facts["official_evaluation"] or facts["prediction"])
        for banned in ("unreviewed-label", "unreleased", "underpowered", '"slow"', '"front"'):
            self.assertNotIn(banned, str(facts).replace("'", '"'))

    def test_exact_user_domain_order_and_plan_bound_bytes(self):
        raw, plan = _samples(), _plan()
        authority = _authority(plan, raw)
        altered = _plan(groups=[{"field": "layout", "domain": ["front", "side"]},
                                {"field": "setting", "domain": ["slow", "fast"]}])
        with self.assertRaisesRegex(PermissionError, "scope_not_authorized"):
            _compute(altered, raw, authority=authority)
        with self.assertRaisesRegex(ValueError, "digest_mismatch"):
            _compute(plan, raw.replace(b"front", b"side"), authority=authority)
        with self.assertRaises(ValidationError):
            _plan(statistics=[])
        with self.assertRaises(ValidationError):
            _plan(measures=["setting", "motion_y"])
        with self.assertRaises(ValidationError):
            _plan(groups=[{"field": "layout", "domain": ["front", "front"]}])
        with self.assertRaises(ValidationError):
            _plan(groups=[{"field": "layout", "domain": ["/local/path"]}])

    def test_51_synthetic_settings_do_not_merge_or_add_a_metric(self):
        settings = [str(i) for i in range(51)]
        raw = _csv([[setting, "side", i, "1e999", 2*i, "unused"] for setting in settings for i in range(6)])
        plan = _plan(groups=[{"field": "setting", "domain": settings}, {"field": "layout", "domain": ["side"]}],
                     statistics=["median"])
        facts = _compute(plan, raw)
        self.assertEqual(len(facts["buckets"]), 51)
        self.assertEqual([e["group_codes"] for e in facts["buckets"]], [[i, 0] for i in range(51)])
        self.assertEqual(facts["buckets"][0]["measures"]["motion_z"]["statistics"], {"median": 5.0})
        self.assertEqual(facts["measure_counts"]["motion_y"]["invalid"], 306)
        self.assertTrue(all(e["measures"]["motion_y"]["status"] == "insufficient_support" for e in facts["buckets"]))

    def test_buckets_cells_ranges_and_cancellation_fail_without_partial_facts(self):
        with patch("harness.observed_grouped_summary.MAX_BUCKETS", 1):
            with self.assertRaisesRegex(ValueError, "bucket_limit"):
                _compute(_plan(), _samples())
        with patch("harness.observed_grouped_summary.MAX_MEASURE_CELLS", 4):
            with self.assertRaisesRegex(ValueError, "measure_limit"):
                _compute(_plan(), _samples())
        raw = _csv([["slow", "front", value, 0, 0, "x"] for value in [1e308, -1e308, 0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "statistic_not_finite"):
            _compute(_plan(), raw)
        def timeout():
            raise TimeoutError("operation finished")
        with self.assertRaises(TimeoutError):
            _compute(_plan(), _samples(), check_limits=timeout)

    def test_report_references_only_same_source_authority_and_exact_facts(self):
        plan, view = _plan(), _samples()
        authority = _authority(plan, view)
        result = _compute(plan, view, authority=authority)
        ref = result["evidence_id"]
        request = ReportObserved(action="report", evidence_ids=[ref])
        self.assertEqual(select_grouped_observed_evidence(request, authority=authority, records={ref: result}), [result])
        for items in ({}, {ref: {**result, "rows": 10}}, {ref: {**result, "prediction": True}}):
            with self.assertRaisesRegex(ValueError, "evidence_unavailable"):
                select_grouped_observed_evidence(request, authority=authority, records=items)


class GroupedObservedApprovalTests(unittest.TestCase):
    def test_exact_one_use_approval_and_report_over_nonexported_synthetic_bytes(self):
        plan, view = _plan(), _samples()
        source = DescriptionSourceProof(scope="description_only", project_id=PROJECT,
            build_sha256=resume_contract(), view_sha256=sha256(view), claim_sha256="01" * 32)

        class GeneratedFixtureOnly:
            def verify_description_view(self, *, project_id, build_sha256, view_sha256):
                expected = source.project_id, source.build_sha256, source.view_sha256
                return source if (project_id, build_sha256, view_sha256) == expected else None

        with TemporaryDirectory() as scratch:
            project = Path(scratch).resolve() / PROJECT
            project.mkdir(mode=0o700)
            approval = ObservedApproval(project, principal_sha256="02" * 32, permission=GeneratedFixtureOnly())
            selection = ObservedRoleSelection(request_sha256="03" * 32, response_sha256="04" * 32, plan=plan)
            offer = approval.issue(turn=1, selection=selection, view=view)
            args = dict(turn=1, offer_sha256=offer.offer_sha256)
            approval.decide(**args, token=offer.token, choice="accept")
            with self.assertRaisesRegex(PermissionError, "scope_mismatch"):
                approval.execute(**args, plan=_plan(statistics=["median"]), view=view, check_limits=lambda: None)
            evidence = approval.execute(**args, plan=plan, view=view, check_limits=lambda: None)
            reference = evidence["evidence_id"]
            self.assertEqual(approval.select_grouped_report(**args,
                request=ReportObserved(action="report", evidence_ids=[reference]), records={reference: evidence}), [evidence])
            with self.assertRaises(PermissionError):
                approval.execute(**args, plan=plan, view=view, check_limits=lambda: None)
            self.assertFalse(any(project.rglob("*.csv")))
            self.assertFalse((project / "run").exists())
