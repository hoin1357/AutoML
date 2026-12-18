"""Synthetic core checks only; no Studio admission or provider/evaluation."""
import unittest

from pydantic import ValidationError

from harness._artifact_io import sha256
from harness.observed_association import (
    OBSERVED_ASSOCIATION_TURN, ObservedViewAuthority, aggregate_observed, select_observed_evidence,
)


def _data(*rows):
    return ("observed,quantity,excluded\n" + "\n".join(rows) + "\n").encode()


A = "2021-01-04"
B = "2021-01-05"
PROJECT = "ab" * 16
START, END = "2021-01-01", "2021-02-01"
DATES = _data(*[f"{A},2,not-shared"] * 6, *[f"{B},8,not-shared"] * 5,
              "2021-02-01,99,excluded-boundary", "invalid,7,invalid-clock", f"{B},NaN,invalid-measure",
              "2021-01-06,29,small-bucket")


def _authority(view, **updates):
    return ObservedViewAuthority(**{
        "scope": "description_only", "project_id": PROJECT, "claim_sha256": "01" * 32,
        "consent_sha256": "02" * 32, "view_sha256": sha256(view), "clock": "observed",
        "measure": "quantity", "start": START, "end": END, "basis": "date", **updates,
    })


def _turn(**updates):
    return OBSERVED_ASSOCIATION_TURN.validate_python({
        "action": "aggregate", "clock": "observed", "measure": "quantity", "start": START, "end": END,
        "basis": "date", "group_by": "iso_weekday", "statistic": "mean", **updates,
    })


def _perform(view=DATES, *, request=None, authority=None, project_id=PROJECT, check_limits=lambda: None):
    return aggregate_observed(request or _turn(), authority=authority or _authority(view),
                              project_id=project_id, view=view, check_limits=check_limits)


class ObservedAssociationCoreTests(unittest.TestCase):
    def test_date_only_mean_and_counts_no_publication_clock(self):
        result = _perform()
        self.assertEqual(result["buckets"], [{"bucket": 1, "n": 6, "value": 2.},
                                             {"bucket": 2, "n": 5, "value": 8.}])
        self.assertEqual(result["rows"], 15)
        self.assertEqual(result["eligible_rows"], 12)
        self.assertEqual(result["invalid_clock_rows"], 1)
        self.assertEqual(result["outside_period_rows"], 1)
        self.assertEqual(result["invalid_measure_rows"], 1)
        self.assertEqual(result["suppressed_buckets"], 1)
        self.assertTrue(result["descriptive_only"])
        self.assertFalse(result["official_evaluation"])
        self.assertFalse(result["prediction"])
        self.assertNotIn("not-shared", repr(result))
        self.assertNotIn("consent_sha256", repr(result))
        self.assertEqual(result, _perform())

    def test_llm_selects_an_available_aggregate(self):
        result = _perform(request=_turn(group_by="month", statistic="count"))
        self.assertEqual(result["buckets"], [{"bucket": 1, "n": 12, "value": 12}])

    def test_explicit_basis_only_and_half_open_period(self):
        view = _data(*["2021-02-01T01:00:00+03:00,4,x"] * 5,
                     "2021-01-11T19:00:00,55,no-offset", "2021-01-11T19:00:00-00:00,55,unknown-offset")
        utc = _perform(view, request=_turn(basis="utc", group_by="hour"), authority=_authority(view, basis="utc"))
        local = _perform(view, request=_turn(basis="recorded_offset", group_by="hour"),
                         authority=_authority(view, basis="recorded_offset"))
        self.assertEqual(utc["buckets"], [{"bucket": 22, "n": 5, "value": 4.0}])
        self.assertEqual(local["buckets"], [])
        self.assertEqual((utc["invalid_clock_rows"], local["outside_period_rows"]), (2, 5))

    def test_read_only_and_closed_scope(self):
        for change in ({"measure": "excluded"}, {"clock": "excluded"}, {"end": "2021-03-01"}, {"basis": "utc"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "scope_not_authorized"):
                _perform(request=_turn(**change))
        with self.assertRaisesRegex(ValueError, "scope_not_authorized"):
            _perform(project_id="ff" * 16)

    def test_no_unrequested_action_or_operands(self):
        for payload in ({"action": "predict"}, {"action": "aggregate", "clock": "observed"},
                        {"action": "report", "evidence_ids": ["ab" * 32], "score": 1},
                        {"action": "hold", "reason": "missing evidence", "path": "file.csv"}):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                OBSERVED_ASSOCIATION_TURN.validate_python(payload)
        with self.assertRaises(ValidationError):
            _turn(group_by="hour")
        with self.assertRaises(ValidationError):
            _authority(DATES, scope="confirmation")

    def test_binary_change_or_reorder_cannot_claim_same_view(self):
        with self.assertRaisesRegex(ValueError, "digest_mismatch"):
            _perform(DATES.replace(b"not-shared", b"x"), authority=_authority(DATES))
        headers, *rows = DATES.splitlines()
        reordered = b"\n".join([headers, *reversed(rows)]) + b"\n"
        with self.assertRaisesRegex(ValueError, "digest_mismatch"):
            _perform(reordered, authority=_authority(DATES))

    def test_schema_and_framing_failure(self):
        with self.assertRaisesRegex(ValueError, "schema_mismatch"):
            _perform(b"observed,quantity,quantity\n2021-01-04,1,2\n")
        for view in (_data("2021-01-04,1,2,3"), _data("2021-01-04,1"), b"observed,quantity\n\xff,1\n"):
            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "invalid_record"):
                _perform(view)

    def test_cancellation_is_checked_during_resource_use(self):
        checks = 0
        def cancel():
            nonlocal checks
            checks += 1
            if checks == 2:
                raise TimeoutError("expired")
        with self.assertRaises(TimeoutError):
            _perform(_data(*[f"{A},2,x"] * 300), check_limits=cancel)
        self.assertEqual(checks, 2)

    def test_explicit_report_can_select_only_current_bound_facts(self):
        result = _perform()
        identifier = result["evidence_id"]
        request = OBSERVED_ASSOCIATION_TURN.validate_python({"action": "report", "evidence_ids": [identifier]})
        self.assertEqual(select_observed_evidence(request, authority=_authority(DATES),
                                                   records={identifier: result}), [result])
        for records, authority in (
            ({}, _authority(DATES)), ({identifier: {**result, "rows": 999}}, _authority(DATES)),
            ({identifier: result}, _authority(DATES, consent_sha256="33" * 32)),
        ):
            with self.assertRaisesRegex(ValueError, "evidence_unavailable"):
                select_observed_evidence(request, authority=authority, records=records)
