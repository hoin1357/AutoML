"""Read-only contract proof: point-in-time declarations without connector execution."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from harness.service_ontology import _generic_public
from harness.service_ontology.catalog import GenericPublicParameters
from harness.service_ontology._strict_asof_preflight import (
    AsOfIntentGap, ExactAsOfIntent, PreparedAsOfIntent, VerifiedTimeEvidence, prepare_explicit_asof,
)

BASE = {
    "source_identity_sha256":"12"*32,"origin_column":"origin_at",
    "effective_day":{"left":"period_end","right":"observation_date"},
    "publication_column":"publisher_time","receipt_column":"receipt_at",
    "join_keys":[{"left":"series","right":"code"},{"left":"period_end","right":"observation_date"}],
    "features":["accepted_value"],"cutoff_policy":"strictly_before",
    "availability_basis":"after_close","effective_timezone":"UTC",
}


def verified(intent, digest):
    return VerifiedTimeEvidence(source_identity_sha256=intent.source_identity_sha256, intent_sha256=digest,
                                publication_evidence_sha256="34"*32, approved_scope_sha256="56"*32)


class StrictAsOfPreflightTests(TestCase):
    def test_missing_explicit_fields_fail_before_evidence_callback_or_fetch(self):
        verify = Mock(side_effect=AssertionError("do not verify an incomplete plan"))
        valid = ExactAsOfIntent.model_validate_json(json.dumps(BASE))
        typed_values = {field: getattr(valid, field) for field in BASE}
        for field in BASE:
            malformed = typed_values.copy()
            malformed.pop(field)
            with self.subTest(field=field):
                intent = ExactAsOfIntent.model_construct(**malformed)
                self.assertEqual(prepare_explicit_asof(intent, verify_time_evidence=verify),
                                 AsOfIntentGap("invalid_point_in_time_plan"))
        verify.assert_not_called()

    def test_exact_time_semantics_are_preserved_or_rejected_as_unknown(self):
        # Load ZoneInfo('UTC') once before mocking raw data access; timezone
        # metadata is interpreter infrastructure, not the customer/source data.
        from zoneinfo import ZoneInfo
        zone = ZoneInfo("UTC")
        denial = AssertionError("preflight may not open the source or connect")
        with (patch.object(Path, "open", side_effect=denial) as read,
              patch.object(_generic_public, "_get", side_effect=denial) as connect):
            plan = ExactAsOfIntent.model_validate_json(json.dumps(BASE))
            named_only, unknown = plan.model_copy(update={"publication_column":"published_at"}), Mock(return_value=None)
            self.assertEqual(prepare_explicit_asof(named_only, verify_time_evidence=unknown),
                             AsOfIntentGap("point_in_time_evidence_unavailable"))
            self.assertEqual(unknown.call_count, 1)
            self.assertEqual(prepare_explicit_asof(plan, verify_time_evidence=Mock(side_effect=OSError())),
                             AsOfIntentGap("point_in_time_evidence_unavailable"))
            a = prepare_explicit_asof(plan, verify_time_evidence=verified)
            assert type(a) is PreparedAsOfIntent
            self.assertTrue(a.strict_before)
            self.assertEqual(json.loads(a.intent_json), BASE)
            evidence = VerifiedTimeEvidence.model_validate_json(a.evidence_json)
            next_plan = plan.model_copy(update={"cutoff_policy":"at_or_before"})
            self.assertEqual(prepare_explicit_asof(next_plan, verify_time_evidence=lambda *_: evidence),
                             AsOfIntentGap("point_in_time_evidence_mismatch"))
            b = prepare_explicit_asof(next_plan, verify_time_evidence=verified)
            self.assertFalse(b.strict_before)
            self.assertEqual(json.loads(b.intent_json), BASE | {"cutoff_policy":"at_or_before"})
            self.assertNotEqual(json.loads(a.evidence_json)["intent_sha256"],json.loads(b.evidence_json)["intent_sha256"])
        read.assert_not_called()
        connect.assert_not_called()

    def test_legacy_schema_discovery_untouched(self):
        # Document shipped behavior, not permission to infer on the strict path.
        rows = [{"effective_date":"2024-01-31","published_at":"2024-02-01T09:00:00Z","estimate":"10"}]
        ref = SimpleNamespace(right_on=[], published_at_column=None, availability_basis=None)
        keys, fields, clock, effective = _generic_public._selected_columns(rows, ref, GenericPublicParameters(), None)
        self.assertEqual((keys, fields, clock, effective), (["effective_date"], ["estimate"], "published_at", "effective_date"))
