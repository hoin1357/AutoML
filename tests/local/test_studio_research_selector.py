"""Inactive selector tests: no UI, provider, source claim, fit, or scoring."""
import json
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from harness.broker.service import _check_pinned_fields
from harness.broker.transport import ScriptedTransport, TransportResult, send_attempt, wire_schema_json
from harness.observed_association import AggregateObserved, HoldObserved, ReportObserved
from harness.studio_data import build_config
from harness.studio_research_selector import (
    SelectorFacts, dispatch_observed_tool, dispatch_selector, observed_tool_schema,
    research_selector_schema, selector_context,
)


FACTS = SelectorFacts.model_validate({
    "goal": "Evaluate or describe the recorded quantity as agreed.",
    "visible_columns": [{"name": "observed", "kind": "date"}, {"name": "quantity", "kind": "number"}],
    "outcome_availability": "unknown",
})
PLAN = {"action": "aggregate", "clock": "observed", "measure": "quantity",
        "start": "2021-01-01", "end": "2021-02-01", "basis": "date", "group_by": "month", "statistic": "mean"}
OBSERVED = {"action": "observed_association", "aggregate": PLAN, "reason": None}
PREDICTIVE = {"action": "predictive_research", "aggregate": None, "reason": None}
HOLD = {"action": "hold", "aggregate": None, "reason": "The required decision time remains unknown."}
TOOL = {"action": "aggregate", "aggregate": PLAN, "evidence_ids": None, "reason": None}
REPORT = {"action": "report", "aggregate": None, "evidence_ids": ["ab" * 32], "reason": None}


def _wire_result(payload):
    return TransportResult("completed", json.dumps(payload))


class ResearchSelectorTests(unittest.TestCase):
    def test_exact_request_same_date_facts_distinct_choices(self):
        requests = []
        observed, predictive = Mock(return_value="observed_proposal"), Mock(return_value="existing_forecast_path")
        context = selector_context(FACTS)
        class RecordingTransport(ScriptedTransport):
            def send(self, delivered):
                requests.append(delivered)
                return super().send(delivered)
        provider = RecordingTransport([OBSERVED, PREDICTIVE, HOLD])
        runs = [dispatch_selector(send_attempt(provider, context), facts=FACTS, observed=observed,
                                  predictive=predictive) for _ in range(3)]
        self.assertEqual([r.status for r in runs], ["selected", "selected", "held"])
        self.assertEqual([r.action for r in runs], ["observed_association", "predictive_research", "hold"])
        self.assertEqual([r.result for r in runs[:2]], ["observed_proposal", "existing_forecast_path"])
        self.assertIsInstance(runs[2].result, HoldObserved)
        self.assertEqual(requests, [context, context, context])
        self.assertEqual(json.loads(context.messages[1][1]), FACTS.model_dump(mode="json"))
        observed.assert_called_once_with(AggregateObserved.model_validate(PLAN))
        predictive.assert_called_once_with()

    def test_actual_pinned_schema_and_provider_wire(self):
        context = selector_context(FACTS)
        shapes = [(research_selector_schema(), [OBSERVED, PREDICTIVE, HOLD]),
                  (observed_tool_schema(), [TOOL, REPORT])]
        self.assertEqual(set(json.loads(wire_schema_json(context, ""))["properties"]),
                         {"action", "aggregate", "reason"})
        for schema, payloads in shapes:
            self.assertEqual(schema["type"], "object")
            self.assertNotIn("oneOf", schema)
            self.assertNotIn("discriminator", schema)
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            Draft202012Validator.check_schema(schema)
            for options in payloads:
                Draft202012Validator(schema).validate(options)
                _check_pinned_fields(options, schema, schema["$defs"])
        schema = observed_tool_schema()
        mixed = {**TOOL, "aggregate": {**PLAN, "statistic": "private_score"}}
        with self.assertRaises(ValueError):
            _check_pinned_fields(mixed, schema, schema["$defs"])

    def test_existing_predictive_clock_guard_unchanged(self):
        observed = Mock()
        calls = []
        def existing_predictive():
            calls.append("ordinary_build_config")
            return build_config({"rows": 10, "columns": ["observed", "quantity"], "dates": ["observed"]},
                                {"mode": "time", "origin": "observed"})
        with self.assertRaisesRegex(ValueError, "결과 확정"):
            dispatch_selector(_wire_result(PREDICTIVE), facts=FACTS, observed=observed,
                              predictive=existing_predictive)
        observed.assert_not_called()
        self.assertEqual(calls, ["ordinary_build_config"])

    def test_rejected_envelope_never_falls_back(self):
        observed, predictive = Mock(), Mock()
        malformed = [
            TransportResult("timeout"),
            TransportResult("completed", '{"not_a_field":' + '[' * 800 + 'null' + ']' * 800 + '}'),
            TransportResult("completed", '{"action":"hold","action":"predictive_research","aggregate":null,"reason":null}'),
            _wire_result({"action": "predictive_research", "reason": None}),
            _wire_result({**PREDICTIVE, "aggregate": PLAN}),
            _wire_result({**OBSERVED, "official_evaluation": True}),
            _wire_result({**OBSERVED, "aggregate": {**PLAN, "measure": "omitted_measure"}}),
            _wire_result({**HOLD, "reason": "a" * 17_000}),
            _wire_result({**PREDICTIVE, "action": "kfold"}),
        ]
        for index, payload in enumerate(malformed):
            with self.subTest(index=index):
                outcome = dispatch_selector(payload, facts=FACTS, observed=observed, predictive=predictive)
                self.assertEqual(outcome.status, "rejected")
                self.assertIn(outcome.reason_code, {"role_reply_invalid", "role_reply_unavailable",
                                                    "observed_column_unavailable"})
                self.assertIsNone(outcome.result)
        observed.assert_not_called()
        predictive.assert_not_called()

    def test_same_typed_tool_has_no_implicit_report_or_external_action(self):
        aggregate, report = Mock(return_value="measured"), Mock(return_value="held_by_reporter")
        result = dispatch_observed_tool(_wire_result(TOOL), facts=FACTS, aggregate=aggregate, report=report)
        self.assertEqual(result.result, "measured")
        report.assert_not_called()
        result = dispatch_observed_tool(_wire_result(REPORT), facts=FACTS, aggregate=aggregate, report=report)
        self.assertEqual(result.result, "held_by_reporter")
        aggregate.assert_called_once_with(AggregateObserved.model_validate(PLAN))
        report.assert_called_once_with(ReportObserved(action="report", evidence_ids=["ab" * 32]))

    def test_bad_tool_operands_never_trigger_a_callback(self):
        aggregate, report = Mock(), Mock()
        choices = [{**TOOL, "action": "report"}, {**REPORT, "evidence_ids": ["ab" * 32, "ab" * 32]},
                   {**REPORT, "rows": 57}, {**TOOL, "aggregate": PLAN | {"measure": "omitted_measure"}},
                   {**REPORT, "action": "predictive_research"}, {**TOOL, "reason": "not part of aggregate"}]
        for payload in choices:
            result = dispatch_observed_tool(_wire_result(payload), facts=FACTS, aggregate=aggregate, report=report)
            self.assertEqual(result.status, "rejected")
        aggregate.assert_not_called()
        report.assert_not_called()

    def test_observed_callback_denial_does_not_grant_predictive_access(self):
        def denied(_):
            raise PermissionError("observed_source_claim_unverified")
        predictive = Mock()
        with self.assertRaisesRegex(PermissionError, "observed_source_claim_unverified"):
            dispatch_selector(_wire_result(OBSERVED), facts=FACTS, observed=denied, predictive=predictive)
        predictive.assert_not_called()
