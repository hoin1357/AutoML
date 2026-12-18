"""Provider-compatible grouped roles over an actual synthetic arithmetic receipt."""
import json
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from harness.broker.service import _check_pinned_fields
from harness.broker.transport import ScriptedTransport, send_attempt, wire_schema_json
from harness.observed_grouped_summary import select_grouped_observed_evidence
from harness.studio_grouped_observed_wire import (
    VisibleGroupedScope, dispatch_grouped_disposition, dispatch_grouped_selection,
    grouped_disposition_context, grouped_selection_context,
)

from test_observed_grouped_summary import _authority, _compute, _plan, _samples


def _dispatch(context, *answers):
    transport = ScriptedTransport(answers)
    return [send_attempt(transport, context) for _ in answers]


def _assert_wire(context, payload):
    schema = json.loads(wire_schema_json(context, ""))
    assert schema["type"] == "object" and set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False and "oneOf" not in schema and "discriminator" not in schema
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    _check_pinned_fields(payload, schema, schema.get("$defs", {}))


class GroupedWireTests(unittest.TestCase):
    def setUp(self):
        self.plan = _plan()
        self.scope = VisibleGroupedScope(goal="Compare the recorded quantities descriptively.",
                                        groups=self.plan.groups, measures=self.plan.measures)
        self.plan_reply = {"action": "aggregate_grouped", "aggregate": self.plan.model_dump(mode="json"), "reason": None}
        self.hold = {"action": "hold", "reason": "The scope needs clarification."}

    def test_exact_grouped_reply_only_proposes_one_plan(self):
        context = grouped_selection_context(self.scope)
        _assert_wire(context, self.plan_reply)
        offer = Mock(return_value="issued")
        choose, hold = _dispatch(context, self.plan_reply, {**self.hold, "aggregate": None})
        result = dispatch_grouped_selection(choose, scope=self.scope, offer=offer)
        self.assertEqual(result.result, "issued")
        self.assertEqual(dispatch_grouped_selection(hold, scope=self.scope, offer=offer).status, "held")
        offer.assert_called_once_with(self.plan)
        self.assertEqual(json.loads(context.messages[1][1])["measures"], self.plan.measures)

    def test_scope_and_malformed_no_fallback(self):
        context = grouped_selection_context(self.scope)
        offer = Mock()
        plan = self.plan.model_dump(mode="json")
        bad_domain = {**plan, "groups": [{"field": "setting", "domain": ["other"]}]}
        bad_measure = {**plan, "measures": ["omitted_signal"]}
        for reply in _dispatch(context, {**self.plan_reply, "aggregate": bad_domain},
                               {**self.plan_reply, "aggregate": bad_measure},
                               {"action": "predictive_research", "reason": None, "aggregate": None},
                               {**self.plan_reply, "overwrite": True}):
            self.assertEqual(dispatch_grouped_selection(reply, scope=self.scope, offer=offer).status, "rejected")
        offer.assert_not_called()

    def test_actual_measured_evidence_only_then_report_or_hold(self):
        view = _samples()
        authority = _authority(self.plan, view)
        evidence = _compute(self.plan, view, authority=authority)
        ref = evidence["evidence_id"]
        records = {ref: evidence}
        def read(request):
            return select_grouped_observed_evidence(request, authority=authority, records=records)
        context = grouped_disposition_context(evidence_id=ref, read_bound_evidence=read)
        response = {"action": "report", "evidence_ids": [ref], "reason": None}
        _assert_wire(context, response)
        body = json.loads(context.messages[1][1])
        self.assertEqual(body["evidence"], evidence)
        self.assertEqual(body["evidence"]["buckets"][0]["measures"]["motion_x"]["statistics"]["median"], 3.5)
        self.assertNotIn("unreviewed-label", context.messages[1][1])
        self.assertNotIn('"slow"', context.messages[1][1])
        report = Mock(side_effect=read)
        choose, hold, unknown = _dispatch(context, response, {**self.hold, "evidence_ids": None},
                                          {**response, "evidence_ids": ["ab" * 32]})
        self.assertEqual(dispatch_grouped_disposition(choose, evidence_id=ref, report=report).result, [evidence])
        self.assertEqual(dispatch_grouped_disposition(hold, evidence_id=ref, report=report).status, "held")
        self.assertEqual(dispatch_grouped_disposition(unknown, evidence_id=ref, report=report).status, "rejected")
        report.assert_called_once()

    def test_missing_or_changed_host_record_not_given_to_role(self):
        view = _samples()
        authority = _authority(self.plan, view)
        evidence = _compute(self.plan, view, authority=authority)
        ref = evidence["evidence_id"]
        for record in ({}, {ref: {**evidence, "rows": evidence["rows"] + 1}}):
            with self.assertRaisesRegex(ValueError, "evidence_unavailable"):
                grouped_disposition_context(evidence_id=ref, read_bound_evidence=
                    lambda request: select_grouped_observed_evidence(request, authority=authority, records=record))
