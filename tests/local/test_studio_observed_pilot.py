"""Host-only pilot receipts, scope, and generated evidence, no provider or HTTP."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from harness._artifact_io import read_json, sha256
from harness.broker.service import _check_pinned_fields
from harness.broker.transport import ScriptedTransport, TransportResult, wire_schema_json
from harness.studio_observed_pilot import PilotDecision, PilotNarrativeWire, SyntheticObservedPilot
from harness.studio_observed_report import build_grouped_observed_report
from harness.studio_observed_synthetic_source import SyntheticGroupedDescriptionOptIn

PRINCIPAL = "42" * 32
GENERATION = "ab" * 16
OPT_IN = SyntheticGroupedDescriptionOptIn(action="generate_grouped_synthetic_description_only",
                                          principal_sha256=PRINCIPAL, consent_sha256="04" * 32)
PLAN = {"action": "aggregate_grouped", "groups": [
    {"field": "fixture_layout", "domain": ["front"]},
    {"field": "fixture_setting", "domain": ["alternate", "steady"]}],
    "measures": ["metric_three", "metric_one"], "statistics": ["range", "median"]}


class RoleFixture(ScriptedTransport):
    def __init__(self, disposition="report", narrative="report"):
        super().__init__([])
        self.calls = []
        self.disposition = disposition
        self.narrative = narrative

    def send(self, context):
        self.calls.append(context.role)
        packet = json.loads(context.messages[1][1])
        if context.role == "observed_grouped_selection":
            assert "groups" in packet and "measures" in packet
            payload = {"action": "aggregate_grouped", "aggregate": PLAN, "reason": None}
        elif context.role == "observed_grouped_disposition":
            evidence = packet["evidence"]
            assert evidence["group_fields"] == ["fixture_layout", "fixture_setting"]
            assert evidence["undeclared_group_rows"] == 12 and len(evidence["buckets"]) == 2
            assert "synthetic_observation" not in context.messages[1][1]
            assert evidence["buckets"][0]["measures"]["metric_one"]["statistics"]["median"] == 4.5
            self.ref = evidence["evidence_id"]
            payload = ({"action": "report", "evidence_ids": [self.ref], "reason": None}
                       if self.disposition == "report"
                       else {"action": "hold", "evidence_ids": None, "reason": "Store the findings without reporting."})
        elif context.role == "observed_pilot_narrative":
            assert packet["accepted_evidence_ids"] == [self.ref]
            def fact(codes):
                return {"evidence_id": self.ref, "group_codes": codes, "measure": "metric_one", "statistic": "median"}
            block = {"kind": "compare", "evidence_id": None, "fact": None, "left": fact([0, 0]), "right": fact([0, 1])}
            payload = ({"action": "report", "blocks": [block], "reason": None}
                       if self.narrative == "report"
                       else {"action": "hold", "blocks": None, "reason": "Omit the report for this study."})
        else:
            raise AssertionError("Unexpected research or prediction role.")
        schema = json.loads(wire_schema_json(context, ""))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(payload)
        _check_pinned_fields(payload, schema, schema.get("$defs", {}))
        return TransportResult("completed", json.dumps(payload))


class NarrativeWireTests(unittest.TestCase):
    def test_explicit_only_no_missing_or_forecast_section(self):
        ref = "12" * 32
        dto = PilotNarrativeWire.model_validate({"action": "report", "blocks": [
            {"kind": "coverage", "evidence_id": ref, "fact": None, "left": None, "right": None}], "reason": None})
        self.assertEqual(dto.to_narrative().model_dump(mode="json"),
                         {"action": "report", "blocks": [{"kind": "coverage", "evidence_id": ref}]})
        for value in ({"action": "report", "blocks": None, "reason": None},
                      {"action": "predict", "blocks": None, "reason": None},
                      {"action": "hold", "reason": None, "blocks": []}):
            with self.assertRaises(ValidationError):
                PilotNarrativeWire.model_validate(value)


class PilotFilesystemTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        self.publications = []

    def publisher(self, approval, **args):
        manifest = read_json(approval.project / "observed-report-selection.json")
        self.assertEqual(manifest["receipt"], args["receipt"].model_dump(mode="json"))
        self.assertEqual(manifest["receipt"]["generation"], GENERATION)
        raw = build_grouped_observed_report(approval, turn=manifest["turn"],
                                            offer_sha256=manifest["offer_sha256"], **args)
        self.publications.append(raw)
        return sha256(raw)

    def case(self, *, disposition="report", narrative="report"):
        transport = RoleFixture(disposition, narrative)
        pilot = SyntheticObservedPilot(self.workspace, transport=transport, check_limits=lambda: None,
                                       publish_report=self.publisher)
        ident, offer = pilot.start(principal_sha256=PRINCIPAL, generation=GENERATION, opt_in=OPT_IN,
                                   goal="Compare these recorded synthetic measurements.")
        decision = PilotDecision(turn=offer.turn, offer_sha256=offer.offer_sha256, token=offer.token, choice="accept")
        self.assertNotIn("token", pilot.status(ident, principal_sha256=PRINCIPAL))
        return pilot, transport, ident, decision

    def test_report_is_selected_exactly_and_renderer_runs_once(self):
        pilot, roles, ident, decision = self.case()
        outcome = pilot.decide(ident, principal_sha256=PRINCIPAL, decision=decision)
        self.assertEqual(outcome["status"], "reported")
        self.assertEqual(roles.calls, ["observed_grouped_selection", "observed_grouped_disposition",
                                      "observed_pilot_narrative"])
        self.assertEqual(len(self.publications), 1)
        self.assertEqual(sha256(self.publications[0]), outcome["report_sha256"])
        report = json.loads(self.publications[0])
        self.assertEqual([e["value"] for e in report["blocks"][0]["measured"]], [4.5, 3.5])
        self.assertFalse(report["model_created"] or report["official_evaluation"] or report["prediction"])
        with self.assertRaises(PermissionError):
            pilot.decide(ident, principal_sha256=PRINCIPAL, decision=decision)
        self.assertEqual(len(self.publications), 1)
        self.assertFalse(any(self.workspace.rglob("*.csv")))
        self.assertFalse(any(self.workspace.rglob("run")))

    def test_explicit_hold_does_not_publish_or_change_path(self):
        pilot, roles, ident, decision = self.case(disposition="hold")
        result = pilot.decide(ident, principal_sha256=PRINCIPAL, decision=decision)
        self.assertEqual(result["status"], "held")
        self.assertEqual(roles.calls, ["observed_grouped_selection", "observed_grouped_disposition"])
        self.assertEqual(self.publications, [])
        self.assertFalse(any(self.workspace.rglob("observed-report-selection.json")))

    def test_narrative_hold_also_does_not_publish(self):
        pilot, roles, ident, decision = self.case(narrative="hold")
        self.assertEqual(pilot.decide(ident, principal_sha256=PRINCIPAL, decision=decision)["status"], "held")
        self.assertEqual(len(roles.calls), 3)
        self.assertFalse(self.publications)

    def test_unauthenticated_or_wrong_turn_no_status_or_side_effect(self):
        pilot, roles, ident, decision = self.case()
        with self.assertRaisesRegex(PermissionError, "not_found"):
            pilot.status(ident, principal_sha256="31" * 32)
        with self.assertRaises(PermissionError):
            pilot.decide(ident, principal_sha256="31" * 32, decision=decision)
        wrong = PilotDecision.model_validate(decision.model_dump() | {"token": "ff" * 32})
        with self.assertRaises(PermissionError):
            pilot.decide(ident, principal_sha256=PRINCIPAL, decision=wrong)
        self.assertEqual(pilot.status(ident, principal_sha256=PRINCIPAL)["status"], "awaiting_approval")
        self.assertEqual(roles.calls, ["observed_grouped_selection"])
        self.assertFalse(self.publications)

    def test_expired_after_rendering_never_marks_reported(self):
        stopped = False
        def check_limits():
            if stopped:
                raise TimeoutError("Pilot cancelled or out of time.")
        def publisher(approval, **args):
            nonlocal stopped
            digest = self.publisher(approval, **args)
            stopped = True  # exact boundary: renderer returned, outer receipt has not committed
            return digest
        roles = RoleFixture()
        pilot = SyntheticObservedPilot(self.workspace, transport=roles, check_limits=check_limits,
                                       publish_report=publisher)
        ident, offer = pilot.start(principal_sha256=PRINCIPAL, generation=GENERATION, opt_in=OPT_IN,
                                   goal="Describe the generated observations.")
        result = pilot.decide(ident, principal_sha256=PRINCIPAL, decision=PilotDecision(
            turn=offer.turn, offer_sha256=offer.offer_sha256, token=offer.token, choice="accept"))
        assert len(self.publications) == 1  # internal renderer did return bytes
        assert result["status"] == "failed" and result["reason_code"] == "publication_failed"
        assert "report_sha256" not in result  # no report release despite staged output
